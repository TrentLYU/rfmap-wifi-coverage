#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the WiFiMap RSSI dataset from the raw experiment workbooks.

Usage (from the repository root):

    python tools/prepare_rssi_dataset.py

Inputs are read from ``data/raw`` and must never be modified.  Outputs are
written to ``data/processed`` plus a machine-readable manifest and a human
readable quality report.

Confirmed data rules (from the user, do not change without asking):

* A positive RSSI value in the raw sheets means the minus sign was lost
  (``40`` -> ``-40 dBm``).  Negative values are kept as-is.
* An empty cell means "not measured".  It is never converted to 0 dBm.
* No smoothing, interpolation, outlier removal or value editing.
* Raw and cleaned values are both kept for traceability.
* Room 1, batch 1: the user asked to correct the X column headers that read
  ``0.9, 1.09, 2.09, ... 11.09`` to ``0.9, 1.9, 2.9, ... 11.9`` (one metre per
  column).  The original headers are preserved in ``original_x_header``.
* Different batches are never merged: every batch keeps its own AP position,
  furniture layout and room id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw"
DEFAULT_OUT = ROOT / "data" / "processed"
DEFAULT_CHECKS = ROOT / "data" / "checks"

FREQUENCY_GHZ = 2.4

# Room 1 inner dimensions from the floor plan (m).  Used only to flag points
# that fall outside the inner boundary; it is NOT used to clip anything.
ROOM1_INNER_WIDTH_M = 12.643
ROOM1_INNER_DEPTH_M = 11.737

# Room 2 boundary vertices reconstructed from 工作簿1 2.xlsx cells A21:B26 and
# the rendered layout figure room2_furniture_layout_updated.png.
# NOTE: the workbook lists "0,5.06" before "2.13,5.06" on row 26; adjacency in
# the layout figure requires (2.13,5.74) -> (2.13,5.06) -> (0,5.06).  The script
# asserts that the vertex *set* matches the workbook and uses this order.
ROOM2_OUTLINE = [
    (0.0, 0.0),
    (3.61, 0.0),
    (3.61, 4.02),
    (3.28, 4.02),
    (3.28, 5.74),
    (2.13, 5.74),
    (2.13, 5.06),
    (0.0, 5.06),
]

EXPECTED = {
    "room1_batch1": {"positions": 144, "valid": 140, "missing": 4},
    "room1_batch2": {"positions": 42, "valid": 42, "missing": 0},
    "room1_batch3": {"positions": 42, "valid": 42, "missing": 0},
    "room2_batch1": {"positions": 35, "valid": 23, "missing": 12},
}

BATCH_META = {
    "room1_batch1": {
        "room_id": "户型1",
        "batch_label": "户型1_批次1（第一次实测）",
        "source_file": "room1/放家具数据.xlsx",
        "ap": (0.9, 6.0),
        "ap_source": "用户明确给出 (0.9, 6.0)",
        "ap_status": "confirmed_by_user",
        "notes": "X 列头按用户要求由 1.09/2.09… 修正为 1.9/2.9…；Y 沿用原表。",
    },
    "room1_batch2": {
        "room_id": "户型1",
        "batch_label": "户型1_批次2（第二次实测）",
        "source_file": "room1/工作簿1.xlsx",
        "ap": (11.0, 12.0),
        "ap_source": "工作簿1.xlsx!A1 单元格标签 “11,12”",
        "ap_status": "unverified_label",
        "notes": "AP 坐标来自原表标签，需与原始记录核对；Y=12 超出室内净深 11.737。",
    },
    "room1_batch3": {
        "room_id": "户型1",
        "batch_label": "户型1_批次3（第三次实测）",
        "source_file": "room1/工作簿1.xlsx",
        "ap": (9.0, 0.0),
        "ap_source": "工作簿1.xlsx!A10 单元格标签 “9,0”",
        "ap_status": "unverified_label",
        "notes": "AP 坐标来自原表标签，需与原始记录核对。",
    },
    "room2_batch1": {
        "room_id": "户型2",
        "batch_label": "户型2_批次1",
        "source_file": "room2/工作簿1_2.xlsx",
        "ap": (0.5, 4.96),
        "ap_source": "用户给出 (0.5, 4.96)；工作簿单元格亦记录 “0.5，4.96”",
        "ap_status": "confirmed_by_user",
        "notes": "数据由用户提供的截图逐格录入后存入工作簿，非原始 Excel；空白位置为未测。",
    },
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def num(value):
    """Return a float for numeric cells, else None.  Never turns '' into 0."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def normalize_rssi(raw):
    """Apply the confirmed sign rule.

    Returns (rssi_dbm, status).  ``status`` is one of ``missing``,
    ``positive_to_negative``, ``negative_retained`` or ``zero_retained``.
    """
    if raw is None:
        return None, "missing"
    if raw > 0:
        return -abs(raw), "positive_to_negative"
    if raw < 0:
        return raw, "negative_retained"
    return 0.0, "zero_retained"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_pair(text):
    """Parse strings such as '11,12', '0.5，4.96' or '2.13,.5.74'."""
    if text is None:
        return None
    cleaned = str(text).strip().replace("，", ",").replace(" ", "")
    cleaned = cleaned.replace(",.", ",")  # '2.13,.5.74' typo -> '2.13,5.74'
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)", cleaned)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def _clean(value):
    """JSON friendly scalar: NaN -> None."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _row(y, x, raw, x_header):
    dbm, status = normalize_rssi(raw)
    return {
        "x_m": round(x, 4),
        "y_m": round(y, 4),
        "rssi_raw": _clean(raw),
        "rssi_dbm": _clean(dbm),
        "measurement_mask": 0 if status == "missing" else 1,
        "status": status,
        "original_x_header": x_header,
    }


# ---------------------------------------------------------------------------
# raw readers
# ---------------------------------------------------------------------------
def read_room1_batch1(path: Path):
    """Dense 12x12 grid with corrected X headers."""
    frame = pd.read_excel(path, sheet_name=0, header=None)
    raw_headers = [num(value) for value in frame.iloc[0, 1:].tolist()]
    x_headers = [h for h in raw_headers if h is not None]
    if len(x_headers) != 12:
        raise ValueError(f"room1_batch1: expected 12 X headers, found {x_headers}")
    rows = []
    for row_index in range(1, len(frame)):
        y = num(frame.iloc[row_index, 0])
        if y is None:
            break
        for column_index, header in enumerate(x_headers):
            raw = num(frame.iloc[row_index, column_index + 1])
            # User rule: 0.9, 1.9, 2.9 ... 11.9 regardless of the printed header.
            x = round(0.9 + column_index * 1.0, 4)
            rows.append(_row(y, x, raw, f"{header:g}"))
    return rows


def _find_label_row(frame, start_row):
    for index in range(start_row, len(frame)):
        if parse_pair(frame.iloc[index, 0]) is not None and num(frame.iloc[index, 1]) is None:
            return index
    return None


def read_room1_batches(path: Path):
    """Two 6x7 blocks in one sheet, each preceded by an AP label row."""
    frame = pd.read_excel(path, sheet_name=0, header=None)
    x_headers = [num(value) for value in frame.iloc[0, 1:].tolist()]
    x_headers = [h for h in x_headers if h is not None]
    # Keep only the columns that actually carry data in the first block.
    first_data_end = 1
    while first_data_end < len(frame) and num(frame.iloc[first_data_end, 0]) is not None:
        first_data_end += 1
    x_headers = [
        h for offset, h in enumerate(x_headers)
        if any(num(frame.iloc[r, offset + 1]) is not None for r in range(1, first_data_end))
    ]

    def read_block(start_row, ap_label):
        rows = []
        row_index = start_row
        while row_index < len(frame):
            y = num(frame.iloc[row_index, 0])
            if y is None:
                break
            for offset, header in enumerate(x_headers):
                raw = num(frame.iloc[row_index, offset + 1])
                rows.append(_row(y, header, raw, f"{header:g}"))
            row_index += 1
        return rows, ap_label

    label_two = _find_label_row(frame, first_data_end + 1)
    if label_two is None:
        raise ValueError("room1 batches 2/3: second AP label row not found")
    batch2, ap2 = read_block(1, frame.iloc[0, 0])
    batch3, ap3 = read_block(label_two + 1, frame.iloc[label_two, 0])
    return batch2, parse_pair(ap2), batch3, parse_pair(ap3)


def read_room2(path: Path):
    """5x7 grid plus AP label and boundary vertex cells."""
    frame = pd.read_excel(path, sheet_name=0, header=None)
    x_headers = [num(value) for value in frame.iloc[0, 1:].tolist()]
    x_headers = [h for h in x_headers if h is not None]
    rows = []
    row_index = 1
    while row_index < len(frame):
        y = num(frame.iloc[row_index, 0])
        if y is None:
            break
        for offset, header in enumerate(x_headers):
            raw = num(frame.iloc[row_index, offset + 1])
            rows.append(_row(y, header, raw, f"{header:g}"))
        row_index += 1

    ap = None
    for row in range(0, min(8, len(frame))):
        for column in range(0, frame.shape[1]):
            if column <= len(x_headers):
                continue
            candidate = parse_pair(frame.iloc[row, column])
            if candidate is not None:
                ap = candidate
                break
        if ap:
            break
    if ap is None:
        raise ValueError("room2: AP label not found")

    workbook_vertices = []
    for row in range(20, min(30, len(frame))):
        for column in range(0, 2):
            candidate = parse_pair(frame.iloc[row, column])
            if candidate is not None:
                workbook_vertices.append(candidate)
    return rows, ap, workbook_vertices


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def polygon_area(vertices):
    total = 0.0
    for index, (x1, y1) in enumerate(vertices):
        x2, y2 = vertices[(index + 1) % len(vertices)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _orientation(a, b, c):
    value = (b[1] - a[1]) * (c[0] - b[0]) - (b[0] - a[0]) * (c[1] - b[1])
    if abs(value) < 1e-12:
        return 0
    return 1 if value > 0 else -1


def _segments_cross(a, b, c, d):
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    return o1 != o2 and o3 != o4


def is_simple_polygon(vertices):
    count = len(vertices)
    for i in range(count):
        a, b = vertices[i], vertices[(i + 1) % count]
        for j in range(i + 1, count):
            if j == i or (j + 1) % count == i or (i + 1) % count == j:
                continue
            c, d = vertices[j], vertices[(j + 1) % count]
            if _segments_cross(a, b, c, d):
                return False
    return True


def point_in_polygon(x, y, vertices):
    inside = False
    count = len(vertices)
    for i in range(count):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % count]
        if (y1 > y) != (y2 > y):
            intersection = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < intersection:
                inside = not inside
    return inside


def point_on_boundary(x, y, vertices, tolerance=1e-9):
    count = len(vertices)
    for i in range(count):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % count]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) > tolerance:
            continue
        if min(x1, x2) - tolerance <= x <= max(x1, x2) + tolerance and \
                min(y1, y2) - tolerance <= y <= max(y1, y2) + tolerance:
            return True
    return False


def point_inside_or_on(x, y, vertices):
    return point_in_polygon(x, y, vertices) or point_on_boundary(x, y, vertices)


# ---------------------------------------------------------------------------
# SVG check figures
# ---------------------------------------------------------------------------
PALETTE = [(49, 54, 149), (116, 173, 209), (255, 255, 191), (244, 109, 67), (165, 0, 38)]
V_MIN, V_MAX = -55.0, -5.0


def rssi_color(value):
    if value is None:
        return "#d9d9d9"
    t = max(0.0, min(1.0, (value - V_MIN) / (V_MAX - V_MIN)))
    scaled = t * (len(PALETTE) - 1)
    index = min(int(scaled), len(PALETTE) - 2)
    fraction = scaled - index
    first, second = PALETTE[index], PALETTE[index + 1]
    rgb = [round(first[i] + (second[i] - first[i]) * fraction) for i in range(3)]
    return "#%02x%02x%02x" % tuple(rgb)


def render_svg(path, title, subtitle, points, outline, outline_label, ap, x_limit, y_limit):
    width, height = 760, 620
    left, right, top, bottom = 74, 34, 86, 66
    plot_w, plot_h = width - left - right, height - top - bottom
    x_min, x_max = 0.0, x_limit
    y_min, y_max = 0.0, y_limit
    scale = min(plot_w / (x_max - x_min), plot_h / (y_max - y_min))
    offset_x = left + (plot_w - (x_max - x_min) * scale) / 2
    offset_y = top + (plot_h - (y_max - y_min) * scale) / 2

    def sx(x):
        return offset_x + (x - x_min) * scale

    def sy(y):
        return offset_y + (y_max - y) * scale

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Microsoft YaHei, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="34" font-size="20" font-weight="600" fill="#1f2937">{title}</text>',
        f'<text x="{left}" y="58" font-size="12" fill="#6b7280">{subtitle}</text>',
    ]

    # grid + ticks
    step = 1.0 if x_limit <= 13 else 0.5
    tick = 0.0
    while tick <= x_limit + 1e-9:
        x = sx(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{sy(0):.1f}" x2="{x:.1f}" y2="{sy(y_limit):.1f}" stroke="#eef1f5" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{sy(0) + 18:.1f}" font-size="10" fill="#6b7280" text-anchor="middle">{tick:g}</text>')
        tick = round(tick + step, 4)
    tick = 0.0
    while tick <= y_limit + 1e-9:
        y = sy(tick)
        parts.append(f'<line x1="{sx(0):.1f}" y1="{y:.1f}" x2="{sx(x_limit):.1f}" y2="{y:.1f}" stroke="#eef1f5" stroke-width="1"/>')
        parts.append(f'<text x="{sx(0) - 10:.1f}" y="{y + 3:.1f}" font-size="10" fill="#6b7280" text-anchor="end">{tick:g}</text>')
        tick = round(tick + step, 4)

    # room outline
    if outline:
        points_attr = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in outline)
        parts.append(f'<polygon points="{points_attr}" fill="#f3f4f6" stroke="#374151" stroke-width="2" stroke-dasharray="8,4"/>')

    # missing cells
    for point in points:
        if point["measurement_mask"] == 0:
            x, y = sx(point["x_m"]), sy(point["y_m"])
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="none" stroke="#9ca3af" stroke-width="1.4" stroke-dasharray="2,2"/>')

    # measured points
    for point in points:
        if point["measurement_mask"] == 1:
            x, y = sx(point["x_m"]), sy(point["y_m"])
            color = rssi_color(point["rssi_dbm"])
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" stroke="#ffffff" stroke-width="1.2"><title>{point["x_m"]:g}, {point["y_m"]:g}: {point["rssi_dbm"]:g} dBm</title></circle>')

    # AP marker
    if ap:
        x, y = sx(ap[0]), sy(ap[1])
        parts.append(f'<path d="M {x:.1f} {y - 10:.1f} L {x + 9:.1f} {y + 7:.1f} L {x - 9:.1f} {y + 7:.1f} Z" fill="#111827" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'<text x="{x + 14:.1f}" y="{y + 4:.1f}" font-size="12" font-weight="600" fill="#111827">AP ({ap[0]:g}, {ap[1]:g})</text>')

    # axes labels
    parts.append(f'<text x="{left + plot_w / 2:.0f}" y="{height - 18}" font-size="13" fill="#374151" text-anchor="middle">X（m）</text>')
    parts.append(f'<text x="22" y="{top + plot_h / 2:.0f}" font-size="13" fill="#374151" transform="rotate(-90 22 {top + plot_h / 2:.0f})" text-anchor="middle">Y（m）</text>')

    # legend
    legend_y = top + 4
    parts.append(f'<text x="{width - right - 150}" y="{legend_y}" font-size="11" fill="#374151">RSSI 色标</text>')
    steps = 20
    bar_w = 7
    for index in range(steps):
        value = V_MIN + (V_MAX - V_MIN) * (index + 0.5) / steps
        x = width - right - 150 + index * bar_w
        parts.append(f'<rect x="{x:.1f}" y="{legend_y + 10}" width="{bar_w + 0.5:.1f}" height="12" fill="{rssi_color(value)}"/>')
    parts.append(f'<text x="{width - right - 150}" y="{legend_y + 38}" font-size="10" fill="#6b7280">{V_MIN:g}</text>')
    parts.append(f'<text x="{width - right - 6}" y="{legend_y + 38}" font-size="10" fill="#6b7280" text-anchor="end">{V_MAX:g} dBm</text>')

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def build(raw_dir: Path, out_dir: Path, checks_dir: Path):
    batches_dir = out_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    checks_dir.mkdir(parents=True, exist_ok=True)

    sources = {
        "room1_batch1": raw_dir / "room1" / "放家具数据.xlsx",
        "room1_batches23": raw_dir / "room1" / "工作簿1.xlsx",
        "room2_batch1": raw_dir / "room2" / "工作簿1_2.xlsx",
    }
    for label, path in sources.items():
        if not path.exists():
            raise FileNotFoundError(f"missing raw file for {label}: {path}")

    batch1 = read_room1_batch1(sources["room1_batch1"])
    batch2, ap2, batch3, ap3 = read_room1_batches(sources["room1_batches23"])
    batch2_rows, room2_ap, workbook_vertices = read_room2(sources["room2_batch1"])

    if ap2 is not None:
        BATCH_META["room1_batch2"]["ap"] = ap2
    if ap3 is not None:
        BATCH_META["room1_batch3"]["ap"] = ap3
    if room2_ap is not None:
        BATCH_META["room2_batch1"]["ap"] = room2_ap

    # The workbook vertex order is not the polygon order; assert the set matches.
    if sorted(workbook_vertices) != sorted(ROOM2_OUTLINE):
        raise ValueError(
            "room2 boundary vertices in the workbook differ from ROOM2_OUTLINE: "
            f"{workbook_vertices}"
        )

    data = {
        "room1_batch1": batch1,
        "room1_batch2": batch2,
        "room1_batch3": batch3,
        "room2_batch1": batch2_rows,
    }

    records = []
    batch_stats = {}
    for batch_id, rows in data.items():
        meta = BATCH_META[batch_id]
        for row in rows:
            records.append(
                {
                    "room_id": meta["room_id"],
                    "batch_id": batch_id,
                    "batch_label": meta["batch_label"],
                    "source_file": meta["source_file"],
                    "AP_x_m": meta["ap"][0],
                    "AP_y_m": meta["ap"][1],
                    "frequency_GHz": FREQUENCY_GHZ,
                    **row,
                    "ap_source": meta["ap_source"],
                    "ap_status": meta["ap_status"],
                    "note": meta["notes"],
                }
            )
        valid = [row for row in rows if row["measurement_mask"] == 1]
        missing = len(rows) - len(valid)
        values = [row["rssi_dbm"] for row in valid]
        stats = {
            "room_id": meta["room_id"],
            "batch_label": meta["batch_label"],
            "source_file": meta["source_file"],
            "ap_x_m": meta["ap"][0],
            "ap_y_m": meta["ap"][1],
            "ap_source": meta["ap_source"],
            "ap_status": meta["ap_status"],
            "frequency_ghz": FREQUENCY_GHZ,
            "grid_positions": len(rows),
            "valid_points": len(valid),
            "missing_positions": missing,
            "grid_x": sorted({row["x_m"] for row in rows}),
            "grid_y": sorted({row["y_m"] for row in rows}),
            "rssi_min_dbm": min(values) if values else None,
            "rssi_max_dbm": max(values) if values else None,
            "raw_negative_count": sum(1 for row in rows if row["status"] == "negative_retained"),
            "positive_to_negative_count": sum(1 for row in rows if row["status"] == "positive_to_negative"),
            "points_above_inner_depth": sum(
                1 for row in rows if row["y_m"] > ROOM1_INNER_DEPTH_M
            ) if meta["room_id"] == "户型1" else 0,
        }
        expected = EXPECTED[batch_id]
        stats["expected"] = expected
        stats["matches_expected"] = (
            stats["grid_positions"] == expected["positions"]
            and stats["valid_points"] == expected["valid"]
            and stats["missing_positions"] == expected["missing"]
        )
        batch_stats[batch_id] = stats

        frame = pd.DataFrame(rows)
        frame = frame[["x_m", "y_m", "rssi_dbm", "rssi_raw", "measurement_mask", "status"]]
        frame_valid = frame[frame["measurement_mask"] == 1][["x_m", "y_m", "rssi_dbm"]]
        frame_valid.to_csv(batches_dir / f"{batch_id}.csv", index=False, encoding="utf-8-sig")
        frame.to_csv(batches_dir / f"{batch_id}_with_mask.csv", index=False, encoding="utf-8-sig")

    long_frame = pd.DataFrame(records)
    long_frame.to_csv(out_dir / "rssi_long.csv", index=False, encoding="utf-8-sig")
    long_frame[long_frame["measurement_mask"] == 1].to_csv(
        out_dir / "rssi_valid.csv", index=False, encoding="utf-8-sig"
    )

    # outlines
    room1_outline = [
        (0.0, 0.0),
        (ROOM1_INNER_WIDTH_M, 0.0),
        (ROOM1_INNER_WIDTH_M, ROOM1_INNER_DEPTH_M),
        (0.0, ROOM1_INNER_DEPTH_M),
    ]
    pd.DataFrame(
        {
            "vertex_order": list(range(1, len(room1_outline) + 1)),
            "x_m": [v[0] for v in room1_outline],
            "y_m": [v[1] for v in room1_outline],
        }
    ).to_csv(out_dir / "room1_outline.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {
            "vertex_order": list(range(1, len(ROOM2_OUTLINE) + 1)),
            "x_m": [v[0] for v in ROOM2_OUTLINE],
            "y_m": [v[1] for v in ROOM2_OUTLINE],
        }
    ).to_csv(out_dir / "room2_outline.csv", index=False, encoding="utf-8-sig")

    checks = []
    totals = {
        "grid_positions": sum(s["grid_positions"] for s in batch_stats.values()),
        "valid_points": sum(s["valid_points"] for s in batch_stats.values()),
        "missing_positions": sum(s["missing_positions"] for s in batch_stats.values()),
    }
    checks.append(
        {
            "name": "batch_counts",
            "passed": all(s["matches_expected"] for s in batch_stats.values()),
            "detail": {batch_id: s["matches_expected"] for batch_id, s in batch_stats.items()},
        }
    )
    checks.append(
        {
            "name": "totals",
            "passed": totals == {"grid_positions": 263, "valid_points": 247, "missing_positions": 16},
            "detail": totals,
        }
    )

    duplicates = long_frame[long_frame.duplicated(["batch_id", "x_m", "y_m"], keep=False)]
    checks.append({"name": "no_duplicate_positions", "passed": duplicates.empty, "detail": len(duplicates)})

    zero_rows = long_frame[long_frame["status"] == "zero_retained"]
    checks.append({"name": "no_zero_filled_missing", "passed": zero_rows.empty, "detail": len(zero_rows)})

    mask_ok = bool(
        ((long_frame["measurement_mask"] == 1) == long_frame["rssi_dbm"].notna()).all()
    )
    checks.append({"name": "mask_matches_dbm_presence", "passed": mask_ok, "detail": mask_ok})

    checks.append(
        {
            "name": "room2_outline_simple",
            "passed": is_simple_polygon(ROOM2_OUTLINE),
            "detail": f"area={polygon_area(ROOM2_OUTLINE):.3f} m2",
        }
    )
    outside_room2 = [
        row for row in data["room2_batch1"]
        if not point_inside_or_on(row["x_m"], row["y_m"], ROOM2_OUTLINE)
    ]
    checks.append(
        {
            "name": "room2_outside_outline_are_unmeasured",
            "passed": all(row["measurement_mask"] == 0 for row in outside_room2),
            "detail": {
                "outside_positions": len(outside_room2),
                "coordinates": [(row["x_m"], row["y_m"]) for row in outside_room2],
            },
        }
    )

    # check figures
    for batch_id, rows in data.items():
        points = [
            {
                "x_m": row["x_m"],
                "y_m": row["y_m"],
                "rssi_dbm": row["rssi_dbm"],
                "measurement_mask": row["measurement_mask"],
            }
            for row in rows
        ]
        meta = BATCH_META[batch_id]
        if meta["room_id"] == "户型1":
            outline = room1_outline
            x_limit, y_limit = 13.0, 12.5
        else:
            outline = ROOM2_OUTLINE
            x_limit, y_limit = 4.0, 6.0
        subtitle = (
            f"{batch_id} · {meta['batch_label']} · AP ({meta['ap'][0]:g}, {meta['ap'][1]:g}) m"
            f" · {FREQUENCY_GHZ} GHz · 有效 {sum(1 for r in rows if r['measurement_mask'] == 1)}"
            f" / {len(rows)}"
        )
        render_svg(
            checks_dir / f"{batch_id}.svg",
            "RSSI 实测点分布（原始测量，未插值）",
            subtitle,
            points,
            outline,
            "室内边界",
            meta["ap"],
            x_limit,
            y_limit,
        )

    manifest = {
        "dataset": "WiFiMap RSSI cleaned dataset",
        "version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": "tools/prepare_rssi_dataset.py",
        "rules": {
            "rssi_unit": "dBm",
            "positive_values": "缺负号，取相反数（40 -> -40）",
            "negative_values": "保持不变",
            "blank_cells": "未测量，保持缺失，不填 0",
            "processing": "不插值、不平滑、不删除异常值",
            "raw_and_clean": "rssi_raw 与 rssi_dbm 同时保留",
            "batch_isolation": "不同 batch 不合并，各自保留 AP 与家具布局",
            "room1_batch1_x_correction": "0.9, 1.09..11.09 -> 0.9, 1.9..11.9（用户要求）",
        },
        "coordinate_system": {
            "unit": "m",
            "frequency_ghz": FREQUENCY_GHZ,
            "room1": {
                "origin": "用户说明：右下角原点",
                "x_axis": "待核对：数值从 0.9 到 11.9，需确认是否自东墙（右）向西递增",
                "y_axis": "待核对：0..12，其中 12 超出室内净深 11.737（多 0.263）",
                "inner_width_m": ROOM1_INNER_WIDTH_M,
                "inner_depth_m": ROOM1_INNER_DEPTH_M,
                "outer_width_m": 13.123,
                "outer_depth_m": 12.357,
            },
            "room2": {
                "origin": "推断：左下角 (0,0)",
                "x_axis": "自西向东递增（0..3.61）",
                "y_axis": "自南向北递增（0..5.74）",
                "status": "待用户确认",
            },
        },
        "sources": [
            {
                "path": str(path.relative_to(raw_dir.parent)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sources.values()
        ],
        "batches": batch_stats,
        "totals": totals,
        "checks": checks,
        "open_questions": [
            "户型1 的 X 轴方向：原点在右下角，但 X 数值 0.9→11.9 与图面左右方向的对应关系尚未经用户确认，禁止镜像/翻转。",
            "户型1 的 Y=12 m 比室内净深 11.737 m 大 0.263 m，需确认测量基准是内墙、外墙还是图纸外框。",
            "户型1 批次2 的 AP (11,12) 与批次3 的 AP (9,0) 来自原表单元格标签，尚未核对。",
            "户型1 批次2 在 (8.9,12) 的原始值 9 转为 -9 dBm，明显强于同批其余点，保留未改，建议复核原始记录。",
            "户型1 批次2/批次3 的家具中心坐标由“到 x/y 轴距离”换算，轴向尚未与户型图核对。",
            "户型2 数据由截图逐格录入，非原始 Excel；户型2 边界多边形由工作簿顶点与布局图重建，待确认。",
            "户型2 的 35 个网格位置中有 5 个落在边界多边形外（(3.61, 5.0) 与 y=5.74 行的 x=0/1/2/3.61），均为未测；室内实际未测位置为 7 个。",
            "户型1 边界暂用 12.643 × 11.737 的内墙矩形，尚未与户型图逐像素校准。",
        ],
    }
    manifest_path = out_dir.parent / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    write_quality_report(out_dir.parent / "quality_report.md", manifest)
    return manifest, checks


def write_quality_report(path: Path, manifest):
    lines = []
    lines.append("# WiFiMap 数据质量报告（Phase 1）\n")
    lines.append(f"生成时间：`{manifest['generated_at']}`  ")
    lines.append(f"生成脚本：`{manifest['generator']}`\n")
    lines.append("## 1. 清洗规则\n")
    for key, value in manifest["rules"].items():
        lines.append(f"- **{key}**：{value}")
    lines.append("\n## 2. 批次汇总\n")
    lines.append("| batch_id | 房间 | 网格位置 | 有效点 | 缺失 | RSSI 范围 (dBm) | AP (m) | AP 状态 |")
    lines.append("|---|---|---:|---:|---:|---|---|---|")
    for batch_id, stats in manifest["batches"].items():
        lines.append(
            f"| `{batch_id}` | {stats['room_id']} | {stats['grid_positions']} | {stats['valid_points']} | "
            f"{stats['missing_positions']} | {stats['rssi_min_dbm']:g} – {stats['rssi_max_dbm']:g} | "
            f"({stats['ap_x_m']:g}, {stats['ap_y_m']:g}) | {stats['ap_status']} |"
        )
    totals = manifest["totals"]
    lines.append(
        f"\n合计：**{totals['grid_positions']}** 个网格位置，**{totals['valid_points']}** 个有效点，"
        f"**{totals['missing_positions']}** 个缺失位置。\n"
    )
    lines.append("## 3. 自动检查\n")
    lines.append("| 检查项 | 结果 | 说明 |")
    lines.append("|---|---|---|")
    for check in manifest["checks"]:
        detail = check["detail"]
        if isinstance(detail, dict):
            detail_text = ", ".join(f"{k}={v}" for k, v in detail.items())
        else:
            detail_text = str(detail)
        lines.append(
            f"| `{check['name']}` | {'PASS' if check['passed'] else 'FAIL'} | {detail_text} |"
        )
    lines.append("\n## 4. 坐标与数据注意事项\n")
    for question in manifest["open_questions"]:
        lines.append(f"- {question}")
    lines.append("\n## 5. 产物\n")
    lines.append("- `data/processed/batches/<batch_id>.csv`：可直接导入网页的 `x_m,y_m,rssi_dbm`。")
    lines.append("- `data/processed/batches/<batch_id>_with_mask.csv`：带 raw / mask / status，供训练与追溯。")
    lines.append("- `data/processed/rssi_long.csv`：四组合并长表（含缺失行），共 263 行。")
    lines.append("- `data/processed/rssi_valid.csv`：247 个有效点。")
    lines.append("- `data/processed/room1_outline.csv`、`room2_outline.csv`：边界顶点（待确认）。")
    lines.append("- `data/checks/*.svg`：每批实测点分布检查图（不是热力图）。")
    lines.append("- `data/manifest.json`：来源哈希、规则、统计与待核对清单。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--checks-dir", type=Path, default=DEFAULT_CHECKS)
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    manifest, checks = build(args.raw_dir, args.out_dir, args.checks_dir)
    for batch_id, stats in manifest["batches"].items():
        print(
            f"{batch_id}: {stats['grid_positions']} positions, {stats['valid_points']} valid, "
            f"{stats['missing_positions']} missing, AP=({stats['ap_x_m']:g},{stats['ap_y_m']:g}), "
            f"{stats['rssi_min_dbm']:g}..{stats['rssi_max_dbm']:g} dBm, expected={stats['matches_expected']}"
        )
    print("totals:", manifest["totals"])
    for check in checks:
        print(f"check {check['name']}: {'PASS' if check['passed'] else 'FAIL'} ({check['detail']})")
    if not all(check["passed"] for check in checks):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
