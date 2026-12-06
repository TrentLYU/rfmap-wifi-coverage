# -*- coding: utf-8 -*-
"""Room geometry and floor-plan calibration for the WiFiMap preview.

The room definitions are the single source of truth for the physical
coordinate system used by the preview API:

* ``room1``: inner rectangle 12.643 m x 11.737 m.  The user confirmed that the
  origin is the bottom-right corner, so ``x`` grows from the east wall towards
  the west wall and ``y`` grows from the south wall towards the north wall.
  This convention is still flagged in ``data/manifest.json`` as pending a final
  confirmation, and the frontend exposes a mirror switch for verification.
* ``room2``: L-shaped polygon reconstructed from 工作簿1 2.xlsx and the
  furniture layout figure (area 18.705 m2).

Nothing here clips or rewrites measurement data; it only describes the room.
"""

from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ROOM1_WIDTH_M = 12.643
ROOM1_DEPTH_M = 11.737

# Fallback polygon; the canonical copy lives in data/processed/room2_outline.csv.
ROOM2_OUTLINE_FALLBACK = [
    (0.0, 0.0),
    (3.61, 0.0),
    (3.61, 4.02),
    (3.28, 4.02),
    (3.28, 5.74),
    (2.13, 5.74),
    (2.13, 5.06),
    (0.0, 5.06),
]


def _load_room2_outline() -> list[tuple[float, float]]:
    csv_path = PROJECT_ROOT / "data" / "processed" / "room2_outline.csv"
    if not csv_path.exists():
        return list(ROOM2_OUTLINE_FALLBACK)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    outline = [(float(row["x_m"]), float(row["y_m"])) for row in rows]
    if len(outline) < 3:
        return list(ROOM2_OUTLINE_FALLBACK)
    return outline


ROOMS = {
    "room1": {
        "id": "room1",
        "name": "户型1",
        "width_m": ROOM1_WIDTH_M,
        "depth_m": ROOM1_DEPTH_M,
        "outline": [
            (0.0, 0.0),
            (ROOM1_WIDTH_M, 0.0),
            (ROOM1_WIDTH_M, ROOM1_DEPTH_M),
            (0.0, ROOM1_DEPTH_M),
        ],
        "x_axis_note": "x 自东墙（右）起算，向西递增（待用户最终确认）",
        "x_from_right": True,
    },
    "room2": {
        "id": "room2",
        "name": "户型2",
        "width_m": 3.61,
        "depth_m": 5.74,
        "outline": _load_room2_outline(),
        "x_axis_note": "x 自西墙起算，向东递增（待确认）",
        "x_from_right": False,
    },
}


def get_room(room_id: str) -> dict:
    room = ROOMS.get(room_id)
    if room is None:
        raise KeyError(room_id)
    return {
        "id": room["id"],
        "name": room["name"],
        "width_m": room["width_m"],
        "depth_m": room["depth_m"],
        "outline": [[round(x, 4), round(y, 4)] for x, y in room["outline"]],
        "x_axis_note": room["x_axis_note"],
        "x_from_right": room["x_from_right"],
    }


@lru_cache(maxsize=8)
def _calibrate_cached(path: str, mtime: float, width_m: float, depth_m: float):
    image = Image.open(path).convert("RGB")
    arr = np.asarray(image)
    height, width, _ = arr.shape

    # Find the uniform fill colour of the room interior from the central area,
    # ignoring white paper, black lines and coloured annotations.
    cy0, cy1 = int(height * 0.25), int(height * 0.75)
    cx0, cx1 = int(width * 0.25), int(width * 0.75)
    central = arr[cy0:cy1, cx0:cx1].reshape(-1, 3)
    quantized = (central // 4) * 4
    colours, counts = np.unique(quantized, axis=0, return_counts=True)
    fill = None
    for index in np.argsort(counts)[::-1]:
        candidate = colours[index]
        if candidate.max() > 244 or candidate.max() < 16:
            continue
        if int(candidate.max()) - int(candidate.min()) > 12:
            continue
        fill = candidate
        break
    if fill is None:
        return None

    mask = np.abs(arr - fill).max(axis=2) <= 8
    column_counts = mask.sum(axis=0)
    row_counts = mask.sum(axis=1)
    columns = np.where(column_counts > height * 0.3)[0]
    rows = np.where(row_counts > width * 0.3)[0]
    if len(columns) < 20 or len(rows) < 20:
        return None

    left, right = int(columns.min()), int(columns.max())
    top, bottom = int(rows.min()), int(rows.max())
    if right - left < 50 or bottom - top < 50:
        return None

    px_ratio = (right - left) / (bottom - top)
    room_ratio = width_m / depth_m
    if abs(px_ratio / room_ratio - 1.0) > 0.12:
        return None

    return {
        "image_width": int(width),
        "image_height": int(height),
        "inner": {"left": left, "top": top, "right": right, "bottom": bottom},
        "px_per_m_x": (right - left) / width_m,
        "px_per_m_y": (bottom - top) / depth_m,
        "confidence": "auto-detected rectangular interior",
    }


def calibrate_floorplan(path: Path, room: dict):
    """Return pixel calibration of the room interior, or None if undetectable."""
    try:
        stat = path.stat()
        return _calibrate_cached(str(path), stat.st_mtime, room["width_m"], room["depth_m"])
    except Exception:
        return None


def polygon_area(outline) -> float:
    total = 0.0
    count = len(outline)
    for index in range(count):
        x1, y1 = outline[index]
        x2, y2 = outline[(index + 1) % count]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def point_in_polygon(x: float, y: float, outline) -> bool:
    inside = False
    count = len(outline)
    for index in range(count):
        x1, y1 = outline[index]
        x2, y2 = outline[(index + 1) % count]
        if (y1 > y) != (y2 > y):
            intersection = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < intersection:
                inside = not inside
    return inside


def room_from_config(config: dict) -> dict:
    """Build the same room structure as ``get_room`` from a project config."""
    try:
        width = float(config["width_m"])
        depth = float(config["depth_m"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("缺少有效的房间长/宽")
    if not (0.5 <= width <= 100.0 and 0.5 <= depth <= 100.0):
        raise ValueError("房间长、宽必须在 0.5–100 m 之间")
    x_from_right = bool(config.get("x_from_right", True))
    outline = config.get("outline")
    if outline:
        if len(outline) < 3:
            raise ValueError("房间轮廓至少需要 3 个顶点")
        points = []
        for item in outline:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("房间轮廓顶点格式应为 [x, y]")
            points.append([float(item[0]), float(item[1])])
        if not is_simple_polygon(points):
            raise ValueError("房间轮廓自相交")
    else:
        points = [[0.0, 0.0], [width, 0.0], [width, depth], [0.0, depth]]
    return {
        "id": "custom",
        "name": "自定义户型",
        "width_m": width,
        "depth_m": depth,
        "outline": [[round(x, 4), round(y, 4)] for x, y in points],
        "x_axis_note": "X 方向由项目标定设置",
        "x_from_right": x_from_right,
    }


def _image_size(path: Path):
    with Image.open(path) as image:
        return int(image.width), int(image.height)


def validate_image_box(box: dict, path: Path) -> dict:
    """Validate and normalise a user-clicked room box in image pixels."""
    try:
        left = float(box["left"])
        top = float(box["top"])
        right = float(box["right"])
        bottom = float(box["bottom"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("image_box 需要 left/top/right/bottom 四个数值")
    width, height = _image_size(path)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("框选区域超出户型图范围")
    if right - left < 20 or bottom - top < 20:
        raise ValueError("框选区域太小，请重新框选房间内角")
    return {
        "left": round(left, 2),
        "top": round(top, 2),
        "right": round(right, 2),
        "bottom": round(bottom, 2),
    }


def calibration_from_box(box: dict, path: Path, room: dict) -> dict:
    width, height = _image_size(path)
    left = float(box["left"])
    top = float(box["top"])
    right = float(box["right"])
    bottom = float(box["bottom"])
    return {
        "image_width": width,
        "image_height": height,
        "inner": {"left": left, "top": top, "right": right, "bottom": bottom},
        "px_per_m_x": (right - left) / room["width_m"],
        "px_per_m_y": (bottom - top) / room["depth_m"],
        "confidence": "user-calibrated room box",
    }


def fallback_calibration(path: Path, room: dict, margin: float = 0.02) -> dict:
    """Aspect-fit the whole floorplan into the room bbox when auto-detect fails.

    This guarantees the heatmap uses the project's own image after switching
    rooms, even if the automatic wall/fill detection cannot find the room box.
    """
    width, height = _image_size(path)
    room_ratio = float(room["width_m"]) / float(room["depth_m"])
    image_ratio = width / height
    usable_w = width * (1.0 - 2.0 * margin)
    usable_h = height * (1.0 - 2.0 * margin)
    if image_ratio > room_ratio:
        box_h = usable_h
        box_w = box_h * room_ratio
    else:
        box_w = usable_w
        box_h = box_w / room_ratio
    left = (width - box_w) / 2.0
    top = (height - box_h) / 2.0
    result = calibration_from_box(
        {"left": left, "top": top, "right": left + box_w, "bottom": top + box_h},
        path,
        room,
    )
    result["confidence"] = "auto fallback: aspect-fit full floorplan (not user-calibrated)"
    return result


def is_simple_polygon(vertices) -> bool:
    count = len(vertices)
    if count < 3:
        return False
    for i in range(count):
        a, b = vertices[i], vertices[(i + 1) % count]
        for j in range(i + 1, count):
            if j == i or (j + 1) % count == i or (i + 1) % count == j:
                continue
            c, d = vertices[j], vertices[(j + 1) % count]
            if _segments_cross(a, b, c, d):
                return False
    return True


def _orientation(a, b, c):
    value = (b[1] - a[1]) * (c[0] - b[0]) - (b[0] - a[0]) * (c[1] - b[1])
    if abs(value) < 1e-12:
        return 0
    return 1 if value > 0 else -1


def _segments_cross(a, b, c, d):
    return (
        _orientation(a, b, c) != _orientation(a, b, d)
        and _orientation(c, d, a) != _orientation(c, d, b)
    )
