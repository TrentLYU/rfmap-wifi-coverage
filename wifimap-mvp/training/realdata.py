# -*- coding: utf-8 -*-
"""Real WiFiMap batches converted to the canonical canvas frame.

Coordinate fix (v1.1)
---------------------
The v1 code flipped measurement points for ``x_from_right`` rooms but left the
AP in the original measurement frame.  Both the points and the AP now go
through the *same* ``to_canvas_point`` transform, so for room 1 batch 1 the AP
``(0.9, 6.0)`` becomes ``(11.743, 6.0)`` in canvas coordinates.

The raw AP and the transformed AP are both recorded in ``scene.meta``.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .synthetic import (
    AP_SIGMA_M,
    DISTANCE_SCALE_M,
    GRID,
    RSSI_MAX,
    RSSI_MIN,
    normalize_rssi,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ROOM_SPECS = {
    "room1_batch1": {
        "room": "room1",
        "width_m": 12.643,
        "depth_m": 11.737,
        "x_from_right": True,
        "ap": (0.9, 6.0),
        "file": "room1_batch1.csv",
        "ap_status": "user-confirmed",
        "axis_status": "assumed:x-from-right",
    },
    "room1_batch2": {
        "room": "room1",
        "width_m": 12.643,
        "depth_m": 11.737,
        "x_from_right": True,
        "ap": (11.0, 12.0),
        "file": "room1_batch2.csv",
        "ap_status": "unverified:workbook-label",
        "axis_status": "assumed:x-from-right",
    },
    "room1_batch3": {
        "room": "room1",
        "width_m": 12.643,
        "depth_m": 11.737,
        "x_from_right": True,
        "ap": (9.0, 0.0),
        "file": "room1_batch3.csv",
        "ap_status": "unverified:workbook-label",
        "axis_status": "assumed:x-from-right",
    },
    "room2_batch1": {
        "room": "room2",
        "width_m": 3.61,
        "depth_m": 5.74,
        "x_from_right": False,
        "ap": (0.5, 4.96),
        "file": "room2_batch1.csv",
        "ap_status": "user-confirmed",
        "axis_status": "user-confirmed:x-from-left",
    },
}


def resolve_data_dir(explicit: str | Path | None = None) -> Path:
    """Find the batch CSV directory.

    Accepts an explicit path (``--data-dir``), otherwise tries the packaged
    review layout ``data/batches`` first and the full project layout
    ``data/processed/batches`` second.
    """
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"data directory does not exist: {path}")
        return path
    for candidate in (
        PROJECT_ROOT / "data" / "batches",
        PROJECT_ROOT / "data" / "processed" / "batches",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "no batch directory found (expected data/batches or data/processed/batches)"
    )


@dataclass
class RealScene:
    inputs: torch.Tensor
    target: torch.Tensor
    target_mask: torch.Tensor
    meta: dict
    labels: list = field(default_factory=list)
    input_points: list = field(default_factory=list)


def load_points(csv_path: Path):
    """Load points with stable row IDs (0-based).  No value is modified."""
    points = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_id, row in enumerate(csv.DictReader(handle)):
            try:
                points.append(
                    {
                        "id": row_id,
                        "x": float(row["x_m"]),
                        "y": float(row["y_m"]),
                        "rssi": float(row["rssi_dbm"]),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return points


def to_canvas_point(point, width_m: float, x_from_right: bool):
    x = width_m - point["x"] if x_from_right else point["x"]
    return {"id": point.get("id"), "x": x, "y": point["y"], "rssi": point["rssi"]}


def to_canvas(points, width_m: float, x_from_right: bool):
    return [to_canvas_point(point, width_m, x_from_right) for point in points]


def transform_ap(ap, width_m: float, x_from_right: bool):
    """Apply the *same* mirror transform to the AP as to the measurement points."""
    ap_x, ap_y = float(ap[0]), float(ap[1])
    return (width_m - ap_x if x_from_right else ap_x, ap_y)


def split_ids(n_points: int, input_fraction: float, seed: int):
    """Split point IDs into input / label sets using a reproducible shuffle."""
    rng = random.Random(seed)
    order = list(range(n_points))
    rng.shuffle(order)
    n_input = max(3, int(round(n_points * input_fraction)))
    n_input = min(n_input, max(3, n_points - 2))
    return sorted(order[:n_input]), sorted(order[n_input:])


def _cell_index(value: float, size_m: float, grid: int) -> int:
    index = int(value / size_m * grid)
    return max(0, min(grid - 1, index))


def cell_of(point, width_m: float, depth_m: float, grid: int) -> tuple[int, int]:
    """Grid cell (row, col) containing a point in canvas coordinates."""
    row = _cell_index(float(point["y"]), depth_m, grid)
    col = _cell_index(float(point["x"]), width_m, grid)
    return row, col


def idw_grid_values(input_points, width_m: float, depth_m: float, grid: int, power: float = 2.0):
    """Full-grid IDW (dBm) at cell centres from the input points."""
    if not input_points:
        return torch.zeros(grid, grid, dtype=torch.float32)
    xs = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * width_m
    ys = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * depth_m
    x = xs.unsqueeze(0).expand(grid, grid)
    y = ys.unsqueeze(1).expand(grid, grid)
    coords = torch.tensor([[p["x"], p["y"]] for p in input_points], dtype=torch.float32)
    values = torch.tensor([p["rssi"] for p in input_points], dtype=torch.float32)
    dx = x.unsqueeze(-1) - coords[:, 0]
    dy = y.unsqueeze(-1) - coords[:, 1]
    raw_distance2 = dx * dx + dy * dy
    exact = raw_distance2 < 1e-12
    distance2 = raw_distance2.clamp(min=1e-12)
    weights = 1.0 / distance2 ** (power / 2.0)
    prediction = (weights * values).sum(dim=-1) / weights.sum(dim=-1)
    if bool(exact.any()):
        first = exact.float().argmax(dim=-1)
        prediction = torch.where(exact.any(dim=-1), values[first], prediction)
    return prediction


def path_residual_grid_values(input_points, width_m: float, depth_m: float, grid: int, ap, exponent: float = 2.0):
    """Full-grid path-loss + IDW-residual baseline (dBm)."""
    if not input_points:
        return torch.zeros(grid, grid, dtype=torch.float32)
    xs = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * width_m
    ys = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * depth_m
    x = xs.unsqueeze(0).expand(grid, grid)
    y = ys.unsqueeze(1).expand(grid, grid)
    distance_grid = torch.sqrt((x - float(ap[0])) ** 2 + (y - float(ap[1])) ** 2)
    h_grid = -10.0 * exponent * torch.log10(distance_grid.clamp(min=1.0))

    coords = torch.tensor([[p["x"], p["y"]] for p in input_points], dtype=torch.float32)
    values = torch.tensor([p["rssi"] for p in input_points], dtype=torch.float32)
    distance_points = torch.sqrt(
        (coords[:, 0] - float(ap[0])) ** 2 + (coords[:, 1] - float(ap[1])) ** 2
    )
    h_points = -10.0 * exponent * torch.log10(distance_points.clamp(min=1.0))
    offsets = torch.sort(values - h_points).values
    mid = len(offsets) // 2
    intercept = offsets[mid] if len(offsets) % 2 else 0.5 * (offsets[mid - 1] + offsets[mid])

    base_grid = h_grid + intercept
    residual_points = [
        {"x": point["x"], "y": point["y"], "rssi": float(values[i] - (h_points[i] + intercept))}
        for i, point in enumerate(input_points)
    ]
    residual_grid = idw_grid_values(residual_points, width_m, depth_m, grid)
    return base_grid + residual_grid


def build_scene(
    batch_id: str,
    data_dir: Path,
    grid: int = GRID,
    input_fraction: float = 0.3,
    seed: int = 0,
    split: dict | None = None,
    legacy_ap: bool = False,
    add_idw: bool = False,
    rssi_overrides: dict | None = None,
    base_mode: str = "idw",
) -> RealScene:
    """Build a 64x64 scene.

    ``split`` may provide explicit ``input_ids`` / ``label_ids``.  Otherwise a
    seeded random split is used.  ``legacy_ap=True`` reproduces the v1 bug
    (AP not mirrored) for the isolated before/after comparison only.
    """
    spec = ROOM_SPECS[batch_id]
    csv_path = data_dir / spec["file"]
    if not csv_path.exists():
        raise FileNotFoundError(f"missing batch CSV: {csv_path}")

    width = float(spec["width_m"])
    depth = float(spec["depth_m"])
    x_from_right = bool(spec["x_from_right"])
    raw_points = load_points(csv_path)
    if len(raw_points) < 5:
        raise ValueError(f"batch {batch_id} has too few points")
    points = to_canvas(raw_points, width, x_from_right)

    if split is None:
        input_ids, label_ids = split_ids(len(points), input_fraction, seed)
    else:
        input_ids = sorted(int(value) for value in split.get("input_ids", []))
        label_ids = sorted(int(value) for value in split.get("label_ids", []))
    input_set = set(input_ids)
    label_set = set(label_ids)
    overlap = input_set & label_set
    if overlap:
        raise ValueError(f"input and label IDs overlap: {sorted(overlap)}")
    if not input_ids or not label_ids:
        raise ValueError("both input_ids and label_ids must be non-empty")

    ap_original = (float(spec["ap"][0]), float(spec["ap"][1]))
    ap_canvas = (
        (ap_original[0], ap_original[1])
        if legacy_ap
        else transform_ap(ap_original, width, x_from_right)
    )
    ap_x = min(max(ap_canvas[0], 0.0), width)
    ap_y = min(max(ap_canvas[1], 0.0), depth)

    room_mask = torch.ones(grid, grid, dtype=torch.float32)
    boundary = torch.zeros(grid, grid, dtype=torch.float32)
    boundary[0, :] = 1.0
    boundary[-1, :] = 1.0
    boundary[:, 0] = 1.0
    boundary[:, -1] = 1.0

    xs = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * width
    ys = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * depth
    x = xs.unsqueeze(0).expand(grid, grid)
    y = ys.unsqueeze(1).expand(grid, grid)
    distance = torch.sqrt((x - ap_x) ** 2 + (y - ap_y) ** 2)
    ap_map = torch.exp(-(distance ** 2) / (2.0 * AP_SIGMA_M ** 2))
    distance_channel = (distance / DISTANCE_SCALE_M).clamp(0.0, 1.0)

    sparse = torch.zeros(grid, grid, dtype=torch.float32)
    measurement_mask = torch.zeros(grid, grid, dtype=torch.float32)
    target = torch.zeros(grid, grid, dtype=torch.float32)
    target_mask = torch.zeros(grid, grid, dtype=torch.float32)

    used_cells = {}
    collisions = []
    out_of_range = []
    labels = []
    input_points = []
    for point in points:
        row = _cell_index(point["y"], depth, grid)
        col = _cell_index(point["x"], width, grid)
        cell = (row, col)
        is_input = point["id"] in input_set
        is_label = point["id"] in label_set
        if not (is_input or is_label):
            continue
        if cell in used_cells:
            other = used_cells[cell]
            if other["role"] != ("input" if is_input else "label"):
                collisions.append(
                    {
                        "cell": [row, col],
                        "kept": other,
                        "dropped": {"id": point["id"], "role": "input" if is_input else "label"},
                    }
                )
                continue
        normalized = float(
            normalize_rssi(
                torch.tensor(
                    rssi_overrides.get(point["id"], point["rssi"])
                    if rssi_overrides
                    else point["rssi"],
                    dtype=torch.float32,
                )
            )
        )
        if normalized < 0.0 or normalized > 1.0:
            out_of_range.append({"id": point["id"], "rssi": point["rssi"], "normalized": normalized})
        used_cells[cell] = {"id": point["id"], "role": "input" if is_input else "label"}
        effective_rssi = (
            rssi_overrides.get(point["id"], point["rssi"]) if rssi_overrides else point["rssi"]
        )
        if is_input:
            sparse[row, col] = normalized
            measurement_mask[row, col] = 1.0
            input_points.append(
                {"id": point["id"], "x": point["x"], "y": point["y"], "rssi": effective_rssi}
            )
        else:
            target[row, col] = normalized
            target_mask[row, col] = 1.0
            labels.append(
                {"id": point["id"], "x": point["x"], "y": point["y"], "rssi": effective_rssi}
            )

    furniture = torch.zeros(grid, grid, dtype=torch.float32)
    channels = [room_mask, boundary, ap_map, distance_channel, sparse, measurement_mask, furniture]
    if add_idw:
        if base_mode == "idw":
            base_db = idw_grid_values(input_points, width, depth, grid)
            channels.append(normalize_rssi(base_db))
        elif base_mode == "path_residual":
            base_db = path_residual_grid_values(input_points, width, depth, grid, (ap_x, ap_y))
            channels.append(normalize_rssi(base_db))
        elif base_mode == "idw_physical":
            # Feature-level fusion: the network sees IDW and the physical base separately.
            idw_db = idw_grid_values(input_points, width, depth, grid)
            physical_db = path_residual_grid_values(input_points, width, depth, grid, (ap_x, ap_y))
            channels.append(normalize_rssi(idw_db))
            channels.append(normalize_rssi(physical_db))
        else:
            raise ValueError(f"unknown base_mode: {base_mode}")
    inputs = torch.stack(channels, dim=0)
    over_depth = [p for p in points if p["y"] > depth + 1e-9]
    meta = {
        "kind": "real",
        "batch_id": batch_id,
        "room": spec["room"],
        "width_m": width,
        "depth_m": depth,
        "x_from_right": x_from_right,
        "axis_status": spec["axis_status"],
        "ap_status": spec["ap_status"],
        "ap_original": list(ap_original),
        "ap_canvas": [round(ap_canvas[0], 6), round(ap_canvas[1], 6)],
        "ap_used_for_channels": [round(ap_x, 6), round(ap_y, 6)],
        "legacy_ap": legacy_ap,
        "points": len(points),
        "input_ids": [p["id"] for p in input_points],
        "label_ids": [p["id"] for p in labels],
        "input_points": len(input_points),
        "label_points": len(labels),
        "channels": int(inputs.shape[0]),
        "add_idw": bool(add_idw),
        "base_mode": base_mode,
        "collisions": collisions,
        "out_of_range_rssi": out_of_range,
        "points_beyond_depth": len(over_depth),
        "seed": seed,
    }
    return RealScene(
        inputs=inputs,
        target=target.unsqueeze(0),
        target_mask=target_mask.unsqueeze(0),
        meta=meta,
        labels=labels,
        input_points=input_points,
    )
