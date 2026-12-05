# -*- coding: utf-8 -*-
"""Inverse-distance-weighting (IDW) preview grid.

This is a *visualisation baseline only*.  It is deliberately labelled as an
interpolation preview, never as a U-Net prediction.
"""

from __future__ import annotations

import math

import numpy as np

COLOR_SCALE_MIN_DBM = -55.0
COLOR_SCALE_MAX_DBM = -5.0


def rasterize_room_mask(outline, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Ray-casting point-in-polygon test for a whole grid (rows = y)."""
    inside = np.zeros((len(ys), len(xs)), dtype=bool)
    count = len(outline)
    for index in range(count):
        x1, y1 = outline[index]
        x2, y2 = outline[(index + 1) % count]
        if y1 == y2:
            continue
        crosses = (y1 > ys[:, None]) != (y2 > ys[:, None])
        if not crosses.any():
            continue
        intersection = (x2 - x1) * (ys[:, None] - y1) / (y2 - y1) + x1
        inside ^= crosses & (xs[None, :] < intersection)
    return inside


def idw_grid(points, outline, width_m: float, depth_m: float, cell_size_m: float, power: float):
    """Compute an IDW grid over the room bounding box.

    ``points`` is a list of dicts with ``x``, ``y`` and ``rssi_dbm`` (all valid
    measurements).  Cells outside the room outline are ``None``.
    """
    if not points:
        raise ValueError("没有可用的实测点。")
    if not (0.02 <= cell_size_m <= 1.0):
        raise ValueError("cell_size 必须在 0.02 到 1.0 之间。")
    if not (0.5 <= power <= 6.0):
        raise ValueError("IDW 幂必须在 0.5 到 6.0 之间。")

    nx = max(2, int(math.ceil(width_m / cell_size_m)))
    ny = max(2, int(math.ceil(depth_m / cell_size_m)))
    xs = (np.arange(nx) + 0.5) * cell_size_m
    ys = (np.arange(ny) + 0.5) * cell_size_m
    mask = rasterize_room_mask(outline, xs, ys)

    coords = np.array([[float(p["x"]), float(p["y"])] for p in points], dtype=float)
    values = np.array([float(p["rssi_dbm"]) for p in points], dtype=float)

    result = np.full((ny, nx), np.nan, dtype=float)
    exponent = power / 2.0
    for row_index, y in enumerate(ys):
        dx2 = (xs[:, None] - coords[:, 0]) ** 2
        dy2 = (y - coords[:, 1]) ** 2
        distance2 = dx2 + dy2
        weights = 1.0 / np.maximum(distance2, 1e-12) ** exponent
        row_values = (weights * values).sum(axis=1) / weights.sum(axis=1)
        exact = distance2 < 1e-12
        if exact.any():
            cell_index, point_index = np.where(exact)
            row_values[cell_index] = values[point_index]
        result[row_index] = row_values

    result = np.where(mask, result, np.nan)
    flat = [None if math.isnan(value) else round(float(value), 1) for value in result.ravel()]
    return {
        "nx": nx,
        "ny": ny,
        "cell_size_m": cell_size_m,
        "values": [flat[row * nx:(row + 1) * nx] for row in range(ny)],
        "mask": [[1 if mask[row, col] else 0 for col in range(nx)] for row in range(ny)],
        "data_min_dbm": float(np.min(values)),
        "data_max_dbm": float(np.max(values)),
    }
