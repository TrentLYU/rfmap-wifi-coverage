# -*- coding: utf-8 -*-
"""Optional 9-channel U-Net inference for the web preview.

The model is loaded lazily on the first request.  Torch is not installed in the
backend venv; it lives in the host Python's site-packages, so this module adds
that directory to ``sys.path`` before importing torch.  This is the same
interpreter version (3.14) and the CPU build.

The model is v2_fusion: 9 input channels, physical base + residual head,
trained on synthetic 3-8 point L-shaped scenes.  It is an experiment; the
default preview remains IDW.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .interpolation import rasterize_room_mask

GRID = 64
RSSI_MIN = -95.0
RSSI_MAX = -10.0
AP_SIGMA_M = 0.7
DISTANCE_SCALE_M = 15.0
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "training" / "runs" / "v2_fusion" / "best_model.pth"
MAX_MODEL_POINTS = 8

_model = None
_torch = None
_F = None


def _ensure_torch():
    global _torch, _F
    if _torch is not None:
        return
    base = Path(sys.base_prefix)
    candidates = [
        base / "Lib" / "site-packages",
        Path(sys.executable).resolve().parents[1] / "Lib" / "site-packages",
    ]
    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.append(str(candidate))
    import torch
    import torch.nn.functional as functional

    _torch = torch
    _F = functional


def _load_model():
    global _model
    if _model is not None:
        return _model
    _ensure_torch()
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from training.unet import UNet

    torch = _torch
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = UNet(
        in_channels=int(config.get("in_channels", 9)),
        base=config.get("base", 16),
        residual=True,
        base_channel=config.get("base_channel", 8),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    _model = model
    return model


def available() -> bool:
    return MODEL_PATH.exists()


def _idw(px, py, values, x, y):
    if len(px) == 0:
        return np.zeros((GRID, GRID), dtype=np.float32)
    dx = x[..., None] - px[None, None, :]
    dy = y[..., None] - py[None, None, :]
    distance2 = np.maximum(dx * dx + dy * dy, 1e-12)
    weights = 1.0 / distance2
    return (weights * values[None, None, :]).sum(axis=-1) / weights.sum(axis=-1)


def _physical(px, py, values, x, y, ap_x, ap_y):
    if len(px) == 0:
        return np.zeros((GRID, GRID), dtype=np.float32)
    d_grid = np.maximum(np.sqrt((x - ap_x) ** 2 + (y - ap_y) ** 2), 1.0)
    h_grid = -20.0 * np.log10(d_grid)
    d_points = np.maximum(np.sqrt((px - ap_x) ** 2 + (py - ap_y) ** 2), 1.0)
    h_points = -20.0 * np.log10(d_points)
    intercept = float(np.median(values - h_points))
    residuals = values - (h_points + intercept)
    return h_grid + intercept + _idw(px, py, residuals, x, y)


def _boundary(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.float32), 1, mode="constant")
    neighbour = np.maximum.reduce(
        [
            padded[0:-2, 0:-2], padded[0:-2, 1:-1], padded[0:-2, 2:],
            padded[1:-1, 0:-2], padded[1:-1, 1:-1], padded[1:-1, 2:],
            padded[2:, 0:-2], padded[2:, 1:-1], padded[2:, 2:],
        ]
    )
    return np.clip(mask.astype(np.float32) - neighbour, 0.0, 1.0)


def _select_points(points, limit=MAX_MODEL_POINTS):
    """Deterministic farthest-point subset to match the 3-8 point training budget."""
    if len(points) <= limit:
        return list(points)
    selected = [points[0]]
    remaining = list(points[1:])
    while remaining and len(selected) < limit:
        def min_distance(candidate):
            return min(
                (candidate["x"] - chosen["x"]) ** 2 + (candidate["y"] - chosen["y"]) ** 2
                for chosen in selected
            )
        best = max(remaining, key=min_distance)
        selected.append(best)
        remaining.remove(best)
    return selected


def predict_grid(points, room_info, ap_x, ap_y, cell_size_m):
    """Return a preview-grid dict (raw user frame) with U-Net values."""
    _ensure_torch()
    torch = _torch
    model = _load_model()

    width = float(room_info["width_m"])
    depth = float(room_info["depth_m"])
    x_from_right = bool(room_info.get("x_from_right", False))
    outline_raw = [(float(x), float(y)) for x, y in room_info["outline"]]
    outline_canvas = [
        (width - x if x_from_right else x, y) for x, y in outline_raw
    ]

    def to_canvas_x(value):
        return width - float(value) if x_from_right else float(value)

    selected_points = _select_points(points)
    canvas_points = [
        (to_canvas_x(point["x"]), float(point["y"]), float(point["rssi_dbm"]))
        for point in selected_points
    ]
    canvas_ap = (to_canvas_x(ap_x), float(ap_y))

    xs = (np.arange(GRID, dtype=np.float32) + 0.5) / GRID * width
    ys = (np.arange(GRID, dtype=np.float32) + 0.5) / GRID * depth
    x, y = np.meshgrid(xs, ys)
    mask = rasterize_room_mask(outline_canvas, xs, ys)

    px = np.array([p[0] for p in canvas_points], dtype=np.float32)
    py = np.array([p[1] for p in canvas_points], dtype=np.float32)
    pv = np.array([p[2] for p in canvas_points], dtype=np.float32)
    apx, apy = canvas_ap

    distance = np.sqrt((x - apx) ** 2 + (y - apy) ** 2)
    ap_map = np.exp(-(distance ** 2) / (2.0 * AP_SIGMA_M ** 2))
    distance_channel = np.clip(distance / DISTANCE_SCALE_M, 0.0, 1.0)

    sparse = np.zeros((GRID, GRID), dtype=np.float32)
    measurement = np.zeros((GRID, GRID), dtype=np.float32)
    for point_x, point_y, value in canvas_points:
        col = min(GRID - 1, max(0, int(point_x / width * GRID)))
        row = min(GRID - 1, max(0, int(point_y / depth * GRID)))
        sparse[row, col] = (value - RSSI_MIN) / (RSSI_MAX - RSSI_MIN)
        measurement[row, col] = 1.0

    idw_db = _idw(px, py, pv, x, y) * mask
    physical_db = _physical(px, py, pv, x, y, apx, apy) * mask

    def normalize(values):
        return (values - RSSI_MIN) / (RSSI_MAX - RSSI_MIN)

    channels = [
        mask.astype(np.float32),
        _boundary(mask),
        ap_map.astype(np.float32),
        distance_channel.astype(np.float32),
        sparse,
        measurement,
        np.zeros((GRID, GRID), dtype=np.float32),
        normalize(idw_db),
        normalize(physical_db),
    ]
    tensor = torch.from_numpy(np.stack(channels, axis=0)).unsqueeze(0).float()
    with torch.no_grad():
        prediction = model(tensor)[0, 0].cpu().numpy()
    prediction = prediction * (RSSI_MAX - RSSI_MIN) + RSSI_MIN
    prediction = np.where(mask, prediction, np.nan)

    if x_from_right:
        prediction = np.flip(prediction, axis=1).copy()

    # Resample the 64x64 canvas to the preview grid (cell_size_m).
    nx = max(2, int(np.ceil(width / cell_size_m)))
    ny = max(2, int(np.ceil(depth / cell_size_m)))
    tensor = torch.from_numpy(np.nan_to_num(prediction, nan=0.0)).unsqueeze(0).unsqueeze(0)
    resized = _F.interpolate(tensor, size=(ny, nx), mode="bilinear", align_corners=False)
    values = resized[0, 0].numpy()

    preview_xs = (np.arange(nx) + 0.5) * cell_size_m
    preview_ys = (np.arange(ny) + 0.5) * cell_size_m
    preview_mask = rasterize_room_mask(outline_raw, preview_xs, preview_ys)
    values = np.where(preview_mask, values, np.nan)

    flat = [
        None if np.isnan(value) else round(float(value), 1)
        for value in values.ravel()
    ]
    return {
        "nx": nx,
        "ny": ny,
        "cell_size_m": cell_size_m,
        "input_points": len(selected_points),
        "max_input_points": MAX_MODEL_POINTS,
        "values": [flat[row * nx:(row + 1) * nx] for row in range(ny)],
        "mask": [[1 if preview_mask[row, col] else 0 for col in range(nx)] for row in range(ny)],
        "data_min_dbm": float(np.nanmin(values)),
        "data_max_dbm": float(np.nanmax(values)),
    }
