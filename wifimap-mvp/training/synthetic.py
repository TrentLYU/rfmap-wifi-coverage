# -*- coding: utf-8 -*-
"""Synthetic indoor RSSI scenes for U-Net pretraining.

Every scene is generated in a canonical *canvas* frame:

* the room is an axis-aligned rectangle ``[0, width] x [0, depth]``;
* ``x`` grows to the right, ``y`` grows upwards (row 0 is the bottom);
* the grid is always ``GRID x GRID`` cells over the room bounding box, so a
  3.6 m room and a 12.6 m room have the same tensor shape.  The physical scale
  is preserved through the ``distance_to_ap`` channel (metres).

The generator is deterministic for a given ``seed``.  No external data is used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

GRID = 64
RSSI_MIN = -95.0
RSSI_MAX = -10.0
CHANNELS = (
    "room_mask",
    "boundary_map",
    "ap_map",
    "distance_to_ap",
    "sparse_rssi",
    "measurement_mask",
    "furniture_map",
)
IN_CHANNELS = len(CHANNELS)

# Distance-to-AP channel is scaled by this constant (metres) into [0, 1].
DISTANCE_SCALE_M = 15.0
AP_SIGMA_M = 0.7


def normalize_rssi(values: torch.Tensor) -> torch.Tensor:
    return (values - RSSI_MIN) / (RSSI_MAX - RSSI_MIN)


def denormalize_rssi(values: torch.Tensor) -> torch.Tensor:
    return values * (RSSI_MAX - RSSI_MIN) + RSSI_MIN


@dataclass
class Scene:
    inputs: torch.Tensor       # (IN_CHANNELS, G, G)
    target: torch.Tensor       # (1, G, G), normalized, valid only where mask=1
    target_mask: torch.Tensor  # (1, G, G), 1 where a real label exists
    meta: dict


def _grid_coords(width: float, depth: float, grid: int):
    xs = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * width
    ys = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * depth
    x = xs.unsqueeze(0).expand(grid, grid)
    y = ys.unsqueeze(1).expand(grid, grid)
    return x, y


def _base_channels(x, y, ap_x, ap_y, grid, furniture):
    ones = torch.ones(grid, grid, dtype=torch.float32)
    boundary = torch.zeros(grid, grid, dtype=torch.float32)
    boundary[0, :] = 1.0
    boundary[-1, :] = 1.0
    boundary[:, 0] = 1.0
    boundary[:, -1] = 1.0
    distance = torch.sqrt((x - ap_x) ** 2 + (y - ap_y) ** 2)
    ap_map = torch.exp(-(distance ** 2) / (2.0 * AP_SIGMA_M ** 2))
    distance_channel = (distance / DISTANCE_SCALE_M).clamp(0.0, 1.0)
    return ones, boundary, ap_map, distance_channel, distance



def _idw_field(px, py, values, x, y, grid, power: float = 2.0):
    """IDW grid from visible points (dBm)."""
    if px.numel() == 0:
        return torch.zeros(grid, grid, dtype=torch.float32)
    coords_x = px.view(1, 1, -1)
    coords_y = py.view(1, 1, -1)
    dx = x.unsqueeze(-1) - coords_x
    dy = y.unsqueeze(-1) - coords_y
    distance2 = (dx * dx + dy * dy).clamp(min=1e-12)
    weights = 1.0 / distance2 ** (power / 2.0)
    return (weights * values.view(1, 1, -1)).sum(dim=-1) / weights.sum(dim=-1)


def _physical_field(px, py, values, x, y, grid, ap_x, ap_y, exponent: float = 2.0):
    """Path loss + IDW residual baseline (dBm)."""
    if px.numel() == 0:
        return torch.zeros(grid, grid, dtype=torch.float32)
    d_grid = torch.sqrt((x - ap_x) ** 2 + (y - ap_y) ** 2).clamp(min=1.0)
    h_grid = -10.0 * exponent * torch.log10(d_grid)
    d_points = torch.sqrt((px - ap_x) ** 2 + (py - ap_y) ** 2).clamp(min=1.0)
    h_points = -10.0 * exponent * torch.log10(d_points)
    offsets = torch.sort(values - h_points).values
    mid = len(offsets) // 2
    intercept = offsets[mid] if len(offsets) % 2 else 0.5 * (offsets[mid - 1] + offsets[mid])
    base = h_grid + intercept
    residuals = values - (h_points + intercept)
    return base + _idw_field(px, py, residuals, x, y, grid)
def make_scene(seed: int, grid: int = GRID, points_range=(8, 100), feature_fusion: bool = False, l_shape: bool = False) -> Scene:
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)

    width = rng.uniform(3.5, 13.0)
    depth = rng.uniform(3.0, 12.0)
    x, y = _grid_coords(width, depth, grid)

    ap_x = rng.uniform(0.3, width - 0.3)
    ap_y = rng.uniform(0.3, depth - 0.3)

    room_mask, boundary, ap_map, distance_channel, distance = _base_channels(
        x, y, ap_x, ap_y, grid, None
    )

    if l_shape:
        corner = rng.randint(0, 3)
        cut_w = rng.uniform(0.25, 0.45) * width
        cut_d = rng.uniform(0.25, 0.45) * depth
        if corner == 0:
            cut = (x < cut_w) & (y < cut_d)
        elif corner == 1:
            cut = (x > width - cut_w) & (y < cut_d)
        elif corner == 2:
            cut = (x < cut_w) & (y > depth - cut_d)
        else:
            cut = (x > width - cut_w) & (y > depth - cut_d)
        room_mask = 1.0 - cut.float()
        padded = F.pad(room_mask.view(1, 1, grid, grid), (1, 1, 1, 1), value=0.0)
        neighbour = F.max_pool2d(padded, 3, stride=1, padding=0).view(grid, grid)
        boundary = (room_mask - neighbour).clamp(0.0, 1.0)

    # Log-distance path loss with randomised parameters.
    distance = distance.clamp(min=0.3)
    pl0 = rng.uniform(38.0, 46.0)
    exponent = rng.uniform(2.0, 3.6)
    shadow = rng.uniform(-4.0, 4.0)
    rssi = 20.0 - (pl0 + 10.0 * exponent * torch.log10(distance)) + shadow

    # Smooth large-scale variation (walls / multi-path stand-in).
    for _ in range(3):
        amplitude = rng.uniform(0.5, 2.0)
        fx = rng.randint(1, 3)
        fy = rng.randint(1, 3)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        rssi = rssi + amplitude * torch.sin(2.0 * math.pi * (fx * x / width + fy * y / depth) + phase)

    # 0–3 furniture rectangles with extra attenuation.
    furniture = torch.zeros(grid, grid, dtype=torch.float32)
    for _ in range(rng.randint(0, 3)):
        fw = rng.uniform(0.4, 2.5)
        fh = rng.uniform(0.4, 2.5)
        x0 = rng.uniform(0.0, max(0.0, width - fw))
        y0 = rng.uniform(0.0, max(0.0, depth - fh))
        mask = ((x >= x0) & (x <= x0 + fw) & (y >= y0) & (y <= y0 + fh)).float()
        furniture = torch.clamp(furniture + mask, 0.0, 1.0)
        rssi = rssi - mask * rng.uniform(3.0, 7.0)

    rssi = rssi + torch.randn(grid, grid, generator=generator) * rng.uniform(0.4, 1.2)
    rssi = rssi.clamp(RSSI_MIN + 1.0, RSSI_MAX - 1.0)

    # Sparse measurement set: default 8–100 points; L-shaped scenes sample only inside.
    count = rng.randint(int(points_range[0]), int(points_range[1]))
    if l_shape:
        valid = room_mask.view(-1) > 0.5
        count = max(1, min(count, int(valid.sum()) - 1))
        indices = torch.multinomial(valid.float(), count, replacement=False, generator=generator)
    else:
        indices = torch.randperm(grid * grid, generator=generator)[:count]
    measurement_mask = torch.zeros(grid * grid, dtype=torch.float32)
    measurement_mask[indices] = 1.0
    measurement_mask = measurement_mask.view(grid, grid)

    normalized = normalize_rssi(rssi) * room_mask
    sparse = normalized * measurement_mask
    target = normalized.unsqueeze(0)
    target_mask = room_mask.unsqueeze(0)

    channels = [
        room_mask,
        boundary,
        ap_map,
        distance_channel,
        sparse,
        measurement_mask,
        furniture,
    ]
    if feature_fusion:
        rows = indices // grid
        cols = indices % grid
        px = (cols.float() + 0.5) / grid * width
        py = (rows.float() + 0.5) / grid * depth
        values = rssi[rows, cols]
        idw_db = _idw_field(px, py, values, x, y, grid) * room_mask
        physical_db = _physical_field(px, py, values, x, y, grid, ap_x, ap_y) * room_mask
        channels.append(normalize_rssi(idw_db))
        channels.append(normalize_rssi(physical_db))

    inputs = torch.stack(channels, dim=0)

    meta = {
        "kind": "synthetic",
        "seed": seed,
        "width_m": round(width, 3),
        "depth_m": round(depth, 3),
        "ap": [round(ap_x, 3), round(ap_y, 3)],
        "points": int(count),
        "pl0": round(pl0, 3),
        "exponent": round(exponent, 3),
        "shadow_db": round(shadow, 3),
        "feature_fusion": bool(feature_fusion),
        "l_shape": bool(l_shape),
        "channels": int(inputs.shape[0]),
    }
    return Scene(inputs=inputs, target=target, target_mask=target_mask, meta=meta)


def make_scenes(seeds, grid: int = GRID, points_range=(8, 100), feature_fusion: bool = False, l_shape: bool = False):
    return [
        make_scene(seed, grid=grid, points_range=points_range, feature_fusion=feature_fusion, l_shape=l_shape)
        for seed in seeds
    ]
