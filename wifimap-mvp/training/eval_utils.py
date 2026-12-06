# -*- coding: utf-8 -*-
"""Shared evaluation helpers: IDW, model point predictions, metrics."""

from __future__ import annotations

import math

import torch

from .realdata import cell_of
from .synthetic import RSSI_MAX, RSSI_MIN

RSSI_SPAN = RSSI_MAX - RSSI_MIN


def idw_predict_points(input_points, query_points, power: float = 2.0):
    """IDW in physical metres.  Exact hits return the measured value."""
    predictions = []
    for query in query_points:
        numerator = 0.0
        denominator = 0.0
        exact = None
        for point in input_points:
            dx = point["x"] - query["x"]
            dy = point["y"] - query["y"]
            distance2 = dx * dx + dy * dy
            if distance2 < 1e-12:
                exact = point["rssi"]
                break
            weight = 1.0 / distance2 ** (power / 2.0)
            numerator += weight * point["rssi"]
            denominator += weight
        predictions.append(exact if exact is not None else numerator / max(denominator, 1e-12))
    return predictions


def metrics(errors):
    count = len(errors)
    if count == 0:
        return {"n": 0, "mae_db": None, "rmse_db": None}
    mae = sum(abs(value) for value in errors) / count
    rmse = math.sqrt(sum(value * value for value in errors) / count)
    return {"n": count, "mae_db": round(mae, 4), "rmse_db": round(rmse, 4)}


def model_predictions(model, scene):
    """Predict at every label point's grid cell; truth is the raw measured dBm."""
    model.eval()
    with torch.no_grad():
        prediction = model(scene.inputs.unsqueeze(0))[0, 0]
    grid = int(prediction.shape[0])
    rows = []
    for point in scene.labels:
        row, col = cell_of(point, scene.meta["width_m"], scene.meta["depth_m"], grid)
        predicted = RSSI_MIN + float(prediction[row, col]) * RSSI_SPAN
        rows.append(
            {
                "id": point["id"],
                "x": point["x"],
                "y": point["y"],
                "truth": point["rssi"],
                "pred": predicted,
                "error": predicted - point["rssi"],
            }
        )
    return rows


def idw_at_label_cells(scene):
    """IDW queried at the label cells' centres (same locations as the U-Net output)."""
    grid = int(scene.inputs.shape[-1])
    width = scene.meta["width_m"]
    depth = scene.meta["depth_m"]
    queries = []
    for point in scene.labels:
        row, col = cell_of(point, width, depth, grid)
        queries.append(
            {
                "x": (col + 0.5) / grid * width,
                "y": (row + 0.5) / grid * depth,
            }
        )
    predictions = idw_predict_points(scene.input_points, queries)
    rows = []
    for point, predicted in zip(scene.labels, predictions):
        rows.append(
            {
                "id": point["id"],
                "x": point["x"],
                "y": point["y"],
                "truth": point["rssi"],
                "pred": predicted,
                "error": predicted - point["rssi"],
            }
        )
    return rows


def idw_at_raw_points(scene):
    """IDW queried at the measured point coordinates (the 'raw metres' baseline)."""
    predictions = idw_predict_points(scene.input_points, scene.labels)
    rows = []
    for point, predicted in zip(scene.labels, predictions):
        rows.append(
            {
                "id": point["id"],
                "x": point["x"],
                "y": point["y"],
                "truth": point["rssi"],
                "pred": predicted,
                "error": predicted - point["rssi"],
            }
        )
    return rows


def bucket_rows(rows, input_points, threshold_pairs=((0.0, 1.0), (1.0, 2.0), (2.0, float("inf")))):
    """Bucket prediction rows by distance to the nearest input point (metres)."""
    buckets = []
    for low, high in threshold_pairs:
        selected = []
        for row in rows:
            distance = min(
                math.hypot(point["x"] - row["x"], point["y"] - row["y"])
                for point in input_points
            )
            if low <= distance < high:
                selected.append(row)
        label = f"[{low:g},{high:g})" if math.isfinite(high) else f"[{low:g},inf)"
        result = metrics([row["error"] for row in selected])
        result["bucket"] = label
        buckets.append(result)
    return buckets
