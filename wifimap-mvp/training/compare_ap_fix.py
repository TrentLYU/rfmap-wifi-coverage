# -*- coding: utf-8 -*-
"""Isolated AP-transform comparison with fixed v1 weights.

v1 mirrored measurement points for ``x_from_right`` rooms but left the AP in
the raw frame, so room1's AP map / distance channel were on the wrong side.
This script evaluates the *same* v1 checkpoint twice:

* ``legacy``: AP not mirrored (the v1 behaviour);
* ``fixed``:  AP mirrored with the same transform as the points.

Only the AP-dependent inputs change; point splits and weights are identical.

Run from the repository root:

    python -m training.compare_ap_fix ^
        --checkpoint training/runs/v1/best_model.pth ^
        --data-dir data/processed/batches
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .eval_utils import idw_at_label_cells, idw_at_raw_points, metrics, model_predictions
from .realdata import PROJECT_ROOT, ROOM_SPECS, build_scene, resolve_data_dir
from .synthetic import RSSI_MAX, RSSI_MIN
from .unet import UNet

RSSI_SPAN = RSSI_MAX - RSSI_MIN


def grid_masked_metrics(prediction, target, mask):
    weights = mask.clamp(0.0, 1.0)
    denominator = weights.sum().clamp(min=1.0)
    mae = (torch.abs(prediction - target) * weights).sum() / denominator
    rmse = torch.sqrt(((prediction - target) ** 2 * weights).sum() / denominator)
    return float(mae * RSSI_SPAN), float(rmse * RSSI_SPAN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_ROOT / "training" / "runs" / "v1" / "best_model.pth"),
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--v1-metrics", default=str(PROJECT_ROOT / "training" / "runs" / "v1" / "training_metrics.json"))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--fraction", type=float, default=0.3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = UNet(in_channels=config["in_channels"], base=config["base"])
    model.load_state_dict(checkpoint["model"])
    model.eval()

    v1_metrics = {}
    if args.v1_metrics and Path(args.v1_metrics).exists():
        v1_metrics = json.loads(Path(args.v1_metrics).read_text(encoding="utf-8"))

    report = {"checkpoint": str(args.checkpoint), "data_dir": str(data_dir), "batches": {}}
    print(f"checkpoint: {args.checkpoint}")
    print(f"data dir  : {data_dir}")
    print()
    header = (
        f"{'batch':16s} {'AP raw':>14s} {'AP canvas':>14s} "
        f"{'v1(metric)':>10s} {'legacy':>8s} {'fixed':>8s} {'delta':>7s} "
        f"{'IDW cell':>9s} {'IDW raw':>8s}"
    )
    print(header)
    print("-" * len(header))

    for batch_id in ROOM_SPECS:
        legacy_maes = []
        fixed_maes = []
        point_fixed = []
        point_legacy = []
        idw_cell_errors = []
        idw_raw_errors = []
        ap_raw = ap_fixed = None
        for seed in range(args.seeds):
            legacy = build_scene(
                batch_id, data_dir, input_fraction=args.fraction, seed=seed, legacy_ap=True
            )
            fixed = build_scene(
                batch_id, data_dir, input_fraction=args.fraction, seed=seed, legacy_ap=False
            )
            if legacy.meta["input_ids"] != fixed.meta["input_ids"]:
                raise RuntimeError(f"split changed for {batch_id} seed {seed}")
            ap_raw = tuple(legacy.meta["ap_original"])
            ap_fixed = tuple(fixed.meta["ap_canvas"])

            for scene, bucket in ((legacy, legacy_maes), (fixed, fixed_maes)):
                with torch.no_grad():
                    prediction = model(scene.inputs.unsqueeze(0))
                mae, _ = grid_masked_metrics(prediction, scene.target.unsqueeze(0), scene.target_mask.unsqueeze(0))
                bucket.append(mae)

            point_fixed.extend(model_predictions(model, fixed))
            point_legacy.extend(model_predictions(model, legacy))
            idw_cell_errors.extend(row["error"] for row in idw_at_label_cells(fixed))
            idw_raw_errors.extend(row["error"] for row in idw_at_raw_points(fixed))

        legacy_mean = sum(legacy_maes) / len(legacy_maes)
        fixed_mean = sum(fixed_maes) / len(fixed_maes)
        delta = fixed_mean - legacy_mean
        idw_cell = metrics(idw_cell_errors)
        idw_raw = metrics(idw_raw_errors)
        point_fixed_metrics = metrics([row["error"] for row in point_fixed])
        point_legacy_metrics = metrics([row["error"] for row in point_legacy])
        v1_value = (
            v1_metrics.get("real_zero_shot", {}).get(batch_id, {}).get("mae_db")
            if v1_metrics
            else None
        )

        print(
            f"{batch_id:16s} {str(ap_raw):>14s} {str(ap_fixed):>14s} "
            f"{(f'{v1_value:.2f}' if v1_value is not None else '-'):>10s} "
            f"{legacy_mean:8.2f} {fixed_mean:8.2f} {delta:+7.2f} "
            f"{idw_cell['mae_db']:9.2f} {idw_raw['mae_db']:8.2f}"
        )
        report["batches"][batch_id] = {
            "ap_raw": list(ap_raw),
            "ap_canvas_fixed": list(ap_fixed),
            "protocol": "v1 grid masked MAE, 30% input, seeds 0..N",
            "input_points": fixed.meta["input_points"],
            "label_points": fixed.meta["label_points"],
            "v1_metric_mae_db": v1_value,
            "legacy_grid_mae_db": round(legacy_mean, 4),
            "fixed_grid_mae_db": round(fixed_mean, 4),
            "delta_fixed_minus_legacy_db": round(delta, 4),
            "idw_cell_mae_db": idw_cell["mae_db"],
            "idw_raw_mae_db": idw_raw["mae_db"],
            "unet_fixed_point_mae_db": point_fixed_metrics["mae_db"],
            "unet_legacy_point_mae_db": point_legacy_metrics["mae_db"],
            "seeds": args.seeds,
        }

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwritten -> {args.out}")
    return report


if __name__ == "__main__":
    main()
