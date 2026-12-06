# -*- coding: utf-8 -*-
"""Sampling-density sweep and a contiguous block hold-out.

* 20 seeds per batch and fraction (5/10/20/30% of valid points as input);
* IDW (metres, cell centres) and v1 U-Net zero-shot on the same labels;
* a fixed contiguous block hold-out (right strip) per batch.

Run from the repository root:

    python -m training.density_sweep --checkpoint training/runs/v1/best_model.pth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .eval_utils import idw_predict_points, metrics
from .realdata import PROJECT_ROOT, ROOM_SPECS, build_scene, cell_of, resolve_data_dir
from .synthetic import RSSI_MAX, RSSI_MIN
from .unet import UNet

RSSI_SPAN = RSSI_MAX - RSSI_MIN


def evaluate(model, scene, input_points, label_points):
    grid = int(scene.inputs.shape[-1])
    width = scene.meta["width_m"]
    depth = scene.meta["depth_m"]
    queries = []
    for point in label_points:
        row, col = cell_of(point, width, depth, grid)
        queries.append({"x": (col + 0.5) / grid * width, "y": (row + 0.5) / grid * depth})
    idw_predictions = idw_predict_points(input_points, queries)
    idw_errors = [pred - point["rssi"] for point, pred in zip(label_points, idw_predictions)]

    model.eval()
    with torch.no_grad():
        prediction = model(scene.inputs.unsqueeze(0))[0, 0]
    unet_errors = []
    for point in label_points:
        row, col = cell_of(point, width, depth, grid)
        predicted = RSSI_MIN + float(prediction[row, col]) * RSSI_SPAN
        unet_errors.append(predicted - point["rssi"])
    return idw_errors, unet_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_ROOT / "training" / "runs" / "v1" / "best_model.pth"),
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = UNet(in_channels=config["in_channels"], base=config["base"])
    model.load_state_dict(checkpoint["model"])
    model.eval()

    fractions = (0.05, 0.10, 0.20, 0.30)
    report = {"density": {}, "block_holdout": {}, "data_dir": str(data_dir)}
    print(f"data dir: {data_dir}")
    for batch_id in ROOM_SPECS:
        report["density"][batch_id] = {}
        print(f"\n== {batch_id} ==")
        for fraction in fractions:
            idw_maes = []
            unet_maes = []
            counts = None
            for seed in range(args.seeds):
                scene = build_scene(
                    batch_id, data_dir, input_fraction=fraction, seed=seed, legacy_ap=False
                )
                counts = (scene.meta["input_points"], scene.meta["label_points"])
                idw_errors, unet_errors = evaluate(
                    model, scene, scene.input_points, scene.labels
                )
                idw_maes.append(metrics(idw_errors)["mae_db"])
                unet_maes.append(metrics(unet_errors)["mae_db"])
            idw_mean = sum(idw_maes) / len(idw_maes)
            idw_std = (sum((x - idw_mean) ** 2 for x in idw_maes) / len(idw_maes)) ** 0.5
            unet_mean = sum(unet_maes) / len(unet_maes)
            unet_std = (sum((x - unet_mean) ** 2 for x in unet_maes) / len(unet_maes)) ** 0.5
            paired = sum(u - i for u, i in zip(unet_maes, idw_maes)) / len(idw_maes)
            report["density"][batch_id][f"{int(fraction*100)}%"] = {
                "fraction": fraction,
                "input_points": counts[0],
                "label_points": counts[1],
                "idw_mae_db": round(idw_mean, 3),
                "idw_std_db": round(idw_std, 3),
                "unet_mae_db": round(unet_mean, 3),
                "unet_std_db": round(unet_std, 3),
                "paired_unet_minus_idw_db": round(paired, 3),
                "idw_per_seed": [round(value, 3) for value in idw_maes],
                "unet_per_seed": [round(value, 3) for value in unet_maes],
                "paired_per_seed": [round(u - i, 3) for u, i in zip(unet_maes, idw_maes)],
                "seeds": args.seeds,
            }
            print(
                f"  {int(fraction*100):2d}% input={counts[0]:3d} | "
                f"IDW={idw_mean:5.2f}±{idw_std:4.2f}  U-Net={unet_mean:5.2f}±{unet_std:4.2f}  "
                f"Δ={paired:+.2f} dB"
            )

    # Contiguous block hold-out: right 35% strip.
    print("\n== block hold-out (right 35% strip) ==")
    for batch_id in ROOM_SPECS:
        probe = build_scene(batch_id, data_dir, seed=0)
        width = probe.meta["width_m"]
        cutoff = width * 0.65
        all_ids = [point["id"] for point in probe.labels] + [point["id"] for point in probe.input_points]
        # rebuild with all ids visible: use a 100% input scene to access all points, then split
        scene_all = build_scene(
            batch_id,
            data_dir,
            split={"input_ids": all_ids[: max(3, len(all_ids) - 1)], "label_ids": all_ids[-1:]},
        )
        all_points = scene_all.input_points + scene_all.labels
        outer = [point for point in all_points if point["x"] >= cutoff]
        inner = [point for point in all_points if point["x"] < cutoff]
        if len(outer) < 3 or len(inner) < 5:
            report["block_holdout"][batch_id] = {"skipped": True, "reason": "not enough points"}
            print(f"  {batch_id}: skipped")
            continue
        outer_ids = [point["id"] for point in outer]
        inner_ids = [point["id"] for point in inner]
        scene = build_scene(
            batch_id,
            data_dir,
            split={"input_ids": inner_ids, "label_ids": outer_ids},
        )
        idw_errors, unet_errors = evaluate(model, scene, scene.input_points, scene.labels)
        idw_metrics = metrics(idw_errors)
        unet_metrics = metrics(unet_errors)
        report["block_holdout"][batch_id] = {
            "cutoff_m": round(cutoff, 3),
            "input_points": len(inner),
            "outer_points": len(outer),
            "idw_mae_db": idw_metrics["mae_db"],
            "idw_rmse_db": idw_metrics["rmse_db"],
            "unet_mae_db": unet_metrics["mae_db"],
            "unet_rmse_db": unet_metrics["rmse_db"],
        }
        print(
            f"  {batch_id}: input={len(inner)} outer={len(outer)} | "
            f"IDW={idw_metrics['mae_db']:.2f}  U-Net={unet_metrics['mae_db']:.2f}"
        )

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwritten -> {args.out}")


if __name__ == "__main__":
    main()
