# -*- coding: utf-8 -*-
"""Zero-shot evaluation of the 9-channel feature-fusion pretraining (v2).

Compares v1 (7 channels, sigmoid), v2 (9 channels, physical base + residual),
IDW, physical+IDW residual and the 50/50 blend on the same K splits.

    python -m training.v2_eval
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from .binning import bin_index, bin_metrics
from .budget_eval import path_residual_predict, split_k
from .eval_utils import idw_predict_points, metrics
from .fair_compare import unet_errors
from .realdata import PROJECT_ROOT, ROOM_SPECS, build_scene, cell_of, load_points, resolve_data_dir, to_canvas
from .unet import UNet


def load_model(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = UNet(
        in_channels=int(config.get("in_channels", 7)),
        base=config.get("base", 16),
        residual=bool(config.get("residual", False)),
        base_channel=config.get("base_channel"),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-checkpoint", default=str(PROJECT_ROOT / "training" / "runs" / "v1" / "best_model.pth"))
    parser.add_argument("--v2-checkpoint", default=str(PROJECT_ROOT / "training" / "runs" / "v2_fusion" / "best_model.pth"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "training" / "runs_opt_v2"))
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    v1, v1_config = load_model(Path(args.v1_checkpoint))
    v2, v2_config = load_model(Path(args.v2_checkpoint))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "v1_checkpoint": str(args.v1_checkpoint),
        "v2_checkpoint": str(args.v2_checkpoint),
        "v2_config": v2_config,
        "ks": [3, 5, 8],
        "batches": {},
    }
    rows_csv = []
    methods = ("idw", "path_residual", "blend", "v1", "v2")
    for room, spec in ROOM_SPECS.items():
        width = float(spec["width_m"])
        depth = float(spec["depth_m"])
        points = to_canvas(load_points(data_dir / spec["file"]), width, spec["x_from_right"])
        report["batches"][room] = {"points": len(points), "k": {}}
        print(f"\n== {room}: {len(points)} points ==")
        for k in (3, 5, 8):
            if k >= len(points):
                continue
            per_method = {name: [] for name in methods}
            for seed in range(20):
                input_ids, label_ids = split_k(len(points), k, seed)
                split = {"input_ids": input_ids, "label_ids": label_ids}
                scene_v2 = build_scene(
                    room, data_dir, split=split, add_idw=True, base_mode="idw_physical"
                )
                scene_v1 = build_scene(room, data_dir, split=split)
                labels = scene_v2.labels
                queries = []
                for point in labels:
                    row, col = cell_of(point, width, depth, 64)
                    queries.append({"x": (col + 0.5) / 64 * width, "y": (row + 0.5) / 64 * depth})
                truths = [point["rssi"] for point in labels]
                idw = idw_predict_points(scene_v2.input_points, queries)
                physical = path_residual_predict(
                    scene_v2.input_points, queries, (scene_v2.meta["ap_canvas"][0], scene_v2.meta["ap_canvas"][1])
                )
                blend = [0.5 * a + 0.5 * b for a, b in zip(idw, physical)]
                _, v1_rows = unet_errors(v1, scene_v1, labels)
                _, v2_rows = unet_errors(v2, scene_v2, labels)
                predictions = {
                    "idw": idw,
                    "path_residual": physical,
                    "blend": blend,
                    "v1": [row["pred"] for row in v1_rows],
                    "v2": [row["pred"] for row in v2_rows],
                }
                for method, values in predictions.items():
                    errs = [pred - truth for pred, truth in zip(values, truths)]
                    levels = bin_metrics(truths, values)
                    per_method[method].append(
                        {
                            "mae_db": metrics(errs)["mae_db"],
                            "rmse_db": metrics(errs)["rmse_db"],
                            "bin_accuracy": levels["accuracy"],
                            "ordinal_mae": levels["ordinal_mae"],
                        }
                    )
                    if method in ("v1", "v2", "blend"):
                        for point, truth, prediction in zip(labels, truths, values):
                            rows_csv.append(
                                {
                                    "room": room,
                                    "K": k,
                                    "seed": seed,
                                    "method": method,
                                    "point_id": point["id"],
                                    "truth_dbm": round(truth, 4),
                                    "pred_dbm": round(prediction, 4),
                                    "error_db": round(prediction - truth, 4),
                                    "true_bin": bin_index(truth),
                                    "pred_bin": bin_index(prediction),
                                }
                            )
            summary = {
                method: {
                    key: round(sum(item[key] for item in items) / len(items), 4)
                    for key in ("mae_db", "rmse_db", "bin_accuracy", "ordinal_mae")
                }
                for method, items in per_method.items()
            }
            summary["paired_v2_minus_v1"] = round(
                sum(v["mae_db"] - b["mae_db"] for v, b in zip(per_method["v2"], per_method["v1"]))
                / len(per_method["v1"]),
                4,
            )
            report["batches"][room]["k"][str(k)] = summary
            print(
                f"  K={k}: IDW={summary['idw']['mae_db']:.2f}  v1={summary['v1']['mae_db']:.2f}  "
                f"v2={summary['v2']['mae_db']:.2f}  blend={summary['blend']['mae_db']:.2f}  "
                f"Δ(v2-v1)={summary['paired_v2_minus_v1']:+.2f}"
            )

    (out_dir / "E7_v2_zero_shot.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "E7_v2_per_point.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)
    print(f"written -> {out_dir / 'E7_v2_zero_shot.json'}  ({len(rows_csv)} rows)")


if __name__ == "__main__":
    main()
