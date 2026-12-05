# -*- coding: utf-8 -*-
"""E2: evaluate the 3-8 point pretrained model against v1 on the same K splits.

Protocol is identical to E1: K = 3/5/8, seeds 0..19, CSV row order shuffle,
visible points = first K, scored points = the rest.  U-Net predictions are
queried at the label grid-cell centres; IDW is queried at the same cell centres.

Run from the repository root:

    python -m training.sparse_eval ^
        --v1-checkpoint training/runs/v1/best_model.pth ^
        --sparse-checkpoint training/runs/sparse3_8/best_model.pth
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from .binning import bin_metrics, bin_index
from .budget_eval import KS, SEEDS, split_k
from .eval_utils import idw_predict_points, metrics
from .fair_compare import unet_errors
from .realdata import PROJECT_ROOT, ROOM_SPECS, build_scene, cell_of, load_points, resolve_data_dir, to_canvas, transform_ap
from .synthetic import RSSI_MAX, RSSI_MIN
from .unet import UNet

RSSI_SPAN = RSSI_MAX - RSSI_MIN


def load_model(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = UNet(in_channels=config["in_channels"], base=config["base"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def evaluate_model(model, scene, points):
    errors, rows = unet_errors(model, scene, points)
    truths = [row["truth"] for row in rows]
    predictions = [row["pred"] for row in rows]
    continuous = metrics(errors)
    levels = bin_metrics(truths, predictions)
    return {
        "mae_db": continuous["mae_db"],
        "rmse_db": continuous["rmse_db"],
        "bin_accuracy": levels["accuracy"],
        "ordinal_mae": levels["ordinal_mae"],
        "two_step_rate": levels["two_step_rate"],
        "confusion": levels["confusion"],
        "support": levels["support"],
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v1-checkpoint",
        default=str(PROJECT_ROOT / "training" / "runs" / "v1" / "best_model.pth"),
    )
    parser.add_argument(
        "--sparse-checkpoint",
        default=str(PROJECT_ROOT / "training" / "runs" / "sparse3_8" / "best_model.pth"),
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "training" / "runs_opt_v2"))
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    v1 = load_model(Path(args.v1_checkpoint))
    sparse = load_model(Path(args.sparse_checkpoint))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "data_dir": str(data_dir),
        "v1_checkpoint": str(args.v1_checkpoint),
        "sparse_checkpoint": str(args.sparse_checkpoint),
        "ks": list(KS),
        "seeds": list(SEEDS),
        "batches": {},
    }
    rows_csv = []
    for batch_id, spec in ROOM_SPECS.items():
        width = float(spec["width_m"])
        depth = float(spec["depth_m"])
        points = to_canvas(load_points(data_dir / spec["file"]), width, spec["x_from_right"])
        ap = transform_ap(spec["ap"], width, spec["x_from_right"])
        report["batches"][batch_id] = {"points": len(points), "k": {}}
        print(f"\n== {batch_id}: {len(points)} points ==")
        for k in KS:
            if k >= len(points):
                continue
            per_model = {"v1": [], "sparse": [], "idw": []}
            for seed in SEEDS:
                input_ids, label_ids = split_k(len(points), k, seed)
                scene = build_scene(
                    batch_id,
                    data_dir,
                    split={"input_ids": input_ids, "label_ids": label_ids},
                )
                label_points = scene.labels
                for name, model in (("v1", v1), ("sparse", sparse)):
                    summary, rows = evaluate_model(model, scene, label_points)
                    per_model[name].append(summary)
                    for row in rows:
                        rows_csv.append(
                            {
                                "batch": batch_id,
                                "K": k,
                                "seed": seed,
                                "model": name,
                                "point_id": row["id"],
                                "x": round(row["x"], 4),
                                "y": round(row["y"], 4),
                                "query": "cell_center",
                                "truth_dbm": row["truth"],
                                "pred_dbm": round(row["pred"], 4),
                                "error_db": round(row["error"], 4),
                                "true_bin": bin_index(row["truth"]),
                                "pred_bin": bin_index(row["pred"]),
                            }
                        )
                queries = []
                for point in label_points:
                    row_index, col_index = cell_of(point, width, depth, 64)
                    queries.append(
                        {
                            "x": (col_index + 0.5) / 64 * width,
                            "y": (row_index + 0.5) / 64 * depth,
                        }
                    )
                idw_predictions = idw_predict_points(scene.input_points, queries)
                truths = [point["rssi"] for point in label_points]
                idw_errors = [pred - truth for pred, truth in zip(idw_predictions, truths)]
                idw_summary = metrics(idw_errors)
                idw_levels = bin_metrics(truths, idw_predictions)
                per_model["idw"].append(
                    {
                        "mae_db": idw_summary["mae_db"],
                        "rmse_db": idw_summary["rmse_db"],
                        "bin_accuracy": idw_levels["accuracy"],
                        "ordinal_mae": idw_levels["ordinal_mae"],
                        "two_step_rate": idw_levels["two_step_rate"],
                    }
                )
            k_report = {}
            for name, summaries in per_model.items():
                k_report[name] = {
                    key: round(sum(item[key] for item in summaries) / len(summaries), 4)
                    for key in ("mae_db", "rmse_db", "bin_accuracy", "ordinal_mae", "two_step_rate")
                }
                k_report[name]["mae_db_std"] = round(
                    (
                        sum((item["mae_db"] - k_report[name]["mae_db"]) ** 2 for item in summaries)
                        / len(summaries)
                    ) ** 0.5,
                    4,
                )
            k_report["paired_sparse_minus_v1"] = round(
                sum(s["mae_db"] - v["mae_db"] for s, v in zip(per_model["sparse"], per_model["v1"]))
                / len(per_model["v1"]),
                4,
            )
            report["batches"][batch_id]["k"][str(k)] = k_report
            print(
                f"  K={k}: v1={k_report['v1']['mae_db']:.2f}  sparse={k_report['sparse']['mae_db']:.2f}  "
                f"IDW={k_report['idw']['mae_db']:.2f}  Δ(sparse-v1)={k_report['paired_sparse_minus_v1']:+.2f} dB  "
                f"binAcc v1={k_report['v1']['bin_accuracy']:.3f} sparse={k_report['sparse']['bin_accuracy']:.3f}"
            )

    (out_dir / "E2_sparse.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows_csv:
        with (out_dir / "E2_per_point.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_csv[0].keys()))
            writer.writeheader()
            writer.writerows(rows_csv)
    print(f"\nwritten -> {out_dir / 'E2_sparse.json'}  ({len(rows_csv)} per-point rows)")


if __name__ == "__main__":
    main()
