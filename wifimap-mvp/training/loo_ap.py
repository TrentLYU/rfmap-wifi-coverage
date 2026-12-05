# -*- coding: utf-8 -*-
"""Leave-one-AP-position-out diagnostic (training-free methods).

room1 has three batches measured with three AP positions.  Each fold uses two
batches as the source description and the third as the target; target labels are
only used for scoring.  This is the AP-position transfer diagnostic requested by
the review; the neural residual head is deliberately not trained here yet.

    python -m training.loo_ap
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .binning import bin_index
from .budget_eval import KS, SEEDS, evaluate_split, split_k, summarise
from .realdata import PROJECT_ROOT, ROOM_SPECS, cell_of, load_points, resolve_data_dir, to_canvas, transform_ap

FOLDS = (
    {"fold": 0, "target": "room1_batch1", "sources": ["room1_batch2", "room1_batch3"]},
    {"fold": 1, "target": "room1_batch2", "sources": ["room1_batch1", "room1_batch3"]},
    {"fold": 2, "target": "room1_batch3", "sources": ["room1_batch1", "room1_batch2"]},
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "training" / "runs_opt_v2"))
    args = parser.parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"protocol": "leave-one-AP-position-out; training-free methods; no target adaptation", "folds": []}
    rows_csv = []
    for fold in FOLDS:
        target = fold["target"]
        spec = ROOM_SPECS[target]
        width = float(spec["width_m"])
        depth = float(spec["depth_m"])
        points = to_canvas(load_points(data_dir / spec["file"]), width, spec["x_from_right"])
        ap = transform_ap(spec["ap"], width, spec["x_from_right"])
        fold_result = {
            "fold": fold["fold"],
            "target": target,
            "sources": fold["sources"],
            "target_ap_original": list(spec["ap"]),
            "target_ap_canvas": list(ap),
            "source_aps": {source: list(ROOM_SPECS[source]["ap"]) for source in fold["sources"]},
            "target_points": len(points),
            "k": {},
        }
        for k in KS:
            if k >= len(points):
                continue
            per_method = {name: [] for name in ("idw", "path_loss", "path_residual", "blend")}
            fold_result["k"][str(k)] = {"visible_points": k, "budget": {}}
            for seed in SEEDS:
                input_ids, label_ids = split_k(len(points), k, seed)
                input_points = [points[i] for i in input_ids]
                label_points = [points[i] for i in label_ids]
                raw = evaluate_split(
                    input_points,
                    label_points,
                    [{"x": point["x"], "y": point["y"]} for point in label_points],
                    ap,
                )
                cell_queries = []
                for point in label_points:
                    row, col = cell_of(point, width, depth, 64)
                    cell_queries.append({"x": (col + 0.5) / 64 * width, "y": (row + 0.5) / 64 * depth})
                cell = evaluate_split(input_points, label_points, cell_queries, ap)
                for mode, results in (("raw", raw), ("cell", cell)):
                    idw_values = results["idw"][0]
                    path_resid_values = results["path_residual"][0]
                    results["blend"] = (
                        [0.5 * a + 0.5 * b for a, b in zip(idw_values, path_resid_values)],
                        results["idw"][1],
                    )
                    for method, (predictions, truths) in results.items():
                        if method not in per_method:
                            continue
                        summary = summarise(predictions, truths)
                        if mode == "raw":
                            per_method[method].append(summary)
                        for point, truth, prediction in zip(label_points, truths, predictions):
                            rows_csv.append(
                                {
                                    "fold": fold["fold"],
                                    "target": target,
                                    "sources": "+".join(fold["sources"]),
                                    "K": k,
                                    "seed": seed,
                                    "method": method,
                                    "query": mode,
                                    "point_id": point["id"],
                                    "x": round(point["x"], 4),
                                    "y": round(point["y"], 4),
                                    "truth_dbm": truth,
                                    "pred_dbm": round(prediction, 4),
                                    "error_db": round(prediction - truth, 4),
                                    "true_bin": bin_index(truth),
                                    "pred_bin": bin_index(prediction),
                                }
                            )
                fold_result["k"][str(k)]["budget"] = {
                    "visible_points": len(input_ids),
                    "scored_points": len(label_ids),
                }
            for method, summaries in per_method.items():
                fold_result["k"][str(k)][method] = {
                    key: round(sum(item[key] for item in summaries) / len(summaries), 4)
                    for key in ("mae_db", "rmse_db", "bin_accuracy", "ordinal_mae", "two_step_rate")
                }
            best = min(("idw", "path_loss", "path_residual", "blend"), key=lambda name: fold_result["k"][str(k)][name]["mae_db"])
            fold_result["k"][str(k)]["best_training_free"] = best
            print(
                f"fold {fold['fold']} target={target} K={k}: "
                f"IDW={fold_result['k'][str(k)]['idw']['mae_db']:.2f} "
                f"blend={fold_result['k'][str(k)]['blend']['mae_db']:.2f} "
                f"path+resid={fold_result['k'][str(k)]['path_residual']['mae_db']:.2f} "
                f"best={best}"
            )
        report["folds"].append(fold_result)

    (out_dir / "E6_loo_ap.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "E6_loo_ap_per_point.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)
    print(f"written -> {out_dir / 'E6_loo_ap.json'}  ({len(rows_csv)} per-point rows)")


if __name__ == "__main__":
    main()
