# -*- coding: utf-8 -*-
"""E1: fixed-budget evaluation with explicit K, five-level bins and baselines.

Protocol (per the decision):

* K = 3 / 5 / 8, seeds 0..19;
* shuffle CSV row order, first K points are visible, the rest are scored;
* all methods are queried at the *same* locations:
  - raw measured coordinates (primary, matches the decision table);
  - label grid-cell centres (secondary, comparable with a 64x64 U-Net);
* methods: majority bin, median of visible points, IDW (power 2),
  path loss (n=2, d>=1 m, intercept = median residual), path loss + IDW residual;
* a contiguous right-strip hold-out with exactly K visible points outside the strip.

Run from the repository root:

    python -m training.budget_eval
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from .binning import (
    BIN_LABELS,
    bin_counts,
    bin_index,
    bin_metrics,
    majority_baseline,
    majority_bin,
)
from .eval_utils import idw_predict_points, metrics
from .realdata import PROJECT_ROOT, ROOM_SPECS, cell_of, load_points, resolve_data_dir, to_canvas, transform_ap
from .synthetic import RSSI_MAX, RSSI_MIN

RSSI_SPAN = RSSI_MAX - RSSI_MIN
KS = (3, 5, 8)
SEEDS = range(20)


def split_k(n_points: int, k: int, seed: int):
    order = list(range(n_points))
    random.Random(seed).shuffle(order)
    return sorted(order[:k]), sorted(order[k:])


def _h(distance: float, exponent: float = 2.0) -> float:
    return -10.0 * exponent * math.log10(max(distance, 1.0))


def _ap_distance(point, ap):
    return math.hypot(point["x"] - ap[0], point["y"] - ap[1])


def path_loss_predict(input_points, queries, ap, exponent=2.0):
    residuals = sorted(
        point["rssi"] - _h(_ap_distance(point, ap), exponent) for point in input_points
    )
    mid = len(residuals) // 2
    intercept = residuals[mid] if len(residuals) % 2 else 0.5 * (residuals[mid - 1] + residuals[mid])
    return [_h(_ap_distance(query, ap), exponent) + intercept for query in queries]


def path_residual_predict(input_points, queries, ap, exponent=2.0):
    intercept = _path_intercept(input_points, ap, exponent)
    base = [_h(_ap_distance(query, ap), exponent) + intercept for query in queries]
    visible_residuals = [
        {
            "x": point["x"],
            "y": point["y"],
            "rssi": point["rssi"] - (_h(_ap_distance(point, ap), exponent) + intercept),
        }
        for point in input_points
    ]
    residual_pred = idw_predict_points(visible_residuals, queries)
    return [value + residual for value, residual in zip(base, residual_pred)]


def _path_intercept(input_points, ap, exponent=2.0):
    residuals = sorted(
        point["rssi"] - _h(_ap_distance(point, ap), exponent) for point in input_points
    )
    mid = len(residuals) // 2
    return residuals[mid] if len(residuals) % 2 else 0.5 * (residuals[mid - 1] + residuals[mid])


def median_value(values):
    values = sorted(values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else 0.5 * (values[mid - 1] + values[mid])


def bin_centre(index: int) -> float:
    return (-70.0, -60.0, -50.0, -40.0, -30.0)[index]


def evaluate_split(input_points, label_points, query_points, ap):
    """Return method -> (predictions, rows).  Query points correspond 1:1 to labels."""
    truths = [point["rssi"] for point in label_points]
    queries = [{"x": query["x"], "y": query["y"]} for query in query_points]
    idw = idw_predict_points(input_points, queries)
    path = path_loss_predict(input_points, queries, ap)
    path_resid = path_residual_predict(input_points, queries, ap)
    median = [median_value([point["rssi"] for point in input_points])] * len(queries)
    maj = [bin_centre(majority_bin([point["rssi"] for point in input_points]))] * len(queries)
    return {
        "majority": (maj, truths),
        "median": (median, truths),
        "idw": (idw, truths),
        "path_loss": (path, truths),
        "path_residual": (path_resid, truths),
    }


def summarise(predictions, truths):
    errors = [pred - truth for pred, truth in zip(predictions, truths)]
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
        "macro_f1_supported": levels["macro_f1_supported"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "training" / "runs_opt_v2"))
    args = parser.parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"data_dir": str(data_dir), "ks": list(KS), "seeds": list(SEEDS), "batches": {}}
    all_counts = [0] * len(BIN_LABELS)
    all_values = []
    rows_csv = []

    for batch_id, spec in ROOM_SPECS.items():
        width = float(spec["width_m"])
        depth = float(spec["depth_m"])
        x_from_right = bool(spec["x_from_right"])
        points = to_canvas(load_points(data_dir / spec["file"]), width, x_from_right)
        ap = transform_ap(spec["ap"], width, x_from_right)
        values = [point["rssi"] for point in points]
        all_values.extend(values)
        counts = bin_counts(values)
        all_counts = [a + b for a, b in zip(all_counts, counts)]
        report["batches"][batch_id] = {
            "points": len(points),
            "ap_canvas": list(ap),
            "bin_counts": counts,
            "k": {},
        }
        print(f"\n== {batch_id}: {len(points)} points, bins {counts} ==")

        for k in KS:
            if k >= len(points):
                continue
            per_seed = {name: [] for name in ("majority", "median", "idw", "path_loss", "path_residual")}
            cell_per_seed = {name: [] for name in ("majority", "median", "idw", "path_loss", "path_residual")}
            for seed in SEEDS:
                input_ids, label_ids = split_k(len(points), k, seed)
                input_points = [points[i] for i in input_ids]
                label_points = [points[i] for i in label_ids]
                raw_queries = [{"x": point["x"], "y": point["y"]} for point in label_points]
                cell_queries = []
                for point in label_points:
                    row, col = cell_of(point, width, depth, 64)
                    cell_queries.append(
                        {"x": (col + 0.5) / 64 * width, "y": (row + 0.5) / 64 * depth}
                    )

                for mode, queries, bucket in (("raw", raw_queries, per_seed), ("cell", cell_queries, cell_per_seed)):
                    results = evaluate_split(input_points, label_points, queries, ap)
                    for method, (predictions, truths) in results.items():
                        summary = summarise(predictions, truths)
                        bucket[method].append(summary)
                        if mode == "raw":
                            for point, truth, prediction in zip(label_points, truths, predictions):
                                rows_csv.append(
                                    {
                                        "batch": batch_id,
                                        "K": k,
                                        "seed": seed,
                                        "strategy": "random",
                                        "method": method,
                                        "point_id": point["id"],
                                        "x": round(point["x"], 4),
                                        "y": round(point["y"], 4),
                                        "query": mode,
                                        "truth_dbm": truth,
                                        "pred_dbm": round(prediction, 4),
                                        "error_db": round(prediction - truth, 4),
                                        "true_bin": bin_index(truth),
                                        "pred_bin": bin_index(prediction),
                                    }
                                )

            k_report = {"k": k, "visible_points": k, "raw": {}, "cell": {}}
            for mode, bucket in (("raw", per_seed), ("cell", cell_per_seed)):
                for method, summaries in bucket.items():
                    mean = lambda key: round(sum(item[key] for item in summaries) / len(summaries), 4)  # noqa: E731
                    k_report[mode][method] = {
                        "mae_db": mean("mae_db"),
                        "rmse_db": mean("rmse_db"),
                        "bin_accuracy": mean("bin_accuracy"),
                        "ordinal_mae": mean("ordinal_mae"),
                        "two_step_rate": mean("two_step_rate"),
                        "mae_db_std": round(
                            (
                                sum((item["mae_db"] - mean("mae_db")) ** 2 for item in summaries)
                                / len(summaries)
                            ) ** 0.5,
                            4,
                        ),
                    }
            report["batches"][batch_id]["k"][str(k)] = k_report
            raw = k_report["raw"]
            print(
                f"  K={k}: IDW={raw['idw']['mae_db']:.2f} (±{raw['idw']['mae_db_std']:.2f})  "
                f"path={raw['path_loss']['mae_db']:.2f}  path+resid={raw['path_residual']['mae_db']:.2f}  "
                f"median={raw['median']['mae_db']:.2f}  majority={raw['majority']['mae_db']:.2f}  "
                f"binAcc(IDW)={raw['idw']['bin_accuracy']:.3f}"
            )

    # Global bin description (threshold checks).
    report["global"] = {
        "points": len(all_values),
        "bin_counts": all_counts,
        "majority_bin": int(max(range(len(all_counts)), key=lambda i: all_counts[i])),
        "majority_accuracy": round(max(all_counts) / len(all_values), 4),
        "on_threshold": sum(
            1 for value in all_values if any(abs(value - threshold) < 1e-9 for threshold in (-65.0, -55.0, -45.0, -35.0))
        ),
        "within_2db": sum(
            1
            for value in all_values
            if min(abs(value - threshold) for threshold in (-65.0, -55.0, -45.0, -35.0)) <= 2.0
        ),
    }
    print(
        f"\nglobal: {report['global']['bin_counts']}  majority={report['global']['majority_accuracy']:.4f}  "
        f"on_threshold={report['global']['on_threshold']}  within_2db={report['global']['within_2db']}"
    )

    # Contiguous strip hold-out: K visible points strictly outside the right 35% strip.
    print("\n== contiguous right-strip holdout ==")
    report["spatial"] = {}
    for batch_id, spec in ROOM_SPECS.items():
        width = float(spec["width_m"])
        depth = float(spec["depth_m"])
        points = to_canvas(load_points(data_dir / spec["file"]), width, spec["x_from_right"])
        ap = transform_ap(spec["ap"], width, spec["x_from_right"])
        cutoff = width * 0.65
        outer = [point for point in points if point["x"] >= cutoff]
        outer_ids = {point["id"] for point in outer}
        outside = [point for point in points if point["id"] not in outer_ids]
        if len(outer) < 3 or len(outside) < 8:
            report["spatial"][batch_id] = {"skipped": True}
            continue
        batch_result = {}
        for k in KS:
            if k > len(outside):
                continue
            rng = random.Random(0)
            chosen = rng.sample(outside, k)
            results = evaluate_split(
                chosen, outer, [{"x": point["x"], "y": point["y"]} for point in outer], ap
            )
            batch_result[f"K={k}"] = {
                method: summarise(predictions, truths)["mae_db"]
                for method, (predictions, truths) in results.items()
            }
            print(
                f"  {batch_id} K={k}: "
                + "  ".join(f"{method}={batch_result[f'K={k}'][method]:.2f}" for method in ("idw", "path_loss", "path_residual"))
            )
        report["spatial"][batch_id] = {
            "cutoff_m": round(cutoff, 3),
            "outer_points": len(outer),
            "input_pool": len(outside),
            "results": batch_result,
        }

    (out_dir / "E1_budget.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows_csv:
        import csv

        with (out_dir / "E1_per_point.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_csv[0].keys()))
            writer.writeheader()
            writer.writerows(rows_csv)
    print(f"\nwritten -> {out_dir / 'E1_budget.json'}  ({len(rows_csv)} per-point rows)")


if __name__ == "__main__":
    main()
