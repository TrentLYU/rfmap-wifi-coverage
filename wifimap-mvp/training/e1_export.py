# -*- coding: utf-8 -*-
"""E1 acceptance exports: splits, grid-centre / spatial per-point tables,
distance buckets and a development-set constant-bin baseline.

This supplements ``budget_eval.py`` without changing its verified raw-coordinate
numbers.

Run from the repository root:

    python -m training.e1_export
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .binning import bin_metrics, majority_bin
from .budget_eval import (
    KS,
    SEEDS,
    bin_centre,
    evaluate_split,
    split_k,
    summarise,
)
from .eval_utils import bucket_rows, metrics
from .realdata import PROJECT_ROOT, ROOM_SPECS, cell_of, load_points, resolve_data_dir, to_canvas, transform_ap


def fixed_majority_predictions(values, dev_bin, count):
    return [bin_centre(dev_bin)] * count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "training" / "runs_opt_v2"))
    args = parser.parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    batches = {}
    for batch_id, spec in ROOM_SPECS.items():
        points = to_canvas(load_points(data_dir / spec["file"]), spec["width_m"], spec["x_from_right"])
        batches[batch_id] = {
            "spec": spec,
            "points": points,
            "values": [point["rssi"] for point in points],
        }

    # Development-set constant bin per batch: majority bin of the *other* batches.
    dev_bins = {}
    for batch_id in batches:
        others = [value for other, data in batches.items() if other != batch_id for value in data["values"]]
        dev_bins[batch_id] = majority_bin(others)

    splits = {}
    cell_rows = []
    spatial = {}
    summary = {"dev_bins": dev_bins, "batches": {}}
    for batch_id, data in batches.items():
        spec = data["spec"]
        points = data["points"]
        width = float(spec["width_m"])
        depth = float(spec["depth_m"])
        ap = transform_ap(spec["ap"], width, spec["x_from_right"])
        summary["batches"][batch_id] = {"k": {}}
        splits[batch_id] = {}
        for k in KS:
            if k >= len(points):
                continue
            splits[batch_id][str(k)] = {}
            summary["batches"][batch_id]["k"][str(k)] = {
                "fixed_majority_bin": dev_bins[batch_id],
            }
            for seed in SEEDS:
                input_ids, label_ids = split_k(len(points), k, seed)
                splits[batch_id][str(k)][str(seed)] = {
                    "input_ids": input_ids,
                    "label_ids": label_ids,
                }
                input_points = [points[i] for i in input_ids]
                label_points = [points[i] for i in label_ids]
                queries = []
                for point in label_points:
                    row, col = cell_of(point, width, depth, 64)
                    queries.append(
                        {"x": (col + 0.5) / 64 * width, "y": (row + 0.5) / 64 * depth}
                    )
                results = evaluate_split(input_points, label_points, queries, ap)
                fixed = fixed_majority_predictions(data["values"], dev_bins[batch_id], len(label_points))
                results["fixed_majority"] = (fixed, [point["rssi"] for point in label_points])
                for method, (predictions, truths) in results.items():
                    for point, truth, prediction in zip(label_points, truths, predictions):
                        cell_rows.append(
                            {
                                "batch": batch_id,
                                "K": k,
                                "seed": seed,
                                "strategy": "random",
                                "method": method,
                                "point_id": point["id"],
                                "x": round(point["x"], 4),
                                "y": round(point["y"], 4),
                                "query": "cell_center",
                                "truth_dbm": truth,
                                "pred_dbm": round(prediction, 4),
                                "error_db": round(prediction - truth, 4),
                            }
                        )

        # Spatial hold-out: exactly K visible points strictly outside the right 35% strip.
        cutoff = width * 0.65
        outer = [point for point in points if point["x"] >= cutoff]
        outer_ids = {point["id"] for point in outer}
        outside = [point for point in points if point["id"] not in outer_ids]
        spatial[batch_id] = {"cutoff_m": round(cutoff, 3), "outer_points": len(outer), "k": {}}
        for k in KS:
            if k > len(outside) or len(outer) < 3:
                continue
            rng = random.Random(0)
            chosen = rng.sample(outside, k)
            results = evaluate_split(
                chosen, outer, [{"x": point["x"], "y": point["y"]} for point in outer], ap
            )
            fixed = fixed_majority_predictions(data["values"], dev_bins[batch_id], len(outer))
            results["fixed_majority"] = (fixed, [point["rssi"] for point in outer])
            spatial[batch_id]["k"][str(k)] = {}
            for method, (predictions, truths) in results.items():
                spatial[batch_id]["k"][str(k)][method] = summarise(predictions, truths)
                for point, truth, prediction in zip(outer, truths, predictions):
                    cell_rows.append(
                        {
                            "batch": batch_id,
                            "K": k,
                            "seed": 0,
                            "strategy": "spatial_right_strip",
                            "method": method,
                            "point_id": point["id"],
                            "x": round(point["x"], 4),
                            "y": round(point["y"], 4),
                            "query": "raw",
                            "truth_dbm": truth,
                            "pred_dbm": round(prediction, 4),
                            "error_db": round(prediction - truth, 4),
                        }
                    )

    # ------------------------------------------------------------------
    # Distance buckets for the verified raw-coordinate random splits.
    # ------------------------------------------------------------------
    raw_csv = out_dir / "E1_per_point.csv"
    buckets = {"buckets_m": [[0.0, 1.0], [1.0, 2.0], [2.0, None]], "batches": {}}
    if raw_csv.exists():
        with raw_csv.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        grouped = {}
        for row in rows:
            key = (row["batch"], int(row["K"]), row["method"])
            grouped.setdefault(key, []).append(row)
        for (batch_id, k, method), items in grouped.items():
            values = []
            for item in items:
                seed = int(item["seed"])
                split = splits[batch_id][str(k)][str(seed)]
                inputs = [batches[batch_id]["points"][i] for i in split["input_ids"]]
                row = {
                    "x": float(item["x"]),
                    "y": float(item["y"]),
                    "truth": float(item["truth_dbm"]),
                    "pred": float(item["pred_dbm"]),
                    "error": float(item["error_db"]),
                    "id": int(item["point_id"]),
                }
                values.append((row, inputs))
            bucket_accum = {0: [], 1: [], 2: []}
            for row, inputs in values:
                distance = min(
                    ((point["x"] - row["x"]) ** 2 + (point["y"] - row["y"]) ** 2) ** 0.5
                    for point in inputs
                )
                if distance < 1.0:
                    bucket_accum[0].append(row["error"])
                elif distance < 2.0:
                    bucket_accum[1].append(row["error"])
                else:
                    bucket_accum[2].append(row["error"])
            buckets["batches"].setdefault(batch_id, {}).setdefault(str(k), {})[method] = {
                f"{index}": {**metrics(errors), "distance": label}
                for index, (errors, label) in enumerate(
                    zip(bucket_accum.values(), ("[0,1)", "[1,2)", "[2,inf)"))
                )
            }

    (out_dir / "E1_splits.json").write_text(
        json.dumps(splits, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "E1_acceptance.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "E1_buckets.json").write_text(
        json.dumps(buckets, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "E1_spatial.json").write_text(
        json.dumps(spatial, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if cell_rows:
        with (out_dir / "E1_cell_spatial_per_point.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cell_rows[0].keys()))
            writer.writeheader()
            writer.writerows(cell_rows)
    print(
        f"written: E1_splits.json, E1_acceptance.json, E1_buckets.json, "
        f"E1_spatial.json, E1_cell_spatial_per_point.csv ({len(cell_rows)} rows)"
    )
    print(f"dev constant bins: {dev_bins}")


if __name__ == "__main__":
    main()
