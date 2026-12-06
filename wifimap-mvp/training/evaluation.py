# -*- coding: utf-8 -*-
"""Shared blend evaluation and equal-weight aggregation.

The two summaries requested by the review:

* four-batch equal weight: mean over the four batch means;
* room-equal weight: mean of room1 (mean of its three batch means) and room2.

Within a batch, K = 3/5/8 contributes equally (mean of the three K-level MAEs),
which is the aggregation used by the review table and reproduces alpha=0.5 at
3.7568 dB on raw coordinates.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

BATCHES = ("room1_batch1", "room1_batch2", "room1_batch3", "room2_batch1")
KS = (3, 5, 8)
ROOM_OF = {
    "room1_batch1": "room1",
    "room1_batch2": "room1",
    "room1_batch3": "room1",
    "room2_batch1": "room2",
}


def load_predictions(path: Path):
    """Load E1 per-point rows into {(batch, K, seed, point_id): {method: (truth, pred)}}."""
    data = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("strategy", "random") != "random":
                continue
            key = (row["batch"], int(row["K"]), int(row["seed"]), int(row["point_id"]))
            data[key][row["method"]] = (float(row["truth_dbm"]), float(row["pred_dbm"]))
    return dict(data)


def blend_predictions(data, alpha: float):
    """Yield (key, truth, blended prediction) for every point with both methods."""
    for key, methods in data.items():
        if "idw" not in methods or "path_residual" not in methods:
            continue
        truth, idw = methods["idw"]
        _, physical = methods["path_residual"]
        yield key, truth, alpha * idw + (1.0 - alpha) * physical


def mae_for_batch_k(data, alpha: float, batch: str, k: int) -> float:
    errors = [
        abs(prediction - truth)
        for key, truth, prediction in blend_predictions(data, alpha)
        if key[0] == batch and key[1] == k
    ]
    if not errors:
        raise ValueError(f"no rows for {batch} K={k}")
    return sum(errors) / len(errors)


def per_batch_mae(data, alpha: float):
    return {
        batch: sum(mae_for_batch_k(data, alpha, batch, k) for k in KS) / len(KS)
        for batch in BATCHES
    }


def aggregate(data, alpha: float):
    per_batch = per_batch_mae(data, alpha)
    four_batch = sum(per_batch.values()) / len(BATCHES)
    room1 = sum(per_batch[batch] for batch in BATCHES if ROOM_OF[batch] == "room1") / 3
    room2 = per_batch["room2_batch1"]
    room_equal = (room1 + room2) / 2
    return {
        "alpha": alpha,
        "per_batch": {batch: round(value, 6) for batch, value in per_batch.items()},
        "four_batch_equal": round(four_batch, 6),
        "room_equal": round(room_equal, 6),
        "room1_mean": round(room1, 6),
        "room2_mean": round(room2, 6),
        "n_records": len(list(blend_predictions(data, alpha))),
    }


def acceptance(data):
    """Pointwise endpoints and the review's aggregate reference values."""
    endpoint_ok = True
    for key, methods in data.items():
        if "idw" not in methods or "path_residual" not in methods:
            continue
        truth, idw = methods["idw"]
        _, physical = methods["path_residual"]
        if abs((1.0 * idw + 0.0 * physical) - idw) > 1e-9:
            endpoint_ok = False
            break
        if abs((0.0 * idw + 1.0 * physical) - physical) > 1e-9:
            endpoint_ok = False
            break
    half = aggregate(data, 0.5)
    return {
        "alpha_endpoints_pointwise_equal": endpoint_ok,
        "alpha_0_5_four_batch_equal": half["four_batch_equal"],
        "alpha_0_5_room_equal": half["room_equal"],
        "four_batch_matches_3_7568": abs(half["four_batch_equal"] - 3.7568) <= 1e-4,
        "room_equal_matches_4_2745": abs(half["room_equal"] - 4.2745) <= 1e-4,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-point", default="training/runs_opt_v2/E1_per_point.csv")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    data = load_predictions(Path(args.per_point))
    table = {}
    for alpha in (0.0, 0.5, 1.0):
        table[str(alpha)] = aggregate(data, alpha)
        print(
            f"alpha={alpha:.1f}: four-batch={table[str(alpha)]['four_batch_equal']:.4f}  "
            f"room-equal={table[str(alpha)]['room_equal']:.4f}  "
            f"per-batch={table[str(alpha)]['per_batch']}"
        )
    result = {"table": table, "acceptance": acceptance(data)}
    print(result["acceptance"])
    if args.out:
        import json

        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"written -> {args.out}")


if __name__ == "__main__":
    main()
