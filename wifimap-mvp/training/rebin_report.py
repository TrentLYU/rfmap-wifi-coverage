# -*- coding: utf-8 -*-
"""Re-score existing per-point predictions with the balanced five-level bins.

The old thresholds ([-65,-55,-45,-35]) left two empty bins and a 79.76%
majority class.  New thresholds ([-48,-44,-40,-36]) give counts
3 / 26 / 102 / 76 / 40 and a 41.30% majority class.

    python -m training.rebin_report
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .binning import BIN_LABELS, THRESHOLDS, bin_index, bin_metrics
from .realdata import PROJECT_ROOT

BATCHES = ("room1_batch1", "room1_batch2", "room1_batch3", "room2_batch1")


def _load(path: Path, room_key: str, method_key: str):
    grouped = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row[method_key] not in ("v1", "v2", "idw", "blend"):
                continue
            grouped[(row[room_key], int(row["K"]), row[method_key])].append(
                (float(row["truth_dbm"]), float(row["pred_dbm"]))
            )
    return grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "training" / "runs_opt_v2" / "E8_rebinned.json"))
    args = parser.parse_args()
    v2 = _load(PROJECT_ROOT / "training" / "runs_opt_v2" / "E7_v2_per_point.csv", "room", "method")
    e1 = _load(PROJECT_ROOT / "training" / "runs_opt_v2" / "E1_per_point.csv", "batch", "method")
    data = defaultdict(dict)
    for (room, k, method), rows in list(v2.items()) + list(e1.items()):
        data[(room, k)][method] = rows

    report = {"thresholds": list(THRESHOLDS), "labels": list(BIN_LABELS), "batches": {}}
    for batch in BATCHES:
        counts = [0] * 5
        for k in (3, 5, 8):
            for truth, _ in data[(batch, k)].get("idw", []):
                counts[bin_index(truth)] += 1
        majority = max(counts) / sum(counts)
        report["batches"][batch] = {"support": counts, "majority_accuracy": round(majority, 4), "k": {}}
        print(f"\n== {batch}: support {counts}, majority {majority:.3f} ==")
        for method in ("idw", "blend", "v1", "v2"):
            per_k = []
            for k in (3, 5, 8):
                rows = data[(batch, k)].get(method)
                if not rows:
                    continue
                truths = [truth for truth, _ in rows]
                preds = [pred for _, pred in rows]
                levels = bin_metrics(truths, preds)
                per_k.append(levels["accuracy"])
                report["batches"][batch]["k"].setdefault(str(k), {})[method] = {
                    "accuracy": levels["accuracy"],
                    "ordinal_mae": levels["ordinal_mae"],
                    "two_step_rate": levels["two_step_rate"],
                }
            if per_k:
                report["batches"][batch].setdefault("mean", {})[method] = round(sum(per_k) / len(per_k), 4)
                print(f"  {method:5s} K=3/5/8 {[round(x, 3) for x in per_k]}  mean {sum(per_k)/len(per_k):.3f}")
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwritten -> {args.out}")


if __name__ == "__main__":
    main()
