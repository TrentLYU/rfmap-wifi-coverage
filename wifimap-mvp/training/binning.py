# -*- coding: utf-8 -*-
"""Fixed five-level RSSI bins used for display and level metrics.

Thresholds are shared by every room (no per-room quantiles):

    bin 0:  < -65 dBm
    bin 1:  [-65, -55) dBm
    bin 2:  [-55, -45) dBm
    bin 3:  [-45, -35) dBm
    bin 4:  >= -35 dBm

A value exactly on a threshold is assigned to the *stronger* bin
(e.g. -45 -> bin 3).  The current data only contains labels in bins 2, 3 and 4;
bins 0 and 1 are reserved and reported as unsupported.
"""

from __future__ import annotations

import bisect
from collections import Counter

THRESHOLDS = (-45.0, -35.0, -25.0, -15.0)
BIN_LABELS = (">=45 (weak)", "35-45", "25-35", "15-25", "0-15 (strong)")
BIN_COLORS = ("#313695", "#74add1", "#fee090", "#f46d43", "#a50026")


def bin_index(value: float) -> int:
    """Return 0..4; equal-to-threshold goes to the stronger (higher) bin."""
    return bisect.bisect_right(THRESHOLDS, float(value))


def bin_label(index: int) -> str:
    return BIN_LABELS[int(index)]


def bin_counts(values):
    counts = [0] * len(BIN_LABELS)
    for value in values:
        counts[bin_index(value)] += 1
    return counts


def _f1(tp: int, predicted: int, support: int):
    if support == 0:
        return None
    precision = tp / predicted if predicted else 0.0
    recall = tp / support
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def bin_metrics(truths, predictions):
    """Level metrics for paired truth/prediction values (dBm)."""
    if len(truths) != len(predictions):
        raise ValueError("truths and predictions must have the same length")
    n = len(truths)
    if n == 0:
        return {"n": 0}
    truth_bins = [bin_index(value) for value in truths]
    pred_bins = [bin_index(value) for value in predictions]
    confusion = [[0] * len(BIN_LABELS) for _ in BIN_LABELS]
    for t, p in zip(truth_bins, pred_bins):
        confusion[t][p] += 1
    correct = sum(1 for t, p in zip(truth_bins, pred_bins) if t == p)
    ordinal = sum(abs(t - p) for t, p in zip(truth_bins, pred_bins)) / n
    two_step = sum(1 for t, p in zip(truth_bins, pred_bins) if abs(t - p) >= 2) / n
    support = [sum(row) for row in confusion]
    predicted = [sum(confusion[t][p] for t in range(len(BIN_LABELS))) for p in range(len(BIN_LABELS))]
    recall = [
        (confusion[i][i] / support[i]) if support[i] else None for i in range(len(BIN_LABELS))
    ]
    f1_scores = [
        _f1(confusion[i][i], predicted[i], support[i]) for i in range(len(BIN_LABELS))
    ]
    supported_f1 = [score for score, count in zip(f1_scores, support) if count > 0 and score is not None]
    empty_bin_predictions = {
        BIN_LABELS[i]: predicted[i] for i in range(len(BIN_LABELS)) if support[i] == 0
    }
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "ordinal_mae": round(ordinal, 4),
        "two_step_rate": round(two_step, 4),
        "confusion": confusion,
        "support": support,
        "predicted": predicted,
        "recall": [None if value is None else round(value, 4) for value in recall],
        "macro_f1_supported": round(sum(supported_f1) / len(supported_f1), 4) if supported_f1 else None,
        "macro_f1_denominator": len(supported_f1),
        "empty_bin_predictions": empty_bin_predictions,
    }


def majority_bin(values):
    """Most frequent bin index; ties resolved towards the stronger bin."""
    counts = bin_counts(values)
    best = max(counts)
    for index in range(len(counts) - 1, -1, -1):
        if counts[index] == best:
            return index
    return 0


def majority_baseline(truths, predicted_bin: int):
    """Metrics for a constant bin prediction (converted to its bin centre dBm)."""
    centre = _bin_centre(predicted_bin)
    return bin_metrics(truths, [centre] * len(truths))


def _bin_centre(index: int) -> float:
    centres = (-70.0, -60.0, -50.0, -40.0, -30.0)
    return centres[int(index)]
