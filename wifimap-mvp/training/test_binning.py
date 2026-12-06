# -*- coding: utf-8 -*-
"""Five-level binning tests (thresholds, counts, metrics)."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

from training.binning import (
    BIN_LABELS,
    THRESHOLDS,
    bin_counts,
    bin_index,
    bin_metrics,
    majority_bin,
)
from training.realdata import resolve_data_dir

try:
    DATA = resolve_data_dir()
except FileNotFoundError:
    DATA = None


class ThresholdTests(unittest.TestCase):
    def test_equal_to_threshold_goes_stronger(self):
        self.assertEqual(bin_index(-60.0), 0)
        self.assertEqual(bin_index(-45.0), 1)
        self.assertEqual(bin_index(-40.0), 1)
        self.assertEqual(bin_index(-35.0), 2)
        self.assertEqual(bin_index(-30.0), 2)
        self.assertEqual(bin_index(-25.0), 3)
        self.assertEqual(bin_index(-20.0), 3)
        self.assertEqual(bin_index(-15.0), 4)
        self.assertEqual(bin_index(-9.0), 4)

    def test_thresholds_are_ordered(self):
        self.assertEqual(list(THRESHOLDS), sorted(THRESHOLDS))
        self.assertEqual(len(BIN_LABELS), 5)


class DataCountTests(unittest.TestCase):
    def test_bin_counts_and_majority(self):
        if DATA is None:
            self.skipTest("batch CSVs not installed")
        values = []
        for name in ("room1_batch1", "room1_batch2", "room1_batch3", "room2_batch1"):
            with (DATA / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
                values.extend(float(row["rssi_dbm"]) for row in csv.DictReader(handle))
        self.assertEqual(len(values), 247)
        self.assertEqual(bin_counts(values), [17, 197, 28, 3, 2])
        self.assertEqual(majority_bin(values), 1)
        self.assertAlmostEqual(197 / 247, 0.7976, places=4)

    def test_threshold_and_near_threshold_counts(self):
        if DATA is None:
            self.skipTest("batch CSVs not installed")
        values = []
        for name in ("room1_batch1", "room1_batch2", "room1_batch3", "room2_batch1"):
            with (DATA / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
                values.extend(float(row["rssi_dbm"]) for row in csv.DictReader(handle))
        on_threshold = sum(1 for value in values if value in THRESHOLDS)
        within_2 = sum(1 for value in values if min(abs(value - t) for t in THRESHOLDS) <= 2.0)
        self.assertEqual(on_threshold, 16)
        self.assertEqual(within_2, 88)


class MetricTests(unittest.TestCase):
    def test_perfect_and_ordinal(self):
        truths = [-40.0, -40.0, -40.0]
        perfect = bin_metrics(truths, [-40.0, -39.0, -38.0])
        self.assertEqual(perfect["accuracy"], 1.0)
        self.assertEqual(perfect["ordinal_mae"], 0.0)
        shifted = bin_metrics([-40.0, -50.0, -60.0], [-40.0, -40.0, -40.0])
        self.assertEqual(shifted["support"], [2, 1, 0, 0, 0])
        self.assertGreater(shifted["ordinal_mae"], 0.0)
        self.assertIsNotNone(shifted["macro_f1_supported"])

    def test_empty_support_is_reported(self):
        result = bin_metrics([-40.0, -40.0], [-40.0, -40.0])
        self.assertEqual(result["empty_bin_predictions"][BIN_LABELS[0]], 0)
        self.assertEqual(result["support"][0], 0)

    def test_supported_class_never_predicted_counts_in_macro(self):
        # Reviewer's regression case: truth [-50, -40], prediction [-40, -40].
        result = bin_metrics([-50.0, -40.0], [-40.0, -40.0])
        self.assertAlmostEqual(result["macro_f1_supported"], 0.3333, places=4)
        self.assertEqual(result["macro_f1_denominator"], 2)
        self.assertEqual(result["support"], [1, 1, 0, 0, 0])
        self.assertEqual(result["predicted"], [0, 2, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
