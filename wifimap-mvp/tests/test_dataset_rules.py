# -*- coding: utf-8 -*-
"""Regression tests for the WiFiMap RSSI data rules.

Run from the repository root:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import prepare_rssi_dataset as dataset  # noqa: E402

PROCESSED = ROOT / "data" / "processed"


class RssiRuleTests(unittest.TestCase):
    def test_positive_value_gets_minus_sign(self):
        self.assertEqual(dataset.normalize_rssi(40), (-40.0, "positive_to_negative"))

    def test_negative_value_is_kept(self):
        self.assertEqual(dataset.normalize_rssi(-36), (-36.0, "negative_retained"))

    def test_blank_is_missing_not_zero(self):
        for blank in (None, "", "   ", float("nan")):
            self.assertEqual(dataset.normalize_rssi(dataset.num(blank)), (None, "missing"))

    def test_zero_is_not_treated_as_missing(self):
        self.assertEqual(dataset.normalize_rssi(0), (0.0, "zero_retained"))

    def test_parse_pair_handles_full_width_and_typo(self):
        self.assertEqual(dataset.parse_pair("11,12"), (11.0, 12.0))
        self.assertEqual(dataset.parse_pair("0.5，4.96"), (0.5, 4.96))
        self.assertEqual(dataset.parse_pair("2.13,.5.74"), (2.13, 5.74))
        self.assertIsNone(dataset.parse_pair("x轴\\ny轴"))


class GeometryTests(unittest.TestCase):
    def test_room2_outline_is_simple(self):
        self.assertTrue(dataset.is_simple_polygon(dataset.ROOM2_OUTLINE))

    def test_room2_outline_area(self):
        # 3.61*4.02 + 1.15*1.72 + 2.13*1.04 = 18.7054 m2
        self.assertAlmostEqual(dataset.polygon_area(dataset.ROOM2_OUTLINE), 18.7054, places=3)

    def test_room2_outline_has_no_duplicate_vertices(self):
        self.assertEqual(len(dataset.ROOM2_OUTLINE), len(set(dataset.ROOM2_OUTLINE)))

    def test_measured_room2_points_are_inside_outline(self):
        raw = ROOT / "data" / "raw" / "room2" / "工作簿1_2.xlsx"
        if not raw.exists():
            self.skipTest("raw room2 workbook not installed yet")
        points, _, _ = dataset.read_room2(raw)
        for point in points:
            if point["measurement_mask"] == 0:
                continue
            self.assertTrue(
                dataset.point_inside_or_on(point["x_m"], point["y_m"], dataset.ROOM2_OUTLINE),
                msg=f"measured point outside outline: {point}",
            )

    def test_room2_missing_points_outside_outline(self):
        raw = ROOT / "data" / "raw" / "room2" / "工作簿1_2.xlsx"
        if not raw.exists():
            self.skipTest("raw room2 workbook not installed yet")
        points, _, _ = dataset.read_room2(raw)
        outside = [
            point for point in points
            if not dataset.point_inside_or_on(point["x_m"], point["y_m"], dataset.ROOM2_OUTLINE)
        ]
        self.assertEqual(len(outside), 5)
        self.assertTrue(all(point["measurement_mask"] == 0 for point in outside))


class GeneratedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.long_csv = PROCESSED / "rssi_long.csv"
        if not cls.long_csv.exists():
            raise unittest.SkipTest("dataset not generated yet; run tools/prepare_rssi_dataset.py")
        import pandas as pd

        cls.frame = pd.read_csv(cls.long_csv)
        cls.manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

    def test_expected_batch_counts(self):
        counts = self.frame.groupby("batch_id")["measurement_mask"].agg(["size", "sum"])
        self.assertEqual(int(counts.loc["room1_batch1", "size"]), 144)
        self.assertEqual(int(counts.loc["room1_batch1", "sum"]), 140)
        self.assertEqual(int(counts.loc["room1_batch2", "size"]), 42)
        self.assertEqual(int(counts.loc["room1_batch3", "size"]), 42)
        self.assertEqual(int(counts.loc["room2_batch1", "size"]), 35)
        self.assertEqual(int(counts.loc["room2_batch1", "sum"]), 23)

    def test_totals(self):
        self.assertEqual(int(self.frame["measurement_mask"].sum()), 247)
        self.assertEqual(len(self.frame), 263)

    def test_room1_batch1_x_headers_are_corrected(self):
        batch = self.frame[self.frame["batch_id"] == "room1_batch1"]
        self.assertAlmostEqual(batch["x_m"].min(), 0.9)
        self.assertAlmostEqual(batch["x_m"].max(), 11.9)
        self.assertIn(1.9, set(round(v, 2) for v in batch["x_m"]))
        self.assertNotIn(1.09, set(round(v, 2) for v in batch["x_m"]))

    def test_missing_positions_are_not_zero(self):
        missing = self.frame[self.frame["measurement_mask"] == 0]
        self.assertEqual(len(missing), 16)
        self.assertTrue(missing["rssi_dbm"].isna().all())
        self.assertTrue(missing["rssi_raw"].isna().all())

    def test_positive_values_were_converted(self):
        converted = self.frame[self.frame["status"] == "positive_to_negative"]
        self.assertTrue((converted["rssi_raw"] > 0).all())
        self.assertTrue((converted["rssi_dbm"] < 0).all())
        self.assertTrue((converted["rssi_dbm"] == -converted["rssi_raw"]).all())

    def test_no_duplicate_grid_positions(self):
        self.assertFalse(self.frame.duplicated(["batch_id", "x_m", "y_m"]).any())

    def test_manifest_totals_match(self):
        self.assertEqual(self.manifest["totals"]["valid_points"], 247)
        self.assertEqual(self.manifest["totals"]["grid_positions"], 263)
        self.assertEqual(self.manifest["totals"]["missing_positions"], 16)

    def test_all_checks_pass(self):
        failed = [check["name"] for check in self.manifest["checks"] if not check["passed"]]
        self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()
