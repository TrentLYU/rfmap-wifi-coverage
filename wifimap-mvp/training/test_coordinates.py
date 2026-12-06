# -*- coding: utf-8 -*-
"""Coordinate-fix and split-integrity tests.

Run from the repository root:

    python -m unittest training.test_coordinates -v
"""

from __future__ import annotations

import csv
import unittest
from pathlib import Path
from unittest import mock

from training import realdata
from training.synthetic import normalize_rssi

try:
    DATA_DIR = realdata.resolve_data_dir()
except FileNotFoundError:
    DATA_DIR = None


class ApTransformTests(unittest.TestCase):
    def test_room1_batch1_ap_is_mirrored(self):
        self.assertEqual(realdata.transform_ap((0.9, 6.0), 12.643, True), (11.743, 6.0))

    def test_room2_ap_is_identity(self):
        self.assertEqual(realdata.transform_ap((0.5, 4.96), 3.61, False), (0.5, 4.96))

    def test_scene_meta_records_both_ap_frames(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0)
        self.assertEqual(scene.meta["ap_original"], [0.9, 6.0])
        self.assertAlmostEqual(scene.meta["ap_canvas"][0], 11.743, places=6)
        self.assertAlmostEqual(scene.meta["ap_used_for_channels"][0], 11.743, places=6)

    def test_legacy_ap_reproduces_v1_bug(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0, legacy_ap=True)
        self.assertAlmostEqual(scene.meta["ap_canvas"][0], 0.9, places=6)

    def test_ap_map_peaks_at_transformed_ap(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0)
        width, depth = scene.meta["width_m"], scene.meta["depth_m"]
        row, col = realdata.cell_of(
            {"x": scene.meta["ap_canvas"][0], "y": scene.meta["ap_canvas"][1]},
            width,
            depth,
            64,
        )
        ap_map = scene.inputs[2]
        distance = scene.inputs[3]
        self.assertAlmostEqual(float(ap_map[row, col]), float(ap_map.max()), places=6)
        self.assertAlmostEqual(float(distance[row, col]), float(distance.min()), places=6)


class SplitIntegrityTests(unittest.TestCase):
    def test_input_and_label_ids_are_disjoint(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0)
        self.assertEqual(len(scene.meta["input_ids"]), 42)
        self.assertEqual(len(scene.meta["label_ids"]), 98)
        self.assertSetEqual(set(scene.meta["input_ids"]) & set(scene.meta["label_ids"]), set())

    def test_input_and_label_cells_are_disjoint(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0)
        cells = scene.inputs[5] * scene.target_mask[0]
        self.assertEqual(float(cells.sum()), 0.0)
        self.assertEqual(scene.meta["collisions"], [])

    def test_artificial_cell_collision_is_resolved(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        points = [
            {"id": 0, "x": 0.90, "y": 6.00, "rssi": -40.0},
            {"id": 1, "x": 0.91, "y": 6.00, "rssi": -41.0},  # same 64x64 cell as point 0
            {"id": 2, "x": 3.0, "y": 3.0, "rssi": -45.0},
            {"id": 3, "x": 5.0, "y": 5.0, "rssi": -46.0},
            {"id": 4, "x": 7.0, "y": 7.0, "rssi": -47.0},
            {"id": 5, "x": 9.0, "y": 9.0, "rssi": -48.0},
        ]
        with mock.patch.object(realdata, "load_points", return_value=points):
            scene = realdata.build_scene(
                "room1_batch1",
                DATA_DIR,
                split={"input_ids": [0, 2, 3], "label_ids": [1, 4, 5]},
            )
        self.assertTrue(scene.meta["collisions"])
        cells = scene.inputs[5] * scene.target_mask[0]
        self.assertEqual(float(cells.sum()), 0.0)
        kept_ids = set(scene.meta["input_ids"]) | set(scene.meta["label_ids"])
        self.assertEqual(len(kept_ids), 5)  # one of the two colliding points is kept

    def test_room2_small_percentages_floor_to_three(self):
        for seed in range(5):
            five_input, _ = realdata.split_ids(23, 0.05, seed)
            ten_input, _ = realdata.split_ids(23, 0.10, seed)
            self.assertEqual(len(five_input), 3)
            self.assertEqual(len(ten_input), 3)
            self.assertEqual(five_input, ten_input)


class DataBoundaryTests(unittest.TestCase):
    def test_y12_point_count_is_24(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        total = 0
        for batch_id, spec in realdata.ROOM_SPECS.items():
            points = realdata.load_points(DATA_DIR / spec["file"])
            total += sum(1 for point in points if point["y"] > spec["depth_m"] + 1e-9)
        self.assertEqual(total, 24)

    def test_minus_nine_is_out_of_normalized_range(self):
        self.assertGreater(float(normalize_rssi(-9.0)), 1.0)
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        points = realdata.load_points(DATA_DIR / "room1_batch2.csv")
        target = next(point for point in points if point["rssi"] == -9.0)
        input_ids = [target["id"], 0, 1]
        label_ids = [point["id"] for point in points if point["id"] not in input_ids][:5]
        scene = realdata.build_scene(
            "room1_batch2", DATA_DIR, split={"input_ids": input_ids, "label_ids": label_ids}
        )
        ids = {item["id"] for item in scene.meta["out_of_range_rssi"]}
        self.assertIn(target["id"], ids)


class DataDirTests(unittest.TestCase):
    def test_explicit_directory(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        self.assertEqual(realdata.resolve_data_dir(DATA_DIR), DATA_DIR)

    def test_missing_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            realdata.resolve_data_dir("does/not/exist")


if __name__ == "__main__":
    unittest.main()
