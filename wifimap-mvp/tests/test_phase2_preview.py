# -*- coding: utf-8 -*-
"""Tests for the Phase 2 room geometry / IDW preview plumbing.

Run from the repository root:

    backend\.venv\Scripts\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import interpolation, rooms  # noqa: E402


class RoomDefinitionTests(unittest.TestCase):
    def test_room1_is_the_measured_rectangle(self):
        room = rooms.get_room("room1")
        self.assertAlmostEqual(room["width_m"], 12.643)
        self.assertAlmostEqual(room["depth_m"], 11.737)
        self.assertTrue(room["x_from_right"])
        self.assertEqual(len(room["outline"]), 4)

    def test_room2_outline_area_and_direction(self):
        room = rooms.get_room("room2")
        self.assertAlmostEqual(rooms.polygon_area(room["outline"]), 18.7054, places=3)
        self.assertFalse(room["x_from_right"])

    def test_unknown_room_raises(self):
        with self.assertRaises(KeyError):
            rooms.get_room("room9")

    def test_room2_points(self):
        outline = rooms.get_room("room2")["outline"]
        self.assertTrue(rooms.point_in_polygon(2.5, 5.5, outline))
        self.assertFalse(rooms.point_in_polygon(0.5, 5.5, outline))
        self.assertTrue(rooms.point_in_polygon(3.5, 2.0, outline))


class FloorplanCalibrationTests(unittest.TestCase):
    def test_calibration_of_uploaded_floorplan(self):
        image = ROOT / "backend" / "data" / "uploads" / "ffe51b61a05e_36a09ae0.png"
        if not image.exists():
            self.skipTest("floor plan image not present")
        room = rooms.get_room("room1")
        calibration = rooms.calibrate_floorplan(image, room)
        self.assertIsNotNone(calibration)
        inner = calibration["inner"]
        self.assertLess(inner["left"], inner["right"])
        self.assertLess(inner["top"], inner["bottom"])
        self.assertAlmostEqual(
            calibration["px_per_m_x"] / calibration["px_per_m_y"], 1.0, delta=0.03
        )


class IdwTests(unittest.TestCase):
    def setUp(self):
        self.points = [
            {"x": 1.25, "y": 1.25, "rssi_dbm": -30.0},
            {"x": 3.25, "y": 3.25, "rssi_dbm": -50.0},
        ]
        self.outline = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]

    def test_grid_dimensions_and_mask(self):
        grid = interpolation.idw_grid(self.points, self.outline, 4.0, 4.0, 0.5, 2.0)
        self.assertEqual((grid["nx"], grid["ny"]), (8, 8))
        self.assertTrue(all(cell == 1 for row in grid["mask"] for cell in row))
        self.assertEqual(len(grid["values"]), grid["ny"])
        self.assertEqual(len(grid["values"][0]), grid["nx"])

    def test_exact_measurement_is_reproduced(self):
        grid = interpolation.idw_grid(self.points, self.outline, 4.0, 4.0, 0.5, 2.0)
        # cell (2, 2) has its centre at (1.25, 1.25)
        self.assertAlmostEqual(grid["values"][2][2], -30.0, places=6)
        self.assertAlmostEqual(grid["values"][6][6], -50.0, places=6)

    def test_room2_outside_cells_are_transparent(self):
        room = rooms.get_room("room2")
        points = [{"x": 1.0, "y": 1.0, "rssi_dbm": -40.0}]
        grid = interpolation.idw_grid(
            points, room["outline"], room["width_m"], room["depth_m"], 0.1, 2.0
        )
        # y = 5.5 m, x = 0.5 m is outside the L-shaped outline
        row = int(5.5 / 0.1)
        col = int(0.5 / 0.1)
        self.assertIsNone(grid["values"][row][col])
        self.assertEqual(grid["mask"][row][col], 0)

    def test_invalid_parameters_raise(self):
        with self.assertRaises(ValueError):
            interpolation.idw_grid(self.points, self.outline, 4.0, 4.0, 0.0, 2.0)
        with self.assertRaises(ValueError):
            interpolation.idw_grid(self.points, self.outline, 4.0, 4.0, 0.5, 99.0)
        with self.assertRaises(ValueError):
            interpolation.idw_grid([], self.outline, 4.0, 4.0, 0.5, 2.0)


class RoomConfigTests(unittest.TestCase):
    def test_custom_rectangle(self):
        room = rooms.room_from_config({"width_m": 10, "depth_m": 8, "x_from_right": False})
        self.assertEqual(room["width_m"], 10.0)
        self.assertEqual(room["depth_m"], 8.0)
        self.assertFalse(room["x_from_right"])
        self.assertEqual(len(room["outline"]), 4)

    def test_custom_polygon(self):
        outline = [[0, 0], [4, 0], [4, 3], [2.5, 3], [2.5, 5], [0, 5]]
        room = rooms.room_from_config(
            {"width_m": 4, "depth_m": 5, "x_from_right": True, "outline": outline}
        )
        self.assertEqual(len(room["outline"]), 6)
        self.assertAlmostEqual(rooms.polygon_area(room["outline"]), 17.0)

    def test_invalid_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            rooms.room_from_config({"width_m": 0, "depth_m": 5})
        with self.assertRaises(ValueError):
            rooms.room_from_config({"width_m": 10, "depth_m": 200})

    def test_self_intersecting_outline_rejected(self):
        outline = [[0, 0], [4, 4], [4, 0], [0, 4]]
        with self.assertRaises(ValueError):
            rooms.room_from_config(
                {"width_m": 4, "depth_m": 4, "outline": outline}
            )

    def test_image_box_validation(self):
        image = ROOT / "backend" / "data" / "uploads" / "ffe51b61a05e_36a09ae0.png"
        if not image.exists():
            self.skipTest("floor plan image not present")
        box = rooms.validate_image_box(
            {"left": 228, "top": 204, "right": 1519, "bottom": 1402}, image
        )
        self.assertEqual(box["left"], 228)
        with self.assertRaises(ValueError):
            rooms.validate_image_box(
                {"left": 10, "top": 20, "right": 5, "bottom": 30}, image
            )

    def test_calibration_from_user_box(self):
        image = ROOT / "backend" / "data" / "uploads" / "ffe51b61a05e_36a09ae0.png"
        if not image.exists():
            self.skipTest("floor plan image not present")
        room = rooms.room_from_config({"width_m": 10, "depth_m": 8})
        calibration = rooms.calibration_from_box(
            {"left": 228, "top": 204, "right": 1519, "bottom": 1402}, image, room
        )
        self.assertAlmostEqual(calibration["px_per_m_x"], (1519 - 228) / 10)
        self.assertEqual(calibration["inner"]["left"], 228)


if __name__ == "__main__":
    unittest.main()
