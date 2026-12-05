# -*- coding: utf-8 -*-
"""Shape / determinism / coordinate tests for the training pipeline.

Run from the repository root:

    python -m unittest training.test_pipeline -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

import torch

from training import realdata, synthetic
from training.unet import UNet, masked_l1


class SyntheticTests(unittest.TestCase):
    def test_scene_shapes_and_ranges(self):
        scene = synthetic.make_scene(7, grid=64)
        self.assertEqual(tuple(scene.inputs.shape), (7, 64, 64))
        self.assertEqual(tuple(scene.target.shape), (1, 64, 64))
        self.assertEqual(tuple(scene.target_mask.shape), (1, 64, 64))
        self.assertGreaterEqual(float(scene.target.min()), 0.0)
        self.assertLessEqual(float(scene.target.max()), 1.0)
        self.assertEqual(float(scene.target_mask.min()), 1.0)

    def test_scene_is_deterministic(self):
        first = synthetic.make_scene(11, grid=32)
        second = synthetic.make_scene(11, grid=32)
        self.assertTrue(torch.equal(first.inputs, second.inputs))
        self.assertTrue(torch.equal(first.target, second.target))

    def test_measurement_mask_matches_sparse_channel(self):
        scene = synthetic.make_scene(3, grid=32)
        mask = scene.inputs[5]
        sparse = scene.inputs[4]
        self.assertTrue(torch.equal(sparse > 0, mask > 0))
        self.assertGreater(int(mask.sum()), 0)

    def test_normalization_roundtrip(self):
        values = torch.tensor([-90.0, -50.0, -20.0])
        restored = synthetic.denormalize_rssi(synthetic.normalize_rssi(values))
        self.assertTrue(torch.allclose(values, restored, atol=1e-5))


class RealDataTests(unittest.TestCase):
    def test_canvas_flip(self):
        points = [{"x": 0.9, "y": 6.0, "rssi": -40.0}]
        flipped = realdata.to_canvas(points, 12.643, True)
        self.assertAlmostEqual(flipped[0]["x"], 12.643 - 0.9, places=6)
        kept = realdata.to_canvas(points, 3.61, False)
        self.assertAlmostEqual(kept[0]["x"], 0.9, places=6)

    def test_real_scene_shapes_when_data_present(self):
        data_dir = Path(__file__).resolve().parents[1] / "data" / "processed" / "batches"
        csv_path = data_dir / "room1_batch1.csv"
        if not csv_path.exists():
            self.skipTest("processed dataset not installed")
        scene = realdata.build_scene(
            "room1_batch1", data_dir, grid=32, input_fraction=0.3, seed=0
        )
        self.assertEqual(tuple(scene.inputs.shape), (7, 32, 32))
        self.assertGreater(scene.meta["input_points"], 0)
        self.assertGreater(scene.meta["label_points"], 0)
        self.assertAlmostEqual(
            float(scene.inputs[5].sum()), float(scene.meta["input_points"]), delta=1e-3
        )


class ModelTests(unittest.TestCase):
    def test_forward_shape(self):
        model = UNet(in_channels=7, base=8)
        output = model(torch.rand(2, 7, 64, 64))
        self.assertEqual(tuple(output.shape), (2, 1, 64, 64))
        self.assertGreaterEqual(float(output.detach().min()), 0.0)
        self.assertLessEqual(float(output.detach().max()), 1.0)

    def test_masked_loss_ignores_masked_cells(self):
        prediction = torch.zeros(1, 1, 4, 4)
        target = torch.ones(1, 1, 4, 4)
        mask = torch.zeros(1, 1, 4, 4)
        mask[..., 0, 0] = 1.0
        loss = masked_l1(prediction, target, mask)
        self.assertAlmostEqual(float(loss), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
