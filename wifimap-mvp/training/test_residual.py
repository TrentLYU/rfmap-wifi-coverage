# -*- coding: utf-8 -*-
"""Acceptance tests for the IDW-residual U-Net (8-channel model).

Run from the repository root:

    python -m unittest training.test_residual -v
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import torch

from training import realdata
from training.residual_compare import build_residual_model
from training.synthetic import RSSI_MAX, RSSI_MIN
from training.unet import UNet, masked_l1

try:
    DATA_DIR = realdata.resolve_data_dir()
except FileNotFoundError:
    DATA_DIR = None

SPAN = RSSI_MAX - RSSI_MIN


class ZeroResidualTests(unittest.TestCase):
    def test_zero_head_outputs_idw_channel(self):
        model = UNet(in_channels=8, base=8, residual=True)
        model.eval()
        inputs = torch.rand(2, 8, 32, 32)
        with torch.no_grad():
            output = model(inputs)
        self.assertTrue(torch.allclose(output, inputs[:, 7:8], atol=1e-6, rtol=0))

    def test_nine_channel_zero_head_outputs_physical_base(self):
        model = UNet(in_channels=9, base=8, residual=True, base_channel=8)
        model.eval()
        inputs = torch.rand(2, 9, 32, 32)
        with torch.no_grad():
            output = model(inputs)
        self.assertTrue(torch.allclose(output, inputs[:, 8:9], atol=1e-6, rtol=0))

    def test_residual_head_is_zero_initialised(self):
        model = UNet(in_channels=8, base=8, residual=True)
        self.assertEqual(float(model.head.weight.detach().abs().sum()), 0.0)
        self.assertEqual(float(model.head.bias.detach().abs().sum()), 0.0)


class InputIsolationTests(unittest.TestCase):
    def test_outer_rssi_does_not_change_inputs(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0)
        outer = scene.labels[0]
        changed = realdata.build_scene(
            "room1_batch1",
            DATA_DIR,
            seed=0,
            rssi_overrides={outer["id"]: outer["rssi"] + 10.0},
        )
        self.assertTrue(torch.equal(scene.inputs, changed.inputs))
        self.assertEqual(outer["rssi"] + 10.0, changed.labels[0]["rssi"])

    def test_input_rssi_does_change_inputs(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0)
        inner = scene.input_points[0]
        changed = realdata.build_scene(
            "room1_batch1",
            DATA_DIR,
            seed=0,
            rssi_overrides={inner["id"]: inner["rssi"] + 10.0},
        )
        self.assertFalse(torch.equal(scene.inputs, changed.inputs))


class IdwChannelTests(unittest.TestCase):
    def test_eight_channels_and_channel_seven_is_idw(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0, add_idw=True)
        self.assertEqual(tuple(scene.inputs.shape), (8, 64, 64))
        self.assertEqual(scene.meta["channels"], 8)
        direct = realdata.idw_grid_values(
            scene.input_points, scene.meta["width_m"], scene.meta["depth_m"], 64
        )
        expected = (direct - RSSI_MIN) / SPAN
        self.assertTrue(torch.allclose(scene.inputs[7], expected, atol=1e-5, rtol=0))

    def test_nine_channels_idw_plus_physical(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene(
            "room1_batch1", DATA_DIR, seed=0, add_idw=True, base_mode="idw_physical"
        )
        self.assertEqual(tuple(scene.inputs.shape), (9, 64, 64))
        self.assertEqual(scene.meta["channels"], 9)
        direct = realdata.idw_grid_values(
            scene.input_points, scene.meta["width_m"], scene.meta["depth_m"], 64
        )
        expected = (direct - RSSI_MIN) / SPAN
        self.assertTrue(torch.allclose(scene.inputs[7], expected, atol=1e-5, rtol=0))
        self.assertFalse(torch.allclose(scene.inputs[7], scene.inputs[8], atol=1e-6))


class MaskedLossTests(unittest.TestCase):
    def test_loss_uses_only_allowed_cells(self):
        prediction = torch.zeros(1, 1, 4, 4)
        target = torch.ones(1, 1, 4, 4)
        mask = torch.zeros(1, 1, 4, 4)
        mask[..., 1, 1] = 1.0
        loss = masked_l1(prediction, target, mask)
        self.assertAlmostEqual(float(loss), 1.0, places=6)


class ResidualLoaderTests(unittest.TestCase):
    def test_nonzero_old_head_is_ignored(self):
        old_model = UNet(in_channels=7, base=8)
        old_state = old_model.state_dict()
        self.assertGreater(float(old_state["head.weight"].abs().sum()), 0.0)
        fake = {
            "model": old_state,
            "config": {"in_channels": 7, "base": 8, "grid": 64},
        }
        with mock.patch("torch.load", return_value=fake):
            model, _ = build_residual_model(Path("dummy.pth"))
        self.assertEqual(float(model.head.weight.detach().abs().sum()), 0.0)
        self.assertEqual(float(model.head.bias.detach().abs().sum()), 0.0)
        inputs = torch.rand(1, 8, 32, 32)
        with torch.no_grad():
            output = model(inputs)
        self.assertTrue(torch.allclose(output, inputs[:, 7:8], atol=1e-6, rtol=0))

    def test_nine_channel_loader_uses_physical_base(self):
        old_model = UNet(in_channels=7, base=8)
        fake = {
            "model": old_model.state_dict(),
            "config": {"in_channels": 7, "base": 8, "grid": 64},
        }
        with mock.patch("torch.load", return_value=fake):
            model, _ = build_residual_model(Path("dummy.pth"), in_channels=9, base_channel=8)
        self.assertEqual(float(model.head.weight.detach().abs().sum()), 0.0)
        inputs = torch.rand(1, 9, 32, 32)
        with torch.no_grad():
            output = model(inputs)
        self.assertTrue(torch.allclose(output, inputs[:, 8:9], atol=1e-6, rtol=0))


class IdwChannelPerturbationTests(unittest.TestCase):
    def test_outer_labels_do_not_change_any_input_channel(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        scene = realdata.build_scene("room1_batch1", DATA_DIR, seed=0, add_idw=True)
        overrides = {point["id"]: point["rssi"] + 7.0 for point in scene.labels}
        changed = realdata.build_scene(
            "room1_batch1", DATA_DIR, seed=0, add_idw=True, rssi_overrides=overrides
        )
        self.assertEqual(tuple(scene.inputs.shape), (8, 64, 64))
        self.assertTrue(torch.allclose(scene.inputs, changed.inputs, atol=0.0, rtol=0.0))


if __name__ == "__main__":
    unittest.main()
