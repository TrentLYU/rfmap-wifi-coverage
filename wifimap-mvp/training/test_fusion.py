# -*- coding: utf-8 -*-
"""Tests for 9-channel feature-fusion and L-shaped synthetic scenes."""

from __future__ import annotations

import unittest

import torch

from training.synthetic import make_scene


class FeatureFusionTests(unittest.TestCase):
    def test_nine_channels_and_target_unchanged(self):
        base = make_scene(7, grid=32, points_range=(3, 8))
        fusion = make_scene(7, grid=32, points_range=(3, 8), feature_fusion=True)
        self.assertEqual(tuple(base.inputs.shape), (7, 32, 32))
        self.assertEqual(tuple(fusion.inputs.shape), (9, 32, 32))
        self.assertTrue(torch.equal(base.target, fusion.target))
        self.assertTrue(torch.equal(base.target_mask, fusion.target_mask))
        self.assertFalse(torch.allclose(fusion.inputs[7], fusion.inputs[8], atol=1e-6))
        self.assertEqual(fusion.meta["channels"], 9)

    def test_l_shape_masks_outside_and_samples_inside(self):
        scene = make_scene(11, grid=32, points_range=(3, 8), l_shape=True)
        self.assertLess(float(scene.target_mask.mean()), 1.0)
        self.assertGreater(float(scene.target_mask.mean()), 0.4)
        outside = scene.target_mask[0] < 0.5
        self.assertEqual(float(scene.target[0][outside].abs().sum()), 0.0)
        inside = scene.inputs[5] > 0.5
        self.assertEqual(float(inside[outside].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
