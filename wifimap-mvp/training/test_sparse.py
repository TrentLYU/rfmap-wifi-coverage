# -*- coding: utf-8 -*-
"""Sparse-budget generator tests: same scene truth, only the visible mask changes."""

from __future__ import annotations

import unittest

import torch

from training.synthetic import make_scene


class SparseBudgetTests(unittest.TestCase):
    def test_same_scene_same_truth_different_mask(self):
        dense = make_scene(123, points_range=(8, 100))
        sparse = make_scene(123, points_range=(3, 8))
        self.assertTrue(torch.equal(dense.target, sparse.target))
        self.assertTrue(torch.equal(dense.target_mask, sparse.target_mask))
        for channel in (0, 1, 2, 3, 6):
            self.assertTrue(torch.equal(dense.inputs[channel], sparse.inputs[channel]))
        self.assertFalse(torch.equal(dense.inputs[5], sparse.inputs[5]))
        self.assertGreaterEqual(int(sparse.inputs[5].sum()), 3)
        self.assertLessEqual(int(sparse.inputs[5].sum()), 8)

    def test_sparse_counts_stay_in_range(self):
        for seed in range(20):
            scene = make_scene(seed, grid=32, points_range=(3, 8))
            count = int(scene.inputs[5].sum())
            self.assertGreaterEqual(count, 3)
            self.assertLessEqual(count, 8)


if __name__ == "__main__":
    unittest.main()
