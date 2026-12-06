# -*- coding: utf-8 -*-
"""Acceptance tests for blend evaluation and the deployment/LOO-AP helpers."""

from __future__ import annotations

import unittest
from pathlib import Path

from training.deploy_eval import input_isolation_ok, sha256_file, split_from_manifest
from training.evaluation import acceptance, aggregate, load_predictions
from training.loo_ap import FOLDS
from training.realdata import PROJECT_ROOT, resolve_data_dir

PER_POINT = PROJECT_ROOT / "training" / "runs_opt_v2" / "E1_per_point.csv"
try:
    DATA_DIR = resolve_data_dir()
except FileNotFoundError:
    DATA_DIR = None


class BlendAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PER_POINT.exists():
            raise unittest.SkipTest("E1_per_point.csv not installed")
        cls.data = load_predictions(PER_POINT)

    def test_endpoints_are_pointwise_equal(self):
        result = acceptance(self.data)
        self.assertTrue(result["alpha_endpoints_pointwise_equal"])

    def test_review_aggregate_values(self):
        result = acceptance(self.data)
        self.assertTrue(result["four_batch_matches_3_7568"])
        self.assertTrue(result["room_equal_matches_4_2745"])
        self.assertAlmostEqual(result["alpha_0_5_four_batch_equal"], 3.7568, places=4)
        self.assertAlmostEqual(result["alpha_0_5_room_equal"], 4.2745, places=4)

    def test_alpha_zero_and_one_are_single_methods(self):
        physical = aggregate(self.data, 0.0)
        idw = aggregate(self.data, 1.0)
        self.assertAlmostEqual(physical["four_batch_equal"], 3.8914, places=4)
        self.assertAlmostEqual(idw["four_batch_equal"], 4.1417, places=4)


class DeployHelperTests(unittest.TestCase):
    def test_split_from_manifest(self):
        manifest = {"3": {"0": {"input_ids": [1, 2, 3], "label_ids": [4, 5]}}}
        inputs, labels = split_from_manifest(manifest, 3, 0)
        self.assertEqual(inputs, [1, 2, 3])
        self.assertEqual(labels, [4, 5])

    def test_input_isolation(self):
        if DATA_DIR is None:
            self.skipTest("batch CSVs not installed")
        split = {"input_ids": [0, 1, 2], "label_ids": [3, 4, 5, 6, 7]}
        self.assertTrue(input_isolation_ok("room1_batch1", DATA_DIR, split, "path_residual"))

    def test_sha256(self):
        path = PROJECT_ROOT / "training" / "runs_opt_v2" / "weights_sha256.json"
        if not path.exists():
            self.skipTest("weights manifest not installed")
        self.assertEqual(len(sha256_file(path)), 64)


class LooApFoldTests(unittest.TestCase):
    def test_targets_and_sources_are_disjoint(self):
        targets = set()
        for fold in FOLDS:
            self.assertNotIn(fold["target"], fold["sources"])
            targets.add(fold["target"])
        self.assertEqual(len(targets), 3)


if __name__ == "__main__":
    unittest.main()
