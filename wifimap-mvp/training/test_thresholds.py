# -*- coding: utf-8 -*-
"""Front-end / back-end five-level threshold consistency test."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from training.binning import BIN_COLORS, BIN_LABELS, THRESHOLDS
from training.realdata import PROJECT_ROOT


def _component_path() -> Path | None:
    for candidate in (
        PROJECT_ROOT / "frontend" / "src" / "components" / "HeatmapPreview.vue",
        PROJECT_ROOT / "frontend" / "components" / "HeatmapPreview.vue",
    ):
        if candidate.exists():
            return candidate
    return None


def _array(text: str, name: str):
    match = re.search(rf"{name}\s*=\s*\[(.*?)\]", text, flags=re.S)
    if not match:
        return None
    return match.group(1)


class ThresholdConsistencyTests(unittest.TestCase):
    def test_frontend_thresholds_match_backend(self):
        path = _component_path()
        if path is None:
            self.skipTest("HeatmapPreview.vue not installed")
        text = path.read_text(encoding="utf-8")
        edges = _array(text, "BIN_EDGES")
        labels = _array(text, "BIN_LABELS")
        colors = _array(text, "BIN_COLORS")
        self.assertIsNotNone(edges)
        self.assertIsNotNone(labels)
        self.assertIsNotNone(colors)
        self.assertEqual(tuple(float(value) for value in edges.split(",")), tuple(THRESHOLDS))
        # Labels use the UI's readable form; only the count is required to match.
        self.assertEqual(len(re.findall(r"'([^']*)'", labels)), len(BIN_LABELS))
        self.assertEqual(tuple(re.findall(r"'(#[0-9a-fA-F]{6})'", colors)), tuple(BIN_COLORS))


if __name__ == "__main__":
    unittest.main()
