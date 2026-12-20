"""Run with python -m unittest discover -s pipeline/tests."""
import importlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
tiled = importlib.import_module("05_tiled_eval")


class ApPerClassTests(unittest.TestCase):
    def test_high_score_tp_then_low_score_fp_keeps_ap_near_one(self):
        img = "brush.jpg"
        gts = {img: [(5, 0, 0, 32, 32)]}
        tp_only = {img: [(0, 0, 32, 32, 0.99, 5)]}
        with_fp = {img: [(0, 0, 32, 32, 0.99, 5), (64, 64, 96, 96, 0.70, 5)]}
        self.assertAlmostEqual(tiled.ap_per_class(tp_only, gts)["short_brush"], 1.0)
        self.assertAlmostEqual(tiled.ap_per_class(with_fp, gts)["short_brush"], 1.0)
