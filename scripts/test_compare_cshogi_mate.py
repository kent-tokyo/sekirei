#!/usr/bin/env python3
"""Unit tests for the cshogi mate comparison classifier (no cshogi needed)."""

import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "compare_cshogi_mate", Path(__file__).with_name("compare_cshogi_mate.py")
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
classify = MODULE.classify


class ClassifyTest(unittest.TestCase):
    def test_unknown_on_either_side_is_a_budget_result(self):
        self.assertEqual(classify("unknown", {"verdict": "mate", "pv": ["G*8h"]}, 5), "budget")
        self.assertEqual(classify("mate", {"verdict": "unknown"}, 5), "budget")

    def test_matching_verdicts_agree(self):
        self.assertEqual(classify("mate", {"verdict": "mate", "pv": ["a"]}, 5), "agree")
        self.assertEqual(classify("no_mate", {"verdict": "no_mate"}, 5), "agree")

    def test_quiet_mate_is_not_a_contradiction(self):
        # Sekirei may mate with quiet moves; cshogi only reads checks.
        self.assertEqual(classify("mate", {"verdict": "no_mate"}, 5), "quiet_mate")
        self.assertNotIn("quiet_mate", MODULE.CONTRADICTIONS)

    def test_disproof_contradicts_only_a_mate_inside_the_depth(self):
        short = {"verdict": "mate", "pv": ["a", "b", "c"]}
        long = {"verdict": "mate", "pv": list("abcdefg")}
        self.assertEqual(classify("no_mate", short, 5), "disproven_vs_mate")
        self.assertIn("disproven_vs_mate", MODULE.CONTRADICTIONS)
        self.assertEqual(classify("no_mate", long, 5), "beyond_depth")


if __name__ == "__main__":
    unittest.main()
