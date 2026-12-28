import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recheck_gensfen_diagnostics import (
    Sample, audit_pairs, compare_metric, completed_result, select_pairs,
)


class DeepRecheckTest(unittest.TestCase):
    @staticmethod
    def sample(game, gap, *, ply=45, checked=False, retained=True, move="7g7f"):
        return Sample(game, [], ply, 5, 30, move, gap, checked, retained)

    def test_stratified_matching_uses_top_tenth_and_disjoint_games(self):
        samples = [self.sample(f"source-{index}", 800 - index) for index in range(24)]
        samples.extend([
            self.sample("checked", 900, checked=True),
            self.sample("excluded", 950, retained=False),
            self.sample("drop", 920, move="P*6d"),
        ])
        pairs = list(select_pairs(samples, per_phase=20, seed=1))
        self.assertEqual([high.game for high, _ in pairs], [])  # top three lack matched controls
        samples.append(self.sample("control-check", 3, checked=True))
        samples.append(self.sample("control-excluded", 4, retained=False))
        samples.append(self.sample("control-drop", 5, move="P*4e"))
        pairs = list(select_pairs(samples, per_phase=20, seed=1))
        self.assertEqual([high.game for high, _ in pairs], ["excluded", "drop", "checked"])
        self.assertEqual(len({sample.game for pair in pairs for sample in pair}), 6)
        self.assertTrue(all(high.stratum == control.stratum for high, control in pairs))

    def test_completed_result_ignores_bounds_abort_and_same_depth(self):
        lines = [
            "info depth 5 score cp 30 nodes 2000 pv 7g7f",
            "info depth 6 score cp -80 nodes 9000 pv 3g3f 7c7d",
            "info depth 7 score cp 99 upperbound nodes 16000 pv 9g9f",
            "bestmove 4g4f",
        ]
        result = completed_result(lines, 5)
        self.assertEqual(result["bestmove"], "3g3f")
        self.assertEqual(result["sign"], -1)
        self.assertIsNone(completed_result(lines, 6))
        mate = completed_result(["info depth 6 score mate + nodes 4200 pv 5e5d"], 5)
        self.assertEqual(mate["sign"], 1)

    def test_only_complete_pairs_enter_diagnostic_rates(self):
        pairs = [(self.sample("high", 150), self.sample("control", 5)),
                 (self.sample("no-deeper", 130), self.sample("unused", 12))]
        with patch("recheck_gensfen_diagnostics.recheck_lines", side_effect=[
            ["info depth 7 score cp -10 nodes 1000 pv 3g3f"],
            ["info depth 6 score cp 10 nodes 1000 pv 7g7f"],
            ["info depth 5 score cp 10 nodes 1000 pv 3g3f"],
            ["info depth 7 score cp 10 nodes 1000 pv 7g7f"],
        ]):
            audit, eligible = audit_pairs(pairs, object(), 10, 36_000)
        self.assertFalse(audit[1]["paired_deeper_result"])
        for metric in ("opposite_sign", "different_bestmove"):
            summary = compare_metric(eligible, metric)
            self.assertEqual(summary["high_rate"], 1.0)
            self.assertEqual(summary["random_rate"], 0.0)
            self.assertEqual(summary["paired_p_two_sided"], 1.0)
        self.assertIsNone(compare_metric([], "opposite_sign")["high_rate"])


if __name__ == "__main__":
    unittest.main()
