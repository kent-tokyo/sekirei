import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_yaneuraou_gauges import OPPONENT, checked_option_changes, comparable_conditions, read_gauge, statistics
from run_parallel_sprt import SCHEMA
from sekirei_tools.artifacts import file_sha256


class FixedGaugeComparisonTest(unittest.TestCase):
    def test_paired_identical_outcomes_have_zero_width(self):
        scores = {0: 3, 1: 1, 2: 4, 3: 0}
        result = statistics(scores, scores, 1, 1000)
        self.assertEqual(result["change_score_percentage_points"], 0)
        self.assertEqual(result["change_score_ci95"], [0, 0])
        self.assertEqual(result["change_elo_vs_yaneuraou"], 0)
        self.assertGreater(result["bootstrap_replicates_with_extreme_scores"], 0)

    def test_later_gauge_uses_the_same_resampled_openings(self):
        baseline = {0: 2, 1: 2, 2: 3}
        candidate = {0: 3, 1: 3, 2: 4}
        result = statistics(baseline, candidate, 23, 2000)
        self.assertAlmostEqual(result["change_score_percentage_points"], 25)
        for end in result["change_score_ci95"]:
            self.assertAlmostEqual(end, 25)
        self.assertGreater(result["change_elo_vs_yaneuraou"], 0)

    def test_only_engine_identity_and_its_weight_can_change(self):
        a = {"engine1_sha256": "a", "engine2_sha256": "op",
             "options1": ["Threads=1", "Hash=64", "EvalFile=sha256:r9"]}
        b = {"engine1_sha256": "b", "engine2_sha256": "op", "only": None,
             "options1": ["Threads=1", "Hash=64", "EvalFile=sha256:r10"]}
        self.assertEqual(comparable_conditions(a), comparable_conditions(b))
        b["options1"][0] = "Threads=2"
        self.assertNotEqual(comparable_conditions(a), comparable_conditions(b))

    def test_candidate_option_changes_must_match_the_exact_recorded_values(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "quiet-order.txt"
            model.write_text("quiet-order table\n")
            fingerprint = f"sha256:{file_sha256(model)}"
            baseline = {"engine1_sha256": "old", "options1": ["Threads=1", "FV_SCALE=24"],
                        "byoyomi": 1000, "engine2_sha256": OPPONENT}
            candidate = {**baseline, "engine1_sha256": "new", "options1": [
                *baseline["options1"], "T_V2_RED_SCALE=400", f"QuietOrderFile={fingerprint}",
            ]}
            declared = ["T_V2_RED_SCALE=400", f"QuietOrderFile={model}"]
            self.assertEqual(checked_option_changes(baseline, candidate, declared), {
                "T_V2_RED_SCALE": {"baseline": None, "candidate": "400"},
                "QuietOrderFile": {"baseline": None, "candidate": fingerprint},
            })
            with self.assertRaisesRegex(ValueError, "gauge conditions differ: options1"):
                checked_option_changes(baseline, candidate)
            with self.assertRaisesRegex(ValueError, "fixed gauge options"):
                checked_option_changes(baseline, candidate, [*declared, "Threads=1"])
            with self.assertRaisesRegex(ValueError, "gauge conditions differ: byoyomi"):
                checked_option_changes(baseline, {**candidate, "byoyomi": 2000}, declared)
            model.write_text("changed quiet-order table\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                checked_option_changes(baseline, candidate, declared)

    def test_incomplete_and_duplicate_pairs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            conditions = {
                "sprt": None, "pairs_limit": 2, "positions_sha256": "p",
                "engine2_sha256": OPPONENT, "byoyomi": 1000, "time": None,
                "max_moves": 320, "options2": ["NodesLimit=160000"],
                "options1": ["Threads=1", "Hash=64", "FV_SCALE=24", "EvalFile=sha256:r9"],
            }
            summary = {
                "conditions": conditions, "schema": SCHEMA, "verdict": "complete",
                "errors": 0, "pairs_completed": 2,
                "game_counts": {"engine1_wins": 2, "draws": 1, "engine2_wins": 1},
            }
            (path / "summary.json").write_text(json.dumps(summary))
            a = {"pair": 0, "position_index": 0, "pair_score": 1.5,
                 "engine1_wins": 1, "draws": 1, "engine2_wins": 0}
            b = {"pair": 1, "position_index": 1, "pair_score": 1.0,
                 "engine1_wins": 1, "draws": 0, "engine2_wins": 1}
            pairs = path / "pairs.jsonl"
            pairs.write_text("".join(json.dumps(row) + "\n" for row in (b, a)))
            self.assertEqual(read_gauge(path, "p", 2)[1], {0: 3, 1: 2})
            pairs.write_text(json.dumps(a) + "\n" + json.dumps(b))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                read_gauge(path, "p", 2)
            pairs.write_text((json.dumps(a) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_gauge(path, "p", 2)


if __name__ == "__main__":
    unittest.main()
