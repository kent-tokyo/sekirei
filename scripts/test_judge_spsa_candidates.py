import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_spsa_candidates import ACCEPTED, compare, finalists, load_state, run_standard
from spsa import FIXED_OPTIONS


class FinalistTest(unittest.TestCase):
    def test_compare_deduplicates_and_uses_only_standard_verdicts(self):
        calls = []

        def run(method, candidate, baseline):
            calls.append((method, candidate, baseline))
            return "pairs_limit_reached" if baseline else ACCEPTED

        results = compare([{"A": 2}, {"A": 2}], run)
        self.assertEqual(len(calls), 1)
        self.assertTrue(results["identical_proposals"])
        self.assertEqual(results["choice"], "spsa")

        calls.clear()
        results = compare([{"A": 2}, {"A": 3}], run)
        self.assertEqual(calls[-1], ("bspsa-vs-spsa", {"A": 3}, {"A": 2}))
        self.assertEqual(results["head_to_head"], "pairs_limit_reached")
        self.assertEqual(results["choice"], "spsa")

        calls.clear()
        self.assertEqual(compare([{}, {"A": 3}], run)["choice"], "bspsa")
        self.assertEqual(calls, [("bspsa", {"A": 3}, {})])

    def test_matching_finished_estimates_are_clamped_against_engine_defaults(self):
        binaries = {"engine": "engine", "match": "match", "eval_sha256": "r6"}
        contract = {
            "method": "spsa", "prior": None, "evaluator": "nnue", "fv_scale": 24,
            "fixed_options": list(FIXED_OPTIONS),
            "params": [{"name": "V2", "min": 1, "max": 100}],
            **binaries,
        }
        spsa = {"contract": contract, "theta": {"V2": 21.0}, "n_iter": 5, "seed": 1}
        bspsa = copy.deepcopy(spsa)
        bspsa["contract"].update(method="bspsa", prior={"mean": 1})
        bspsa["theta"]["V2"] = 110.0
        ranges = {"V2": (21, 1, 100)}
        self.assertEqual(finalists(spsa, bspsa, ranges, binaries), [{}, {"V2": 100}])
        bspsa["seed"] = 2
        with self.assertRaisesRegex(ValueError, "matching tuning conditions"):
            finalists(spsa, bspsa, ranges, binaries)

    def test_standard_sprt_uses_requested_limits_and_same_r6(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            args = SimpleNamespace(
                out_dir=folder, engine=folder / "engine", match=folder / "match",
                eval_file=folder / "r6.bin", concurrency=3,
            )
            observed = []

            def fake_runner(argv):
                observed.extend(argv)
                output = folder / "candidate"
                output.mkdir()
                (output / "summary.json").write_text(json.dumps({"verdict": ACCEPTED}))
                return 0

            with patch("judge_spsa_candidates.sprt.main", side_effect=fake_runner):
                self.assertEqual(run_standard(args, "candidate", {"V2": 3}, {}), ACCEPTED)
            def value(flag):
                return observed[observed.index(flag) + 1]
            self.assertEqual(value("--sprt"), "0,10")
            self.assertEqual(value("--pairs"), "10000")
            self.assertEqual(value("--byoyomi"), "200")
            common = [observed[i + 1] for i, item in enumerate(observed) if item == "--option-both"]
            self.assertIn(f"EvalFile={args.eval_file.resolve()}", common)
            self.assertIn("FV_SCALE=24", common)
            self.assertIn("Threads=1", common)
            self.assertEqual(value("--option1"), "T_V2=3")

    def test_unfinished_pair_state_cannot_enter_sprt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pending.json"
            sample = {
                "contract": {"method": "spsa"}, "n_iter": 2, "iter": 2, "done": 1,
                "pending": {"2": {}}, "wins": 1, "losses": 0, "draws": 1,
            }
            path.write_text(json.dumps(sample))
            with self.assertRaisesRegex(ValueError, "unfinished"):
                load_state(path, "spsa")
            sample.update(done=2, pending={}, wins=2, losses=1)
            path.write_text(json.dumps(sample))
            self.assertEqual(load_state(path, "spsa"), sample)


if __name__ == "__main__":
    unittest.main()
