"""Stdlib-only contract tests for the SPSA runner."""

import contextlib
import importlib.util
import io
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("spsa", ROOT / "scripts" / "spsa.py")
SPSA = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SPSA)


MATCH_STDOUT = (
    "Game    1: sekirei (Black) vs sekirei (White) → Engine1 Win  (80 moves)\n"
    "Game    2: sekirei (White) vs sekirei (Black) → Draw (max moves)  (512 moves)\n"
    "=== Results after 2 games ===\n"
)


class ArgumentContractTest(unittest.TestCase):
    def setUp(self):
        self.common = [
            "--engine",
            "target/release/sekirei",
            "--params",
            "params.txt",
            "--games",
            "2",
            "--openings",
            "openings.sfen",
        ]

    def assert_rejected(self, argv):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            SPSA.parse_args(argv)

    def test_material_baseline_is_explicit_and_exclusive(self):
        self.assert_rejected(self.common)
        self.assert_rejected(self.common + ["--baseline", "external"])
        self.assert_rejected(
            self.common + ["--baseline", "material", "--eval-file", "network.bin"]
        )

    def test_nnue_baseline_needs_an_existing_weight(self):
        self.assert_rejected(self.common + ["--baseline", "nnue"])
        self.assert_rejected(
            self.common + ["--baseline", "nnue", "--eval-file", "/no/such.bin"]
        )
        with tempfile.NamedTemporaryFile() as weight:
            args = SPSA.parse_args(
                self.common + ["--baseline", "nnue", "--eval-file", weight.name]
            )
        self.assertEqual(args.fv_scale, 24)

    def test_colour_swapped_pair_count_is_required(self):
        odd = self.common.copy()
        odd[odd.index("2")] = "3"
        self.assert_rejected(odd + ["--baseline", "material"])

    def test_valid_material_contract_uses_workspace_match_binary(self):
        args = SPSA.parse_args(self.common + ["--baseline", "material"])
        self.assertEqual(args.baseline, "material")
        self.assertEqual(args.match, "target/release/sekirei-match")


class RunnerContractTest(unittest.TestCase):
    def make_args(self, directory: str) -> SimpleNamespace:
        opening = Path(directory) / "openings.sfen"
        opening.write_text("startpos\n", encoding="utf-8")
        return SimpleNamespace(
            games=2,
            state=str(Path(directory) / "state.json"),
            openings=str(opening),
            baseline="material",
            match="target/release/sekirei-match",
            engine="target/release/sekirei",
            byoyomi=10,
        )

    @staticmethod
    def parameters():
        return [
            {
                "name": "RFP_MARGIN",
                "start": 152.0,
                "c_end": 2.0,
                "r_end": 0.002,
                "min": 20,
                "max": 400,
            }
        ]

    def test_match_command_contains_only_material_contract_options(self):
        with tempfile.TemporaryDirectory() as directory:
            tuner = SPSA.Spsa(self.make_args(directory), self.parameters())
            job = {
                "plus": {"RFP_MARGIN": 154},
                "minus": {"RFP_MARGIN": 150},
                "opening": "startpos",
            }
            completed = mock.Mock(
                returncode=0,
                stdout=MATCH_STDOUT,
                stderr="",
            )
            with mock.patch.object(
                SPSA.subprocess, "run", return_value=completed
            ) as run:
                self.assertEqual(tuner.play(job), (1, 0, 1))

        command = run.call_args.args[0]
        joined = " ".join(command)
        self.assertNotIn("EvalFile", joined)
        self.assertNotIn("NnueOutput", joined)
        self.assertNotIn("FV_SCALE", joined)
        for side in ("--engine-option1", "--engine-option2"):
            selected = [
                command[index + 1]
                for index, item in enumerate(command[:-1])
                if item == side
            ]
            self.assertIn("Threads=1", selected)
            self.assertIn("SpecTopN=0", selected)
            self.assertIn("UseBook=false", selected)
            self.assertTrue(
                any(item.startswith("T_RFP_MARGIN=") for item in selected)
            )

    def test_nnue_weight_goes_to_both_arms_and_binds_the_state(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(directory)
            weight = Path(directory) / "net.bin"
            weight.write_bytes(b"one")
            args.baseline = "nnue"
            args.eval_file = str(weight)
            args.fv_scale = 24
            tuner = SPSA.Spsa(args, self.parameters())
            job = {
                "plus": {"RFP_MARGIN": 154},
                "minus": {"RFP_MARGIN": 150},
                "opening": "startpos",
            }
            completed = mock.Mock(
                returncode=0, stdout=MATCH_STDOUT, stderr=""
            )
            with mock.patch.object(
                SPSA.subprocess, "run", return_value=completed
            ) as run:
                tuner.play(job)
            command = run.call_args.args[0]
            for side in ("--engine-option1", "--engine-option2"):
                selected = [
                    command[index + 1]
                    for index, item in enumerate(command[:-1])
                    if item == side
                ]
                self.assertIn(f"EvalFile={weight}", selected)
                self.assertIn("FV_SCALE=24", selected)
            tuner.apply(
                {"delta": {"RFP_MARGIN": 1}, "ck": {"RFP_MARGIN": 1.0},
                 "ak": {"RFP_MARGIN": 0.0}},
                0, 0, 2,
            )
            weight.write_bytes(b"two")
            with self.assertRaisesRegex(SystemExit, "evaluator contract"):
                SPSA.Spsa(args, self.parameters())

    def test_failed_match_leaves_the_pair_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(directory)
            args.stop_file = str(Path(directory) / "STOP")
            tuner = SPSA.Spsa(args, self.parameters())
            result = mock.Mock(returncode=0, stderr="", stdout=MATCH_STDOUT.replace(
                "Engine1 Win", "Engine1 Win (time forfeit)",
            ))
            with mock.patch.object(SPSA.subprocess, "run", return_value=result):
                with contextlib.redirect_stderr(io.StringIO()):
                    tuner.worker()
            self.assertTrue(tuner.failed)
            self.assertEqual(tuner.state["done"], 0)
            reloaded = SPSA.Spsa(args, self.parameters())
            self.assertEqual(reloaded.next_job(), tuner.state["pending"]["1"])

    def test_out_of_order_bspsa_resume_keeps_inflight_options(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(directory)
            args.games = 6
            args.seed = 91
            args.method = "bspsa"
            args.bspsa_tau = 0.9
            params = self.parameters()
            tuner = SPSA.Spsa(args, params)
            first = tuner.next_job()
            second = tuner.next_job()
            tuner.apply(second, 2, 0, 0)
            reloaded = SPSA.Spsa(args, params)
            self.assertEqual(reloaded.state["covariance"], tuner.state["covariance"])
            self.assertEqual(reloaded.state["done"], 1)
            self.assertEqual(reloaded.next_job(), first)
            reloaded.apply(first, 0, 0, 2)
            last = reloaded.next_job()
            self.assertEqual(last["k"], 3)
            reloaded.apply(last, 0, 1, 1)
            self.assertIsNone(reloaded.next_job())
            self.assertEqual(reloaded.state["pending"], {})
            self.assertEqual(reloaded.state["done"], 3)
            args.method = "spsa"
            with self.assertRaisesRegex(SystemExit, "evaluator contract"):
                SPSA.Spsa(args, params)

    def test_legacy_state_without_evaluator_contract_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(directory)
            old_state = Path(directory) / "old-external-state.json"
            old_state.write_text(
                '{"n_iter": 1, "theta": {"RFP_MARGIN": 152}, "done": 0}',
                encoding="utf-8",
            )
            args.state = str(old_state)
            with self.assertRaisesRegex(SystemExit, "evaluator contract"):
                SPSA.Spsa(args, self.parameters())


class BayesianUpdateTest(unittest.TestCase):
    def test_asymmetric_options_use_the_actual_midpoint(self):
        mean, cov = SPSA.bayesian_update(
            [0.0, 7.0], [[1.0, 0.0], [0.0, 4.0]],
            [2, 7], [0, 7], [1.0, 1.0], 1.0, 0,
        )
        self.assertAlmostEqual(mean[0], 0.8)
        self.assertAlmostEqual(cov[0][0], 0.2)
        self.assertEqual(mean[1], 7.0)
        self.assertEqual(cov[1][1], 4.0)

    def test_identical_options_provide_no_information(self):
        mean, cov = [3.0], [[1.0]]
        self.assertEqual(
            SPSA.bayesian_update(mean, cov, [3], [3], [1.0], 0.9, 2),
            (mean, cov),
        )

    def test_noisy_quadratic_converges_to_known_optimum(self):
        rng = random.Random(12)
        mean, cov = [-6.0, 7.0], [[100.0, 0.0], [0.0, 100.0]]
        target, sigma, tau = [3, -2], [10.0, 10.0], 0.7
        for _ in range(4_000):
            shifts = [rng.choice((-3, 3)), rng.choice((-3, 3))]
            plus = [round(x + d) for x, d in zip(mean, shifts)]
            minus = [round(x - d) for x, d in zip(mean, shifts)]
            expected = sum((p - m) * (t - (p + m) / 2) / s**2
                           for p, m, t, s in zip(plus, minus, target, sigma))
            # Discrete pair observations with the same local mean.
            result = (1 if rng.random() < 0.5 + expected / 2 else -1)
            mean, cov = SPSA.bayesian_update(mean, cov, plus, minus, sigma, tau, result)
        for estimate, expected in zip(mean, target):
            self.assertLess(abs(estimate - expected), 0.6)
        self.assertLess(cov[0][0], 0.1)
        self.assertAlmostEqual(cov[0][1], cov[1][0])


if __name__ == "__main__":
    unittest.main()
