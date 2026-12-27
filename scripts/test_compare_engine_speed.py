import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_engine_speed import (  # noqa: E402
    Engine, InterruptedSample, load_positions, main, resume_ratios, search_signature, speed_change,
)


class CompareEngineSpeedTest(unittest.TestCase):
    def test_signature_ignores_only_timing(self):
        a = ["info depth 3 nodes 50 nps 100 time 5 score cp 7 pv 7g7f\n", "bestmove 7g7f\n"]
        slower = [a[0].replace("nps 100 time 5", "nps 50 time 10"), a[1]]
        other_nodes = [a[0].replace("nodes 50", "nodes 51"), a[1]]
        self.assertEqual(search_signature(a), search_signature(slower))
        self.assertNotEqual(search_signature(a), search_signature(other_nodes))
        self.assertNotEqual(search_signature(a), search_signature([a[0], "bestmove 2g2f\n"]))

    def test_speed_change(self):
        change, margin = speed_change([math.log(1.02)] * 4)
        self.assertAlmostEqual(change, 2.0)
        self.assertAlmostEqual(margin, 0.0)
        self.assertEqual(speed_change([0.1])[1], math.inf)

    def test_resume_starts_at_the_first_incomplete_abba_block(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in ("base", "candidate", "r6"):
                (folder / name).write_bytes(name.encode())
            (folder / "positions").write_text("startpos\nstartpos moves 7g7f\n", encoding="utf-8")
            args = [
                "compare_engine_speed", "--baseline", str(folder / "base"),
                "--candidate", str(folder / "candidate"), "--evalfile", str(folder / "r6"),
                "--positions", str(folder / "positions"), "--every", "1",
                "--checkpoint", str(folder / "checkpoint.json"), "--repeats", "1",
            ]

            visits = []

            class FakeEngine:
                def __init__(self, binary, _weights):
                    self.binary = binary.name

                def close(self):
                    pass

                def search(self, position, _nodes):
                    visits.append((self.binary, position))
                    if len(visits) == 6:
                        raise KeyboardInterrupt
                    return (2.0 if self.binary == "base" else 1.0, ["bestmove 2g2f"])

            with patch("compare_engine_speed.Engine", FakeEngine), redirect_stdout(io.StringIO()):
                with patch.object(sys, "argv", args):
                    self.assertEqual(main(), 3)
                saved = json.loads((folder / "checkpoint.json").read_text())
                self.assertEqual(len(saved["log_ratios"]), 1)
                with patch.object(sys, "argv", [*args, "--resume"]):
                    self.assertEqual(main(), 0)

            self.assertEqual(visits[6:], [
                (side, "startpos moves 7g7f") for side in ("base", "candidate", "candidate", "base")
            ])
            (folder / "candidate").write_bytes(b"changed")
            with patch.object(sys, "argv", [*args, "--resume"]), self.assertRaises(SystemExit):
                with patch("sys.stderr", new=io.StringIO()):
                    main()

    def test_idle_interruption_does_not_keep_the_block_that_overlapped(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in ("base", "candidate", "r6"):
                (folder / name).write_bytes(name.encode())
            (folder / "positions").write_text("startpos\nstartpos moves 7g7f\n", encoding="utf-8")
            args = [
                "compare_engine_speed", "--baseline", str(folder / "base"),
                "--candidate", str(folder / "candidate"), "--evalfile", str(folder / "r6"),
                "--positions", str(folder / "positions"), "--every", "1", "--idle-only",
                "--checkpoint", str(folder / "checkpoint.json"),
            ]
            with (
                patch.object(sys, "argv", args),
                patch("compare_engine_speed.check_idle"),
                patch("compare_engine_speed.Engine") as engine,
                patch("compare_engine_speed.IdleMonitor.check") as idle,
                redirect_stdout(io.StringIO()),
            ):
                engine.return_value.search.return_value = (1.0, ["bestmove 2g2f"])
                idle.side_effect = [None, None, None, InterruptedSample("busy after second block")]
                self.assertEqual(main(), 3)
                self.assertEqual(engine.return_value.search.call_count, 8)
            saved = json.loads((folder / "checkpoint.json").read_text())
            self.assertEqual(saved["log_ratios"], [0.0])

    def test_mismatch_checkpoint_cannot_be_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            path.write_text(json.dumps({
                "identity": {}, "log_ratios": [0.0], "failed_position": "startpos",
            }))
            with self.assertRaisesRegex(ValueError, "search mismatch"):
                resume_ratios(path, {}, 2)

    def test_engine_refuses_to_measure_an_unacknowledged_evaluator(self):
        with patch("compare_engine_speed.subprocess.Popen") as popen:
            process = popen.return_value
            process.stdout = iter(["usiok\n", "readyok\n"])
            process.poll.return_value = None
            with self.assertRaisesRegex(RuntimeError, "did not load"):
                Engine(Path("engine"), Path("r6"))
            process.kill.assert_called_once()
            process.wait.assert_called_once()

    def test_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.sfen"
            path.write_text("# c\nstartpos moves 7g7f\n\nA b - 1\nsfen C w - 1\n", encoding="utf-8")
            self.assertEqual(load_positions(path, 1), ["startpos moves 7g7f", "sfen A b - 1", "sfen C w - 1"])
            self.assertEqual(load_positions(path, 2), ["startpos moves 7g7f", "sfen C w - 1"])


if __name__ == "__main__":
    unittest.main()
