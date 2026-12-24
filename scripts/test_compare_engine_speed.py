import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_engine_speed import load_positions, search_signature, speed_change  # noqa: E402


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

    def test_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.sfen"
            path.write_text("# c\nstartpos moves 7g7f\n\nA b - 1\nsfen C w - 1\n", encoding="utf-8")
            self.assertEqual(load_positions(path, 1), ["startpos moves 7g7f", "sfen A b - 1", "sfen C w - 1"])
            self.assertEqual(load_positions(path, 2), ["startpos moves 7g7f", "sfen C w - 1"])


if __name__ == "__main__":
    unittest.main()
