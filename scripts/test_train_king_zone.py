import tempfile
import unittest
from pathlib import Path

from scripts.train_king_zone import WEIGHTS, errors, fit, load


class KingZoneTrainingTest(unittest.TestCase):
    def test_linear_correction_learns_signed_count(self):
        train = [("b", 50, {1: 1}), ("w", -50, {1: -1})] * 32
        weights = fit(train)
        self.assertEqual(len(weights), WEIGHTS)
        self.assertGreater(weights[1], 45)
        report = errors([("validation", 50, {1: 1})], weights)
        self.assertLess(report["adjusted_rmse_cp"], report["base_rmse_cp"])

    def test_reading_cancels_mirrored_signed_features(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples"
            path.write_text("board b -\t130\t155\t1:1\t1:-1\t80:1\n")
            self.assertEqual(load(path), [("board b -", 25, {1: 0, 80: 1})])
            path.write_text("board b -\t130\t155\t81:1\n")
            with self.assertRaisesRegex(ValueError, "invalid king-zone feature"):
                load(path)


if __name__ == "__main__":
    unittest.main()
