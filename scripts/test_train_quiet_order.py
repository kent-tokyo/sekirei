import tempfile
import unittest
from pathlib import Path

from scripts.train_quiet_order import WEIGHTS, Position, fit, load, metrics


class QuietOrderTest(unittest.TestCase):
    def test_fitted_weights_lift_teacher_over_existing_order(self):
        rows = [(0, (i, 25, 45)) for i in range(4)]
        rows.append((0, (4, 22, 42)))
        train = [Position("train", 4, rows)] * 32
        weights = fit(train, 5, 0.04, 2048, 1)
        self.assertEqual(len(weights), WEIGHTS)
        self.assertEqual(fit(train, 5, 0.04, 2048, 1), weights)
        result = metrics([Position("validation", 4, rows)], weights)
        self.assertEqual(result["baseline_quiet_top3"], 0)
        self.assertEqual(result["learned_quiet_top3"], 1)
        self.assertEqual(result["quiet_order_changed"], 1)

    def test_rows_require_all_feature_bands(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "positions.tsv"
            path.write_text("board b -\t1\t2,0,22,41\t4,2,24,42\n")
            self.assertEqual(load(path)[0].label, 1)
            path.write_text("board b -\t1\t2,0,21,61\t4,2,24,42\n")
            with self.assertRaisesRegex(ValueError, "outside its band"):
                load(path)


if __name__ == "__main__":
    unittest.main()
