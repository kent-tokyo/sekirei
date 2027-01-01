import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_next_eval_policy as p


@unittest.skipIf(torch is None, "needs torch")
class PolicyTests(unittest.TestCase):
    def moves(self, best: int, legal: list[int]) -> "np.ndarray":
        row = np.zeros(1, p.ROW)
        bits = np.zeros(p.MOVES, np.uint8)
        bits[legal] = 1
        row["best"], row["count"] = best, len(legal)
        row["legal"] = np.packbits(bits, bitorder="little")
        return row

    def test_move_numbers_match_the_rust_table(self) -> None:
        self.assertEqual(len(p.LABELS), p.MOVES)
        # The same numbers are asserted in crates/sekirei-next-eval/tests/policy.rs.
        self.assertEqual([int(p.LABELS[n]) for n in (0, 748, 1495)], [0, 1081, 2186])

    def test_illegal_moves_do_not_count_and_ties_count_half(self) -> None:
        scores = torch.zeros(1, p.MOVES)
        scores[0, 5], scores[0, 6], scores[0, 7] = 9.0, 2.0, 1.0
        self.assertEqual(p.ranks(scores, self.moves(7, [6, 7, 8]))[0], 1)
        self.assertEqual(p.ranks(scores, self.moves(8, [6, 8, 9, 10]))[0], 2)

    def test_frequency_divides_by_how_often_a_move_was_legal(self) -> None:
        rows = np.concatenate([self.moves(3, [3, 4])] * 20 + [self.moves(4, [4])] * 5)
        table = p.frequency(rows)
        self.assertGreater(table[3], table[4])
        self.assertGreater(table[4], table[9])


if __name__ == "__main__":
    unittest.main()
