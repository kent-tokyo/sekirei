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
    import train_next_eval_teacher as t


def sq(file: int, rank: int) -> int:
    return (file - 1) * 9 + rank - 1


def position(*pieces) -> "torch.Tensor":
    tokens = torch.zeros(1, 95, dtype=torch.long)
    for square, piece in ((sq(5, 9), 8), (sq(5, 1), 22), *pieces):
        tokens[0, square] = piece
    return tokens


@unittest.skipIf(torch is None, "needs torch")
class EdgeTests(unittest.TestCase):
    def test_a_moved_blocker_changes_the_rook_ray(self) -> None:
        rook = (sq(2, 8), 7)
        near = t.ray_edges(position(rook, (sq(2, 6), 1)))[0]
        far = t.ray_edges(position(rook, (sq(2, 4), 1)))[0]
        self.assertEqual(near[rook[0], sq(2, 6)], 1)  # the blocker itself is reached
        self.assertEqual(near[rook[0], sq(2, 5)], 0)
        self.assertEqual(far[rook[0], sq(2, 5)], 1)
        self.assertEqual(far[rook[0], sq(2, 3)], 0)
        self.assertEqual(far[sq(2, 5), rook[0]], 7)
        self.assertEqual(far[rook[0], sq(3, 7)], 0)

    def test_bishops_and_lances_move_their_own_way(self) -> None:
        edges = t.ray_edges(position((sq(8, 8), 6), (sq(1, 9), 2), (sq(9, 1), 16)))[0]
        self.assertEqual(edges[sq(8, 8), sq(2, 2)], 2)
        self.assertEqual(edges[sq(1, 9), sq(1, 1)], 3)
        self.assertEqual(edges[sq(9, 1), sq(9, 9)], 6)
        self.assertEqual(edges[sq(1, 9), sq(2, 9)], 0)
        up = t.ray_edges(position((sq(1, 5), 2)))[0]
        self.assertEqual((up[sq(1, 5), sq(1, 4)], up[sq(1, 5), sq(1, 6)]), (3, 0))

    def test_drops_respect_two_pawns_dead_squares_and_pieces(self) -> None:
        tokens = position((sq(3, 7), 1))
        tokens[0, 81] = tokens[0, 83] = 1  # a pawn and a knight in hand
        edges = t.drop_edges(tokens)[0]
        self.assertEqual(edges[81, sq(3, 5)], 0)  # second pawn on the file
        self.assertEqual((edges[81, sq(4, 1)], edges[81, sq(4, 2)]), (0, 1))
        self.assertEqual((edges[83, sq(4, 2)], edges[83, sq(4, 3)]), (0, 1))
        self.assertEqual(edges[81, sq(5, 9)], 0)  # occupied
        self.assertEqual(edges[82].sum(), 0)  # no lance in hand
        self.assertEqual(edges[sq(4, 2), 81], 3)

    def test_king_rings(self) -> None:
        edges = t.king_edges(position())[0]
        king = sq(5, 9)
        self.assertEqual([edges[king, sq(5, r)] for r in (8, 7, 6)], [1, 2, 0])
        self.assertEqual((edges[sq(5, 1), sq(4, 2)], edges[sq(4, 2), sq(5, 1)]), (3, 7))

    def test_edges_agree_when_the_other_side_looks(self) -> None:
        """Turning the board swaps the owners of every edge and nothing else."""
        rng = np.random.default_rng(1)
        board = rng.choice(29, (20, 81), p=[0.6] + [0.4 / 28] * 28)
        board[(board == 8) | (board == 22)] = 0
        board[:, sq(5, 9)], board[:, sq(5, 1)] = 8, 22
        tokens = torch.from_numpy(np.concatenate([board, rng.integers(0, 3, (20, 14))], 1))
        self.assertTrue(torch.equal(t.rotate(t.rotate(tokens)), tokens))
        order = torch.cat([torch.arange(80, -1, -1), torch.arange(88, 95), torch.arange(81, 88)])
        swap = {"rays": [0, 4, 5, 6, 1, 2, 3, 10, 11, 12, 7, 8, 9], "king": [0, 3, 4, 1, 2, 7, 8, 5, 6], "drops": [0, 2, 1, 4, 3]}
        for name, table in swap.items():
            edges = t.BIASES[name][0]
            turned = torch.tensor(table)[edges(tokens)][:, order][:, :, order]
            self.assertTrue(torch.equal(edges(t.rotate(tokens)), turned), name)

    def test_a_bias_starts_as_the_plain_model(self) -> None:
        tokens = position((sq(2, 8), 7))
        torch.manual_seed(1)
        plain = t.Transformer()
        full = t.Transformer(tuple(t.BIASES))
        full.load_state_dict(plain.state_dict(), strict=False)
        torch.testing.assert_close(plain(tokens), full(tokens))


if __name__ == "__main__":
    unittest.main()
