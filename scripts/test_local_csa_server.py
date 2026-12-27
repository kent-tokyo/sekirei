"""Repetition adjudication using the local CSA referee's cshogi dependency."""

import unittest

try:
    import cshogi
except ImportError:
    cshogi = None

if cshogi is not None:
    from scripts.local_csa_server import GameState


@unittest.skipIf(cshogi is None, "requires cshogi")
class FourfoldRepetitionTest(unittest.TestCase):
    def adjudicate(self, board, moves):
        state = GameState("repetition", "black", "white", board=board)
        for index, usi in enumerate(moves):
            move = board.move_from_usi(usi)
            self.assertTrue(board.is_legal(move), usi)
            board.push(move)
            state.moves.append(usi)
            outcome = state.record_position()
            if index < len(moves) - 1:
                self.assertIsNone(outcome, (index, usi))
        return outcome

    def test_quiet_repetition_requires_four_occurrences(self):
        cycle = ["5i5h", "5a5b", "5h5i", "5b5a"]
        self.assertEqual(
            self.adjudicate(cshogi.Board(), cycle * 3),
            (None, "#SENNICHITE"),
        )

    def test_perpetual_checker_loses_on_either_side(self):
        examples = [
            ("4k4/9/4R4/9/9/9/9/9/4K4 w - 1",
             ["5a4a", "5c4c", "4a5a", "4c5c"], cshogi.BLACK),
            ("4k4/9/9/9/9/9/4r4/9/4K4 b - 1",
             ["5i4i", "5g4g", "4i5i", "4g5g"], cshogi.WHITE),
        ]
        for sfen, cycle, loser in examples:
            with self.subTest(loser=loser):
                self.assertEqual(
                    self.adjudicate(cshogi.Board(sfen), cycle * 3),
                    (loser, "#OUTE_SENNICHITE"),
                )

    def test_a_checking_final_cycle_does_not_override_an_earlier_quiet_cycle(self):
        board = cshogi.Board("4k4/9/4R4/9/9/9/9/9/4K4 w - 1")
        quiet = ["5a4a", "5c6c", "4a5a", "6c5c"]
        check = ["5a4a", "5c4c", "4a5a", "4c5c"]
        self.assertEqual(
            self.adjudicate(board, quiet + check * 2),
            (None, "#SENNICHITE"),
        )


if __name__ == "__main__":
    unittest.main()
