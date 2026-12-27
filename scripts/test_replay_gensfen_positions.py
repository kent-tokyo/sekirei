import json
import tempfile
import unittest
from pathlib import Path

from replay_gensfen_positions import replay


SFEN = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"


class ReplayGensfenTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.rows = self.root / "rows.tsv"
        self.sidecar = self.root / "games.jsonl"
        self.sidecar.write_text(json.dumps({
            "source_game_id": "g1", "moves": ["7g7f", "3c3d", "P*5e"],
        }) + "\n")

    def write_rows(self, games_and_plies):
        self.rows.write_text("".join(
            f"{SFEN}\t50\t0\t{ply}\t7g7f\t{game}\n" for game, ply in games_and_plies
        ))

    def test_emits_prefixes_in_row_order_with_the_expected_board(self):
        self.write_rows([("g1", 3), ("g1", 0), ("g1", 1)])
        self.assertEqual(replay(self.rows, [self.sidecar]), [
            f"startpos moves 7g7f 3c3d P*5e\t{SFEN}\n",
            f"startpos\t{SFEN}\n",
            f"startpos moves 7g7f\t{SFEN}\n",
        ])

    def test_rejects_missing_duplicate_and_short_histories(self):
        self.write_rows([("missing", 1)])
        with self.assertRaisesRegex(ValueError, "no move history"):
            replay(self.rows, [self.sidecar])
        self.write_rows([("g1", 4)])
        with self.assertRaisesRegex(ValueError, "exceeds the move history"):
            replay(self.rows, [self.sidecar])
        with self.assertRaisesRegex(ValueError, "duplicate history"):
            replay(self.rows, [self.sidecar, self.sidecar])


if __name__ == "__main__":
    unittest.main()
