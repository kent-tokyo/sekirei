import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_gensfen_restarts import Candidate, deep_scores, matched_pairs, read_candidates, recheck, stable


class RestartSelectionTest(unittest.TestCase):
    def test_matched_pairs_have_equal_plies_and_distinct_games(self):
        candidates = [
            Candidate("first", [], 45, 6, 0.9),
            Candidate("random", [], 45, 6, 0.2),
            Candidate("first", [], 104, 7, 0.8),
            Candidate("late_a", [], 104, 7, 0.7),
            Candidate("late_b", [], 104, 7, 0.4),
        ]
        pairs = list(matched_pairs(candidates, per_phase=1, seed=2))
        self.assertEqual([(a.ply, b.ply) for a, b in pairs], [(45, 45), (104, 104)])
        self.assertEqual(len({x.game_id for pair in pairs for x in pair}), 4)
        self.assertEqual(pairs[0][0].game_id, "first")

    def test_score_orientation_and_ply_limit_draws(self):
        exact = [{"bound": "exact", "score": 600, "depth": 6},
                 {"bound": "lower", "score": 1000, "depth": 7}]
        record = {
            "source_game_id": "a",
            "moves": ["7g7f"] * 42,
            "end": "mate",
            "result_black": 1,
            "positions": [{"sfen": "board w - 42", "ply": 41, "iterations": exact}],
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            source.write_text(json.dumps(record) + "\n" + json.dumps({
                **record, "source_game_id": "b", "end": "decisive_score",
            }) + "\n" + json.dumps({
                **record, "source_game_id": "c", "end": "ply_limit", "result_black": 0,
            }) + "\n")
            candidates = list(read_candidates([source]))
        self.assertEqual([it.game_id for it in candidates], ["a", "b"])
        self.assertEqual(candidates[0].depth, 6)
        self.assertGreater(candidates[0].regret, 0.8)

    def test_recheck_requires_deeper_stable_completed_scores(self):
        scores = deep_scores([
            "info depth 7 score cp -2 nodes 1240 pv 7g7f\n",
            "info depth 8 score cp 18 nodes 9000 pv 7g7f\n",
            "info depth 9 score cp -1400 lowerbound nodes 36000 pv 7g7f\n",
        ])
        self.assertEqual(scores, [(7, -2), (8, 18)])
        self.assertTrue(stable(scores, 7, 20))
        self.assertFalse(stable(scores, 8, 20))
        self.assertFalse(stable(scores, 7, 19))
        self.assertEqual(deep_scores(["info depth 9 score mate + nodes 24000 pv 7g7f"]),
                         [(9, None)])

    def test_recheck_compares_two_depths_when_the_engine_reports_one(self):
        def reply(_engine, _moves, _ply, depth):
            return [f"info depth {depth} score cp {depth * 10} nodes 900 pv 7g7f\n", "bestmove 7g7f\n"]

        with patch("select_gensfen_restarts.recheck_lines", side_effect=reply):
            scores = recheck(None, Candidate("a", [], 45, 8, 0.9))
        self.assertEqual(scores, [(9, 90), (10, 100)])
        self.assertTrue(stable(scores, 8, 10))

    @unittest.skipUnless(shutil.which("zstd"), "requires the zstd executable")
    def test_compressed_sidecar_matches_plain_and_rejects_truncation(self):
        record = {
            "source_game_id": "game-a", "moves": ["7g7f"] * 42, "end": "mate",
            "result_black": -1,
            "positions": [{"sfen": "board b - 42", "ply": 41,
                           "iterations": [{"bound": "exact", "score": 600, "depth": 6}]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "games.jsonl"
            compressed = source.with_suffix(".jsonl.zst")
            source.write_text(json.dumps(record) + "\n")
            with compressed.open("wb") as stream:
                subprocess.run(["zstd", "-q", "-c", str(source)], stdout=stream, check=True)
            expected = list(read_candidates([source]))
            self.assertEqual(len(expected), 1)
            self.assertEqual(list(read_candidates([compressed])), expected)
            compressed.write_bytes(compressed.read_bytes()[:-3])
            with self.assertRaisesRegex(OSError, "could not decode"):
                list(read_candidates([compressed]))


if __name__ == "__main__":
    unittest.main()
