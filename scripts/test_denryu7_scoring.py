#!/usr/bin/env python3
"""Exercise all published result types in the Denryu 7 scoring preset."""

from importlib.util import find_spec
import unittest

if find_spec("cshogi") is None:
    raise unittest.SkipTest("the local CSA referee requires cshogi==1.3.3")

from local_csa_server import GameState, denryu7_points


class Denryu7ScoringTest(unittest.TestCase):
    def test_adjudicated_results(self):
        for result, reason, points in (
            ("draw", "#MAX_MOVES", {"black": 0.4, "white": 0.6}),
            ("draw", "#SENNICHITE", {"black": 0.4, "white": 0.6}),
            ("draw", "#JISHOGI", {"black": 0.4, "white": 0.6}),
            ("black", "#JISHOGI", {"black": 1.0, "white": 0.0}),
            ("white", "#OUTE_SENNICHITE", {"black": 0.0, "white": 1.0}),
            ("aborted", "disconnect: player left", None),
        ):
            with self.subTest(result=result, reason=reason):
                game = GameState("game", "a", "b", result=result, reason=reason)
                self.assertEqual(denryu7_points(game), points)


if __name__ == "__main__":
    unittest.main()
