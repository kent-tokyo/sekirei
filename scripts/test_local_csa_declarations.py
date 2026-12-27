#!/usr/bin/env python3
"""Timed CSA declarations against the local referee and cshogi 1.3.3."""

from importlib.util import find_spec
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if find_spec("cshogi") is None:
    raise unittest.SkipTest("the local CSA referee requires cshogi==1.3.3")

import local_csa_server as referee

BLACK_28 = "K1RPBPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 b - 1"
BLACK_27 = "K1R1BPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 b - 1"
WHITE_27 = "9/9/9/9/4K4/9/1npnplpl1/1gpgpsps1/k1r1bppp1 w - 1"
WHITE_26 = "9/9/9/9/4K4/9/1npnplpl1/1gpgpsps1/k1r1b1pp1 w - 1"
BLACK_IN_CHECK = BLACK_28.replace("1NPNPLPL1/9", "1NPNPLPL1/r8")
ARGS = SimpleNamespace(total=1, increment=2, max_moves=512)


def play_action(sfen, action, elapsed):
    board = referee.cshogi.Board(sfen)
    state = referee.GameState(
        "declaration", "black", "white", board=board, remaining={0: 1, 1: 1}
    )
    server_black, black = socket.socketpair()
    server_white, white = socket.socketpair()
    with server_black, black, server_white, white:
        peers = (black, white)
        clients = {
            "black": referee.Client(server_black, "black"),
            "white": referee.Client(server_white, "white"),
        }
        peers[board.turn].sendall(f"{action}\n".encode())
        monotonic = iter([100.0, 100.0, 100.0 + elapsed]).__next__
        with patch.object(referee, "time", SimpleNamespace(monotonic=monotonic)):
            finished = referee.play(clients, state, ARGS, None)
        assert finished
        server_black.shutdown(socket.SHUT_WR)
        server_white.shutdown(socket.SHUT_WR)
        with black.makefile() as black_messages, white.makefile() as white_messages:
            return state, black_messages.read().splitlines(), white_messages.read().splitlines()


class TimedDeclarationsTest(unittest.TestCase):
    def test_nyugyoku_points_and_check(self):
        for sfen, reason, winner in (
            (BLACK_28, "#JISHOGI", "black"),
            (BLACK_27, "#ILLEGAL_MOVE", "white"),
            (WHITE_27, "#JISHOGI", "white"),
            (WHITE_26, "#ILLEGAL_MOVE", "black"),
            (BLACK_IN_CHECK, "#ILLEGAL_MOVE", "white"),
        ):
            with self.subTest(sfen=sfen):
                state, black, white = play_action(sfen, "%KACHI", 2.9)
                self.assertEqual((state.reason, state.result), (reason, winner))
                self.assertEqual(black, ["%KACHI,T2", reason, "#WIN" if winner == "black" else "#LOSE"])
                self.assertEqual(white, ["%KACHI,T2", reason, "#WIN" if winner == "white" else "#LOSE"])
                self.assertEqual(state.remaining[state.board.turn], 1)
                self.assertFalse(state.moves)

    def test_timeout_takes_priority_over_a_terminal_action_or_move(self):
        for action in ("%KACHI", "%TORYO", "+7776FU"):
            with self.subTest(action=action):
                sfen = referee.cshogi.Board().sfen() if action == "+7776FU" else BLACK_28
                state, black, white = play_action(sfen, action, 3)
                self.assertEqual((state.reason, state.result), ("#TIME_UP", "white"))
                self.assertEqual(black, ["#TIME_UP", "#LOSE"])
                self.assertEqual(white, ["#TIME_UP", "#WIN"])
                self.assertEqual(state.remaining[referee.cshogi.BLACK], 0)
                self.assertFalse(state.moves)

    def test_record_preserves_the_terminal_action_and_its_time(self):
        for action, reason, winner in (
            ("%KACHI", "#JISHOGI", "black"),
            ("%TORYO", "#RESIGN", "white"),
        ):
            with self.subTest(action=action):
                state, black, white = play_action(BLACK_28, action, 1.25)
                self.assertEqual(black[0], f"{action},T1")
                self.assertEqual(white[0], f"{action},T1")
                self.assertEqual(state.remaining[referee.cshogi.BLACK], 2)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "game.csa"
                    referee.write_record(path, state, ARGS)
                    self.assertTrue(path.read_text().endswith(f"{action}\nT1\n'{reason} {winner}\n"))


if __name__ == "__main__":
    unittest.main()
