#!/usr/bin/env python3
"""Minimal local CSA 1.2.1 game server for WCSC-style soak and resume tests.

Two clients log in (any user names), play ``--games`` games with a Fischer
clock (default 600 s + 5 s, the WCSC37 preliminaries; its final is
``--total 60``). Set ``--black-total`` and ``--white-total`` for asymmetric
clocks. The server writes one CSA record per game plus ``summary.json``.
Colours alternate by login name
order each game. Moves are validated with cshogi, which also detects
repetition (including perpetual check), and entering-king
declarations. Time is charged in whole seconds, rounded down, like the CSA
reference server. A line outside the protocol before the game counts as a
failure; run the clients with ``--protocol csa``.

``--resume-game G --resume-ply P`` simulates a connection failure: in game G
after P plies, the server closes both connections, waits for both clients to
log in again, and restarts the same game with a Game_Summary whose ``BEGIN
Position`` block lists every earlier move with its consumed time. Clients must
then derive the remaining time themselves (CSA 1.2.1); the server keeps the
true clocks and rejects a time overrun as ``#TIME_UP``.

This is a development harness, not a tournament server. Install cshogi
outside the workspace (``pip install cshogi==1.3.3``).
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

try:
    import cshogi  # type: ignore
except ImportError:  # pragma: no cover - exercised only without the oracle
    raise SystemExit("cshogi is required: pip install cshogi==1.3.3")


# Official Denryu 7 games start with four timed king moves. The board
# returns to its starting arrangement, but all four plies count.
DENRYU7_CLOCK_ADJUSTMENT = (
    ("+5958OU", 422),
    ("-5152OU", 2),
    ("+5859OU", 2),
    ("-5251OU", 2),
)


@dataclass
class Client:
    sock: socket.socket
    name: str
    buffer: bytes = b""

    def send(self, text: str) -> None:
        self.sock.sendall(text.encode())

    def readline(self, deadline: float | None) -> str | None:
        """Return the next line, or None on timeout; raise on disconnect."""

        while b"\n" not in self.buffer:
            if deadline is None:
                self.sock.settimeout(None)
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.sock.settimeout(remaining)
            try:
                chunk = self.sock.recv(4096)
            except socket.timeout:
                return None
            if not chunk:
                raise ConnectionError(f"{self.name} disconnected")
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.decode(errors="replace").rstrip("\r")


@dataclass
class GameState:
    game_id: str
    black: str
    white: str
    board: "cshogi.Board" = field(default_factory=cshogi.Board)
    moves: list[str] = field(default_factory=list)  # "+7776FU,T3"
    remaining: dict[int, int] = field(default_factory=dict)  # seconds by colour
    result: str | None = None
    reason: str | None = None
    terminal_action: tuple[str, int] | None = None
    # Lines outside the CSA protocol. The WCSC forfeits a program that sends one.
    violations: list[str] = field(default_factory=list)
    position_plies: dict[str, list[int]] = field(init=False)
    checks: list[bool] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.position_plies = {self.position_key(): [0]}

    def position_key(self) -> str:
        # The last SFEN field is the move number, independent of repetition.
        return self.board.sfen().rsplit(" ", 1)[0]

    def push_move(self, move: int, token: str, used: int, increment: int) -> tuple[int | None, str] | None:
        self.remaining[self.board.turn] += increment - used
        self.board.push(move)
        self.moves.append(f"{token},T{used}")
        return self.record_position()

    def record_position(self) -> tuple[int | None, str] | None:
        """Record one legal move and adjudicate the fourth occurrence."""
        self.checks.append(self.board.is_check())
        occurrences = self.position_plies.setdefault(self.position_key(), [])
        occurrences.append(len(self.moves))
        if len(occurrences) < 4:
            return None

        start = occurrences[-4]
        # Repeated positions have the same side to move. Check each side's
        # moves through the entire interval, including all three cycles.
        first_checks = all(self.checks[start::2])
        second_checks = all(self.checks[start + 1::2])
        if first_checks != second_checks:
            loser = self.board.turn if first_checks else self.board.turn ^ 1
            return loser, "#OUTE_SENNICHITE"
        return None, "#SENNICHITE"


def accept_login(server: socket.socket) -> Client:
    while True:
        sock, _ = server.accept()
        client = Client(sock, "?")
        line = client.readline(time.monotonic() + 30)
        if line and line.startswith("LOGIN "):
            parts = line.split()
            if len(parts) >= 3:
                client.name = parts[1]
                client.send(f"LOGIN:{client.name} OK\n")
                return client
        sock.close()


def game_summary(state: GameState, your_turn: str, args, with_history: bool) -> str:
    lines = [
        "BEGIN Game_Summary",
        "Protocol_Version:1.2",
        "Protocol_Mode:Server",
        "Format:Shogi 1.0",
        f"Game_ID:{state.game_id}",
        f"Name+:{state.black}",
        f"Name-:{state.white}",
        f"Your_Turn:{your_turn}",
        "Rematch_On_Draw:NO",
        "To_Move:+" if not with_history or len(state.moves) % 2 == 0 else "To_Move:-",
        f"Max_Moves:{args.max_moves}",
    ]
    initial_black, initial_white = args.initial_time
    if initial_black == initial_white:
        time_blocks = [("Time", initial_black)]
    else:
        time_blocks = [("Time+", initial_black), ("Time-", initial_white)]
    for block, total in time_blocks:
        lines.extend([
            f"BEGIN {block}",
            "Time_Unit:1sec",
            f"Total_Time:{total}",
            f"Increment:{args.increment}",
            f"END {block}",
        ])
    lines.extend(["END Game_Summary", "BEGIN Position", "PI", "+"])
    if with_history:
        lines.extend(state.moves)
    lines.append("END Position")
    return "\n".join(lines) + "\n"


def start_game(clients: dict[str, Client], state: GameState, args, with_history: bool) -> None:
    for name, sign in ((state.black, "+"), (state.white, "-")):
        clients[name].send(game_summary(state, sign, args, with_history))
    deadline = time.monotonic() + 60
    for name in (state.black, state.white):
        while True:
            line = clients[name].readline(deadline)
            if line is None:
                raise ConnectionError(f"{name} did not AGREE")
            if line == f"AGREE {state.game_id}" or line == "AGREE":
                break
            if line:
                state.violations.append(f"{name}: {line}")
            if line.startswith("AGREE"):
                break
    for client in clients.values():
        client.send(f"START:{state.game_id}\n")


def csa_from_board_move(board, move: int) -> str:
    sign = "+" if board.turn == cshogi.BLACK else "-"
    return sign + cshogi.move_to_csa(move)


def broadcast(clients: dict[str, Client], text: str) -> None:
    for client in clients.values():
        try:
            client.send(text)
        except OSError:
            pass


def finish(clients, state: GameState, loser: int | None, special: str) -> None:
    """Send the special line and per-client results. loser None means draw."""

    state.reason = special
    for name, colour in ((state.black, cshogi.BLACK), (state.white, cshogi.WHITE)):
        if loser is None:
            outcome = "#CENSORED" if special == "#MAX_MOVES" else "#DRAW"
        else:
            outcome = "#LOSE" if colour == loser else "#WIN"
        try:
            clients[name].send(f"{special}\n{outcome}\n")
        except OSError:
            pass
    if loser is None:
        state.result = "draw"
    else:
        state.result = "white" if loser == cshogi.BLACK else "black"


def play(clients: dict[str, Client], state: GameState, args, stop_after_ply: int | None) -> bool:
    """Play until the game ends (True) or the simulated drop point (False)."""

    board = state.board
    while True:
        if stop_after_ply is not None and len(state.moves) >= stop_after_ply:
            return False
        mover = board.turn
        name = state.black if mover == cshogi.BLACK else state.white
        client = clients[name]
        started = time.monotonic()
        budget = state.remaining[mover] + args.increment
        deadline = started + budget
        while True:
            line = client.readline(deadline)
            received_at = time.monotonic()
            if line is None or received_at >= deadline:
                state.remaining[mover] = 0
                finish(clients, state, mover, "#TIME_UP")
                return True
            if line:
                break
        used = math.floor(received_at - started)

        if line in ("%TORYO", "%KACHI"):
            state.remaining[mover] = budget - used
            state.terminal_action = (line, used)
            broadcast(clients, f"{line},T{used}\n")
            if line == "%TORYO":
                finish(clients, state, mover, "#RESIGN")
            elif board.is_nyugyoku(cshogi.LAW_27):
                finish(clients, state, mover ^ 1, "#JISHOGI")
            else:
                finish(clients, state, mover, "#ILLEGAL_MOVE")
            return True
        token = line.split(",", 1)[0]
        expected_sign = "+" if mover == cshogi.BLACK else "-"
        move = 0
        if len(token) == 7 and token[0] == expected_sign:
            try:
                move = board.move_from_csa(token[1:])
            except Exception:
                move = 0
        if not move or not board.is_legal(move):
            finish(clients, state, mover, "#ILLEGAL_MOVE")
            return True
        repetition = state.push_move(move, token, used, args.increment)
        broadcast(clients, state.moves[-1] + "\n")
        # A mated side is expected to resign, as on the CSA reference server.
        if repetition is not None:
            loser, reason = repetition
            finish(clients, state, loser, reason)
            return True
        if len(state.moves) >= args.max_moves:
            finish(clients, state, None, "#MAX_MOVES")
            return True


def write_record(path: Path, state: GameState, args) -> None:
    lines = [
        "V2.2",
        f"N+{state.black}",
        f"N-{state.white}",
        f"$EVENT:{state.game_id}",
    ]
    initial_black, initial_white = args.initial_time
    if initial_black == initial_white:
        lines.append(f"$TIME:{initial_black}+{args.increment}")
    else:
        lines.extend([
            f"'Time+:{initial_black}+{args.increment}",
            f"'Time-:{initial_white}+{args.increment}",
        ])
    lines.extend(["PI", "+"])
    for record in state.moves:
        token, used = record.split(",")
        lines.extend([token, used])
    if state.terminal_action is not None:
        action, used = state.terminal_action
        lines.extend([action, f"T{used}"])
    lines.append(f"'{state.reason} {state.result}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def denryu7_points(state: GameState) -> dict[str, float] | None:
    if state.result == "black":
        return {"black": 1.0, "white": 0.0}
    if state.result == "white":
        return {"black": 0.0, "white": 1.0}
    if state.result == "draw":
        return {"black": 0.4, "white": 0.6}
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=4081)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--denryu7", action="store_true", help="use the seventh Denryu main event rehearsal settings")
    parser.add_argument("--total", type=int, help="override both main clocks in seconds")
    parser.add_argument("--black-total", type=int, help="Black's main time in seconds")
    parser.add_argument("--white-total", type=int, help="White's main time in seconds")
    parser.add_argument("--increment", type=int, help="Fischer increment in seconds")
    parser.add_argument("--max-moves", type=int)
    parser.add_argument("--resume-game", type=int, help="1-based game to interrupt")
    parser.add_argument("--resume-ply", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    custom_game = any(
        value is not None
        for value in (args.total, args.black_total, args.white_total, args.increment, args.max_moves)
    )
    clock_adjustment = DENRYU7_CLOCK_ADJUSTMENT if args.denryu7 and not custom_game else ()
    default_black, default_white = (180, 600) if args.denryu7 else (600, 600)
    if args.total is not None:
        default_black = default_white = args.total
    if args.black_total is None:
        args.black_total = default_black
    if args.white_total is None:
        args.white_total = default_white
    if args.increment is None:
        args.increment = 2 if args.denryu7 else 5
    if args.max_moves is None:
        args.max_moves = 512 if args.denryu7 else 320
    if min(args.black_total, args.white_total, args.increment) < 0:
        parser.error("main time and increment must be nonnegative")

    initial_black = args.white_total if clock_adjustment else args.black_total
    args.initial_time = (initial_black, args.white_total)

    args.output.mkdir(parents=True, exist_ok=False)
    server = socket.create_server(("127.0.0.1", args.port))
    print(f"[server] listening on {server.getsockname()[1]}", flush=True)
    try:
        from importlib.metadata import version

        cshogi_version = version("cshogi")
    except Exception:  # pragma: no cover
        cshogi_version = "unknown"
    common_total = args.black_total if args.black_total == args.white_total else None
    summary: dict = {"schema": "sekirei.local-csa-soak.v1", "total": common_total,
                     "black_total": args.black_total, "white_total": args.white_total,
                     "increment": args.increment, "max_moves": args.max_moves,
                     "resume_game": args.resume_game,
                     "resume_ply": args.resume_ply if args.resume_game else None,
                     "cshogi_version": cshogi_version, "games": []}
    if args.denryu7:
        summary["preset"] = "denryu7"
        summary["clock_adjustment_plies"] = len(clock_adjustment)
    started = time.time()
    clients: dict[str, Client] = {}

    def login_pair() -> dict[str, Client]:
        for client in clients.values():
            try:
                client.sock.close()
            except OSError:
                pass
        first = accept_login(server)
        second = accept_login(server)
        if first.name == second.name:
            raise SystemExit("clients must log in with different names")
        return {first.name: first, second.name: second}

    for index in range(1, args.games + 1):
        # Clients stay logged in between games, as on a tournament server;
        # log in again only after a disconnect.
        if len(clients) != 2:
            clients = login_pair()
        names = sorted(clients)
        black, white = (names[0], names[1]) if index % 2 else (names[1], names[0])
        state = GameState(game_id=f"soak-{index:03d}", black=black, white=white)
        state.remaining = {cshogi.BLACK: initial_black, cshogi.WHITE: args.white_total}
        for token, used in clock_adjustment:
            move = state.board.move_from_csa(token[1:])
            state.push_move(move, token, used, args.increment)
        resume = args.resume_game == index
        game_started = time.time()
        for attempt in range(3):
            try:
                start_game(clients, state, args, with_history=bool(clock_adjustment))
                break
            except (ConnectionError, OSError):
                # A client that exited after the previous game logs in again.
                clients = login_pair()
        else:
            raise SystemExit("clients could not start a game after three logins")
        try:
            finished = play(clients, state, args, args.resume_ply if resume else None)
        except ConnectionError as error:
            state.result, state.reason, finished = "aborted", f"disconnect: {error}", True
            clients = {}
        resumed_at = None
        if not finished:
            resumed_at = len(state.moves)
            print(f"[server] {state.game_id}: dropped both clients at ply {resumed_at}", flush=True)
            clients = login_pair()
            if set(clients) != {black, white}:
                raise SystemExit("different clients reconnected after the simulated drop")
            try:
                start_game(clients, state, args, with_history=True)
                play(clients, state, args, None)
            except ConnectionError as error:
                state.result, state.reason = "aborted", f"disconnect: {error}"
                clients = {}
        write_record(args.output / f"{state.game_id}.csa", state, args)
        entry = {"game_id": state.game_id, "black": black, "white": white,
                 "result": state.result, "reason": state.reason, "plies": len(state.moves),
                 "resumed_at_ply": resumed_at,
                 "protocol_violations": state.violations,
                 "remaining_black": state.remaining[cshogi.BLACK],
                 "remaining_white": state.remaining[cshogi.WHITE],
                 "wall_s": round(time.time() - game_started, 1)}
        if args.denryu7:
            entry["points"] = denryu7_points(state)
        summary["games"].append(entry)
        print(f"[server] {json.dumps(entry)}", flush=True)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    reasons = [game["reason"] for game in summary["games"]]
    summary["wall_s"] = round(time.time() - started, 1)
    summary["failures"] = sum(
        1 for game in summary["games"]
        if game["reason"] in ("#TIME_UP", "#ILLEGAL_MOVE")
        or str(game["reason"]).startswith("disconnect")
        or game["protocol_violations"]
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[server] done: {len(reasons)} games, {summary['failures']} failures", flush=True)
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
