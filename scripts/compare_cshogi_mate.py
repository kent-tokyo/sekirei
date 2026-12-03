#!/usr/bin/env python3
"""Compare Sekirei's bounded df-pn mate verdicts with cshogi 1.3.3 DfPn.

cshogi 1.3.0 split its DfPn result into MATE / NO_MATE / UNKNOWN, so a node
limit is no longer reported as "no mate". This tool keeps three values on both
sides. The two solvers answer different questions: cshogi solves tsume (the
attacker may only give check), while Sekirei's ``SearchMode Dfpn`` lets the
attacker play any move within ``--depth`` plies. A checking mate is therefore
also a Sekirei mate, but not the other way round. The only contradiction is:

* ``disproven_vs_mate``: Sekirei refutes a mate that cshogi proves within
  Sekirei's depth bound.

``quiet_mate`` (Sekirei mate, cshogi no tsume) is expected and is not an error.
A longer cshogi mate is ``beyond_depth``; any UNKNOWN is a ``budget`` result.

cshogi is a development oracle only; Sekirei does not link to it. Install it
outside the workspace (``pip install cshogi==1.3.3``) and pass SFEN lines on a
file or generate random middle/end-game positions with ``--random``.
Exit status is 1 when any contradiction is found.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEKIREI = ROOT / "target" / "release" / "sekirei"
PINNED_CSHOGI = "1.3.3"


def import_cshogi(allow_other_version: bool):
    try:
        import cshogi  # type: ignore
    except ImportError:
        raise SystemExit(f"cshogi is not installed; run: pip install cshogi=={PINNED_CSHOGI}")
    try:
        from importlib.metadata import version

        installed = version("cshogi")
    except Exception:  # pragma: no cover - metadata missing in odd installs
        installed = "unknown"
    if installed != PINNED_CSHOGI and not allow_other_version:
        raise SystemExit(f"cshogi {installed} found; the oracle is pinned to {PINNED_CSHOGI}")
    return cshogi, installed


def cshogi_verdict(cshogi, sfen: str, depth: int, nodes: int) -> dict:
    board = cshogi.Board(sfen)
    solver = cshogi.DfPn()
    solver.set_max_depth(depth)
    solver.set_max_search_node(nodes)
    solver.search(board)
    result = solver.result
    if result == solver.MATE:
        pv = [cshogi.move_to_usi(move) for move in solver.get_pv(board)]
        return {"verdict": "mate", "pv": pv, "nodes": solver.searched_node}
    if result == solver.NO_MATE:
        return {"verdict": "no_mate", "nodes": solver.searched_node}
    return {"verdict": "unknown", "nodes": solver.searched_node}


class SekireiDfpn:
    """One persistent `sekirei` USI process (Dfpn mode or the game search)."""

    def __init__(self, binary: Path, mode: str = "Dfpn", eval_file: Path | None = None):
        self.mode = mode
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("usi")
        self.wait_for("usiok")
        for command in (
            "setoption name UseBook value false",
            "setoption name Threads value 1",
            *([f"setoption name SearchMode value {mode}"] if mode != "default" else []),
            *([f"setoption name EvalFile value {eval_file}"] if eval_file else []),
            "isready",
        ):
            self.send(command)
        self.wait_for("readyok")

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def wait_for(self, prefix: str) -> list[str]:
        assert self.proc.stdout is not None
        lines = []
        for raw in self.proc.stdout:
            line = raw.strip()
            lines.append(line)
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f"sekirei exited before {prefix!r}")

    def verdict(self, sfen: str, depth: int, nodes: int, movetime_ms: int) -> dict:
        self.send("usinewgame")
        self.send(f"position sfen {sfen}")
        if self.mode != "Dfpn":
            self.send(f"go nodes {nodes} movetime {movetime_ms}")
            lines = self.wait_for("bestmove ")
            scores = [line.split() for line in lines if " score " in line]
            last = scores[-1] if scores else []
            kind = last[last.index("score") + 1] if last else ""
            value = last[last.index("score") + 2] if last else ""
            # The game search proves a mate only through "score mate +N".
            verdict = "mate" if kind == "mate" and not value.startswith("-") else "unknown"
            return {"verdict": verdict, "score": f"{kind} {value}".strip(),
                    "bestmove": lines[-1].split()[1]}
        self.send(f"go depth {depth} nodes {nodes} movetime {movetime_ms}")
        lines = self.wait_for("bestmove ")
        status = next((line for line in lines if line.startswith("info string dfpn ")), None)
        if status is None:
            raise RuntimeError(f"no dfpn status line for {sfen}")
        fields = status.split()
        outcome = fields[fields.index("outcome") + 1]
        aborted = fields[fields.index("aborted") + 1] == "true"
        verdict = {"proven": "mate", "disproven": "no_mate"}.get(outcome, "unknown")
        return {"verdict": verdict, "aborted": aborted, "bestmove": lines[-1].split()[1]}

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=2)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()


def classify(sekirei: str, oracle: dict, depth: int) -> str:
    theirs = oracle["verdict"]
    if sekirei == "unknown" or theirs == "unknown":
        return "budget"
    if sekirei == theirs:
        return "agree"
    if sekirei == "mate":
        return "quiet_mate"
    if len(oracle.get("pv", [])) > depth:
        return "beyond_depth"
    return "disproven_vs_mate"


CONTRADICTIONS = {"disproven_vs_mate"}


def has_checking_move(cshogi, board) -> bool:
    for move in board.legal_moves:
        board.push(move)
        gives_check = board.is_check()
        board.pop()
        if gives_check:
            return True
    return False


def generate_positions(cshogi, count: int, seed: int, min_ply: int, max_ply: int) -> list[str]:
    rng = random.Random(seed)
    found: list[str] = []
    seen: set[str] = set()
    attempts = 0
    while len(found) < count and attempts < count * 200:
        attempts += 1
        board = cshogi.Board()
        target = rng.randint(min_ply, max_ply)
        for _ in range(target):
            moves = list(board.legal_moves)
            if not moves:
                break
            captures = [m for m in moves if cshogi.move_cap(m)]
            board.push(rng.choice(captures if captures and rng.random() < 0.6 else moves))
        if not list(board.legal_moves) or board.is_check():
            continue
        if not has_checking_move(cshogi, board):
            continue
        sfen = " ".join(board.sfen().split()[:3]) + " 1"
        if sfen not in seen:
            seen.add(sfen)
            found.append(sfen)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sfen-file", type=Path, help="one SFEN per line")
    source.add_argument("--random", type=int, metavar="N", help="generate N random positions")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--min-ply", type=int, default=60)
    parser.add_argument("--max-ply", type=int, default=160)
    parser.add_argument("--binary", type=Path, default=DEFAULT_SEKIREI)
    parser.add_argument("--depth", type=int, default=9, help="Sekirei df-pn ply bound")
    parser.add_argument("--nodes", type=int, default=200_000, help="node budget for both solvers")
    parser.add_argument("--oracle-depth", type=int, default=31)
    parser.add_argument("--movetime-ms", type=int, default=10_000)
    parser.add_argument("--output", type=Path, required=True, help="JSON receipt path")
    parser.add_argument("--mode", default="Dfpn",
                        help="Sekirei SearchMode: Dfpn (bounded df-pn) or default (game search)")
    parser.add_argument("--eval-file", type=Path, help="EvalFile for --mode default")
    parser.add_argument("--allow-other-cshogi", action="store_true")
    args = parser.parse_args()

    cshogi, cshogi_version = import_cshogi(args.allow_other_cshogi)
    if args.sfen_file:
        positions = [
            line.strip()
            for line in args.sfen_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        source = {"sfen_file": str(args.sfen_file),
                  "sha256": hashlib.sha256(args.sfen_file.read_bytes()).hexdigest()}
    else:
        positions = generate_positions(cshogi, args.random, args.seed, args.min_ply, args.max_ply)
        source = {"random": args.random, "seed": args.seed,
                  "min_ply": args.min_ply, "max_ply": args.max_ply}
    if not positions:
        raise SystemExit("no positions to compare")

    engine = SekireiDfpn(args.binary, args.mode, args.eval_file)
    cases = []
    started = time.monotonic()
    try:
        for index, sfen in enumerate(positions):
            oracle = cshogi_verdict(cshogi, sfen, args.oracle_depth, args.nodes)
            ours = engine.verdict(sfen, args.depth, args.nodes, args.movetime_ms)
            kind = classify(ours["verdict"], oracle, args.depth)
            cases.append({"index": index, "sfen": sfen, "sekirei": ours,
                          "cshogi": oracle, "class": kind})
    finally:
        engine.close()

    counts = Counter(case["class"] for case in cases)
    pairs = Counter(f"{c['sekirei']['verdict']}/{c['cshogi']['verdict']}" for c in cases)
    receipt = {
        "schema": "sekirei.cshogi-mate-compare.v1",
        "cshogi_version": cshogi_version,
        "binary": str(args.binary),
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "source": source,
        "mode": args.mode,
        "limits": {"depth": args.depth, "nodes": args.nodes,
                   "oracle_depth": args.oracle_depth, "movetime_ms": args.movetime_ms},
        "elapsed_s": round(time.monotonic() - started, 3),
        "summary": {"positions": len(cases), "classes": dict(counts), "pairs": dict(pairs)},
        "contradictions": [c for c in cases if c["class"] in CONTRADICTIONS],
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt["summary"], ensure_ascii=False))
    return 1 if receipt["contradictions"] else 0


if __name__ == "__main__":
    sys.exit(main())
