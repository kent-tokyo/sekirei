#!/usr/bin/env python3
"""Screen first-choice changes in two books built from the same games.

Pass a file of start-position move histories, one per line, and the standard
r6 evaluator. The output book starts from the baseline. It uses a candidate
entry only when the candidate's first move scores better at both node
budgets for every supplied history of that position. The JSON report goes to
stdout. A book-enabled paired match is still required to measure strength.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import cshogi

from compare_engine_speed import Engine, load_positions


R6 = "634bdf527e7306045c8278df1d5311777561dfb09c1ebe6829ff3f4d883cc469"
SCORE = re.compile(r"\bscore (cp|mate) ([+-]?\d+)( lowerbound| upperbound)?\b")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_book(path: Path) -> tuple[dict, dict[str, dict]]:
    with path.open() as stream:
        header = json.loads(next(stream))
        if header.get("prior_book_schema_version") != 2:
            raise ValueError(f"{path}: expected a schema-2 book")
        entries = {}
        for line in stream:
            entry = json.loads(line)
            state = entry["state"]
            if state in entries or entry.get("context"):
                raise ValueError(f"{path}: duplicate or conditioned position {state}")
            entries[state] = entry
    return header, entries


def move_statistics(entry: dict) -> dict[str, dict]:
    return {
        action["action"]: {key: value for key, value in action.items() if key != "prior"}
        for action in entry["actions"]
    }


def first_move(entry: dict, confidence: float) -> str | None:
    actions = (action for action in entry["actions"] if action["confidence"] >= confidence)
    best = min(actions, key=lambda action: (-action["prior"], action["action"]), default=None)
    return None if best is None else best["action"]


def push(board: cshogi.Board, text: str) -> None:
    move = board.move_from_usi(text)
    if not board.is_legal(move):
        raise ValueError(f"illegal move {text} in {board.sfen()}")
    board.push(move)


def histories_by_state(path: Path) -> dict[str, list[str]]:
    by_state: dict[str, list[str]] = {}
    for position in dict.fromkeys(load_positions(path, 1)):
        parts = position.split()
        if parts != ["startpos"] and parts[:2] != ["startpos", "moves"]:
            raise ValueError(f"expected a startpos history: {position}")
        board = cshogi.Board()
        for move in parts[2:]:
            push(board, move)
        state = board.sfen().rsplit(" ", 1)[0]
        by_state.setdefault(state, []).append(position)
    return by_state


def score(engine: Engine, history: str, move: str, budget: int) -> int | None:
    board = cshogi.Board()
    for played in history.split()[2:]:
        push(board, played)
    push(board, move)
    child = f"{history}{' moves' if history == 'startpos' else ''} {move}"
    _, signature = engine.search(child, budget)
    bestmove = signature[-1].split()[1]
    if bestmove in {"resign", "win", "none", "(none)"}:
        return None
    push(board, bestmove)
    for line in reversed(signature):
        final = SCORE.search(line)
        if final is not None:
            if final[1] != "cp" or final[3] or f" nodes {budget} " not in f"{line} ":
                return None
            # The child search is from the opponent's point of view.
            return -int(final[2])
    return None


def screen(args: argparse.Namespace) -> dict:
    base_header, baseline = read_book(args.baseline)
    candidate_header, candidate = read_book(args.candidate)
    if base_header != candidate_header or baseline.keys() != candidate.keys():
        raise ValueError("books must have identical headers and position sets")
    histories = histories_by_state(args.histories)
    evalfile = args.evalfile.resolve()
    if sha256(evalfile) != R6:
        raise ValueError("expected the standard r6 evaluator")
    selected = dict(baseline)
    decisions = []
    engine = Engine(args.engine, evalfile)
    try:
        if f"info string NNUE weights loaded from {evalfile}" not in engine.ready_response.splitlines():
            raise ValueError("engine did not confirm the r6 evaluator")
        engine.send("setoption name UseBook value false")
        engine.send("setoption name SearchMode value LazySMP")
        for state, base in baseline.items():
            changed = candidate[state]
            if move_statistics(base) != move_statistics(changed):
                raise ValueError(f"move statistics differ at {state}")
            old = first_move(base, args.min_confidence)
            new = first_move(changed, args.min_confidence)
            if old == new:
                continue
            readings = []
            if old is not None and new is not None:
                for history in histories.get(state, ()):
                    for budget in args.nodes:
                        readings.append({
                            "history": history,
                            "nodes": budget,
                            "baseline_cp": score(engine, history, old, budget),
                            "candidate_cp": score(engine, history, new, budget),
                        })
            keep = bool(readings) and all(
                row["baseline_cp"] is not None
                and row["candidate_cp"] is not None
                and row["candidate_cp"] > row["baseline_cp"]
                for row in readings
            )
            if keep:
                selected[state] = changed
            decisions.append({
                "state": state, "baseline": old, "candidate": new,
                "use_candidate": keep, "scores": readings,
            })
    finally:
        engine.process.kill()
        engine.process.wait()

    with args.output.open("x") as stream:
        for row in (base_header, *selected.values()):
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    paths = {
        "engine": args.engine, "weights": evalfile, "histories": args.histories,
        "baseline": args.baseline, "candidate": args.candidate, "output": args.output,
    }
    return {
        "sha256": {name: sha256(path) for name, path in paths.items()},
        "nodes": args.nodes,
        "min_confidence": args.min_confidence,
        "decisions": decisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("baseline", "candidate", "histories", "engine", "evalfile", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--nodes", nargs=2, type=int, default=(32768, 65536))
    parser.add_argument("--min-confidence", type=float, default=0.20)
    args = parser.parse_args()
    if not 0 < args.nodes[0] < args.nodes[1]:
        parser.error("--nodes requires two increasing positive budgets")
    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be between zero and one")
    print(json.dumps(screen(args), indent=2))


if __name__ == "__main__":
    main()
