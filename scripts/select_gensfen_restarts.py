#!/usr/bin/env python3
"""Make priority and matched random restart pools from gensfen game records."""

import argparse
import json
import math
import random
import re
import resource
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from compare_engine_speed import Engine
from split_gensfen_by_game import open_input


INFO = re.compile(r"^info depth (\d+)\b.*\bscore (cp|mate) (-?\d+|[+-])(?=\s|$)")


@dataclass(frozen=True)
class Candidate:
    game_id: str
    moves: list[str]
    ply: int
    depth: int
    regret: float

    def restart(self):
        return {
            "source_game_id": self.game_id,
            "moves": self.moves,
            "selected_ply": self.ply,
        }


def read_candidates(paths):
    seen = set()
    for path in paths:
        with open_input(path) as source:
            for line in source:
                game = json.loads(line)
                game_id = game["source_game_id"]
                if game_id in seen:
                    raise ValueError(f"duplicate source game {game_id}")
                seen.add(game_id)
                # A ply-limit draw says nothing about who was winning. Score
                # adjudication ends about 99% of self-play games, so skipping it
                # would leave almost no candidates.
                if game["end"] == "ply_limit":
                    continue
                moves = game["moves"]
                for sample in game["positions"]:
                    ply = sample["ply"]
                    if ply < 40 or ply >= len(moves):
                        continue
                    exact = [it for it in sample["iterations"] if it["bound"] == "exact"]
                    if not exact or abs(exact[-1]["score"]) >= 3000:
                        continue
                    result = game["result_black"]
                    if sample["sfen"].split()[1] == "w":
                        result = -result
                    probability = 1 / (1 + math.exp(-exact[-1]["score"] / 400))
                    regret = abs(probability - (result + 1) / 2)
                    yield Candidate(game_id, moves, ply, exact[-1]["depth"], regret)


def matched_pairs(candidates, per_phase, seed):
    rng = random.Random(seed)
    by_ply = defaultdict(list)
    for candidate in candidates:
        by_ply[candidate.ply].append(candidate)
    for group in by_ply.values():
        rng.shuffle(group)
    counts = [0, 0]
    used = set()
    for priority in sorted(candidates, key=lambda item: -item.regret):
        phase = int(priority.ply >= 100)
        if counts[phase] >= per_phase or priority.game_id in used:
            continue
        control = next((item for item in by_ply[priority.ply]
                        if item.game_id != priority.game_id and item.game_id not in used), None)
        if control is None:
            continue
        counts[phase] += 1
        used.update((priority.game_id, control.game_id))
        yield priority, control


def deep_scores(lines):
    exact = {}
    for line in lines:
        match = INFO.search(line)
        if not match or "lowerbound" in line or "upperbound" in line:
            continue
        depth, kind, score = match.groups()
        exact[int(depth)] = int(score) if kind == "cp" else None
    return sorted(exact.items())


def recheck_lines(engine, moves, ply, depth=10, nodes=36_000):
    engine.send("usinewgame")
    engine.send("isready")
    engine.read_until("readyok")
    engine.send(f"position startpos moves {' '.join(moves[:ply])}")
    engine.send(f"go depth {depth} nodes {nodes}")
    return engine.read_until("bestmove")


def recheck(engine, sample, depth=10):
    # The engine reports only its last completed iteration, so stability needs
    # one fresh search per depth.
    lines = []
    for limit in (depth - 1, depth):
        lines.extend(recheck_lines(engine, sample.moves, sample.ply, limit))
    return deep_scores(lines)


def verified_engine(binary, eval_file):
    engine = Engine(binary, eval_file)
    expected = f"info string NNUE weights loaded from {eval_file.resolve()}"
    if not any(line.rstrip() == expected for line in engine.ready_lines):
        engine.send("quit")
        engine.process.wait(timeout=10)
        raise RuntimeError(f"engine did not confirm loading {eval_file}")
    return engine


def stable(scores, original_depth, max_swing):
    if len(scores) < 2 or scores[-1][0] <= original_depth:
        return False
    (_, previous), (_, current) = scores[-2:]
    return (
        previous is not None and current is not None
        and abs(current) < 3000 and abs(previous) < 3000
        and abs(current - previous) <= max_swing
    )


def process_cpu():
    return sum(usage.ru_utime + usage.ru_stime
               for usage in (resource.getrusage(resource.RUSAGE_SELF),
                             resource.getrusage(resource.RUSAGE_CHILDREN)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sidecars", type=Path, nargs="+", help="Recorded games as plain or .zst JSONL")
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--eval-file", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--pairs-per-phase", type=int, default=100)
    parser.add_argument("--max-score-swing", type=int, default=150)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.pairs_per_phase < 1 or args.max_score_swing < 0:
        parser.error("expected a positive pair limit and nonnegative score swing")
    try:
        started = process_cpu()
        candidates = list(read_candidates(args.sidecars))
        reviews, priority, control = [], [], []
        engine = verified_engine(args.engine, args.eval_file)
        try:
            for a, b in matched_pairs(candidates, args.pairs_per_phase, args.seed):
                a_scores, b_scores = recheck(engine, a), recheck(engine, b)
                keep = all(stable(scores, sample.depth, args.max_score_swing)
                           for scores, sample in ((a_scores, a), (b_scores, b)))
                reviews.append({
                    "ply": a.ply,
                    "priority": {"game": a.game_id, "regret": a.regret, "scores": a_scores},
                    "control": {"game": b.game_id, "regret": b.regret, "scores": b_scores},
                    "retained": keep,
                })
                if keep:
                    priority.append(a.restart())
                    control.append(b.restart())
        finally:
            engine.send("quit")
            engine.process.wait(timeout=10)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        retained = {
            "middle": sum(item["selected_ply"] < 100 for item in priority),
            "late": sum(item["selected_ply"] >= 100 for item in priority),
        }
        if all(retained.values()):
            for name, selections in (("priority", priority), ("control", control)):
                (args.out_dir / f"{name}.jsonl").write_text(
                    "".join(json.dumps(item) + "\n" for item in selections), encoding="utf-8",
                )
        report = {
            "candidates": len(candidates), "reviewed_pairs": len(reviews),
            "retained_pairs": retained, "reviews": reviews,
            "cpu_seconds": process_cpu() - started,
        }
        (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if not all(retained.values()):
            parser.exit(1, "the report has no stable pairs in at least one phase\n")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"restart selection: {error}\n")


if __name__ == "__main__":
    main()
