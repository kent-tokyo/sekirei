#!/usr/bin/env python3
"""Compare large evaluation-gap samples with matched random deeper searches."""

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from sekirei_tools.artifacts import file_sha256
from select_gensfen_restarts import INFO, process_cpu, recheck_lines, verified_engine


@dataclass(frozen=True)
class Sample:
    game: str
    moves: list[str]
    ply: int
    shallow_depth: int
    score: int
    bestmove: str
    gap: int
    in_check: bool
    retained: bool

    @property
    def phase(self):
        return "opening" if self.ply < 40 else "middle" if self.ply < 100 else "late"

    @property
    def stratum(self):
        return self.phase, self.in_check, "*" in self.bestmove, self.retained


def read_samples(paths, metric):
    seen = set()
    for file in paths:
        with file.open(encoding="utf-8") as source:
            for lineno, line in enumerate(source, 1):
                game = json.loads(line)
                game_id = game["source_game_id"]
                moves = game.get("moves")
                if game_id in seen or moves is None:
                    raise ValueError(f"{file}:{lineno}: expected unique --record-games input")
                seen.add(game_id)
                for sample in game["positions"]:
                    exact = [it for it in sample["iterations"] if it["bound"] == "exact"]
                    if not exact:
                        continue
                    last = exact[-1]
                    score = last["score"]
                    move = last["bestmove"]
                    ply = sample["ply"]
                    if not 0 <= ply <= len(moves):
                        raise ValueError(f"{file}:{lineno}: invalid diagnostic ply {ply}")
                    if not move or abs(score) >= 3000:
                        continue
                    comparison = sample["quiescence_score"] if metric == "quiescence" else score
                    if comparison is None:
                        continue
                    yield Sample(
                        game_id, moves, ply, last["depth"], score, move,
                        abs(sample["static_score"] - comparison),
                        sample["in_check"], sample["retained"],
                    )


def select_pairs(samples, per_phase, seed):
    rng = random.Random(seed)
    by_stratum = defaultdict(list)
    by_phase = defaultdict(list)
    for sample in samples:
        by_stratum[sample.stratum].append(sample)
        by_phase[sample.phase].append(sample)
    for stratum in by_stratum.values():
        rng.shuffle(stratum)
    seen = set()
    for phase in ("opening", "middle", "late"):
        ranked = sorted(by_phase[phase], key=lambda sample: -sample.gap)
        top = ranked[:math.ceil(len(ranked) / 10)]
        count = 0
        for high in top:
            if high.game in seen or high.gap == 0:
                continue
            random_arm = next((other for other in by_stratum[high.stratum]
                               if other.game not in seen and other.game != high.game), None)
            if random_arm is None:
                continue
            seen.update((high.game, random_arm.game))
            yield high, random_arm
            count += 1
            if count >= per_phase:
                break


def completed_result(lines, minimum_depth):
    iterations = {}
    for line in lines:
        match = INFO.search(line)
        if not match or "lowerbound" in line or "upperbound" in line:
            continue
        depth, kind, score = match.groups()
        depth = int(depth)
        _, pv_marker, pv = line.partition(" pv ")
        if not pv_marker or not pv.split() or depth <= minimum_depth:
            continue
        # Mate distance is not a centipawn score. Only its direction matters.
        if kind == "mate":
            sign = -1 if score.startswith("-") else 1
        else:
            value = int(score)
            sign = (value > 0) - (value < 0)
        iterations[depth] = {
            "depth": depth, "score_kind": kind, "score": score,
            "sign": sign, "bestmove": pv.split()[0],
        }
    return iterations[max(iterations)] if iterations else None


def seen_changes(sample, deeper):
    return {
        "opposite_sign": sample.score * deeper["sign"] < 0,
        "different_bestmove": sample.bestmove != deeper["bestmove"],
    }


def compare_metric(pairs, key):
    high_count = sum(high[key] for high, _ in pairs)
    random_count = sum(control[key] for _, control in pairs)
    high_only = sum(high[key] and not control[key] for high, control in pairs)
    random_only = sum(control[key] and not high[key] for high, control in pairs)
    discordant = high_only + random_only
    p = min(1, 2 * sum(math.comb(discordant, i) for i in range(min(high_only, random_only) + 1))
            / (2**discordant))
    return {
        "high_count": high_count,
        "random_count": random_count,
        "high_rate": high_count / len(pairs) if pairs else None,
        "random_rate": random_count / len(pairs) if pairs else None,
        "high_only": high_only,
        "random_only": random_only,
        "paired_p_two_sided": p if pairs else None,
    }


def audit_pairs(pairs, engine, depth, nodes):
    results = []
    eligible = []
    for high, control in pairs:
        entries = []
        for sample in (high, control):
            deep = completed_result(recheck_lines(engine, sample.moves, sample.ply, depth, nodes),
                                    sample.shallow_depth)
            entries.append({
                "source_game_id": sample.game, "ply": sample.ply, "gap": sample.gap,
                "baseline_depth": sample.shallow_depth, "retained": sample.retained,
                "shallow_score": sample.score, "shallow_bestmove": sample.bestmove,
                "deeper": deep, "changes": seen_changes(sample, deep) if deep else None,
            })
        high_row, control_row = entries
        eligible_pair = high_row["changes"] is not None and control_row["changes"] is not None
        if eligible_pair:
            eligible.append((high_row["changes"], control_row["changes"]))
        results.append({"phase": high.phase, "high": high_row, "random": control_row,
                        "paired_deeper_result": eligible_pair})
    return results, eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sidecars", nargs="+", type=Path)
    parser.add_argument("--metric", choices=("quiescence", "search"), required=True)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--eval-file", required=True, type=Path)
    parser.add_argument("--pairs-per-phase", type=int, default=50)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--nodes", type=int, default=36_000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if min(args.pairs_per_phase, args.depth, args.nodes) < 1:
        parser.error("pair limit, depth and node cap must be positive")
    try:
        samples = list(read_samples(args.sidecars, args.metric))
        pairs = list(select_pairs(samples, args.pairs_per_phase, args.seed))
        if not pairs:
            raise ValueError("no matched pairs in diagnostic sidecars")
        started = process_cpu()
        engine = verified_engine(args.engine, args.eval_file)
        try:
            results, eligible = audit_pairs(pairs, engine, args.depth, args.nodes)
        finally:
            engine.send("quit")
            engine.process.wait(timeout=10)
        print(json.dumps({
            "metric": args.metric, "samples": len(samples), "seed": args.seed,
            "recheck_max_depth": args.depth, "recheck_node_cap": args.nodes,
            "engine_sha256": file_sha256(args.engine), "eval_sha256": file_sha256(args.eval_file),
            "cpu_seconds": process_cpu() - started, "paired_deeper_results": len(eligible),
            "score_sign": compare_metric(eligible, "opposite_sign"),
            "bestmove": compare_metric(eligible, "different_bestmove"), "pairs": results,
        }, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"deeper-search audit: {error}\n")


if __name__ == "__main__":
    main()
