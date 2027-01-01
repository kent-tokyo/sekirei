#!/usr/bin/env python3
"""Find positions where a short search picks a move that deep searches reject.

    mine_weaknesses.py games ENGINE EVAL OPENINGS OUT.jsonl --games 300
    mine_weaknesses.py judge ENGINE EVAL IN.jsonl OUT.jsonl [--limit N]
    mine_weaknesses.py report SEEDS_JUDGED.jsonl NEIGHBOURS_JUDGED.jsonl

A position is judged only if it is balanced (|score| <= 300 at 100k nodes). It
is weak if the 100k move (2 of 3 repeats) loses at least 0.05 win probability
against the 3M move, and again at 20M. The thresholds were fixed before the
first measurement. Output is appended, so an interrupted run continues.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHORT, DEEP, VERY_DEEP = 100_000, 3_000_000, 20_000_000
BALANCE, LOSS = 300, 0.05


def win(score: int) -> float:
    return 1 / (1 + math.exp(-score / 600))


class Engine:
    def __init__(self, path: str, evalfile: str):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.send("usi")
        self.until("usiok")
        for name, value in (("EvalFile", Path(evalfile).resolve()), ("FV_SCALE", 24),
                            ("Threads", 1), ("Hash", 128)):
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        if not any("NNUE weights loaded" in line for line in self.until("readyok")):
            raise RuntimeError("the evaluation file did not load")

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def until(self, prefix: str) -> list[str]:
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine closed before {prefix}")
            lines.append(line.strip())
            if line.startswith(prefix):
                return lines

    def search(self, position: str, nodes: int) -> tuple[str, int]:
        """Best move and score for the side to move, from an empty table."""
        self.send("usinewgame")
        self.send("isready")
        self.until("readyok")
        self.send(f"position {position}")
        self.send(f"go nodes {nodes}")
        lines = self.until("bestmove")
        score = 0
        for line in lines:
            t = line.split()
            if t[:1] == ["info"] and "score" in t:
                kind, value = t[t.index("score") + 1], t[t.index("score") + 2]
                if kind == "cp":
                    score = int(value)
                else:
                    score = -30000 if value.startswith("-") else 30000
        return lines[-1].split()[1], score


def after(position: str, move: str) -> str:
    return f"{position} {move}" if " moves " in position else f"{position} moves {move}"


def value_of(engine: Engine, position: str, move: str, nodes: int) -> float:
    """Win probability the mover keeps after `move`."""
    if move in ("resign", "win"):
        return 0.0 if move == "resign" else 1.0
    return 1 - win(engine.search(after(position, move), nodes)[1])


def judge(engine: Engine, item: dict) -> dict:
    position = item["position"]
    short = [engine.search(position, SHORT + SHORT * r * 3 // 100) for r in range(3)]
    score = sorted(s for _, s in short)[1]
    move, votes = Counter(m for m, _ in short).most_common(1)[0]
    result = dict(item, score=score, short_move=move, balanced=abs(score) <= BALANCE, weak=False)
    if not result["balanced"] or votes < 2 or move in ("resign", "win"):
        return result
    for nodes, key in ((DEEP, "deep"), (VERY_DEEP, "very_deep")):
        best = engine.search(position, nodes)[0]
        result[f"{key}_move"] = best
        if best == move:
            return result
        loss = value_of(engine, position, best, nodes) - value_of(engine, position, move, nodes)
        result[f"{key}_loss"] = round(loss, 4)
        if loss < LOSS:
            return result
    result["weak"] = True
    return result


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pool(jobs: int, engine: str, evalfile: str):
    local = threading.local()

    def get() -> Engine:
        if not hasattr(local, "engine"):
            local.engine = Engine(engine, evalfile)
        return local.engine

    return ThreadPoolExecutor(jobs), get


def run_judge(args) -> None:
    done = {r["id"] for r in read(args.out)} if Path(args.out).exists() else set()
    items = [i for i in read(args.input)[: args.limit] if i["id"] not in done]
    executor, get = pool(args.jobs, args.engine, args.evalfile)
    with executor, open(args.out, "a") as out:
        for result in executor.map(lambda i: judge(get(), i), items):
            out.write(json.dumps(result) + "\n")
            out.flush()


def play(engine: Engine, opening: str, number: int) -> list[dict]:
    position, scores = opening, []
    plies = len(opening.split()) - 2
    while plies + len(scores) < 80:
        move, score = engine.search(position, 30_000)
        if move in ("resign", "win") or abs(score) > 2000:
            break
        scores.append((position, score))
        position = after(position, move)
    usable = [p for i, (p, s) in enumerate(scores)
              if abs(s) <= BALANCE and plies + i >= 20 and i >= 2]
    rng = random.Random(number)
    return [{"id": f"g{number}-{k}", "position": p}
            for k, p in enumerate(rng.sample(usable, min(2, len(usable))))]


def run_games(args) -> None:
    openings = [line.strip() for line in Path(args.openings).read_text().splitlines()
                if line.startswith("startpos moves")][: args.games]
    executor, get = pool(args.jobs, args.engine, args.evalfile)
    with executor, open(args.out, "x") as out:
        for found in executor.map(lambda n: play(get(), openings[n], n), range(len(openings))):
            for item in found:
                out.write(json.dumps(item) + "\n")


def rate(rows: list[dict]) -> tuple[int, int]:
    balanced = [r for r in rows if r["balanced"]]
    return sum(r["weak"] for r in balanced), len(balanced)


def run_report(args) -> None:
    seeds, near = read(args.seeds), read(args.neighbours)
    weak, n = rate(seeds)
    print(f"random positions: {weak}/{n} weak ({weak / max(n, 1):.3f})")
    weak_ids = {r["id"] for r in seeds if r["weak"]}
    groups = {}
    for r in near:
        groups.setdefault(r["seed"], []).append(r)
    sides = [[g for s, g in groups.items() if (s in weak_ids) == flag] for flag in (True, False)]
    rates = []
    for name, side in zip(("near weak seeds", "near other seeds"), sides):
        w, n = rate([r for g in side for r in g])
        rates.append(w / max(n, 1))
        print(f"{name}: {w}/{n} weak ({rates[-1]:.3f}) from {len(side)} seeds")
    # Resample whole seeds: neighbours of one seed are not independent.
    rng, ratios = random.Random(1), []
    for _ in range(10_000):
        sample = [rate([r for g in rng.choices(side, k=len(side)) for r in g]) for side in sides]
        (a, na), (b, nb) = sample
        ratios.append((a / max(na, 1)) / (b / nb) if b else math.inf if a else 0.0)
    ratios.sort()
    point = rates[0] / rates[1] if rates[1] else math.inf
    print(f"ratio {point:.2f}, 95% CI {ratios[250]:.2f} to {ratios[9749]:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, function, files in (("games", run_games, ("engine", "evalfile", "openings", "out")),
                                  ("judge", run_judge, ("engine", "evalfile", "input", "out")),
                                  ("report", run_report, ("seeds", "neighbours"))):
        p = sub.add_parser(name)
        for f in files:
            p.add_argument(f)
        p.add_argument("--jobs", type=int, default=4)
        p.add_argument("--games", type=int, default=300)
        p.add_argument("--limit", type=int)
        p.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
