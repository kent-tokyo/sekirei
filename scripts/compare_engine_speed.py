#!/usr/bin/env python3
"""Compare the speed of two Sekirei builds that must search identically.

Both engines search the same positions to the same node count in A B B A order,
with one thread and a fresh hash table. Every ``info`` line (depth, nodes,
score, PV; not the timing fields) and the best move must match. This is the
check for speed-ups in docs/strength_testing.md:

    python3 scripts/compare_engine_speed.py \\
        --baseline target/baseline/sekirei --candidate target/candidate/sekirei \\
        --evalfile /path/sekirei-halfkp-r6-v0.5.0.bin

Exit status: 0 identical and faster (the 95% interval is above zero),
1 a search differed, 2 identical but not shown to be faster.
Run it on an idle machine.
"""
from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMING = re.compile(r" (?:nps|time) \d+")


def search_signature(lines: list[str]) -> list[str]:
    """What the search did, without the fields that depend on the clock."""
    return [TIMING.sub("", line).strip() for line in lines
            if line.startswith("bestmove") or (line.startswith("info ") and " nodes " in line)]


def speed_change(log_ratios: list[float]) -> tuple[float, float]:
    """Mean speed change and 95% half-width, in percent."""
    n = len(log_ratios)
    mean = sum(log_ratios) / n
    if n < 2:
        return 100 * math.expm1(mean), math.inf
    variance = sum((x - mean) ** 2 for x in log_ratios) / (n - 1)
    return 100 * math.expm1(mean), 196 * math.sqrt(variance / n)


class Engine:
    def __init__(self, binary: Path, evalfile: Path):
        self.process = subprocess.Popen(
            [str(binary.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True)
        self.send("usi")
        self.read_until("usiok")
        for option in (f"EvalFile value {evalfile.resolve()}", "FV_SCALE value 24",
                       "Threads value 1", "USI_Hash value 64"):
            self.send(f"setoption name {option}")
        # Load the network before the first usinewgame, as a GUI does.
        self.send("isready")
        self.ready_response = "".join(self.read_until("readyok"))
        # The first search of a process can differ from later ones; discard it.
        self.search("startpos", 1000)

    def send(self, line: str) -> None:
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def read_until(self, prefix: str) -> list[str]:
        lines = []
        for line in self.process.stdout:
            lines.append(line)
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f"{self.process.args[0]} exited before {prefix}")

    def search(self, position: str, nodes: int) -> tuple[float, list[str]]:
        self.send("usinewgame")
        self.send("isready")
        self.read_until("readyok")
        self.send(f"position {position}")
        start = time.perf_counter()
        self.send(f"go nodes {nodes}")
        lines = self.read_until("bestmove")
        return time.perf_counter() - start, search_signature(lines)


def load_positions(path: Path, every: int) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line and not line.startswith("#")][::every]
    return [line if line.startswith(("startpos", "sfen ")) else f"sfen {line}" for line in lines]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--evalfile", type=Path, required=True, help="r6 network")
    parser.add_argument("--positions", type=Path, default=ROOT / "docs/yardstick/gauge.sfen")
    parser.add_argument("--every", type=int, default=5, help="use every Nth position")
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.every, args.nodes, args.repeats) < 1:
        parser.error("--every, --nodes and --repeats must be positive")
    if not args.evalfile.is_file():
        parser.error(f"no such file: {args.evalfile}")
    positions = load_positions(args.positions, args.every)
    if not positions:
        parser.error("no positions")

    engines = [Engine(args.baseline, args.evalfile), Engine(args.candidate, args.evalfile)]
    ratios: list[float] = []
    try:
        for _ in range(args.repeats):
            for position in positions:
                elapsed = [0.0, 0.0]
                signatures = []
                for side in (0, 1, 1, 0):
                    seconds, signature = engines[side].search(position, args.nodes)
                    elapsed[side] += seconds
                    signatures.append(signature)
                if any(signature != signatures[0] for signature in signatures):
                    print(f"search differs: {position}")
                    return 1
                ratios.append(math.log(elapsed[0] / elapsed[1]))
    finally:
        for engine in engines:
            engine.process.kill()
            engine.process.wait()
    change, margin = speed_change(ratios)
    print(f"identical searches: {len(positions)} positions x {args.repeats}, {args.nodes} nodes")
    print(f"candidate speed: {change:+.2f}% ±{margin:.2f}")
    return 0 if change - margin > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
