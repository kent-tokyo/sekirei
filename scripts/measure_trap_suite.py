#!/usr/bin/env python3
"""Measure how often a USI engine falls for bishop-drop traps like AWAKE's B*2h.

The suite (scripts/fixtures/bishop_drop_traps_v1.json) has three classes:

* ``trap``: the drop looks good to a short search and is worse than the
  alternative in a deep one. Playing it is a failure.
* ``deep-trap``: the same, but it still fools searches of hundreds of thousands
  or millions of nodes. These have the shape of AWAKE's B*2h.
* ``sound``: the drop is the better move. Avoiding it is a failure, so an
  engine cannot score well by refusing every drop.

    python3 scripts/measure_trap_suite.py --engine target/release/sekirei \\
        --evalfile /path/sekirei-halfkp-r9-v0.5.9.bin --nodes 30000,300000,3000000

This is a diagnostic. It cannot accept or reject a change; only the standard
strength test can (docs/strength_testing.md).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sekirei_tools.artifacts import atomic_write_json, file_sha256

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "scripts/fixtures/bishop_drop_traps_v1.json"
SUITE_SCHEMA = "sekirei.trap-suite.v1"
SCHEMA = "sekirei.trap-suite-result.v1"
CLASSES = ("trap", "deep-trap", "sound")


def load_suite(path: Path) -> list[dict]:
    suite = json.loads(path.read_text(encoding="utf-8"))
    if suite.get("schema") != SUITE_SCHEMA:
        raise ValueError(f"{path}: expected schema {SUITE_SCHEMA}")
    positions = suite["positions"]
    ids = [entry["id"] for entry in positions]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: position ids must be present and unique")
    for entry in positions:
        if entry["class"] not in CLASSES:
            raise ValueError(f"{path}: {entry['id']}: unknown class {entry['class']}")
    return positions


class Engine:
    def __init__(self, command: Path, evalfile: Path | None, options: list[str]):
        self.process = subprocess.Popen(
            [str(command.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True)
        try:
            self.send("usi")
            self.read_until("usiok")
            if evalfile is not None:
                self.send(f"setoption name EvalFile value {evalfile.resolve()}")
            for option in options:
                name, value = option.split("=", 1)
                self.send(f"setoption name {name} value {value}")
            self.send("isready")
            ready = [line.strip() for line in self.read_until("readyok")]
            # A failed load would silently measure the material evaluation.
            if (evalfile is not None and
                    f"info string NNUE weights loaded from {evalfile.resolve()}" not in ready):
                raise RuntimeError(f"{command} did not load {evalfile}")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout):
            pipe.close()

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

    def best_move(self, moves: list[str], nodes: int) -> str:
        self.send("usinewgame")
        self.send("isready")
        self.read_until("readyok")
        self.send("position startpos moves " + " ".join(moves))
        self.send(f"go nodes {nodes}")
        return self.read_until("bestmove")[-1].split()[1]


def summarize(results: list[dict], nodes: list[int]) -> list[dict]:
    """Drops played per node count and class."""
    rows = []
    for count in nodes:
        row = {"nodes": count}
        for name in CLASSES:
            chosen = [r for r in results if r["nodes"] == count and r["class"] == name]
            row[name] = {"positions": len(chosen), "drops": sum(r["dropped"] for r in chosen)}
        rows.append(row)
    return rows


def measure(engine_path: Path, evalfile: Path | None, options: list[str],
            positions: list[dict], nodes: list[int], jobs: int) -> list[dict]:
    def work(share: list[dict]) -> list[dict]:
        engine = Engine(engine_path, evalfile, options)
        try:
            return [
                {"id": entry["id"], "class": entry["class"], "nodes": count,
                 "move": move, "dropped": move == entry["drop"]}
                for entry in share for count in nodes
                for move in [engine.best_move(entry["moves"], count)]
            ]
        finally:
            engine.close()

    shares = [positions[i::jobs] for i in range(min(jobs, len(positions)))]
    with ThreadPoolExecutor(len(shares)) as pool:
        results = [row for part in pool.map(work, shares) for row in part]
    order = {entry["id"]: index for index, entry in enumerate(positions)}
    return sorted(results, key=lambda r: (order[r["id"]], r["nodes"]))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--evalfile", type=Path)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--nodes", default="30000,300000,3000000",
                        help="comma-separated node counts")
    parser.add_argument("--option", action="append", metavar="NAME=VALUE",
                        help="USI option (default: Threads=1 and Hash=256)")
    parser.add_argument("--jobs", type=int, default=1, help="engines run at once")
    parser.add_argument("--output", type=Path, help="write every move as JSON")
    args = parser.parse_args(argv)
    try:
        args.nodes = [int(part) for part in args.nodes.split(",")]
    except ValueError:
        parser.error("--nodes must be integers")
    args.option = args.option or ["Threads=1", "Hash=256"]
    if min(args.nodes) < 1 or args.jobs < 1:
        parser.error("--nodes and --jobs must be positive")
    if any("=" not in option for option in args.option):
        parser.error("--option must be NAME=VALUE")
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    positions = load_suite(args.suite)
    results = measure(args.engine, args.evalfile, args.option, positions, args.nodes, args.jobs)
    summary = summarize(results, args.nodes)
    print("drops played (lower is better for traps, higher for sound)")
    print(f"{'nodes':>10}" + "".join(f"{name:>12}" for name in CLASSES))
    for row in summary:
        cells = (f"{row[name]['drops']}/{row[name]['positions']}" for name in CLASSES)
        print(f"{row['nodes']:>10}" + "".join(f"{cell:>12}" for cell in cells))
    if args.output:
        atomic_write_json(args.output, {
            "schema": SCHEMA, "suite_sha256": file_sha256(args.suite),
            "engine_sha256": file_sha256(args.engine),
            "evalfile_sha256": file_sha256(args.evalfile) if args.evalfile else None,
            "options": args.option, "summary": summary, "results": results})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
