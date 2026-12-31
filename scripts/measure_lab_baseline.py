#!/usr/bin/env python3
"""Time each stage of the strengthening loop on a small fixed fixture.

Stages: ``gensfen`` (teacher data, material evaluator), ``split``, ``pack``,
``match`` (the parallel SPRT runner) and ``verify`` (``sekirei-stats``). Each
runs once to warm up and then ``--repeats`` times in a fresh directory; the
report gives the median and range of wall time, the peak resident memory of the
stage's process, and the bytes of its inputs and outputs.

The fixture is far too small to judge a change. It exists to compare the same
machine before and after a change, and to say which stage is slow.

Build first::

    cargo build --release -p sekirei -p sekirei-selfplay \\
        -p sekirei-match-runner -p sekirei-stats
    python3 scripts/measure_lab_baseline.py --work /tmp/lab-baseline
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(command: list[str]) -> tuple[float, int]:
    """Wall seconds and peak resident bytes of ``command``; fails loudly."""
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    errors = process.stderr.read()
    _, status, usage = os.wait4(process.pid, 0)
    seconds = time.perf_counter() - started
    process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode != 0:
        raise SystemExit(f"{command[0]} failed ({process.returncode}): {errors.decode()[-2000:]}")
    # Linux reports kilobytes, macOS bytes.
    scale = 1 if platform.system() == "Darwin" else 1024
    return seconds, usage.ru_maxrss * scale


def size(paths: list[Path]) -> int:
    return sum(p.stat().st_size for p in paths if p.is_file())


def lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def stages(bin_dir: Path, work: Path, args: argparse.Namespace) -> list[dict]:
    """The pipeline in order; later stages read earlier stages' files."""
    text = work / "games.txt"
    train, val = work / "train.bin", work / "val.bin"
    manifest = work / "split.json"
    train_txt, val_txt = work / "train.txt", work / "val.txt"
    match_dir = work / "match"
    positions = ROOT / "docs/yardstick/sprt.sfen"
    return [
        {
            "name": "gensfen",
            "command": [str(bin_dir / "gensfen"), "--out", str(text), "--games", str(args.games),
                        "--depth", "8", "--nodes", "12000", "--random-plies", "8",
                        "--seed", "1", "--threads", str(args.threads)],
            "inputs": [], "outputs": [text],
            "count": lambda: {"games": args.games, "positions": lines(text)},
        },
        {
            "name": "split",
            "command": [sys.executable, str(ROOT / "scripts/split_gensfen_by_game.py"), str(text),
                        "--train-out", str(train_txt), "--validation-out", str(val_txt),
                        "--manifest", str(manifest), "--validation-ratio", "0.02", "--seed", "1"],
            "inputs": [text], "outputs": [train_txt, val_txt],
            "count": lambda: {"positions": lines(train_txt) + lines(val_txt)},
        },
        {
            "name": "pack",
            "command": [str(bin_dir / "halfkp_pack"), "pack", str(train), str(train_txt)],
            "inputs": [train_txt], "outputs": [train],
            "count": lambda: {"records": train.stat().st_size // 158},
        },
        {
            "name": "match",
            "command": [sys.executable, str(ROOT / "scripts/run_parallel_sprt.py"),
                        "--engine1", str(bin_dir / "sekirei"), "--engine2", str(bin_dir / "sekirei"),
                        "--match-binary", str(bin_dir / "sekirei-match"),
                        "--positions", str(positions), "--byoyomi", "200",
                        "--pairs", str(args.pairs), "--concurrency", str(args.concurrency),
                        "--out-dir", str(match_dir)],
            "inputs": [positions], "outputs": [match_dir / "pairs.jsonl", match_dir / "summary.json"],
            "count": lambda: {"pairs": args.pairs, "games": 2 * args.pairs},
        },
        {
            "name": "verify",
            "command": [str(bin_dir / "sekirei-stats"), "verify", str(match_dir)],
            "inputs": [match_dir / "pairs.jsonl", match_dir / "summary.json"], "outputs": [],
            "count": lambda: {"pairs": lines(match_dir / "pairs.jsonl")},
        },
    ]


def measure(args: argparse.Namespace) -> dict:
    results: dict[str, dict] = {}
    for round_index in range(args.repeats + 1):  # round 0 is the warm-up
        work = args.work / f"round-{round_index}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        for stage in stages(args.bin_dir, work, args):
            seconds, peak = run(stage["command"])
            if round_index == 0:
                continue
            entry = results.setdefault(stage["name"], {"seconds": [], "peak_rss_bytes": []})
            entry["seconds"].append(seconds)
            entry["peak_rss_bytes"].append(peak)
            entry["input_bytes"] = size(stage["inputs"])
            entry["output_bytes"] = size(stage["outputs"])
            entry["count"] = stage["count"]()
    return results


def table(results: dict) -> str:
    rows = ["| stage | count | median s | range s | peak RSS MiB | input B | output B |",
            "|---|---|---|---|---|---|---|"]
    for name, entry in results.items():
        seconds = entry["seconds"]
        count = ", ".join(f"{value} {key}" for key, value in entry["count"].items())
        rows.append(
            f"| {name} | {count} | {statistics.median(seconds):.2f} | "
            f"{min(seconds):.2f}-{max(seconds):.2f} | "
            f"{max(entry['peak_rss_bytes']) / 2**20:.0f} | "
            f"{entry['input_bytes']} | {entry['output_bytes']} |")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", type=Path, required=True, help="scratch directory (rounds are recreated)")
    parser.add_argument("--bin-dir", type=Path, default=ROOT / "target/release")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2)))
    parser.add_argument("--concurrency", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.bin_dir = args.bin_dir.resolve()
    results = measure(args)
    print(json.dumps({
        "host": {"system": platform.system(), "machine": platform.machine(), "logical_cpus": os.cpu_count()},
        "settings": {"games": args.games, "pairs": args.pairs, "threads": args.threads,
                     "concurrency": args.concurrency, "repeats": args.repeats},
        "stages": results,
    }, indent=2))
    print(table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
