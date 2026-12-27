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
1 a search differed or failed, 2 identical but not shown to be faster,
3 interrupted (only complete matching blocks can be resumed).
Use `--idle-only --checkpoint FILE` on the tournament machine. Add
`--resume` to the exact same command to continue after an interruption.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from run_parallel_sprt import host_identity
from sekirei_tools.artifacts import atomic_write_json, file_sha256

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "sekirei.speed-check.v1"
HEAVY_PROCESSES = {"cargo", "rustc", "sekirei-match", "sekirei-train", "train"}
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
        try:
            self.send("usi")
            self.read_until("usiok")
            for option in (f"EvalFile value {evalfile.resolve()}", "FV_SCALE value 24",
                           "Threads value 1", "USI_Hash value 64"):
                self.send(f"setoption name {option}")
            # Do not let two failed loads produce identical material searches.
            self.send("isready")
            lines = self.read_until("readyok")
            self.ready_lines = lines
            self.ready_response = "".join(lines)
            if f"info string NNUE weights loaded from {evalfile.resolve()}" not in (
                line.strip() for line in lines
            ):
                raise RuntimeError(f"{binary} did not load the requested EvalFile")
            self.search("startpos", 1000)  # discard the first search
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()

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


class InterruptedSample(RuntimeError):
    """A competing job made the current sample unusable."""


def check_idle() -> None:
    try:
        rows = subprocess.run(
            ["ps", "-axo", "comm="], capture_output=True, text=True, check=True, timeout=3,
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError) as error:
        raise InterruptedSample(f"cannot inspect competing processes: {error}") from error
    if any(Path(row.strip()).name in HEAVY_PROCESSES for row in rows):
        raise InterruptedSample("another build, match or training process is running")


class IdleMonitor:
    """Check around each ABBA block and sample competing jobs between checks."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.interruption: InterruptedSample | None = None
        self.thread = threading.Thread(target=self.poll)

    def __enter__(self) -> IdleMonitor:
        check_idle()
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()

    def poll(self) -> None:
        while not self.stop.wait(0.25):
            try:
                check_idle()
            except InterruptedSample as error:
                self.interruption = error
                return

    def check(self) -> None:
        if self.interruption is not None:
            raise self.interruption
        check_idle()


def resume_ratios(path: Path, identity: dict, sample_count: int) -> list[float]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("identity") != identity:
        raise ValueError("checkpoint inputs or host differ from this invocation")
    if "failed_position" in saved:
        raise ValueError("checkpoint already recorded a search mismatch")
    ratios = saved.get("log_ratios")
    if (
        not isinstance(ratios, list) or len(ratios) > sample_count
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in ratios)
    ):
        raise ValueError("invalid checkpoint samples")
    return ratios


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--evalfile", type=Path, required=True, help="r6 network")
    parser.add_argument("--positions", type=Path, default=ROOT / "docs/yardstick/gauge.sfen")
    parser.add_argument("--every", type=int, default=5, help="use every Nth position")
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--checkpoint", type=Path, help="save complete samples for later resumption")
    parser.add_argument("--resume", action="store_true", help="resume an existing checkpoint")
    parser.add_argument("--idle-only", action="store_true", help="interrupt on competing builds, matches or training (POSIX)")
    args = parser.parse_args()
    if min(args.every, args.nodes, args.repeats) < 1:
        parser.error("--every, --nodes and --repeats must be positive")
    if not args.evalfile.is_file():
        parser.error(f"no such file: {args.evalfile}")
    positions = load_positions(args.positions, args.every)
    if not positions:
        parser.error("no positions")
    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")

    identity = {}
    ratios: list[float] = []
    if args.checkpoint is not None:
        if args.checkpoint.exists() != args.resume:
            parser.error("use --resume only with an existing checkpoint; choose a new path to start over")
        try:
            identity = {
                "schema": SCHEMA, "runner": file_sha256(Path(__file__)),
                "baseline": file_sha256(args.baseline), "candidate": file_sha256(args.candidate),
                "evalfile": file_sha256(args.evalfile), "positions": file_sha256(args.positions),
                "every": args.every, "nodes": args.nodes, "repeats": args.repeats,
                "idle_only": args.idle_only, "host": host_identity(),
                "hostname": platform.node(), "release": platform.release(), "version": platform.version(),
            }
            if args.resume:
                ratios = resume_ratios(args.checkpoint, identity, len(positions) * args.repeats)
            else:
                atomic_write_json(args.checkpoint, {"identity": identity, "log_ratios": []})
        except (OSError, ValueError) as error:
            parser.error(str(error))

    try:
        with ExitStack() as resources:
            idle = resources.enter_context(IdleMonitor()) if args.idle_only else None
            if len(ratios) < len(positions) * args.repeats:
                engines = []
                for binary in (args.baseline, args.candidate):
                    engine = Engine(binary, args.evalfile)
                    resources.callback(engine.close)
                    engines.append(engine)
            for position in (positions * args.repeats)[len(ratios):]:
                if idle is not None:
                    idle.check()
                elapsed = [0.0, 0.0]
                signatures = []
                for side in (0, 1, 1, 0):
                    seconds, signature = engines[side].search(position, args.nodes)
                    elapsed[side] += seconds
                    signatures.append(signature)
                    if idle is not None and idle.interruption is not None:
                        raise idle.interruption
                if idle is not None:
                    idle.check()
                if any(signature != signatures[0] for signature in signatures):
                    print(f"search differs: {position}")
                    if args.checkpoint is not None:
                        atomic_write_json(args.checkpoint, {
                            "identity": identity, "log_ratios": ratios, "failed_position": position,
                        })
                    return 1
                ratios.append(math.log(elapsed[0] / elapsed[1]))
                if args.checkpoint is not None:
                    atomic_write_json(args.checkpoint, {"identity": identity, "log_ratios": ratios})
    except (InterruptedSample, KeyboardInterrupt) as error:
        print(f"interrupted after {len(ratios)} complete samples" + (f": {error}" if str(error) else ""))
        return 3
    except (OSError, RuntimeError) as error:
        print(f"speed comparison failed: {error}", file=sys.stderr)
        return 1
    change, margin = speed_change(ratios)
    print(f"identical searches: {len(positions)} positions x {args.repeats}, {args.nodes} nodes")
    print(f"candidate speed: {change:+.2f}% ±{margin:.2f}")
    return 0 if change - margin > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
