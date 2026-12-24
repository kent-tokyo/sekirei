#!/usr/bin/env python3
"""Build profile-guided (PGO, fat LTO) `sekirei` and `sekirei-csa` for match play.

Three steps: build an instrumented engine, let it search the training positions,
rebuild with the collected profile. The search itself is unchanged, so the node
counts and moves equal those of a normal release build; only the speed differs.
Ordinary `cargo build` settings stay as they are: fat LTO made x86 builds slower.

    rustup component add llvm-tools
    python3 scripts/build_pgo.py --evalfile /path/to/sekirei-halfkp-r7-v0.5.6.bin

The results are in `target/pgo/<host triple>/release/`. `sekirei-csa` shares the
search crates with `sekirei`, so the same profile covers its search.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSITIONS = ROOT / "docs/yardstick/gauge.sfen"


def host_triple() -> str:
    out = subprocess.run(["rustc", "-vV"], check=True, capture_output=True, text=True).stdout
    return next(line.split()[1] for line in out.splitlines() if line.startswith("host:"))


def llvm_profdata(host: str) -> Path:
    sysroot = subprocess.run(
        ["rustc", "--print", "sysroot"], check=True, capture_output=True, text=True
    ).stdout.strip()
    tool = Path(sysroot) / "lib/rustlib" / host / "bin/llvm-profdata"
    if not tool.exists():
        raise SystemExit("llvm-profdata not found: run `rustup component add llvm-tools`")
    return tool


def build(target_dir: Path, host: str, profile_flag: str, packages: list[str]) -> Path:
    env = dict(os.environ, CARGO_PROFILE_RELEASE_LTO="fat")
    # The separator form keeps a path with spaces in one flag.
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(["-Ctarget-cpu=native", profile_flag])
    # --target keeps build scripts out of the instrumentation.
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--target", host,
         "--target-dir", str(target_dir), *(arg for name in packages for arg in ("-p", name))],
        check=True, cwd=ROOT, env=env,
    )
    return target_dir / host / "release"


def position_command(line: str) -> str:
    return f"position {line}" if line.startswith("startpos") else f"position sfen {line}"


def train(engine: Path, evalfile: Path, positions: list[str], nodes: int) -> None:
    proc = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(command: str) -> None:
        proc.stdin.write(command + "\n")
        proc.stdin.flush()

    def wait_for(prefix: str) -> None:
        for line in proc.stdout:
            if line.startswith("info string error"):
                raise SystemExit(line.strip())
            if line.startswith(prefix):
                return
        raise SystemExit(f"engine exited before {prefix}")

    for command in (f"setoption name EvalFile value {evalfile}", "setoption name Threads value 1"):
        send(command)
    send("isready")
    wait_for("readyok")
    for line in positions:
        send("usinewgame")
        send(position_command(line))
        send(f"go nodes {nodes}")
        wait_for("bestmove")
    send("quit")
    if proc.wait() != 0:
        raise SystemExit("the instrumented engine failed; no profile was written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evalfile", type=Path, required=True, help="NNUE weight used in matches")
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target/pgo")
    parser.add_argument("--nodes", type=int, default=1_000_000, help="nodes per training position")
    parser.add_argument("--every", type=int, default=8, help="train on every N-th gauge position")
    args = parser.parse_args()

    evalfile = args.evalfile.resolve()
    if not evalfile.is_file():
        raise SystemExit(f"no such weight file: {evalfile}")
    host = host_triple()
    profdata_tool = llvm_profdata(host)
    target_dir = args.target_dir.resolve()
    raw = target_dir / "profile-raw"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir(parents=True)

    positions = [l for l in POSITIONS.read_text().splitlines() if l.strip()][:: args.every]
    engine = build(target_dir, host, f"-Cprofile-generate={raw}", ["sekirei"]) / "sekirei"
    train(engine, evalfile, positions, args.nodes)
    merged = target_dir / "sekirei.profdata"
    subprocess.run([profdata_tool, "merge", "-o", merged, *raw.glob("*.profraw")], check=True)
    out = build(target_dir, host, f"-Cprofile-use={merged}", ["sekirei", "sekirei-csa"])
    print(out / "sekirei")
    print(out / "sekirei-csa")


if __name__ == "__main__":
    main()
