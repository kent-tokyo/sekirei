#!/usr/bin/env python3
"""Pick development root positions for sekirei-next-eval from gensfen output.

Takes one random position from each of the first games of a gensfen chunk
(`.zst`, needs the `zstandard` package, or plain text), so that every root is
its own game. Positions already chosen are skipped, whatever their move
number. The output is one SFEN per line; do not commit it.

    python3 scripts/select_next_eval_roots.py chunk-0000.zst roots.sfen --games 400
"""
from __future__ import annotations

import argparse
import itertools
import random
from pathlib import Path


def read_lines(path: Path) -> list[str]:
    if path.suffix != ".zst":
        return path.read_text().splitlines()
    import zstandard

    with path.open("rb") as raw:
        return zstandard.ZstdDecompressor().stream_reader(raw).read().decode().splitlines()


def select(lines: list[str], games: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    chosen: list[str] = []
    seen: set[str] = set()
    rows = (line.split("\t") for line in lines)
    for _, game in itertools.groupby(rows, key=lambda row: row[5]):
        sfen = rng.choice(list(game))[0]
        position = sfen.rsplit(" ", 1)[0]
        if position in seen:
            continue
        seen.add(position)
        chosen.append(sfen)
        if len(chosen) == games:
            break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunk", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    roots = select(read_lines(args.chunk), args.games, args.seed)
    args.output.write_text("\n".join(roots) + "\n")
    print(f"{len(roots)} roots from {args.chunk.name}")


if __name__ == "__main__":
    main()
