#!/usr/bin/env python3
"""Build a stratified mate-regression hold-out from Generated Tsume-Shogi v5.

Source: tokoroten-jp/generated-tsume-shogi on Hugging Face (CC BY 4.0). The
input is the gzip JSONL that `MANIFEST.txt` in the source folder describes
(one test shard per config, column subset). The output is a small, versioned
JSONL fixture used only to *measure* mate search. It must never be used as
training data, for tuning, or for candidate selection.

Strata: config/label x mate length x futile interposition x first-move drop x
pawn drop in the main line x promotion in the main line. Each stratum gets at
most `--per-stratum` rows, chosen by a seeded hash of the row id, so the same
input always gives the same fixture.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

SOURCES = (
    ("default", "default.test.jsonl.gz"),
    ("floodgate", "floodgate.test.jsonl.gz"),
    ("unsound", "unsound.test.jsonl.gz"),
)
KEEP = (
    "id",
    "sfen",
    "mate_ply",
    "label",
    "has_futile_interposition",
    "unique_first_move",
    "main_line",
    "origin_class",
)


def length_bucket(mate_ply: int) -> str:
    if mate_ply <= 3:
        return str(mate_ply)
    if mate_ply <= 9:
        return "5-9"
    if mate_ply <= 15:
        return "11-15"
    return "17+"


def stratum(config: str, row: dict) -> tuple:
    moves = row["main_line"].split()
    return (
        config,
        row["label"],
        length_bucket(int(row["mate_ply"])),
        bool(row["has_futile_interposition"]),
        "*" in moves[0],
        any(m.startswith("P*") for m in moves[::2]),
        any(m.endswith("+") for m in moves),
    )


def rank(seed: str, row_id: str) -> str:
    return hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-stratum", type=int, default=6)
    parser.add_argument("--seed", default="sekirei-tsume-holdout-v1")
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()

    buckets: dict[tuple, list[tuple[str, dict]]] = defaultdict(list)
    for config, name in SOURCES:
        with gzip.open(args.source_dir / name, "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = stratum(config, row)
                entry = (rank(args.seed, row["id"]), row)
                bucket = buckets[key]
                bucket.append(entry)
                if len(bucket) > args.per_stratum * 4:
                    bucket.sort(key=lambda item: item[0])
                    del bucket[args.per_stratum :]

    rows = []
    for key in sorted(buckets, key=repr):
        picked = sorted(buckets[key], key=lambda item: item[0])[: args.per_stratum]
        for _, row in picked:
            out = {k: row[k] for k in KEEP}
            out["config"] = key[0]
            out["stratum"] = "|".join(str(part) for part in key)
            rows.append(out)
    rows.sort(key=lambda row: (row["config"], row["mate_ply"], row["id"]))
    header = {
        "schema": "sekirei.tsume-holdout.v1",
        "source": "https://huggingface.co/datasets/tokoroten-jp/generated-tsume-shogi",
        "source_commit": args.source_commit,
        "license": "CC BY 4.0",
        "use": "measurement only; never training, tuning or candidate selection",
        "seed": args.seed,
        "per_stratum": args.per_stratum,
        "rows": len(rows),
    }
    with args.output.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(header, ensure_ascii=False) + "\n")
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} rows from {len(buckets)} strata to {args.output}")


if __name__ == "__main__":
    main()
