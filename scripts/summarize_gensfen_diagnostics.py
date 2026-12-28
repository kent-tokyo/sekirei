#!/usr/bin/env python3
"""Summarize the JSONL sidecar from gensfen --diagnostics-every."""

import argparse
import hashlib
import json
import math
import sqlite3
import statistics
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from pathlib import Path

from split_gensfen_by_game import DiskOwners, open_input


class Group:
    def __init__(self):
        self.positions = Counter()
        self.retained = 0
        self.q_gap = []
        self.search_gap = []
        self.changed = 0
        self.comparable = 0

    def add(self, sample):
        sfen = sample["sfen"].split()
        if len(sfen) != 4:
            raise ValueError("expected a four-field SFEN in diagnostics")
        self.positions[tuple(sfen[:3])] += 1
        self.retained += sample["retained"]
        static = sample["static_score"]
        quiescence = sample["quiescence_score"]
        if quiescence is not None:
            self.q_gap.append(abs(static - quiescence))
        exact = [iteration for iteration in sample["iterations"] if iteration["bound"] == "exact"]
        if exact:
            self.search_gap.append(abs(static - exact[-1]["score"]))
        moves = [item["bestmove"] for item in exact if item["bestmove"] is not None]
        if len(moves) >= 2:
            self.comparable += 1
            self.changed += len(set(moves)) > 1

    def summary(self):
        count = self.positions.total()
        return {
            "samples": count,
            "retained": self.retained,
            "unique_positions": len(self.positions),
            "duplicate_rate": ((count - len(self.positions)) / count if count else None),
            "static_quiescence_abs_gap": distribution(self.q_gap),
            "static_search_abs_gap": distribution(self.search_gap),
            "bestmove_comparisons": self.comparable,
            "bestmove_change_rate": self.changed / self.comparable if self.comparable else None,
        }


def distribution(values):
    if not values:
        return {"observed": 0, "median": None, "p90": None}
    return {
        "observed": len(values),
        "median": statistics.median(values),
        "p90": sorted(values)[math.ceil(0.9 * len(values)) - 1],
    }


class PackedPositions:
    """Sort the same 16-byte keys as DiskOwners in a fixed-size array."""

    def __init__(self, expected_rows):
        try:
            import numpy as np
        except ImportError as error:
            raise ValueError("--training-row-count requires NumPy") from error
        self.keys = np.empty(expected_rows, dtype="S16")
        self.bytes = memoryview(self.keys).cast("B")
        self.written = 0

    def add_position(self, position):
        if self.written >= len(self.keys):
            raise ValueError(f"more than {len(self.keys)} training rows")
        offset = 16 * self.written
        self.bytes[offset:offset + 16] = hashlib.sha256(position).digest()[:16]
        self.written += 1

    def unique_positions(self):
        count = len(self.keys)
        if self.written != count:
            raise ValueError(f"expected {count} training rows, got {self.written}")
        if count == 0:
            return 0
        self.keys.sort()
        distinct = 1
        block = 1024 * 1024
        for start in range(1, count, block):
            stop = min(count, start + block)
            distinct += int((self.keys[start:stop] != self.keys[start - 1:stop - 1]).sum())
        return distinct


def summarize_rows(paths, cpu_seconds, spill_dir=None, training_row_count=None):
    rows = 0
    with ExitStack() as stack:
        if training_row_count is not None:
            if training_row_count < 0 or spill_dir is not None:
                raise ValueError("a packed index needs a nonnegative row count and no spill directory")
            index = PackedPositions(training_row_count)
            record, count_unique = index.add_position, index.unique_positions
        elif spill_dir is not None:
            scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=spill_dir))
            db = stack.enter_context(closing(sqlite3.connect(Path(scratch) / "positions.sqlite")))
            index = DiskOwners(db)
            record, count_unique = index.add_position, index.unique_positions
        else:
            seen = set()
            record = seen.add

            def count_unique():
                return len(seen)

        for path in paths:
            with open_input(path) as source:
                for lineno, line in enumerate(source, 1):
                    fields = line.split(b"\t")
                    sfen = fields[0].split()
                    if len(fields) != 6 or len(sfen) != 4:
                        raise ValueError(f"{path}:{lineno}: expected original six-column gensfen rows")
                    record(b" ".join(sfen[:3]))
                    rows += 1
        unique = count_unique()
    return {
        "rows": rows, "unique_positions": unique,
        "unique_positions_per_cpu_second": unique / cpu_seconds if cpu_seconds else None,
    }


def summarize(paths, cpu_seconds=None, training_rows=(), spill_dir=None, training_row_count=None):
    overall = Group()
    groups = defaultdict(Group)
    endings = Counter()
    ids = set()
    budgets = defaultdict(Counter)
    starts = Counter()
    parents = set()
    for path in paths:
        with open_input(path) as source:
            for lineno, line in enumerate(source, 1):
                game = json.loads(line)
                game_id = game["source_game_id"]
                if game_id in ids:
                    raise ValueError(f"{path}:{lineno}: duplicate source game {game_id}")
                ids.add(game_id)
                endings[game["end"]] += 1
                parent = game.get("parent_source_game_id")
                if parent is None:
                    starts["opening"] += 1
                else:
                    parents.add(parent)
                    phase = "middle" if game["restart_ply"] < 100 else "late"
                    kind = "focused" if game.get("focused_restart") else "random"
                    starts[f"{phase}/{kind}"] += 1
                for name, totals in game.get("budgets", {}).items():
                    budgets[name].update(totals)
                for sample in game["positions"]:
                    ply = sample["ply"]
                    phase = "opening" if ply < 40 else "middle" if ply < 100 else "late"
                    best = sample["bestmove"]
                    is_drop = best is not None and "*" in best
                    move = "none" if best is None else "drop" if is_drop else "board"
                    check = "in_check" if sample["in_check"] else "clear"
                    overall.add(sample)
                    groups[f"{phase}/{move}/{check}"].add(sample)
    summary = overall.summary()
    if cpu_seconds is not None:
        summary["unique_samples_per_cpu_second"] = summary["unique_positions"] / cpu_seconds
    by_budget = {}
    for name, totals in sorted(budgets.items()):
        searched = totals["searched"]
        if searched:
            by_budget[name] = {
                **totals,
                "mean_actual_nodes": totals["nodes"] / searched,
                "mean_requested_nodes": totals["requested_nodes"] / searched,
                "depth_cap_rate": totals["depth_completed"] / searched,
                "retained_rate": totals["retained"] / searched,
            }
    return {
        "games": len(ids),
        "game_starts": dict(sorted(starts.items())),
        "unique_restart_parents": len(parents),
        "search_budgets": by_budget,
        "training_rows": (summarize_rows(training_rows, cpu_seconds, spill_dir, training_row_count)
                          if training_rows else None),
        "end_reasons": dict(sorted(endings.items())),
        "cpu_seconds": cpu_seconds,
        "overall": summary,
        "groups": {key: group.summary() for key, group in sorted(groups.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sidecars", nargs="+", type=Path)
    parser.add_argument("--cpu-seconds", type=float, help="Sum of user and system CPU time")
    parser.add_argument("--training-rows", type=Path, action="append", default=[])
    index = parser.add_mutually_exclusive_group()
    index.add_argument("--spill-dir", type=Path, help="Store the training position index in a scratch database here")
    index.add_argument("--training-row-count", type=int,
                       help="Use 16 bytes of RAM per training row in a packed digest index (requires NumPy)")
    args = parser.parse_args()
    if args.cpu_seconds is not None and (
        not math.isfinite(args.cpu_seconds) or args.cpu_seconds <= 0
    ):
        parser.error("--cpu-seconds must be finite and positive")
    if args.training_row_count is not None and (args.training_row_count < 0 or not args.training_rows):
        parser.error("--training-row-count requires --training-rows and a nonnegative count")
    try:
        report = summarize(args.sidecars, args.cpu_seconds, args.training_rows, args.spill_dir,
                           args.training_row_count)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"diagnostic summary: {error}\n")


if __name__ == "__main__":
    main()
