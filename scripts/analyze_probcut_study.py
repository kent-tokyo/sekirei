#!/usr/bin/env python3
"""Summarize paired ProbCut reference searches and compare margin tables."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import ceil
from statistics import median

MATE_BOUND = 899_000
LATE_MOVE_NUMBER = 80


def depth_band(depth):
    return min(2, (int(depth) - 5) // 2)


def depth_group(row):
    return depth_band(row["depth"]), row["improving"] == "true"


def position_group(row):
    return (
        *depth_group(row),
        int(row["move_number"]) >= LATE_MOVE_NUMBER,
        row["major_in_hand"] == "true",
    )


def metric(errors, quantile):
    ordered = sorted(errors)
    return {
        "samples": len(ordered),
        "median": median(ordered),
        "p90": ordered[ceil(len(ordered) * 0.90) - 1],
        "p95": ordered[ceil(len(ordered) * 0.95) - 1],
        "p99": ordered[ceil(len(ordered) * 0.99) - 1],
        "candidate_margin": max(50, ordered[ceil(len(ordered) * quantile) - 1]),
    }


def group_table(rows, features, quantile):
    groups = defaultdict(list)
    for row in rows:
        groups[features(row)].append(row["shallow"] - row["deep"])
    return {key: metric(errors, quantile) for key, errors in sorted(groups.items())}


def margin_for(row, tables, minimum):
    for features, table in tables:
        stats = table.get(features(row))
        if stats is not None and stats["samples"] >= minimum:
            return stats["candidate_margin"]
    return row["fixed_margin"]


def compare_by_opening(rows, quantile, minimum):
    by_opening = defaultdict(list)
    for row in rows:
        by_opening[row["position"]].append(row)
    results = {
        name: {"trials": 0, "estimated_cuts": 0, "deep_below_beta": 0}
        for name in ("fixed", "depth", "depth_and_position")
    }
    if len(by_opening) < 2:
        return results

    for opening, held_out in by_opening.items():
        training = [row for row in rows if row["position"] != opening]
        depth_table = (depth_group, group_table(training, depth_group, quantile))
        position_table = (position_group, group_table(training, position_group, quantile))
        for row in held_out:
            margins = {
                "fixed": row["fixed_margin"],
                "depth": margin_for(row, (depth_table,), minimum),
                "depth_and_position": margin_for(row, (position_table, depth_table), minimum),
            }
            for name, margin in margins.items():
                counts = results[name]
                counts["trials"] += 1
                if row["shallow"] >= row["original_beta"] + margin:
                    counts["estimated_cuts"] += 1
                    counts["deep_below_beta"] += row["deep"] < row["original_beta"]
    return results


def analyze(source, quantile, minimum):
    pairs = []
    outcomes = Counter()
    cutoff_confirmations = Counter()
    reference_status = Counter()
    for row in csv.DictReader(source, delimiter="\t"):
        outcomes[row["outcome"]] += 1
        if row["outcome"] == "Cutoff":
            cutoff_confirmations[row["confirm_cutoff"]] += 1
        if not row["shallow_cp"] or not row["deep_cp"]:
            reference_status["incomplete"] += 1
            continue
        shallow = int(row["shallow_cp"])
        deep = int(row["deep_cp"])
        if max(abs(shallow), abs(deep)) >= MATE_BOUND:
            reference_status["decisive"] += 1
            continue
        reference_status["ordinary"] += 1
        beta = int(row["beta"])
        pairs.append(dict(
            row,
            shallow=shallow,
            deep=deep,
            original_beta=beta,
            fixed_margin=int(row["threshold"]) - beta,
        ))

    def rows_for(features):
        table = group_table(pairs, features, quantile)
        return [
            dict(group=key, **stats, supported=stats["samples"] >= minimum)
            for key, stats in table.items()
        ]

    return {
        "depth_bands": ["5-6", "7-8", "9+"],
        "late_move_number": LATE_MOVE_NUMBER,
        "quantile": quantile,
        "minimum_margin_samples": minimum,
        "live_outcomes": outcomes,
        "live_cutoff_confirmations": cutoff_confirmations,
        "reference_status": reference_status,
        "depth": rows_for(depth_group),
        "depth_and_position": rows_for(position_group),
        "held_out_opening_proxy": compare_by_opening(pairs, quantile, minimum),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=argparse.FileType())
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--minimum", type=int, default=64)
    args = parser.parse_args()
    if not 0 < args.quantile <= 1 or args.minimum < 1:
        parser.error("quantile must be in (0, 1] and minimum must be positive")
    result = analyze(args.trials, args.quantile, args.minimum)
    if not result["live_outcomes"]:
        parser.error("trial file has no observations")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
