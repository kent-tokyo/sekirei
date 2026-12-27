#!/usr/bin/env python3
"""Compare quiet-move ordering on identical fixed-depth r6 searches."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from sekirei_tools.artifacts import file_sha256


R6_CARD = Path(__file__).resolve().parents[1] / "weights/sekirei-halfkp-r6-v0.5.0.json"
PROFILE_SCHEMA = "sekirei.search-tree-profile.v1"


def profile(args, model=None, observe=False):
    env = dict(os.environ, CP_HASH=str(args.hash_mb))
    for key in ("CP_QUIET_ORDER", "CP_QUIET_ROOT_ORDER"):
        env.pop(key, None)
    if model is not None:
        env["CP_QUIET_ORDER"] = str(model.resolve())
    if observe:
        env["CP_QUIET_ROOT_ORDER"] = "1"
    output = subprocess.check_output(
        [args.profiler.resolve(), args.eval_file, args.positions, str(args.count), str(args.depth), "24", "--json"],
        text=True, env=env,
    )
    result = json.loads(output)
    if (result["schema"] != PROFILE_SCHEMA or result["evaluator"] != "nnue"
            or result["depth"] != args.depth or not 0 < result["positions"] <= args.count
            or result["nodes"] <= 0 or result["elapsed_ns"] <= 0):
        raise ValueError("unexpected fixed-depth profile")
    if not observe and result["quiet_root_order"] != [0, 0, 0]:
        raise ValueError("speed run included quiet-order observation")
    return result


def search_result(profile):
    return {key: value for key, value in profile.items() if key not in ("elapsed_ns", "quiet_root_order")}


def summarize(runs):
    first = runs[0]
    if any(search_result(run) != search_result(first) for run in runs[1:]):
        raise ValueError("repeated fixed-depth searches produced different results")
    cutoffs = first["cutoffs"]
    first_move_cuts = sum(row[0] for row in first["cut_histogram"])
    return {
        "nodes_per_run": first["nodes"],
        "nodes_per_second": 1e9 * sum(run["nodes"] for run in runs) / sum(run["elapsed_ns"] for run in runs),
        "first_move_cutoffs": first_move_cuts,
        "cutoffs": cutoffs,
        "first_move_cutoff_fraction": first_move_cuts / cutoffs if cutoffs else None,
        "elapsed_ns": [run["elapsed_ns"] for run in runs],
    }


def compare(args):
    artifacts = {key: file_sha256(getattr(args, key)) for key in ("profiler", "eval_file", "positions", "model")}
    if artifacts["eval_file"] != json.loads(R6_CARD.read_text())["artifact"]["sha256"]:
        raise ValueError("EvalFile differs from the published r6 NNUE")

    baseline = [profile(args)]
    learned = [profile(args, args.model), profile(args, args.model)]
    baseline.append(profile(args))
    observed = profile(args, args.model, observe=True)

    if baseline[0]["positions"] != learned[0]["positions"]:
        raise ValueError("candidate and baseline used different numbers of positions")
    if search_result(observed) != search_result(learned[0]):
        raise ValueError("quiet-order observation altered the search")
    if any(file_sha256(getattr(args, key)) != digest for key, digest in artifacts.items()):
        raise ValueError("an input changed during profiling")
    compared, changed, reused = observed["quiet_root_order"]
    if not 0 <= changed <= compared or reused < 0:
        raise ValueError("invalid quiet-order observation counts")
    return {
        "inputs_sha256": artifacts,
        "depth": args.depth,
        "hash_mb": args.hash_mb,
        "positions": baseline[0]["positions"],
        "baseline": summarize(baseline),
        "learned": summarize(learned),
        "quiet_root_order": {
            "compared": compared, "changed": changed, "reused": reused,
            "changed_fraction": changed / compared if compared else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profiler", "eval-file", "positions", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--hash-mb", type=int, default=64)
    args = parser.parse_args()
    if min(args.depth, args.count, args.hash_mb) < 1:
        parser.error("depth, count, and hash size must be positive")
    try:
        print(json.dumps(compare(args), indent=2))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"quiet-order profile: {error}\n")


if __name__ == "__main__":
    main()
