#!/usr/bin/env python3
"""Measure the king-zone residual on the same r9 HalfKP move workload."""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
from pathlib import Path

from benchmark_positions_ingest import environment_metadata, parse_max_rss_bytes
from sekirei_tools.artifacts import file_sha256


R9_CARD = Path(__file__).resolve().parents[1] / "weights/sekirei-halfkp-r9-v0.5.9.json"
TIMINGS = ("forward_ns", "raw_forward_ns", "refresh_ns", "move_ns", "move_eval_ns")
WORKLOAD = ("positions", "moves", "seed", "fv_scale", "board_bytes", "workload_checksum", "raw_checksum")


def measure(args, model=None):
    system = platform.system()
    time_flag = {"Darwin": "-l", "Linux": "-v"}.get(system)
    if time_flag is None:
        raise ValueError(f"unsupported RSS measurement platform: {system}")
    env = dict(os.environ, LC_ALL="C")
    env.pop("CP_KING_ZONE", None)
    if model is not None:
        env["CP_KING_ZONE"] = str(model.resolve())
    command = ["/usr/bin/time", time_flag, args.binary.resolve(), args.eval_file,
               str(args.positions), str(args.seed), "24", "--json"]
    result = subprocess.run(command, env=env, check=True, text=True, capture_output=True)
    profile = json.loads(result.stdout)
    if (profile["schema"] != "sekirei.halfkp-cost.v1"
            or profile["king_zone"] is not (model is not None)
            or profile["positions"] != args.positions or profile["seed"] != args.seed
            or profile["fv_scale"] != 24 or profile["moves"] <= 0
            or any(not math.isfinite(profile[key]) or profile[key] <= 0 for key in TIMINGS)):
        raise ValueError("unexpected HalfKP benchmark result")
    profile["peak_rss_bytes"] = parse_max_rss_bytes(result.stderr, system)
    return profile


def compare(args):
    artifacts = {key: file_sha256(getattr(args, key)) for key in ("binary", "eval_file", "model")}
    if artifacts["eval_file"] != json.loads(R9_CARD.read_text())["artifact"]["sha256"]:
        raise ValueError("EvalFile differs from the published r9 NNUE")

    baseline = [measure(args)]
    residual = [measure(args, args.model), measure(args, args.model)]
    baseline.append(measure(args))
    work = {key: baseline[0][key] for key in WORKLOAD}
    if any({key: run[key] for key in WORKLOAD} != work for run in [*baseline, *residual]):
        raise ValueError("the HalfKP checksum or move workload changed across runs")
    if any(runs[0]["score_checksum"] != runs[1]["score_checksum"] for runs in (baseline, residual)):
        raise ValueError("a repeated run produced different evaluation scores")
    if any(file_sha256(getattr(args, key)) != digest for key, digest in artifacts.items()):
        raise ValueError("an input changed during profiling")

    results = {"host": environment_metadata(), "inputs_sha256": artifacts, "workload": work}
    for label, runs in (("baseline", baseline), ("king_zone", residual)):
        results[label] = {
            "median": {key: statistics.median(run[key] for run in runs)
                       for key in (*TIMINGS, "peak_rss_bytes")},
            "runs": runs,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "eval-file", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.positions <= 0 or not 0 <= args.seed < 2**64:
        parser.error("positions must be positive and the seed must fit in u64")
    try:
        print(json.dumps(compare(args), indent=2))
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"king-zone profile: {error.stderr.strip() or error}\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"king-zone profile: {error}\n")


if __name__ == "__main__":
    main()
