#!/usr/bin/env python3
"""Compare complete fixed YaneuraOu gauges by resampling the same opening pairs."""

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

from run_parallel_sprt import SCHEMA, load_positions, option_identity
from sekirei_tools.artifacts import file_sha256


ROOT = Path(__file__).resolve().parents[1]
GAUGE = ROOT / "docs/yardstick/gauge.sfen"
OPPONENT = "83ed10ca6708eda4dd7984096ebdd0adebcee115f4085eb0c003d169a4e5f26c"
WDL = ("engine1_wins", "draws", "engine2_wins")
SEARCH_OPTIONS = {"T_V2_RED_SCALE", "T_V2_RED_BASE", "T_V2_RED_NONIMP", "T_V2_TTPV_R", "T_V2_CUT_R", "T_V2_STAT_R"}
MODEL_OPTIONS = {"QuietOrderFile", "KingZoneFile"}


def read_gauge(path, positions_hash, count):
    s = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    c = s["conditions"]
    if (s["schema"] != SCHEMA or s["verdict"] != "complete" or s["errors"] != 0
            or s["pairs_completed"] != count or c["pairs_limit"] != count
            or c["sprt"] is not None or c.get("only") is not None
            or c["positions_sha256"] != positions_hash or c["engine2_sha256"] != OPPONENT
            or c["byoyomi"] != 1000 or c["time"] is not None
            or c["max_moves"] != 320 or "NodesLimit=160000" not in c["options2"]):
        raise ValueError(f"{path}: expected a complete fixed YaneuraOu gauge")
    options = c["options1"]
    if not {"Threads=1", "Hash=64", "FV_SCALE=24"}.issubset(options) or not any(
        opt.startswith("EvalFile=sha256:") for opt in options
    ):
        raise ValueError(f"{path}: expected the fixed test settings and a loaded weight identity")

    text = (path / "pairs.jsonl").read_text(encoding="utf-8")
    if not text.endswith("\n"):
        raise ValueError(f"{path}: incomplete pair record")
    totals = Counter()
    scores = {}
    for line in text.splitlines():
        row = json.loads(line)
        index = row["position_index"]
        values = [row[key] for key in WDL]
        if (not 0 <= index < count or index in scores or "error" in row or row["pair"] != index
                or any(type(value) is not int or value < 0 for value in values)
                or sum(values) != 2 or row["pair_score"] != values[0] + values[1] / 2):
            raise ValueError(f"{path}: invalid or duplicate pair for opening {index}")
        totals.update(dict(zip(WDL, values)))
        scores[index] = 2 * values[0] + values[1]
    if len(scores) != count or totals != s["game_counts"]:
        raise ValueError(f"{path}: pair totals do not match the complete summary")
    return c, scores


def comparable_conditions(conditions, declared_options=()):
    shared = dict(conditions)
    shared.pop("engine1_sha256")
    shared.setdefault("only", None)
    excluded = {"EvalFile", *declared_options}
    shared["options1"] = [option for option in shared["options1"] if option.partition("=")[0] not in excluded]
    return shared


def checked_option_changes(baseline, candidate, declared=()):
    old = dict(option.split("=", 1) for option in baseline["options1"])
    new = dict(option.split("=", 1) for option in candidate["options1"])
    changes = {}
    for option in declared:
        key, _, value = option_identity(option).partition("=")
        if key in SEARCH_OPTIONS:
            valid = re.fullmatch(r"-?[0-9]+", value)
        elif key in MODEL_OPTIONS:
            valid = re.fullmatch(r"sha256:[0-9a-f]{64}", value)
        else:
            raise ValueError(f"{key}: fixed gauge options cannot be declared as candidate changes")
        if not valid or key in changes or new.get(key) != value or old.get(key) == value:
            raise ValueError(f"{key}: declaration does not match one recorded candidate change")
        changes[key] = {"baseline": old.get(key), "candidate": value}
    a, b = comparable_conditions(baseline, changes), comparable_conditions(candidate, changes)
    changed = [key for key in a.keys() | b.keys() if a.get(key) != b.get(key)]
    if changed:
        raise ValueError(f"gauge conditions differ: {', '.join(sorted(changed))}")
    return changes


def percentile_interval(samples):
    ordered = sorted(samples)
    return [ordered[math.floor((len(ordered) - 1) * q)] for q in (0.025, 0.975)]


def elo(score):
    return 400 * math.log10(score / (1 - score)) if 0 < score < 1 else None


def statistics(baseline, candidate, seed, replicates):
    matched = [(baseline[i], candidate[i]) for i in sorted(baseline)]
    count = len(matched)
    base_rate = sum(a for a, _ in matched) / (4 * count)
    new_rate = sum(b for _, b in matched) / (4 * count)
    rng = random.Random(seed)
    score_delta_samples, elo_delta_samples = [], []
    for _ in range(replicates):
        a = b = 0
        for old, new in rng.choices(matched, k=count):
            a += old
            b += new
        rate_a, rate_b = a / (4 * count), b / (4 * count)
        score_delta_samples.append(100 * (rate_b - rate_a))
        elo_a, elo_b = elo(rate_a), elo(rate_b)
        if elo_a is not None and elo_b is not None:
            elo_delta_samples.append(elo_b - elo_a)
    elos = (elo(base_rate), elo(new_rate))
    uncertain = replicates - len(elo_delta_samples)
    return {
        "pairs": count,
        "baseline_score_rate": base_rate,
        "candidate_score_rate": new_rate,
        "change_score_percentage_points": 100 * (new_rate - base_rate),
        "change_score_ci95": percentile_interval(score_delta_samples),
        "baseline_elo_vs_yaneuraou": elos[0],
        "candidate_elo_vs_yaneuraou": elos[1],
        "change_elo_vs_yaneuraou": elos[1] - elos[0] if None not in elos else None,
        "change_elo_ci95": None if uncertain else percentile_interval(elo_delta_samples),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
        "bootstrap_replicates_with_extreme_scores": uncertain,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="baseline gauge run directory")
    parser.add_argument("candidate", type=Path, help="later gauge run directory")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--replicates", type=int, default=20_000)
    parser.add_argument("--candidate-option", action="append", default=[], metavar="NAME=VALUE",
                        help="Declare an exact candidate search parameter or model file recorded in the gauge")
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    try:
        digest = file_sha256(GAUGE)
        count = len(load_positions(GAUGE))
        a, old = read_gauge(args.baseline, digest, count)
        b, new = read_gauge(args.candidate, digest, count)
        changes = checked_option_changes(a, b, args.candidate_option)
        print(json.dumps({
            "baseline": str(args.baseline), "candidate": str(args.candidate),
            "positions_sha256": digest, "opponent_sha256": OPPONENT,
            "candidate_option_changes": changes,
            **statistics(old, new, args.seed, args.replicates),
        }, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
