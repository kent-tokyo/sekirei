#!/usr/bin/env python3
"""Judge finished SPSA and BSPSA proposals with the standard paired SPRT."""

import argparse
import json
import math
import sys
from pathlib import Path

import run_parallel_sprt as sprt
from sekirei_tools.artifacts import file_sha256
from spsa import FIXED_OPTIONS, engine_ranges


ROOT = Path(__file__).resolve().parents[1]
STANDARD_OPENINGS = ROOT / "docs/yardstick/sprt.sfen"
R6_CARD = ROOT / "weights/sekirei-halfkp-r6-v0.5.0.json"
ACCEPTED = "H1_accepted"
TERMINAL = frozenset((ACCEPTED, "H0_accepted", "pairs_limit_reached"))


def load_state(path, method):
    with path.open(encoding="utf-8") as file:
        state = json.load(file)
    count = state["n_iter"]
    if count <= 0 or state["done"] != count or state["iter"] != count or state["pending"]:
        raise ValueError(f"{method}: tuning is unfinished")
    if sum(state[key] for key in ("wins", "losses", "draws")) != 2 * count:
        raise ValueError(f"{method}: tuning counts do not add up")
    if state["contract"]["method"] != method:
        raise ValueError(f"{path}: expected {method} state")
    return state


def finalists(first, second, ranges, binaries):
    contracts = [state["contract"] for state in (first, second)]
    comparable = [
        {key: value for key, value in contract.items() if key not in ("method", "prior")}
        for contract in contracts
    ]
    if (comparable[0] != comparable[1]
            or first["seed"] != second["seed"] or first["n_iter"] != second["n_iter"]):
        raise ValueError("SPSA and BSPSA did not have matching tuning conditions")
    contract = contracts[0]
    if contract["evaluator"] != "nnue" or contract["fv_scale"] != 24:
        raise ValueError("expected r6 NNUE tuning at FV_SCALE=24")
    if contract["fixed_options"] != list(FIXED_OPTIONS):
        raise ValueError("tuning engine options differ from the expected fixed options")
    if any(contract[key] != value for key, value in binaries.items()):
        raise ValueError("tuning engine, match runner or r6 weights changed")

    proposals = []
    for state in (first, second):
        proposal = {}
        if set(state["theta"]) != {param["name"] for param in contract["params"]}:
            raise ValueError("tuning estimate names differ from the parameter list")
        for param in contract["params"]:
            name = param["name"]
            if name not in ranges:
                raise ValueError(f"engine has no tunable {name}")
            default, minimum, maximum = ranges[name]
            estimate = state["theta"][name]
            if (param["min"], param["max"]) != (minimum, maximum) or not math.isfinite(estimate):
                raise ValueError(f"invalid range or estimate for {name}")
            value = round(min(max(estimate, minimum), maximum))
            if value != default:
                proposal[name] = value
        proposals.append(proposal)
    return proposals


def compare(proposals, run):
    verdicts = {}
    source = {}
    for method, candidate in zip(("spsa", "bspsa"), proposals):
        if not candidate:
            verdicts[method] = "unchanged"
            continue
        key = tuple(sorted(candidate.items()))
        if key in source:
            verdicts[method] = verdicts[source[key]]
        else:
            source[key] = method
            verdicts[method] = run(method, candidate, {})
    head_to_head = None
    chosen = None
    if verdicts["spsa"] == verdicts["bspsa"] == ACCEPTED:
        if proposals[0] != proposals[1]:
            head_to_head = run("bspsa-vs-spsa", proposals[1], proposals[0])
        chosen = "bspsa" if head_to_head == ACCEPTED else "spsa"
    else:
        chosen = next((method for method, verdict in verdicts.items() if verdict == ACCEPTED), None)
    return {
        "proposals": dict(zip(("spsa", "bspsa"), proposals)),
        "against_defaults": verdicts, "head_to_head": head_to_head,
        "choice": chosen, "identical_proposals": proposals[0] == proposals[1],
    }


def run_standard(args, name, candidate, opponent):
    output = args.out_dir / name
    previous = output / "summary.json"
    argv = [
        "--engine1", str(args.engine), "--engine2", str(args.engine),
        "--match-binary", str(args.match), "--positions", str(STANDARD_OPENINGS),
        "--option-both", f"EvalFile={args.eval_file.resolve()}", "--option-both", "FV_SCALE=24",
        "--byoyomi", "200", "--pairs", "10000", "--sprt", "0,10",
        "--concurrency", str(args.concurrency), "--out-dir", str(output),
    ]
    for option in FIXED_OPTIONS:
        argv.extend(("--option-both", option))
    for number, params in ((1, candidate), (2, opponent)):
        for key, value in sorted(params.items()):
            argv.extend((f"--option{number}", f"T_{key}={value}"))

    saved = json.loads(previous.read_text(encoding="utf-8")) if previous.is_file() else None
    if saved is None or saved["conditions"].get("pair_artifacts") == "zip-records-v1":
        argv.append("--archive-pairs")
    if saved is not None:
        if saved["verdict"] in TERMINAL:
            settings = sprt.parse_args([*argv, "--resume"])
            settings.resume = False
            expected = sprt.Match(settings, sprt.load_positions(settings.positions)).conditions
            if saved["conditions"] != expected:
                raise ValueError(f"{name}: existing result has different run conditions")
            return saved["verdict"]
        argv.append("--resume")
    if sprt.main(argv) != 0:
        raise RuntimeError(f"{name}: standard SPRT did not finish")
    verdict = json.loads(previous.read_text(encoding="utf-8"))["verdict"]
    if verdict not in TERMINAL:
        raise RuntimeError(f"{name}: unexpected standard SPRT verdict {verdict!r}")
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spsa", required=True, type=Path)
    parser.add_argument("--bspsa", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--match", required=True, type=Path)
    parser.add_argument("--eval-file", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--concurrency", type=int)
    args = parser.parse_args()
    if args.concurrency is None:
        args.concurrency = sprt.default_concurrency()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    try:
        a, b = load_state(args.spsa, "spsa"), load_state(args.bspsa, "bspsa")
        hashes = {
            "engine": file_sha256(args.engine), "match": file_sha256(args.match),
            "eval_sha256": file_sha256(args.eval_file),
        }
        card = json.loads(R6_CARD.read_text(encoding="utf-8"))
        if hashes["eval_sha256"] != card["artifact"]["sha256"]:
            raise ValueError("--eval-file does not match the r6 release card")
        proposals = finalists(a, b, engine_ranges(args.engine), hashes)
        result = compare(proposals, lambda *case: run_standard(args, *case))
        report = {**result, "tuning_pairs_per_method": a["n_iter"], "tuning_seed": a["seed"]}
        args.out_dir.mkdir(parents=True, exist_ok=True)
        temporary = args.out_dir / "comparison.json.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.out_dir / "comparison.json")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
