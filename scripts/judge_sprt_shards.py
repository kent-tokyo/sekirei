#!/usr/bin/env python3
"""Apply one SPRT to the pairs that several runners played.

Each runner plays its own pairs of one test with ``run_parallel_sprt.py
--only``. This script pools their ``pairs.jsonl`` files and judges them in pair
order, the order in which a single runner would have started them, so the
verdict is the first bound crossed and cannot be picked afterwards. It refuses
shards that differ in anything but the pairs played and the host CPU.

    python3 scripts/judge_sprt_shards.py --sprt 0,10 --out verdict.json shard*/

The exit status is 0; ``verdict`` in the output is ``H1_accepted``,
``H0_accepted``, ``pairs_limit_reached``, ``aborted_errors`` or ``running``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_ab_match import elo, sprt_bounds, sprt_llr  # noqa: E402
from run_parallel_sprt import load_records, parse_sprt  # noqa: E402

# Conditions that are allowed to differ between shards of one test.
PER_SHARD = ("only", "host", "concurrency", "pairs_limit")


def read_shards(directories: list[Path]) -> list[dict]:
    """Every finished or failed pair of the shards, in pair order."""
    shared = None
    records: dict[int, dict] = {}
    for directory in directories:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        conditions = {k: v for k, v in summary["conditions"].items() if k not in PER_SHARD}
        if shared is None:
            shared = conditions
        changed = sorted(k for k in shared if shared[k] != conditions.get(k))
        if changed:
            raise ValueError(f"{directory}: differs in {', '.join(changed)}")
        for record in load_records(directory / "pairs.jsonl"):
            if record.get("error", "").startswith("cancelled"):
                continue
            if record["pair"] in records:
                raise ValueError(f"pair {record['pair']} was played twice")
            records[record["pair"]] = record
    return [records[pair] for pair in sorted(records)]


def judge(records: list[dict], sprt: tuple[float, float], pairs_limit: int,
          alpha: float = 0.05, beta: float = 0.05, max_errors: int = 3) -> dict:
    lower, upper = sprt_bounds(alpha, beta)
    counts = {"win": 0, "draw": 0, "loss": 0}
    games = {"engine1_wins": 0, "draws": 0, "engine2_wins": 0}
    errors, completed, llr, verdict = 0, 0, 0.0, "running"
    for record in records:
        if "error" in record:
            errors += 1
            if errors > max_errors:
                verdict = "aborted_errors"
                break
            continue
        completed += 1
        counts[record["outcome"]] += 1
        for key in games:
            games[key] += record[key]
        llr = sprt_llr(counts["win"], counts["loss"], counts["draw"], *sprt)
        if llr >= upper:
            verdict = "H1_accepted"
        elif llr <= lower:
            verdict = "H0_accepted"
        elif completed >= pairs_limit:
            verdict = "pairs_limit_reached"
        if verdict != "running":
            break
    game_elo, margin = elo(games["engine1_wins"], games["engine2_wins"], games["draws"])
    return {
        "verdict": verdict, "pairs_completed": completed, "pair_counts": counts,
        "game_counts": games, "game_elo": round(game_elo, 2),
        "game_elo_ci95": round(margin, 2), "errors": errors,
        "sprt": {"elo0": sprt[0], "elo1": sprt[1], "alpha": alpha, "beta": beta,
                 "llr": round(llr, 4), "lower": round(lower, 4), "upper": round(upper, 4)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("shards", type=Path, nargs="+", help="output directories of the runners")
    parser.add_argument("--sprt", type=parse_sprt, required=True, metavar="ELO0,ELO1")
    parser.add_argument("--pairs", type=int, default=10000, help="pair limit of the whole test")
    parser.add_argument("--out", type=Path, help="also write the verdict to this file")
    args = parser.parse_args(argv)
    try:
        result = judge(read_shards(args.shards), args.sprt, args.pairs)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
