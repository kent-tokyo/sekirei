#!/usr/bin/env python3
"""Diff Sekirei's three-valued mate search against cshogi 1.3.3 DfPn.

cshogi 1.3.0+ reports DfPn results as MATE / NO_MATE / UNKNOWN, so a node or
depth cut-off is no longer confused with a proven absence of mate. This
script uses it as an optional development oracle (it is never linked into
Sekirei) and checks Sekirei's `solve_mate_report` the same way:

* A Sekirei `mate` must come with a line that cshogi replays as legal and that
  ends in checkmate, and cshogi must not prove `no_mate` for that position.
* A Sekirei `no_mate` must not meet a cshogi `mate`, nor a hold-out row whose
  source marks it as a mate.
* `unknown` on either side is coverage, not a failure. Its stop reason
  (node_limit / deadline / stopped / depth_limit / line_unverified) is counted.

Input is either a hold-out fixture (schema `sekirei.tsume-holdout.v1`, every
row a known mate) or a plain text file of SFEN lines with no expectation.
Exit status is 1 when any hard disagreement is found.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROBE = ROOT / "target" / "release" / "examples" / "mate_oracle_probe"
REQUIRED_CSHOGI = "1.3.3"


def load_cases(path: Path) -> list[dict]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise SystemExit("empty corpus")
    if lines[0].startswith("{"):
        header = json.loads(lines[0])
        if header.get("schema") != "sekirei.tsume-holdout.v1":
            raise SystemExit("unsupported corpus schema")
        cases = [json.loads(line) for line in lines[1:]]
        for case in cases:
            case["expect"] = "mate"
        return cases
    return [
        {"id": f"sfen-{index}", "sfen": line.strip().removeprefix("sfen "), "expect": None}
        for index, line in enumerate(lines)
    ]


def run_probe(
    probe: Path, cases: list[dict], max_ply: int, nodes: int, with_dfpn: bool = False
) -> dict[str, dict]:
    stdin = "".join(f"{c['id']}\t{c['sfen']}\t{max_ply}\t{nodes}\n" for c in cases)
    command = [str(probe)] if with_dfpn else [str(probe), "--skip-dfpn"]
    done = subprocess.run(command, input=stdin, text=True, capture_output=True)
    if done.returncode:
        raise SystemExit(done.stderr.strip() or "probe failed")
    return {row["id"]: row for row in map(json.loads, done.stdout.splitlines())}


def cshogi_verdict(cshogi, sfen: str, max_ply: int, nodes: int) -> dict:
    board = cshogi.Board(sfen)
    dfpn = cshogi.DfPn(max_ply, nodes)
    started = time.perf_counter()
    dfpn.search(board)
    elapsed = (time.perf_counter() - started) * 1000
    code = {dfpn.MATE: "mate", dfpn.NO_MATE: "no_mate"}.get(dfpn.result, "unknown")
    pv = [cshogi.move_to_usi(m) for m in dfpn.get_pv(board)] if code == "mate" else []
    return {"outcome": code, "pv": pv, "nodes": dfpn.searched_node, "ms": elapsed}


def replay_is_mate(cshogi, sfen: str, line: list[str]) -> str | None:
    """Return None when `line` is legal, all-check for the attacker and mates."""
    if not line or len(line) % 2 == 0:
        return "line must have an odd number of moves"
    board = cshogi.Board(sfen)
    for ply, usi in enumerate(line):
        move = board.move_from_usi(usi)
        if not move or not board.is_legal(move):
            return f"illegal move {usi} at ply {ply}"
        board.push(move)
        if ply % 2 == 0 and not board.is_check():
            return f"attacker move {usi} at ply {ply} is not check"
    if not board.is_game_over():
        return "line does not end in checkmate"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--max-ply", type=int, default=31)
    parser.add_argument("--nodes", type=int, default=2_000_000)
    parser.add_argument("--cshogi-nodes", type=int, default=None)
    parser.add_argument(
        "--with-dfpn",
        action="store_true",
        help="also run the slower bounded DfpnSolver in the probe (diagnostic only)",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    try:
        import cshogi  # noqa: PLC0415 - optional oracle
    except ImportError:
        raise SystemExit(f"cshogi=={REQUIRED_CSHOGI} is required: pip install cshogi=={REQUIRED_CSHOGI}")
    version = metadata.version("cshogi")
    if version != REQUIRED_CSHOGI:
        raise SystemExit(f"cshogi {version} found; the oracle is pinned to {REQUIRED_CSHOGI}")

    cases = load_cases(args.corpus)
    sekirei = run_probe(args.probe, cases, args.max_ply, args.nodes, args.with_dfpn)
    cs_nodes = args.cshogi_nodes or args.nodes
    failures: list[dict] = []
    tally: Counter = Counter()
    rows = []
    for case in cases:
        ours = sekirei[case["id"]]
        if "error" in ours:
            failures.append({"id": case["id"], "kind": "parse_error", "detail": ours["error"]})
            continue
        theirs = cshogi_verdict(cshogi, case["sfen"], args.max_ply, cs_nodes)
        tally[f"sekirei:{ours['outcome']}" + (f":{ours['stop']}" if ours["stop"] else "")] += 1
        tally[f"cshogi:{theirs['outcome']}"] += 1
        tally[f"pair:{ours['outcome']}/{theirs['outcome']}"] += 1
        problems = []
        if ours["outcome"] == "mate":
            bad = replay_is_mate(cshogi, case["sfen"], ours["pv"])
            if bad:
                problems.append(("sekirei_line_invalid", bad))
            if theirs["outcome"] == "no_mate":
                problems.append(("false_mate", "cshogi proved no_mate"))
        if ours["outcome"] == "no_mate":
            if theirs["outcome"] == "mate":
                problems.append(("false_no_mate", f"cshogi mate {' '.join(theirs['pv'])}"))
            if case.get("expect") == "mate":
                problems.append(("false_no_mate", "hold-out row is a known mate"))
        if theirs["outcome"] == "mate":
            bad = replay_is_mate(cshogi, case["sfen"], theirs["pv"])
            if bad:
                tally["cshogi_pv_invalid"] += 1
        if ours["outcome"] != "mate" and (theirs["outcome"] == "mate" or case.get("expect") == "mate"):
            tally["coverage_gap"] += 1
        for kind, detail in problems:
            failures.append({"id": case["id"], "sfen": case["sfen"], "kind": kind, "detail": detail})
        rows.append({"id": case["id"], "stratum": case.get("stratum"), "sekirei": ours, "cshogi": theirs})

    summary = {
        "corpus": str(args.corpus),
        "cases": len(cases),
        "max_ply": args.max_ply,
        "nodes": args.nodes,
        "cshogi_nodes": cs_nodes,
        "cshogi": version,
        "tally": dict(sorted(tally.items())),
        "failures": failures,
    }
    if args.report:
        with args.report.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(summary) + "\n")
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    json.dump({k: v for k, v in summary.items() if k != "failures"}, sys.stdout, indent=2)
    print()
    for failure in failures[:50]:
        print(json.dumps(failure, ensure_ascii=False))
    print(f"hard disagreements: {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
