#!/usr/bin/env python3
"""Overturn rates of SEARCH_V2's pruning decisions, from `prune_study`.

analyze_prune_study.py FILE.jsonl [...]   (files are pooled)

A decision is overturned when the deeper search contradicts its claim. Rates are
reported per kind and per condition, with a 95% interval from resampling roots.
"""

import json
import random
import sys
from collections import defaultdict

CORR = "corr_only"


def conditions(r):
    """Conditions that a fix could test at the moment of the decision."""
    raw, se = r["raw"], r["se"]
    have = raw > -(10**9) and se > -(10**9)
    ge, thr = r["ge"], r["threshold"]
    out = {}
    if have:
        # Correction history alone moved the evaluation across the bound the
        # decision depended on.
        if r["kind"] in ("nmp", "probcut", "probcut2", "qs_standpat"):
            out[CORR] = raw < r["beta"] <= se
        else:
            out[CORR] = se <= r["alpha"] < raw
        out["corr_moved_50"] = abs(se - raw) >= 50
        out["corr_up"] = se - raw >= 50
        out["corr_down"] = raw - se >= 50
    out["cut_node"] = r["cut_node"]
    out["improving"] = r["improving"]
    out["tt_hit"] = r["tt_hit"]
    out["tt_shallow"] = r["tt_hit"] and r["tt_depth"] < r["depth"] - 3
    out["depth>=4"] = r["depth"] >= 4
    out["depth<=2"] = r["depth"] <= 2
    out["check"] = r["check"]
    out["in_check"] = r["in_check"]
    out["drop"] = r["drop"]
    out["promote"] = r["promote"]
    if r["kind"] == "lmr":
        out["reduction>=3"] = r["reduction"] >= 3
    return out


def overturned(r, extra):
    score = r["scores"][extra]
    if score is None:
        return None
    return score < r["threshold"] if r["ge"] else score >= r["threshold"]


def rate(rows):
    return sum(x for _, x in rows) / len(rows) if rows else float("nan")


def diff_ci(inside, outside, reps=1000):
    """95% interval of rate(inside) - rate(outside), resampling roots."""
    by_root = defaultdict(lambda: [0, 0, 0, 0])
    for root, x in inside:
        by_root[root][0] += x
        by_root[root][1] += 1
    for root, x in outside:
        by_root[root][2] += x
        by_root[root][3] += 1
    groups = list(by_root.values())
    rng = random.Random(1)
    out = []
    for _ in range(reps):
        s = [0, 0, 0, 0]
        for g in rng.choices(groups, k=len(groups)):
            for i in range(4):
                s[i] += g[i]
        if s[1] and s[3]:
            out.append(s[0] / s[1] - s[2] / s[3])
    out.sort()
    return (out[int(0.025 * len(out))], out[int(0.975 * len(out))]) if out else (0, 0)


def main(paths):
    records = []
    for i, p in enumerate(paths):
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                r["root"] = f"{i}:{r['root']}"
                records.append(r)
    kinds = sorted({r["kind"] for r in records})
    for extra, label in ((0, "+0"), (1, "+2"), (2, "+4")):
        print(f"\n== verification {label} plies: overturn rate by kind ==")
        for k in kinds:
            rows = [(r["root"], overturned(r, extra)) for r in records if r["kind"] == k]
            done = [(a, b) for a, b in rows if b is not None]
            print(f"{k:12} {sum(b for _, b in done):5}/{len(done):5} = {rate(done):6.1%}"
                  f"  (unknown {len(rows) - len(done)})")
    print("\n== conditions (+4 plies): rate inside vs outside, 95% CI of difference, share ==")
    for k in kinds:
        rs = [r for r in records if r["kind"] == k]
        names = sorted({n for r in rs for n in conditions(r)})
        for n in names:
            inside, outside = [], []
            for r in rs:
                x = overturned(r, 2)
                c = conditions(r).get(n)
                if x is None or c is None:
                    continue
                (inside if c else outside).append((r["root"], x))
            if len(inside) < 20 or len(outside) < 20:
                continue
            a, b = rate(inside), rate(outside)
            share = len(inside) / (len(inside) + len(outside))
            lo, hi = diff_ci(inside, outside, reps=400)
            flag = " <== gate" if b >= 0 and a >= 3 * b and lo > 0 and share >= 0.03 else ""
            print(f"{k:12} {n:14} {a:6.1%} vs {b:6.1%}  [{lo:+.1%}, {hi:+.1%}]"
                  f"  share {share:5.1%}  n={len(inside)}{flag}")


if __name__ == "__main__":
    main(sys.argv[1:])
