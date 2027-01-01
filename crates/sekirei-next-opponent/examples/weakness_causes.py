#!/usr/bin/env python3
"""Which pruning or reduction, loosened, stops a weak move being chosen.

    weakness_causes.py ENGINE_TUNE EVAL JUDGED.jsonl... > causes.jsonl

Each weak position of `mine_weaknesses.py` is searched three times per setting
at about 100k nodes. The row "control" changes only the node counts, and so
shows how often the move changes by chance.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from mine_weaknesses import SHORT, pool, read

SETTINGS = {
    "control": {}, "nodes x3": {},
    "no reverse futility": {"V2_RFP_DEPTH": 0}, "less null move": {"V2_NMP_EV_BASE": 1000},
    "less move count pruning": {"V2_LMP_BASE": 12},
    "less futility": {"V2_FUT_BASE": 200, "V2_FUT_NOBEST": 300},
    "less exchange pruning": {"V2_SEE_Q": 300, "V2_SEE_T": 800},
    "less history pruning": {"V2_HIST_PRUNE": 8000}, "less reduction": {"V2_RED_SCALE": 200},
    "no probcut": {"V2_PROBCUT": 0}, "less razoring": {"V2_RAZOR_BASE": 1500},
    "less qsearch futility": {"QS_FUT_MARGIN": 1000},
    # Fair controls: a changed tree that does not prune less.
    "more history pruning": {"V2_HIST_PRUNE": 1500}, "more reduction": {"V2_RED_SCALE": 520},
    "more exchange pruning": {"V2_SEE_Q": 40, "V2_SEE_T": 180},
    "more move count pruning": {"V2_LMP_BASE": 2},
}


def main() -> None:
    engine, evalfile, *files = sys.argv[1:]
    weak = [r for f in files for r in read(f) if r["weak"]]
    executor, get = pool(4, engine, evalfile)
    defaults = {"V2_RFP_DEPTH": 13, "V2_NMP_EV_BASE": 320, "V2_LMP_BASE": 4, "V2_FUT_BASE": 62,
                "V2_FUT_NOBEST": 81, "V2_SEE_Q": 58, "V2_SEE_T": 276, "V2_HIST_PRUNE": 2057,
                "V2_RED_SCALE": 438, "V2_PROBCUT": 1, "V2_RAZOR_BASE": 429, "QS_FUT_MARGIN": 200}

    def one(job):
        r, name = job
        e = get()
        for key, value in {**defaults, **SETTINGS[name]}.items():
            e.send(f"setoption name T_{key} value {value}")
        base = {"control": SHORT * 11 // 10, "nodes x3": SHORT * 3}.get(name, SHORT)
        moves = [e.search(r["position"], base + base * i * 3 // 100)[0] for i in range(3)]
        return {"id": r["id"], "setting": name,
                "weak_move": sum(m == r["short_move"] for m in moves),
                "deep_move": sum(m == r["very_deep_move"] for m in moves)}

    with executor:
        for row in executor.map(one, [(r, n) for r in weak for n in SETTINGS]):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
