#!/usr/bin/env python3
"""Compare learned move rankings with the search's own order of quiet moves
(next-eval T4; needs numpy and torch).

    python3 scripts/compare_next_eval_ordering.py SAMPLES.jsonl mlp=run/mlp-1.pt frequency=OUT_DIR/train.moves

SAMPLES comes from `quiet_study` and `quiet_records`. A sample counts when the
deeper search finished and its best move is one of the quiet moves. Tuning uses
one half of the games and the tables the other. Ranks start at 1; ties count
half. Intervals resample whole games.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from check_next_eval_records import interval
from train_next_eval_policy import MODELS, ROW, frequency

WEIGHTS = (0, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000)


def rank(scores: np.ndarray, best: int) -> float:
    return 1 + (scores > scores[best]).sum() + ((scores == scores[best]).sum() - 1) / 2


def main() -> None:
    lines = [json.loads(line) for line in open(sys.argv[1])]
    kept = [s for s in lines if s["complete"] and s["best_number"] in s["numbers"]]
    print(f"{len(lines)} samples, {sum(not s['complete'] for s in lines)} unfinished, "
          f"{sum(s['complete'] and s['best'] == s['tt'] and s['best'] is not None for s in lines)} best is the TT move, "
          f"{len(kept)} best is a quiet move")
    tokens = torch.tensor([s["tokens"] for s in kept])
    game = np.array([s["line"] for s in kept])
    ranks = {"search": np.array([rank(np.array(s["keys"]), s["numbers"].index(s["best_number"])) for s in kept])}
    logs = {}
    for argument in sys.argv[2:]:
        name, path = argument.split("=")
        if name == "frequency":
            out = frequency(np.fromfile(path, ROW)).log().expand(len(kept), -1).numpy()
        else:
            model = MODELS[name]()
            model.load_state_dict(torch.load(path, weights_only=True))
            with torch.no_grad():
                out = torch.cat([model(tokens[i:i + 1024]) for i in range(0, len(tokens), 1024)]).double().numpy()
        logs[name] = [o[s["numbers"]] - o[s["numbers"]].max() for o, s in zip(out, kept)]
        ranks[name] = np.array([rank(p, s["numbers"].index(s["best_number"])) for p, s in zip(logs[name], kept)])
    tune = game % 2 == 0
    for name, log in logs.items():
        mixed = {w: np.array([rank(np.array(s["keys"]) + w * p, s["numbers"].index(s["best_number"]))
                              for p, s in zip(log, kept)]) for w in WEIGHTS}
        best = min(WEIGHTS, key=lambda w: np.log(mixed[w][tune]).mean())
        print(f"search + {best} * log p({name}): chosen on {tune.sum()} samples, "
              + " ".join(f"{w}:{np.exp(np.log(mixed[w][tune]).mean()):.2f}" for w in WEIGHTS))
        ranks[f"search + {name}"] = mixed[best]
    depth, tt = np.array([s["depth"] for s in kept]), np.array([s["tt"] is not None for s in kept])
    cut, hand = np.array([s["cut_node"] for s in kept]), tokens[:, 81:].sum(1).numpy()
    rng = np.random.default_rng(1)
    for name, group in (("all", depth > 0), ("depth 3-6", depth <= 6), ("depth 7-10", depth > 6), ("TT move", tt),
                        ("no TT move", ~tt), ("expected cut", cut), ("not expected cut", ~cut),
                        ("up to 5 in hand", hand <= 5), ("10+ in hand", hand >= 10)):
        m = group & ~tune
        print(f"\n{name}: {m.sum()} samples, {np.mean([len(s['numbers']) for s, x in zip(kept, m) if x]):.0f} quiet moves")
        print("| order | geometric mean rank | top 1 | top 3 | top 8 | top 3 minus search (95%) |\n|---|---:|---:|---:|---:|---:|")
        for order, r in ranks.items():
            r, base = r[m], ranks["search"][m]
            d = (r < 4).astype(float) - (base < 4)
            a, b = interval(d, game[m], rng)
            print(f"| {order} | {np.exp(np.log(r).mean()):.2f} | {(r < 2).mean():.3f} | {(r < 4).mean():.3f} "
                  f"| {(r < 9).mean():.3f} | {d.mean():+.3f} ({a:+.3f} to {b:+.3f}) |")


if __name__ == "__main__":
    main()
