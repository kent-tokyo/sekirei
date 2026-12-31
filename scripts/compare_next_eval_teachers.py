#!/usr/bin/env python3
"""Tables for the models trained by `train_next_eval_teacher.py`.

    python3 scripts/compare_next_eval_teachers.py OUT_DIR RUN_DIR [PREFIX]

Reads PREFIX{model}-{seed}.json and .npy from RUN_DIR and compares the models
on the unseen validation positions of OUT_DIR. Differences are averaged over
the seeds; their 95% intervals resample whole games, not seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from check_next_eval_records import interval, load, outcome

MODELS = ["mlp", "nnue", "transformer"]


def groups(rec: np.ndarray) -> list[tuple[str, np.ndarray]]:
    tokens, ply = rec["tokens"], rec["ply"]
    hand = tokens[:, 81:].sum(1)
    rank = np.arange(81) % 9
    # Own king in ranks 1-3 or the opponent's in ranks 7-9, from the mover's seat.
    entering = ((tokens[:, :81] == 8) & (rank < 3)).any(1) | ((tokens[:, :81] == 22) & (rank > 5)).any(1)
    return [("all", ply >= 0), ("ply 0-39", ply < 40), ("ply 40-79", (ply >= 40) & (ply < 80)),
            ("ply 80+", ply >= 80), ("10+ pieces in hand", hand >= 10), ("a king entering", entering)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("prefix", nargs="?", default="")
    args = parser.parse_args()
    rec = load(args.directory / "validation.bin")
    rec = rec[rec["flags"] == 0]
    y, rng = outcome(rec), np.random.default_rng(1)
    brier, scale = {}, 0
    print("| model | seed | result Brier | result log loss | error to teacher | training target Brier | training s | us per position |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for model in MODELS:
        for path in sorted(args.runs.glob(f"{args.prefix}{model}-[0-9].json")):
            r = json.loads(path.read_text())
            p = np.load(path.with_suffix(".npy"))
            brier.setdefault(model, []).append((p - y) ** 2)
            scale = r["teacher_scale"]
            print(f"| {model} | {r['seed']} | {r['result_brier']:.4f} | {r['result_log_loss']:.4f} | {r['teacher_rmse']:.4f} "
                  f"| {r['training_target_brier']:.4f} | {r['train_seconds']:.0f} | {r['inference_us']} |")
    mean = {m: np.mean(b, 0) for m, b in brier.items()}
    mean[f"search score / {scale}"] = (1 / (1 + np.exp(-rec["score"].astype(float) / scale)) - y) ** 2
    print("\n| positions | n | " + " | ".join(mean) + " |\n|---|---:|" + "---:|" * len(mean))
    for name, m in groups(rec):
        print(f"| {name} | {m.sum()} | " + " | ".join(f"{b[m].mean():.4f}" for b in mean.values()) + " |")
    print("\n| transformer minus | positions | Brier (95%) |\n|---|---|---:|")
    for other in mean:
        if other != "transformer":
            for name, m in groups(rec):
                d = (mean["transformer"] - mean[other])[m]
                a, b = interval(d, rec["game"][m], rng)
                print(f"| {other} | {name} | {d.mean():+.4f} ({a:+.4f} to {b:+.4f}) |")


if __name__ == "__main__":
    main()
