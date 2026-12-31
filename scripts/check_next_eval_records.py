#!/usr/bin/env python3
"""Check the teacher records written by `tokenize_gensfen`, and that a tiny
model can learn from them (needs numpy).

    python3 scripts/check_next_eval_records.py OUT_DIR

Prints how often the side with the better score won, by score; then the loss of
a linear model on the tokens: fitted to 256 positions (it must reach almost
zero) and, separately, trained on the training file and measured on validation
positions that the training file does not contain. These are checks of the data,
not results about playing strength.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MAGIC = b"SKS95R1\n"
RECORD = np.dtype([("tokens", "u1", 95), ("side", "u1"), ("result", "i1"), ("flags", "u1"),
                   ("score", "<i2"), ("ply", "<u2"), ("best", "<u2"), ("game", "<u4"), ("key", "<u8")])
FEATURES = 81 * 28 + 14
SCORES = [0, 50, 100, 200, 300, 400, 500, 570, 620, 3000]


def load(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:8] != MAGIC or (len(data) - 8) % RECORD.itemsize:
        raise ValueError(f"{path}: not a record file")
    return np.frombuffer(data, RECORD, offset=8)


def outcome(rec: np.ndarray) -> np.ndarray:
    return (rec["result"].astype(np.float64) + 1) / 2


def losses(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Brier score and log loss."""
    q = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean((p - y) ** 2)), float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def interval(values: np.ndarray, games: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of the mean, resampling whole games."""
    _, group = np.unique(games, return_inverse=True)
    total, size = np.bincount(group, values), np.bincount(group)
    picks = rng.integers(len(size), size=(1000, len(size)))
    means = total[picks].sum(1) / size[picks].sum(1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def calibration(rec: np.ndarray, games: np.ndarray, rng: np.random.Generator) -> None:
    score, y = rec["score"].astype(np.float64), outcome(rec)
    y = np.where(score < 0, 1 - y, y)
    score = np.abs(score)
    print("| score | positions | scored by the better side | sigmoid(score / 600) |\n|---|---:|---:|---:|")
    for low, high in zip(SCORES, SCORES[1:]):
        m = (score >= low) & (score < high)
        if m.any():
            a, b = interval(y[m], games[m], rng)
            print(f"| {low}-{high - 1} | {m.sum()} | {y[m].mean():.1%} ({a:.1%} to {b:.1%}) "
                  f"| {np.mean(1 / (1 + np.exp(-score[m] / 600))):.1%} |")


class Linear:
    """A logistic model: one weight per piece and square, one per hand slot."""

    def __init__(self) -> None:
        self.w = np.zeros(FEATURES + 1)
        self.m, self.v, self.t = np.zeros_like(self.w), np.zeros_like(self.w), 0

    @staticmethod
    def rows(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        board = tokens[:, :81].astype(np.int64)
        index = np.where(board > 0, np.arange(81) * 28 + board - 1, FEATURES)
        return index, tokens[:, 81:].astype(np.float64)

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        index, hand = self.rows(tokens)
        weight = np.append(self.w[:FEATURES], 0.0)
        return 1 / (1 + np.exp(-(weight[index].sum(1) + hand @ self.w[81 * 28:FEATURES] + self.w[-1])))

    def step(self, tokens: np.ndarray, y: np.ndarray, rate: float) -> None:
        index, hand = self.rows(tokens)
        error = (self.predict(tokens) - y) / len(y)
        grad = np.bincount(index.ravel(), np.repeat(error, 81), FEATURES + 1)
        grad[81 * 28:FEATURES] = error @ hand
        grad[-1] = error.sum()
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad**2
        self.w -= rate * (self.m / (1 - 0.9**self.t)) / (np.sqrt(self.v / (1 - 0.999**self.t)) + 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    train, validation = load(args.directory / "train.bin"), load(args.directory / "validation.bin")
    unseen = validation[validation["flags"] == 0]
    if np.isin(unseen["key"], train["key"]).any():
        raise ValueError("unmarked validation positions occur in the training file")
    print(f"{len(train)} training, {len(validation)} validation, {len(unseen)} of them unseen\n")
    # Each file numbers its own games.
    games = np.concatenate([train["game"], validation["game"].astype(np.int64) + len(train)])
    calibration(np.concatenate([train, validation]), games, rng)

    few = train[rng.choice(len(train), 256, replace=False)]
    few = few[few["result"] != 0]
    model = Linear()
    for _ in range(500):
        model.step(few["tokens"], outcome(few), 0.05)
    print(f"\n{len(few)} decided positions, fitted: Brier, log loss = %.4f, %.4f" % losses(model.predict(few["tokens"]), outcome(few)))

    model, y = Linear(), outcome(train)
    for _ in range(args.epochs):
        order = rng.permutation(len(train))
        for start in range(0, len(order), 4096):
            batch = order[start:start + 4096]
            model.step(train["tokens"][batch], y[batch], 0.003)
    y = outcome(unseen)
    score = unseen["score"].astype(np.float64)
    fits = {s: losses(1 / (1 + np.exp(-train["score"] / s)), outcome(train))[1] for s in range(150, 701, 10)}
    best = min(fits, key=fits.get)
    print("\n| prediction on unseen validation positions | Brier | log loss |\n|---|---:|---:|")
    for name, p in [("constant (training mean)", np.full(len(y), outcome(train).mean())),
                    ("linear model on tokens", model.predict(unseen["tokens"])),
                    ("search score, sigmoid(score / 600)", 1 / (1 + np.exp(-score / 600))),
                    (f"search score, sigmoid(score / {best}), scale fitted on training", 1 / (1 + np.exp(-score / best)))]:
        print("| %s | %.4f | %.4f |" % (name, *losses(p, y)))


if __name__ == "__main__":
    main()
