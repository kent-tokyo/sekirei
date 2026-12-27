#!/usr/bin/env python3
"""Fit a linear quiet-move prior from quiet_order_samples rows."""

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

WEIGHTS = 61
HEADER = "sekirei-quiet-order-v1"


@dataclass
class Position:
    key: str
    label: int
    rows: list[tuple[int, tuple[int, int, int]]]


def load(path):
    positions = []
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            try:
                key, label, *moves = line.rstrip("\n").split("\t")
                rows = []
                for move in moves:
                    base, piece, own, other = map(int, move.split(","))
                    if not (0 <= piece < 21 <= own < 41 <= other < WEIGHTS):
                        raise ValueError("feature index outside its band")
                    rows.append((base, (piece, own, other)))
                label = int(label)
                if not (key and len(rows) >= 2 and 0 <= label < len(rows)):
                    raise ValueError("invalid position or label")
            except ValueError as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
            positions.append(Position(key, label, rows))
    if not positions:
        raise ValueError(f"no quiet-move positions in {path}")
    return positions


def fit(positions, epochs, rate, scale, seed):
    model = [0.0] * WEIGHTS
    rng = random.Random(seed)
    order = list(range(len(positions)))
    for epoch in range(epochs):
        rng.shuffle(order)
        step = rate / math.sqrt(1 + epoch)
        for index in order:
            position = positions[index]
            logits = [base / scale + sum(model[k] for k in features)
                      for base, features in position.rows]
            maximum = max(logits)
            exp = [math.exp(value - maximum) for value in logits]
            total = sum(exp)
            gradient = [0.0] * WEIGHTS
            for candidate, ((_, features), value) in enumerate(zip(position.rows, exp)):
                residual = float(candidate == position.label) - value / total
                for feature in features:
                    gradient[feature] += residual
            for feature, change in enumerate(gradient):
                model[feature] += step * (change - 0.001 * model[feature])
    return [max(-32768, min(32767, round(value * scale))) for value in model]


def metrics(positions, weights):
    baseline_top3, candidate_top3, reordered = 0, 0, 0
    for position in positions:
        indices = range(len(position.rows))
        baseline = sorted(indices, key=lambda i: -position.rows[i][0])
        candidate = sorted(indices, key=lambda i: -(
            position.rows[i][0] + sum(weights[k] for k in position.rows[i][1])
        ))
        baseline_top3 += position.label in baseline[:3]
        candidate_top3 += position.label in candidate[:3]
        reordered += baseline != candidate
    return {
        "positions": len(positions),
        "baseline_quiet_top3": baseline_top3 / len(positions),
        "learned_quiet_top3": candidate_top3 / len(positions),
        "quiet_order_changed": reordered / len(positions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rate", type=float, default=0.04)
    parser.add_argument("--scale", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if (args.epochs < 1 or not 0 < args.rate <= 1 or args.scale < 1
            or args.out.resolve() in {args.train.resolve(), args.validation.resolve()}):
        parser.error("invalid training controls or output path")
    try:
        train, validation = load(args.train), load(args.validation)
        overlap = {position.key for position in train} & {position.key for position in validation}
        if overlap:
            raise ValueError(f"{len(overlap)} common positions in train and validation")
        weights = fit(train, args.epochs, args.rate, args.scale, args.seed)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(HEADER + "\n" + " ".join(map(str, weights)) + "\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"quiet-order training: {error}\n")
    print(json.dumps({"train_positions": len(train), **metrics(validation, weights)}, indent=2))


if __name__ == "__main__":
    main()
