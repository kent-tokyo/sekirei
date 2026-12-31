#!/usr/bin/env python3
"""Fit and validate an integer HalfKP residual for geometric king-zone attacks."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

WEIGHTS = 81
HEADER = "sekirei-king-zone-v1"


def load(path):
    positions = []
    with path.open(encoding="utf-8") as source:
        for lineno, line in enumerate(source, 1):
            try:
                sfen, base, target, *tokens = line.rstrip("\n").split("\t")
                features = Counter()
                for token in tokens:
                    index, sign = map(int, token.split(":"))
                    if not 0 <= index < WEIGHTS or sign not in (-1, 1):
                        raise ValueError("invalid king-zone feature")
                    features[index] += sign
                if not sfen or not tokens:
                    raise ValueError("missing position data")
                positions.append((sfen, int(target) - int(base), dict(features)))
            except ValueError as error:
                raise ValueError(f"{path}:{lineno}: {error}") from error
    if not positions:
        raise ValueError(f"no samples in {path}")
    return positions


def fit(rows, epochs=6, seed=1):
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    weights = [0.0] * WEIGHTS
    for epoch in range(epochs):
        rng.shuffle(indices)
        step = 0.15 / math.sqrt(epoch + 1)
        for row in indices:
            _, target, features = rows[row]
            prediction = sum(weights[k] * value for k, value in features.items())
            error = max(-300, min(300, target - prediction))
            norm = 1 + sum(value * value for value in features.values())
            for index, value in features.items():
                weights[index] += step * (value * error / norm - 0.002 * weights[index])
    return [max(-128, min(128, round(weight))) for weight in weights]


def errors(rows, weights):
    baseline, adjusted = 0, 0
    for _, target, features in rows:
        predicted = sum(weights[k] * value for k, value in features.items())
        baseline += target**2
        adjusted += (target - max(-300, min(300, predicted)))**2
    return {
        "validation_positions": len(rows),
        "base_rmse_cp": math.sqrt(baseline / len(rows)),
        "adjusted_rmse_cp": math.sqrt(adjusted / len(rows)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    try:
        train, validation = load(args.train), load(args.validation)
        overlap = {row[0] for row in train} & {row[0] for row in validation}
        if overlap:
            raise ValueError(f"{len(overlap)} common positions in train and validation")
        weights = fit(train, args.epochs, args.seed)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(HEADER + "\n" + " ".join(map(str, weights)) + "\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"king-zone training: {error}\n")
    print(json.dumps({"train_positions": len(train), **errors(validation, weights)}, indent=2))


if __name__ == "__main__":
    main()
