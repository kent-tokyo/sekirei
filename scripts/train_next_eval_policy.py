#!/usr/bin/env python3
"""Rank the legal moves of the teacher records (next-eval T4; needs numpy and
torch).

    list_legal_moves OUT_DIR/train.bin OUT_DIR/train.moves       # and validation
    python3 scripts/train_next_eval_policy.py OUT_DIR --model transformer --save run/policy-1

Models: `mlp` (one-hot tokens) and `transformer` (27 outputs per destination
square). The target is the move that the depth-8 search chose, among the legal
moves. `frequency` learns nothing about the position: it ranks the legal moves
by how often training chose them when they were legal.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from check_next_eval_records import interval, load
from train_next_eval_teacher import PIECES, Transformer, rows

MOVES = 1496
ROW = np.dtype([("best", "<u2"), ("count", "u1"), ("legal", "u1", MOVES // 8)])
TOP = (1, 3, 8)


def numbered_labels() -> np.ndarray:
    """`destination * 27 + way` of each move number, as in `policy.rs`."""
    steps = [(0, -1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (1, 1), (-1, 1), (1, -2), (-1, -2)]
    labels = []
    for to in range(81):
        file, rank = divmod(to, 9)
        for way in range(27):
            if way >= 20:
                fits = rank >= [1, 1, 2, 0, 0, 0, 0][way - 20]
            else:
                df, dr = steps[way % 10]
                reach = range(1, 2 if way % 10 >= 8 else 9)
                starts = [rank - dr * n for n in reach if 0 <= file - df * n < 9 and 0 <= rank - dr * n < 9]
                if way >= 10:
                    fits = any(rank < 3 or start < 3 for start in starts)
                else:
                    fits = bool(starts) and not (way >= 8 and rank < 2)
            if fits:
                labels.append(to * 27 + way)
    return np.array(labels)


LABELS = torch.from_numpy(numbered_labels())


class MlpPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rows = nn.EmbeddingBag(PIECES + 1, 256, mode="sum", padding_idx=PIECES)
        nn.init.normal_(self.rows.weight, std=0.05)
        self.rest = nn.Sequential(nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, MOVES))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.rest(self.rows(rows(tokens).clamp(max=PIECES)))


class TransformerPolicy(Transformer):
    def __init__(self) -> None:
        super().__init__()
        self.out = nn.Linear(64, 27)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.out(self.norm(self.encode(tokens))[:, :81]).flatten(1)[:, LABELS]


MODELS = {"mlp": MlpPolicy, "transformer": TransformerPolicy}


def legal(moves: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.unpackbits(moves["legal"], axis=1, bitorder="little").astype(bool))


def ranks(scores: torch.Tensor, moves: np.ndarray) -> np.ndarray:
    """How many legal moves come before the best one, ties counted half."""
    best = scores.gather(1, torch.from_numpy(moves["best"].astype(np.int64))[:, None])
    allowed = legal(moves)
    return ((scores > best) & allowed).sum(1).double().add(((scores == best) & allowed).sum(1).sub(1) / 2).numpy()


def frequency(moves: np.ndarray) -> torch.Tensor:
    chosen, possible = np.bincount(moves["best"], minlength=MOVES), np.zeros(MOVES)
    for i in range(0, len(moves), 20_000):
        possible += legal(moves[i:i + 20_000]).sum(0).numpy()
    return torch.from_numpy((chosen + 0.1) / (possible + 10))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", choices=[*MODELS, "frequency"], required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--examples", type=int, default=1_500_000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, help="use only this many training records (overfitting test)")
    parser.add_argument("--save", type=Path, required=True, help="output prefix")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = {}
    for arm in ("train", "validation"):
        records, moves = load(args.directory / f"{arm}.bin"), np.fromfile(args.directory / f"{arm}.moves", ROW)
        if len(records) != len(moves):
            raise ValueError(f"{arm}: {len(records)} records but {len(moves)} move lists")
        data[arm] = records, moves
    records, moves = data["train"]
    if args.limit:
        pick = rng.choice(len(records), args.limit, replace=False)
        records, moves = records[pick], moves[pick]
    unseen = data["validation"][0]["flags"] == 0
    validation, answers = (x[unseen] for x in data["validation"])

    seconds, parameters = 0.0, MOVES
    if args.model == "frequency":
        table = frequency(moves)
        score = lambda tokens: table.expand(len(tokens), -1)
    else:
        model = MODELS[args.model]()
        parameters = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.Adam(model.parameters(), lr=args.rate)
        steps, start, order = math.ceil(args.examples / args.batch), time.time(), np.empty(0, np.int64)
        for step in range(steps):
            while len(order) < args.batch:
                order = np.concatenate([order, rng.permutation(len(records))])
            pick, order = order[:args.batch], order[args.batch:]
            optimizer.param_groups[0]["lr"] = args.rate * (0.02 + 0.49 * (1 + math.cos(math.pi * step / steps)))
            logits = model(torch.from_numpy(records["tokens"][pick].astype(np.int64)))
            loss = nn.functional.cross_entropy(logits.masked_fill(~legal(moves[pick]), -1e9),
                                               torch.from_numpy(moves["best"][pick].astype(np.int64)))
            optimizer.zero_grad()
            loss.backward()
            if not torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
                raise FloatingPointError(f"gradient is not finite at step {step}")
            optimizer.step()
            if step % 50 == 0:
                print(f"step {step} loss {loss.item():.4f} {time.time() - start:.0f}s", flush=True)
        seconds = time.time() - start
        score = model

    def rank_all(rec: np.ndarray, mov: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return np.concatenate([ranks(score(torch.from_numpy(rec["tokens"][i:i + 2048].astype(np.int64))), mov[i:i + 2048])
                                   for i in range(0, len(rec), 2048)])

    found = rank_all(validation, answers)
    seen = rank_all(records[:20_000], moves[:20_000])
    report = {"model": args.model, "seed": args.seed, "examples": args.examples, "records": len(records),
              "batch": args.batch, "rate": args.rate, "parameters": parameters, "threads": torch.get_num_threads(),
              "train_seconds": round(seconds, 1), "mean_legal_moves": float(legal(answers[:50_000]).sum(1).double().mean()),
              "mean_rank": float(found.mean() + 1), "training_top1": float((seen < 1).mean())}
    for k in TOP:
        hit = (found < k).astype(np.float64)
        report[f"top{k}"] = float(hit.mean())
        report[f"top{k}_interval"] = interval(hit, validation["game"], np.random.default_rng(1))
    args.save.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.save.with_suffix(".npy"), found.astype(np.float32))
    if args.model != "frequency":
        torch.save(model.state_dict(), args.save.with_suffix(".pt"))
    args.save.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
