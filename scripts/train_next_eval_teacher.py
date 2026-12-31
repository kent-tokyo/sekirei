#!/usr/bin/env python3
"""Compare small value models on the teacher records of `tokenize_gensfen`
(next-eval T2; needs numpy and torch).

    python3 scripts/train_next_eval_teacher.py OUT_DIR --model transformer \\
        --seed 1 --examples 1500000 --save run/transformer-1

Models: `nnue` (HalfKP, 256 x 2, 32, 32, with a king-independent part), `mlp`
(one-hot tokens, no king relation) and `transformer` (95 tokens, two blocks).
All see the same positions in the same order for one seed, and learn
`mix * result + (1 - mix) * sigmoid(score / scale)`, with cross entropy. `scale` is
fitted on the training results. Everything is floating point: this compares
what the models can learn, not engine weights.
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
from torch.nn.functional import binary_cross_entropy_with_logits as cross_entropy

from check_next_eval_records import load, losses, outcome

PIECES = 28 * 81 + 14 * 19  # piece-square rows, then one row per hand slot and count
NO_ROW = PIECES + 81 * PIECES
KING = 8  # own king; the opponent's is 22


def rotate(tokens: torch.Tensor) -> torch.Tensor:
    """The same position seen by the opponent."""
    board = tokens[:, :81].flip(1)
    board = torch.where(board == 0, 0, torch.where(board <= 14, board + 14, board - 14))
    return torch.cat([board, tokens[:, 88:], tokens[:, 81:88]], 1)


def rows(tokens: torch.Tensor) -> torch.Tensor:
    """One row per occupied square and per non-empty hand slot, else NO_ROW."""
    board = tokens[:, :81]
    piece = torch.arange(81) * 28 + board - 1
    hand = 28 * 81 + torch.arange(14) * 19 + tokens[:, 81:]
    return torch.where(tokens > 0, torch.cat([piece, hand], 1), NO_ROW)


class Nnue(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rows = nn.EmbeddingBag(NO_ROW + 1, 256, mode="sum", padding_idx=NO_ROW, sparse=True)
        nn.init.uniform_(self.rows.weight, -0.05, 0.05)
        with torch.no_grad():
            self.rows.weight[PIECES:] = 0  # king-dependent part starts at zero
        self.bias = nn.Parameter(torch.full((256,), 0.25))
        self.l1, self.l2, self.out = nn.Linear(512, 32), nn.Linear(32, 32), nn.Linear(32, 1)

    def side(self, tokens: torch.Tensor) -> torch.Tensor:
        shared = rows(tokens)
        king = (tokens[:, :81] == KING).int().argmax(1, keepdim=True)
        own = torch.where(shared == NO_ROW, NO_ROW, PIECES + king * PIECES + shared)
        return self.rows(torch.cat([shared, own], 1)) + self.bias

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.side(tokens), self.side(rotate(tokens))], 1).clamp(0, 1)
        return self.out(self.l2(self.l1(x).clamp(0, 1)).clamp(0, 1)).squeeze(1)


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rows = nn.EmbeddingBag(PIECES + 1, 128, mode="sum", padding_idx=PIECES, sparse=True)
        nn.init.normal_(self.rows.weight, std=0.05)
        self.rest = nn.Sequential(nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.rest(self.rows(rows(tokens).clamp(max=PIECES))).squeeze(1)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.join = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        seen = nn.functional.scaled_dot_product_attention(q, k, v)  # no causal mask
        x = x + self.join(seen.transpose(1, 2).reshape(n, length, width))
        return x + self.ffn(self.norm2(x))


class Transformer(nn.Module):
    """Embedding 64, two pre-norm blocks, four heads, FFN 128, mean pooling."""

    def __init__(self) -> None:
        super().__init__()
        self.piece, self.square = nn.Embedding(29, 64), nn.Embedding(81, 64)
        self.hand = nn.Embedding(14 * 19, 64)  # owner, kind and count together
        for table in (self.piece, self.square, self.hand):
            nn.init.normal_(table.weight, std=0.1)
        self.blocks = nn.Sequential(Block(64, 4, 128), Block(64, 4, 128))
        self.norm, self.out = nn.LayerNorm(64), nn.Linear(64, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        board = self.piece(tokens[:, :81]) + self.square.weight
        hand = self.hand(torch.arange(14) * 19 + tokens[:, 81:])
        return self.out(self.norm(self.blocks(torch.cat([board, hand], 1))).mean(1)).squeeze(1)


MODELS = {"nnue": Nnue, "mlp": Mlp, "transformer": Transformer}


def predict(model: nn.Module, tokens: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        parts = [model(torch.from_numpy(tokens[i:i + 4096].astype(np.int64))) for i in range(0, len(tokens), 4096)]
    return torch.sigmoid(torch.cat(parts)).double().numpy()


def teacher_scale(rec: np.ndarray) -> int:
    score, y = rec["score"].astype(np.float64), outcome(rec)
    return min(range(150, 701, 10), key=lambda s: losses(1 / (1 + np.exp(-score / s)), y)[1])


def train(model, tokens, target, examples, batch, rate, rng, log=lambda *_: None) -> float:
    """Adam with a cosine schedule; returns the seconds spent."""
    # Only the rows in a batch are updated in the large tables.
    sparse = [m.weight for m in model.modules() if isinstance(m, nn.EmbeddingBag)]
    dense = [p for p in model.parameters() if all(p is not q for q in sparse)]
    optimizers = [torch.optim.Adam(dense, lr=rate)] + ([torch.optim.SparseAdam(sparse, lr=rate)] if sparse else [])
    steps, start, order = math.ceil(examples / batch), time.time(), np.empty(0, np.int64)
    for step in range(steps):
        while len(order) < batch:
            order = np.concatenate([order, rng.permutation(len(tokens))])
        pick, order = order[:batch], order[batch:]
        for group in (g for o in optimizers for g in o.param_groups):
            group["lr"] = rate * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        loss = cross_entropy(model(torch.from_numpy(tokens[pick].astype(np.int64))), target[pick])
        for optimizer in optimizers:
            optimizer.zero_grad()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(dense, 1.0)
        if not (torch.isfinite(norm) and all(torch.isfinite(p.grad.coalesce().values()).all() for p in sparse)):
            raise FloatingPointError(f"gradient is not finite at step {step}")
        for optimizer in optimizers:
            optimizer.step()
        if step % 50 == 0:
            log(step, loss.item(), time.time() - start)
    return time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--examples", type=int, default=1_500_000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--mix", type=float, default=0.5, help="weight of the game result in the target")
    parser.add_argument("--limit", type=int, help="use only this many training records (overfitting test)")
    parser.add_argument("--save", type=Path, required=True, help="output prefix")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    records, validation = load(args.directory / "train.bin"), load(args.directory / "validation.bin")
    scale = teacher_scale(records)
    rng = np.random.default_rng(args.seed)
    if args.limit:
        records = records[rng.choice(len(records), args.limit, replace=False)]
    unseen = validation[validation["flags"] == 0]
    teacher = lambda rec: 1 / (1 + np.exp(-rec["score"].astype(np.float64) / scale))
    target = args.mix * outcome(records) + (1 - args.mix) * teacher(records)
    model = MODELS[args.model]()
    seconds = train(model, records["tokens"], torch.from_numpy(target).float(), args.examples, args.batch,
                    args.rate, rng, lambda *x: print("step %d loss %.4f %.0fs" % x, flush=True))
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.save.with_suffix(".pt"))
    copy = MODELS[args.model]()
    copy.load_state_dict(torch.load(args.save.with_suffix(".pt"), weights_only=True))
    start = time.time()
    p = predict(model, unseen["tokens"])
    inference = (time.time() - start) / len(unseen)
    if not np.array_equal(predict(copy, unseen["tokens"][:4096]), p[:4096]):
        raise ValueError("the saved model predicts differently")
    np.save(args.save.with_suffix(".npy"), p)
    fitted = losses(predict(model, records["tokens"][:50_000]), target[:50_000])
    brier, log_loss = losses(p, outcome(unseen))
    report = {
        "model": args.model, "seed": args.seed, "examples": args.examples, "records": len(records),
        "batch": args.batch, "rate": args.rate, "mix": args.mix, "teacher_scale": scale,
        "parameters": sum(x.numel() for x in model.parameters()), "threads": torch.get_num_threads(),
        "train_seconds": round(seconds, 1), "inference_us": round(inference * 1e6, 1),
        "training_target_brier": fitted[0], "result_brier": brier, "result_log_loss": log_loss,
        "teacher_rmse": float(np.sqrt(np.mean((p - teacher(unseen)) ** 2))),
        "range": [float(p.min()), float(p.max())],
    }
    args.save.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
