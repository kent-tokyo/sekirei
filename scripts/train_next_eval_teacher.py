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

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        n, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        seen = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)  # no causal mask
        x = x + self.join(seen.transpose(1, 2).reshape(n, length, width))
        return x + self.ffn(self.norm2(x))


def distance_edges() -> torch.Tensor:
    """1 + the file and rank offset between two squares; 0 with a hand slot."""
    file, rank = torch.arange(81) // 9, torch.arange(81) % 9
    edges = torch.zeros(1, 95, 95, dtype=torch.long)
    edges[0, :81, :81] = 1 + (file[None] - file[:, None] + 8) * 17 + rank[None] - rank[:, None] + 8
    return edges


def ray_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """For each pair of squares, the kind of line (0 none, 1 file or rank,
    2 diagonal), and which squares lie strictly between them."""
    line, between = torch.zeros(81, 81, dtype=torch.long), torch.zeros(81, 81, 81)
    for a in range(81):
        for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            passed, f, r = [], a // 9 + df, a % 9 + dr
            while 0 <= f < 9 and 0 <= r < 9:
                b = f * 9 + r
                line[a, b] = 1 + (df != 0 and dr != 0)
                between[a, b, passed] = 1
                passed.append(b)
                f, r = f + df, r + dr
    return line, between


LINE, BETWEEN = ray_tables()
UP = (torch.arange(81)[:, None] // 9 == torch.arange(81)[None] // 9) & (torch.arange(81)[:, None] > torch.arange(81)[None])


def ray_edges(tokens: torch.Tensor) -> torch.Tensor:
    """Which slider reaches which square, stopping at the first piece: 1-3 own
    rook, bishop, lance (promoted ones too), 4-6 the opponent's; 7-12 the same
    seen from the reached square; 0 otherwise."""
    board = tokens[:, :81]
    clear = ((board > 0).float() @ BETWEEN.view(-1, 81).T).view(-1, 81, 81) == 0
    edges = torch.zeros(len(tokens), 95, 95, dtype=torch.long)
    reach = edges[:, :81, :81]
    for owner, up in ((0, UP), (1, UP.T)):
        for kind, codes, line in ((1, (7, 14), LINE == 1), (2, (6, 13), LINE == 2), (3, (2,), up)):
            slider = torch.isin(board, torch.tensor(codes) + 14 * owner)
            reach[slider[:, :, None] & clear & line] = kind + 3 * owner
    back = reach.transpose(1, 2).clone()
    reach[(reach == 0) & (back > 0)] = back[(reach == 0) & (back > 0)] + 6
    return edges


def king_edges(tokens: torch.Tensor) -> torch.Tensor:
    """Squares one or two steps from a king: 1-2 own, 3-4 the opponent's, from
    the king to the square; 5-8 back."""
    file, rank = torch.arange(81) // 9, torch.arange(81) % 9
    steps = torch.maximum((file[None] - file[:, None]).abs(), (rank[None] - rank[:, None]).abs())
    ring = torch.where(steps <= 2, steps, 0)
    edges = torch.zeros(len(tokens), 95, 95, dtype=torch.long)
    each = torch.arange(len(tokens))
    for owner in (1, 0):  # the own king wins where the rings of both kings meet
        king = (tokens[:, :81] == KING + 14 * owner).int().argmax(1)
        near = torch.where(ring[king] > 0, ring[king] + 2 * owner, 0)
        edges[each, king, :81] = near
        edges[each, :81, king] = torch.where(near > 0, near + 4, edges[each, :81, king])
    return edges


def drop_edges(tokens: torch.Tensor) -> torch.Tensor:
    """Hand slots and the empty squares they can be dropped on: 1 own, 2 the
    opponent's, 3-4 back. Two pawns on a file and dead squares are excluded;
    check and mate by a pawn drop are not looked at."""
    board, rank = tokens[:, :81], torch.arange(81) % 9
    edges = torch.zeros(len(tokens), 95, 95, dtype=torch.long)
    for owner in (0, 1):
        depth = rank if owner == 0 else 8 - rank
        pawns = (board == 1 + 14 * owner).view(-1, 9, 9).any(2).repeat_interleave(9, 1)
        for slot in range(7):
            legal = (board == 0) & (depth >= {0: 1, 1: 1, 2: 2}.get(slot, 0))
            legal &= tokens[:, 81 + 7 * owner + slot, None] > 0
            if slot == 0:
                legal &= ~pawns
            edges[:, 81 + 7 * owner + slot, :81] = legal * (1 + owner)
            edges[:, :81, 81 + 7 * owner + slot] = legal * (3 + owner)
    return edges


# Name: function of the tokens and number of edge kinds.
BIASES = {"distance": (lambda _: DISTANCE, 290), "rays": (ray_edges, 13), "king": (king_edges, 9), "drops": (drop_edges, 5)}
DISTANCE = distance_edges()


class Transformer(nn.Module):
    """Embedding 64, two pre-norm blocks, four heads, FFN 128, mean pooling. Each
    name in `biases` adds a learned number per head to the attention of the
    pairs it marks, starting at zero."""

    def __init__(self, biases: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.biases = nn.ModuleDict({name: nn.Embedding(BIASES[name][1], 4) for name in biases})
        for table in self.biases.values():
            nn.init.zeros_(table.weight)
        self.piece, self.square = nn.Embedding(29, 64), nn.Embedding(81, 64)
        self.hand = nn.Embedding(14 * 19, 64)  # owner, kind and count together
        for table in (self.piece, self.square, self.hand):
            nn.init.normal_(table.weight, std=0.1)
        self.blocks = nn.ModuleList([Block(64, 4, 128), Block(64, 4, 128)])
        self.norm, self.out = nn.LayerNorm(64), nn.Linear(64, 1)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        board = self.piece(tokens[:, :81]) + self.square.weight
        hand = self.hand(torch.arange(14) * 19 + tokens[:, 81:])
        x, bias = torch.cat([board, hand], 1), None
        for name, table in self.biases.items():
            more = table(BIASES[name][0](tokens)).permute(0, 3, 1, 2)
            bias = more if bias is None else bias + more
        for block in self.blocks:
            x = block(x, bias)
        return x

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.out(self.norm(self.encode(tokens)).mean(1)).squeeze(1)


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
    parser.add_argument("--bias", action="append", choices=BIASES, default=[],
                        help="shogi relation added to the attention (transformer only; repeatable)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--examples", type=int, default=1_500_000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--mix", type=float, default=0.5, help="weight of the game result in the target")
    parser.add_argument("--limit", type=int, help="use only this many training records (overfitting test)")
    parser.add_argument("--save", type=Path, required=True, help="output prefix")
    args = parser.parse_args()
    if args.bias and args.model != "transformer":
        parser.error("--bias needs --model transformer")
    records, validation = load(args.directory / "train.bin"), load(args.directory / "validation.bin")
    scale = teacher_scale(records)
    rng = np.random.default_rng(args.seed)
    if args.limit:
        records = records[rng.choice(len(records), args.limit, replace=False)]
    unseen = validation[validation["flags"] == 0]
    teacher = lambda rec: 1 / (1 + np.exp(-rec["score"].astype(np.float64) / scale))
    target = args.mix * outcome(records) + (1 - args.mix) * teacher(records)
    make = (lambda: Transformer(tuple(args.bias))) if args.model == "transformer" else MODELS[args.model]
    torch.manual_seed(args.seed)
    model = make()
    seconds = train(model, records["tokens"], torch.from_numpy(target).float(), args.examples, args.batch,
                    args.rate, rng, lambda *x: print("step %d loss %.4f %.0fs" % x, flush=True))
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.save.with_suffix(".pt"))
    copy = make()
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
        "model": args.model, "bias": args.bias, "seed": args.seed, "examples": args.examples, "records": len(records),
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
