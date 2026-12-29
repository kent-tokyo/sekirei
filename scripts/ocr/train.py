"""Train the sekirei-ocr line recognizer and export its weights.

    python train.py --fonts DIR --out model.bin [--steps 20000]
"""
import argparse
import glob
import hashlib
import json
import os
import random
import struct
import time

import numpy as np
import torch
from torch import nn

import synth

# Held out of training so that accuracy is measured on unseen typefaces.
HOLDOUT = {"ZenOldMincho-Regular.ttf", "IBMPlexSansJP-Regular.ttf", "KleeOne-Regular.ttf",
           "BIZUDPGothic-Regular.ttf"}


def block(i, o, k, p):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=p, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class Net(nn.Module):
    """Layer order and shapes must match crates/sekirei-ocr/src/model.rs."""

    def __init__(self, n):
        super().__init__()
        self.c1 = block(1, 16, 3, 1)
        self.c2 = block(16, 32, 3, 1)
        self.c3 = block(32, 64, 3, 1)
        self.c4 = block(64, 96, 3, 1)
        self.c5 = block(96, 128, (2, 1), 0)
        self.seq = nn.ModuleList(
            nn.Sequential(nn.Conv1d(128, 128, 5, padding=2 * d, dilation=d, bias=False),
                          nn.BatchNorm1d(128), nn.ReLU())
            for d in (1, 2, 4))
        self.head = nn.Conv1d(128, n, 1)

    def forward(self, x):
        x = nn.functional.max_pool2d(self.c1(x), 2)
        x = nn.functional.max_pool2d(self.c2(x), 2)
        x = nn.functional.max_pool2d(self.c3(x), (2, 1))
        x = nn.functional.max_pool2d(self.c4(x), (2, 1))
        x = self.c5(x).squeeze(2)
        for layer in self.seq:
            x = x + layer(x)
        return self.head(x)


INDEX = {c: i + 1 for i, c in enumerate(synth.CHARSET)}


class Batches(torch.utils.data.IterableDataset):
    def __init__(self, paths, batch, seed):
        self.paths, self.batch, self.seed = paths, batch, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        fonts = synth.Fonts(self.paths)
        while True:
            pool = [synth.render(rng, fonts) for _ in range(self.batch * 16)]
            pool.sort(key=lambda s: s[0].shape[1])  # similar widths share a batch
            order = list(range(16))
            rng.shuffle(order)
            for b in order:
                items = pool[b * self.batch:(b + 1) * self.batch]
                width = (max(a.shape[1] for a, _ in items) + 7) // 4 * 4
                x = np.zeros((len(items), 1, synth.HEIGHT, width), np.float32)
                for i, (a, _) in enumerate(items):
                    x[i, 0, :, :a.shape[1]] = synth.to_input(a)
                y = [INDEX[c] for _, t in items for c in t]
                yield (torch.from_numpy(x), torch.tensor(y),
                       torch.tensor([a.shape[1] // 4 for a, _ in items]),
                       torch.tensor([len(t) for _, t in items]))


def greedy(logits, length):
    ids = logits[:, :length].argmax(0).tolist()
    return "".join(synth.CHARSET[c - 1] for i, c in enumerate(ids) if c and (i == 0 or c != ids[i - 1]))


@torch.no_grad()
def evaluate(net, paths, n=1500):
    net.eval()
    rng = random.Random(12345)
    fonts = synth.Fonts(paths)
    ok = 0
    for _ in range(n):
        a, text = synth.render(rng, fonts)
        w = (a.shape[1] + 7) // 4 * 4
        x = np.zeros((1, 1, synth.HEIGHT, w), np.float32)
        x[0, 0, :, :a.shape[1]] = synth.to_input(a)
        ok += greedy(net(torch.from_numpy(x))[0], a.shape[1] // 4) == text
    net.train()
    return ok / n


def export(net, path):
    """`SOCR1`, the charset, then each convolution (batch norm folded in) as f16."""
    layers = [net.c1, net.c2, net.c3, net.c4, net.c5, *net.seq]
    out = bytearray(b"SOCR1\0")
    chars = synth.CHARSET.encode()
    out += struct.pack("<I", len(chars)) + chars

    def tensor(t):
        a = t.detach().cpu().numpy()
        out.extend(struct.pack("<I", a.ndim) + struct.pack(f"<{a.ndim}I", *a.shape))
        out.extend(a.astype("<f2").tobytes())

    for conv, bn, _ in layers:
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        tensor(conv.weight * scale.reshape([-1] + [1] * (conv.weight.dim() - 1)))
        tensor(bn.bias - bn.running_mean * scale)
    tensor(net.head.weight)
    tensor(net.head.bias)
    with open(path, "wb") as f:
        f.write(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fonts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--init", help="checkpoint to continue from")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    paths = sorted(glob.glob(os.path.join(args.fonts, "*.ttf")))
    train = [f for f in paths if os.path.basename(f) not in HOLDOUT]
    test = [f for f in paths if os.path.basename(f) in HOLDOUT]
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    net = Net(len(synth.CHARSET) + 1)
    if args.init:
        net.load_state_dict(torch.load(args.init))
    print("params", sum(q.numel() for q in net.parameters()), "fonts", len(train), "+", len(test), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=args.steps, pct_start=0.1)
    ctc = nn.CTCLoss(zero_infinity=True)
    loader = torch.utils.data.DataLoader(Batches(train, args.batch, args.seed), batch_size=None,
                                         num_workers=2, prefetch_factor=4)
    start = time.time()
    for step, (x, y, xl, yl) in enumerate(loader, 1):
        loss = ctc(net(x).permute(2, 0, 1).log_softmax(2), y, xl, yl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            torch.save(net.state_dict(), args.out + ".pt")
            export(net, args.out)
            line = f"step {step} loss {loss.item():.4f} {time.time() - start:.0f}s"
            if step % 2000 == 0 or step == args.steps:
                line += f" exact-line train-fonts {evaluate(net, train):.4f} unseen-fonts {evaluate(net, test):.4f}"
            print(line, flush=True)
        if step >= args.steps:
            break
    with open(args.out + ".json", "w") as f:
        json.dump({"seed": args.seed, "steps": args.steps, "batch": args.batch,
                   "sha256": sha(args.out), "torch": torch.__version__,
                   "train_fonts": {os.path.basename(f): sha(f) for f in train},
                   "heldout_fonts": {os.path.basename(f): sha(f) for f in test}}, f, indent=1)


if __name__ == "__main__":
    main()
