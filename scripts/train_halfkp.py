#!/usr/bin/env python3
"""Train a HalfKP 256x2-32-32 network for Sekirei and write it as nn.bin.

PyTorch implementation of the in-house trainer. Training data: records written
by `halfkp_pack pack` (158 bytes each), `pack-compact` (82 bytes each), or
`pack-bitpacked` (59 bytes each). Both compact formats have an 8-byte
file header. All formats use the engine's HalfKP feature mapping.
The exported file is read by Sekirei's `EvalFile` with
`FV_SCALE` equal to --fv-scale.

usage:
  python3 scripts/train_halfkp.py --data train.bin [more.bin ...] --out net.bin
      [--val-data validation.bin ...] [--epochs 1] [--batch 8192] [--lr 5e-4]
      [--lam 1.0] [--scale 600] [--fv-scale 24] [--device mps|cpu]
      [--init prev.pt | --init-bin prev.bin] [--save state.pt] [--fact] [--max-train N] [--half 256|512]

Target: lam * sigmoid(score / scale) + (1 - lam) * (result + 1) / 2, loss the
squared difference to sigmoid(prediction / scale), prediction in centipawns
from the side to move's view. The float model is kept inside the ranges the
integer file can represent (see `clamp_`), so export is a rounding step
(round to nearest).

--val-data takes validation files prepared separately, normally the
validation side of `split_gensfen_by_game.py`. Without it a random fraction
(--val) of positions is held out, which lets adjacent positions of one game
fall on both sides and makes the validation loss look better than it is.

--init-bin reconstructs trainable parameters from a compatible quantized network
with an explicitly supplied --fv-scale. This starts a fresh optimizer; it does
not recover the original float state or resume its optimizer. Parameter values
must survive trainer clamps and integer re-export unchanged. It cannot be
combined with --init or an existing --ckpt resume file.

--half 512 writes HalfKP 512x2-32-32, which only an engine built with
`--features halfkp_l1_512` reads (each build rejects the other width).

--fact adds a king-independent row per piece-square that is summed with every
king's row during training and folded into them at export, so the file format
and the engine are unchanged.

Training and validation shards stay as separate read-only memory maps. Batches
copy only the records they use, and deterministic affine permutations generate
their indices without allocating an all-position shuffle. Python heap use for
input records and shuffle indices therefore scales with the batch size rather
than the total dataset size; mapped pages remain reclaimable by the OS.
Zstandard-compressed dataset shards instead decode into bounded in-memory
parts. Set --compressed-data-limit-mib to cap their combined decoded size.

Input datasets are never overwritten in place: data, validation and initial
checkpoint paths are checked against every output by canonical path and inode,
including symlinks and hardlinks. Network, float-state and resume-checkpoint
writes use a temporary sibling followed by atomic replacement. A new resume
checkpoint records the ordered checksums of the training and validation shards.

When continuing from the previous network on new self-play data, one epoch
avoids memorising the new games; several epochs lowered the training loss
while the by-game validation loss rose. The validation loss is a diagnostic,
not a substitute for a playing-strength gate.
"""
import argparse, math, os, struct, sys, time
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from split_gensfen_by_game import open_input

N_KING = 81
PIECE = 1548
N_IN = N_KING * PIECE          # 125,388
PAD = N_IN                     # padding row (all zero)
HALF, HIDDEN = 256, 32
SLOTS = 38

REC = np.dtype([("stm", "u1"), ("res", "i1"), ("score", "<i2"), ("kus", "u1"),
                ("kthem", "u1"), ("fus", "<u2", SLOTS), ("fthem", "<u2", SLOTS)])
COMPACT_MAGIC = b"SKHKP82\x01"
COMPACT_REC = np.dtype(REC.descr[:-1])
BITPACKED_MAGIC = b"SKHKP59\x01"
FEATURE_BITS = 11
PACKED_PIECE_BYTES = (SLOTS * FEATURE_BITS + 7) // 8
PACKED_FINAL_BITS = SLOTS * FEATURE_BITS - 8 * (PACKED_PIECE_BYTES - 1)
BITPACKED_REC = np.dtype([*REC.descr[:-2], ("bits", "u1", PACKED_PIECE_BYTES)])
PACKED_OFFSETS, PACKED_SHIFTS = np.divmod(np.arange(SLOTS, dtype=np.uint32) * FEATURE_BITS, 8)
COMPACT_LAYOUTS = {COMPACT_MAGIC: COMPACT_REC, BITPACKED_MAGIC: BITPACKED_REC}
COMPRESSED_PART_BYTES = 16 * 1024**2

# nn.bin structural hashes, as in sekirei_core::halfkp.
VERSION = 0x7AF32F16
M32 = 0xFFFFFFFF


def structural_hashes(half):
    """(transformer, network, file) hashes of HalfKP {half}x2-32-32."""
    def rotate_fold(base, previous):
        return ((base + HIDDEN) & M32) ^ (previous >> 1) ^ ((previous << 31) & M32)
    transformer = (0x5D69D5B9 ^ 1) ^ (2 * half)
    input_slice = 0xEC42E90D ^ (2 * half)
    hidden1 = (0x538D24C7 + rotate_fold(0xCC03DAE4, input_slice)) & M32
    hidden2 = (0x538D24C7 + rotate_fold(0xCC03DAE4, hidden1)) & M32
    network = ((0xCC03DAE4 + 1) & M32) ^ (hidden2 >> 1) ^ ((hidden2 << 31) & M32)
    return transformer, network, transformer ^ network


TRANSFORMER_HASH, NETWORK_HASH, FILE_HASH = structural_hashes(HALF)
assert (TRANSFORMER_HASH, FILE_HASH) == (0x5D69D7B8, 0x3E5AA6EE)


def set_half(half):
    """Select the feature-transformer width (256, or 512 for the
    experimental engine build with the `halfkp_l1_512` feature)."""
    global HALF, TRANSFORMER_HASH, NETWORK_HASH, FILE_HASH
    if half not in (256, 512):
        raise ValueError("--half must be 256 or 512")
    HALF = half
    TRANSFORMER_HASH, NETWORK_HASH, FILE_HASH = structural_hashes(half)

# Integer ranges of the file format expressed in float units.
FT_MAX = 6.0                   # |w| * 127 * 38 stays inside i16
HID_MAX = 127.0 / 64.0         # i8 weights, scale 64
DATA_ORDER_VERSION = "mmap-affine-v1"


class Net(nn.Module):
    def __init__(self, fv_scale=24, fact=False):
        super().__init__()
        self.fv = fv_scale
        self.fact = fact
        self.ft = nn.Embedding(N_IN + 1, HALF, padding_idx=PAD)
        # Factorizer: a king-independent row per piece-square, added to every
        # king's row during training and folded into them at export.
        self.ftp = nn.Embedding(PIECE + 1, HALF, padding_idx=PIECE) if fact else None
        if fact:
            with torch.no_grad():
                self.ftp.weight.zero_()
        self.ft_bias = nn.Parameter(torch.full((HALF,), 0.25))
        self.l1 = nn.Linear(2 * HALF, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, HIDDEN)
        self.out = nn.Linear(HIDDEN, 1)
        with torch.no_grad():
            self.ft.weight.uniform_(-0.05, 0.05)
            self.ft.weight[PAD].zero_()
            self.out.weight.mul_(600.0)

    def rows(self, idx):
        w = self.ft(idx)
        if self.fact:
            w = w + self.ftp(torch.where(idx == PAD, PIECE, idx % PIECE))
            # Export clips the folded row to this range. Keep the training
            # value identical while retaining gradients through saturation.
            w = w + (w.clamp(-FT_MAX, FT_MAX) - w).detach()
        return w

    def forward(self, us, them):
        # Quantization-aware: every weight and activation is snapped to the
        # grid the integer engine uses (straight-through gradients), so the
        # exported file evaluates like this model.
        q = lambda t, scale: t + (torch.round(t * scale) / scale - t).detach()
        bias = q(self.ft_bias, 127)
        # A batch uses the same feature rows over and over, so quantize each
        # distinct row once and sum from that table: same values and gradients
        # as quantizing every looked-up copy, at a fraction of the cost.
        used, slot = torch.unique(torch.stack([us, them]), return_inverse=True)
        table = q(self.rows(used), 127)
        bag = lambda i: torch.nn.functional.embedding_bag(i, table, mode="sum")
        a = bag(slot[0]) + bias
        b = bag(slot[1]) + bias
        x = torch.cat([a, b], 1).clamp(0, 1)
        for layer in (self.l1, self.l2):
            w = q(layer.weight, 64)
            bb = q(layer.bias, 64 * 127)
            x = q(torch.nn.functional.linear(x, w, bb).clamp(0, 1), 127)
        w = self.out.weight
        w = w + (torch.round(w * self.fv / 127) * 127 / self.fv - w).detach()
        return torch.nn.functional.linear(x, w, self.out.bias).squeeze(1)

    def clamp_(self, fv_scale):
        with torch.no_grad():
            self.ft.weight.clamp_(-FT_MAX, FT_MAX)
            self.ft.weight[PAD].zero_()
            if self.fact:
                self.ftp.weight.clamp_(-FT_MAX, FT_MAX)
                self.ftp.weight[PIECE].zero_()
            self.l1.weight.clamp_(-HID_MAX, HID_MAX)
            self.l2.weight.clamp_(-HID_MAX, HID_MAX)
            out_max = 127.0 * 127.0 / fv_scale
            self.out.weight.clamp_(-out_max, out_max)


def indices(rec):
    kus = rec["kus"].astype(np.int64)[:, None] * PIECE
    kth = rec["kthem"].astype(np.int64)[:, None] * PIECE
    fus = rec["fus"].astype(np.int64)
    fth = rec["fthem"].astype(np.int64)
    us = np.where(fus >= PIECE, PAD, kus + fus)
    them = np.where(fth >= PIECE, PAD, kth + fth)
    return us, them


HAND_FEATURES = 90             # king-relative indices below this are hand pieces


def opposite_piece_indices():
    """Map a piece feature to the opposing view using halfkp.rs's file numbering."""
    opposite = np.full(PIECE + 1, -1, dtype=np.int16)
    opposite[PIECE] = PIECE
    # Hand count is unchanged, but friend and enemy ranges are exchanged.
    for friend, enemy in [(1, 20), (39, 44), (49, 54), (59, 64),
                          (69, 74), (79, 82), (85, 88)]:
        count = np.arange(enemy - friend - 1)
        opposite[friend + count] = enemy + count
        opposite[enemy + count] = friend + count
    group, square = np.divmod(np.arange(PIECE - HAND_FEATURES), 81)
    opposite[HAND_FEATURES:PIECE] = HAND_FEATURES + (group ^ 1) * 81 + (80 - square)
    return opposite


OPPOSITE_PIECE = opposite_piece_indices()


def _mirror_square(sq):
    """Left-right mirror of a square index (file * 9 + rank), either perspective."""
    return (8 - sq // 9) * 9 + sq % 9


def mirror_records(rec, flags):
    """A copy of `rec` with the flagged positions mirrored left to right.

    Shogi's rules are left-right symmetric, so score and result are unchanged.
    Both kings and every board feature move to the mirrored file; hand features
    and padding stay.
    """
    out = np.array(rec)
    rows = np.flatnonzero(flags)
    for king, pieces in (("kus", "fus"), ("kthem", "fthem")):
        out[king][rows] = _mirror_square(out[king][rows].astype(np.int64))
        f = out[pieces][rows].astype(np.int64)
        block, sq = np.divmod(f - HAND_FEATURES, 81)
        mirrored = HAND_FEATURES + block * 81 + _mirror_square(sq)
        out[pieces][rows] = np.where((f >= HAND_FEATURES) & (f < PIECE), mirrored, f)
    return out


def unpack_features(packed):
    if np.any(packed[:, -1] >> PACKED_FINAL_BITS):
        raise ValueError("nonzero padding bits in bitpacked dataset")
    data = packed.astype(np.uint32)
    words = (data[:, PACKED_OFFSETS] | (data[:, PACKED_OFFSETS + 1] << 8)
             | (data[:, PACKED_OFFSETS + 2] << 16))
    return ((words >> PACKED_SHIFTS) & ((1 << FEATURE_BITS) - 1)).astype("<u2")


def dataset_layout(prefix, path):
    layout = COMPACT_LAYOUTS.get(prefix, REC)
    if layout == REC and prefix.startswith((COMPACT_MAGIC[:-1], BITPACKED_MAGIC[:-1])):
        raise ValueError(f"invalid or unsupported compact dataset header: {path}")
    return layout, 0 if layout == REC else len(prefix)


def load_compressed_parts(path, max_bytes, track_contents):
    if max_bytes is None:
        raise ValueError("compressed datasets require --compressed-data-limit-mib")
    parts = []
    used = 0
    digest = hashlib.sha256() if track_contents else None
    with open_input(path) as source:
        prefix = source.read(len(COMPACT_MAGIC))
        layout, offset = dataset_layout(prefix, path)
        chunk_size = layout.itemsize * (COMPRESSED_PART_BYTES // layout.itemsize)
        if digest is not None:
            digest.update(prefix[:offset])
        pending = prefix[offset:]
        while True:
            limit = min(chunk_size, max_bytes - used + 1)
            block = pending + source.read(max(0, limit - len(pending)))
            pending = b""
            if not block:
                break
            if used + len(block) > max_bytes:
                raise ValueError(f"decoded datasets exceed the memory limit at {path}")
            if len(block) % layout.itemsize:
                raise ValueError(f"dataset payload size is not a multiple of {layout.itemsize} bytes: {path}")
            parts.append(np.frombuffer(block, dtype=layout))
            used += len(block)
            if digest is not None:
                digest.update(block)
    return parts, used, digest.hexdigest() if digest is not None else None


class MappedRecords:
    """A logical array of read-only mapped or decoded record parts."""

    def __init__(self, paths, track_contents=False, compressed_limit=None):
        if not paths:
            raise ValueError("at least one dataset path is required")
        self.parts = []
        self.digests = []
        self.decoded_bytes = 0
        offsets = [0]
        for path in paths:
            path = Path(path)
            if path.suffix == ".zst":
                limit = None if compressed_limit is None else compressed_limit - self.decoded_bytes
                parts, size, digest = load_compressed_parts(path, limit, track_contents)
                self.decoded_bytes += size
                self.parts.extend(parts)
                for part in parts:
                    offsets.append(offsets[-1] + len(part))
                if track_contents:
                    self.digests.append(digest)
                continue
            with open(path, "rb") as source:
                magic = source.read(len(COMPACT_MAGIC))
                initial = os.fstat(source.fileno())
                size = initial.st_size
                layout, offset = dataset_layout(magic, path)
                count, remainder = divmod(size - offset, layout.itemsize)
                if remainder:
                    raise ValueError(
                        f"dataset payload size is not a multiple of {layout.itemsize} bytes: {path}"
                    )
                if track_contents:
                    source.seek(0)
                    digest = hashlib.sha256()
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                    current = os.fstat(source.fileno())
                    if (current.st_size, current.st_mtime_ns, current.st_ctime_ns) != (
                        size, initial.st_mtime_ns, initial.st_ctime_ns
                    ):
                        raise ValueError(f"dataset changed while computing its checksum: {path}")
                    self.digests.append(digest.hexdigest())
                if count:
                    part = np.memmap(source, dtype=layout, offset=offset, mode="r", shape=(count,))
                    self.parts.append(part)
                    offsets.append(offsets[-1] + count)
        if offsets[-1] == 0:
            raise ValueError("dataset contains no records")
        self.offsets = np.asarray(offsets, dtype=np.int64)

    def __len__(self):
        return int(self.offsets[-1])

    def take(self, indices_):
        """Copy arbitrary logical rows into one batch-sized array."""
        requested = np.asarray(indices_, dtype=np.int64)
        flat = requested.reshape(-1)
        if flat.size == 0:
            return np.empty(requested.shape, dtype=REC)
        if np.any(flat < 0) or np.any(flat >= len(self)):
            raise IndexError("record index out of range")

        result = np.empty(flat.shape, dtype=REC)
        shard_ids = np.searchsorted(self.offsets[1:], flat, side="right")
        for shard_id in np.unique(shard_ids):
            mask = shard_ids == shard_id
            local = flat[mask] - self.offsets[shard_id]
            records = self.parts[int(shard_id)][local]
            if records.dtype == REC:
                result[mask] = records
                continue
            pieces = records["fus"] if records.dtype == COMPACT_REC else unpack_features(records["bits"])
            if np.any(pieces > PIECE):
                raise ValueError("piece feature out of range in compact dataset")
            opposing = OPPOSITE_PIECE[pieces]
            if np.any(opposing < 0):
                raise ValueError("unused piece feature in compact dataset")
            for name in REC.names[:-2]:
                result[name][mask] = records[name]
            result["fus"][mask] = pieces
            result["fthem"][mask] = opposing
        return result.reshape(requested.shape)


class AffinePermutation:
    """Deterministic O(1)-state permutation of ``range(size)``."""

    def __init__(self, size, seed):
        if size <= 0:
            raise ValueError("permutation size must be positive")
        self.size = int(size)
        if self.size == 1:
            self.multiplier, self.shift = 0, 0
            return
        rng = np.random.default_rng(seed)
        multiplier = int(rng.integers(1, self.size))
        while math.gcd(multiplier, self.size) != 1:
            multiplier = (multiplier + 1) % self.size
            if multiplier == 0:
                multiplier = 1
        self.multiplier = multiplier
        self.shift = int(rng.integers(0, self.size))

    def take(self, ranks):
        ranks = np.asarray(ranks, dtype=np.int64)
        if np.any(ranks < 0) or np.any(ranks >= self.size):
            raise IndexError("permutation rank out of range")
        if self.size == 1:
            return np.zeros(ranks.shape, dtype=np.int64)
        return (ranks * self.multiplier + self.shift) % self.size


class RecordSelection:
    """A slice of one fixed permutation, used for train/validation isolation."""

    def __init__(self, source_size, start, count, seed):
        if start < 0 or count <= 0 or start + count > source_size:
            raise ValueError("invalid record selection")
        self.start = int(start)
        self.count = int(count)
        self.permutation = AffinePermutation(source_size, seed)

    def take(self, ranks):
        ranks = np.asarray(ranks, dtype=np.int64)
        if np.any(ranks < 0) or np.any(ranks >= self.count):
            raise IndexError("selection rank out of range")
        return self.permutation.take(ranks + self.start)


def batch_ranks(step, batch_size, count):
    """Return the logical ranks for one bounded-memory training batch."""
    start = step * batch_size
    stop = min(start + batch_size, count)
    if start >= count:
        return np.empty(0, dtype=np.int64)
    return np.arange(start, stop, dtype=np.int64)


def data_order_contract(seed, batch_size, train_count):
    return {
        "version": DATA_ORDER_VERSION,
        "seed": int(seed),
        "batch_size": int(batch_size),
        "train_count": int(train_count),
    }


def validate_checkpoint_order(state, expected):
    """Reject a resume that could repeat or skip rows within an epoch."""
    actual = state.get("data_order")
    if actual is None:
        if state.get("step", 0) != 0:
            raise ValueError(
                "checkpoint predates the memory-mapped data order and stops "
                "mid-epoch; resume it with the 0.3.68 trainer or start a new epoch"
            )
        return
    if actual != expected:
        raise ValueError(f"checkpoint data-order mismatch: {actual!r} != {expected!r}")


def data_input_contract(train, validation, validation_count):
    return {
        "train": train.digests,
        "validation": validation.digests if validation is not train else None,
        "validation_count": validation_count,
    }


def validate_checkpoint_inputs(state, expected):
    if "data_inputs" in state and state["data_inputs"] != expected:
        raise ValueError("checkpoint training or validation inputs changed")


def _temporary_sibling(path):
    return f"{path}.tmp-{os.getpid()}"


def _atomic_replace(path, write):
    """Write a sibling temporary file and atomically replace *path*."""
    temporary = _temporary_sibling(path)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _same_file_or_target(left, right):
    """Compare existing inodes, then canonical targets for absent outputs."""
    try:
        if os.path.samefile(left, right):
            return True
    except (FileNotFoundError, OSError):
        pass
    return os.path.realpath(os.path.abspath(left)) == os.path.realpath(os.path.abspath(right))


def validate_io_paths(inputs, outputs):
    """Reject output aliases that could overwrite an input or another output."""
    inputs = [path for path in inputs if path]
    outputs = [path for path in outputs if path]
    for output in outputs:
        for source in inputs:
            if _same_file_or_target(output, source):
                raise ValueError(f"output aliases input: {output} -> {source}")
    for index, output in enumerate(outputs):
        for other in outputs[index + 1:]:
            if _same_file_or_target(output, other):
                raise ValueError(f"outputs alias each other: {output} -> {other}")


def export(net, path, fv_scale, note):
    arch = f"Sekirei HalfKP {HALF}x2-32-32 own training ({note})".encode()
    ft_w = net.ft.weight.detach().cpu().double().numpy()[:N_IN]
    if net.fact:
        p = net.ftp.weight.detach().cpu().double().numpy()[:PIECE]
        ft_w = (ft_w.reshape(N_KING, PIECE, HALF) + p[None]).reshape(N_IN, HALF)
        # The same folded limit is applied by Net.rows() during training.
        ft_w = np.clip(ft_w, -FT_MAX, FT_MAX)
    ft_b = net.ft_bias.detach().cpu().double().numpy()
    q = lambda x, lo, hi, dtype: np.clip(np.rint(x), lo, hi).astype(dtype)
    def write(temporary):
        with open(temporary, "wb") as f:
            f.write(struct.pack("<III", VERSION, FILE_HASH, len(arch)))
            f.write(arch)
            f.write(struct.pack("<I", TRANSFORMER_HASH))
            f.write(q(ft_b * 127, -32768, 32767, "<i2").tobytes())
            f.write(q(ft_w * 127, -32768, 32767, "<i2").tobytes())
            f.write(struct.pack("<I", NETWORK_HASH))
            for layer in (net.l1, net.l2):
                w = layer.weight.detach().cpu().double().numpy()
                b = layer.bias.detach().cpu().double().numpy()
                # +32: the engine floors (sum >> 6); this makes it round to nearest.
                f.write(q(b * 64 * 127 + 32, -2**31, 2**31 - 1, "<i4").tobytes())
                f.write(q(w * 64, -127, 127, "i1").tobytes())
            w = net.out.weight.detach().cpu().double().numpy()
            b = net.out.bias.detach().cpu().double().numpy()
            f.write(q(b * fv_scale, -2**31, 2**31 - 1, "<i4").tobytes())
            f.write(q(w * fv_scale / 127, -127, 127, "i1").tobytes())
            f.flush()
            os.fsync(f.fileno())

    _atomic_replace(path, write)


def atomic_torch_save(value, path):
    _atomic_replace(path, lambda temporary: torch.save(value, temporary))


def load_init(net, st):
    """Load a saved state; a factorized state is folded for a plain model."""
    st = dict(st)
    if "ftp.weight" in st and not net.fact:
        p = st.pop("ftp.weight")[:PIECE]
        w = st["ft.weight"].clone()
        folded = w[:N_IN].view(N_KING, PIECE, HALF) + p[None]
        folded.clamp_(-FT_MAX, FT_MAX)
        w[:N_IN] = folded.view(N_IN, HALF)
        st["ft.weight"] = w
    missing, unexpected = net.load_state_dict(st, strict=False)
    if unexpected or not all(k.startswith("ftp") for k in missing):
        raise ValueError(f"incompatible state: missing {missing}, unexpected {unexpected}")


def validate_fv_scale(fv_scale):
    if type(fv_scale) is not int or not 1 <= fv_scale <= 128:
        raise ValueError("FV scale must be an integer in 1..128")


def validate_initialization(init, init_bin, checkpoint):
    if init_bin and init:
        raise ValueError("--init-bin and --init are mutually exclusive")
    if init_bin and checkpoint and os.path.exists(checkpoint):
        raise ValueError("--init-bin cannot be combined with an existing resume checkpoint")


def load_init_bin(net, path, fv_scale):
    """Warm-start from integer parameters with a fresh optimizer.

    This reconstructs quantized parameters, not the original float model or
    optimizer. Every parameter must survive the trainer's clamps and export
    quantization unchanged. Validation uses bounded chunks before modifying
    the model; the input stays read-only memory mapped.
    """
    validate_fv_scale(fv_scale)
    if net.fv != fv_scale:
        raise ValueError("network and supplied FV scale differ")
    with open(path, "rb") as stream:
        header = stream.read(12)
        if len(header) != 12:
            raise ValueError("truncated HalfKP header")
        version, file_hash, arch_len = struct.unpack("<III", header)
        if version != VERSION or file_hash != FILE_HASH:
            raise ValueError("unsupported HalfKP version or file hash")
        if arch_len > 4096:
            raise ValueError("HalfKP architecture descriptor exceeds 4096 bytes")
        expected = (12 + arch_len + 4 + HALF * 2 + N_IN * HALF * 2 + 4
                    + HIDDEN * 4 + HIDDEN * (2 * HALF)
                    + HIDDEN * 4 + HIDDEN * HIDDEN + 4 + HIDDEN)
        if os.fstat(stream.fileno()).st_size != expected:
            raise ValueError("HalfKP exact length mismatch (truncated or trailing data)")
        try:
            architecture = stream.read(arch_len).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("HalfKP architecture descriptor is not UTF-8") from error
        if struct.unpack("<I", stream.read(4))[0] != TRANSFORMER_HASH:
            raise ValueError("unsupported HalfKP feature-transformer hash")
        network_offset = 12 + arch_len + 4 + HALF * 2 + N_IN * HALF * 2
        stream.seek(network_offset)
        if struct.unpack("<I", stream.read(4))[0] != NETWORK_HASH:
            raise ValueError("unsupported HalfKP network hash")
        mapped = np.memmap(stream, dtype="u1", mode="r", shape=(expected,))
    sections = []
    offset = 12 + arch_len + 4

    def section(parameter, dtype, shape, scale, shift=0, bound=None):
        nonlocal offset
        count = math.prod(shape)
        raw = np.frombuffer(mapped, dtype=dtype, count=count, offset=offset)
        offset += count * np.dtype(dtype).itemsize
        if tuple(parameter.shape) != shape:
            raise ValueError("incompatible HalfKP parameter dimensions")
        sections.append((parameter, raw, scale, shift, bound))

    section(net.ft_bias, "<i2", (HALF,), 127)
    section(net.ft.weight[:N_IN], "<i2", (N_IN, HALF), 127, bound=FT_MAX)
    offset += 4  # checked network hash
    for layer, inputs in ((net.l1, 2 * HALF), (net.l2, HIDDEN)):
        section(layer.bias, "<i4", (HIDDEN,), 64 * 127, shift=32)
        section(layer.weight, "i1", (HIDDEN, inputs), 64, bound=HID_MAX)
    section(net.out.bias, "<i4", (1,), fv_scale)
    section(net.out.weight, "i1", (1, HIDDEN), fv_scale / 127,
            bound=127.0 * 127.0 / fv_scale)
    if offset != expected:
        raise ValueError("incompatible HalfKP parameter length")

    def chunks(parameter, raw, scale, shift, bound):
        if parameter.dtype not in (torch.float32, torch.float64):
            raise ValueError("HalfKP initialization requires float32 or float64 parameters")
        dtype = np.float32 if parameter.dtype == torch.float32 else np.float64
        for first in range(0, raw.size, 65536):
            source = raw[first:first + 65536]
            values = ((source.astype(np.float64) - shift) / scale).astype(dtype)
            if bound is not None and np.any(np.abs(values) > np.asarray(bound, dtype=dtype)):
                raise ValueError("HalfKP parameters would be changed by trainer clamp")
            encoded = np.rint(values.astype(np.float64) * scale + shift)
            if not np.array_equal(encoded, source):
                raise ValueError("HalfKP parameters are not exactly representable for export")
            yield first, values

    # First validate all sections, so malformed parameters cannot partly load.
    for entry in sections:
        for _ in chunks(*entry):
            pass
    with torch.no_grad():
        for parameter, raw, scale, shift, bound in sections:
            target = parameter.view(-1)
            for first, values in chunks(parameter, raw, scale, shift, bound):
                target[first:first + len(values)].copy_(torch.from_numpy(values))
        net.ft.weight[PAD].zero_()
        if net.fact:
            net.ftp.weight.zero_()
    return {"architecture_descriptor": architecture,
            "initialization": "quantized-bin-warm-start-fresh-optimizer",
            "fv_scale": fv_scale}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--scale", type=float, default=600.0)
    ap.add_argument("--fv-scale", type=int, default=None,
                    help="output scale (default 24; must be explicit with --init-bin)")
    ap.add_argument("--val", type=float, default=0.02, help="held-out fraction")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    initial = ap.add_mutually_exclusive_group()
    initial.add_argument("--init", help="start from a saved state (.pt)")
    initial.add_argument("--init-bin", help="warm-start quantized .bin parameters with a fresh optimizer; not float/optimizer resume")
    ap.add_argument("--save", help="write the float state here (.pt)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt", help="resumable checkpoint (model, optimizer, position in the run)")
    ap.add_argument("--fact", action="store_true", help="train with the king-independent factorizer")
    ap.add_argument("--mirror", action="store_true",
                    help="mirror a random half of the training positions left to right (validation is unchanged)")
    ap.add_argument("--val-data", nargs="+", help="separate validation files (game-split); --val is then unused")
    ap.add_argument("--max-train", type=int, default=0, help="use at most this many training positions")
    ap.add_argument("--ckpt-every", type=int, default=200, help="steps between checkpoints")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--compressed-data-limit-mib", type=int,
                    help="maximum combined decoded size of .zst training and validation inputs")
    ap.add_argument("--half", type=int, default=256, choices=(256, 512),
                    help="feature-transformer width; 512 needs an engine built with --features halfkp_l1_512")
    args = ap.parse_args()
    set_half(args.half)
    if args.init_bin and args.fv_scale is None:
        ap.error("--init-bin requires an explicitly supplied --fv-scale")
    if args.fv_scale is None:
        args.fv_scale = 24
    validate_fv_scale(args.fv_scale)
    validate_initialization(args.init, args.init_bin, args.ckpt)
    validate_io_paths(
        [*args.data, *(args.val_data or []), args.init, args.init_bin],
        [args.out, args.save, args.ckpt],
    )
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.batch <= 0:
        raise ValueError("--batch must be positive")
    if args.max_train < 0:
        raise ValueError("--max-train must not be negative")
    torch.manual_seed(args.seed)

    limit_mib = args.compressed_data_limit_mib
    if limit_mib is not None and limit_mib <= 0:
        ap.error("--compressed-data-limit-mib must be positive")
    compressed_limit = None if limit_mib is None else limit_mib * 1024**2
    track_contents = args.ckpt is not None
    train_data = MappedRecords(args.data, track_contents=track_contents, compressed_limit=compressed_limit)
    if args.val_data:
        remaining = None if compressed_limit is None else compressed_limit - train_data.decoded_bytes
        val_data = MappedRecords(args.val_data, track_contents=track_contents, compressed_limit=remaining)
        available_train = len(train_data)
        train_count = min(args.max_train or available_train, available_train)
        train_selection = RecordSelection(available_train, 0, train_count, args.seed)
        val_selection = RecordSelection(len(val_data), 0, len(val_data), args.seed + 1)
        total_positions = available_train + len(val_data)
    else:
        if not 0.0 < args.val < 1.0:
            raise ValueError("--val must be between 0 and 1 without --val-data")
        val_data = train_data
        total_positions = len(train_data)
        n_val = max(1, int(total_positions * args.val))
        available_train = total_positions - n_val
        if available_train <= 0:
            raise ValueError("dataset needs at least one training and one validation record")
        train_count = min(args.max_train or available_train, available_train)
        # The adjacent slices share one fixed permutation, so they are disjoint
        # without retaining an O(number of positions) index array.
        val_selection = RecordSelection(total_positions, 0, n_val, args.seed)
        train_selection = RecordSelection(total_positions, n_val, train_count, args.seed)
    n_val = val_selection.count
    input_contract = data_input_contract(train_data, val_data, n_val) if track_contents else None
    decoded = train_data.decoded_bytes + (val_data.decoded_bytes if args.val_data else 0)
    input_mode = f"{decoded} decoded input bytes" if decoded else "mmap input"
    print(
        f"{total_positions} positions ({train_count} train, {n_val} held out), "
        f"device {args.device}, {input_mode}",
        flush=True,
    )
    order_contract = data_order_contract(args.seed, args.batch, train_count)
    if args.mirror:
        order_contract["mirror"] = True
    resume_state = None
    if args.ckpt and os.path.exists(args.ckpt):
        resume_state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        validate_checkpoint_order(resume_state, order_contract)
        validate_checkpoint_inputs(resume_state, input_contract)

    dev = torch.device(args.device)
    net = Net(args.fv_scale, args.fact)
    if args.init:
        load_init(net, torch.load(args.init, map_location="cpu", weights_only=True))
    if args.init_bin:
        metadata = load_init_bin(net, args.init_bin, args.fv_scale)
        print(f"initialization {metadata['initialization']} from {args.init_bin}", flush=True)
    net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps_per_epoch = max(1, train_count // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch, eta_min=args.lr * 0.05)

    def batch_tensors(dataset, selection, ranks, mirror_seed=None):
        idx = np.sort(selection.take(ranks))
        rec = dataset.take(idx)
        if mirror_seed is not None:
            # Seeded by (seed, epoch, step), so a resumed run repeats it.
            flags = np.random.default_rng(mirror_seed).random(len(rec)) < 0.5
            rec = mirror_records(rec, flags)
        us, them = indices(rec)
        score = torch.from_numpy(rec["score"].astype(np.float32))
        res = torch.from_numpy(rec["res"].astype(np.float32))
        target = args.lam * torch.sigmoid(score / args.scale) + (1 - args.lam) * (res + 1) / 2
        return (torch.from_numpy(us).to(dev), torch.from_numpy(them).to(dev), target.to(dev))

    def evaluate():
        net.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for s in range(0, n_val, args.batch):
                ranks = np.arange(s, min(s + args.batch, n_val), dtype=np.int64)
                us, them, target = batch_tensors(val_data, val_selection, ranks)
                p = torch.sigmoid(net(us, them) / args.scale)
                total += ((p - target) ** 2).sum().item()
                count += len(target)
        net.train()
        return total / count

    start_epoch, start_step = 1, 0
    if resume_state is not None:
        net.load_state_dict(resume_state["model"])
        opt.load_state_dict(resume_state["opt"])
        sched.load_state_dict(resume_state["sched"])
        start_epoch, start_step = resume_state["epoch"], resume_state["step"]
        del resume_state
        print(f"resumed at epoch {start_epoch} step {start_step}", flush=True)
    else:
        print(f"epoch 0 val_loss {evaluate():.6f}", flush=True)

    def save_ckpt(epoch, step):
        if args.ckpt:
            atomic_torch_save({"model": net.state_dict(), "opt": opt.state_dict(),
                               "sched": sched.state_dict(), "epoch": epoch, "step": step,
                               "data_order": order_contract, "data_inputs": input_contract},
                              args.ckpt)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_order = AffinePermutation(train_count, args.seed * 1000 + epoch)
        running, seen = 0.0, 0
        first = start_step if epoch == start_epoch else 0
        for s in range(first, steps_per_epoch):
            ranks = epoch_order.take(batch_ranks(s, args.batch, train_count))
            us, them, target = batch_tensors(train_data, train_selection, ranks,
                                             (args.seed, epoch, s) if args.mirror else None)
            p = torch.sigmoid(net(us, them) / args.scale)
            loss = ((p - target) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            net.clamp_(args.fv_scale)
            running += loss.item() * len(target)
            seen += len(target)
            if (s + 1) % args.log_every == 0:
                print(f"  epoch {epoch} step {s + 1}/{steps_per_epoch} loss {running / seen:.6f} "
                      f"{time.time() - t0:.0f}s", flush=True)
            if (s + 1) % args.ckpt_every == 0:
                save_ckpt(epoch, s + 1)
        print(f"epoch {epoch} train_loss {running / max(seen, 1):.6f} val_loss {evaluate():.6f} "
              f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        save_ckpt(epoch + 1, 0)
        if args.save:
            atomic_torch_save(net.state_dict(), args.save)
    net.to("cpu")
    export(net, args.out, args.fv_scale, f"{train_count} positions, lam {args.lam}{', fact' if args.fact else ''}{', mirror' if args.mirror else ''}")
    print(f"wrote {args.out}", flush=True)
    # A few float predictions for comparison with `halfkp_pack check`.
    with torch.no_grad():
        preview = train_data.take(np.arange(min(5, len(train_data)), dtype=np.int64))
        us, them = indices(preview)
        pred = net(torch.from_numpy(us), torch.from_numpy(them))
    print("first 5 predictions (cp):", [round(v) for v in pred.tolist()])


if __name__ == "__main__":
    main()
