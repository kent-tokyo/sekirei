#!/usr/bin/env python3
"""Create a leakage-resistant train/validation split for ``gensfen`` rows.

New ``gensfen`` output carries a sixth ``source_game_id`` column.  This tool
keeps a whole game in one arm.  Games sharing an exact SFEN are joined into
one component as an additional guard against cross-arm position leakage.
Pass ``--lineage FILE`` for each gensfen sidecar with restarted games so each
parent and its descendants stay on the same side. Plain TSV and .zst inputs
and outputs can be mixed. Zstandard streams use the zstd executable.
With ``--exclude-shared-validation-positions``, use only game lineage to build
components and omit validation positions that also occur in the training games.
Use ``--halfkp-pack`` to write compact HalfKP records directly from both
partitions without temporary TSV files. Add ``--halfkp-pack-format bitpacked``
for 59-byte records. Output paths ending in .zst compress the packed stream.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import subprocess
import tempfile
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence


HALFKP_LAYOUTS = {"compact": (b"SKHKP82\x01", 82), "bitpacked": (b"SKHKP59\x01", 59)}


@dataclass(frozen=True)
class Record:
    raw: str
    sfen: str
    result: int
    ply: int
    game_id: str
    black_result: int


class UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        while value != self.parent[value]:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if right_root < left_root:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_record(raw: str, source: Path, line_number: int) -> Record:
    columns = raw.rstrip("\n").split("\t")
    if len(columns) < 6:
        raise ValueError(
            f"{source}:{line_number}: expected the six-column gensfen format; "
            "regenerate legacy rows so train and validation can be split by game"
        )
    sfen, score_raw, result_raw, ply_raw, bestmove, game_id = columns[:6]
    sfen_fields = sfen.split()
    if len(sfen_fields) < 4 or sfen_fields[1] not in {"b", "w"}:
        raise ValueError(f"{source}:{line_number}: invalid SFEN side-to-move field")
    try:
        int(score_raw)
        result = int(result_raw)
        ply = int(ply_raw)
    except ValueError as error:
        raise ValueError(f"{source}:{line_number}: invalid numeric field") from error
    if result not in {-1, 0, 1}:
        raise ValueError(f"{source}:{line_number}: result must be -1, 0, or 1")
    if ply < 0:
        raise ValueError(f"{source}:{line_number}: ply must be non-negative")
    if not bestmove or not game_id or any(char.isspace() for char in game_id):
        raise ValueError(f"{source}:{line_number}: invalid bestmove or source_game_id")
    black_result = result if sfen_fields[1] == "b" else -result
    return Record(raw.rstrip("\n"), sfen, result, ply, game_id, black_result)


@contextmanager
def open_input(path: Path):
    if path.suffix != ".zst":
        with path.open("rb") as file:
            yield file
        return
    with subprocess.Popen(
        ["zstd", "--quiet", "--decompress", "--stdout", "--", str(path)],
        stdout=subprocess.PIPE,
    ) as decoder:
        try:
            yield decoder.stdout
        except BaseException:
            decoder.kill()
            raise
        if decoder.wait() != 0:
            raise OSError(f"zstd could not decode {path}")


@contextmanager
def open_partition(path: Path, temporary, halfkp_pack: Path | None, halfkp_pack_format: str):
    compress = path.suffix == ".zst"
    if halfkp_pack is None and not compress:
        yield temporary
        return
    with ExitStack() as stack:
        processes = []
        if compress:
            encoder = stack.enter_context(subprocess.Popen(
                ["zstd", "--quiet", "--stdout"], stdin=subprocess.PIPE, stdout=temporary,
            ))
            processes.append(encoder)
        if halfkp_pack is not None:
            packer = stack.enter_context(subprocess.Popen(
                [str(halfkp_pack), f"pack-{halfkp_pack_format}", "-" if compress else temporary.name, "-"],
                stdin=subprocess.PIPE, stdout=encoder.stdin if compress else subprocess.DEVNULL,
            ))
            processes.append(packer)
            if compress:
                encoder.stdin.close()
        try:
            yield processes[-1].stdin
            processes[-1].stdin.close()
            for process in reversed(processes):
                if process.wait() != 0:
                    raise OSError(f"{process.args[0]} could not encode {path}")
        except BaseException:
            for process in processes:
                if process.poll() is None:
                    process.kill()
            raise


def verify_compact_partition(path: Path, records: int, layout: str) -> None:
    header, record_bytes = HALFKP_LAYOUTS[layout]
    with open_input(path) as source:
        expected_bytes = len(header) + record_bytes * records
        actual_header = source.read(len(header))
        if path.suffix == ".zst":
            size = len(actual_header) + sum(len(block) for block in iter(lambda: source.read(1024 * 1024), b""))
        else:
            size = os.fstat(source.fileno()).st_size
        if actual_header != header or size != expected_bytes:
            raise ValueError(f"expected {records} valid {layout} HalfKP records in {path}")


def scan_records(
    paths: Sequence[Path], consume: Callable[[Record], None]
) -> list[dict[str, object]]:
    inputs: list[dict[str, object]] = []
    for path in paths:
        count = 0
        digest = hashlib.sha256()
        with open_input(path) as handle:
            for line_number, data in enumerate(handle, 1):
                digest.update(data)
                if data.strip():
                    raw = data.decode("utf-8").rstrip("\r\n")
                    consume(parse_record(raw, path, line_number))
                    count += 1
        entry = {"path": str(path), "sha256": digest.hexdigest(), "positions": count}
        if path.suffix == ".zst":
            entry["decoded_sha256"] = digest.hexdigest()
            entry["sha256"] = sha256(path)
        inputs.append(entry)
    if not any(item["positions"] for item in inputs):
        raise ValueError("no gensfen records found")
    return inputs


def load_records(paths: Sequence[Path]) -> tuple[list[Record], list[dict[str, object]]]:
    records: list[Record] = []
    inputs = scan_records(paths, records.append)
    return records, inputs


def set_game_result(results: dict[str, int], record: Record) -> None:
    previous = results.setdefault(record.game_id, record.black_result)
    if previous != record.black_result:
        raise ValueError(
            f"source_game_id {record.game_id!r} has inconsistent game results: "
            f"{previous} and {record.black_result}"
        )


def validate_game_results(records: Sequence[Record]) -> dict[str, int]:
    results: dict[str, int] = {}
    for record in records:
        set_game_result(results, record)
    return results


def load_lineage(paths: Sequence[Path]) -> dict[str, str | None]:
    parents: dict[str, str | None] = {}
    for path in paths:
        with open_input(path) as source:
            for lineno, line in enumerate(source, 1):
                game = json.loads(line)
                game_id = game["source_game_id"]
                parent = game.get("parent_source_game_id")
                if (not isinstance(game_id, str) or not game_id or game_id in parents
                        or (parent is not None and (not isinstance(parent, str) or not parent))):
                    raise ValueError(f"{path}:{lineno}: invalid or duplicate game lineage")
                parents[game_id] = parent
    for start in parents:
        seen = set()
        game = start
        while game is not None:
            if game in seen:
                raise ValueError(f"cyclic game lineage for {start}")
            seen.add(game)
            game = parents.get(game)
    return parents


def position_key(sfen: str) -> str:
    return " ".join(sfen.split()[:3])


def lineage_groups(parents: dict[str, str | None]) -> UnionFind:
    ancestors = {parent for parent in parents.values() if parent is not None}
    groups = UnionFind(set(parents) | ancestors)
    for game, parent in parents.items():
        if parent is not None:
            groups.union(game, parent)
    return groups


def group_components(game_ids: Iterable[str], groups: UnionFind) -> list[set[str]]:
    components: dict[str, set[str]] = {}
    for game_id in game_ids:
        components.setdefault(groups.find(game_id), set()).add(game_id)
    return list(components.values())


def connected_games(
    records: Sequence[Record], lineage: dict[str, str | None] | None = None
) -> list[set[str]]:
    groups = lineage_groups(lineage or {})
    owners: dict[str, str] = {}
    game_ids = set()
    for record in records:
        game_ids.add(record.game_id)
        groups.parent.setdefault(record.game_id, record.game_id)
        owner = owners.setdefault(position_key(record.sfen), record.game_id)
        groups.union(owner, record.game_id)
    return group_components(game_ids, groups)


class DiskOwners:
    """Map a normalized board to its first game without storing rows in RAM."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        # The scratch DB can be rebuilt from source. Keep SQLite's cache
        # bounded and avoid an extra rollback journal for scratch writes.
        db.execute("PRAGMA cache_size=-65536")
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("CREATE TABLE owners (key BLOB PRIMARY KEY, game INTEGER) WITHOUT ROWID")
        self.game_indices: dict[str, int] = {}
        self.games: list[str] = []

    def first_game(self, key: str, game: str) -> str:
        if game not in self.game_indices:
            self.game_indices[game] = len(self.games)
            self.games.append(game)
        slot = self.game_indices[game]
        # A digest collision can join extra games. It cannot split two games
        # with identical positions across training and validation.
        digest = hashlib.sha256(key.encode()).digest()[:16]
        inserted = self.db.execute("INSERT OR IGNORE INTO owners VALUES (?, ?)", (digest, slot))
        if inserted.rowcount == 1:
            return game
        owner = self.db.execute("SELECT game FROM owners WHERE key = ?", (digest,)).fetchone()[0]
        return self.games[owner]

    def add_position(self, key: bytes) -> None:
        """Record a position without an owner when the index is only used for counting."""
        digest = hashlib.sha256(key).digest()[:16]
        self.db.execute("INSERT OR IGNORE INTO owners VALUES (?, NULL)", (digest,))

    def unique_positions(self) -> int:
        return self.db.execute("SELECT count(*) FROM owners").fetchone()[0]


def component_key(component: set[str], seed: int) -> bytes:
    identity = "\n".join(sorted(component))
    return hashlib.sha256(f"{seed}\0{identity}".encode()).digest()


def choose_validation_games(
    sizes: dict[str, int], components: Sequence[set[str]], ratio: float, seed: int
) -> set[str]:
    if not 0.0 < ratio < 1.0:
        raise ValueError("validation ratio must be between zero and one")
    if len(components) < 2:
        raise ValueError("at least two independent game components are required")
    ordered = sorted(components, key=lambda item: component_key(item, seed))
    cumulative = 0
    requested = round(sum(sizes.values()) * ratio)
    best = math.inf, 0
    for index, component in enumerate(ordered[:-1], 1):
        cumulative += sum(sizes[game_id] for game_id in component)
        best = min(best, (abs(cumulative - requested), index))
    return set().union(*ordered[:best[1]])


def selected_ordinals(count: int, limit: int) -> set[int]:
    if limit == 1:
        return {count // 2}
    return {round(index * (count - 1) / (limit - 1)) for index in range(limit)}


def result_counts(game_results: dict[str, int], game_ids: set[str]) -> dict[str, int]:
    return {
        "black_win": sum(game_results[game_id] == 1 for game_id in game_ids),
        "draw": sum(game_results[game_id] == 0 for game_id in game_ids),
        "white_win": sum(game_results[game_id] == -1 for game_id in game_ids),
    }


def exclusive_validation_positions(inputs, input_manifest, validation_games):
    positions = set()

    def collect(record):
        if record.game_id in validation_games:
            positions.add(position_key(record.sfen))

    def remove_training(record):
        if record.game_id not in validation_games:
            positions.discard(position_key(record.sfen))

    for consume in (collect, remove_training):
        if scan_records(inputs, consume) != input_manifest:
            raise ValueError("source rows changed during the split")
    return positions


def write_partitions(inputs, input_manifest, outputs, validation_games, limited,
                     validation_positions=None, halfkp_pack=None, halfkp_pack_format="compact"):
    kept = [0, 0]
    phases = [[0, 0, 0], [0, 0, 0]]
    written_games = [set(), set()]
    excluded_overlap = 0
    ordinals = Counter()
    with ExitStack() as stack:
        temporary = []
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=path.suffix, delete=False,
            )
            stack.callback(Path(handle.name).unlink, missing_ok=True)
            temporary.append(stack.enter_context(handle))

        with ExitStack() as streams:
            destinations = [
                streams.enter_context(open_partition(path, file, halfkp_pack, halfkp_pack_format))
                for path, file in zip(outputs, temporary)
            ]

            def emit(record):
                nonlocal excluded_overlap
                if choices := limited.get(record.game_id):
                    ordinal = ordinals[record.game_id]
                    ordinals[record.game_id] += 1
                    if ordinal not in choices:
                        return
                side = int(record.game_id in validation_games)
                if side and validation_positions is not None and position_key(record.sfen) not in validation_positions:
                    excluded_overlap += 1
                    return
                destinations[side].write((record.raw + "\n").encode("utf-8"))
                written_games[side].add(record.game_id)
                kept[side] += 1
                phases[side][0 if record.ply < 40 else 1 if record.ply < 80 else 2] += 1

            if scan_records(inputs, emit) != input_manifest:
                raise ValueError("source rows changed during the split")
            if not kept[1]:
                raise ValueError("the validation split has no positions after filtering")

        if halfkp_pack is not None:
            for handle, count in zip(temporary, kept):
                verify_compact_partition(Path(handle.name), count, halfkp_pack_format)
        for handle, out in zip(temporary, outputs):
            handle.close()
            os.replace(handle.name, out)

    phase_keys = ("opening_lt40", "middlegame_40_79", "endgame_ge80")
    return kept, [dict(zip(phase_keys, counts)) for counts in phases], written_games, excluded_overlap


def game_ids_hash(game_ids: set[str]) -> str:
    payload = "".join(f"{game_id}\n" for game_id in sorted(game_ids)).encode()
    return hashlib.sha256(payload).hexdigest()


def split_files(
    inputs: Sequence[Path],
    train_out: Path,
    validation_out: Path,
    manifest_out: Path,
    validation_ratio: float,
    seed: int,
    max_positions_per_game: int,
    lineage_paths: Sequence[Path] = (),
    spill_dir: Path | None = None,
    exclude_shared_validation_positions: bool = False,
    halfkp_pack: Path | None = None,
    halfkp_pack_format: str = "compact",
) -> dict[str, object]:
    outputs = {train_out.resolve(), validation_out.resolve(), manifest_out.resolve()}
    if len(outputs) != 3 or any(path.resolve() in outputs for path in (*inputs, *lineage_paths)):
        raise ValueError("inputs and outputs must all be distinct")
    if halfkp_pack is not None:
        halfkp_pack = halfkp_pack.resolve(strict=True)
        if halfkp_pack in outputs:
            raise ValueError("the HalfKP packer cannot also be an output file")
        if not halfkp_pack.is_file() or not os.access(halfkp_pack, os.X_OK):
            raise ValueError(f"the HalfKP packer is not executable: {halfkp_pack}")
    elif halfkp_pack_format != "compact":
        raise ValueError("specifying a HalfKP format requires a packer")
    if halfkp_pack_format not in HALFKP_LAYOUTS:
        raise ValueError(f"unsupported HalfKP pack format: {halfkp_pack_format}")
    lineage = load_lineage(lineage_paths)
    groups = lineage_groups(lineage)
    sizes = Counter()
    game_results: dict[str, int] = {}
    with ExitStack() as stack:
        if exclude_shared_validation_positions:
            first_game = None
        elif spill_dir is None:
            in_memory: dict[str, str] = {}
            first_game = in_memory.setdefault
        else:
            scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=spill_dir))
            connection = stack.enter_context(closing(sqlite3.connect(Path(scratch) / "games.sqlite")))
            first_game = DiskOwners(connection).first_game

        def collect(record):
            game = record.game_id
            set_game_result(game_results, record)
            sizes[game] += 1
            groups.parent.setdefault(game, game)
            if first_game is not None:
                groups.union(game, first_game(position_key(record.sfen), game))

        input_manifest = scan_records(inputs, collect)
    components = group_components(sizes, groups)
    validation_games = choose_validation_games(sizes, components, validation_ratio, seed)
    limited = {
        game: selected_ordinals(count, max_positions_per_game)
        for game, count in sizes.items()
        if 0 < max_positions_per_game < count
    }
    validation_positions = None
    if exclude_shared_validation_positions:
        validation_positions = exclusive_validation_positions(inputs, input_manifest, validation_games)
    kept, phases, (train_games, validation_games), excluded_overlap = write_partitions(
        inputs, input_manifest, (train_out, validation_out), validation_games, limited,
        validation_positions=validation_positions, halfkp_pack=halfkp_pack, halfkp_pack_format=halfkp_pack_format,
    )
    manifest: dict[str, object] = {
        "schema": "sekirei.gensfen-game-split.v1",
        "inputs": input_manifest,
        "contract": {
            "unit": "source_game_id",
            "shared_sfen_games_are_joined": not exclude_shared_validation_positions,
            "ignore_sfen_move_number": True,
            "lineage_sidecars": [
                {"path": str(path), "sha256": sha256(path)} for path in lineage_paths
            ],
            "seed": seed,
            "requested_validation_ratio": validation_ratio,
            "max_positions_per_game": max_positions_per_game or None,
        },
        "source": {
            "positions": sum(sizes.values()),
            "games": len(game_results),
            "components": len(components),
        },
        "train": {
            "path": str(train_out),
            "sha256": sha256(train_out),
            "positions": kept[0],
            "games": len(train_games),
            "game_ids_sha256": game_ids_hash(train_games),
            "phase_counts": phases[0],
            "game_results": result_counts(game_results, train_games),
        },
        "validation": {
            "path": str(validation_out),
            "sha256": sha256(validation_out),
            "positions": kept[1],
            "games": len(validation_games),
            "game_ids_sha256": game_ids_hash(validation_games),
            "phase_counts": phases[1],
            "game_results": result_counts(game_results, validation_games),
        },
        "observed_validation_ratio": kept[1] / sum(kept),
        "cross_arm_sfen_overlap": 0,
    }
    if exclude_shared_validation_positions:
        manifest["validation"]["excluded_training_overlap"] = excluded_overlap
    if halfkp_pack is not None:
        manifest["contract"]["output_format"] = f"halfkp-{halfkp_pack_format}-v1"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_out.with_suffix(manifest_out.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_out)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--lineage", action="append", type=Path, default=[])
    parser.add_argument("--spill-dir", type=Path, help="SQLite scratch directory for large inputs")
    parser.add_argument("--exclude-shared-validation-positions", action="store_true",
                        help="split by game lineage and keep only validation positions absent from training games")
    parser.add_argument("--halfkp-pack", metavar="BINARY", type=Path,
                        help="stream each partition through this halfkp_pack binary in compact mode")
    parser.add_argument("--halfkp-pack-format", choices=HALFKP_LAYOUTS, default="compact",
                        help="compact (82 bytes) or bitpacked (59 bytes) records")
    parser.add_argument("--train-out", required=True, type=Path)
    parser.add_argument("--validation-out", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-positions-per-game",
        type=int,
        default=0,
        help="deterministically thin long games; zero keeps every position",
    )
    args = parser.parse_args()
    if args.max_positions_per_game < 0:
        parser.error("--max-positions-per-game must be non-negative")
    try:
        report = split_files(
            args.inputs,
            args.train_out,
            args.validation_out,
            args.manifest,
            args.validation_ratio,
            args.seed,
            args.max_positions_per_game,
            args.lineage,
            args.spill_dir,
            args.exclude_shared_validation_positions,
            args.halfkp_pack,
            args.halfkp_pack_format,
        )
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
