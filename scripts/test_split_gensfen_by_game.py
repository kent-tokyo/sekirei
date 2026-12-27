#!/usr/bin/env python3

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from split_gensfen_by_game import load_lineage, load_records, split_files
from summarize_gensfen_diagnostics import summarize, summarize_rows


def row(sfen_board: str, side: str, result: int, ply: int, game_id: str) -> str:
    return f"{sfen_board} {side} - 1\t12\t{result}\t{ply}\t7g7f\t{game_id}\n"


class SplitGensfenByGameTest(unittest.TestCase):
    def run_split(self, text: str, *, ratio: float = 0.5, limit: int = 0):
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        source = root / "source.txt"
        source.write_text(text, encoding="utf-8")
        train = root / "train.txt"
        validation = root / "validation.txt"
        manifest = root / "manifest.json"
        report = split_files([source], train, validation, manifest, ratio, 42, limit)
        return temporary, train.read_text(), validation.read_text(), report

    def test_whole_games_stay_in_one_arm(self):
        text = "".join(
            row(f"9/9/9/9/9/9/9/9/{index}K8", side, result, 20 + index, game_id)
            for index, (game_id, side, result) in enumerate(
                [
                    ("g1", "b", 1),
                    ("g1", "w", -1),
                    ("g2", "b", -1),
                    ("g2", "w", 1),
                    ("g3", "b", 0),
                    ("g3", "w", 0),
                    ("g4", "b", 1),
                    ("g4", "w", -1),
                ]
            )
        )
        temporary, train, validation, report = self.run_split(text)
        self.addCleanup(temporary.cleanup)
        train_games = {line.split("\t")[5] for line in train.splitlines()}
        validation_games = {line.split("\t")[5] for line in validation.splitlines()}
        self.assertFalse(train_games & validation_games)
        self.assertEqual(report["cross_arm_sfen_overlap"], 0)
        self.assertEqual(report["source"]["games"], 4)

    def test_shared_sfen_joins_games_before_split(self):
        shared = "9/9/9/9/9/9/9/9/K8"
        text = "".join(
            [
                row(shared, "b", 1, 20, "g1"),
                row(shared, "b", -1, 20, "g2"),
                row("9/9/9/9/9/9/9/9/1K7", "b", 0, 20, "g3"),
            ]
        )
        temporary, train, validation, report = self.run_split(text, ratio=0.34)
        self.addCleanup(temporary.cleanup)
        arms = {}
        for name, output in (("train", train), ("validation", validation)):
            for line in output.splitlines():
                arms[line.split("\t")[5]] = name
        self.assertEqual(arms["g1"], arms["g2"])
        self.assertEqual(report["source"]["components"], 2)

    def test_long_games_can_be_thinned_evenly(self):
        text = "".join(
            row(
                f"9/9/9/9/9/9/9/9/{index}K8",
                "b",
                -1 if index < 5 else 1,
                index * 10,
                f"g{index // 5}",
            )
            for index in range(10)
        )
        temporary, train, validation, report = self.run_split(text, limit=3)
        self.addCleanup(temporary.cleanup)
        self.assertLessEqual(len(train.splitlines()), report["train"]["games"] * 3)
        self.assertLessEqual(
            len(validation.splitlines()), report["validation"]["games"] * 3
        )

    def test_duplicate_rows_are_preserved_without_thinning(self):
        duplicate = row("9/9/9/9/9/9/9/9/K8", "b", 1, 20, "g1")
        text = duplicate + duplicate + row(
            "9/9/9/9/9/9/9/9/1K7", "b", -1, 20, "g2"
        )
        temporary, train, validation, report = self.run_split(text)
        self.addCleanup(temporary.cleanup)
        self.assertEqual(len(train.splitlines()) + len(validation.splitlines()), 3)
        self.assertEqual(report["source"]["positions"], 3)

    def test_lineage_and_shared_positions_cross_move_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "games.tsv"
            repeated = "9/9/9/9/9/9/9/9/1K7"
            source.write_text(
                row(repeated, "b", 1, 40, "parent")
                + row(repeated, "b", 0, 44, "same_position").replace(" - 1\t", " - 45\t")
                + row("9/9/9/9/9/9/9/9/2K6", "w", 0, 50, "child")
                + row("9/9/9/9/9/9/9/9/3K5", "b", 0, 50, "grandchild")
                + row("9/9/9/9/9/9/9/9/4K4", "b", 0, 50, "other"),
                encoding="utf-8",
            )
            lineage = root / "lineage.jsonl"
            lineage.write_text("".join(json.dumps({
                "source_game_id": game, "parent_source_game_id": parent,
            }) + "\n" for game, parent in (("child", "parent"), ("grandchild", "child"))))
            train, val = root / "train.tsv", root / "val.tsv"
            report = split_files(
                [source], train, val, root / "manifest.json", 0.5, 42, 0, [lineage],
            )
            self.assertEqual(report["source"]["components"], 2)
            partition = {
                line.split("\t")[5]: file.name
                for file in (train, val) for line in file.read_text().splitlines()
            }
            self.assertEqual(len({partition[g] for g in ("parent", "child", "grandchild",
                                                          "same_position")}), 1)
            self.assertNotEqual(partition["parent"], partition["other"])
            lineage.write_text('{"source_game_id":"p","parent_source_game_id":"p"}\n')
            with self.assertRaisesRegex(ValueError, "cyclic"):
                load_lineage([lineage])

    def test_validation_filters_transpositions_without_joining_unrelated_games(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "rows.tsv"
            games = ("parent", "child", "other-1", "other-2")
            shared = "9/9/9/9/4k4/9/9/9/K8"
            source.write_text("".join(
                row(shared, "b", 0, 20 + index, game).replace(" - 1\t", f" - {21 + index}\t")
                + row(f"9/9/9/9/4k4/9/9/9/{index + 1}K{7 - index}", "b", 0, 50, game)
                for index, game in enumerate(games)
            ), encoding="utf-8")
            lineage = root / "lineage.jsonl"
            lineage.write_text('{"source_game_id":"child","parent_source_game_id":"parent"}\n')
            train, validation = root / "train.tsv", root / "validation.tsv"
            args = ([source], train, validation, root / "manifest.json", 0.5, 42, 0, [lineage])
            with self.assertRaisesRegex(ValueError, "two independent game components"):
                split_files(*args)
            report = split_files(*args, exclude_shared_validation_positions=True)
            train_rows = load_records([train])[0]
            validation_rows = load_records([validation])[0]
            train_ids = {record.game_id for record in train_rows}
            validation_ids = {record.game_id for record in validation_rows}
            self.assertFalse(train_ids & validation_ids)
            self.assertEqual(train_ids | validation_ids, set(games))
            self.assertEqual("parent" in train_ids, "child" in train_ids)
            self.assertEqual(len(train_rows), 2 * len(train_ids))
            self.assertEqual(report["validation"]["excluded_training_overlap"], len(validation_ids))
            self.assertTrue(all(record.sfen.split()[0] != shared for record in validation_rows))
            self.assertEqual(report["cross_arm_sfen_overlap"], 0)

            source.write_text("".join(row(shared, "b", 0, 20, game) for game in games), encoding="utf-8")
            saved = (train.read_bytes(), validation.read_bytes())
            with self.assertRaisesRegex(ValueError, "no positions after filtering"):
                split_files(*args, exclude_shared_validation_positions=True)
            self.assertEqual((train.read_bytes(), validation.read_bytes()), saved)

    def test_disk_owner_index_matches_in_memory_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.tsv"
            source.write_text("".join(
                row(f"9/9/9/9/9/9/9/{index}K8/{variant}k2", "b", 0,
                    30 + variant * 20, f"game-{index}")
                for variant in range(1, 5) for index in range(5)
            ) + row("9/9/9/9/9/9/9/0K8/1k2", "b", 0, 39, "duplicated_position"),
                encoding="utf-8")
            lineage = root / "lineage.jsonl"
            lineage.write_text('{"source_game_id":"game-2","parent_source_game_id":"game-3"}\n')
            outputs = (root / "train.tsv", root / "validation.tsv")
            manifest = root / "manifest.json"
            args = ([source], *outputs, manifest, 0.4, 42, 2, [lineage])
            memory = split_files(*args)
            baseline = [path.read_bytes() for path in (*outputs, manifest)]
            self.assertEqual(split_files(*args, spill_dir=root), memory)
            self.assertEqual([path.read_bytes() for path in (*outputs, manifest)], baseline)
            self.assertEqual(set(root.iterdir()), {source, lineage, *outputs, manifest})

    def test_direct_packed_partitions_are_ordered_and_validate_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.tsv"
            source.write_text("".join(
                row(f"9/9/9/9/9/9/9/9/{i}K8", "b", 0, i + 20, f"game-{i}")
                for i in range(4)
            ), encoding="utf-8")
            packer = root / "packer"
            manifest = root / "manifest.json"
            plain = (root / "train.tsv", root / "validation.tsv")
            packed = (root / "train.bin", root / "validation.bin")
            split_files([source], *plain, manifest, 0.5, 42, 0)
            layouts = (("compact", b"SKHKP82\x01", 82), ("bitpacked", b"SKHKP59\x01", 59))
            for layout, header, record_bytes in layouts:
                with self.subTest(layout=layout):
                    packer.write_text(
                        f"#!{sys.executable}\nimport pathlib, sys\n"
                        f"assert sys.argv[1] == 'pack-{layout}' and sys.argv[3] == '-'\n"
                        f"data = {header!r}\n"
                        "for row in sys.stdin.buffer:\n"
                        f"    data += row.ljust({record_bytes}, b'\\0')\n"
                        "if sys.argv[2] == '-':\n"
                        "    sys.stdout.buffer.write(data)\n"
                        "else:\n"
                        "    pathlib.Path(sys.argv[2]).write_bytes(data)\n",
                        encoding="utf-8",
                    )
                    packer.chmod(0o700)
                    args = ([source], *packed, manifest, 0.5, 42, 0)
                    options = {"halfkp_pack": packer, "halfkp_pack_format": layout}
                    report = split_files(*args, **options)
                    for text, binary in zip(plain, packed):
                        expected = header + b"".join(
                            record.ljust(record_bytes, b"\0")
                            for record in text.read_bytes().splitlines(keepends=True)
                        )
                        self.assertEqual(binary.read_bytes(), expected)
                    self.assertEqual(report["contract"]["output_format"], f"halfkp-{layout}-v1")
                    if shutil.which("zstd"):
                        compressed = (root / "train.bin.zst", root / "validation.bin.zst")
                        split_files([source], *compressed, manifest, 0.5, 42, 0, **options)
                        for raw, archive in zip(packed, compressed):
                            decoded = subprocess.check_output(["zstd", "-q", "-dc", str(archive)])
                            self.assertEqual(decoded, raw.read_bytes())
                    previous = [path.read_bytes() for path in (*packed, manifest)]
                    packer.write_text(packer.read_text().replace("write_bytes(data)", "write_bytes(data[:-1])"))
                    with self.assertRaisesRegex(ValueError, f"expected .* {layout} HalfKP records"):
                        split_files(*args, **options)
                    self.assertEqual([path.read_bytes() for path in (*packed, manifest)], previous)

    @unittest.skipUnless(shutil.which("zstd"), "requires the zstd executable")
    def test_compressed_input_output_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.tsv"
            source.write_text("".join(
                row(f"9/9/9/9/9/9/9/9/{i}K8", "b", 0, i + 20, f"game-{i}")
                for i in range(4)
            ), encoding="utf-8")
            compressed = root / "source.tsv.zst"
            with compressed.open("wb") as out:
                subprocess.run(["zstd", "-q", "-c", str(source)], stdout=out, check=True)
            manifest = root / "manifest.json"
            plain = (root / "train.tsv", root / "val.tsv")
            folded = (root / "train.tsv.zst", root / "val.tsv.zst")
            split_files([source], *plain, manifest, 0.5, 42, 0)
            report = split_files([compressed], *folded, manifest, 0.5, 42, 0, spill_dir=root)
            for expected, actual in zip(plain, folded):
                decoded = subprocess.check_output(["zstd", "-q", "-d", "-c", str(actual)])
                self.assertEqual(decoded, expected.read_bytes())
            self.assertEqual(report["inputs"][0]["sha256"],
                             hashlib.sha256(compressed.read_bytes()).hexdigest())
            self.assertEqual(report["inputs"][0]["decoded_sha256"],
                             hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(summarize_rows(folded, 2.0),
                             {"rows": 4, "unique_positions": 4,
                              "unique_positions_per_cpu_second": 2.0})

            before = [path.read_bytes() for path in (*folded, manifest)]
            compressed.write_bytes(compressed.read_bytes()[:-3])
            with self.assertRaisesRegex(OSError, "could not decode"):
                split_files([compressed], *folded, manifest, 0.5, 42, 0, spill_dir=root)
            self.assertEqual(before, [path.read_bytes() for path in (*folded, manifest)])

    def test_legacy_rows_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "legacy.txt"
            source.write_text("9/9/9/9/9/9/9/9/K8 b - 1\t0\t0\t20\t7g7f\n")
            with self.assertRaisesRegex(ValueError, "six-column"):
                load_records([source])

    def test_efficiency_report_counts_normalized_rows_and_distinct_restart_parents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sidecar = root / "games.jsonl"
            sidecar.write_text("\n".join(json.dumps({
                "source_game_id": game,
                "end": "max_plies",
                "positions": [],
                **start,
            }) for game, start in [
                ("a", {}),
                ("b", {"parent_source_game_id": "a", "restart_ply": 99}),
                ("c", {"parent_source_game_id": "a", "restart_ply": 100, "focused_restart": True}),
            ]))
            training = root / "rows.tsv"
            board = "9/9/9/9/9/9/9/9/K8"
            training.write_text(
                row(board, "b", 0, 8, "a")
                + row(board, "b", 0, 100, "b").replace(" b - 1\t", " b - 101\t")
                + row(board, "w", 0, 101, "c")
            )
            report = summarize([sidecar], 4.0, [training], spill_dir=root)
            self.assertEqual(report, summarize([sidecar], 4.0, [training]))
            self.assertEqual(report["game_starts"], {"opening": 1, "middle/random": 1, "late/focused": 1})
            self.assertEqual(report["unique_restart_parents"], 1)
            self.assertEqual(report["training_rows"], {
                "rows": 3, "unique_positions": 2, "unique_positions_per_cpu_second": 0.5,
            })
            self.assertEqual(set(root.iterdir()), {sidecar, training})

    @unittest.skipUnless(find_spec("numpy"), "packed position counting requires NumPy")
    def test_packed_position_index_matches_other_modes_and_rejects_wrong_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.tsv", root / "second.tsv"
            board = "9/9/9/9/9/9/9/9/K8"
            original = row(board, "b", 0, 8, "a")
            first.write_text(original)
            second.write_text(original.replace(" b - 1\t", " b - 101\t") + row(board, "w", 0, 8, "b"))
            sources = [first, second]
            expected = {"rows": 3, "unique_positions": 2, "unique_positions_per_cpu_second": 0.5}
            self.assertEqual(summarize_rows(sources, 4.0, training_row_count=3), expected)
            self.assertEqual(summarize_rows(sources, 4.0, spill_dir=root), expected)
            self.assertEqual(summarize_rows([], 4.0, training_row_count=0)["unique_positions"], 0)
            with self.assertRaisesRegex(ValueError, "more than 2"):
                summarize_rows(sources, 4.0, training_row_count=2)
            with self.assertRaisesRegex(ValueError, "expected 4 training rows, got 3"):
                summarize_rows(sources, 4.0, training_row_count=4)
            self.assertEqual(set(root.iterdir()), {first, second})


if __name__ == "__main__":
    unittest.main()
