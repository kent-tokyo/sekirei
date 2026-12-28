#!/usr/bin/env python3
"""Unit tests for run_parallel_sprt.py (stdlib unittest only).

Run: python3 scripts/test_run_parallel_sprt.py
"""

import errno
import io
import json
import stat
import sys
import tempfile
import textwrap
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import judge_sprt_shards  # noqa: E402
from run_parallel_sprt import (  # noqa: E402
    Match,
    load_positions,
    main,
    merge_options,
    pair_score,
    parse_args,
    validate_pair_summary,
)

FAKE_MATCH = textwrap.dedent("""\
    #!/usr/bin/env python3
    import json, os, sys
    from pathlib import Path
    argv = sys.argv[1:]
    out = argv[argv.index("--json") + 1]
    wins = int(os.environ.get("FAKE_E1_WINS", "2"))
    status = os.environ.get("FAKE_STATUS", "complete")
    summary = {"status": status, "games": 2, "engine1_wins": wins,
               "draws": 0, "engine2_wins": 2 - wins, "invalid_games": []}
    with open(out, "w") as handle:
        json.dump(summary, handle)
    kifu = Path(argv[argv.index("--output") + 1])
    kifu.mkdir(exist_ok=True)
    (kifu / "game.csa").write_bytes(b"V2.2\\n%TORYO\\n")
    """)


class HelperTests(unittest.TestCase):
    def test_merge_options_defaults_and_overrides(self):
        merged = merge_options(["Hash=256", "EvalFile=/a"], ["FV_SCALE=24", "Hash=128"])
        self.assertEqual(merged, ["Threads=1", "FV_SCALE=24", "Hash=256", "EvalFile=/a"])

    def test_merge_options_usi_hash_replaces_default_hash(self):
        self.assertEqual(merge_options(["USI_Hash=64"], []), ["Threads=1", "USI_Hash=64"])
        self.assertIn("Hash=32", merge_options(["USI_Hash=64", "Hash=32"], []))

    def test_merge_options_rejects_missing_value(self):
        with self.assertRaises(ValueError):
            merge_options(["Threads"], [])

    def test_pair_summary_validation(self):
        good = {"status": "complete", "games": 2, "invalid_games": []}
        self.assertIsNone(validate_pair_summary(good))
        self.assertIn("status", validate_pair_summary({**good, "status": "running"}))
        self.assertIn("2 games", validate_pair_summary({**good, "games": 1}))
        self.assertIn("invalid", validate_pair_summary({**good, "invalid_games": ["g1"]}))

    def test_pair_score(self):
        self.assertEqual(pair_score({"engine1_wins": 1, "draws": 1}), 1.5)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.match = root / "fake-match"
        self.match.write_text(FAKE_MATCH)
        self.match.chmod(self.match.stat().st_mode | stat.S_IEXEC)
        self.engine = root / "engine"
        self.engine.write_text("")
        self.positions = root / "positions.sfen"
        self.positions.write_text("startpos\n# comment\nstartpos moves 7g7f\n")
        self.out = root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def argv(self, *extra):
        return ["--engine1", str(self.engine), "--engine2", str(self.engine),
                "--positions", str(self.positions), "--match-binary", str(self.match),
                "--out-dir", str(self.out), "--concurrency", "2", *extra]

    def summary(self):
        return json.loads((self.out / "summary.json").read_text())

    def test_fixed_pairs_complete(self):
        import os
        os.environ["FAKE_E1_WINS"] = "1"
        try:
            self.assertEqual(main(self.argv("--pairs", "4")), 0)
        finally:
            del os.environ["FAKE_E1_WINS"]
        summary = self.summary()
        self.assertEqual(summary["verdict"], "complete")
        self.assertEqual(summary["pairs_completed"], 4)
        self.assertEqual(summary["pair_counts"], {"win": 0, "draw": 4, "loss": 0})
        self.assertEqual(summary["positions"]["count"], 2)
        records = [json.loads(line) for line in (self.out / "pairs.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(r["position_index"] for r in records), [0, 0, 1, 1])

    def test_sprt_stops_early_on_h1(self):
        self.assertEqual(main(self.argv("--pairs", "1000", "--sprt", "0,200")), 0)
        summary = self.summary()
        self.assertEqual(summary["verdict"], "H1_accepted")
        self.assertLess(summary["pairs_completed"], 1000)
        self.assertGreaterEqual(summary["sprt"]["llr"], summary["sprt"]["upper"])

    def test_errors_abort(self):
        import os
        os.environ["FAKE_STATUS"] = "running"
        try:
            self.assertEqual(main(self.argv("--pairs", "50", "--max-errors", "1")), 1)
        finally:
            del os.environ["FAKE_STATUS"]
        summary = self.summary()
        self.assertEqual(summary["verdict"], "aborted_errors")
        self.assertEqual(summary["pairs_completed"], 0)

    def cut_off(self, keep: int):
        """Turn a finished run into one that died after ``keep`` pairs."""
        lines = (self.out / "pairs.jsonl").read_text().splitlines(keepends=True)
        (self.out / "pairs.jsonl").write_text("".join(lines[:keep]) + '{"pair": 9')
        summary = self.summary()
        summary["verdict"] = "running"
        (self.out / "summary.json").write_text(json.dumps(summary))

    def test_resume_plays_only_the_missing_pairs(self):
        self.assertEqual(main(self.argv("--pairs", "6")), 0)
        started = self.summary()["started_at"]
        self.cut_off(2)
        self.assertEqual(main(self.argv("--pairs", "6", "--resume")), 0)
        summary = self.summary()
        self.assertEqual(summary["verdict"], "complete")
        self.assertEqual(summary["pairs_completed"], 6)
        self.assertEqual(summary["started_at"], started)
        self.assertEqual(len(summary["resumed_at"]), 1)
        records = [json.loads(line) for line in (self.out / "pairs.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(r["pair"] for r in records), list(range(6)))

    def test_failed_resume_rewrite_preserves_pair_ledger(self):
        argv = self.argv("--pairs", "4", "--archive-pairs")
        self.assertEqual(main(argv), 0)
        self.cut_off(2)
        ledger = self.out / "pairs.jsonl"
        original = ledger.read_bytes()
        args = parse_args([*argv, "--resume"])
        with patch("sekirei_tools.artifacts.os.fsync", side_effect=OSError(errno.ENOSPC, "disk full")):
            with self.assertRaises(OSError) as error:
                Match(args, load_positions(self.positions))
        self.assertEqual(error.exception.errno, errno.ENOSPC)
        self.assertEqual(ledger.read_bytes(), original)
        self.assertEqual(list(self.out.glob(".pairs.jsonl.*")), [])

        self.assertEqual(main([*argv, "--resume"]), 0)
        records = ledger.read_bytes().splitlines()
        self.assertEqual(records[:2], original.splitlines()[:2])
        self.assertEqual(sorted(json.loads(record)["pair"] for record in records), list(range(4)))

    def test_archived_pairs_resume_with_original_file_bytes(self):
        archived = self.argv("--pairs", "4", "--archive-pairs")
        self.assertEqual(main(archived), 0)
        self.assertFalse((self.out / "pairs").exists())
        self.assertEqual(self.summary()["conditions"]["pair_artifacts"], "zip-records-v1")
        archive = self.out / "pairs.zipdata"
        self.cut_off(2)
        self.assertEqual(main(self.argv("--pairs", "4", "--resume")), 2)
        unavailable = archive.with_suffix(".missing")
        archive.rename(unavailable)
        self.assertEqual(main([*archived, "--resume"]), 2)
        unavailable.rename(archive)
        ledger = self.out / "pairs.jsonl"
        first = json.loads(ledger.read_text().splitlines()[0])
        original = archive.read_bytes()
        corrupted = bytearray(original)
        corrupted[first["archive"]["offset"]] ^= 1
        archive.write_bytes(corrupted)
        self.assertEqual(main([*archived, "--resume"]), 2)
        archive.write_bytes(original)
        self.assertEqual(main([*archived, "--resume"]), 0)
        self.assertEqual(self.summary()["pairs_completed"], 4)
        records = [json.loads(line) for line in (self.out / "pairs.jsonl").read_text().splitlines()]
        files = {}
        with archive.open("rb") as source:
            for record in records:
                source.seek(record["archive"]["offset"])
                payload = source.read(record["archive"]["length"])
                with zipfile.ZipFile(io.BytesIO(payload)) as pair:
                    files.update({f"{record['pair']}/{name}": pair.read(name) for name in pair.namelist()})
        self.assertEqual(files["0/position.sfen"], b"startpos\n")
        self.assertEqual(files["1/position.sfen"], b"startpos moves 7g7f\n")
        self.assertEqual(files["0/kifu/game.csa"], b"V2.2\n%TORYO\n")
        self.assertEqual({name.split("/")[0] for name in files}, {"0", "1", "2", "3"})

    def test_resume_refuses_changed_weight_or_finished_run(self):
        weight = Path(self.tmp.name) / "net.bin"
        weight.write_text("one")
        option = ("--option-both", f"EvalFile={weight}")
        self.assertEqual(main(self.argv("--pairs", "3", *option)), 0)
        self.assertEqual(main(self.argv("--pairs", "3", "--resume", *option)), 2)
        self.cut_off(1)
        weight.write_text("two")
        self.assertEqual(main(self.argv("--pairs", "3", "--resume", *option)), 2)
        weight.write_text("one")
        self.assertEqual(main(self.argv("--pairs", "4", "--resume", *option)), 2)
        self.assertEqual(main(self.argv("--pairs", "3", "--resume", *option)), 0)

    def test_byoyomi_after_main_time(self):
        args = parse_args(self.argv("--pairs", "1", "--time", "15000", "--byoyomi", "200"))
        self.assertEqual((args.time, args.byoyomi), (15000, 200))
        self.assertIsNone(parse_args(self.argv("--pairs", "1", "--time", "9000")).byoyomi)
        self.assertEqual(parse_args(self.argv("--pairs", "1")).byoyomi, 1000)

    def test_shards_are_judged_as_one_test(self):
        for start in (0, 1):
            self.out = Path(self.tmp.name) / f"shard{start}"
            args = parse_args(self.argv("--pairs", "8", "--only", f"{start}:8:2"))
            Match(args, load_positions(args.positions)).run()
        shards = [Path(self.tmp.name) / f"shard{start}" for start in (0, 1)]
        records = judge_sprt_shards.read_shards(shards)
        self.assertEqual([r["pair"] for r in records], list(range(8)))
        result = judge_sprt_shards.judge(records, (0.0, 200.0), 1000)
        self.assertEqual(result["pairs_completed"], 8)
        self.assertEqual(result["verdict"], "H1_accepted")
        for limit, pairs, verdict in ((1000, 3, "running"), (3, 8, "pairs_limit_reached")):
            early = judge_sprt_shards.judge(records[:pairs], (0.0, 200.0), limit)
            self.assertEqual(early["verdict"], verdict)
        with self.assertRaises(ValueError):
            judge_sprt_shards.read_shards([shards[0], shards[0]])

    def test_only_refuses_its_own_sprt(self):
        with self.assertRaises(SystemExit):
            parse_args(self.argv("--pairs", "8", "--only", "0:8:2", "--sprt", "0,10"))

    def test_rejects_non_empty_out_dir(self):
        self.out.mkdir()
        (self.out / "x").write_text("")
        with self.assertRaises(SystemExit):
            parse_args(self.argv("--pairs", "1"))


if __name__ == "__main__":
    unittest.main()
