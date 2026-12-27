import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import profile_quiet_order as quiet


class QuietProfileTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.args = argparse.Namespace(
            profiler=self.root / "profile", eval_file=self.root / "r6.bin",
            positions=self.root / "positions.sfen", model=self.root / "quiet.txt",
            count=2, depth=6, hash_mb=16,
        )
        self.args.eval_file.write_bytes(b"r6 fixture")
        self.args.positions.write_text("startpos moves 7g7f\nstartpos moves 2g2f\n")
        self.args.model.write_text("model fixture")
        self.args.profiler.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "assert sys.argv[-4:] == ['2', '6', '24', '--json']\n"
            "assert os.environ['CP_HASH'] == '16'\n"
            "model = os.getenv('CP_QUIET_ORDER')\n"
            "assert model is None or model.endswith('/quiet.txt')\n"
            "observed = os.getenv('CP_QUIET_ROOT_ORDER') is not None\n"
            "assert not observed or model is not None\n"
            "mode = 'observed' if observed else 'learned' if model else 'baseline'\n"
            f"with open({str(self.root / 'runs')!r}, 'a') as log:\n"
            "    log.write(mode + '\\n')\n"
            "nodes = 20 if model else 24\n"
            "if observed and os.getenv('FAKE_CHANGE'):\n"
            "    nodes += 1\n"
            "print(json.dumps({'schema':'sekirei.search-tree-profile.v1','evaluator':'nnue',\n"
            "  'depth':6,'positions':2,'nodes':nodes,'elapsed_ns':1000000 if observed else 1000,\n"
            "  'decisions':['7g7f:0:6'],'cutoffs':4,'cut_histogram':[[3,1]],\n"
            "  'quiet_root_order':[8,2,1] if observed else [0,0,0]}))\n",
        )
        self.args.profiler.chmod(0o700)
        card = self.root / "r6.json"
        card.write_text(json.dumps({"artifact": {"sha256": quiet.file_sha256(self.args.eval_file)}}))
        patched_card = patch.object(quiet, "R6_CARD", card)
        patched_card.start()
        self.addCleanup(patched_card.stop)

    def test_profiles_reverse_timing_order_and_isolate_observation(self):
        with patch.dict(os.environ, {"CP_QUIET_ORDER": "ambient", "CP_QUIET_ROOT_ORDER": "1"}):
            result = quiet.compare(self.args)
        self.assertEqual((self.root / "runs").read_text().splitlines(),
                         ["baseline", "learned", "learned", "baseline", "observed"])
        self.assertEqual(result["baseline"]["first_move_cutoff_fraction"], 0.75)
        self.assertEqual(result["learned"]["nodes_per_second"], 20_000_000)
        self.assertEqual(result["quiet_root_order"],
                         {"compared": 8, "changed": 2, "reused": 1, "changed_fraction": 0.25})

    def test_rejects_an_observer_that_alters_search(self):
        with patch.dict(os.environ, {"FAKE_CHANGE": "yes"}):
            with self.assertRaisesRegex(ValueError, "observation altered the search"):
                quiet.compare(self.args)

    def test_rejects_a_different_evaluator_before_profiles(self):
        self.args.eval_file.write_bytes(b"wrong evaluator")
        with self.assertRaisesRegex(ValueError, "published r6"):
            quiet.compare(self.args)
        self.assertFalse((self.root / "runs").exists())


if __name__ == "__main__":
    unittest.main()
