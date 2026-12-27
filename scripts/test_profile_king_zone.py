import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import profile_king_zone as zone


@unittest.skipUnless(platform.system() in ("Darwin", "Linux"), "requires a supported RSS format")
class KingZoneProfileTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.args = argparse.Namespace(binary=self.root / "bench", eval_file=self.root / "r9.bin",
                                       model=self.root / "zone.txt", positions=15, seed=18)
        self.args.eval_file.write_bytes(b"r9 fixture")
        self.args.model.write_text("residual fixture")
        self.args.binary.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "assert sys.argv[-4:] == ['15', '18', '24', '--json']\n"
            "path = os.getenv('CP_KING_ZONE')\n"
            "assert path is None or path.endswith('/zone.txt')\n"
            f"with open({str(self.root / 'runs')!r}, 'a') as log:\n"
            "    log.write('active\\n' if path else 'baseline\\n')\n"
            "raw = 23 if path and os.getenv('FAKE_RAW_CHANGE') else 22\n"
            "print(json.dumps({'schema':'sekirei.halfkp-cost.v1','king_zone':bool(path),\n"
            "    'positions':15,'moves':600,'seed':18,'fv_scale':24,'board_bytes':7400,\n"
            "    'forward_ns':8 if path else 4,'raw_forward_ns':3,'refresh_ns':15,\n"
            "    'move_ns':23,'move_eval_ns':30,'workload_checksum':567,\n"
            "    'raw_checksum':raw,'score_checksum':70 if path else 60}))\n",
        )
        self.args.binary.chmod(0o700)
        card = self.root / "r9.json"
        card.write_text(json.dumps({"artifact": {"sha256": zone.file_sha256(self.args.eval_file)}}))
        patched_card = patch.object(zone, "R9_CARD", card)
        patched_card.start()
        self.addCleanup(patched_card.stop)
        native_run = subprocess.run

        def run(command, **options):
            if command[0] != "/usr/bin/time":
                return native_run(command, **options)
            result = native_run(command[2:], **options)
            if platform.system() == "Darwin":
                self.assertEqual(command[1], "-l")
                result.stderr += "  1048576 maximum resident set size\n"
            else:
                self.assertEqual(command[1], "-v")
                result.stderr += "  Maximum resident set size (kbytes): 1024\n"
            return result

        mocked_time = patch.object(zone.subprocess, "run", side_effect=run)
        mocked_time.start()
        self.addCleanup(mocked_time.stop)

    def test_balanced_workload_and_peak_memory(self):
        with patch.dict(os.environ, {"CP_KING_ZONE": "ambient fixture"}):
            report = zone.compare(self.args)
        self.assertEqual((self.root / "runs").read_text().splitlines(),
                         ["baseline", "active", "active", "baseline"])
        self.assertEqual(report["baseline"]["median"]["forward_ns"], 4)
        self.assertEqual(report["king_zone"]["median"]["forward_ns"], 8)
        self.assertEqual(report["king_zone"]["median"]["peak_rss_bytes"], 1048576)
        self.assertEqual(report["workload"]["raw_checksum"], 22)

    def test_rejects_changed_raw_halfkp_score(self):
        with patch.dict(os.environ, {"FAKE_RAW_CHANGE": "yes"}):
            with self.assertRaisesRegex(ValueError, "checksum or move workload changed"):
                zone.compare(self.args)

    def test_rejects_wrong_weights_before_running(self):
        self.args.eval_file.write_bytes(b"wrong evaluator")
        with self.assertRaisesRegex(ValueError, "published r9"):
            zone.compare(self.args)
        self.assertFalse((self.root / "runs").exists())


if __name__ == "__main__":
    unittest.main()
