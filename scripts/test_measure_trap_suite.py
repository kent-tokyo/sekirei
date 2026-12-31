import io
import json
import re
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_trap_suite import SUITE, load_suite, main, parse_args  # noqa: E402

# Plays the drop only in short searches, and reports what was loaded.
FAKE_ENGINE = f"""#!{sys.executable}
import sys
for line in sys.stdin:
    word = line.split()
    if word[0] == "usi": print("usiok", flush=True)
    elif word[0] == "setoption" and word[2] == "EvalFile":
        print("info string NNUE weights loaded from " + ("other" if "broken" in word[4] else word[4]), flush=True)
    elif word[0] == "isready": print("readyok", flush=True)
    elif word[0] == "go": print("bestmove", "B*2h" if int(word[2]) < 100 else "5c5d", flush=True)
"""


class MeasureTrapSuiteTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.engine = self.folder / "engine"
        self.engine.write_text(FAKE_ENGINE, encoding="utf-8")
        self.engine.chmod(self.engine.stat().st_mode | stat.S_IXUSR)
        self.suite = self.folder / "suite.json"
        self.write_suite([("t1", "trap"), ("t2", "deep-trap"), ("s1", "sound")])

    def write_suite(self, rows):
        self.suite.write_text(json.dumps({"schema": "sekirei.trap-suite.v1", "positions": [
            {"id": i, "class": c, "moves": ["7g7f"], "drop": "B*2h"} for i, c in rows]}))

    def test_counts_drops_per_class_and_node_count(self):
        weights, output = self.folder / "net.bin", self.folder / "out.json"
        weights.write_bytes(b"net")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--engine", str(self.engine), "--suite", str(self.suite),
                                   "--evalfile", str(weights), "--nodes", "10,1000",
                                   "--jobs", "2", "--output", str(output)]), 0)
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["summary"], [
            {"nodes": 10, "trap": {"positions": 1, "drops": 1},
             "deep-trap": {"positions": 1, "drops": 1}, "sound": {"positions": 1, "drops": 1}},
            {"nodes": 1000, "trap": {"positions": 1, "drops": 0},
             "deep-trap": {"positions": 1, "drops": 0}, "sound": {"positions": 1, "drops": 0}},
        ])
        self.assertEqual([r["id"] for r in result["results"]], ["t1", "t1", "t2", "t2", "s1", "s1"])

    def test_rejects_an_engine_that_did_not_load_the_weights(self):
        weights = self.folder / "broken.bin"
        weights.write_bytes(b"net")
        with self.assertRaisesRegex(RuntimeError, "did not load"):
            main(["--engine", str(self.engine), "--suite", str(self.suite),
                  "--evalfile", str(weights), "--nodes", "10"])

    def test_rejects_bad_suites_and_arguments(self):
        for rows in ([("a", "trap"), ("a", "sound")], [("a", "other")], []):
            self.write_suite(rows)
            with self.assertRaises(ValueError):
                load_suite(self.suite)
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            sys.stderr, stderr = io.StringIO(), sys.stderr
            try:
                parse_args(["--engine", "x", "--nodes", "0"])
            finally:
                sys.stderr = stderr

    def test_committed_suite_is_well_formed(self):
        positions = load_suite(SUITE)
        self.assertEqual({entry["class"] for entry in positions}, {"trap", "deep-trap", "sound"})
        for entry in positions:
            self.assertRegex(entry["drop"], r"^B\*[1-9][a-i]$")
            self.assertNotEqual(entry["drop"], entry["alternative"])
            for move in entry["moves"]:
                self.assertTrue(re.fullmatch(r"[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i]", move))


if __name__ == "__main__":
    unittest.main()
