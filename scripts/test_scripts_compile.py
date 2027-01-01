"""Every script must at least parse: some are only run by hand before events."""

import ast
import unittest
from pathlib import Path


class ScriptsCompileTests(unittest.TestCase):
    def test_every_script_parses(self):
        for path in sorted(Path(__file__).resolve().parent.rglob("*.py")):
            with self.subTest(script=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


if __name__ == "__main__":
    unittest.main()
