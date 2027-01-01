"""The path lists that split pull requests between ci.yml and ci-light.yml agree."""

import re
import unittest
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"


def yaml_list(text: str, key: str) -> list[str]:
    block = re.search(rf"^    {key}:\n((?:      - \".*\"\n)+)", text, re.MULTILINE)
    assert block, f"no {key} list"
    return re.findall(r'- "(.*)"', block[1])


class CiScope(unittest.TestCase):
    def test_lists_agree(self):
        full = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
        light = (WORKFLOWS / "ci-light.yml").read_text(encoding="utf-8")
        ignored = yaml_list(full, "paths-ignore")
        self.assertEqual(ignored, yaml_list(light, "paths"))
        self.assertEqual(ignored, re.findall(r"':\(exclude,glob\)(.*?)'", light))

    def test_no_engine_path_is_light(self):
        full = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
        for path in yaml_list(full, "paths-ignore"):
            self.assertTrue(
                path.endswith(".md")
                or path.startswith(("bench/next-opening/", "crates/sekirei-next-*/")),
                path,
            )


if __name__ == "__main__":
    unittest.main()
