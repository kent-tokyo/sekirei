#!/usr/bin/env python3
"""Tests for scripts/build_mcpb.py."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_mcpb  # noqa: E402
import build_server_json  # noqa: E402


class ManifestTests(unittest.TestCase):
    def test_manifest_runs_the_platform_binary_with_the_bundled_weight(self):
        manifest = build_mcpb.build_manifest("1.2.3", "nn.bin", ["darwin", "win32", "linux"])
        self.assertEqual(manifest["manifest_version"], "0.3")
        self.assertEqual(manifest["version"], "1.2.3")
        server = manifest["server"]
        self.assertEqual(server["type"], "binary")
        self.assertEqual(server["entry_point"], "server/darwin/sekirei-mcp")
        config = server["mcp_config"]
        self.assertEqual(config["command"], "${__dirname}/server/darwin/sekirei-mcp")
        self.assertEqual(
            config["platform_overrides"]["win32"]["command"],
            "${__dirname}/server/win32/sekirei-mcp.exe",
        )
        self.assertIn("EvalFile=${__dirname}/server/nn.bin", config["args"])
        for key in manifest["user_config"]:
            self.assertTrue(any(f"${{user_config.{key}}}" in a for a in config["args"]), key)
        self.assertEqual(manifest["compatibility"]["platforms"], ["darwin", "win32", "linux"])
        self.assertEqual(
            [t["name"] for t in manifest["tools"]],
            ["analyze_position", "solve_mate", "legal_moves", "engine_info"],
        )

    def test_single_platform_has_no_overrides(self):
        manifest = build_mcpb.build_manifest("1.0.0", "nn.bin", ["win32"])
        config = manifest["server"]["mcp_config"]
        self.assertNotIn("platform_overrides", config)
        self.assertEqual(manifest["server"]["entry_point"], "server/win32/sekirei-mcp.exe")

    def test_repository_defaults_resolve(self):
        weight = build_mcpb.default_weight_file()
        card = build_mcpb.weight_card(weight)
        self.assertEqual(card["artifact"]["filename_after_decompression"], weight)
        self.assertRegex(build_mcpb.workspace_version(), r"^\d+\.\d+\.\d+$")


class StageTests(unittest.TestCase):
    def test_stage_copies_binaries_weight_and_licenses(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bins = tmp / "bins"
            bins.mkdir()
            for name in ("sekirei-mcp.exe", "sekirei.exe"):
                (bins / name).write_bytes(b"x")
            weight = tmp / "w.bin"
            weight.write_bytes(b"weights")
            out = tmp / "stage"
            build_mcpb.stage(out, {"win32": bins}, weight, "nn.bin", "0.0.1")
            self.assertTrue((out / "server/win32/sekirei-mcp.exe").is_file())
            self.assertTrue(os.access(out / "server/win32/sekirei.exe", os.X_OK))
            self.assertEqual((out / "server/nn.bin").read_bytes(), b"weights")
            for name in build_mcpb.LICENSE_FILES:
                self.assertTrue((out / name).is_file(), name)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["version"], "0.0.1")
            with self.assertRaises(SystemExit):
                build_mcpb.stage(out, {"win32": bins}, weight, "nn.bin", "0.0.1")

    def test_missing_binary_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            weight = tmp / "w.bin"
            weight.write_bytes(b"w")
            with self.assertRaises(SystemExit):
                build_mcpb.stage(tmp / "stage", {"linux": tmp}, weight, "nn.bin", "0.0.1")

    def test_weight_hash_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            weight = tmp / "w.bin"
            weight.write_bytes(b"not the weight")
            self.assertNotEqual(
                hashlib.sha256(weight.read_bytes()).hexdigest(),
                build_mcpb.weight_card(build_mcpb.default_weight_file())["artifact"]["sha256"],
            )
            with self.assertRaises(SystemExit):
                build_mcpb.main(["--out", str(tmp / "stage"), "--platform", f"linux={tmp}",
                                 "--weight", str(weight)])

    def test_platform_argument(self):
        self.assertEqual(build_mcpb.parse_platform("linux=/x"), ("linux", Path("/x")))
        for bad in ("macos=/x", "linux"):
            with self.assertRaises(Exception):
                build_mcpb.parse_platform(bad)


class ServerJsonTests(unittest.TestCase):
    def test_entry_points_at_the_release_bundle(self):
        entry = build_server_json.server_json("1.2.3", "ab" * 32)
        self.assertEqual(entry["name"], "io.github.kent-tokyo/sekirei")
        self.assertLessEqual(len(entry["description"]), 100)
        package = entry["packages"][0]
        self.assertTrue(package["identifier"].endswith("/releases/download/v1.2.3/sekirei-1.2.3.mcpb"))
        self.assertEqual(package["fileSha256"], "ab" * 32)

    def test_rejects_a_bundle_of_another_version(self):
        with self.assertRaises(SystemExit):
            build_server_json.main(["sekirei-0.0.0.mcpb"])


if __name__ == "__main__":
    unittest.main()
