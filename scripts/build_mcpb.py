#!/usr/bin/env python3
"""Stage an MCP Bundle (MCPB) directory for sekirei-mcp.

The bundle lets Claude Desktop and other MCPB-aware clients install the
Sekirei MCP server without Rust: it holds prebuilt `sekirei-mcp` and `sekirei`
binaries for each platform, the recommended NNUE weight and a `manifest.json`.
Pack the staged directory with the official CLI:

    npx -y @anthropic-ai/mcpb@2.1.2 pack <staging dir> sekirei-<version>.mcpb

Each `--platform NAME=DIR` names a directory that holds `sekirei-mcp` and
`sekirei` (with `.exe` on win32). NAME is a Node.js platform name: darwin,
win32 or linux. The weight is the recommended one (the file the engine looks
for when no EvalFile is set); `--weight` gives a local copy, `--download`
fetches the release asset. Both are checked against the weight card.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import re
import shutil
import stat
import sys
import tempfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/kent-tokyo/sekirei"
PLATFORMS = ("darwin", "win32", "linux")
LICENSE_FILES = ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "NNUE-LICENSE.md")
MANIFEST_VERSION = "0.3"

# Tool names and descriptions shown by the client before the server starts.
# `check_tools` compares the names with the server's tools/list.
TOOLS = (
    ("analyze_position", "Best move, evaluation and principal variation(s) of a shogi position."),
    ("solve_mate", "Look for a forced checkmate (tsume) by the side to move."),
    ("legal_moves", "Validate a position and list its legal moves in USI notation."),
    ("engine_info", "Engine name, version, evaluation file and USI options."),
)


def workspace_version(root: Path = ROOT) -> str:
    package = tomllib.loads((root / "crates/sekirei-mcp/Cargo.toml").read_text())["package"]
    return package["version"]


def default_weight_file(root: Path = ROOT) -> str:
    source = (root / "crates/sekirei-usi/src/default_eval.rs").read_text()
    match = re.search(r'pub const DEFAULT_WEIGHT_FILE: &str = "([^"]+)";', source)
    if not match:
        raise SystemExit("DEFAULT_WEIGHT_FILE not found in default_eval.rs")
    return match.group(1)


def weight_card(weight_file: str, root: Path = ROOT) -> dict:
    for path in sorted((root / "weights").glob("*.json")):
        try:
            card = json.loads(path.read_text())
        except ValueError:
            continue
        artifact = card.get("artifact", {})
        if artifact.get("filename_after_decompression") == weight_file:
            return card
    raise SystemExit(f"no weight card in weights/ for {weight_file}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_weight(card: dict, dest: Path) -> None:
    """Download the release asset, check both hashes and decompress it."""
    artifact = card["artifact"]
    url = f"{REPOSITORY}/releases/download/v{card['release_version']}/{artifact['release_asset']}"
    with tempfile.TemporaryDirectory() as tmp:
        packed = Path(tmp) / artifact["release_asset"]
        with urllib.request.urlopen(url) as response, packed.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha256(packed) != artifact["compressed_sha256"]:
            raise SystemExit(f"{packed.name}: compressed SHA-256 does not match the weight card")
        if artifact.get("compression") != "xz":
            raise SystemExit(f"unsupported compression {artifact.get('compression')!r}")
        with lzma.open(packed) as src, dest.open("wb") as out:
            shutil.copyfileobj(src, out)


def build_manifest(version: str, weight_file: str, platforms: list[str]) -> dict:
    def command(platform: str) -> str:
        exe = ".exe" if platform == "win32" else ""
        return f"${{__dirname}}/server/{platform}/sekirei-mcp{exe}"

    first = platforms[0]
    overrides = {p: {"command": command(p)} for p in platforms if p != first}
    mcp_config = {
        "command": command(first),
        "args": [
            "--option",
            f"EvalFile=${{__dirname}}/server/{weight_file}",
            "--option",
            "Threads=${user_config.threads}",
            "--max-time-ms",
            "${user_config.max_time_ms}",
        ],
        "env": {},
    }
    if overrides:
        mcp_config["platform_overrides"] = overrides
    exe = ".exe" if first == "win32" else ""
    return {
        "manifest_version": MANIFEST_VERSION,
        "name": "sekirei",
        "display_name": "Sekirei Shogi Engine",
        "version": version,
        "description": "Analyze shogi positions, solve tsume and list legal moves with the Sekirei engine.",
        "long_description": (
            "Sekirei is a Pure Safe Rust shogi engine. This bundle runs its USI engine "
            "with the recommended NNUE weight and offers four tools: analyze_position "
            "(best move, evaluation, MultiPV), solve_mate, legal_moves and engine_info. "
            "Positions are `startpos` or an SFEN plus USI moves. Everything runs on your "
            "computer; nothing is sent to a network service.\n\n"
            "Source code: MIT OR Apache-2.0. NNUE weight "
            f"`{weight_file}`: CC BY 4.0 (see NNUE-LICENSE.md in the bundle)."
        ),
        "author": {"name": "Kentaro Tanabe", "url": REPOSITORY},
        "repository": {"type": "git", "url": REPOSITORY},
        "homepage": REPOSITORY,
        "documentation": f"{REPOSITORY}/blob/main/docs/mcp.md",
        "support": f"{REPOSITORY}/issues",
        "license": "MIT OR Apache-2.0",
        "keywords": ["shogi", "将棋", "engine", "usi", "tsume", "sfen"],
        "server": {
            "type": "binary",
            "entry_point": f"server/{first}/sekirei-mcp{exe}",
            "mcp_config": mcp_config,
        },
        "tools": [{"name": n, "description": d} for n, d in TOOLS],
        "compatibility": {"platforms": platforms},
        "user_config": {
            "threads": {
                "type": "number",
                "title": "Search threads",
                "description": "Threads the engine searches with. 0 uses every CPU core.",
                "default": 0,
                "min": 0,
                "max": 512,
                "required": False,
            },
            "max_time_ms": {
                "type": "number",
                "title": "Longest search (ms)",
                "description": "Upper bound on the time of any one search a client may request.",
                "default": 60000,
                "min": 1000,
                "max": 600000,
                "required": False,
            },
        },
    }


def stage(
    out: Path,
    platform_dirs: dict[str, Path],
    weight: Path,
    weight_file: str,
    version: str,
    root: Path = ROOT,
) -> dict:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    platforms = [p for p in PLATFORMS if p in platform_dirs]
    if not platforms:
        raise SystemExit("give at least one --platform")
    server = out / "server"
    for platform in platforms:
        exe = ".exe" if platform == "win32" else ""
        target = server / platform
        target.mkdir(parents=True)
        for name in ("sekirei-mcp", "sekirei"):
            src = platform_dirs[platform] / f"{name}{exe}"
            if not src.is_file():
                raise SystemExit(f"missing {src}")
            dst = target / src.name
            shutil.copyfile(src, dst)
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    shutil.copyfile(weight, server / weight_file)
    for name in LICENSE_FILES:
        shutil.copyfile(root / name, out / name)
    manifest = build_manifest(version, weight_file, platforms)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def check_tools(server_binary: Path) -> None:
    """Fail when the binary's tools/list disagrees with TOOLS."""
    import subprocess

    request = '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n'
    completed = subprocess.run(
        [str(server_binary)], input=request, capture_output=True, text=True, timeout=30, check=True
    )
    names = [t["name"] for t in json.loads(completed.stdout.splitlines()[0])["result"]["tools"]]
    expected = [n for n, _ in TOOLS]
    if names != expected:
        raise SystemExit(f"manifest tools {expected} differ from the server's {names}")


def parse_platform(raw: str) -> tuple[str, Path]:
    name, sep, path = raw.partition("=")
    if not sep or name not in PLATFORMS:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR with NAME in {PLATFORMS}, got {raw!r}")
    return name, Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="empty staging directory to fill")
    parser.add_argument("--platform", type=parse_platform, action="append", default=[], metavar="NAME=DIR")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weight", type=Path, help="local copy of the recommended weight (.bin)")
    source.add_argument("--download", action="store_true", help="download the weight from its release")
    parser.add_argument("--check-tools", type=Path, metavar="SEKIREI_MCP",
                        help="compare the manifest's tools with this runnable binary")
    args = parser.parse_args(argv)

    version = workspace_version()
    weight_file = default_weight_file()
    card = weight_card(weight_file)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        weight = args.weight
        if args.download:
            weight = Path(tmp) / weight_file
            fetch_weight(card, weight)
        if sha256(weight) != card["artifact"]["sha256"]:
            raise SystemExit(f"{weight}: SHA-256 does not match weights card for {weight_file}")
        manifest = stage(args.out, dict(args.platform), weight, weight_file, version)
    if args.check_tools:
        check_tools(args.check_tools)
    print(f"staged MCPB {manifest['name']} {version} ({', '.join(manifest['compatibility']['platforms'])}) "
          f"with {weight_file} in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
