#!/usr/bin/env python3
"""Write server.json, the MCP Registry entry for a released sekirei MCPB.

    python3 scripts/build_server_json.py out/sekirei-<version>.mcpb > server.json

The entry points at the bundle attached to the GitHub Release of that version
and records its SHA-256, so it must be made from the exact file uploaded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_mcpb  # noqa: E402

SCHEMA = "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
NAME = "io.github.kent-tokyo/sekirei"


def server_json(version: str, digest: str) -> dict:
    return {
        "$schema": SCHEMA,
        "name": NAME,
        "title": "Sekirei Shogi Engine",
        # The registry limits descriptions to 100 characters.
        "description": "Analyze shogi (Japanese chess) positions, solve tsume and list legal moves with Sekirei.",
        "version": version,
        "websiteUrl": "https://kent-tokyo.github.io/sekirei/",
        "repository": {"url": build_mcpb.REPOSITORY, "source": "github"},
        "packages": [
            {
                "registryType": "mcpb",
                "identifier": f"{build_mcpb.REPOSITORY}/releases/download/v{version}/sekirei-{version}.mcpb",
                "fileSha256": digest,
                "transport": {"type": "stdio"},
            }
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path, help="the sekirei-<version>.mcpb to register")
    args = parser.parse_args(argv)
    version = args.bundle.stem.removeprefix("sekirei-")
    if args.bundle.suffix != ".mcpb" or version != build_mcpb.workspace_version():
        raise SystemExit(f"expected sekirei-{build_mcpb.workspace_version()}.mcpb, got {args.bundle.name}")
    print(json.dumps(server_json(version, build_mcpb.sha256(args.bundle)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
