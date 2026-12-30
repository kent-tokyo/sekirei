# MCP server (`sekirei-mcp`)

`sekirei-mcp` lets an AI assistant that speaks the
[Model Context Protocol](https://modelcontextprotocol.io/) (Claude Desktop,
Claude Code and other MCP clients) analyze shogi positions with Sekirei.

It is a stdio MCP server. It starts the normal `sekirei` USI engine as a child
process and talks USI to it, so analysis uses the same search, options and
evaluation file as the engine in a GUI. It adds no search code of its own and
is not used in tournament play.

## Install without Rust (MCPB)

The MCP Bundle `sekirei-<version>.mcpb` holds prebuilt `sekirei-mcp` and
`sekirei` binaries for macOS (Apple silicon and Intel), Windows (x86-64) and
Linux (x86-64), the recommended NNUE weight and a `manifest.json`. It needs no
Rust, Node.js or Python.

1. Download `sekirei-<version>.mcpb` (from a GitHub Release, or the
   `sekirei-<version>-mcpb` artifact of the `MCP bundle` workflow).
2. Open it with Claude Desktop (double-click, or drag it onto
   Settings → Extensions) and choose Install.
3. Optionally set *Search threads* (0 uses every core) and *Longest search*.

`engine_info` reports `evaluator.kind: "nnue"` and the bundled weight's path
once the engine runs. The binaries are not code-signed; if macOS refuses to
run them, use the build from source below.

The bundle is made by `.github/workflows/mcpb.yml`, which runs
`scripts/build_mcpb.py` (downloads the recommended weight from its release and
checks it against its card in `weights/`) and the official
`@anthropic-ai/mcpb` CLI (`validate`, `pack`). To build one locally from
binaries you already have:

```sh
python3 scripts/build_mcpb.py --out stage --download \
  --platform darwin=target/release --check-tools target/release/sekirei-mcp
npx -y @anthropic-ai/mcpb@2.1.2 pack stage sekirei.mcpb
```

The same run then lists that release in the official
[MCP Registry](https://registry.modelcontextprotocol.io/) as
`io.github.kent-tokyo/sekirei` (`scripts/build_server_json.py`). The first
release listed will be the one after v0.5.9.

## Build from source

```sh
cargo build --release -p sekirei -p sekirei-mcp
```

Both binaries land in `target/release/`. `sekirei-mcp` finds the engine in this
order: `--engine PATH`, the `SEKIREI_ENGINE` environment variable, a `sekirei`
binary in the same directory, then `sekirei` on `PATH`.

The engine loads the recommended network as described in
[NNUE weights](nnue_weights.md) (`scripts/install_default_weights.sh`). To pick
a file explicitly, pass it as a USI option:

```sh
sekirei-mcp --option EvalFile=/path/to/sekirei-halfkp-r9-v0.5.9.bin --option Threads=4
```

| Argument | Meaning |
|---|---|
| `--engine PATH` | USI engine to run |
| `--option NAME=VALUE` | `setoption` sent once at start-up (repeatable) |
| `--max-time-ms MS` | Longest single search a client may request (default 60000) |

## Client setup

Claude Code:

```sh
claude mcp add sekirei -- /path/to/sekirei/target/release/sekirei-mcp
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "sekirei": {
      "command": "/path/to/sekirei/target/release/sekirei-mcp",
      "args": ["--option", "Threads=4"]
    }
  }
}
```

## Tools

Every tool that takes a position accepts `position` (`startpos`, the default,
or an SFEN with or without a leading `sfen `) and `moves`, a list of USI moves
played from it. The server checks the position and every move with
`sekirei-core` before anything is sent to the engine.

| Tool | Arguments | Returns |
|---|---|---|
| `analyze_position` | `movetime_ms`, `depth`, `nodes`, `multipv` (1–16) | `bestmove`, `ponder`, and per candidate: depth, score (`cp` or `mate`, side to move's view), nodes, time and PV |
| `solve_mate` | `time_ms` (default 5000) | `result`: `mate` with the moves, `no_mate` when proven, or `unknown` on time-out (USI `go mate`) |
| `legal_moves` | none | SFEN, side to move, check state and every legal move; does not start the engine |
| `engine_info` | none | engine `id`, evaluator (`nnue` with its file, or `material`), start-up messages, USI options and server limits |

The engine keeps what it learned while one game is analyzed move by move. It
is told to start a new game before a position that does not follow from the
last one, so the order of unrelated analyses does not change their results.

Without a limit, `analyze_position` searches for one second. A depth or node
search is stopped at `--max-time-ms`; the result then has
`stopped_at_time_limit: true`.

## Protocol notes

- Transport: stdio, one JSON-RPC 2.0 message per line. Batches are rejected.
- Protocol versions: 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05.
- On Windows the engine is started without a console window.
- Requests are handled one at a time. The engine starts on the first tool call
  that needs it and is restarted if it exits.
- Dependencies are `sekirei-core` and `serde_json`, both already used by the
  tournament binaries.
