# Sekirei — Rust Shogi Engine

**A shogi engine that learns only from its own games.**

[![CI](https://github.com/kent-tokyo/sekirei/actions/workflows/ci.yml/badge.svg)](https://github.com/kent-tokyo/sekirei/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/kent-tokyo/sekirei/branch/main/graph/badge.svg?flag=rust-engine)](https://codecov.io/gh/kent-tokyo/sekirei)
[![Ask DeepWiki](docs/assets/ask-deepwiki.svg)](https://deepwiki.com/kent-tokyo/sekirei)
[![Release](https://img.shields.io/badge/release-v0.5.10-blue)](https://github.com/kent-tokyo/sekirei/releases/tag/v0.5.10)
[![crates.io](https://img.shields.io/crates/v/sekirei.svg)](https://crates.io/crates/sekirei)
[![License](https://img.shields.io/crates/l/sekirei.svg)](#license)

[日本語](README_ja.md)

Sekirei is an open-source shogi (Japanese chess) engine written in Pure Safe Rust,
with an NNUE evaluation taught only by its own self-play. Use it in a shogi GUI (USI), play on Floodgate (CSA),
embed it as a Rust crate or WebAssembly package, or let an AI assistant analyze
positions through MCP. It is experimental. Version `0.5.10`
provides a native USI engine, CSA client, match runner, and browser API.
[Website and browser play](https://sekirei.org/).
Play with the recommended NNUE weight `nn_r9` (a separate release asset);
without a weight file the engine falls back to material evaluation.

## Grown from its own games

Every HalfKP network Sekirei uses, including all recommended weights, descends
from self-play that began with a plain material count. Each generation learned from games played by Sekirei itself,
with an earlier Sekirei network as the teacher. No other engine's evaluations,
no human game records and no published training data are used for training. This is a fixed policy, kept even where tournament rules
allow outside teachers.

The [NNUE lineage](docs/nnue_lineage.md) records the teacher, data and verdict
of each network, and the gaps in the early records. The same rule applies to
opening books; the [development principles](docs/principles.md) (in Japanese)
list what is allowed. The search uses well-known techniques, and other engines
serve only as opponents for measuring strength.

## Pure Safe Rust

The engine and every published crate are written in Rust, with no C or C++ code
and no bindings to C or C++ libraries. Every crate in this repository sets
`unsafe_code = "forbid"`, so the compiler rejects `unsafe` in Sekirei's own code.
CI also rejects dependencies that compile C or C++, including those used only
by tests and benchmarks. Third-party Rust crates such as `rayon` do use
`unsafe` internally.

This covers the engine, not every tool around it. The HalfKP training script
uses Python and PyTorch, and match and release tools use Python; the trainer
and the strength-test runner are being moved to Rust. The browser GUI is
written in TypeScript. None of these is needed to build or run the engine.

## Run the engine

```bash
cargo install sekirei
sekirei
```

Register the executable in a USI-compatible GUI. To run this checkout:

```bash
cargo run --release -p sekirei
```

Send `usi` to list options. For one-worker diagnostics, set `Threads=1`
and `SpecTopN=0`. With `MultiPV=1`, `SearchMode=Auto` uses sequential
search for one worker and Lazy SMP for multiple workers.

For playing strength, use the recommended `nn_r9` weight (attached to the
v0.5.9 release). Install it once with `scripts/install_default_weights.sh`;
the engine then loads it at `isready` without `EvalFile`, with
`FV_SCALE` defaulting to 24, and reports material evaluation when no weight is
found. v0.5.7 looks for the older `nn_r7` file only. For v0.5.6 and earlier, set `EvalFile` and `FV_SCALE=24` yourself.
See [weight setup and evidence](docs/nnue_weights.md) for downloads,
checksums, supported formats, and the scope of its qualification.

## What is available

| Interface | Purpose |
|---|---|
| `sekirei` | USI engine: alpha-beta/PVS, quiescence search, lock-free TT |
| `sekirei` library | One crate for the public libraries: `sekirei::board`, `sekirei::search` and the rest of `sekirei-core`, plus `sekirei::stats`, `sekirei::data` and `sekirei::book` behind features of the same names (`full` enables all three); from the release after v0.5.8 |
| `sekirei-csa` | CSA/Floodgate client |
| `sekirei-match` | Local matches between USI engines |
| `sekirei-train` package | NNUE training; run with `cargo run --release -p sekirei-train -- --help` |
| `sekirei-types` | Colors, pieces, squares and moves, shared by the other crates |
| `sekirei-nnue` | NNUE accumulators, weight loading and quantized inference |
| `sekirei-selfplay` | Self-play training data: `gensfen` generates positions, `halfkp_pack` turns them into HalfKP records |
| `sekirei-verify` | Exhaustive checks of the board primitives against simple reference models (not published) |
| [sekirei-next-opening](crates/sekirei-next-opening/README.md) | Research on opening play after the book ends (not published, not used by the engine) |
| [sekirei-next-eval](crates/sekirei-next-eval/README.md) | Research on evaluation methods beyond the current NNUE (not published, not used by the engine) |
| [sekirei-next-opponent](crates/sekirei-next-opponent/README.md) | Research on opponent modelling and traps (not published, not used by the engine) |
| [sekirei-lab](crates/sekirei-lab/README.md) | Ledger of strength experiments; reads match runs and re-checks their verdicts (not published, not used by the engine) |
| `sekirei-stats` | Paired SPRT and Elo; re-checks a match run against its pair records |
| [sekirei-mcp](docs/mcp.md) | MCP server: lets AI assistants analyze positions, solve mates and list legal moves through the USI engine |
| [sekirei-wasm](crates/sekirei-wasm/README.md) | SFEN, legal moves, bounded single-worker analysis, MultiPV, mate analysis |

Install the browser package with `npm install sekirei-wasm@0.5.10`.
It accepts caller-supplied evaluator bytes and bundles no weights.
Package identity is recorded in the [distribution guide](docs/releases/npm_wasm.md).

To play and analyse in the browser, see the [GUI](gui/README.md).

Opening books require the `opening-book` Cargo feature, `BookFile`, and
`UseBook=true`; no default book is shipped. The optional 27-point entering-king
declaration works at the root. Its rules-aware reference search is not
connected to ordinary USI or parallel search. Experimental search modes and
local diagnostics do not establish playing-strength gains.

## FAQ

**How do I use Sekirei in a shogi GUI?** Run `cargo install sekirei` and register
the binary as a USI engine. See [weight setup](docs/nnue_weights.md).

**Can I call it from my own program?** Yes: the `sekirei` crate (Rust), the
`sekirei-wasm` package (JavaScript), or the USI protocol (any language).

**Can an AI assistant use it?** Yes, through the [MCP server](docs/mcp.md).

**Is it Pure Rust?** The engine and the published crates are, with no `unsafe` of
their own. Some development tools still use Python ([scope](#pure-safe-rust)).

**Was it trained on another engine or on human games?** No. The recommended
networks learn only from Sekirei's own self-play ([lineage](docs/nnue_lineage.md)).

**How strong is it?** Versions are compared by paired SPRT and a fixed
YaneuraOu gauge ([method](docs/strength_testing.md)); no rating against people
or other engines is claimed.

## Build and check

```bash
cargo build --release
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

See [development checks](docs/development.md) for focused tests, coverage,
and release metadata checks. Use the [script index](scripts/README.md) for
matches, training, and operational tools.

## Project status and documentation

Goal: a top finish in the Denryu-sen computer shogi tournament. The cheap
standard strength test (parallel paired SPRT and a fixed YaneuraOu gauge) is in
place, and the first self-play network from it, `nn_r7`, shipped in v0.5.6.
v0.5.7 and v0.5.8 retuned the search with SPSA (+12.7±7.6 and +22.7±10.6 Elo),
v0.5.8 shipped `nn_r8` (+33.9±17.9 Elo over `nn_r7`), and v0.5.9 shipped
`nn_r9`, which beat `nn_r8` by +47.4±22.0 Elo. v0.5.10 keeps `nn_r9` and prunes
more carefully (+43.0±21.0 Elo with `nn_r9`). Current work
(2027-01) improves search, moves shared functions into Sekirei crates and
prepares tournament operation ([WCSC readiness](docs/wcsc_readiness.md)).
Every change that may affect strength is judged by the
[standard strength test](docs/strength_testing.md). The working rules are in
[AGENTS.md](AGENTS.md); earlier plans are summarized in the
[plan review](docs/plans/README.md).

- [Documentation index](DOCUMENTATION.md)
- [Benchmarks and evidence](docs/benchmarks.md)
- [Changelog](CHANGELOG.md)

## License

Source: [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE); retain [NOTICE](NOTICE).
Project-distributed NNUE artifacts have separate terms in
[NNUE-LICENSE.md](NNUE-LICENSE.md). External weights retain their own licenses.
