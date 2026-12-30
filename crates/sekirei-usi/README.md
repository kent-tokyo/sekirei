# sekirei

A shogi engine that speaks USI, with NNUE evaluation, and a library that brings
the Sekirei crates together.

```bash
cargo install sekirei   # the USI engine; register the binary in a shogi GUI
cargo add sekirei       # the library
```

```rust
use sekirei::{board::Board, movegen::generate_legal_moves};

let mut board = Board::startpos();
assert_eq!(generate_legal_moves(&mut board).len(), 30);
```

Library features (off by default): `stats`, `data`, `book`, `full`.

Without a network weight file the engine uses material evaluation and plays
much weaker. See
[weight setup](https://github.com/kent-tokyo/sekirei/blob/main/docs/nnue_weights.md).

Rust製の将棋エンジン(USI対応、NNUE評価)と、Sekireiの各クレートをまとめたライブラリです。

Part of [Sekirei](https://github.com/kent-tokyo/sekirei), a shogi (Japanese
chess) engine written in safe Rust. [Website](https://kent-tokyo.github.io/sekirei/) ·
[API documentation](https://docs.rs/sekirei) ·
[Source](https://github.com/kent-tokyo/sekirei)

License: MIT OR Apache-2.0.
