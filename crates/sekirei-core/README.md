# sekirei-core

The engine library: board representation, legal move generation, alpha-beta
search, mate search, NNUE evaluation and SFEN/USI notation.

```rust
use sekirei_core::{board::Board, movegen::generate_legal_moves, sfen::move_to_usi};

let mut board = Board::startpos();
let moves = generate_legal_moves(&mut board);
assert!(moves.iter().any(|&m| move_to_usi(m) == "7g7f"));
```

将棋の合法手生成、探索、詰み探索、NNUE評価、SFEN/USI表記を扱うライブラリです。

Part of [Sekirei](https://github.com/kent-tokyo/sekirei), a shogi (Japanese
chess) engine written in safe Rust. [Website](https://kent-tokyo.github.io/sekirei/) ·
[API documentation](https://docs.rs/sekirei-core) ·
[Source](https://github.com/kent-tokyo/sekirei)

License: MIT OR Apache-2.0.
