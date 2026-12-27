//! Sekirei, a shogi engine in safe Rust: one crate that brings in the public
//! libraries of the Sekirei workspace.
//!
//! The modules of `sekirei-core` (board, move generation, search, evaluation,
//! mate search, SFEN and USI notation) are available directly under this crate.
//! The other libraries are behind Cargo features, all off by default:
//!
//! | Feature | Module | Crate |
//! |---|---|---|
//! | `stats` | `sekirei::stats` | `sekirei-stats`: Elo and paired SPRT |
//! | `data` | `sekirei::data` | `sekirei-data`: training position records |
//! | `book` | `sekirei::book` | `sekirei-book`: statistical opening book |
//! | `full` | all of the above | |
//!
//! ```
//! use sekirei::{board::Board, movegen::generate_legal_moves, sfen::move_to_usi};
//!
//! let mut board = Board::startpos();
//! let moves = generate_legal_moves(&mut board);
//! assert_eq!(moves.len(), 30);
//! assert!(moves.iter().any(|&m| move_to_usi(m) == "7g7f"));
//! ```
//!
//! The same package builds the `sekirei` USI engine
//! (`cargo install sekirei`). The `opening-book` feature belongs to that
//! binary; use `book` for the library.

#![cfg_attr(docsrs, feature(doc_cfg))]

#[doc(inline)]
pub use sekirei_core::*;

/// Opening book statistics (`sekirei-book`).
#[cfg(feature = "book")]
pub use sekirei_book as book;
/// Training position records (`sekirei-data`).
#[cfg(feature = "data")]
pub use sekirei_data as data;
/// Strength statistics for matches (`sekirei-stats`).
#[cfg(feature = "stats")]
pub use sekirei_stats as stats;
