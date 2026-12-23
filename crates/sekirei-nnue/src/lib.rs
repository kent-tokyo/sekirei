//! NNUE evaluation for the Sekirei shogi engine: the incrementally updated
//! accumulators, weight loading and quantized inference. `sekirei-core`
//! re-exports the modules under its own paths.

pub use sekirei_types::{color, piece, square};

pub mod halfkp;
pub mod nnue;
pub mod tunables;
