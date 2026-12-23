//! A statistical opening book: how often each move was played from a position
//! and how it scored, ranked into a prior.
//!
//! The book is JSONL: a header line naming the producer and its settings, then
//! one line per position. Books written by `lineprior` 0.12 (with a header, a
//! fingerprint-only header or none) load too.
//!
//! Since schema version 2 a position is keyed by its SFEN without the move
//! number (see [`position_key`]), so transpositions share their statistics.
//! Older books are still looked up by the exact string they were written with.

mod build;
mod file;

pub use build::{BuildConfig, Builder, Outcome, Record, build};
pub use file::{Book, Header, load, save};

/// Version written into the books this crate saves.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

use serde::{Deserialize, Serialize};

/// One candidate move of a position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Action {
    /// The move.
    pub action: String,
    /// Times it was played.
    pub count: u64,
    /// Sum of the weights of those plays.
    pub weighted_count: f64,
    /// Share of decided games won, draws counting half.
    pub success_rate: Option<f64>,
    /// Mean score of the plays that have one.
    pub mean_score: Option<f64>,
    /// Probability-like ranking weight among the position's candidates.
    pub prior: f64,
    /// Sample-size confidence in `[0, 1]`.
    pub confidence: f64,
}

/// The position part of an SFEN: board, side to move and hands, without the
/// trailing move number. Strings that do not look like a four-field SFEN are
/// returned unchanged.
pub fn position_key(state: &str) -> &str {
    match state.rsplit_once(' ') {
        Some((key, ply)) if key.split(' ').count() == 3 && ply.parse::<u32>().is_ok() => key,
        _ => state,
    }
}

/// Highest prior first, then by move.
fn rank(left: &Action, right: &Action) -> std::cmp::Ordering {
    right
        .prior
        .partial_cmp(&left.prior)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| left.action.cmp(&right.action))
}
