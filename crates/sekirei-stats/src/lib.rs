//! Strength statistics for matches played as colour-reversed pairs.
//!
//! The standard strength test (`docs/strength_testing.md`) reduces each pair to
//! one win, draw or loss for the engine under test. This crate reads those pair
//! records, estimates Elo, and runs the trinomial SPRT, so a finished or interrupted run can be checked independently of the Python runner
//! that produced it.

pub mod cli;
pub mod elo;
pub mod gate;
pub mod rank;
pub mod records;
pub mod sprt;
pub mod verify;

pub use elo::{Elo, estimate, estimate_paired};
pub use records::{Outcome, PairRecord, PairRecords, Wdl};
pub use sprt::{Sprt, SprtResult, Verdict};

/// Error raised while reading or judging a run.
#[derive(Debug)]
pub struct Error(String);

impl Error {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}
