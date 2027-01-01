//! A ledger of Sekirei's strength experiments.
//!
//! It reads the runner's `summary.json` and `pairs.jsonl`, never writes to
//! them, and checks every verdict with [`sekirei_stats::verify`]. It does not
//! judge strength itself, and it sends, publishes and deletes nothing.
#![forbid(unsafe_code)]

pub mod cli;
pub mod guard;
pub mod plan;
pub mod report;
pub mod run;
pub mod store;

/// An error with a message a person can act on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl Error {
    /// Makes an error from any text.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Attaches the path to an I/O error.
pub(crate) fn at(path: &std::path::Path) -> impl FnOnce(std::io::Error) -> Error + '_ {
    move |e| Error::new(format!("{}: {e}", path.display()))
}
