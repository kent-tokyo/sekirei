//! Command-line pieces of the binary, split out of `main.rs`.

mod args;
mod gate;
mod pairs;
mod play;
mod records;
mod run_match;
mod summary;

pub(crate) use args::*;
pub(crate) use gate::*;
pub(crate) use pairs::run_pairs;
pub(crate) use play::*;
pub(crate) use records::*;
pub(crate) use run_match::*;
pub(crate) use summary::*;
