//! Command-line pieces of the binary, split out of `main.rs`.

mod args;
mod checkpoints;
mod diag;
mod inputs;
mod provenance;
mod ranking;
mod run_games;
mod run_positions;
mod run_ranking;
mod training;

pub(crate) use args::*;
pub(crate) use checkpoints::*;
pub(crate) use diag::*;
pub(crate) use inputs::*;
pub(crate) use provenance::*;
pub(crate) use ranking::*;
pub(crate) use run_games::*;
pub(crate) use run_positions::*;
pub(crate) use run_ranking::*;
pub(crate) use training::*;
