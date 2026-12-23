//! Command-line pieces of the binary, split out of `main.rs`.

mod args;
mod checkpoints;
mod diag;
mod inputs;
mod provenance;
mod ranking;

pub(crate) use args::*;
pub(crate) use checkpoints::*;
pub(crate) use diag::*;
pub(crate) use inputs::*;
pub(crate) use provenance::*;
pub(crate) use ranking::*;
