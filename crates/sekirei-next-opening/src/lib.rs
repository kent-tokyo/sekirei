//! Research on how Sekirei plays once it leaves the opening book.
//!
//! Phase 0 replays games, records the root move order and every iteration of a
//! short and a long search ([`trace`]), and counts which moves the short search
//! missed and why ([`metrics`]). Phase 1 fixes a benchmark ([`mod@bench`]) with
//! leak-free splits ([`split`]). Phase 2 ranks the legal moves of a position
//! ([`rank`]) with a small model ([`model`]) of cheap features ([`features`]).
//! Phase 4 reviews the moves of an opening book ([`review`]).
//! Phase 5 predicts what a position is worth many plies later ([`horizon`]).
//! Phase 6 groups what a side does over several moves into plans ([`plan`]).
//! Phase 8 keeps every new idea with what speaks against it ([`ledger`]).
//! The engine does not link this crate.

#![forbid(unsafe_code)]

pub mod bench;
pub mod book;
pub mod features;
pub mod guess;
pub mod horizon;
pub mod ledger;
pub mod metrics;
pub mod model;
pub mod plan;
pub mod rank;
pub mod review;
pub mod split;
pub mod strategy;
pub mod trace;
pub mod train;
