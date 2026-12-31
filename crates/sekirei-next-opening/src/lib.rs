//! Research on how Sekirei plays once it leaves the opening book.
//!
//! Phase 0 only measures. A study program replays games, records the root move
//! order and every iteration of a short and a long search ([`trace`]), and
//! [`metrics`] counts which moves the short search missed and why. The engine
//! does not link this crate.

#![forbid(unsafe_code)]

pub mod bench;
pub mod book;
pub mod metrics;
pub mod split;
pub mod strategy;
pub mod trace;
