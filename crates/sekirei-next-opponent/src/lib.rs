//! Research on reading the opponent: which moves look good to a short search
//! and turn out to lose with a long one.
//!
//! Nothing here is linked into the engine; engines are driven over USI. Phase 0
//! searches each position of a suite with a ladder of node budgets, then
//! searches the position after every chosen move with one larger budget:
//!
//! - [`record`] is the suite and the JSON Lines record of one search,
//! - [`usi`] drives an engine,
//! - [`summary`] says from which budget on a position is no longer misplayed.
//!
//! Phase 1 uses the same ladder the other way round: [`estimate`] guesses a
//! hidden opponent's node budget from its moves.

#![forbid(unsafe_code)]

pub mod estimate;
pub mod record;
pub mod summary;
pub mod usi;
