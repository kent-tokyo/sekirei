//! `Move` (from `sekirei-types`) and the undo token of `Board::do_move`.

use crate::piece::Piece;
use crate::square::Square;

pub use sekirei_types::mv::Move;

/// Opaque token returned by `Board::do_move`; passed to `Board::undo_move` to restore position
#[derive(Clone, Copy, Debug)]
pub struct MoveToken {
    pub(crate) from: Option<Square>,
    pub(crate) to: Square,
    pub(crate) moved: Piece,            // piece before promotion
    pub(crate) captured: Option<Piece>, // piece that was on `to`, if any
    pub(crate) promoted: bool,
    pub(crate) prev_hash: u64, // Zobrist hash before this move (restored on undo)
}

impl MoveToken {
    /// Origin, destination, moved piece, captured piece and promotion flag,
    /// for the accumulator tests in `sekirei-nnue`.
    #[doc(hidden)]
    pub fn parts(&self) -> (Option<Square>, Square, Piece, Option<Piece>, bool) {
        (self.from, self.to, self.moved, self.captured, self.promoted)
    }
}
