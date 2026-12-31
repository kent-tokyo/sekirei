//! Reordering a given list of moves. No move is added or dropped.

use crate::features::{Board, Mv};
use crate::model::Model;

/// Why a list was left as it was.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Unchanged {
    /// Fewer than two moves.
    NothingToOrder,
    /// The position or a move could not be read.
    Unreadable,
    /// The model returned a score that is not finite.
    NotFinite,
}

/// Indexes of `moves`, best first. Moves with equal scores keep their order.
pub fn order(model: &Model, board: &Board, moves: &[Mv]) -> Result<Vec<usize>, Unchanged> {
    if moves.len() < 2 {
        return Err(Unchanged::NothingToOrder);
    }
    let scores = model.scores(board, moves);
    if !scores.iter().all(|s| s.is_finite()) {
        return Err(Unchanged::NotFinite);
    }
    let mut order: Vec<usize> = (0..moves.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    Ok(order)
}

/// Reorder USI moves in place. On an error the list stays as it was.
pub fn reorder(
    model: &Model,
    sfen: &str,
    last_move: Option<&str>,
    ply: u32,
    moves: &mut [String],
) -> Result<(), Unchanged> {
    let board = Board::new(sfen, last_move, ply).ok_or(Unchanged::Unreadable)?;
    let parsed: Option<Vec<Mv>> = moves.iter().map(|usi| board.parse(usi)).collect();
    let order = order(model, &board, &parsed.ok_or(Unchanged::Unreadable)?)?;
    let mut sorted: Vec<String> = order
        .iter()
        .map(|&i| std::mem::take(&mut moves[i]))
        .collect();
    moves.swap_with_slice(&mut sorted);
    Ok(())
}
