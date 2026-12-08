//! Mate in three for interior search nodes.
//!
//! The main search already ends a node on a mate in one. This adds the next
//! odd length: a check after which every legal reply allows a mate in one.
//! It is exact in one direction only. A returned move is a proven mate (the
//! final step uses [`mate_in_one`], which never reports a false mate), but
//! `None` does not prove that no mate in three exists, because that
//! mate-in-one finder skips distant slider and discovered checks.
//!
//! Moves are made without evaluator updates and are all undone before
//! returning, so the board, its hash and its NNUE accumulators are unchanged.

use crate::board::Board;
use crate::mate::legal_checks;
use crate::movegen::{MoveBuffer, is_in_check, mate_in_one};
use crate::mv::Move;

use super::SearchHistory;

/// A proven forced mate by the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Mate3 {
    /// The first (checking) move.
    pub(super) mv: Move,
    /// Plies to mate: 1 or 3.
    pub(super) plies: u32,
}

/// Search every legal check for a mate in one or three. Lines that run into
/// a repetition, and replies that give check back, are treated as not mated.
pub(super) fn mate_in_three(board: &mut Board, history: &SearchHistory<'_>) -> Option<Mate3> {
    let us = board.side_to_move;
    if is_in_check(board, us) {
        return None;
    }
    let checks = legal_checks(board);
    for &check in &checks {
        let tok = board.do_move_without_eval(check);
        let after_check = history.after_move(board.hash(), us, true);
        let found = if after_check.outcome_at_current_position().is_some() {
            None
        } else {
            let replies = MoveBuffer::legal_with_in_check(board, true);
            if replies.as_slice().is_empty() {
                // `legal_checks` already rejects an illegal pawn-drop mate.
                Some(1)
            } else {
                every_reply_mated(board, &after_check, replies.as_slice()).then_some(3)
            }
        };
        board.undo_move_without_eval(tok);
        if let Some(plies) = found {
            return Some(Mate3 { mv: check, plies });
        }
    }
    None
}

fn every_reply_mated(board: &mut Board, history: &SearchHistory<'_>, replies: &[Move]) -> bool {
    let them = board.side_to_move;
    for &reply in replies {
        let tok = board.do_move_without_eval(reply);
        let counter_check = is_in_check(board, them.flip());
        let mated = !counter_check
            && history
                .after_move(board.hash(), them, false)
                .outcome_at_current_position()
                .is_none()
            && mate_in_one(board).is_some();
        board.undo_move_without_eval(tok);
        if !mated {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfen::PositionHistory;

    fn probe(sfen: &str) -> Option<Mate3> {
        let mut board = Board::from_sfen(sfen).unwrap();
        let before = board.clone();
        let game = PositionHistory::initial(board.hash());
        let history = SearchHistory::root(&game);
        let result = mate_in_three(&mut board, &history);
        assert_eq!(board.hash(), before.hash());
        assert_eq!(
            crate::sfen::board_to_sfen(&board),
            crate::sfen::board_to_sfen(&before)
        );
        result
    }

    #[test]
    fn finds_a_mate_in_one() {
        let found = probe("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
        assert_eq!(found.plies, 1);
    }

    #[test]
    fn finds_a_mate_in_three() {
        // Mate in three by bounded analysis; no mate in one.
        let found = probe("8k/9/8P/9/9/9/9/9/K8 b RS 1").unwrap();
        assert_eq!(found.plies, 3);
    }

    #[test]
    fn no_mate_in_three_when_the_shortest_is_five() {
        assert_eq!(probe("8k/9/9/9/9/9/9/9/K8 b RGG 1"), None);
    }

    #[test]
    fn no_mate_from_the_start_position() {
        assert_eq!(
            probe("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"),
            None
        );
    }
}
