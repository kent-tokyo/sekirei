//! A root move order and a stopping rule given from outside, compiled only for
//! search experiments.

use std::cell::RefCell;
use std::rc::Rc;

use super::v2::is_tactical;
use crate::board::Board;
use crate::mv::Move;

/// Proposes an order of the root moves it is given, best first.
pub type RootOrderStudy = dyn Fn(&Board, &[Move]) -> Option<Vec<Move>>;

/// Whether to stop after a completed iteration: its depth, the nodes of the
/// whole search so far, the best move and its score.
pub type SoftStopStudy = dyn Fn(u32, u64, Option<Move>, i32) -> bool;

thread_local! {
    static STUDY: RefCell<Option<Rc<RootOrderStudy>>> = const { RefCell::new(None) };
    static STOP: RefCell<Option<Rc<SoftStopStudy>>> = const { RefCell::new(None) };
}

/// Ask `study` for the order of the root moves at the first iteration of every
/// later search on this thread; `None` ends the experiment.
///
/// Only quiet moves change places, and only among themselves: the TT move,
/// captures and pawn promotions stay where they are. The proposal is ignored
/// unless it contains the same moves.
pub fn set_root_order_study(study: Option<Rc<RootOrderStudy>>) {
    STUDY.with(|cell| *cell.borrow_mut() = study);
}

/// The new order, if a study is running and changes anything.
pub(super) fn reorder(board: &Board, ordered: &[Move], tt: Option<Move>) -> Option<Vec<Move>> {
    let study = STUDY.with(|cell| cell.borrow().clone())?;
    let proposal = study(board, ordered)?;
    let same = proposal.len() == ordered.len() && ordered.iter().all(|m| proposal.contains(m));
    if !same {
        return None;
    }
    let free = |m: &Move| Some(*m) != tt && !is_tactical(board, *m);
    let mut quiet = proposal.into_iter().filter(free);
    let moves: Vec<Move> = ordered
        .iter()
        .map(|&m| {
            if free(&m) {
                quiet.next().unwrap_or(m)
            } else {
                m
            }
        })
        .collect();
    (moves != ordered).then_some(moves)
}

/// Ask `study` after every completed iteration of every later search on this
/// thread whether to stop there. It can only stop earlier than the limits of
/// the search; `None` ends the experiment.
pub fn set_soft_stop_study(study: Option<Rc<SoftStopStudy>>) {
    STOP.with(|cell| *cell.borrow_mut() = study);
}

pub(super) fn stops(depth: u32, nodes: u64, best: Option<Move>, score: i32) -> bool {
    let study = STOP.with(|cell| cell.borrow().clone());
    study.is_some_and(|study| study(depth, nodes, best, score))
}
