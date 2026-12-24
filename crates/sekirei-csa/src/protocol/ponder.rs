//! Searching on the opponent's time, to fill the transposition table.
//!
//! CSA has no ponder command, so nothing is sent: the search only leaves its
//! results in the table for our next move.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use sekirei_core::{
    board::Board,
    lazy_smp::LazySmpSearcher,
    movegen::generate_legal_moves,
    mv::Move,
    search::{RECURSIVE_SEARCH_STACK_BYTES, SearchConfig},
    sfen::PositionHistory,
};

use crate::moves::do_move_with_history;

/// A search running while the opponent thinks. Dropping it stops the search
/// and waits for it, so it never overlaps our own search.
pub(super) struct Ponder {
    abort: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Ponder {
    /// Search the position after `predicted`, or the current one (opponent to
    /// move) when there is no legal prediction.
    pub(super) fn start(
        searcher: &Arc<LazySmpSearcher>,
        board: &Board,
        history: &PositionHistory,
        predicted: Option<Move>,
        max_depth: u32,
    ) -> Self {
        let mut board = board.clone();
        let mut history = history.clone();
        if let Some(m) = predicted
            && generate_legal_moves(&mut board).contains(&m)
        {
            do_move_with_history(&mut board, &mut history, m);
        }
        // Re-arm before spawning: a stop requested from here on is kept.
        searcher.reset_abort_flag();
        searcher.new_search();
        let abort = searcher.abort_flag();
        let searcher = Arc::clone(searcher);
        let config = SearchConfig {
            max_depth,
            time_limit: None,
            node_limit: None,
            soft_limit: None,
            multi_pv: 1,
        };
        // A failed spawn only costs the pondering.
        let thread = std::thread::Builder::new()
            .name("csa-ponder".into())
            .stack_size(RECURSIVE_SEARCH_STACK_BYTES)
            .spawn(move || {
                searcher.search_with_history(&board, config, &history);
            })
            .map_err(|error| sekirei_core::elog!("[csa] ponder not started: {error}"))
            .ok();
        Self { abort, thread }
    }
}

impl Drop for Ponder {
    fn drop(&mut self) {
        self.abort.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            sekirei_core::elog!("[csa] ponder search panicked");
        }
    }
}
