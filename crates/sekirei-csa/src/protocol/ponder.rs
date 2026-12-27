//! Searching on the opponent's time without sending anything to the server.
//!
//! A legal match transfers the running search to our turn. Dropping a missed
//! prediction or ending the game cancels and joins the worker.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use sekirei_core::{
    board::Board,
    lazy_smp::LazySmpSearcher,
    movegen::generate_legal_moves,
    mv::Move,
    search::{DeferredSoftLimit, RECURSIVE_SEARCH_STACK_BYTES, SearchConfig, SearchInfo},
    sfen::PositionHistory,
};

use crate::moves::do_move_with_history;

/// A search running while the opponent thinks. Dropping it stops the search
/// and waits for it, so it never overlaps our own search.
pub(super) struct Ponder {
    abort: Arc<AtomicBool>,
    predicted: Option<Move>,
    soft_clock: Arc<DeferredSoftLimit>,
    result: mpsc::Receiver<SearchInfo>,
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
        let predicted = predicted.filter(|m| generate_legal_moves(&mut board).contains(m));
        if let Some(m) = predicted {
            do_move_with_history(&mut board, &mut history, m);
        }
        // Re-arm before spawning: a stop requested from here on is kept.
        searcher.reset_abort_flag();
        searcher.new_search();
        let abort = searcher.abort_flag();
        let searcher = Arc::clone(searcher);
        let soft_clock = Arc::new(DeferredSoftLimit::default());
        let worker_clock = Arc::clone(&soft_clock);
        let (send, result) = mpsc::channel();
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
                if let Some((group, _, _)) = searcher.try_search_with_history_and_soft_clock(
                    &board,
                    config,
                    &history,
                    Some(&worker_clock),
                ) {
                    let mut info = group.result;
                    info.nodes = group.total_nodes;
                    send.send(info).ok();
                }
            })
            .map_err(|error| sekirei_core::elog!("[csa] ponder not started: {error}"))
            .ok();
        Self {
            abort,
            predicted,
            soft_clock,
            result,
            thread,
        }
    }

    pub(super) fn matches(&self, observed: Move) -> bool {
        self.predicted == Some(observed)
    }

    /// The caller already matched the legal reply. Both limits begin when that
    /// reply arrived, even if game bookkeeping has consumed part of the turn.
    pub(super) fn finish_for_turn(
        self,
        received_at: Instant,
        hard: Duration,
        soft: Option<Duration>,
    ) -> Option<SearchInfo> {
        if let Some(limit) = soft {
            self.soft_clock.start_at(received_at, limit);
        }
        let remaining = hard.saturating_sub(received_at.elapsed());
        let (info, time_expired) = match self.result.recv_timeout(remaining) {
            Ok(info) => (Some(info), false),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.abort.store(true, Ordering::Relaxed);
                (self.result.recv().ok(), true)
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => (None, false),
        };
        drop(self);
        info.map(|mut info| {
            info.elapsed = received_at.elapsed();
            if time_expired && info.abort_reason == "external_stop" {
                info.abort_reason = "budget";
            }
            info
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use sekirei_core::{lazy_smp::LAZY_DEFAULT_FLAGS, sfen::move_from_usi, tt::Tt};

    #[test]
    fn matched_ponder_finishes_the_same_generation_when_the_turn_clock_expires() {
        let tt = Tt::new(1);
        let searcher = Arc::new(LazySmpSearcher::with_flags_and_hash_mb(
            tt.clone(),
            1,
            LAZY_DEFAULT_FLAGS,
            1,
        ));
        let mut board = Board::startpos();
        let mut history = PositionHistory::initial(board.hash());
        let predicted = move_from_usi("7g7f", &board).unwrap();
        let other = move_from_usi("2g2f", &board).unwrap();
        let before = tt.search_count();
        let ponder = Ponder::start(&searcher, &board, &history, Some(predicted), 50);
        assert!(ponder.matches(predicted));
        assert!(!ponder.matches(other));
        do_move_with_history(&mut board, &mut history, predicted);

        let deadline = Instant::now() + Duration::from_secs(10);
        while tt.probe(board.hash()).is_none() {
            assert!(Instant::now() < deadline, "ponder made no root progress");
            std::thread::yield_now();
        }
        assert!(!ponder.thread.as_ref().unwrap().is_finished());

        let hit_at = Instant::now() - Duration::from_millis(20);
        let info = ponder
            .finish_for_turn(hit_at, Duration::from_millis(10), None)
            .expect("clock expiration returns the same worker's result");
        let best = info.best_move.expect("the child position has legal moves");
        assert!(generate_legal_moves(&mut board).contains(&best));
        assert!(info.elapsed >= Duration::from_millis(20));
        assert_eq!(info.abort_reason, "budget");
        assert_eq!(tt.search_count(), before + 1);
    }
}
