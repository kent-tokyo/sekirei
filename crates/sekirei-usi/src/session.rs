//! Lifecycle helpers for the single in-flight USI search generation.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use sekirei_core::{search::DeferredSoftLimit, sfen::PositionHistory};

use super::backend::SearchResult;

/// A deadline that cannot survive the search it belongs to. Searchers reuse
/// their abort flag, so even an early completion must join the watchdog.
pub(crate) struct AbortDeadline {
    cancel: mpsc::Sender<()>,
    thread: Option<JoinHandle<()>>,
}

impl AbortDeadline {
    pub(crate) fn new(abort: &Arc<AtomicBool>, limit: Duration) -> Self {
        Self::starting_at(abort, limit, Instant::now())
    }

    fn starting_at(abort: &Arc<AtomicBool>, limit: Duration, armed_at: Instant) -> Self {
        let abort = Arc::clone(abort);
        let (cancel, wait) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            // Starting the watchdog thread can take part of the move budget.
            let remaining = limit.saturating_sub(armed_at.elapsed());
            if matches!(
                wait.recv_timeout(remaining),
                Err(mpsc::RecvTimeoutError::Timeout)
            ) {
                abort.store(true, Ordering::Relaxed);
            }
        });
        Self {
            cancel,
            thread: Some(thread),
        }
    }
}

impl Drop for AbortDeadline {
    fn drop(&mut self) {
        let _ = self.cancel.send(());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Default)]
struct PonderState {
    hit: bool,
    finished: Option<SearchResult>,
    deadline: Option<AbortDeadline>,
}

/// Coordinates one ponder search with the command thread. The search result
/// and hit are serialized so the response always has exactly one publisher.
#[derive(Default)]
pub(crate) struct PonderSession {
    pub(crate) soft_clock: DeferredSoftLimit,
    state: Mutex<PonderState>,
}

impl PonderSession {
    pub(crate) fn activate(
        &self,
        deadline: Option<(&Arc<AtomicBool>, Duration)>,
        soft_limit: Option<Duration>,
        hit_at: Instant,
    ) -> Option<SearchResult> {
        let mut state = self.state.lock().expect("ponder state lock poisoned");
        debug_assert!(!state.hit);
        state.hit = true;
        if let Some(result) = state.finished.take() {
            return Some(result);
        }
        if let Some(limit) = soft_limit {
            self.soft_clock.start_at(hit_at, limit);
        }
        state.deadline =
            deadline.map(|(abort, limit)| AbortDeadline::starting_at(abort, limit, hit_at));
        None
    }

    /// A result that finishes before the hit stays parked. After the hit,
    /// the same search worker publishes its result at completion.
    pub(crate) fn complete(&self, result: SearchResult) -> Option<SearchResult> {
        let mut state = self.state.lock().expect("ponder state lock poisoned");
        if state.hit {
            drop(state.deadline.take());
            Some(result)
        } else {
            state.finished = Some(result);
            None
        }
    }

    /// The command thread calls this only after joining the worker.
    pub(crate) fn take_completed(&self) -> Option<SearchResult> {
        self.state
            .lock()
            .expect("ponder state lock poisoned")
            .finished
            .take()
    }
}

/// A Ponder miss is an alternate legal last move from exactly the same history.
pub(crate) fn different_reply_to_same_position(
    predicted: &PositionHistory,
    played: &PositionHistory,
) -> bool {
    let (Some((prediction, predicted_prefix)), Some((actual, played_prefix))) = (
        predicted.entries().split_last(),
        played.entries().split_last(),
    ) else {
        return false;
    };
    prediction.mover.is_some()
        && prediction.mover == actual.mover
        && predicted_prefix == played_prefix
        && prediction.hash != actual.hash
}

/// Abort and join an in-flight search before shared search state is mutated.
pub(crate) fn abort_and_join(
    search_abort: &mut Option<Arc<AtomicBool>>,
    search_handle: &mut Option<JoinHandle<()>>,
) {
    if let Some(abort) = search_abort.take() {
        abort.store(true, Ordering::Relaxed);
    }
    if let Some(handle) = search_handle.take() {
        handle.join().ok();
    }
}

/// Supersede the current USI question and prevent a late result from crossing
/// the command boundary before joining its worker.
pub(crate) fn invalidate_and_join(
    search_generation: &AtomicU64,
    search_abort: &mut Option<Arc<AtomicBool>>,
    search_handle: &mut Option<JoinHandle<()>>,
) {
    search_generation.fetch_add(1, Ordering::AcqRel);
    abort_and_join(search_abort, search_handle);
}

/// Change process-wide evaluator state only after the active search can no
/// longer observe it.
pub(crate) fn mutate_after_join<T>(
    search_abort: &mut Option<Arc<AtomicBool>>,
    search_handle: &mut Option<JoinHandle<()>>,
    mutate: impl FnOnce() -> T,
) -> T {
    abort_and_join(search_abort, search_handle);
    mutate()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(depth: u32) -> SearchResult {
        SearchResult::new(None, 0, depth, 0, Duration::ZERO, 0, Vec::new())
    }

    #[test]
    fn completion_before_ponderhit_is_returned_once() {
        let ponder = PonderSession::default();
        assert!(ponder.complete(result(12)).is_none());
        let abort = Arc::new(AtomicBool::new(false));
        assert_eq!(
            ponder
                .activate(Some((&abort, Duration::ZERO)), None, Instant::now())
                .unwrap()
                .depth,
            12
        );
        assert!(!abort.load(Ordering::Relaxed));
        assert!(ponder.take_completed().is_none());
    }

    #[test]
    fn completion_after_ponderhit_cancels_the_deadline_and_returns_the_result() {
        let ponder = PonderSession::default();
        let abort = Arc::new(AtomicBool::new(false));
        assert!(
            ponder
                .activate(
                    Some((&abort, Duration::from_secs(10))),
                    None,
                    Instant::now()
                )
                .is_none()
        );
        assert_eq!(ponder.complete(result(14)).unwrap().depth, 14);
        assert!(!abort.load(Ordering::Relaxed));
        assert!(ponder.take_completed().is_none());
    }

    #[test]
    fn timed_ponderhit_acquires_a_deadline_for_the_current_worker() {
        let ponder = PonderSession::default();
        let abort = Arc::new(AtomicBool::new(false));
        assert!(
            ponder
                .activate(Some((&abort, Duration::ZERO)), None, Instant::now())
                .is_none()
        );
        let wait_until = std::time::Instant::now() + Duration::from_secs(2);
        while !abort.load(Ordering::Relaxed) && std::time::Instant::now() < wait_until {
            std::thread::yield_now();
        }
        assert!(abort.load(Ordering::Relaxed));
        assert_eq!(ponder.complete(result(9)).unwrap().depth, 9);
    }
}
