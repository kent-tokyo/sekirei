//! Per-search state, evaluation cache and TT access.

use super::*;
use crate::tt::PackedTtEntry;

pub(super) const EVAL_CACHE_ENTRIES: usize = 1 << 18;

/// `key ^ data` beside `data`, as in the transposition table: a reader that
/// races a writer sees words that do not match and misses.
pub(super) struct EvalCacheSlot {
    pub(super) key: AtomicU64,
    pub(super) data: AtomicU64,
}

const EVAL_CACHE_VALID: u64 = 1 << 63;
const EVAL_CACHE_NO_MATE: u64 = 1 << 32;

/// What is known about a position besides its search result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CachedEval {
    pub(super) score: i32,
    /// `mate_in_one` found nothing here.
    pub(super) no_mate_in_one: bool,
}

/// Exact, nonblocking cache for repeated NNUE static evaluations.
pub(super) struct EvalCache {
    pub(super) slots: Box<[EvalCacheSlot]>,
    pub(super) mask: usize,
}

impl EvalCache {
    pub(super) fn new() -> Self {
        let slots = (0..EVAL_CACHE_ENTRIES)
            .map(|_| EvalCacheSlot {
                key: AtomicU64::new(0),
                data: AtomicU64::new(0),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            slots,
            mask: EVAL_CACHE_ENTRIES - 1,
        }
    }

    #[inline]
    pub(super) fn slot(&self, hash: u64) -> &EvalCacheSlot {
        &self.slots[hash as usize & self.mask]
    }

    #[inline]
    pub(super) fn probe(&self, hash: u64) -> Option<CachedEval> {
        let slot = self.slot(hash);
        let data = slot.data.load(Ordering::Relaxed);
        let key = slot.key.load(Ordering::Relaxed);
        (data & EVAL_CACHE_VALID != 0 && key ^ data == hash).then_some(CachedEval {
            score: data as u32 as i32,
            no_mate_in_one: data & EVAL_CACHE_NO_MATE != 0,
        })
    }

    #[inline]
    pub(super) fn store(&self, hash: u64, entry: CachedEval) {
        let slot = self.slot(hash);
        let data = EVAL_CACHE_VALID
            | u64::from(entry.no_mate_in_one) << 32
            | u64::from(entry.score as u32);
        slot.key.store(hash ^ data, Ordering::Relaxed);
        slot.data.store(data, Ordering::Relaxed);
    }

    pub(super) fn clear(&self) {
        for slot in &self.slots {
            slot.data.store(0, Ordering::Relaxed);
        }
    }
}

pub(super) fn active_eval_cache() -> Option<Arc<EvalCache>> {
    (weights_active() || crate::halfkp::is_active()).then(|| Arc::new(EvalCache::new()))
}

pub(super) struct SearchState {
    pub(super) tt: Arc<Tt>,
    pub(super) budget: Arc<Budget>,
    pub(super) killers: KillerTable,
    pub(super) history: Arc<HistoryTable>,
    pub(super) countermoves: Arc<CountermoveTable>,
    pub(super) diagnostics: Option<Arc<SearchDiagnostics>>,
    pub(super) eval_cache: Option<Arc<EvalCache>>,
    pub(super) pruning: PruningConfig,
    pub(super) retirement: Option<RetirementEndpoint>,
}

impl SearchState {
    /// Timer for one cost counter, live only when a timing observer is attached.
    #[inline(always)]
    pub(super) fn timer(&self, counter: fn(&SearchDiagnostics) -> &AtomicU64) -> ProfileTimer<'_> {
        ProfileTimer::new(
            self.diagnostics
                .as_deref()
                .and_then(|diagnostics| diagnostics.timed(counter(diagnostics))),
        )
    }

    /// The per-node counters, when an observer records them.
    #[inline(always)]
    pub(super) fn counters(&self) -> Option<&SearchDiagnostics> {
        self.diagnostics
            .as_deref()
            .and_then(SearchDiagnostics::per_node)
    }
}

/// Call the static evaluator while accounting for it in an opt-in diagnostic.
///
/// The observer is absent from production searches, so no atomic operation is
/// performed outside an explicitly requested cost profile.
#[inline]
pub(super) fn evaluate_for_search(state: &SearchState, board: &mut Board) -> i32 {
    let cached = probe_eval_cache(state, board);
    evaluate_with_cached(state, board, cached, false)
}

/// Look the position up in the evaluation cache.
#[inline]
pub(super) fn probe_eval_cache(state: &SearchState, board: &Board) -> Option<CachedEval> {
    let cache = state.eval_cache.as_ref()?;
    if let Some(diagnostics) = state.counters() {
        diagnostics
            .eval_cache_probes
            .fetch_add(1, Ordering::Relaxed);
    }
    cache.probe(evaluation_cache_key(board.hash()))
}

/// [`evaluate_for_search`] after [`probe_eval_cache`]. `no_mate_in_one`: the
/// caller searched this position for a mate in one and found none.
#[inline]
pub(super) fn evaluate_with_cached(
    state: &SearchState,
    board: &mut Board,
    cached: Option<CachedEval>,
    no_mate_in_one: bool,
) -> i32 {
    let _timer = state.timer(|d| &d.static_evaluation_ns);
    if let Some(diagnostics) = state.counters() {
        diagnostics
            .static_evaluations
            .fetch_add(1, Ordering::Relaxed);
        if cached.is_some() {
            diagnostics.eval_cache_hits.fetch_add(1, Ordering::Relaxed);
        }
    }
    let score = match cached {
        Some(entry) if entry.no_mate_in_one || !no_mate_in_one => return entry.score,
        Some(entry) => entry.score,
        None => {
            board.materialize_hkp();
            evaluate(board)
        }
    };
    if let Some(cache) = &state.eval_cache {
        cache.store(
            evaluation_cache_key(board.hash()),
            CachedEval {
                score,
                no_mate_in_one,
            },
        );
    }
    score
}

/// Keep the qsearch mate probe unchanged while measuring only its own cost.
#[inline]
pub(super) fn mate_in_one_for_qsearch(state: &SearchState, board: &mut Board) -> Option<Move> {
    let _timer = state.timer(|d| &d.qsearch_mate_probe_ns);
    if let Some(diagnostics) = state.counters() {
        diagnostics
            .qsearch_mate_probe_calls
            .fetch_add(1, Ordering::Relaxed);
    }
    mate_in_one(board)
}

#[inline]
pub(super) fn probe_tt_for_search(state: &SearchState, hash: u64) -> Option<TtEntry> {
    read_tt_for_search(state, hash, Tt::probe)
}

/// Same search accounting, with the entry's PV flag.
#[inline]
pub(super) fn probe_tt_for_search_pv(state: &SearchState, hash: u64) -> Option<(TtEntry, bool)> {
    read_tt_for_search(state, hash, Tt::probe_pv)
}

#[inline]
pub(super) fn probe_packed_tt_for_search(state: &SearchState, hash: u64) -> Option<PackedTtEntry> {
    read_tt_for_search(state, hash, Tt::probe_packed)
}

#[inline]
fn read_tt_for_search<T>(
    state: &SearchState,
    hash: u64,
    read: impl FnOnce(&Tt, u64) -> Option<T>,
) -> Option<T> {
    let entry = {
        let _timer = state.timer(|d| &d.tt_probe_ns);
        read(&state.tt, hash)
    };
    if let Some(diagnostics) = state.counters() {
        diagnostics.tt_probes.fetch_add(1, Ordering::Relaxed);
        if entry.is_some() {
            diagnostics.tt_hits.fetch_add(1, Ordering::Relaxed);
            diagnostics.record_tt_hit_origin(hash);
        }
    }
    if entry.is_some()
        && let Some(endpoint) = &state.retirement
    {
        endpoint
            .channel
            .reuse
            .record_hit(hash, endpoint.worker as u32);
    }
    entry
}

#[inline]
pub(super) fn store_tt_for_search(state: &SearchState, hash: u64, entry: TtEntry) {
    store_tt_for_search_pv(state, hash, entry, false);
}

/// [`store_tt_for_search`] with the node's PV flag.
#[inline]
pub(super) fn store_tt_for_search_pv(state: &SearchState, hash: u64, entry: TtEntry, pv: bool) {
    let _timer = state.timer(|d| &d.tt_store_ns);
    let committed = state.tt.store_pv_with_result(hash, entry, pv);
    if committed && let Some(endpoint) = &state.retirement {
        endpoint
            .channel
            .reuse
            .record_store(hash, endpoint.worker as u32);
    }
    if let Some(diagnostics) = state.counters() {
        diagnostics.tt_stores.fetch_add(1, Ordering::Relaxed);
        if committed {
            diagnostics.record_tt_store_origin(hash);
        }
    }
}
