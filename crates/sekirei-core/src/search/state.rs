//! Per-search state, evaluation cache and TT access.

use super::*;

pub(super) const EVAL_CACHE_ENTRIES: usize = 1 << 16;

pub(super) struct EvalCacheSlot {
    pub(super) sequence: AtomicU64,
    pub(super) hash: AtomicU64,
    pub(super) score: AtomicI32,
}

/// Exact, nonblocking cache for repeated NNUE static evaluations.
///
/// The sequence guard makes a concurrent overwrite a miss rather than a
/// mixed hash/score hit. Writers that lose the per-slot CAS simply skip the
/// optional store, so search workers never wait for one another.
pub(super) struct EvalCache {
    pub(super) slots: Box<[EvalCacheSlot]>,
    pub(super) mask: usize,
}

impl EvalCache {
    pub(super) fn new() -> Self {
        let slots = (0..EVAL_CACHE_ENTRIES)
            .map(|_| EvalCacheSlot {
                sequence: AtomicU64::new(0),
                hash: AtomicU64::new(0),
                score: AtomicI32::new(0),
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
    pub(super) fn probe(&self, hash: u64) -> Option<i32> {
        let slot = self.slot(hash);
        let before = slot.sequence.load(Ordering::Acquire);
        if before == 0 || before & 1 != 0 {
            return None;
        }
        let stored_hash = slot.hash.load(Ordering::Relaxed);
        let score = slot.score.load(Ordering::Relaxed);
        // An acquire load orders operations after itself, but it does not keep
        // the preceding payload loads from moving past the validation load.
        // The fence completes the seqlock read protocol before we re-read the
        // sequence, so a concurrent overwrite is always observed as a miss.
        fence(Ordering::Acquire);
        let after = slot.sequence.load(Ordering::Relaxed);
        (before == after && after & 1 == 0 && stored_hash == hash).then_some(score)
    }

    #[inline]
    pub(super) fn store(&self, hash: u64, score: i32) {
        let slot = self.slot(hash);
        let sequence = slot.sequence.load(Ordering::Relaxed);
        if sequence & 1 != 0
            || slot
                .sequence
                .compare_exchange_weak(
                    sequence,
                    sequence.wrapping_add(1),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_err()
        {
            return;
        }
        slot.hash.store(hash, Ordering::Relaxed);
        slot.score.store(score, Ordering::Relaxed);
        slot.sequence
            .store(sequence.wrapping_add(2), Ordering::Release);
    }

    pub(super) fn clear(&self) {
        for slot in &self.slots {
            slot.sequence.store(0, Ordering::Relaxed);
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
    let _timer = state.timer(|d| &d.static_evaluation_ns);
    if let Some(diagnostics) = state.counters() {
        diagnostics
            .static_evaluations
            .fetch_add(1, Ordering::Relaxed);
    }
    if let Some(cache) = &state.eval_cache {
        if let Some(diagnostics) = state.counters() {
            diagnostics
                .eval_cache_probes
                .fetch_add(1, Ordering::Relaxed);
        }
        let key = evaluation_cache_key(board.hash());
        if let Some(score) = cache.probe(key) {
            if let Some(diagnostics) = state.counters() {
                diagnostics.eval_cache_hits.fetch_add(1, Ordering::Relaxed);
            }
            return score;
        }
        board.materialize_hkp();
        let score = evaluate(board);
        cache.store(key, score);
        score
    } else {
        board.materialize_hkp();
        evaluate(board)
    }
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
    probe_tt_for_search_pv(state, hash).map(|(entry, _)| entry)
}

/// [`probe_tt_for_search`] with the entry's PV flag.
#[inline]
pub(super) fn probe_tt_for_search_pv(state: &SearchState, hash: u64) -> Option<(TtEntry, bool)> {
    let entry = {
        let _timer = state.timer(|d| &d.tt_probe_ns);
        state.tt.probe_pv(hash)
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
