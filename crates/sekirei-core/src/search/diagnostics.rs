//! Search counters and work-overlap sampling.

use super::*;

/// Optional counters for explaining move-ordering behavior.
///
/// The observer is detached from normal searches, so production callers do not
/// pay for these atomic increments unless they explicitly opt in.
pub struct SearchDiagnostics {
    pub(super) static_evaluations: AtomicU64,
    pub(super) eval_cache_probes: AtomicU64,
    pub(super) eval_cache_hits: AtomicU64,
    pub(super) tt_probes: AtomicU64,
    pub(super) tt_hits: AtomicU64,
    pub(super) tt_stores: AtomicU64,
    /// Sampled TT hits attributed to this Lazy SMP worker. These counters are
    /// populated only by [`SearchDiagnostics::parallel_worker`].
    pub(super) tt_local_hits: AtomicU64,
    pub(super) tt_foreign_hits: AtomicU64,
    pub(super) tt_unknown_hits: AtomicU64,
    pub(super) order_tt: AtomicU64,
    pub(super) order_killer: AtomicU64,
    pub(super) order_countermove: AtomicU64,
    pub(super) order_history: AtomicU64,
    pub(super) root_mate_in_one_nodes: AtomicU64,
    pub(super) root_mate_blunder_nodes: AtomicU64,
    pub(super) root_mate_in_one_cache_hits: AtomicU64,
    pub(super) root_mate_blunder_cache_hits: AtomicU64,
    pub(super) alpha_beta_calls: AtomicU64,
    pub(super) quiescence_calls: AtomicU64,
    pub(super) qsearch_mate_probe_calls: AtomicU64,
    pub(super) qsearch_mate_probe_ns: AtomicU64,
    pub(super) qsearch_edge_calls: AtomicU64,
    pub(super) qsearch_edge_ns: AtomicU64,
    pub(super) static_evaluation_ns: AtomicU64,
    pub(super) tt_probe_ns: AtomicU64,
    pub(super) tt_store_ns: AtomicU64,
    pub(super) movegen_order_ns: AtomicU64,
    pub(super) movegen_generate_ns: AtomicU64,
    pub(super) move_order_ns: AtomicU64,
    pub(super) move_order_score_ns: AtomicU64,
    pub(super) move_order_sort_ns: AtomicU64,
    /// Whether the `*_ns` timers are recorded. Reading the clock around every
    /// scored move is expensive, so root-only observers leave it off.
    pub(super) timing: bool,
    /// Whether per-node counters (evaluations, TT, ordering, node calls) are
    /// recorded. Root mate-safety counters are always recorded.
    pub(super) per_node: bool,
    pub(super) quiescence_inclusive_ns: AtomicU64,
    pub(super) root_mate_safety_ns: AtomicU64,
    /// Beta cutoffs of the main search by the position of the cutoff move
    /// in the node's move order (see [`SearchDiagnostics::cut_histogram`]),
    /// for quiet cutoff moves (row 0) and the others (row 1).
    pub(super) cut_index: [[AtomicU64; CUT_BUCKETS]; 4],
    /// Cutoffs at nodes whose TT move is quiet, by the entry's bound (3) and
    /// the node depth minus the entry depth (<= 0, 1, 2, 3, 4-5, 6+): row 0
    /// when the TT move cut, row 1 when a later move did.
    pub(super) tt_quiet_cut: [[AtomicU64; 18]; 2],
    /// Main-search TT probes by node depth (capped at 16): probes, hits,
    /// hits at least as deep as the node, hits at most one ply shallower.
    pub(super) tt_by_depth: [[AtomicU64; 4]; 17],
    /// SEARCH_V2 nodes by depth: all, PV-like (ttPv), with a static eval at
    /// or above beta, in check.
    pub(super) v2_nodes: [[AtomicU64; 4]; 17],
    /// Moves searched by node depth (1..7) × node in check × kind: first,
    /// capture, promotion, checking drop, checking move, quiet drop, quiet
    /// move.
    pub(super) v2_moves: [[AtomicU64; 8]; 16],
    /// Main-search nodes that entered the move loop, without and with a TT
    /// move.
    pub(super) loop_nodes: [AtomicU64; 2],
    /// Main-search calls with a full window (PV nodes).
    pub(super) pv_calls: AtomicU64,
    /// Loop nodes by window (null, full) and the moves they searched
    /// (pruned moves left out).
    pub(super) loop_by_window: [AtomicU64; 2],
    pub(super) searched_by_window: [AtomicU64; 2],
    /// Searched later moves that give check, by window.
    pub(super) searched_checks: [AtomicU64; 2],
    /// Late-move searches: reduced probes, their full-depth null-window
    /// re-searches, and full-window re-searches.
    pub(super) research: [AtomicU64; 3],
    /// How main-search calls end before the move loop: depth 0, TT cutoff,
    /// mate in one, reverse futility, razoring, ProbCut, null move cutoff,
    /// and null-move searches that did not cut.
    pub(super) exits: [AtomicU64; 8],
    #[cfg(feature = "tune")]
    v2_move_pruning: [AtomicU64; 6],
    /// Main-search calls by remaining depth (1..=16, deeper in 16): calls,
    /// TT cutoffs, razoring, reverse futility, null-move cutoffs, ProbCut,
    /// mate in one, loop nodes, and moves searched at loop nodes.
    pub(super) by_depth: [[AtomicU64; 9]; 17],
    /// Main-search nodes that searched moves and failed low.
    pub(super) fail_low_nodes: AtomicU64,
    /// SEARCH_V2 move-loop stages: nodes entering the quiet stage, nodes that
    /// skipped it after late-move pruning, quiet moves scored, and nodes
    /// entering the losing-tactical stage.
    pub(super) move_stages: [AtomicU64; 4],
    pub(super) v2_nmp: v2::NmpDiagnostics,
    pub(super) aspiration: aspiration::AspirationDiagnostics,
    /// Quiescence calls, nodes in check, TT cutoffs, stand-pat cutoffs,
    /// terminal nodes, searched moves, beta cutoffs, depth-cap exits,
    /// mate-in-one exits, delta-pruning exits, and top-level qsearch calls.
    pub(super) qsearch: [AtomicU64; 11],
    /// Diagnostic-only sampled node registry shared by Lazy SMP workers.
    /// Normal searches and ordinary cost profiles leave this detached.
    pub(super) work_overlap: Option<WorkOverlapObserver>,
    /// Diagnostic-only sampled ownership of committed TT entries. A hit can
    /// then be classified as local, foreign-worker, or untracked without
    /// changing the production TT layout.
    pub(super) tt_reuse: Option<TtReuseObserver>,
    pub(super) qsearch_samples: Option<eval_samples::Samples>,
    pub(super) root_child_eval_samples: Option<eval_samples::RootChildSamples>,
    #[cfg(feature = "tune")]
    pub(super) v2_research: v2_research::V2Research,
    #[cfg(feature = "tune")]
    pub(super) probcut_samples: Option<probcut_study::ProbCutSampler>,
    #[cfg(feature = "tune")]
    pub(super) rfp_samples: Option<rfp_study::RfpSampler>,
    #[cfg(feature = "tune")]
    pub(super) quiet_samples: Option<quiet_study::QuietSampler>,
    #[cfg(feature = "tune")]
    pub(super) prune_samples: Option<prune_study::PruneSampler>,
}

#[cfg(feature = "tune")]
pub(super) enum V2MovePruning {
    LateMove,
    TacticalFutility,
    TacticalSee,
    QuietHistory,
    QuietFutility,
    QuietSee,
}

pub(super) const WORK_SAMPLE_LOG2: u32 = 8;
pub(super) const WORK_SAMPLE_SLOTS: usize = 1 << 15;
pub(super) const WORK_SAMPLE_PROBES: usize = 8;
// Sampled fingerprints always have low byte 1, so 2 can reserve a slot while
// the inserting worker publishes its worker id before the final fingerprint.
pub(super) const WORK_SAMPLE_CLAIMED: u64 = 2;

pub(super) struct WorkSampleSlot {
    pub(super) fingerprint: AtomicU64,
    pub(super) first_worker: AtomicU32,
    pub(super) shared: AtomicBool,
}

pub(super) struct TtReuseSampleSlot {
    pub(super) fingerprint: AtomicU64,
    pub(super) last_writer: AtomicU32,
}

/// Bounded, lock-free sampler for estimating work repeated across Lazy SMP
/// workers. Only one out of every 256 mixed position hashes is observed, and
/// each fingerprint gets at most eight open-addressing probes. Saturation is
/// reported rather than silently treated as overlap.
pub(crate) struct WorkOverlapStats {
    pub(super) slots: Box<[WorkSampleSlot]>,
    pub(super) sampled_visits: AtomicU64,
    pub(super) unique_fingerprints: AtomicU64,
    pub(super) within_worker_revisits: AtomicU64,
    pub(super) cross_worker_visits: AtomicU64,
    pub(super) shared_fingerprints: AtomicU64,
    pub(super) dropped: AtomicU64,
}

/// Bounded sampled registry for attributing TT hits to the worker that last
/// committed the entry. It is attached only to `LazyDiagnostics`; ordinary
/// searches retain the existing TT memory layout and hot path.
pub(crate) struct TtReuseStats {
    pub(super) slots: Box<[TtReuseSampleSlot]>,
    pub(super) sampled_stores: AtomicU64,
    pub(super) sampled_hits: AtomicU64,
    pub(super) local_hits: AtomicU64,
    pub(super) foreign_hits: AtomicU64,
    pub(super) unknown_hits: AtomicU64,
    pub(super) dropped_stores: AtomicU64,
    pub(super) contributions: [AtomicU64; 512],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TtReuseOrigin {
    Local,
    Foreign,
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkOverlapSnapshot {
    pub sampled_visits: u64,
    pub unique_fingerprints: u64,
    pub within_worker_revisits: u64,
    pub cross_worker_visits: u64,
    pub shared_fingerprints: u64,
    pub dropped: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TtReuseSnapshot {
    pub sampled_stores: u64,
    pub sampled_hits: u64,
    pub local_hits: u64,
    pub foreign_hits: u64,
    pub unknown_hits: u64,
    pub dropped_stores: u64,
}

#[derive(Clone)]
pub(super) struct WorkOverlapObserver {
    pub(super) stats: Arc<WorkOverlapStats>,
    pub(super) worker: u32,
}

#[derive(Clone)]
pub(super) struct TtReuseObserver {
    pub(super) stats: Arc<TtReuseStats>,
    pub(super) worker: u32,
}

impl WorkOverlapStats {
    pub(crate) fn new() -> Self {
        Self {
            slots: (0..WORK_SAMPLE_SLOTS)
                .map(|_| WorkSampleSlot {
                    fingerprint: AtomicU64::new(0),
                    first_worker: AtomicU32::new(0),
                    shared: AtomicBool::new(false),
                })
                .collect(),
            sampled_visits: AtomicU64::new(0),
            unique_fingerprints: AtomicU64::new(0),
            within_worker_revisits: AtomicU64::new(0),
            cross_worker_visits: AtomicU64::new(0),
            shared_fingerprints: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    /// Reset between searches. The caller guarantees that no worker is still
    /// using the sampler, just as it does when resetting the shared abort flag.
    pub(crate) fn reset(&self) {
        for slot in &self.slots {
            slot.fingerprint.store(0, Ordering::Relaxed);
            slot.first_worker.store(0, Ordering::Relaxed);
            slot.shared.store(false, Ordering::Relaxed);
        }
        self.sampled_visits.store(0, Ordering::Relaxed);
        self.unique_fingerprints.store(0, Ordering::Relaxed);
        self.within_worker_revisits.store(0, Ordering::Relaxed);
        self.cross_worker_visits.store(0, Ordering::Relaxed);
        self.shared_fingerprints.store(0, Ordering::Relaxed);
        self.dropped.store(0, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> WorkOverlapSnapshot {
        WorkOverlapSnapshot {
            sampled_visits: self.sampled_visits.load(Ordering::Relaxed),
            unique_fingerprints: self.unique_fingerprints.load(Ordering::Relaxed),
            within_worker_revisits: self.within_worker_revisits.load(Ordering::Relaxed),
            cross_worker_visits: self.cross_worker_visits.load(Ordering::Relaxed),
            shared_fingerprints: self.shared_fingerprints.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub(super) fn record(&self, hash: u64, worker: u32) {
        let mixed = mix_work_hash(hash);
        if mixed & ((1 << WORK_SAMPLE_LOG2) - 1) != 0 {
            return;
        }
        self.sampled_visits.fetch_add(1, Ordering::Relaxed);
        // Sampled mixed hashes have zero low bits, so setting bit zero gives a
        // non-zero table key without merging two sampled fingerprints.
        let fingerprint = mixed | 1;
        let start = (mixed.rotate_right(WORK_SAMPLE_LOG2) as usize) & (WORK_SAMPLE_SLOTS - 1);
        let worker = worker.saturating_add(1);
        for probe in 0..WORK_SAMPLE_PROBES {
            let slot = &self.slots[(start + probe) & (WORK_SAMPLE_SLOTS - 1)];
            let mut current = slot.fingerprint.load(Ordering::Acquire);
            if current == 0 {
                match slot.fingerprint.compare_exchange(
                    0,
                    WORK_SAMPLE_CLAIMED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        slot.first_worker.store(worker, Ordering::Relaxed);
                        slot.fingerprint.store(fingerprint, Ordering::Release);
                        self.unique_fingerprints.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Err(actual) => current = actual,
                }
            }
            while current == WORK_SAMPLE_CLAIMED {
                std::hint::spin_loop();
                current = slot.fingerprint.load(Ordering::Acquire);
            }
            if current != fingerprint {
                continue;
            }
            let first = slot.first_worker.load(Ordering::Relaxed);
            if first == worker {
                self.within_worker_revisits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.cross_worker_visits.fetch_add(1, Ordering::Relaxed);
                if !slot.shared.swap(true, Ordering::Relaxed) {
                    self.shared_fingerprints.fetch_add(1, Ordering::Relaxed);
                }
            }
            return;
        }
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

impl TtReuseStats {
    pub(crate) fn new() -> Self {
        Self {
            slots: (0..WORK_SAMPLE_SLOTS)
                .map(|_| TtReuseSampleSlot {
                    fingerprint: AtomicU64::new(0),
                    last_writer: AtomicU32::new(0),
                })
                .collect(),
            sampled_stores: AtomicU64::new(0),
            sampled_hits: AtomicU64::new(0),
            local_hits: AtomicU64::new(0),
            foreign_hits: AtomicU64::new(0),
            unknown_hits: AtomicU64::new(0),
            dropped_stores: AtomicU64::new(0),
            contributions: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    /// Reset between searches after every worker from the previous search has
    /// joined. The registry identifies the last sampled writer only within
    /// one Lazy SMP invocation.
    pub(crate) fn reset(&self) {
        for slot in &self.slots {
            slot.fingerprint.store(0, Ordering::Relaxed);
            slot.last_writer.store(0, Ordering::Relaxed);
        }
        self.sampled_stores.store(0, Ordering::Relaxed);
        self.sampled_hits.store(0, Ordering::Relaxed);
        self.local_hits.store(0, Ordering::Relaxed);
        self.foreign_hits.store(0, Ordering::Relaxed);
        self.unknown_hits.store(0, Ordering::Relaxed);
        self.dropped_stores.store(0, Ordering::Relaxed);
        for value in &self.contributions {
            value.store(0, Ordering::Relaxed);
        }
    }

    pub(crate) fn snapshot(&self) -> TtReuseSnapshot {
        TtReuseSnapshot {
            sampled_stores: self.sampled_stores.load(Ordering::Relaxed),
            sampled_hits: self.sampled_hits.load(Ordering::Relaxed),
            local_hits: self.local_hits.load(Ordering::Relaxed),
            foreign_hits: self.foreign_hits.load(Ordering::Relaxed),
            unknown_hits: self.unknown_hits.load(Ordering::Relaxed),
            dropped_stores: self.dropped_stores.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub(super) fn sampled_fingerprint(hash: u64) -> Option<(u64, usize)> {
        let mixed = mix_work_hash(hash);
        if mixed & ((1 << WORK_SAMPLE_LOG2) - 1) != 0 {
            return None;
        }
        Some((
            mixed | 1,
            (mixed.rotate_right(WORK_SAMPLE_LOG2) as usize) & (WORK_SAMPLE_SLOTS - 1),
        ))
    }

    #[inline]
    pub(super) fn record_store(&self, hash: u64, worker: u32) {
        let Some((fingerprint, start)) = Self::sampled_fingerprint(hash) else {
            return;
        };
        self.sampled_stores.fetch_add(1, Ordering::Relaxed);
        let worker = worker.saturating_add(1);
        for probe in 0..WORK_SAMPLE_PROBES {
            let slot = &self.slots[(start + probe) & (WORK_SAMPLE_SLOTS - 1)];
            let mut current = slot.fingerprint.load(Ordering::Acquire);
            if current == 0 {
                match slot.fingerprint.compare_exchange(
                    0,
                    WORK_SAMPLE_CLAIMED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        slot.last_writer.store(worker, Ordering::Relaxed);
                        slot.fingerprint.store(fingerprint, Ordering::Release);
                        return;
                    }
                    Err(actual) => current = actual,
                }
            }
            if current == WORK_SAMPLE_CLAIMED {
                // A preempted publisher must not stall a search worker.
                continue;
            }
            if current == fingerprint {
                slot.last_writer.store(worker, Ordering::Release);
                return;
            }
        }
        self.dropped_stores.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn record_hit(&self, hash: u64, worker: u32) -> Option<TtReuseOrigin> {
        let (fingerprint, start) = Self::sampled_fingerprint(hash)?;
        self.sampled_hits.fetch_add(1, Ordering::Relaxed);
        let worker = worker.saturating_add(1);
        for probe in 0..WORK_SAMPLE_PROBES {
            let slot = &self.slots[(start + probe) & (WORK_SAMPLE_SLOTS - 1)];
            let current = slot.fingerprint.load(Ordering::Acquire);
            if current == WORK_SAMPLE_CLAIMED {
                // A preempted publisher must not stall a search worker.
                continue;
            }
            if current == 0 {
                break;
            }
            if current != fingerprint {
                continue;
            }
            let writer = slot.last_writer.load(Ordering::Acquire);
            if writer == worker {
                self.local_hits.fetch_add(1, Ordering::Relaxed);
                return Some(TtReuseOrigin::Local);
            } else if writer != 0 {
                self.foreign_hits.fetch_add(1, Ordering::Relaxed);
                if let Some(value) = self.contributions.get((writer - 1) as usize) {
                    value.fetch_add(1, Ordering::Relaxed);
                }
                return Some(TtReuseOrigin::Foreign);
            } else {
                self.unknown_hits.fetch_add(1, Ordering::Relaxed);
                return Some(TtReuseOrigin::Unknown);
            }
        }
        self.unknown_hits.fetch_add(1, Ordering::Relaxed);
        Some(TtReuseOrigin::Unknown)
    }
}

#[inline]
pub(super) fn mix_work_hash(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Buckets of [`SearchDiagnostics::cut_histogram`]: move 1, 2, 3, 4, 5-6,
/// 7-8, 9-12, 13-16, 17-32, 33 and later.
pub const CUT_BUCKETS: usize = 10;

/// A point-in-time copy of [`SearchDiagnostics`] counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchDiagnosticsSnapshot {
    /// Number of calls to the configured static evaluator.
    pub static_evaluations: u64,
    /// Number of exact NNUE evaluation-cache probes.
    pub eval_cache_probes: u64,
    /// Number of probes that reused a hash-identical NNUE evaluation.
    pub eval_cache_hits: u64,
    /// Number of transposition-table probes.
    pub tt_probes: u64,
    /// Number of probes that found an entry.
    pub tt_hits: u64,
    /// Number of transposition-table store attempts.
    pub tt_stores: u64,
    /// Number of moves selected as the TT move.
    pub order_tt: u64,
    /// Number of moves selected by the killer heuristic.
    pub order_killer: u64,
    /// Number of moves selected by the countermove heuristic.
    pub order_countermove: u64,
    /// Number of moves scored by the history heuristic.
    pub order_history: u64,
    /// Nodes consumed by root mate-in-one checks.
    pub root_mate_in_one_nodes: u64,
    /// Nodes consumed by root mate-blunder filtering.
    pub root_mate_blunder_nodes: u64,
    /// Iterative-deepening passes that reused the completed root mate-in-one scan.
    pub root_mate_in_one_cache_hits: u64,
    /// Iterative-deepening passes that reused the completed root mate-blunder scan.
    pub root_mate_blunder_cache_hits: u64,
    /// Number of alpha-beta calls, including calls that enter quiescence.
    pub alpha_beta_calls: u64,
    /// Number of quiescence calls.
    pub quiescence_calls: u64,
    /// Quiescence outcomes and work: calls, in-check nodes, TT cutoffs,
    /// stand-pat cutoffs, terminal nodes, searched moves, beta cutoffs,
    /// depth-cap exits, mate-in-one exits, delta-pruning exits, and top-level
    /// qsearch calls.
    pub qsearch: [u64; 11],
    /// Inclusive wall time spent in static-evaluation calls.
    pub static_evaluation_ns: u64,
    /// Inclusive wall time spent probing the transposition table.
    pub tt_probe_ns: u64,
    /// Inclusive wall time spent storing transposition-table entries.
    pub tt_store_ns: u64,
    /// Inclusive wall time spent generating and ordering moves.
    pub movegen_order_ns: u64,
    /// Inclusive wall time spent generating legal/capture move lists.
    pub movegen_generate_ns: u64,
    /// Inclusive wall time spent assigning move-order scores and sorting.
    pub move_order_ns: u64,
    /// Wall time spent calculating move-order keys. This is nested in
    /// [`Self::move_order_sort_ns`], because cached-key sorting invokes the
    /// scorer while it orders the move list.
    pub move_order_score_ns: u64,
    /// Inclusive wall time spent in move-list sorting, including key creation.
    pub move_order_sort_ns: u64,
    /// Inclusive wall time spent in quiescence search.
    ///
    /// This overlaps the leaf component timers above because quiescence calls
    /// them recursively; only qply-zero spans are counted to avoid counting
    /// the same quiescence subtree more than once. Consumers must not add
    /// component durations together.
    pub quiescence_inclusive_ns: u64,
    /// Wall time spent in root mate-safety checks and their cache handling.
    pub root_mate_safety_ns: u64,
}

/// A diagnostic-only inclusive timer.
///
/// When diagnostics are disabled this owns no clock reading, keeping the
/// normal search path unchanged. Timers deliberately report inclusive spans:
/// recursive search and its leaf components overlap, so reports describe
/// hotspots rather than an additive CPU-time breakdown.
pub(super) struct ProfileTimer<'a> {
    pub(super) counter: Option<&'a AtomicU64>,
    pub(super) started: Option<Instant>,
}

impl<'a> ProfileTimer<'a> {
    #[inline]
    pub(super) fn new(counter: Option<&'a AtomicU64>) -> Self {
        Self {
            started: counter.map(|_| Instant::now()),
            counter,
        }
    }
}

impl Drop for ProfileTimer<'_> {
    fn drop(&mut self) {
        if let (Some(counter), Some(started)) = (self.counter, self.started) {
            let elapsed = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            counter.fetch_add(elapsed, Ordering::Relaxed);
        }
    }
}

impl SearchDiagnostics {
    /// Diagnostic-only legacy qsearch costs: mate calls/ns, then edge calls/ns.
    /// Edge time covers `play` and undo in the primary capture/evasion loop.
    pub fn qsearch_component_costs(&self) -> (u64, u64, u64, u64) {
        (
            self.qsearch_mate_probe_calls.load(Ordering::Relaxed),
            self.qsearch_mate_probe_ns.load(Ordering::Relaxed),
            self.qsearch_edge_calls.load(Ordering::Relaxed),
            self.qsearch_edge_ns.load(Ordering::Relaxed),
        )
    }

    /// Root aspiration evidence by depth; collected only by per-node observers.
    pub fn aspiration_snapshot(&self) -> AspirationSnapshot {
        self.aspiration.snapshot()
    }

    /// Opt-in V2 null-move evidence, including remaining-depth buckets.
    pub fn nmp_snapshot(&self) -> v2::NmpSnapshot {
        self.v2_nmp.snapshot()
    }

    pub(crate) fn parallel_worker(
        work_overlap: Arc<WorkOverlapStats>,
        tt_reuse: Arc<TtReuseStats>,
        worker: usize,
    ) -> Self {
        let worker = worker.min(u32::MAX as usize) as u32;
        Self {
            timing: false,
            per_node: true,
            work_overlap: Some(WorkOverlapObserver {
                stats: work_overlap,
                worker,
            }),
            tt_reuse: Some(TtReuseObserver {
                stats: tt_reuse,
                worker,
            }),
            ..Self::new()
        }
    }

    /// Create an observer that records per-node counters without wall-clock
    /// timers. This is intended for parallel-scaling diagnostics: atomic
    /// counters still perturb throughput, but avoiding a clock read around
    /// every hot-path component keeps that perturbation bounded and explicit.
    pub fn counters_only() -> Self {
        Self {
            timing: false,
            per_node: true,
            ..Self::new()
        }
    }

    /// Create an observer that records only the root mate-safety counters.
    /// Production USI searches use this: per-node atomic counters and clock
    /// reads would otherwise cost a large share of search throughput.
    pub fn root_safety_only() -> Self {
        Self {
            timing: false,
            per_node: false,
            ..Self::new()
        }
    }

    #[inline(always)]
    pub(super) fn timed<'a>(&self, counter: &'a AtomicU64) -> Option<&'a AtomicU64> {
        self.timing.then_some(counter)
    }

    #[inline(always)]
    pub(super) fn per_node(&self) -> Option<&Self> {
        self.per_node.then_some(self)
    }

    /// Create an empty observer that also records the `*_ns` cost timers.
    pub fn new() -> Self {
        Self {
            timing: true,
            per_node: true,
            static_evaluations: AtomicU64::new(0),
            eval_cache_probes: AtomicU64::new(0),
            eval_cache_hits: AtomicU64::new(0),
            tt_probes: AtomicU64::new(0),
            tt_hits: AtomicU64::new(0),
            tt_stores: AtomicU64::new(0),
            tt_local_hits: AtomicU64::new(0),
            tt_foreign_hits: AtomicU64::new(0),
            tt_unknown_hits: AtomicU64::new(0),
            order_tt: AtomicU64::new(0),
            order_killer: AtomicU64::new(0),
            order_countermove: AtomicU64::new(0),
            order_history: AtomicU64::new(0),
            root_mate_in_one_nodes: AtomicU64::new(0),
            root_mate_blunder_nodes: AtomicU64::new(0),
            root_mate_in_one_cache_hits: AtomicU64::new(0),
            root_mate_blunder_cache_hits: AtomicU64::new(0),
            alpha_beta_calls: AtomicU64::new(0),
            quiescence_calls: AtomicU64::new(0),
            qsearch_mate_probe_calls: AtomicU64::new(0),
            qsearch_mate_probe_ns: AtomicU64::new(0),
            qsearch_edge_calls: AtomicU64::new(0),
            qsearch_edge_ns: AtomicU64::new(0),
            static_evaluation_ns: AtomicU64::new(0),
            tt_probe_ns: AtomicU64::new(0),
            tt_store_ns: AtomicU64::new(0),
            movegen_order_ns: AtomicU64::new(0),
            movegen_generate_ns: AtomicU64::new(0),
            move_order_ns: AtomicU64::new(0),
            move_order_score_ns: AtomicU64::new(0),
            move_order_sort_ns: AtomicU64::new(0),
            quiescence_inclusive_ns: AtomicU64::new(0),
            root_mate_safety_ns: AtomicU64::new(0),
            cut_index: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            tt_quiet_cut: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            tt_by_depth: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            v2_nodes: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            v2_moves: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            loop_nodes: std::array::from_fn(|_| AtomicU64::new(0)),
            pv_calls: AtomicU64::new(0),
            loop_by_window: std::array::from_fn(|_| AtomicU64::new(0)),
            searched_by_window: std::array::from_fn(|_| AtomicU64::new(0)),
            searched_checks: std::array::from_fn(|_| AtomicU64::new(0)),
            research: std::array::from_fn(|_| AtomicU64::new(0)),
            exits: std::array::from_fn(|_| AtomicU64::new(0)),
            #[cfg(feature = "tune")]
            v2_move_pruning: std::array::from_fn(|_| AtomicU64::new(0)),
            by_depth: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            fail_low_nodes: AtomicU64::new(0),
            move_stages: std::array::from_fn(|_| AtomicU64::new(0)),
            v2_nmp: v2::NmpDiagnostics::default(),
            aspiration: aspiration::AspirationDiagnostics::default(),
            qsearch: std::array::from_fn(|_| AtomicU64::new(0)),
            work_overlap: None,
            tt_reuse: None,
            qsearch_samples: None,
            root_child_eval_samples: None,
            #[cfg(feature = "tune")]
            v2_research: v2_research::V2Research::default(),
            #[cfg(feature = "tune")]
            probcut_samples: None,
            #[cfg(feature = "tune")]
            rfp_samples: None,
            #[cfg(feature = "tune")]
            quiet_samples: None,
            #[cfg(feature = "tune")]
            prune_samples: None,
        }
    }

    /// Experimental SEARCH_V2 counters from this observer.
    #[cfg(feature = "tune")]
    pub fn v2_research(&self) -> V2ResearchSnapshot {
        self.v2_research.snapshot()
    }

    /// Also record every pass over the root moves, with the move order it used.
    #[cfg(feature = "tune")]
    pub fn with_root_passes(mut self) -> Self {
        self.v2_research.root_passes = Some(Default::default());
        self
    }

    /// Root passes recorded so far, in search order. Empty without
    /// [`Self::with_root_passes`].
    #[cfg(feature = "tune")]
    pub fn root_passes(&self) -> Vec<RootPass> {
        self.v2_research
            .root_passes
            .as_ref()
            .and_then(|passes| passes.lock().ok())
            .map(|passes| passes.clone())
            .unwrap_or_default()
    }

    #[inline]
    pub(super) fn record_work_sample(&self, hash: u64) {
        if let Some(observer) = &self.work_overlap {
            observer.stats.record(hash, observer.worker);
        }
    }

    #[inline]
    pub(super) fn record_tt_store_origin(&self, hash: u64) {
        if let Some(observer) = &self.tt_reuse {
            observer.stats.record_store(hash, observer.worker);
        }
    }

    #[inline]
    pub(super) fn record_tt_hit_origin(&self, hash: u64) {
        if let Some(observer) = &self.tt_reuse
            && let Some(origin) = observer.stats.record_hit(hash, observer.worker)
        {
            match origin {
                TtReuseOrigin::Local => &self.tt_local_hits,
                TtReuseOrigin::Foreign => &self.tt_foreign_hits,
                TtReuseOrigin::Unknown => &self.tt_unknown_hits,
            }
            .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a beta cutoff by the `number`-th move (1-based) of a node.
    #[inline]
    pub(super) fn record_cut(&self, number: usize, quiet: bool, had_tt_move: bool) {
        let bucket = match number {
            0..=4 => number.saturating_sub(1),
            5..=6 => 4,
            7..=8 => 5,
            9..=12 => 6,
            13..=16 => 7,
            17..=32 => 8,
            _ => 9,
        };
        self.cut_index[usize::from(!quiet) + 2 * usize::from(had_tt_move)][bucket]
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Main-search calls by early exit (see the `exits` field).
    pub fn exit_counts(&self) -> [u64; 8] {
        std::array::from_fn(|i| self.exits[i].load(Ordering::Relaxed))
    }

    #[inline]
    pub(super) fn exit(&self, i: usize) {
        self.exits[i].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn at_depth(&self, depth: u32, k: usize) {
        self.by_depth[(depth as usize).min(16)][k].fetch_add(1, Ordering::Relaxed);
    }

    /// Counts of generated V2 moves by their first rejection reason: late
    /// move, tactical futility, tactical SEE, quiet history, quiet futility,
    /// and quiet SEE. See [Self::move_stage_counts] for quiet stages skipped
    /// before move generation.
    #[cfg(feature = "tune")]
    pub fn v2_move_pruning_counts(&self) -> [u64; 6] {
        std::array::from_fn(|i| self.v2_move_pruning[i].load(Ordering::Relaxed))
    }

    #[inline]
    #[cfg(feature = "tune")]
    pub(super) fn record_v2_move_pruning(&self, reason: V2MovePruning, count: u64) {
        self.v2_move_pruning[reason as usize].fetch_add(count, Ordering::Relaxed);
    }

    /// Main-search outcomes by remaining depth (see the `by_depth` field).
    pub fn depth_table(&self) -> [[u64; 9]; 17] {
        std::array::from_fn(|d| {
            std::array::from_fn(|k| self.by_depth[d][k].load(Ordering::Relaxed))
        })
    }

    /// Reduced probes of late moves, their full-depth null-window
    /// re-searches, and full-window re-searches.
    pub fn research_counts(&self) -> [u64; 3] {
        std::array::from_fn(|i| self.research[i].load(Ordering::Relaxed))
    }

    /// PV calls, then loop nodes and moves searched at null-window and
    /// full-window nodes.
    pub fn window_counts(&self) -> (u64, [u64; 2], [u64; 2]) {
        (
            self.pv_calls.load(Ordering::Relaxed),
            std::array::from_fn(|i| self.loop_by_window[i].load(Ordering::Relaxed)),
            std::array::from_fn(|i| self.searched_by_window[i].load(Ordering::Relaxed)),
        )
    }

    /// Record a cutoff at a node whose TT move is quiet (`tt_quiet_cut`).
    #[inline]
    pub(super) fn record_tt_quiet_cut(&self, tt_move_cut: bool, bound: Option<Bound>, gap: i32) {
        let b = match bound {
            Some(Bound::Exact) => 0,
            Some(Bound::Lower) => 1,
            _ => 2,
        };
        let g = match gap {
            ..=0 => 0,
            1..=3 => gap as usize,
            4..=5 => 4,
            _ => 5,
        };
        self.tt_quiet_cut[usize::from(!tt_move_cut)][b * 6 + g].fetch_add(1, Ordering::Relaxed);
    }

    /// Record a main-search TT probe (`tt_by_depth`).
    #[inline]
    pub(super) fn record_tt_probe(&self, depth: u32, hit: bool, entry_depth: u8) {
        let row = &self.tt_by_depth[depth.min(16) as usize];
        row[0].fetch_add(1, Ordering::Relaxed);
        if hit {
            row[1].fetch_add(1, Ordering::Relaxed);
            if u32::from(entry_depth) >= depth {
                row[2].fetch_add(1, Ordering::Relaxed);
            }
            if u32::from(entry_depth) + 1 >= depth {
                row[3].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Record a SEARCH_V2 node (`v2_nodes`).
    #[inline]
    pub(super) fn record_v2_node(
        &self,
        depth: u32,
        tt_pv: bool,
        eval_above_beta: bool,
        in_check: bool,
    ) {
        let row = &self.v2_nodes[depth.min(16) as usize];
        row[0].fetch_add(1, Ordering::Relaxed);
        for (i, f) in [tt_pv, eval_above_beta, in_check].into_iter().enumerate() {
            if f {
                row[i + 1].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Record a searched move (`v2_moves`).
    #[inline]
    pub(super) fn record_move_kind(&self, depth: u32, in_check: bool, kind: usize) {
        let d = depth.clamp(1, 7) as usize;
        self.v2_moves[d * 2 + usize::from(in_check)][kind].fetch_add(1, Ordering::Relaxed);
    }

    /// Searched moves by kind (see `v2_moves`).
    pub fn move_kind_counts(&self) -> [[u64; 8]; 16] {
        std::array::from_fn(|r| {
            std::array::from_fn(|i| self.v2_moves[r][i].load(Ordering::Relaxed))
        })
    }

    /// SEARCH_V2 nodes by depth (see `v2_nodes`).
    pub fn v2_node_counts(&self) -> [[u64; 4]; 17] {
        std::array::from_fn(|r| {
            std::array::from_fn(|i| self.v2_nodes[r][i].load(Ordering::Relaxed))
        })
    }

    /// TT probes by node depth (see `tt_by_depth`).
    pub fn tt_probe_counts(&self) -> [[u64; 4]; 17] {
        std::array::from_fn(|r| {
            std::array::from_fn(|i| self.tt_by_depth[r][i].load(Ordering::Relaxed))
        })
    }

    /// Cutoffs at nodes with a quiet TT move (see `tt_quiet_cut`).
    pub fn tt_quiet_cut_counts(&self) -> [[u64; 18]; 2] {
        std::array::from_fn(|r| {
            std::array::from_fn(|i| self.tt_quiet_cut[r][i].load(Ordering::Relaxed))
        })
    }

    /// Searched later moves (after the first) that give check, by window.
    pub fn searched_check_counts(&self) -> [u64; 2] {
        std::array::from_fn(|i| self.searched_checks[i].load(Ordering::Relaxed))
    }

    /// Beta cutoffs by the position of the cutoff move in its node's order
    /// (rows: quiet and other cutoff moves at nodes without a TT move, then
    /// the same with one), the nodes that failed low, and the nodes that
    /// entered the move loop without and with a TT move.
    pub fn cut_histogram(&self) -> ([[u64; CUT_BUCKETS]; 4], u64, [u64; 2]) {
        (
            std::array::from_fn(|r| {
                std::array::from_fn(|b| self.cut_index[r][b].load(Ordering::Relaxed))
            }),
            self.fail_low_nodes.load(Ordering::Relaxed),
            std::array::from_fn(|i| self.loop_nodes[i].load(Ordering::Relaxed)),
        )
    }

    /// Quiescence outcomes and work (see the `qsearch` field).
    pub fn qsearch_counts(&self) -> [u64; 11] {
        std::array::from_fn(|i| self.qsearch[i].load(Ordering::Relaxed))
    }

    /// SEARCH_V2 move-loop stage usage (see the `move_stages` field).
    pub fn move_stage_counts(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.move_stages[i].load(Ordering::Relaxed))
    }

    /// Return counters collected so far without resetting the observer.
    pub fn snapshot(&self) -> SearchDiagnosticsSnapshot {
        SearchDiagnosticsSnapshot {
            static_evaluations: self.static_evaluations.load(Ordering::Relaxed),
            eval_cache_probes: self.eval_cache_probes.load(Ordering::Relaxed),
            eval_cache_hits: self.eval_cache_hits.load(Ordering::Relaxed),
            tt_probes: self.tt_probes.load(Ordering::Relaxed),
            tt_hits: self.tt_hits.load(Ordering::Relaxed),
            tt_stores: self.tt_stores.load(Ordering::Relaxed),
            order_tt: self.order_tt.load(Ordering::Relaxed),
            order_killer: self.order_killer.load(Ordering::Relaxed),
            order_countermove: self.order_countermove.load(Ordering::Relaxed),
            order_history: self.order_history.load(Ordering::Relaxed),
            root_mate_in_one_nodes: self.root_mate_in_one_nodes.load(Ordering::Relaxed),
            root_mate_blunder_nodes: self.root_mate_blunder_nodes.load(Ordering::Relaxed),
            root_mate_in_one_cache_hits: self.root_mate_in_one_cache_hits.load(Ordering::Relaxed),
            root_mate_blunder_cache_hits: self.root_mate_blunder_cache_hits.load(Ordering::Relaxed),
            alpha_beta_calls: self.alpha_beta_calls.load(Ordering::Relaxed),
            quiescence_calls: self.quiescence_calls.load(Ordering::Relaxed),
            qsearch: self.qsearch_counts(),
            static_evaluation_ns: self.static_evaluation_ns.load(Ordering::Relaxed),
            tt_probe_ns: self.tt_probe_ns.load(Ordering::Relaxed),
            tt_store_ns: self.tt_store_ns.load(Ordering::Relaxed),
            movegen_order_ns: self.movegen_order_ns.load(Ordering::Relaxed),
            movegen_generate_ns: self.movegen_generate_ns.load(Ordering::Relaxed),
            move_order_ns: self.move_order_ns.load(Ordering::Relaxed),
            move_order_score_ns: self.move_order_score_ns.load(Ordering::Relaxed),
            move_order_sort_ns: self.move_order_sort_ns.load(Ordering::Relaxed),
            quiescence_inclusive_ns: self.quiescence_inclusive_ns.load(Ordering::Relaxed),
            root_mate_safety_ns: self.root_mate_safety_ns.load(Ordering::Relaxed),
        }
    }
    /// Return sampled TT ownership counters for Lazy SMP diagnostics.
    ///
    /// Keeping these counters out of [`SearchDiagnosticsSnapshot`] preserves
    /// that public struct's exhaustive-literal contract across 0.4.x patches.
    pub(crate) fn tt_reuse_snapshot(&self) -> TtReuseSnapshot {
        TtReuseSnapshot {
            local_hits: self.tt_local_hits.load(Ordering::Relaxed),
            foreign_hits: self.tt_foreign_hits.load(Ordering::Relaxed),
            unknown_hits: self.tt_unknown_hits.load(Ordering::Relaxed),
            ..TtReuseSnapshot::default()
        }
    }
}

impl Default for SearchDiagnostics {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================
// Internal search state (shared across threads via Arc)
// ============================================================
