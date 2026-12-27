use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SearchMode {
    /// One thread: the sequential searcher; more threads: Lazy SMP.
    Auto,
    Speculative,
    LazySmp,
    Dfpn,
    SharedMcts,
}

pub(crate) struct SearchResult {
    pub(crate) best_move: Option<sekirei_core::mv::Move>,
    pub(crate) score: i32,
    pub(crate) depth: u32,
    pub(crate) nodes: u64,
    pub(crate) elapsed: Duration,
    pub(crate) hashfull: u32,
    pub(crate) pv_list: Vec<(sekirei_core::mv::Move, i32)>,
    /// Primary legal continuation.  `pv_list` is the root-only MultiPV
    /// ranking; this is deliberately kept separate so a continuation is
    /// never attributed to another root candidate.
    pub(crate) pv: Vec<sekirei_core::mv::Move>,
    pub(crate) worker_stats: Vec<LazySmpWorkerInfo>,
    pub(crate) lazy_worker_tt_reuse: Vec<LazySmpWorkerTtReuse>,
    pub(crate) lazy_tt_writes: Option<TtWriteSnapshot>,
    pub(crate) lazy_work_overlap: Option<LazySmpWorkOverlap>,
    pub(crate) lazy_root_hints: Option<LazySmpRootHintEffectiveness>,
    pub(crate) lazy_retirement: Option<Vec<(u64, bool, u64)>>,
    pub(crate) cooperative_root: Option<CooperativeRootStats>,
    pub(crate) cooperative_root_wait: Option<CooperativeRootWaitStats>,
    pub(crate) nmp_stats: Vec<NmpSnapshot>,
    pub(crate) aspiration_stats: Vec<AspirationSnapshot>,
    pub(crate) shared_mcts_stats: Option<(u32, u32, u32)>,
    pub(crate) spec_task_stats: Option<(usize, usize, u64)>,
    /// Per-search root mate-safety metrics, only available on the sequential
    /// backend used by `Speculative` with `SpecTopN=0`.
    pub(crate) root_safety: Option<SearchDiagnosticsSnapshot>,
    /// Bounded mate-proof status that must not be collapsed into a normal
    /// centipawn score or a fabricated mate distance.
    pub(crate) dfpn: Option<DfpnReport>,
}

impl SearchResult {
    pub(crate) fn new(
        best_move: Option<sekirei_core::mv::Move>,
        score: i32,
        depth: u32,
        nodes: u64,
        elapsed: Duration,
        hashfull: u32,
        pv: Vec<sekirei_core::mv::Move>,
    ) -> Self {
        Self {
            best_move,
            score,
            depth,
            nodes,
            elapsed,
            hashfull,
            pv_list: Vec::new(),
            pv,
            worker_stats: Vec::new(),
            lazy_worker_tt_reuse: Vec::new(),
            lazy_tt_writes: None,
            lazy_work_overlap: None,
            lazy_root_hints: None,
            lazy_retirement: None,
            cooperative_root: None,
            cooperative_root_wait: None,
            nmp_stats: Vec::new(),
            aspiration_stats: Vec::new(),
            shared_mcts_stats: None,
            spec_task_stats: None,
            root_safety: None,
            dfpn: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DfpnReport {
    pub(crate) outcome: DfpnOutcome,
    pub(crate) aborted: bool,
    pub(crate) limit_depth: u32,
    pub(crate) best_move_from_proof: bool,
}

pub(crate) struct SequentialBackend {
    pub(crate) searcher: Arc<Searcher>,
    pub(crate) diagnostics: Arc<SearchDiagnostics>,
}

pub(crate) enum SearchBackend {
    /// The Speculative USI mode with `SpecTopN=0` has no speculative work.
    /// Route it to the regular searcher so all production root-safety logic
    /// (including the cached mate-safety pass) is actually active.
    Sequential(Arc<SequentialBackend>),
    Speculative(Arc<SpeculativeSearcher>),
    LazySmp(Arc<LazySmpSearcher>),
    Dfpn(Arc<DfpnBackend>),
    SharedMcts(Arc<SharedMctsBackend>),
}

pub(crate) struct DfpnBackend {
    pub(crate) solver: DfpnSolver,
    pub(crate) abort: Arc<AtomicBool>,
}

pub(crate) struct SharedMctsBackend {
    pub(crate) searcher: SharedTreeMcts,
    pub(crate) abort: Arc<AtomicBool>,
}

pub(crate) fn run_with_abort_deadline<T>(
    abort: &Arc<AtomicBool>,
    limit: Option<Duration>,
    task: impl FnOnce() -> T,
) -> T {
    let timer = limit.map(|limit| {
        let abort = Arc::clone(abort);
        let (cancel_tx, cancel_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            if cancel_rx.recv_timeout(limit).is_err() {
                abort.store(true, Ordering::Relaxed);
            }
        });
        (cancel_tx, handle)
    });
    let result = task();
    if let Some((cancel_tx, handle)) = timer {
        let _ = cancel_tx.send(());
        let _ = handle.join();
    }
    result
}

impl SearchBackend {
    pub(crate) fn speculative(hash_mb: usize, spec_top_n: usize) -> Self {
        if spec_top_n == 0 {
            // Only the root mate-safety counters are reported; per-node
            // counters and cost timers stay off in production searches.
            let diagnostics = Arc::new(
                if NMP_DIAGNOSTICS.load(Ordering::Relaxed)
                    || ASPIRATION_DIAGNOSTICS.load(Ordering::Relaxed)
                {
                    SearchDiagnostics::counters_only()
                } else {
                    SearchDiagnostics::root_safety_only()
                },
            );
            return Self::Sequential(Arc::new(SequentialBackend {
                searcher: Arc::new(Searcher::with_diagnostics(
                    Tt::new(hash_mb),
                    diagnostics.clone(),
                )),
                diagnostics,
            }));
        }
        Self::Speculative(Arc::new(SpeculativeSearcher::new(
            Tt::new(hash_mb),
            spec_top_n,
        )))
    }

    pub(crate) fn lazy_smp(hash_mb: usize, workers: usize) -> Self {
        let flags = LAZY_FLAGS.load(Ordering::Relaxed);
        let searcher = if LAZY_DIAGNOSTICS.load(Ordering::Relaxed)
            || NMP_DIAGNOSTICS.load(Ordering::Relaxed)
            || ASPIRATION_DIAGNOSTICS.load(Ordering::Relaxed)
        {
            LazySmpSearcher::diagnostic(workers, flags, hash_mb)
        } else {
            LazySmpSearcher::with_flags_and_hash_mb(Tt::new(hash_mb), workers, flags, hash_mb)
        };
        Self::LazySmp(Arc::new(searcher))
    }

    pub(crate) fn dfpn() -> Self {
        Self::Dfpn(Arc::new(DfpnBackend {
            solver: DfpnSolver,
            abort: Arc::new(AtomicBool::new(false)),
        }))
    }

    pub(crate) fn shared_mcts() -> Self {
        Self::SharedMcts(Arc::new(SharedMctsBackend {
            searcher: SharedTreeMcts::default(),
            abort: Arc::new(AtomicBool::new(false)),
        }))
    }

    pub(crate) fn set_quiet_order_model(
        &self,
        model: Arc<sekirei_core::search::quiet_order::QuietOrderModel>,
    ) {
        match self {
            Self::Sequential(backend) => backend.searcher.set_quiet_order_model(model),
            Self::Speculative(searcher) => searcher.set_quiet_order_model(model),
            Self::LazySmp(searcher) => searcher.set_quiet_order_model(model),
            Self::Dfpn(_) | Self::SharedMcts(_) => {}
        }
    }

    pub(crate) fn abort_flag(&self) -> Arc<AtomicBool> {
        match self {
            Self::Sequential(s) => s.searcher.abort_flag(),
            Self::Speculative(s) => s.abort_flag(),
            Self::LazySmp(s) => s.abort_flag(),
            Self::Dfpn(s) => Arc::clone(&s.abort),
            Self::SharedMcts(s) => Arc::clone(&s.abort),
        }
    }

    pub(crate) fn reset_abort_flag(&self) {
        match self {
            Self::Sequential(s) => s.searcher.reset_abort_flag(),
            Self::Speculative(s) => s.reset_abort_flag(),
            Self::LazySmp(s) => s.reset_abort_flag(),
            Self::Dfpn(s) => s.abort.store(false, Ordering::Relaxed),
            Self::SharedMcts(s) => s.abort.store(false, Ordering::Relaxed),
        }
    }

    pub(crate) fn clear_tt(&self) {
        match self {
            Self::Sequential(s) => s.searcher.clear_tt(),
            Self::Speculative(s) => s.clear_tt(),
            Self::LazySmp(s) => s.clear_tt(),
            Self::Dfpn(_) => {}
            Self::SharedMcts(_) => {}
        }
    }

    pub(crate) fn probe_tt(&self, hash: u64) -> Option<sekirei_core::mv::Move> {
        match self {
            Self::Sequential(s) => s.searcher.probe_tt(hash),
            Self::Speculative(s) => s.probe_tt(hash),
            Self::LazySmp(s) => s.probe_tt(hash),
            Self::Dfpn(_) => None,
            Self::SharedMcts(_) => None,
        }
    }

    pub(crate) fn search(
        &self,
        board: &mut Board,
        config: SearchConfig,
        position_history: &PositionHistory,
    ) -> SearchResult {
        if let Some(outcome) = position_history.outcome_at_current_position() {
            let score = match outcome {
                RepetitionOutcome::Draw => 0,
                RepetitionOutcome::PerpetualCheck(loser) if loser == board.side_to_move => {
                    -MATE_SCORE + 1
                }
                RepetitionOutcome::PerpetualCheck(_) => MATE_SCORE - 1,
            };
            return SearchResult::new(
                fallback_legal_move(board),
                score,
                0,
                0,
                Duration::ZERO,
                0,
                Vec::new(),
            );
        }
        match self {
            Self::Sequential(s) => s.searcher.new_search(),
            Self::Speculative(s) => s.new_search(),
            Self::LazySmp(s) => s.new_search(),
            _ => {}
        }
        match self {
            Self::Sequential(s) => {
                let before = s.diagnostics.snapshot();
                let nmp_before = s.diagnostics.nmp_snapshot();
                let aspiration_before = ASPIRATION_DIAGNOSTICS
                    .load(Ordering::Relaxed)
                    .then(|| s.diagnostics.aspiration_snapshot());
                let info = s
                    .searcher
                    .search_with_history(board, config, position_history);
                let mut result = normalize_sequential_result(info);
                result.root_safety = Some(diagnostics_delta(s.diagnostics.snapshot(), before));
                if let Some(before) = aspiration_before {
                    result.aspiration_stats = vec![aspiration_delta(
                        s.diagnostics.aspiration_snapshot(),
                        before,
                    )];
                }
                if NMP_DIAGNOSTICS.load(Ordering::Relaxed) {
                    result.nmp_stats = vec![nmp_delta(s.diagnostics.nmp_snapshot(), nmp_before)];
                }
                result
            }
            Self::Speculative(s) => normalize_spec_result(s.search_with_history_and_diagnostics(
                board,
                config,
                position_history,
            )),
            Self::LazySmp(s) => {
                let nmp_before = s.nmp_stats();
                let aspiration_before = (ASPIRATION_DIAGNOSTICS.load(Ordering::Relaxed)
                    || LAZY_DIAGNOSTICS.load(Ordering::Relaxed))
                .then(|| s.aspiration_stats());
                let (info, lazy_root_hints, lazy_worker_tt_reuse) = s
                    .try_search_with_history_and_root_hint_effectiveness(
                        board,
                        config,
                        position_history,
                    )
                    .expect("USI generation manager must serialize Lazy SMP searches");
                let result = info.result;
                let base = SearchResult::new(
                    result.best_move.or_else(|| fallback_legal_move(board)),
                    result.score,
                    result.depth,
                    info.total_nodes,
                    // The selected worker's duration is not the duration of
                    // the Lazy SMP group; use wall time for truthful NPS and
                    // USI timing diagnostics.
                    info.elapsed,
                    result.hashfull,
                    result.pv,
                );
                SearchResult {
                    worker_stats: info.worker_results,
                    lazy_worker_tt_reuse,
                    lazy_tt_writes: info.tt_writes,
                    lazy_work_overlap: info.work_overlap,
                    lazy_root_hints,
                    lazy_retirement: s.retirement_stats(),
                    cooperative_root: s.cooperative_root_stats(),
                    cooperative_root_wait: s.cooperative_root_wait_stats(),
                    nmp_stats: s
                        .nmp_stats()
                        .into_iter()
                        .zip(nmp_before)
                        .map(|(after, before)| nmp_delta(after, before))
                        .collect(),
                    aspiration_stats: aspiration_before
                        .map(|before| {
                            s.aspiration_stats()
                                .into_iter()
                                .zip(before)
                                .map(|(after, before)| aspiration_delta(after, before))
                                .collect()
                        })
                        .unwrap_or_default(),
                    ..base
                }
            }
            Self::Dfpn(s) => {
                let started = Instant::now();
                let result = run_with_abort_deadline(&s.abort, config.time_limit, || {
                    s.solver.solve_with_abort(
                        board,
                        DfpnConfig {
                            max_depth: config.max_depth.min(u16::MAX as u32) as u16,
                            node_limit: config.node_limit.unwrap_or(100_000),
                            ..DfpnConfig::default()
                        },
                        &s.abort,
                    )
                });
                normalize_dfpn_result(board, config.max_depth, result, started.elapsed())
            }
            Self::SharedMcts(s) => {
                let started = Instant::now();
                let info = run_with_abort_deadline(&s.abort, config.time_limit, || {
                    s.searcher.search_with_abort(
                        board,
                        SharedTreeMctsConfig {
                            simulations: config.node_limit.unwrap_or(128).min(u32::MAX as u64)
                                as u32,
                            max_depth: config.max_depth.min(u16::MAX as u32) as u16,
                            share_transpositions: true,
                        },
                        &sekirei_core::mcts::UniformPolicy,
                        &MaterialValue,
                        &s.abort,
                    )
                });
                let base = SearchResult::new(
                    info.best_move.or_else(|| fallback_legal_move(board)),
                    info.score,
                    config.max_depth,
                    info.nodes as u64,
                    started.elapsed(),
                    0,
                    info.best_move.into_iter().collect(),
                );
                SearchResult {
                    shared_mcts_stats: Some((
                        info.simulations,
                        info.nodes,
                        info.transposition_hits,
                    )),
                    ..base
                }
            }
        }
    }
}
