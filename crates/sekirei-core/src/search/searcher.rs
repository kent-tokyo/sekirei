//! The iterative-deepening `Searcher`.

use super::*;

/// TM_MODE 1: whether to stop after a completed iteration. The soft limit
/// is scaled by the best move's stability (`TM_STAB_MAX` percent after a
/// change, `TM_STAB_STEP` less per further unchanged iteration, at least
/// `TM_STAB_MIN`) and raised by a falling score (`drop / TM_DROP_DIV`, at
/// most half again).
pub(super) fn tm_scaled_soft_expired(
    elapsed: std::time::Duration,
    soft_limit: Option<std::time::Duration>,
    depth: u32,
    stable_iters: u32,
    drop: i32,
) -> bool {
    let Some(soft) = soft_limit else {
        return false;
    };
    if depth < 4 {
        return false;
    }
    let stab =
        (p::TM_STAB_MAX() - p::TM_STAB_STEP() * stable_iters.min(64) as i32).max(p::TM_STAB_MIN());
    let drop_pct = 100 + (drop.max(0) * 100 / p::TM_DROP_DIV().max(1)).min(50);
    let limit_ms = soft.as_millis() as u64 * stab.max(1) as u64 / 100 * drop_pct as u64 / 100;
    elapsed.as_millis() as u64 >= limit_ms
}

/// Search pruning switches used by diagnostic ablations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PruningConfig {
    /// Enable null-move pruning and its verification search.
    pub null_move: bool,
    /// Enable root and recursive late-move reductions, including V2's
    /// fallback reduced probes. Other shallow pruning remains independent.
    pub late_move_reduction: bool,
    /// Search young brothers in parallel on the Rayon pool (YBW). Lazy SMP
    /// workers already occupy the pool and search sequentially.
    pub ybw_split: bool,
}

impl Default for PruningConfig {
    fn default() -> Self {
        Self {
            null_move: true,
            late_move_reduction: true,
            ybw_split: true,
        }
    }
}

// ============================================================
// Searcher
// ============================================================

/// Sequential (with YBW-parallel helper threads) iterative-deepening alpha-beta searcher.
pub struct Searcher {
    pub(super) tt: Arc<Tt>,
    /// Exposed for USI "stop" command — set to true to abort an in-progress search
    pub(super) external_abort: Arc<AtomicBool>,
    pub(super) diagnostics: Option<Arc<SearchDiagnostics>>,
    pub(super) eval_cache: Option<Arc<EvalCache>>,
    pub(super) pruning: PruningConfig,
    /// Move-ordering history, countermoves and eval correction, kept from
    /// one search to the next within a game and cleared with the TT
    /// (`clear_tt`, on a new game). Killers stay per search.
    pub(super) history: Arc<HistoryTable>,
    pub(super) countermoves: Arc<CountermoveTable>,
    /// Plies added to every iterative-deepening iteration (Lazy SMP helper
    /// workers use 1 so that they search one ply ahead of the main worker).
    pub(super) depth_skew: u32,
    /// Deterministic rotation applied to the first root iteration only.
    /// Lazy SMP can use this to make helpers examine different root moves
    /// before the shared TT has enough information to diversify them.
    pub(super) root_order_offset: usize,
    /// Use the full root LMR reduction instead of the usual one-ply relief.
    /// Lazy SMP may enable this only for helper workers as an opt-in
    /// experiment; ordinary searches and worker 0 keep the established path.
    pub(super) full_root_lmr: bool,
    /// Lazy SMP helpers leave the bounded root proof to the primary worker.
    pub(crate) allow_selective_mate: bool,
    /// Optional Lazy SMP channel. Helpers publish only fully completed root
    /// iterations; worker 0 may use a same-or-deeper move as ordering advice
    /// on its next iteration. Scores and bounds are deliberately not shared.
    pub(super) root_hint: Option<RootHintEndpoint>,
    pub(super) retirement: Option<RetirementEndpoint>,
}

impl Searcher {
    /// Create a searcher backed by the given shared transposition table.
    pub fn new(tt: Arc<Tt>) -> Self {
        Self::with_abort_flag(tt, Arc::new(AtomicBool::new(false)))
    }

    /// Create a searcher using a caller-owned abort flag. This lets independent
    /// Lazy SMP workers stop as one group without sharing mutable search state.
    pub fn with_abort_flag(tt: Arc<Tt>, external_abort: Arc<AtomicBool>) -> Self {
        Self::with_options(tt, external_abort, PruningConfig::default(), None)
    }

    /// Create a searcher using a caller-owned abort flag and diagnostics.
    ///
    /// Lazy SMP uses this only for explicitly enabled scaling measurements;
    /// production workers keep [`Self::with_abort_flag`] and therefore pay no
    /// per-node diagnostic-counter cost.
    pub fn with_abort_flag_and_diagnostics(
        tt: Arc<Tt>,
        external_abort: Arc<AtomicBool>,
        diagnostics: Arc<SearchDiagnostics>,
    ) -> Self {
        Self::with_options(
            tt,
            external_abort,
            PruningConfig::default(),
            Some(diagnostics),
        )
    }

    /// Create a searcher with explicit pruning switches for controlled diagnostics.
    /// The default [`Self::new`] path keeps all production pruning enabled.
    pub fn with_pruning(tt: Arc<Tt>, pruning: PruningConfig) -> Self {
        Self::with_options(tt, Arc::new(AtomicBool::new(false)), pruning, None)
    }

    /// Create a searcher with controlled pruning and opt-in diagnostics.
    pub fn with_pruning_and_diagnostics(
        tt: Arc<Tt>,
        pruning: PruningConfig,
        diagnostics: Arc<SearchDiagnostics>,
    ) -> Self {
        Self::with_options(
            tt,
            Arc::new(AtomicBool::new(false)),
            pruning,
            Some(diagnostics),
        )
    }

    /// Create a searcher that records optional move-ordering diagnostics.
    pub fn with_diagnostics(tt: Arc<Tt>, diagnostics: Arc<SearchDiagnostics>) -> Self {
        Self::with_options(
            tt,
            Arc::new(AtomicBool::new(false)),
            PruningConfig::default(),
            Some(diagnostics),
        )
    }

    pub(super) fn with_options(
        tt: Arc<Tt>,
        external_abort: Arc<AtomicBool>,
        pruning: PruningConfig,
        diagnostics: Option<Arc<SearchDiagnostics>>,
    ) -> Self {
        Self {
            tt,
            external_abort,
            diagnostics,
            eval_cache: active_eval_cache(),
            pruning,
            history: Arc::new(HistoryTable::new()),
            countermoves: Arc::new(CountermoveTable::new()),
            depth_skew: 0,
            root_order_offset: 0,
            full_root_lmr: false,
            allow_selective_mate: true,
            root_hint: None,
            retirement: None,
        }
    }

    /// Returns an `Arc` to the abort flag; store `true` to stop the search early.
    pub fn abort_flag(&self) -> Arc<AtomicBool> {
        self.external_abort.clone()
    }

    /// Clear a previous stop signal before starting a new search.
    pub fn reset_abort_flag(&self) {
        self.external_abort.store(false, Ordering::Relaxed);
    }

    /// Probe the TT for a legal ponder hint in the current position.
    pub fn probe_tt(&self, hash: u64) -> Option<Move> {
        self.tt.probe(hash).and_then(|entry| entry.mv)
    }

    /// Clear all cached positions before a new unrelated game.
    pub fn clear_tt(&self) {
        self.tt.clear();
        self.clear_worker_state();
    }

    /// Reset private evaluation and move-ordering state without clearing a
    /// transposition table shared with other Lazy SMP workers.
    pub(crate) fn clear_worker_state(&self) {
        if let Some(cache) = &self.eval_cache {
            cache.clear();
        }
        self.history.clear();
        self.countermoves.clear();
    }

    /// Age the TT entries of earlier searches (call once per `go`).
    pub fn new_search(&self) {
        self.tt.new_search();
    }

    #[cfg(test)]
    pub(crate) fn tt_search_count(&self) -> u64 {
        self.tt.search_count()
    }

    /// Search every iteration `skew` plies deeper (Lazy SMP helper workers).
    pub fn set_depth_skew(&mut self, skew: u32) {
        self.depth_skew = skew;
    }

    /// Rotate the initial root ordering by `offset` moves. Iterative-deepening
    /// feedback replaces this seed after the first completed root search.
    pub fn set_root_order_offset(&mut self, offset: usize) {
        self.root_order_offset = offset;
    }

    /// Remove the usual one-ply root-LMR relief. This crate-private control is
    /// used only by an opt-in Lazy SMP helper experiment.
    pub(crate) fn set_full_root_lmr(&mut self, enabled: bool) {
        self.full_root_lmr = enabled;
    }

    #[cfg(test)]
    pub(crate) fn full_root_lmr_enabled(&self) -> bool {
        self.full_root_lmr
    }

    pub(crate) fn set_retirement(&mut self, channel: Arc<HelperRetirement>, worker: usize) {
        self.retirement = Some(RetirementEndpoint { channel, worker });
    }

    /// Connect this searcher to an invocation-scoped Lazy SMP root-hint slot.
    pub(crate) fn set_root_hint_channel(&mut self, channel: Arc<RootHintChannel>, worker: usize) {
        self.root_hint = Some(RootHintEndpoint { channel, worker });
    }

    /// Enable or disable parallel young-brothers splitting (Lazy SMP workers
    /// search sequentially).
    pub fn set_ybw_split(&mut self, enabled: bool) {
        self.pruning.ybw_split = enabled;
    }

    /// Run iterative-deepening search from the current position up to `config.max_depth`
    /// or until a time limit / abort signal fires, returning the best line found.
    ///
    /// Call [`Self::reset_abort_flag`] before reusing a searcher after an abort.
    pub fn search(&self, board: &mut Board, config: SearchConfig) -> SearchInfo {
        let history = PositionHistory::initial(board.hash());
        self.search_impl(board, config, None, true, &history, SearchTraces::default())
    }

    /// Search a position together with its already-played game history.
    ///
    /// Repetition outcomes are history dependent and therefore are detected
    /// before transposition-table probing or storage.  The supplied history
    /// must end at `board`'s current hash.
    pub fn search_with_history(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
    ) -> SearchInfo {
        debug_assert_eq!(
            history.entries().last().map(|entry| entry.hash),
            Some(board.hash())
        );
        self.search_impl(board, config, None, true, history, SearchTraces::default())
    }

    pub(crate) fn search_worker_with_history(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
        root_mate_result: &mut RootMateResult,
    ) -> SearchInfo {
        self.search_impl(
            board,
            config,
            None,
            true,
            history,
            SearchTraces {
                root_mate_result: Some(root_mate_result),
                ..SearchTraces::default()
            },
        )
    }

    /// Run a normal history-aware search and retain each completed iteration.
    ///
    /// This is opt-in diagnostic instrumentation. It records only passes that
    /// finished before a hard stop, so an interrupted deeper pass cannot be
    /// mistaken for a stable root result.
    pub fn search_with_history_trace(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
    ) -> (SearchInfo, Vec<SearchIteration>) {
        debug_assert_eq!(
            history.entries().last().map(|entry| entry.hash),
            Some(board.hash())
        );
        let mut trace = Vec::new();
        let info = self.search_impl(
            board,
            config,
            None,
            true,
            history,
            SearchTraces {
                iterations: Some(&mut trace),
                multi_pv: None,
                ..SearchTraces::default()
            },
        );
        (info, trace)
    }

    /// Run bounded MultiPV search and retain only fully completed candidate
    /// sets. All candidates share one budget and one completed root depth.
    pub fn search_multi_pv_with_history_trace(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
    ) -> (SearchInfo, Vec<MultiPvIteration>) {
        debug_assert_eq!(
            history.entries().last().map(|entry| entry.hash),
            Some(board.hash())
        );
        let mut trace = Vec::new();
        let info = self.search_impl(
            board,
            config,
            None,
            true,
            history,
            SearchTraces {
                iterations: None,
                multi_pv: Some(&mut trace),
                ..SearchTraces::default()
            },
        );
        (info, trace)
    }

    /// Run a history-aware search without the production-only root mate safety
    /// filter. This is exclusively for controlled diagnostics: callers must
    /// not use it to choose an engine move.
    pub fn search_with_history_without_root_mate_safety(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
    ) -> SearchInfo {
        debug_assert_eq!(
            history.entries().last().map(|entry| entry.hash),
            Some(board.hash())
        );
        self.search_impl(board, config, None, false, history, SearchTraces::default())
    }

    /// Diagnostic counterpart to [`Self::search_with_history_trace`] with the
    /// root mate safety filter disabled.
    pub fn search_with_history_trace_without_root_mate_safety(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
    ) -> (SearchInfo, Vec<SearchIteration>) {
        debug_assert_eq!(
            history.entries().last().map(|entry| entry.hash),
            Some(board.hash())
        );
        let mut trace = Vec::new();
        let info = self.search_impl(
            board,
            config,
            None,
            false,
            history,
            SearchTraces {
                iterations: Some(&mut trace),
                multi_pv: None,
                ..SearchTraces::default()
            },
        );
        (info, trace)
    }

    /// Search a bounded position label without the expensive shallow
    /// root-mate safety filter used for interactive move selection.
    ///
    /// The label search still uses the same legal move generator, alpha-beta,
    /// evaluator, and explicit node/time budget. Omitting the root-only
    /// filter keeps a finite label budget meaningful on positions with many
    /// drops; it must not be used to choose a production USI move.
    pub fn search_for_teacher(&self, board: &mut Board, config: SearchConfig) -> SearchInfo {
        let history = PositionHistory::initial(board.hash());
        self.search_impl(
            board,
            config,
            None,
            false,
            &history,
            SearchTraces::default(),
        )
    }

    /// Search while fixing the root move to `root_move`.
    ///
    /// This is intentionally a diagnostic API: it uses the same iterative
    /// deepening, evaluator, TT, and node budget as [`Self::search`], but
    /// restricts the root to one already-legal move.  It enables actual-move
    /// versus alternative-move comparisons without treating the played move as
    /// a correctness label or changing normal engine behavior.
    pub fn search_root_move(
        &self,
        board: &mut Board,
        config: SearchConfig,
        root_move: Move,
    ) -> SearchInfo {
        let history = PositionHistory::initial(board.hash());
        self.search_root_move_with_history(board, config, root_move, &history)
    }

    /// Search while fixing the root move and preserving an already-played
    /// history for repetition adjudication.
    pub fn search_root_move_with_history(
        &self,
        board: &mut Board,
        config: SearchConfig,
        root_move: Move,
        history: &PositionHistory,
    ) -> SearchInfo {
        debug_assert_eq!(
            history.entries().last().map(|entry| entry.hash),
            Some(board.hash())
        );
        if !MoveBuffer::legal(board).as_slice().contains(&root_move) {
            return SearchInfo {
                best_move: None,
                score: 0,
                depth: 0,
                nodes: 0,
                elapsed: Duration::ZERO,
                hashfull: self.tt.hashfull(),
                bound: SearchBound::Unknown,
                completed_bound: SearchBound::Unknown,
                aborted: false,
                abort_reason: "none",
                pv: Vec::new(),
            };
        }
        self.search_impl(
            board,
            config,
            Some(root_move),
            true,
            history,
            SearchTraces::default(),
        )
    }

    /// Search an explicit set of legal root candidates independently.
    ///
    /// Illegal candidates are ignored. Each returned result is isolated to
    /// its root move and the caller's board is restored after every search.
    /// The supplied order is not treated as an engine ranking or correctness
    /// label.
    pub fn search_root_candidates(
        &self,
        board: &mut Board,
        config: SearchConfig,
        candidates: &[Move],
    ) -> Vec<RootCandidateInfo> {
        let history = PositionHistory::initial(board.hash());
        self.search_root_candidates_with_history(board, config, candidates, &history)
    }

    /// Search explicit root candidates while preserving the supplied game
    /// history. Candidate searches remain individually isolated.
    pub fn search_root_candidates_with_history(
        &self,
        board: &mut Board,
        config: SearchConfig,
        candidates: &[Move],
        history: &PositionHistory,
    ) -> Vec<RootCandidateInfo> {
        debug_assert_eq!(
            history.entries().last().map(|entry| entry.hash),
            Some(board.hash())
        );
        let legal = MoveBuffer::legal(board);
        let mut selected = Vec::new();
        for candidate in candidates.iter().copied() {
            if legal.as_slice().contains(&candidate) && !selected.contains(&candidate) {
                selected.push(candidate);
            }
        }
        selected
            .iter()
            .copied()
            .map(|root_move| {
                self.reset_abort_flag();
                let info = self.search_root_move_with_history(board, config, root_move, history);
                RootCandidateInfo { root_move, info }
            })
            .collect()
    }

    pub(super) fn search_impl(
        &self,
        board: &mut Board,
        config: SearchConfig,
        root_move: Option<Move>,
        root_mate_safety: bool,
        history: &PositionHistory,
        mut traces: SearchTraces<'_>,
    ) -> SearchInfo {
        // Root ordering belongs to one iterative-deepening invocation. The
        // state is thread-local for a cheap hot path, but Rayon may schedule a
        // different logical Lazy SMP worker on the same thread on the next
        // `go`. Clear it here so ordering cannot leak across searches, engine
        // instances, or logical workers.
        reset_root_order_state();
        if p::HIST_KEEP() == 0 {
            self.history.clear();
            self.countermoves.clear();
        } else if p::HIST_AGE() < 16 {
            self.history.age(p::HIST_AGE());
        }
        let state = Arc::new(SearchState {
            tt: self.tt.clone(),
            budget: Arc::new(Budget::new(
                config.time_limit,
                config.node_limit,
                self.external_abort.clone(),
            )),
            killers: KillerTable::new(),
            history: self.history.clone(),
            countermoves: self.countermoves.clone(),
            diagnostics: self.diagnostics.clone(),
            eval_cache: self.eval_cache.clone(),
            pruning: self.pruning,
            retirement: self.retirement.clone(),
        });

        let mut best_move = None;
        let mut best_score = NEG_INF;
        let mut done_depth = 0;
        let mut prev_best: Option<Move> = None;
        let mut bound = SearchBound::Unknown;
        let mut best_pv = Vec::new();
        let mut root_mate_safety_cache = RootMateSafetyCache::default();
        let game_history = history;
        let history = &SearchHistory::root(history);
        let mut mate_probe_attempted = false;
        let mut countermate_attempted = false;
        let mut rejected_root_moves = Vec::new();
        // TM_MODE 1: completed iterations with an unchanged best move, and
        // the previous iteration's score.
        let mut stable_iters = 0u32;
        let mut prev_score: Option<i32> = None;
        // Capture the invocation token once. A helper from an earlier `go`
        // retains its old token and therefore cannot publish into this one.
        let root_hint_generation = self
            .root_hint
            .as_ref()
            .map(|endpoint| endpoint.channel.current_generation());

        // This history belongs to one go and one worker. MultiPV and fixed-root
        // diagnostics retain their existing aspiration policy.
        let adaptive_aspiration =
            p::ASP_VOLATILITY() != 0 && config.multi_pv.max(1) == 1 && root_move.is_none();
        let mut score_changes = aspiration::ScoreChanges::default();
        let mut retirement_previous = None;
        let mut contribution_previous = [0u64; 2];
        for iteration in 1..=config.max_depth {
            let depth = iteration + self.depth_skew;
            if depth > config.max_depth {
                break;
            }
            let requested_lines = if root_move.is_some() || traces.multi_pv.is_none() {
                1
            } else {
                config.multi_pv.max(1)
            };
            let mut excluded = rejected_root_moves.clone();
            let mut candidates = Vec::new();
            let mut primary = None;
            for rank in 1..=requested_lines {
                let root_hint = self.root_hint.as_ref().and_then(|endpoint| {
                    (endpoint.worker == 0
                        && rank == 1
                        && config.multi_pv.max(1) == 1
                        && root_move.is_none())
                    .then_some(())
                    .and_then(|()| {
                        endpoint
                            .channel
                            .move_at_least(root_hint_generation.unwrap_or(0), depth)
                            .map(|mv| RootHintOrder {
                                mv,
                                generation: root_hint_generation.unwrap_or(0),
                                channel: endpoint.channel.clone(),
                            })
                    })
                });
                // Keep eligibility even if the first helper publication arrives on retry.
                let root_hint_context = if p::ROOT_HINT_RETRY() != 0 {
                    root_hint_retry::Context::eligible(
                        self.root_hint.as_ref(),
                        root_hint_generation.unwrap_or(0),
                        rank,
                        config.multi_pv.max(1),
                        root_move,
                    )
                } else {
                    None
                };
                let candidate = root_search_with_window(
                    &state,
                    board,
                    depth,
                    best_score,
                    &excluded,
                    root_move,
                    root_mate_safety,
                    history,
                    self.root_order_offset,
                    self.full_root_lmr,
                    Some(&mut root_mate_safety_cache),
                    root_hint,
                    adaptive_aspiration.then(|| score_changes.initial_delta(p::ASP_DELTA())),
                    root_hint_context,
                    rejected_root_moves.is_empty(),
                );
                if rank == 1 {
                    primary = Some(candidate);
                }
                if state.budget.should_abort() {
                    break;
                }
                let Some(root_move) = candidate.0 else {
                    break;
                };
                let pv = extract_pv(&self.tt, board, Some(root_move), depth);
                candidates.push(MultiPvCandidate {
                    rank,
                    root_move,
                    score: candidate.1,
                    bound: candidate.2,
                    pv,
                });
                excluded.push(root_move);
            }

            if state.budget.should_abort() {
                // The interrupted iteration only reports a move whose search
                // at this depth completed inside the window (the previous
                // best failed low or was beaten), so it is the better choice.
                let interrupted_move = primary.and_then(|candidate| candidate.0);
                if depth > 1 && interrupted_move.is_some() {
                    best_move = interrupted_move;
                }
                break;
            }

            let Some((mut m, mut score, root_bound)) = primary else {
                break;
            };
            if p::ROOT_COUNTERMATE() != 0
                && root_mate_safety
                && root_move.is_none()
                && config.multi_pv.max(1) == 1
                && self.allow_selective_mate
                && !countermate_attempted
                && depth >= 4
                && board.ply >= 80
                && score.abs() < MATE_SCORE - 1000
                && root_bound == SearchBound::Exact
                && !board.hand(board.side_to_move.flip()).is_empty()
                && let Some(blunder) = m
            {
                countermate_attempted = true;
                if let Some(mate_plies) = root_safety::selective_countermate_probe(
                    &state.budget,
                    board,
                    game_history,
                    blunder,
                    config.time_limit,
                    self.external_abort.clone(),
                    true,
                ) {
                    let mut losses = vec![blunder];
                    // Try at most two alternatives. A second certified loss
                    // must not displace the original completed result.
                    for _ in 0..2 {
                        let alternative = root_search_with_window(
                            &state,
                            board,
                            depth,
                            score,
                            &losses,
                            None,
                            root_mate_safety,
                            history,
                            self.root_order_offset,
                            self.full_root_lmr,
                            Some(&mut root_mate_safety_cache),
                            None,
                            None,
                            None,
                            false,
                        );
                        let (Some(survivor), survivor_score, SearchBound::Exact) = alternative
                        else {
                            break;
                        };
                        if survivor_score <= -MATE_SCORE + mate_plies as i32 + 1
                            || !root_safety::can_budget_root_proof(&state.budget, config.time_limit)
                        {
                            break;
                        }
                        if root_safety::selective_countermate_probe(
                            &state.budget,
                            board,
                            game_history,
                            survivor,
                            config.time_limit,
                            self.external_abort.clone(),
                            false,
                        )
                        .is_some()
                        {
                            losses.push(survivor);
                            continue;
                        }
                        if state.budget.should_abort() {
                            break;
                        }

                        if let Some(result) = traces.root_mate_result.as_deref_mut() {
                            for (slot, &mv) in result.rejected_moves.iter_mut().zip(&losses) {
                                *slot = Some(mv);
                            }
                        }
                        rejected_root_moves = losses;
                        m = Some(survivor);
                        score = survivor_score;
                        if let Some(candidate) = candidates.first_mut() {
                            candidate.root_move = survivor;
                            candidate.score = score;
                            candidate.pv = extract_pv(&self.tt, board, m, depth);
                        }
                        break;
                    }
                }
            }
            if let Some(trace) = traces.multi_pv.as_deref_mut()
                && !candidates.is_empty()
            {
                trace.push(MultiPvIteration {
                    depth,
                    nodes: state.budget.nodes(),
                    candidates: candidates.clone(),
                });
            }

            if adaptive_aspiration {
                score_changes.completed(score, root_bound);
            }
            best_move = m.or(best_move);
            best_score = score;
            done_depth = depth;
            bound = root_bound;
            if let Some(candidate) = candidates.first() {
                best_pv.clone_from(&candidate.pv);
            }
            if root_bound == SearchBound::Exact
                && config.multi_pv.max(1) == 1
                && root_move.is_none()
                && let (Some(endpoint), Some(completed_move), Some(generation)) =
                    (&self.root_hint, m, root_hint_generation)
                && endpoint.worker > 0
            {
                endpoint
                    .channel
                    .publish(generation, depth, endpoint.worker, completed_move);
            }

            let retire = if root_bound == SearchBound::Exact {
                if let (Some(endpoint), Some(mv)) = (&self.retirement, best_move) {
                    let stable = retirement_previous == Some(mv);
                    retirement_previous = Some(mv);
                    let current = endpoint.channel.contribution(endpoint.worker);
                    let recent = current.saturating_sub(contribution_previous[0]);
                    contribution_previous = [contribution_previous[1], current];
                    endpoint
                        .channel
                        .completed(endpoint.worker, depth, mv, stable, recent)
                } else {
                    false
                }
            } else {
                false
            };

            if let Some(trace) = traces.iterations.as_deref_mut() {
                let diagnostics = state
                    .diagnostics
                    .as_ref()
                    .map(|observer| observer.snapshot());
                let pv = candidates
                    .first()
                    .map(|candidate| candidate.pv.clone())
                    .unwrap_or_else(|| extract_pv(&self.tt, board, best_move, depth));
                trace.push(SearchIteration {
                    depth,
                    best_move,
                    score,
                    nodes: state.budget.nodes(),
                    bound: root_bound,
                    pv,
                    root_mate_in_one_nodes: diagnostics
                        .map(|snapshot| snapshot.root_mate_in_one_nodes),
                    root_mate_blunder_nodes: diagnostics
                        .map(|snapshot| snapshot.root_mate_blunder_nodes),
                });
            }

            if state.budget.should_abort() || score.abs() >= MATE_SCORE - 1000 {
                break;
            }
            if p::ROOT_SELECTIVE_MATE() != 0
                && root_mate_safety
                && root_move.is_none()
                && config.multi_pv.max(1) == 1
                && self.allow_selective_mate
                && !mate_probe_attempted
                && depth >= 6
                && root_bound == SearchBound::Exact
                && score >= 300
            {
                mate_probe_attempted = true;
                if let Some(line) = root_safety::selective_mate_probe(
                    &state.budget,
                    board,
                    game_history,
                    config.time_limit,
                    self.external_abort.clone(),
                ) && let Some(first) = line.first().copied()
                {
                    best_move = Some(first);
                    best_score = MATE_SCORE - line.len() as i32;
                    best_pv = line;
                    // The strategy proves mate by this ply, not its shortest distance.
                    bound = SearchBound::Lower;
                    if let Some(result) = traces.root_mate_result.as_deref_mut() {
                        result.proved_win = true;
                    }
                    break;
                }
            }

            if retire {
                break;
            }
            if best_move == prev_best {
                stable_iters += 1;
            } else {
                stable_iters = 0;
            }
            let stop = if p::TM_MODE() == 0 {
                soft_limit_expired(
                    &state.budget,
                    config.soft_limit,
                    depth,
                    best_move == prev_best,
                )
            } else {
                tm_scaled_soft_expired(
                    state.budget.elapsed(),
                    config.soft_limit,
                    depth,
                    stable_iters,
                    prev_score.map_or(0, |ps| ps - score),
                )
            };
            if stop {
                break;
            }
            prev_best = best_move;
            prev_score = Some(score);
        }

        // Even if the hard deadline fires before depth 1 completes, return a
        // legal move whenever the position has one. This keeps a slow or
        // heavily contended environment from producing an invalid bestmove.
        if best_move.is_none() {
            let legal = MoveBuffer::legal(board);
            best_move = root_move
                .filter(|candidate| legal.as_slice().contains(candidate))
                .or_else(|| legal.as_slice().first().copied());
            if best_move.is_some() {
                best_score = evaluate_for_search(&state, board);
            }
        }
        let pv = if best_pv.is_empty() {
            extract_pv(&self.tt, board, best_move, done_depth)
        } else {
            best_pv
        };

        let aborted = state.budget.should_abort();
        let completed_bound = bound;
        let bound = if aborted { SearchBound::Unknown } else { bound };
        SearchInfo {
            best_move,
            score: best_score,
            depth: done_depth,
            nodes: state.budget.nodes(),
            elapsed: state.budget.elapsed(),
            hashfull: self.tt.hashfull(),
            bound,
            completed_bound,
            pv,
            aborted,
            abort_reason: state.budget.abort_reason(),
        }
    }
}
