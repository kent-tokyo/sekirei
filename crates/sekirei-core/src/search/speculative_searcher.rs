//! The speculative multi-task searcher.

use super::*;

/// Search statistics returned by `SpeculativeSearcher`
pub struct SpecSearchInfo {
    /// Best move found, if any.
    pub best_move: Option<Move>,
    /// Score of `best_move` in centipawns (or a mate score).
    pub score: i32,
    /// Deepest iterative-deepening depth completed.
    pub depth: u32,
    /// Total nodes visited across all depths.
    pub nodes: u64,
    /// Wall-clock time spent searching.
    pub elapsed: Duration,
    /// Transposition table occupancy, in permille (0-1000).
    pub hashfull: u32,
    /// Number of depth iterations where speculation correctly predicted
    /// the best move (policy hit).
    pub spec_hits: u32,
    /// Number of depth iterations where speculation was launched.
    pub spec_total: u32,
    /// MultiPV results: [(move, score)] ordered best-first. Index 0 == best_move.
    /// Scores never increase down the list: a later line's score is capped at
    /// the score of the line above it, whose search also covered that move.
    pub pv_list: Vec<(Move, i32)>,
    /// Legal principal-variation prefix reconstructed from exact TT entries.
    ///
    /// This is the continuation for the primary move only. MultiPV callers
    /// must not attribute it to a non-primary candidate.
    pub pv: Vec<Move>,
    /// Number of depths where bestmove changed (instability indicator).
    pub bestmove_changes: u32,
}

/// Optional task-drain diagnostics for one speculative search invocation.
/// Returned separately so existing `SpecSearchInfo` struct literals remain valid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpecTaskDrainStats {
    /// Number of speculative tasks submitted.
    pub spawned: usize,
    /// Tasks still running when the result was constructed (must be zero).
    pub remaining: usize,
    /// Microseconds spent waiting after the final abort request.
    pub join_wait_us: u64,
}

/// `SpeculativeSearcher` wraps iterative deepening with preemptive
/// parallel speculation driven by the policy function.
pub struct SpeculativeSearcher {
    pub(super) tt: Arc<Tt>,
    pub(super) eval_cache: Option<Arc<EvalCache>>,
    pub(super) top_n: usize,
    pub(super) external_abort: Arc<AtomicBool>,
    /// Move-ordering history, countermoves and eval correction kept across
    /// searches in a game (see `Searcher`).
    pub(super) history: Arc<HistoryTable>,
    pub(super) countermoves: Arc<CountermoveTable>,
    // Dedicated pool for SpecGroup's background tasks, isolated from rayon's
    // global pool so they can never starve alpha_beta's own YBW dispatch
    // (`work.into_par_iter()...collect()`) of a worker. See SpecState::pool.
    pub(super) spec_pool: Arc<rayon::ThreadPool>,
}

impl SpeculativeSearcher {
    /// Create a speculative searcher that considers the top `top_n` candidate
    /// replies for preemptive background search, backed by the given shared TT.
    ///
    /// The dedicated pool includes one foreground worker in addition to the
    /// at-most-`top_n` background tasks. This gives every recursive search a
    /// controlled stack budget without reducing speculative capacity.
    pub fn new(tt: Arc<Tt>, top_n: usize) -> Self {
        let spec_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(top_n.saturating_add(1).max(1))
            .stack_size(RECURSIVE_SEARCH_STACK_BYTES)
            .build()
            .expect("failed to build dedicated speculative-search thread pool");
        SpeculativeSearcher {
            tt,
            eval_cache: active_eval_cache(),
            top_n,
            external_abort: Arc::new(AtomicBool::new(false)),
            history: Arc::new(HistoryTable::new()),
            countermoves: Arc::new(CountermoveTable::new()),
            spec_pool: Arc::new(spec_pool),
        }
    }

    /// Returns a clone of the abort flag; set to `true` to stop an in-progress search.
    pub fn abort_flag(&self) -> Arc<AtomicBool> {
        self.external_abort.clone()
    }

    /// Clear a previous stop signal before starting a new search.
    pub fn reset_abort_flag(&self) {
        self.external_abort.store(false, Ordering::Relaxed);
    }

    /// Probe the TT for the best move stored at `hash` (used to extract ponder move).
    pub fn probe_tt(&self, hash: u64) -> Option<Move> {
        self.tt.probe(hash).and_then(|e| e.mv)
    }

    /// Reset the shared TT in place. Call on `usinewgame` so a new game never
    /// probes entries left behind by a previous, unrelated game.
    pub fn clear_tt(&self) {
        self.tt.clear();
        if let Some(cache) = &self.eval_cache {
            cache.clear();
        }
        self.history.clear();
        self.countermoves.clear();
    }

    /// Age transposition-table entries written by earlier searches.
    ///
    /// This mirrors [`Searcher::new_search`]. Without it, bucket replacement
    /// cannot prefer the current search over equally deep entries left by an
    /// earlier `go` command.
    pub fn new_search(&self) {
        self.tt.new_search();
    }

    /// Run iterative-deepening search with preemptive speculative parallelism on
    /// candidate replies, returning the best line plus speculation statistics.
    ///
    /// Call [`Self::reset_abort_flag`] before reusing a searcher after an abort.
    pub fn search(&self, board: &mut Board, config: SearchConfig) -> SpecSearchInfo {
        let history = PositionHistory::initial(board.hash());
        self.search_with_history(board, config, &history)
    }

    /// Run speculative search with the externally played history preserved.
    /// The foreground alpha-beta path uses it for fourfold-repetition
    /// adjudication; speculative background work remains a cache-only hint and
    /// never supplies a history-dependent score to the foreground result.
    pub fn search_with_history(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
    ) -> SpecSearchInfo {
        self.search_with_history_and_diagnostics(board, config, history)
            .0
    }

    /// Search and return the task-drain diagnostics for this invocation.
    pub fn search_with_history_and_diagnostics(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
    ) -> (SpecSearchInfo, SpecTaskDrainStats) {
        self.search_with_history_and_soft_clock(board, config, history, None)
    }

    /// Search with task-drain diagnostics and an optional deferred soft clock.
    pub fn search_with_history_and_soft_clock(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
        deferred_soft_limit: Option<&DeferredSoftLimit>,
    ) -> (SpecSearchInfo, SpecTaskDrainStats) {
        self.spec_pool.install(|| {
            self.search_with_history_on_worker(board, config, history, deferred_soft_limit)
        })
    }

    /// Foreground implementation, always executed on the dedicated search
    /// pool so library callers receive the same stack guarantee as USI users.
    fn search_with_history_on_worker(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
        deferred_soft_limit: Option<&DeferredSoftLimit>,
    ) -> (SpecSearchInfo, SpecTaskDrainStats) {
        debug_assert_eq!(
            history.entries().last().map(|entry| entry.hash),
            Some(board.hash())
        );
        if p::HIST_KEEP() == 0 {
            self.history.clear();
            self.countermoves.clear();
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
            diagnostics: None,
            eval_cache: self.eval_cache.clone(),
            pruning: PruningConfig::default(),
            retirement: None,
        });

        // Spec tasks share the *same* Budget as the main search (not an
        // independent copy) so a USI stop or the watchdog firing is visible
        // to both without hand-syncing a separate flag between them.
        let spec_state = Arc::new(SpecState {
            tt: self.tt.clone(),
            budget: state.budget.clone(),
            pool: self.spec_pool.clone(),
            tasks_in_flight: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            tasks_spawned: std::sync::atomic::AtomicUsize::new(0),
        });

        // Watchdog: guarantee the search stops at the hard deadline regardless of
        // rayon scheduling. The per-node elapsed checks rely on a thread getting
        // scheduled to run them; when spec tasks + nested YBW saturate the pool,
        // that can be starved and the move blows past its byoyomi. An OS timer
        // thread is immune. It targets the per-search budget (recreated every
        // call), so a late fire after an early return is harmless.
        if let Some(lim) = config.time_limit {
            let budget = state.budget.clone();
            std::thread::spawn(move || {
                std::thread::sleep(lim);
                budget.abort_now();
            });
        }

        let mut best_move = None;
        let mut best_score = NEG_INF;
        let mut done_depth = 0u32;
        let mut spec_hits = 0u32;
        let mut spec_total = 0u32;
        let mut prev_best: Option<Move> = None;
        let mut pv_list: Vec<(Move, i32)> = Vec::new();
        let mut best_pv = Vec::new();
        let mut bestmove_changes = 0u32;
        let use_spec = config.multi_pv == 1;

        for depth in 1..=config.max_depth {
            // Speculative search only makes sense for single-PV (predicts opponent's reply to PV[0])
            let mut spec_group = if use_spec {
                spec_total += 1;
                Some(SpecGroup::spawn(board, &spec_state, depth + 1, self.top_n))
            } else {
                None
            };

            // MultiPV: run N root searches per depth, excluding previously found moves
            let mut depth_pv: Vec<(Move, i32)> = Vec::new();
            let mut excluded: Vec<Move> = Vec::new();
            for _ in 0..config.multi_pv {
                let (m, score, _) = root_search(
                    &state,
                    board,
                    depth,
                    best_score,
                    &excluded,
                    None,
                    true,
                    &SearchHistory::root(history),
                    0,
                    false,
                    None,
                    None,
                );
                if state.budget.should_abort() {
                    break;
                }
                match m {
                    Some(mv) => {
                        depth_pv.push((mv, score));
                        excluded.push(mv);
                    }
                    None => break,
                }
            }
            // Each line's search included every later line's move, so its
            // score bounds theirs. A later line can still come back higher
            // when parallel helpers leave it a different tree (#312); report
            // it at the bound instead of above the line that beat it.
            for i in 1..depth_pv.len() {
                depth_pv[i].1 = depth_pv[i].1.min(depth_pv[i - 1].1);
            }
            let m = depth_pv.first().map(|&(mv, _)| mv);
            let score = depth_pv.first().map(|&(_, s)| s).unwrap_or(NEG_INF);

            let timed_out = state.budget.should_abort();

            if let Some(ref mut sg) = spec_group
                && let Some(winner) = m
            {
                let hit = sg.poll(winner).is_some();
                if hit {
                    spec_hits += 1;
                }
                if !timed_out {
                    sg.promote(winner);
                }
            }
            drop(spec_group);

            if timed_out {
                break;
            }

            if !depth_pv.is_empty() {
                pv_list = depth_pv;
                best_move = m.or(best_move);
                best_score = score;
                done_depth = depth;
                // Capture the primary line while the TT still represents this
                // completed iteration. A later, interrupted iteration may
                // replace exact child entries, but must not detach the score,
                // depth, and best move above from the PV that explained them.
                best_pv = extract_pv(&self.tt, board, best_move, depth);
            }

            if score.abs() >= MATE_SCORE - 1000 {
                break;
            }

            if best_move != prev_best && depth >= 3 {
                bestmove_changes += 1;
            }

            // Soft limit: exit after a completed depth when bestmove is stable.
            if active_soft_limit(&state.budget, config.soft_limit, deferred_soft_limit).is_some_and(
                |(elapsed, limit)| {
                    soft_limit_expired(elapsed, limit, depth, best_move == prev_best)
                },
            ) {
                break;
            }
            prev_best = best_move;
        }

        // A deadline may arrive before any complete iterative-deepening
        // result, especially on a contended or slow host. Still return a
        // legal move instead of an empty bestmove response.
        if best_move.is_none() {
            best_move = MoveBuffer::legal(board).as_slice().first().copied();
            if best_move.is_some() {
                best_score = evaluate(board);
            }
        }

        state.budget.abort_now();
        // SpecGroup::drop only requests cancellation. A promoted task may still
        // be running and touching the shared TT; wait before PV extraction and
        // before USI can clear the TT for the next game.
        let join_started = Instant::now();
        spec_state.wait_for_tasks();
        let spec_join_wait_us = join_started.elapsed().as_micros() as u64;
        let spec_tasks_spawned = spec_state.tasks_spawned.load(Ordering::Relaxed);
        let spec_tasks_remaining = spec_state.tasks_in_flight.load(Ordering::Acquire);

        let pv = if best_pv.is_empty() {
            extract_pv(&self.tt, board, best_move, done_depth)
        } else {
            best_pv
        };
        let info = SpecSearchInfo {
            best_move,
            score: best_score,
            depth: done_depth,
            nodes: state.budget.nodes(),
            elapsed: state.budget.elapsed(),
            hashfull: self.tt.hashfull(),
            spec_hits,
            spec_total,
            pv_list,
            pv,
            bestmove_changes,
        };
        let drain = SpecTaskDrainStats {
            spawned: spec_tasks_spawned,
            remaining: spec_tasks_remaining,
            join_wait_us: spec_join_wait_us,
        };
        (info, drain)
    }
}

// ============================================================
// Helpers
// ============================================================
