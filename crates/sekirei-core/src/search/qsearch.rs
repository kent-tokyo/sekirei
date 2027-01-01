//! Quiescence search.

#[cfg(feature = "tune")]
use super::prune_study::{PruneCut, PruneKind};
use super::*;

/// Resolve a position to quiescence before calling evaluate. Searches captures
/// always, all legal replies while in check, and (only at qply 0) a few safe
/// quiet checks. Bounded by QSEARCH_MAX_PLY so forcing-check lines can't recurse
/// without end.
#[allow(clippy::too_many_arguments)]
pub(super) fn quiescence(
    state: &Arc<SearchState>,
    board: &mut Board,
    alpha: i32,
    beta: i32,
    ply: u32,
    qply: u32,
    known_in_check: Option<bool>,
    history: &SearchHistory<'_>,
) -> i32 {
    quiescence_with_pending(
        state,
        board,
        alpha,
        beta,
        ply,
        qply,
        known_in_check,
        history,
        None,
    )
}

#[cfg(test)]
thread_local! {
    static QUIET_HKP_QS_TT_SKIPS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

#[cfg(test)]
pub(super) fn record_quiet_halfkp_qs_tt_skip(
    pending: Option<&crate::board::QuietHalfKpToken>,
    qs2: bool,
) {
    if pending.is_some_and(|token| !token.is_materialized_for_test()) {
        QUIET_HKP_QS_TT_SKIPS.with(|counter| {
            let mut counts = counter.get();
            counts[usize::from(qs2)] += 1;
            counter.set(counts);
        });
    }
}

#[cfg(all(test, feature = "tune"))]
pub(super) fn reset_quiet_halfkp_qs_tt_skips() {
    QUIET_HKP_QS_TT_SKIPS.with(|counter| counter.set([0; 2]));
}

#[cfg(all(test, feature = "tune"))]
pub(super) fn quiet_halfkp_qs_tt_skips() -> [u64; 2] {
    QUIET_HKP_QS_TT_SKIPS.with(std::cell::Cell::get)
}

/// Only the main move loop may lend a pending quiet edge. QS descendants
/// retain eager transitions and call the original wrapper with None.
#[allow(clippy::too_many_arguments)]
pub(super) fn quiescence_with_pending(
    state: &Arc<SearchState>,
    board: &mut Board,
    mut alpha: i32,
    beta: i32,
    ply: u32,
    qply: u32,
    known_in_check: Option<bool>,
    history: &SearchHistory<'_>,
    pending: Option<&mut crate::board::QuietHalfKpToken>,
) -> i32 {
    // Every recursive child has qply > 0. Time each top-level quiescence
    // subtree once, including its children, for an interpretable cost share.
    let _quiescence_timer = (qply == 0).then(|| state.timer(|d| &d.quiescence_inclusive_ns));
    if let Some(diagnostics) = state.counters() {
        diagnostics.quiescence_calls.fetch_add(1, Ordering::Relaxed);
        diagnostics.record_work_sample(board.hash());
        diagnostics.qsearch[0].fetch_add(1, Ordering::Relaxed);
        if qply == 0 {
            diagnostics.qsearch[10].fetch_add(1, Ordering::Relaxed);
        }
    }
    if let Some(outcome) = history.outcome_at_current_position() {
        return repetition_score(outcome, board.side_to_move, ply);
    }
    // Enforce the hard time limit here too: a heavy qsearch subtree (quiet checks
    // + recursive SEE) can run for many seconds without returning to alpha_beta,
    // which is the only other place that ticks the budget.
    if state.budget.tick() {
        return 0;
    }

    // Hard depth cap: terminate the quiescence even mid-check. Without this a
    // perpetual-check line recurses (in-check expands ALL legal replies below)
    // until the clock runs out — the move then blows past its byoyomi.
    const QSEARCH_MAX_PLY: u32 = 10;
    if qply >= QSEARCH_MAX_PLY {
        if let Some(diagnostics) = state.counters() {
            diagnostics.qsearch[7].fetch_add(1, Ordering::Relaxed);
        }
        // Legacy cap evaluates even in check; preserve that score rule.
        if let Some(token) = pending {
            board.materialize_quiet_halfkp_for_search(token);
        }
        return evaluate_for_search(state, board);
    }

    // A depth-zero TT entry represents only the top-level qsearch problem.
    // Recursive qsearch values depend on qply (quiet checks are expanded only
    // at qply 0), so they must not be reused as if they were interchangeable.
    // Main-search entries have depth >= 1 and are intentionally ignored here:
    // a shared speculative TT entry can have a different search window and
    // score semantics from this qsearch node.
    let hash = board.hash();
    let mut tt_mv = None;
    let qs_tt = p::QS_TT();
    let tt_here = qply == 0 || qs_tt & 1 != 0;
    let mut tt_bound: Option<(Bound, i32)> = None;
    let tt_entry = if tt_here || qs_tt & 4 != 0 {
        probe_tt_for_search(state, hash)
    } else {
        None
    };
    if qs_tt & 4 != 0
        && let Some(entry) = tt_entry
        && entry.depth > 0
    {
        tt_mv = entry.mv;
    }
    if tt_here
        && let Some(entry) = tt_entry
        && (entry.depth == 0 || qs_tt & 2 != 0)
    {
        let adj = score_from_tt(entry.score, ply);
        tt_mv = entry.mv;
        tt_bound = Some((entry.bound, adj));
        match entry.bound {
            Bound::Exact => {
                if let Some(diagnostics) = state.counters() {
                    diagnostics.qsearch[2].fetch_add(1, Ordering::Relaxed);
                }
                #[cfg(test)]
                record_quiet_halfkp_qs_tt_skip(pending.as_deref(), false);
                return adj;
            }
            Bound::Lower => {
                if adj >= beta {
                    if let Some(diagnostics) = state.counters() {
                        diagnostics.qsearch[2].fetch_add(1, Ordering::Relaxed);
                    }
                    #[cfg(test)]
                    record_quiet_halfkp_qs_tt_skip(pending.as_deref(), false);
                    return adj;
                }
                if adj > alpha {
                    alpha = adj;
                }
            }
            Bound::Upper => {
                if adj <= alpha {
                    if let Some(diagnostics) = state.counters() {
                        diagnostics.qsearch[2].fetch_add(1, Ordering::Relaxed);
                    }
                    #[cfg(test)]
                    record_quiet_halfkp_qs_tt_skip(pending.as_deref(), false);
                    return adj;
                }
            }
        }
    }
    // Bounds below are relative to the post-probe window. A non-cutting lower
    // bound may have raised alpha and must not make the eventual result look
    // exact merely because the cached bound was present.
    let orig_alpha = alpha;

    // In-check nodes skip stand-pat, but their eager evasions also require
    // a clean accumulator. Keep one barrier after all TT prefix returns.
    if let Some(token) = pending {
        board.materialize_quiet_halfkp_for_search(token);
    }

    let in_check = known_in_check.unwrap_or_else(|| is_in_check(board, board.side_to_move));
    if in_check && let Some(diagnostics) = state.counters() {
        diagnostics.qsearch[1].fetch_add(1, Ordering::Relaxed);
    }
    let mut stand_pat_value: Option<i32> = None;

    // Stand-pat and delta pruning only apply when not in check.
    // In check the side to move has no quiet option, so stand-pat is invalid.
    if !in_check {
        // Standing pat must not hide a mate in one at the horizon.
        let qstyle = p::QS_STYLE();
        let cached = probe_eval_cache(state, board);
        let probe_mate = qply == 0 || qstyle & 2 != 0;
        if probe_mate
            && !cached.is_some_and(|entry| entry.no_mate_in_one)
            && let Some(mate_move) = mate_in_one_for_qsearch(state, board)
        {
            if let Some(diagnostics) = state.counters() {
                diagnostics.qsearch[8].fetch_add(1, Ordering::Relaxed);
            }
            let score = MATE_SCORE - (ply as i32 + 1);
            store_tt_for_search(
                state,
                hash,
                TtEntry {
                    score: score_to_tt(score, ply),
                    depth: 0,
                    bound: Bound::Exact,
                    mv: Some(mate_move),
                },
            );
            return score;
        }
        let raw = evaluate_with_cached(state, board, cached, probe_mate);
        let mut stand_pat = raw;
        if qstyle & 1 != 0 {
            let keys = CorrKeys::of(board, board.side_to_move);
            stand_pat = (stand_pat + state.history.correction(keys))
                .clamp(-(MATE_SCORE - 2000), MATE_SCORE - 2000);
        }
        let corrected = stand_pat;
        if qs_tt & 8 != 0
            && let Some((bound, adj)) = tt_bound
            && adj.abs() < MATE_SCORE - 1000
            && match bound {
                Bound::Lower => adj > stand_pat,
                Bound::Upper => adj < stand_pat,
                Bound::Exact => true,
            }
        {
            stand_pat = adj;
        }
        if let Some(samples) = state
            .diagnostics
            .as_ref()
            .and_then(|d| d.qsearch_samples.as_ref())
        {
            samples.record(
                board, raw, corrected, stand_pat, ply, qply, history, "legacy",
            );
        }
        stand_pat_value = Some(stand_pat);
        if stand_pat >= beta {
            #[cfg(feature = "tune")]
            if let Some(sampler) = state.counters().and_then(|c| c.prune_samples.as_ref()) {
                sampler.record(
                    board,
                    history,
                    None,
                    PruneCut {
                        kind: PruneKind::QsStandPat,
                        ply,
                        depth: 0,
                        alpha,
                        beta,
                        raw_eval: raw,
                        corrected_eval: corrected,
                        cut_node: false,
                        improving: false,
                        tt_hit: tt_here,
                        tt_depth: 0,
                        in_check: false,
                        gives_check: false,
                        move_count: 0,
                        reduction: 0,
                    },
                );
            }
            if let Some(diagnostics) = state.counters() {
                diagnostics.qsearch[3].fetch_add(1, Ordering::Relaxed);
            }
            if tt_here && !state.budget.should_abort() {
                store_tt_for_search(
                    state,
                    hash,
                    TtEntry {
                        score: score_to_tt(stand_pat, ply),
                        depth: 0,
                        bound: Bound::Lower,
                        mv: None,
                    },
                );
            }
            if qstyle & 4 != 0 && stand_pat.abs() < MATE_SCORE - 2000 {
                return (stand_pat + beta) / 2;
            }
            return stand_pat;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }
        // Delta Pruning: if even the best possible capture+promotion cannot improve alpha, skip.
        // Max gain = Ryu capture (1300) + Fu→Tokin promotion bonus (500) = 1800cp.
        if stand_pat + p::QS_DELTA() < alpha {
            if let Some(diagnostics) = state.counters() {
                diagnostics.qsearch[9].fetch_add(1, Ordering::Relaxed);
            }
            if tt_here && !state.budget.should_abort() {
                store_tt_for_search(
                    state,
                    hash,
                    TtEntry {
                        score: score_to_tt(alpha, ply),
                        depth: 0,
                        bound: Bound::Upper,
                        mv: None,
                    },
                );
            }
            return alpha;
        }
    }

    let move_buffer = {
        let _timer = state.timer(|d| &d.movegen_order_ns);
        let mut move_buffer = {
            let _generate_timer = state.timer(|d| &d.movegen_generate_ns);
            if in_check {
                MoveBuffer::legal_with_in_check(board, true) // must escape check; all legal moves required
            } else {
                MoveBuffer::captures_with_in_check(board, false)
            }
        };
        // Order by a cheap MVV-LVA-style key. A full SEE here is too costly
        // per node (qsearch is the hottest path); the coarse capture ordering is
        // plenty for quiescence and keeps each node fast enough to respect the clock.
        {
            let _order_timer = state.timer(|d| &d.move_order_ns);
            // TT move first, then by the MVV-LVA key. One i32 carries both
            // (the key is far below the TT offset), so the order equals that
            // of the (flag, key) pair, and short lists sort without a heap
            // allocation (the std cached-key sort allocates on every call).
            let mut qkey = |m: &Move| {
                let key = qsearch_order_key(board, *m);
                debug_assert!(key.abs() < QSEARCH_TT_ORDER_OFFSET);
                if Some(*m) == tt_mv {
                    -key
                } else {
                    QSEARCH_TT_ORDER_OFFSET - key
                }
            };
            let list = move_buffer.as_mut_list().as_mut_slice();
            sort_moves_by_cached_key(list, &mut qkey);
        }
        move_buffer
    };

    // Generate optional quiet promotions before the empty-capture return.
    // The default QS_PROMO=0 leaves the existing path unchanged.
    let qs_promo = p::QS_PROMO();
    let quiet_promos = if qs_promo & 3 != 0 && !in_check && (qply == 0 || qs_promo & 8 != 0) {
        Some(MoveBuffer::quiet_promotions(
            board,
            qs_promo & 1 != 0,
            qs_promo & 2 != 0,
        ))
    } else {
        None
    };
    if move_buffer.is_empty() && quiet_promos.as_ref().is_none_or(MoveBuffer::is_empty) {
        if let Some(diagnostics) = state.counters() {
            diagnostics.qsearch[4].fetch_add(1, Ordering::Relaxed);
        }
        let score = if in_check {
            -MATE_SCORE + ply as i32 // checkmate
        } else {
            alpha
        };
        if tt_here && !state.budget.should_abort() {
            store_tt_for_search(
                state,
                hash,
                TtEntry {
                    score: score_to_tt(score, ply),
                    depth: 0,
                    bound: if in_check || score > orig_alpha {
                        Bound::Exact
                    } else {
                        Bound::Upper
                    },
                    mv: None,
                },
            );
        }
        return score;
    }

    let mut best_move = None;
    let stm = board.side_to_move;
    // In check: whether some evasion has already been found not to be mated.
    let mut escaped = false;
    // Capture pruning outside check (QS_MOVE_LIMIT, QS_FUT_MARGIN,
    // QS_SEE_MIN): recaptures on the square just moved to and captures that
    // give check are never pruned.
    let prev_to = ply.checked_sub(1).and_then(current_move_at).map(|pm| pm.to);
    let qs_limit = p::QS_MOVE_LIMIT() as u32;
    let qs_fut = p::QS_FUT_MARGIN();
    let qs_see = p::QS_SEE_MIN();
    let qs_on = qs_limit > 0 || qs_fut > 0 || qs_see > 0;
    let mut qs_count = 0u32;
    for &m in move_buffer.as_slice() {
        if p::SKIP_NONPROMO() != 0 && useless_non_promotion(m, stm) {
            continue;
        }
        if escaped {
            let capture = m.from.is_some() && board.piece_at(m.to).is_some();
            let skip = match p::QS_EVASION_PRUNE() {
                0 => false,
                1 => !capture,
                _ => !capture || crate::movegen::see_swap(board, m) < 0,
            };
            if skip {
                continue;
            }
        }
        // Skip captures that lose material in the exchange (bitboard SEE).
        if !in_check
            && board.piece_at(m.to).is_some_and(|victim| {
                PIECE_VALUE[victim.kind.index()] < PIECE_VALUE[m.piece_kind.index()]
            })
            && crate::movegen::see_swap(board, m) < 0
        {
            continue;
        }
        let prunable = qs_on && stand_pat_value.is_some() && prev_to != Some(m.to);
        let victim_value = board
            .piece_at(m.to)
            .map_or(0, |v| PIECE_VALUE[v.kind.index()]);
        let see_bad = prunable && qs_see > 0 && crate::movegen::see_swap(board, m) < -qs_see;
        if qs_on {
            set_current_move(ply, Some(m));
        }
        if let Some(diagnostics) = state.counters() {
            diagnostics
                .qsearch_edge_calls
                .fetch_add(1, Ordering::Relaxed);
        }
        let (tok, child_in_check, child_history) = {
            let _timer = state.timer(|d| &d.qsearch_edge_ns);
            play(board, m, history)
        };
        if prunable && !child_in_check {
            qs_count += 1;
            let futile =
                qs_fut > 0 && stand_pat_value.is_some_and(|sp| sp + qs_fut + victim_value <= alpha);
            if futile || see_bad || (qs_limit > 0 && qs_count > qs_limit) {
                {
                    let _timer = state.timer(|d| &d.qsearch_edge_ns);
                    board.undo_move_for_search(tok);
                }
                continue;
            }
        }
        let score = -quiescence(
            state,
            board,
            -beta,
            -alpha,
            ply + 1,
            qply + 1,
            Some(child_in_check),
            &child_history,
        );
        if let Some(diagnostics) = state.counters() {
            diagnostics.qsearch[5].fetch_add(1, Ordering::Relaxed);
        }
        {
            let _timer = state.timer(|d| &d.qsearch_edge_ns);
            board.undo_move_for_search(tok);
        }

        if state.budget.should_abort() {
            return 0;
        }
        if score >= beta {
            if let Some(diagnostics) = state.counters() {
                diagnostics.qsearch[6].fetch_add(1, Ordering::Relaxed);
            }
            if tt_here && !state.budget.should_abort() {
                store_tt_for_search(
                    state,
                    hash,
                    TtEntry {
                        score: score_to_tt(score, ply),
                        depth: 0,
                        bound: Bound::Lower,
                        mv: Some(m),
                    },
                );
            }
            return score;
        }
        if score > alpha {
            alpha = score;
            best_move = Some(m);
        }
        if in_check && score > -(MATE_SCORE - 1000) {
            escaped = true;
        }
    }

    // QS_PROMO: promotions that capture nothing (bit 1 pawns, 2 bishops and
    // rooks; bit 8 at every quiescence ply, otherwise at the first only).
    if let Some(promos) = quiet_promos {
        for &m in promos.as_slice() {
            if qs_on {
                set_current_move(ply, Some(m));
            }
            let tok = board.do_move_for_search(m);
            let mover = stm;
            if is_in_check(board, mover) {
                board.undo_move_for_search(tok);
                continue;
            }
            let gives_check = is_in_check(board, board.side_to_move);
            let child_history = history.after_move(board.hash(), mover, gives_check);
            let score = -quiescence(
                state,
                board,
                -beta,
                -alpha,
                ply + 1,
                qply + 1,
                Some(gives_check),
                &child_history,
            );
            if let Some(diagnostics) = state.counters() {
                diagnostics.qsearch[5].fetch_add(1, Ordering::Relaxed);
            }
            board.undo_move_for_search(tok);
            if state.budget.should_abort() {
                return 0;
            }
            if score >= beta {
                if let Some(diagnostics) = state.counters() {
                    diagnostics.qsearch[6].fetch_add(1, Ordering::Relaxed);
                }
                if tt_here {
                    store_tt_for_search(
                        state,
                        hash,
                        TtEntry {
                            score: score_to_tt(score, ply),
                            depth: 0,
                            bound: Bound::Lower,
                            mv: Some(m),
                        },
                    );
                }
                return score;
            }
            if score > alpha {
                alpha = score;
                best_move = Some(m);
            }
        }
    }

    if tt_here && !state.budget.should_abort() {
        store_tt_for_search(
            state,
            hash,
            TtEntry {
                score: score_to_tt(alpha, ply),
                depth: 0,
                bound: if alpha > orig_alpha {
                    Bound::Exact
                } else {
                    Bound::Upper
                },
                mv: best_move,
            },
        );
    }
    alpha
}

// ============================================================
// Phase 3: Speculative / Preemptive Searcher
// ============================================================
