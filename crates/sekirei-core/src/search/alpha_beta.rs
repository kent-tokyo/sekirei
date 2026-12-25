//! Interior-node alpha-beta search.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn alpha_beta(
    state: &Arc<SearchState>,
    board: &mut Board,
    mut alpha: i32,
    beta: i32,
    depth: u32,
    ply: u32,
    can_null: bool,
    prev_mv: Option<Move>, // the move that led to this position (for countermove heuristic)
    skip_move: Option<Move>, // excluded move for singular extension search (None normally)
    known_in_check: Option<bool>, // supplied by a parent that already tested the moved position
    history: &SearchHistory<'_>,
) -> i32 {
    // SEARCH_V2: the rest of the tree is searched by `v2` (its own null
    // moves, singular searches and histories).
    if p::SEARCH_V2() != 0 && skip_move.is_none() && ply > 0 {
        return v2::entry(
            state,
            board,
            alpha,
            beta,
            depth,
            ply,
            known_in_check,
            history,
        );
    }
    if let Some(diagnostics) = state.counters() {
        diagnostics.alpha_beta_calls.fetch_add(1, Ordering::Relaxed);
        diagnostics.record_work_sample(board.hash());
        if beta - alpha > 1 {
            diagnostics.pv_calls.fetch_add(1, Ordering::Relaxed);
        }
    }
    if let Some(outcome) = history.outcome_at_current_position() {
        return repetition_score(outcome, board.side_to_move, ply);
    }
    // A leaf is counted once, by the quiescence search it turns into.
    if depth == 0 {
        if let Some(d) = state.counters() {
            d.exit(0);
        }
        if state.budget.should_abort() {
            return 0;
        }
        let alpha = alpha.max(-(MATE_SCORE - ply as i32));
        let beta = beta.min(MATE_SCORE - ply as i32);
        if alpha >= beta {
            return alpha;
        }
        return quiescence(state, board, alpha, beta, ply, 0, known_in_check, history);
    }
    if state.budget.tick() {
        return 0;
    }
    let entry_depth = depth;
    if let Some(d) = state.counters() {
        d.at_depth(entry_depth, 0);
    }
    // Expected cut node: a null-window node its parent expects to fail high.
    let cut_node = beta - alpha == 1 && cut_at(ply);

    // Mate distance pruning: tighten window — we can't improve beyond the nearest mate
    alpha = alpha.max(-(MATE_SCORE - ply as i32));
    let beta = beta.min(MATE_SCORE - ply as i32);
    if alpha >= beta {
        return alpha;
    }

    // TT probe
    let hash = board.hash();
    let orig_alpha = alpha;
    let pv_window = beta - alpha > 1;
    let tt = TtProbe::at(state, hash, depth, ply, alpha, beta, skip_move.is_some());
    if let Some(d) = state.counters() {
        d.record_tt_probe(depth, tt.hit, tt.se_depth);
    }
    if let Some(score) = tt.cutoff {
        if let Some(d) = state.counters() {
            d.exit(1);
            d.at_depth(entry_depth, 1);
        }
        return score;
    }
    // A PV node, or one whose entry was stored on a PV (TT_PV_MODE).
    let tt_pv = pv_window || (tt.hit && tt.pv);
    alpha = tt.alpha;
    let tt_mv = tt.mv;
    let tt_se_score = tt.se_score;
    let tt_se_depth = tt.se_depth;

    // Internal Iterative Reduction: no TT move → move ordering is poor, search shallower.
    // IIR_MODE limits it to PV and expected cut nodes (1), PV nodes (2) or
    // turns it off (3): a reduced node stores a shallower entry, which a
    // revisit at the full depth cannot cut on.
    let iir = tt_mv.is_none()
        && depth >= p::IIR_MIN_DEPTH() as u32
        && match p::IIR_MODE() {
            0 => true,
            1 => beta - alpha > 1 || cut_node,
            2 => beta - alpha > 1,
            _ => false,
        };
    let depth = if iir { depth - 1 } else { depth };
    let stm = board.side_to_move;
    let mut node = NodeKey::new(board, hash, depth, ply, skip_move, tt_pv);

    // Countermove: best quiet response to the opponent's previous move
    let countermove = prev_mv.and_then(|pm| state.countermoves.get(stm.flip(), pm));

    let in_check = known_in_check.unwrap_or_else(|| is_in_check(board, stm));
    // A mate in one for the side to move ends the node. Checking it here also
    // makes null-move and reduced searches see the opponent's mating threats.
    // A mate-in-one result is stored as an exact entry below, so a position
    // with a TT hit does not need to repeat this scan.
    if !in_check
        && skip_move.is_none()
        && !tt.hit
        && let Some(mate_move) = mate_in_one(board)
    {
        if let Some(d) = state.counters() {
            d.exit(2);
            d.at_depth(entry_depth, 6);
        }
        let score = MATE_SCORE - (ply as i32 + 1);
        node.store(state, score, Bound::Exact, Some(mate_move));
        return score;
    }
    let evaluation = prepare_node_evaluation(
        state,
        board,
        stm,
        depth,
        ply,
        in_check,
        tt.bound_score,
        &mut node,
    );
    let static_eval = evaluation.value;
    let improving = evaluation.improving;
    if let Some(c) = state.counters()
        && skip_move.is_none()
    {
        c.record_v2_node(
            depth,
            tt_pv,
            static_eval.is_some_and(|se| se >= beta),
            in_check,
        );
    }
    let doubles = doubles_at(ply);
    set_doubles(ply + 1, doubles);

    if let Some(score) = reverse_futility_score(
        board,
        static_eval,
        improving,
        depth,
        alpha,
        beta,
        tt_pv,
        tt_mv,
    ) {
        if let Some(d) = state.counters() {
            d.exit(3);
            d.at_depth(entry_depth, 3);
        }
        return score;
    }

    if let Some(score) = razoring_score(static_eval, depth, alpha, beta, |lo, hi| {
        quiescence(state, board, lo, hi, ply, 0, Some(in_check), history)
    }) {
        if let Some(d) = state.counters() {
            d.exit(4);
            d.at_depth(entry_depth, 2);
        }
        return score;
    }

    // ProbCut (not inside a singular search).
    if depth >= p::PC_MIN_DEPTH() as u32
        && !in_check
        && beta.abs() < MATE_SCORE - 1000
        && skip_move.is_none()
        && let Some(score) = probcut(state, board, beta, depth, ply, cut_node, history)
    {
        if let Some(d) = state.counters() {
            d.exit(5);
            d.at_depth(entry_depth, 5);
        }
        return score;
    }

    // Null move pruning.
    if state.pruning.null_move
        && can_null
        && depth > p::NMP_R() as u32
        && beta.abs() < MATE_SCORE - 1000
        && !in_check
        && nmp_eval_allows(static_eval, beta)
        && let Some(score) = null_move_pruning(
            state,
            board,
            beta,
            depth,
            ply,
            prev_mv,
            cut_node,
            history,
            static_eval,
        )
    {
        if let Some(d) = state.counters() {
            d.exit(6);
            d.at_depth(entry_depth, 4);
        }
        return score;
    }

    let killers = state.killers.get(ply as usize);
    let move_context = MoveListContext {
        depth,
        ply,
        previous_move: prev_mv,
        excluded_move: skip_move,
        in_check,
        tt_move: tt_mv,
        killers,
        countermove,
        side_to_move: stm,
    };
    let mut moves = match NodeMoveList::prepare(state, board, move_context) {
        MovePreparation::Mated => return -(MATE_SCORE - ply as i32),
        MovePreparation::ExcludedAll => return alpha,
        MovePreparation::Ready(moves) => moves,
    };
    let ordered = moves.as_slice();

    let is_pv = beta - alpha > 1;

    let singular = SingularContext {
        alpha,
        beta,
        depth,
        ply,
        prev_move: prev_mv,
        excluded_move: skip_move,
        in_check,
        tt_move: tt_mv,
        tt_score: tt_se_score,
        tt_depth: tt_se_depth,
        pv: is_pv,
        cut: cut_node,
        double_extensions: doubles,
    };
    let sing_ext = match singular.probe(state, board, history) {
        SingularOutcome::Extension(extension) => extension,
        SingularOutcome::Cutoff(score) => return score,
    };

    // Quiet moves tried so far — used to apply history malus on beta cutoff.
    let enemy = board.occ_for(stm.flip());
    let mut tried_quiet: Vec<Move> = Vec::new();
    let mut tried_captures: Vec<Move> = Vec::new();
    let lmr_ctx = LmrContext {
        pv: is_pv,
        cut: cut_node,
        improving,
        cont: ContMoves::at(ply, prev_mv),
        // TT_PV_MODE 1: less reduction at non-PV nodes stored on a PV;
        // 4: at PV nodes too.
        tt_pv: tt_pv
            && match p::TT_PV_MODE() & 5 {
                0 => false,
                1 => !is_pv,
                _ => true,
            },
        tt_capture: tt_mv.is_some_and(|t| t.from.is_some() && enemy.contains(t.to)),
        enemy,
    };

    // ---------- First child: always sequential ----------
    let first_move = ordered[0];
    if let Some(d) = state.counters() {
        d.loop_nodes[usize::from(tt_mv.is_some_and(|t| t == first_move))]
            .fetch_add(1, Ordering::Relaxed);
        d.loop_by_window[usize::from(is_pv)].fetch_add(1, Ordering::Relaxed);
        d.searched_by_window[usize::from(is_pv)].fetch_add(1, Ordering::Relaxed);
        d.at_depth(entry_depth, 7);
        d.at_depth(entry_depth, 8);
    }
    set_current_move(ply, Some(first_move));
    let (tok, child_in_check, first_history) = play(board, first_move, history);
    // Apply singular extension to the TT move (ordered[0] when tt_mv is set)
    let first_ext = if tt_mv.is_some_and(|t| t == first_move) {
        sing_ext
    } else {
        0
    };
    set_doubles(ply + 1, doubles + u8::from(first_ext >= 2));
    set_cut(ply + 1, !is_pv && !cut_node);
    let score0 = -alpha_beta(
        state,
        board,
        -beta,
        -alpha,
        (depth as i32 - 1 + first_ext).max(0) as u32,
        ply + 1,
        true,
        Some(first_move),
        None,
        Some(child_in_check),
        &first_history,
    );
    board.undo_move_for_search(tok);
    set_doubles(ply + 1, doubles);

    if state.budget.should_abort() {
        return 0;
    }

    let mut best_score = score0;
    let mut best_move = Some(first_move);

    if score0 >= beta {
        if let Some(d) = state.counters()
            && depth >= p::CUT_MIN_DEPTH() as u32
        {
            d.record_cut(
                1,
                !enemy.contains(first_move.to) && !first_move.promote,
                tt_mv.is_some_and(|t| t == first_move),
            );
            if let Some(t) = tt_mv
                && !enemy.contains(t.to)
                && !t.promote
            {
                d.record_tt_quiet_cut(
                    t == first_move,
                    tt.bound_score.map(|(b, _)| b),
                    depth as i32 - i32::from(tt.se_depth),
                );
            }
        }
        reward_capture(&state.history, board, stm, first_move, depth);
        update_quiet_heuristics(
            &state.killers,
            &state.history,
            &state.countermoves,
            first_move,
            stm,
            ply,
            depth,
            board,
            prev_mv,
        );
        node.store(state, score0, Bound::Lower, best_move);
        return score0;
    }
    if score0 > alpha {
        alpha = score0;
    }
    // The remaining moves of a node whose TT move is singular are searched
    // one ply deeper (SE_DEPTH_BUMP).
    let depth = if sing_ext > 0 && p::SE_DEPTH_BUMP() != 0 {
        depth + 1
    } else {
        depth
    };
    // Track first_move for malus if it didn't cut off
    if !enemy.contains(first_move.to) && !first_move.promote {
        tried_quiet.push(first_move);
    } else if enemy.contains(first_move.to) {
        tried_captures.push(first_move);
    }

    moves.order_after_first(state, board);
    let ordered = moves.as_slice();
    let rest = &ordered[1..];
    if rest.is_empty() {
        let bound = if best_score > orig_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        node.store(state, best_score, bound, best_move);
        return best_score;
    }

    // ---------- Young brothers ----------
    // Returns the index in `rest` where sequential processing should begin:
    // ybw_end after the parallel YBW pass, or 0 at shallow depths (no YBW).
    // With a single worker the young-brothers pass only delays cutoffs: it
    // probes every sibling before looking at any result. Search sequentially.
    let seq_start = if state.pruning.ybw_split
        && depth >= MIN_SPLIT_DEPTH
        && rayon::current_num_threads() > 1
    {
        let nw_abort = AtomicBool::new(false);
        let alpha_for_nw = alpha;

        // ponytail: limit parallel siblings; tail searched sequentially after YBW pass
        const YBW_MAX_SIBLINGS: usize = 6;
        let ybw_end = rest.len().min(YBW_MAX_SIBLINGS);

        // Null-window parallel probe (with LMR for quiet late moves)
        // Rayon joins before returning, so the closure can borrow state and the
        // abort flag directly. Clone only the worker's private Board; the old
        // staging Vec also cloned every Arc and allocated once per split.
        let path = stack_path(ply + 1);
        let nw_results: Vec<(Move, i32, usize)> = rest[..ybw_end]
            .par_iter()
            .enumerate()
            .filter_map(|(i, &m)| {
                if nw_abort.load(Ordering::Relaxed) || state.budget.should_abort() {
                    return None;
                }
                let idx = i + 1;
                let mut b = board.clone();
                let reduce = if state.pruning.late_move_reduction {
                    lmr_adjust(
                        lmr_reduce(&b, m, idx, depth, &killers, tt_mv, &state.history, stm),
                        &lmr_ctx,
                        &state.history,
                        stm,
                        m,
                    )
                } else {
                    0
                };
                let check_cap = check_reduction_cap(&b, m, reduce);
                restore_stack_path(&path);
                set_current_move(ply, Some(m));
                let (tok, child_in_check, child_history) = play(&mut b, m, history);
                let reduce = if child_in_check {
                    reduce.min(check_cap)
                } else {
                    reduce
                };
                set_cut(ply + 1, reduce > 0 || !cut_node);
                let probe_depth = depth.saturating_sub(1 + reduce);
                let s = -alpha_beta(
                    state,
                    &mut b,
                    -alpha_for_nw - 1,
                    -alpha_for_nw,
                    probe_depth,
                    ply + 1,
                    true,
                    Some(m),
                    None,
                    Some(child_in_check),
                    &child_history,
                );
                b.undo_move_for_search(tok);
                Some((m, s, idx))
            })
            .collect();

        // Sequential pass: handle fail-highs, update heuristics, apply history malus
        for (m, nw_score, _idx) in nw_results {
            if state.budget.should_abort() {
                break;
            }

            let is_quiet_ybw = !enemy.contains(m.to) && !m.promote;

            let s = if nw_score > alpha {
                // Fail-high: re-search at full depth with full window
                set_current_move(ply, Some(m));
                let (tok, child_in_check, child_history) = play(board, m, history);
                set_cut(ply + 1, false);
                let full = -alpha_beta(
                    state,
                    board,
                    -beta,
                    -alpha,
                    depth - 1,
                    ply + 1,
                    true,
                    Some(m),
                    None,
                    Some(child_in_check),
                    &child_history,
                );
                board.undo_move_for_search(tok);
                full
            } else {
                nw_score
            };

            if s > best_score {
                best_score = s;
                best_move = Some(m);
            }
            if s >= beta {
                nw_abort.store(true, Ordering::Relaxed);
                return node.beta_cutoff(
                    state,
                    best_score,
                    best_move,
                    &tried_quiet,
                    &tried_captures,
                    m,
                    stm,
                    board,
                    prev_mv,
                );
            }
            if s > alpha {
                alpha = s;
            }
            if is_quiet_ybw {
                tried_quiet.push(m);
            } else if enemy.contains(m.to) {
                tried_captures.push(m);
            }
        }
        ybw_end
    } else {
        0
    };

    // Sequential pass: remaining siblings (tail beyond YBW limit, or all at shallow depth).
    //
    // There is deliberately no late-move (move-count) pruning: shogi has many
    // quiet moves and drops, and in local self-play every move-count limit
    // lost strength while removing the last one (depth <= 2) gained.
    {
        let rest_len = rest.len();
        let mut next = seq_start;
        while next < rest_len {
            let i = next;
            next += 1;
            moves.order_lazy_tail_at(state, board, i + 1);
            let m = moves.as_slice()[i + 1];
            if state.budget.should_abort() {
                break;
            }

            let is_capture = m.from.is_some() && enemy.contains(m.to);
            // Drops are quiet too: they are the majority of shogi moves, and
            // excluding them exempted most late moves from futility pruning.
            let is_quiet = !is_capture && (!m.promote || promotion_counts_as_quiet(m));

            let reduce = if state.pruning.late_move_reduction {
                lmr_adjust(
                    lmr_reduce(board, m, i + 1, depth, &killers, tt_mv, &state.history, stm),
                    &lmr_ctx,
                    &state.history,
                    stm,
                    m,
                )
            } else {
                0
            };
            let late = LateMoveNode {
                depth,
                alpha,
                beta,
                in_check,
                static_eval,
                best_score,
                improving,
                history: if is_quiet && (p::HP_MAX_DEPTH() > 0 || p::PRUNE_HIST_DIV() > 0) {
                    lmr_ctx.history_of(&state.history, stm, m)
                } else {
                    0
                },
                lmr_depth: depth.saturating_sub(1 + reduce),
                cont_hist: if is_quiet && p::PRUNE_STYLE() == 1 {
                    lmr_ctx.history_of(&state.history, stm, m) - state.history.get(stm, m)
                } else {
                    0
                },
                main_hist: if p::PRUNE_STYLE() != 1 {
                    0
                } else if is_quiet {
                    state.history.get(stm, m)
                } else {
                    board
                        .piece_at(m.to)
                        .filter(|_| m.from.is_some())
                        .map_or(0, |v| state.history.capture_get(stm, m, v.kind))
                },
                alpha_raised: best_score > orig_alpha,
                pv: is_pv,
            };
            if late.prunes(board, m, is_quiet, i + 1) {
                // FUT_SOFT: a pruned quiet move still bounds the node from
                // above by its futility estimate, so the fail-low value
                // returned (and stored) is not lower than the pruned moves
                // could have scored.
                if p::FUT_SOFT() != 0
                    && is_quiet
                    && let Some(se) = static_eval
                    && best_score > -(MATE_SCORE - 1000)
                    && best_score < MATE_SCORE - 1000
                {
                    let est = if depth == 1 {
                        se + p::FUTILITY_MARGIN()
                    } else {
                        se + p::SHALLOW_FUTILITY_BASE()
                            + p::SHALLOW_FUTILITY_PER_DEPTH() * late.lmr_depth.max(1) as i32
                    };
                    best_score = best_score.max(est.min(alpha));
                }
                continue;
            }
            let check_cap = check_reduction_cap(board, m, reduce);
            if let Some(d) = state.counters() {
                d.searched_by_window[usize::from(is_pv)].fetch_add(1, Ordering::Relaxed);
                d.at_depth(entry_depth, 8);
            }
            set_current_move(ply, Some(m));
            let (tok, child_in_check, child_history) = play(board, m, history);
            if child_in_check && let Some(d) = state.counters() {
                d.searched_checks[usize::from(is_pv)].fetch_add(1, Ordering::Relaxed);
            }
            // Checks are not extended (every check extension variant lost
            // depth for nothing in shogi's check-rich trees); they are only
            // protected from reductions beyond `CHECK_R_MAX` plies.
            let reduce = if child_in_check {
                reduce.min(check_cap)
            } else {
                reduce
            };
            let ext = u32::from(
                p::LMR_EXT_HIST() > 0
                    && is_quiet
                    && depth >= 3
                    && lmr_ctx.history_of(&state.history, stm, m) > p::LMR_EXT_HIST(),
            );
            let s = pvs_child(
                state,
                board,
                (alpha, beta),
                depth,
                reduce,
                ext,
                ply,
                m,
                cut_node,
                child_in_check,
                &child_history,
                best_score,
            );
            board.undo_move_for_search(tok);

            if s > best_score {
                best_score = s;
                best_move = Some(m);
            }
            if s >= beta {
                if let Some(d) = state.counters()
                    && depth >= p::CUT_MIN_DEPTH() as u32
                {
                    d.record_cut(i + 2, is_quiet, moves.deferred_order());
                    if let Some(t) = tt_mv
                        && moves.deferred_order()
                        && !enemy.contains(t.to)
                        && !t.promote
                    {
                        d.record_tt_quiet_cut(
                            false,
                            tt.bound_score.map(|(b, _)| b),
                            depth as i32 - i32::from(tt.se_depth),
                        );
                    }
                }
                return node.beta_cutoff(
                    state,
                    best_score,
                    best_move,
                    &tried_quiet,
                    &tried_captures,
                    m,
                    stm,
                    board,
                    prev_mv,
                );
            }
            if s > alpha {
                alpha = s;
            }
            if is_quiet {
                tried_quiet.push(m);
            } else if is_capture {
                tried_captures.push(m);
            }
        }
    }

    let bound = if best_score > orig_alpha {
        Bound::Exact
    } else {
        Bound::Upper
    };
    if state.budget.should_abort() {
        return 0;
    }
    if bound == Bound::Upper
        && let Some(d) = state.counters()
    {
        d.fail_low_nodes.fetch_add(1, Ordering::Relaxed);
    }
    if skip_move.is_none() {
        learn_at_node_exit(
            state,
            board,
            bound,
            best_move,
            &tried_quiet,
            stm,
            ply,
            depth,
            prev_mv,
        );
    }
    // FL_MOVE 1: a node that failed low keeps the move already in the table
    // instead of storing the best of its failing moves.
    if bound == Bound::Upper && p::FL_MOVE() != 0 {
        node.store_without_move(state, best_score, bound, best_move);
    } else {
        node.store(state, best_score, bound, best_move);
    }
    best_score
}

/// History learning when a node ends without a cutoff (`HIST_EXACT`,
/// `HIST_PRIOR`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn learn_at_node_exit(
    state: &SearchState,
    board: &Board,
    bound: Bound,
    best_move: Option<Move>,
    tried_quiet: &[Move],
    stm: Color,
    ply: u32,
    depth: u32,
    prev_mv: Option<Move>,
) {
    if bound == Bound::Exact
        && p::HIST_EXACT() != 0
        && let Some(bm) = best_move
        && board.piece_at(bm.to).is_none()
        && !bm.promote
    {
        let cont = ContMoves::at(ply, prev_mv);
        for &qm in tried_quiet.iter().filter(|&&qm| qm != bm) {
            state.history.malus(stm, qm, depth);
            cont.update(&state.history, stm, qm, -history_malus(depth));
        }
        update_quiet_heuristics(
            &state.killers,
            &state.history,
            &state.countermoves,
            bm,
            stm,
            ply,
            depth,
            board,
            prev_mv,
        );
    }
    let prior = p::HIST_PRIOR();
    if bound == Bound::Upper
        && prior > 0
        && depth >= 2
        && ply >= 1
        && let Some(pm) = prev_mv
        && !pm.promote
    {
        let bonus = history_bonus(depth) * prior / 16;
        state
            .history
            .apply(HistoryTable::idx(stm.flip(), pm), bonus);
        ContMoves::at(
            ply - 1,
            current_move_at(ply.saturating_sub(2)).filter(|_| ply >= 2),
        )
        .update(&state.history, stm.flip(), pm, bonus);
    }
}

// ============================================================
// Quiescence Search
// ============================================================
