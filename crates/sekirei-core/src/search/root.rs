//! Root-node search.

use super::*;
use crate::movegen::CheckSquares;

#[allow(clippy::too_many_arguments)]
pub(super) fn root_search(
    state: &Arc<SearchState>,
    board: &mut Board,
    depth: u32,
    prev_score: i32,
    excluded: &[Move],
    root_move: Option<Move>,
    root_mate_safety: bool,
    history: &SearchHistory<'_>,
    root_order_offset: usize,
    full_root_lmr: bool,
    root_mate_safety_cache: Option<&mut RootMateSafetyCache>,
    root_hint: Option<RootHintOrder>,
) -> (Option<Move>, i32, SearchBound) {
    let root_hint_context = if p::ROOT_HINT_RETRY() != 0 && root_move.is_none() {
        root_hint.as_ref().map(root_hint_retry::Context::from_hint)
    } else {
        None
    };
    root_search_with_window(
        state,
        board,
        depth,
        prev_score,
        excluded,
        root_move,
        root_mate_safety,
        history,
        root_order_offset,
        None,
        full_root_lmr,
        root_mate_safety_cache,
        root_hint,
        None,
        root_hint_context,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn root_search_with_window(
    state: &Arc<SearchState>,
    board: &mut Board,
    depth: u32,
    prev_score: i32,
    excluded: &[Move],
    root_move: Option<Move>,
    root_mate_safety: bool,
    history: &SearchHistory<'_>,
    root_order_offset: usize,
    quiet_alternative: Option<usize>,
    full_root_lmr: bool,
    root_mate_safety_cache: Option<&mut RootMateSafetyCache>,
    root_hint: Option<RootHintOrder>,
    initial_delta: Option<i32>,
    root_hint_context: Option<root_hint_retry::Context>,
) -> (Option<Move>, i32, SearchBound) {
    if let Some(outcome) = history.outcome_at_current_position() {
        return (
            None,
            repetition_score(outcome, board.side_to_move, 0),
            SearchBound::Exact,
        );
    }
    let mut move_buffer = {
        let _timer = state.timer(|d| &d.movegen_order_ns);
        let mut move_buffer = {
            let _generate_timer = state.timer(|d| &d.movegen_generate_ns);
            MoveBuffer::legal(board)
        };
        let moves = move_buffer.as_mut_list();
        if !excluded.is_empty() {
            moves.retain(|m| !excluded.contains(m));
        }
        if let Some(root_move) = root_move {
            moves.retain(|m| *m == root_move);
        }
        if moves.is_empty() {
            let score = if is_in_check(board, board.side_to_move) {
                -MATE_SCORE
            } else {
                0
            };
            return (None, score, SearchBound::Exact);
        }
        move_buffer
    };

    // A forced root move still needs a real child search: the child may be a
    // history-dependent fourth occurrence, which a static evaluation cannot
    // adjudicate correctly.
    if move_buffer.len() == 1 && root_move.is_none() {
        let only_move = move_buffer.as_slice()[0];
        let mover = board.side_to_move;
        set_current_move(0, Some(only_move));
        let tok = board.do_move(only_move);
        let child_in_check = is_in_check(board, board.side_to_move);
        let child_history = history.after_move(board.hash(), mover, child_in_check);
        set_cut(1, false);
        let score = -alpha_beta(
            state,
            board,
            NEG_INF,
            POS_INF,
            depth.saturating_sub(1),
            1,
            true,
            Some(only_move),
            None,
            Some(child_in_check),
            &child_history,
        );
        board.undo_move(tok);
        return (Some(only_move), score, SearchBound::Exact);
    }

    let tt_mv = probe_tt_for_search(state, board.hash()).and_then(|e| e.mv);
    let killers = state.killers.get(0);
    {
        let _timer = state.timer(|d| &d.movegen_order_ns);
        let _order_timer = state.timer(|d| &d.move_order_ns);
        order_moves_in_place(
            board,
            move_buffer.as_mut_list().as_mut_slice(),
            tt_mv,
            killers,
            None,
            ContMoves::default(),
            &state.history,
            board.side_to_move,
            state.diagnostics.as_deref(),
        );
    }
    let v2_root = p::SEARCH_V2() != 0 && p::V2_ROOT() != 0;
    if v2_root {
        v2::order_root(
            state,
            board,
            move_buffer.as_mut_list().as_mut_slice(),
            tt_mv,
        );
    }
    let ordered = move_buffer.as_slice();

    let safe_moves = if root_mate_safety {
        match root_mate_safety_filter(state, board, ordered, depth, root_mate_safety_cache) {
            RootSafety::Mate(m) => return (Some(m), MATE_SCORE - 1, SearchBound::Exact),
            RootSafety::Aborted => return (None, 0, SearchBound::Unknown),
            RootSafety::Filtered(moves) => moves,
        }
    } else {
        None
    };
    let ordered: &[Move] = safe_moves.as_deref().unwrap_or(ordered);
    // ROOT_ORDER: the order the previous iterations of this search left
    // (the moves that raised alpha first, best first; the rest as before).
    let reordered;
    let mut reused_iteration_order = false;
    let ordered: &[Move] = if p::ROOT_ORDER() != 0 || v2_root {
        reordered = ROOT_ORDER_STATE.with(|cell| {
            let st = cell.borrow();
            if st.0 == board.hash()
                && st.1.len() == ordered.len()
                && st.1.iter().all(|m| ordered.contains(m))
            {
                reused_iteration_order = true;
                st.1.clone()
            } else {
                ordered.to_vec()
            }
        });
        &reordered
    } else {
        ordered
    };
    let diversified = if reused_iteration_order {
        quiet_alternative.and_then(|index| promote_quiet_alternative(board, ordered, tt_mv, index))
    } else {
        diversified_root_order(ordered, root_order_offset, false)
    };
    let ordered: &[Move] = diversified.as_deref().unwrap_or(ordered);
    let hinted = apply_root_hint(ordered, root_hint.clone());
    let ordered: &[Move] = hinted.as_deref().unwrap_or(ordered);
    let mut active_hint = root_hint.filter(|_| hinted.is_some());
    let mut retry_order: Option<Vec<Move>> = None;
    // Aspiration window: start tight around prev_score; widen on fail
    let use_asp = depth >= 2 && prev_score.abs() < MATE_SCORE - 1000;
    let initial_delta = initial_delta.unwrap_or_else(p::ASP_DELTA);
    if let Some(observer) = state.counters() {
        observer
            .aspiration
            .window(depth, use_asp, initial_delta, p::ASP_DELTA());
    }
    let (lo, hi) = if use_asp {
        (prev_score - initial_delta, prev_score + initial_delta)
    } else {
        (NEG_INF, POS_INF)
    };

    aspiration::search_window(lo, hi, initial_delta, |attempt, lo, hi| {
        #[cfg(test)]
        root_hint_retry::test_observer::boundary(depth, attempt);
        if attempt > 0 && p::ROOT_HINT_RETRY() != 0 && root_hint_context.is_some() {
            let current_order = retry_order.as_deref().unwrap_or(ordered);
            if let Some((promoted, hint)) = root_hint_retry::refresh(
                root_hint_context.as_ref(),
                depth,
                current_order,
                true,
                state.budget.should_abort(),
            ) {
                retry_order = Some(promoted);
                active_hint = Some(hint);
            }
        }
        let ordered = retry_order.as_deref().unwrap_or(ordered);
        let used_hint = active_hint.as_ref();
        #[cfg(test)]
        root_hint_retry::test_observer::pass(
            depth,
            attempt,
            ordered,
            lo,
            hi,
            used_hint.map(|hint| hint.mv),
        );
        let before = state.budget.nodes();
        let (m, score) = root_search_inner_tracked(
            state,
            board,
            depth,
            ordered,
            lo,
            hi,
            history,
            full_root_lmr,
            used_hint.filter(|_| attempt == 0),
        );
        if let Some(observer) = state.counters() {
            observer.aspiration.pass(
                depth,
                attempt,
                state.budget.nodes().saturating_sub(before),
                lo,
                hi,
                score,
                state.budget.should_abort(),
            );
        }
        if attempt > 0
            && let Some(hint) = used_hint
        {
            let nodes = state.budget.nodes().saturating_sub(before);
            hint.channel.researches.increment(hint.generation);
            hint.channel.research_nodes.add(hint.generation, nodes);
            let current = RootHintChannel::decode(hint.channel.packed.load(Ordering::Acquire));
            if current.is_some_and(|(generation, _, _, mv)| {
                generation != hint.generation || mv != hint.mv
            }) {
                hint.channel
                    .stale_research_nodes
                    .add(hint.generation, nodes);
            }
        }
        (m, score, state.budget.should_abort())
    })
}

/// Move a legal, non-excluded helper hint to the front without disturbing the
/// relative order of any other root move. A hint absent from the final root
/// candidate list is stale or inapplicable and is ignored.
pub(super) fn promote_root_hint(ordered: &[Move], hint: Option<Move>) -> Option<Vec<Move>> {
    let hint = hint?;
    let index = ordered.iter().position(|mv| *mv == hint)?;
    if index == 0 {
        return None;
    }
    let mut promoted = ordered.to_vec();
    let hint = promoted.remove(index);
    promoted.insert(0, hint);
    Some(promoted)
}

pub(super) fn apply_root_hint(ordered: &[Move], hint: Option<RootHintOrder>) -> Option<Vec<Move>> {
    let promoted = promote_root_hint(ordered, hint.as_ref().map(|value| value.mv));
    if promoted.is_some()
        && let Some(hint) = hint
    {
        hint.channel.mark_applied(hint.generation);
    }
    promoted
}

/// ROOT_ORDER: the root position and its move order after the latest root
/// search of this thread.
pub(super) type RootOrder = (u64, Vec<Move>);
thread_local! {
    pub(super) static ROOT_ORDER_STATE: std::cell::RefCell<RootOrder> =
        const { std::cell::RefCell::new((0, Vec::new())) };
}

pub(super) fn reset_root_order_state() {
    ROOT_ORDER_STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        state.0 = 0;
        state.1.clear();
    });
}

pub(super) fn diversified_root_order(
    ordered: &[Move],
    offset: usize,
    reused_iteration_order: bool,
) -> Option<Vec<Move>> {
    if reused_iteration_order || offset == 0 || ordered.len() <= 1 {
        return None;
    }
    let mut diversified = ordered.to_vec();
    let shift = offset % diversified.len();
    diversified.rotate_left(shift);
    Some(diversified)
}

/// Within the first four alternatives, promote one of the first
/// contiguous quiet group. Leave the principal move and the TT move in place,
/// and do not pass a capture, promotion or potential checking move.
fn promote_quiet_alternative(
    board: &Board,
    ordered: &[Move],
    tt_move: Option<Move>,
    choice: usize,
) -> Option<Vec<Move>> {
    let alternatives = ordered.get(1..ordered.len().min(5))?;
    let checks = CheckSquares::new(board);
    let discoverers = crate::movegen::discovered_check_candidates(board);
    let quiet = |mv: Move| {
        Some(mv) != tt_move
            && !mv.promote
            && board.piece_at(mv.to).is_none()
            && !checks.gives_direct_check(mv)
            && !mv.from.is_some_and(|from| discoverers.contains(from))
    };
    let first = alternatives.iter().copied().position(quiet)?;
    let peers = alternatives[first..]
        .iter()
        .copied()
        .take_while(|&mv| quiet(mv))
        .count();
    let offset = choice % peers;
    if offset == 0 {
        return None;
    }
    let mut result = ordered.to_vec();
    let first = first + 1;
    result[first..=first + offset].rotate_right(1);
    Some(result)
}

#[inline]
pub(super) fn root_lmr_reduction(
    depth: u32,
    move_index: usize,
    quiet: bool,
    full_reduction: bool,
) -> u32 {
    if depth < 3 || move_index < 3 || !quiet {
        return 0;
    }
    let base = lmr_base_reduction(depth, move_index + 1);
    let reduction = if full_reduction {
        base
    } else {
        base.saturating_sub(1)
    };
    reduction.min(depth - 2)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn root_search_inner(
    state: &Arc<SearchState>,
    board: &mut Board,
    depth: u32,
    ordered: &[Move],
    lo: i32,
    hi: i32,
    history: &SearchHistory<'_>,
    full_root_lmr: bool,
) -> (Option<Move>, i32) {
    root_search_inner_tracked(
        state,
        board,
        depth,
        ordered,
        lo,
        hi,
        history,
        full_root_lmr,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn root_search_inner_tracked(
    state: &Arc<SearchState>,
    board: &mut Board,
    depth: u32,
    ordered: &[Move],
    lo: i32,
    hi: i32,
    history: &SearchHistory<'_>,
    full_root_lmr: bool,
    hint: Option<&RootHintOrder>,
) -> (Option<Move>, i32) {
    if root_split::enabled() {
        return root_split::search(state, board, depth, ordered, lo, hi, history);
    }
    let mut best_move = None;
    let mut alpha = lo;
    // Moves that raised alpha, with their scores (ROOT_ORDER).
    let mut raised: Vec<(Move, i32)> = Vec::new();
    let v2_root = p::SEARCH_V2() != 0 && p::V2_ROOT() != 0;
    // Completed root moves are a prefix: the loop visits ordered moves
    // without skipping, and records completion only after the abort check.
    // Borrow that prefix for root learning instead of allocating a copy.
    let mut searched_len = 0;

    for (i, &m) in ordered.iter().enumerate() {
        let mover = board.side_to_move;
        // Late quiet root moves get a reduced null-window probe first
        // (ROOT_LMR 1: every late move).
        let quiet = p::ROOT_LMR() != 0 || (board.piece_at(m.to).is_none() && !m.promote);
        let reduce = if state.pruning.late_move_reduction {
            root_lmr_reduction(depth, i, quiet, full_root_lmr)
        } else {
            0
        };
        set_current_move(0, Some(m));
        let tok = board.do_move(m);
        let child_in_check = is_in_check(board, board.side_to_move);
        let child_history = history.after_move(board.hash(), mover, child_in_check);
        let search = |board: &mut Board, a: i32, b: i32, d: u32| {
            // Null-window root children are expected cut nodes.
            set_cut(1, b - a == 1);
            -alpha_beta(
                state,
                board,
                -b,
                -a,
                d,
                1,
                true,
                Some(m),
                None,
                Some(child_in_check),
                &child_history,
            )
        };
        // Principal variation search at the root: the first move gets the
        // full window; later moves a null-window probe, widened only when
        // they may raise alpha.
        let score = if i == 0 {
            search(board, alpha, hi, depth - 1)
        } else {
            let reduce =
                if !state.pruning.late_move_reduction || (child_in_check && p::ROOT_LMR() == 0) {
                    0
                } else {
                    reduce
                };
            let mut s = search(board, alpha, alpha + 1, depth - 1 - reduce);
            if reduce > 0 && s > alpha {
                s = search(board, alpha, alpha + 1, depth - 1);
            }
            if s > alpha && s < hi {
                s = search(board, alpha, hi, depth - 1);
            }
            s
        };
        board.undo_move(tok);

        if state.budget.should_abort() {
            break;
        }
        if v2_root {
            searched_len = i + 1;
        }

        if score > alpha {
            alpha = score;
            best_move = Some(m);
            raised.push((m, score));
        }
        if alpha >= hi {
            if i == 0
                && let Some(hint) = hint
            {
                hint.channel.first_move_beta_cuts.increment(hint.generation);
            }
            break;
        }
    }
    if v2_root
        && !state.budget.should_abort()
        && let Some(b) = best_move
    {
        v2::root_learn(state, board, b, &ordered[..searched_len], depth);
    }
    if (p::ROOT_ORDER() != 0 || v2_root) && !state.budget.should_abort() {
        raised.sort_by_key(|&(_, s)| std::cmp::Reverse(s));
        let mut order: Vec<Move> = raised.iter().map(|&(m, _)| m).collect();
        order.extend(
            ordered
                .iter()
                .copied()
                .filter(|m| !raised.iter().any(|(r, _)| r == m)),
        );
        let hash = board.hash();
        ROOT_ORDER_STATE.with(|cell| *cell.borrow_mut() = (hash, order));
    }

    // An abort means not all root moves were searched; do not publish a
    // partial result as an exact/lower-bound entry for the full root.
    if !state.budget.should_abort()
        && let Some(m) = best_move
    {
        let bound = if alpha >= hi {
            Bound::Lower // fail-high: true score ≥ alpha, exact unknown
        } else {
            Bound::Exact
        };
        store_tt_for_search(
            state,
            board.hash(),
            TtEntry {
                score: score_to_tt(alpha, 0), // ply=0 at root
                depth: crate::tt::depth_to_tt(depth),
                bound,
                mv: Some(m),
            },
        );
    }

    (best_move, alpha)
}

// ============================================================
// Core Alpha-Beta with YBW parallelism
// ============================================================

/// Convert a history-dependent fourfold repetition into a score from the
/// current side-to-move's perspective.  This deliberately runs before any TT
/// access: the same Zobrist position can be a draw, a perpetual-check loss, or
/// an ordinary position depending on the played history.
pub(super) fn repetition_score(outcome: RepetitionOutcome, side_to_move: Color, ply: u32) -> i32 {
    match outcome {
        RepetitionOutcome::Draw => 0,
        RepetitionOutcome::PerpetualCheck(loser) if loser == side_to_move => {
            -(MATE_SCORE - ply as i32)
        }
        RepetitionOutcome::PerpetualCheck(_) => MATE_SCORE - ply as i32,
    }
}

#[cfg(test)]
mod quiet_diversity_tests {
    use super::*;
    use crate::sfen::move_from_usi;

    #[test]
    fn keeps_the_pv_tt_move_and_tactics_ahead_of_quiet_alternatives() {
        let board = Board::from_sfen("4k4/9/9/9/9/6p2/2P3P2/9/4K4 b - 88").unwrap();
        let moves = ["7g7f", "3g3f", "5i4h", "5i6h", "5i4i", "5i6i"]
            .map(|usi| move_from_usi(usi, &board).unwrap());
        assert_eq!(
            promote_quiet_alternative(&board, &moves, Some(moves[2]), 1).unwrap(),
            [moves[0], moves[1], moves[2], moves[4], moves[3], moves[5]]
        );
        assert!(promote_quiet_alternative(&board, &moves, Some(moves[2]), 0).is_none());
        assert!(promote_quiet_alternative(&board, &moves[..4], Some(moves[2]), 1).is_none());
    }

    #[test]
    fn does_not_pass_a_check_in_the_quiet_group() {
        let board = Board::from_sfen("4k4/9/9/9/9/9/5R3/9/3K5 b - 88").unwrap();
        let moves =
            ["6i6h", "6i7h", "4g5g", "6i7i", "6i5h"].map(|usi| move_from_usi(usi, &board).unwrap());
        // 4g5g gives a direct rook check, so the group beginning at 6i7h
        // contains one quiet move and nothing can be promoted across it.
        assert!(promote_quiet_alternative(&board, &moves, None, 1).is_none());
    }
}
