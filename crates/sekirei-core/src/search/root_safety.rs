//! Immediate-mate guards applied before searching root children.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use web_time::Instant;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::budget::Budget;
use crate::mate::{MateProofLimits, MateProofTree, prove_game_mate};
use crate::movegen::{
    MoveBuffer, discovered_check_candidates, is_in_check, king_mobility_at_most,
    move_gives_direct_check,
};
use crate::mv::Move;
use crate::sfen::PositionHistory;

use super::{ProfileTimer, SearchState};

const ROOT_PROOF_SEARCH_NODES: u64 = 256;
const ROOT_PROOF_EXTRACTION_NODES: u64 = 128;
const ROOT_PROOF_VERIFICATION_NODES: u64 = 128;
const ROOT_PROOF_MAX_TIME: Duration = Duration::from_millis(2);

/// Consider one small check-only proof in an already favorable late game.
/// The proof has to survive replay against the actual game history.
pub(super) fn selective_mate_probe(
    budget: &Budget,
    board: &Board,
    history: &PositionHistory,
    hard_limit: Option<Duration>,
    stop: Arc<AtomicBool>,
) -> Option<Vec<Move>> {
    let tree = bounded_root_proof(budget, board, history, hard_limit, stop, 15, true)?;
    fn longest_line(tree: &MateProofTree, line: &mut Vec<Move>) {
        match tree {
            MateProofTree::Attack { mv, next } => {
                line.push(*mv);
                longest_line(next, line);
            }
            MateProofTree::Defense { replies } => {
                if let Some((mv, next)) = replies
                    .iter()
                    .max_by_key(|(_, next)| next.longest_line_ply())
                {
                    line.push(*mv);
                    longest_line(next, line);
                }
            }
        }
    }
    let mut line = Vec::with_capacity(tree.longest_line_ply() as usize);
    longest_line(&tree, &mut line);
    Some(line)
}

/// Prove a short opponent mate after a legal root candidate. The caller's
/// position and history remain ready for the alternative root search.
pub(super) fn selective_countermate_probe(
    budget: &Budget,
    board: &mut Board,
    history: &PositionHistory,
    candidate: Move,
    hard_limit: Option<Duration>,
    stop: Arc<AtomicBool>,
    require_king_danger: bool,
) -> Option<u32> {
    if require_king_danger && MoveBuffer::legal(board).len() < 2 {
        return None;
    }
    let us = board.side_to_move;
    let token = board.do_move(candidate);
    let mut child_history = history.clone();
    child_history.push_after_move(board.hash(), us, is_in_check(board, board.side_to_move));
    let mate = bounded_root_proof(
        budget,
        board,
        &child_history,
        hard_limit,
        stop,
        5,
        require_king_danger,
    )
    .map(|tree| tree.longest_line_ply());
    board.undo_move(token);
    mate
}

pub(super) fn can_budget_root_proof(budget: &Budget, hard_limit: Option<Duration>) -> bool {
    let available_nodes = budget.nodes_remaining();
    !budget.should_abort()
        && (hard_limit.is_some() || available_nodes.is_some())
        && available_nodes.is_none_or(|nodes| {
            nodes
                > ROOT_PROOF_SEARCH_NODES
                    + ROOT_PROOF_EXTRACTION_NODES
                    + ROOT_PROOF_VERIFICATION_NODES
        })
        && hard_limit
            .is_none_or(|hard| hard.saturating_sub(budget.elapsed()) >= ROOT_PROOF_MAX_TIME)
}

fn bounded_root_proof(
    budget: &Budget,
    board: &Board,
    history: &PositionHistory,
    hard_limit: Option<Duration>,
    stop: Arc<AtomicBool>,
    max_ply: u32,
    require_king_danger: bool,
) -> Option<MateProofTree> {
    if !can_budget_root_proof(budget, hard_limit)
        || (require_king_danger
            && (board.ply < 80
                || board.hand(board.side_to_move).is_empty()
                || !king_mobility_at_most(board, board.side_to_move.flip(), 2)))
    {
        return None;
    }
    let deadline = hard_limit.map(|hard| {
        Instant::now()
            + hard
                .saturating_sub(budget.elapsed())
                .min(ROOT_PROOF_MAX_TIME)
    });
    let proof = prove_game_mate(
        board,
        history,
        MateProofLimits {
            search_nodes: ROOT_PROOF_SEARCH_NODES,
            max_ply,
            deadline,
            extraction_nodes: ROOT_PROOF_EXTRACTION_NODES,
            verification_nodes: ROOT_PROOF_VERIFICATION_NODES,
        },
        Some(stop),
    );
    budget
        .charge_root_probe(proof.search_nodes + proof.extraction_nodes + proof.verification_nodes);
    if budget.should_abort() {
        return None;
    }

    proof.tree
}

/// Per-search cache for root mate safety facts that do not depend on depth.
///
/// The root board and legal move set stay unchanged across iterative-deepening
/// passes. Store unsafe moves rather than an ordered safe list, so later
/// passes retain their newly computed move ordering while avoiding the same
/// immediate-mate enumeration.
#[derive(Default)]
pub(super) struct RootMateSafetyCache {
    mate_in_one_checked: bool,
    unsafe_moves: Option<Vec<Move>>,
}

/// Outcome of the root mate-safety filters.
pub(super) enum RootSafety {
    /// A move mates at once; the search is over.
    Mate(Move),
    /// The budget ran out inside the filters.
    Aborted,
    /// The root moves to search: `None` keeps the ordered list as it is.
    Filtered(Option<Vec<Move>>),
}

/// Root mate filters: play a mate in one when there is one, and at shallow
/// depths drop moves that allow an immediate mate. They are production
/// move-selection guards, not search nodes, but they count against the
/// caller's hard budget so a bounded search cannot spend unbounded time here.
pub(super) fn root_mate_safety_filter(
    state: &SearchState,
    board: &mut Board,
    ordered: &[Move],
    depth: u32,
    mut root_mate_safety_cache: Option<&mut RootMateSafetyCache>,
) -> RootSafety {
    let _timer = ProfileTimer::new(
        state
            .diagnostics
            .as_deref()
            .map(|diagnostics| &diagnostics.root_mate_safety_ns),
    );
    let mate_in_one_checked = root_mate_safety_cache
        .as_ref()
        .is_some_and(|cache| cache.mate_in_one_checked);
    if !mate_in_one_checked {
        let before_mate_in_one = state.budget.nodes();
        let mate_in_one = root_mate_in_one(state, board, ordered);
        if let Some(diagnostics) = state.diagnostics.as_deref() {
            diagnostics.root_mate_in_one_nodes.fetch_add(
                state.budget.nodes().saturating_sub(before_mate_in_one),
                Ordering::Relaxed,
            );
        }
        if let Some(m) = mate_in_one {
            return RootSafety::Mate(m);
        }
        if !state.budget.should_abort()
            && let Some(cache) = root_mate_safety_cache.as_deref_mut()
        {
            cache.mate_in_one_checked = true;
        }
    } else if let Some(diagnostics) = state.diagnostics.as_deref() {
        diagnostics
            .root_mate_in_one_cache_hits
            .fetch_add(1, Ordering::Relaxed);
    }
    if state.budget.should_abort() {
        return RootSafety::Aborted;
    }
    RootSafety::Filtered(if depth <= 2 {
        let unsafe_moves = root_mate_safety_cache
            .as_ref()
            .and_then(|cache| cache.unsafe_moves.as_deref());
        let unsafe_moves = if let Some(unsafe_moves) = unsafe_moves {
            if let Some(diagnostics) = state.diagnostics.as_deref() {
                diagnostics
                    .root_mate_blunder_cache_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            unsafe_moves.to_vec()
        } else {
            let before_blunder_filter = state.budget.nodes();
            let unsafe_moves = root_mate_blunders(state, board, ordered);
            if let Some(diagnostics) = state.diagnostics.as_deref() {
                diagnostics.root_mate_blunder_nodes.fetch_add(
                    state.budget.nodes().saturating_sub(before_blunder_filter),
                    Ordering::Relaxed,
                );
            }
            let Some(unsafe_moves) = unsafe_moves else {
                return RootSafety::Aborted;
            };
            if let Some(cache) = root_mate_safety_cache {
                cache.unsafe_moves = Some(unsafe_moves.clone());
            }
            unsafe_moves
        };
        safe_root_moves(ordered, &unsafe_moves)
    } else {
        None
    })
}

/// Whether `m` can give check: a direct check, or a move of a piece that
/// may uncover a slider. Only such moves can mate, so the root mate filters
/// skip the rest without playing them.
pub(super) fn may_give_check(board: &Board, m: Move, discoverers: Bitboard) -> bool {
    move_gives_direct_check(board, m) || m.from.is_some_and(|from| discoverers.contains(from))
}

/// Return an immediate mating move without changing the caller's board.
fn root_mate_in_one(state: &SearchState, board: &mut Board, ordered: &[Move]) -> Option<Move> {
    let discoverers = discovered_check_candidates(board);
    for &m in ordered {
        if state.budget.tick() {
            return None;
        }
        if !may_give_check(board, m, discoverers) {
            continue;
        }
        let tok = board.do_move(m);
        let mated = MoveBuffer::legal(board).is_empty() && is_in_check(board, board.side_to_move);
        board.undo_move(tok);
        if mated {
            return Some(m);
        }
    }
    None
}

/// At shallow root depths, discard moves that allow an immediate opponent mate.
/// Returning `None` means either no blunder was found or filtering would remove
/// every move; in both cases the original ordered list remains authoritative.
fn root_mate_blunders(
    state: &SearchState,
    board: &mut Board,
    ordered: &[Move],
) -> Option<Vec<Move>> {
    let mut unsafe_moves = Vec::new();
    for &m in ordered {
        if state.budget.tick() {
            return None;
        }
        let tok = board.do_move(m);
        let mut opponent_can_mate = false;
        let discoverers = discovered_check_candidates(board);
        for &opp_m in MoveBuffer::legal(board).as_slice() {
            if !may_give_check(board, opp_m, discoverers) {
                continue;
            }
            // Only the replies played count as nodes.
            if state.budget.tick() {
                board.undo_move(tok);
                return None;
            }
            let tok2 = board.do_move(opp_m);
            let is_mate =
                MoveBuffer::legal(board).is_empty() && is_in_check(board, board.side_to_move);
            board.undo_move(tok2);
            if is_mate {
                opponent_can_mate = true;
                break;
            }
        }
        board.undo_move(tok);
        if opponent_can_mate {
            unsafe_moves.push(m);
        }
    }
    Some(unsafe_moves)
}

/// Preserve the current ordered list unless filtering leaves at least one move.
pub(super) fn safe_root_moves(ordered: &[Move], unsafe_moves: &[Move]) -> Option<Vec<Move>> {
    if unsafe_moves.is_empty() {
        return None;
    }
    let safe_moves = ordered
        .iter()
        .copied()
        .filter(|candidate| !unsafe_moves.contains(candidate))
        .collect::<Vec<_>>();
    (!safe_moves.is_empty()).then_some(safe_moves)
}

#[cfg(test)]
mod proof_probe_tests {
    use super::*;
    use crate::sfen::move_from_usi;

    #[test]
    fn countermate_probe_verifies_the_candidate_and_restores_board() {
        // A fixed-r6 depth-4 search chose 7h8i in this game position.
        let sfen =
            "l2+R3nl/3n1kgs1/5p1p1/p2ps1P1p/P8/2PP1Pp2/1PG1P+b2P/2K5+r/L1S+b1G1P1 b G2NL3Ps 101";
        let mut board = Board::from_sfen(sfen).unwrap();
        let candidate = move_from_usi("7h8i", &board).unwrap();
        assert!(
            MoveBuffer::legal(&mut board)
                .as_slice()
                .contains(&candidate)
        );
        let hash = board.hash();
        let accumulator = board.acc.clone();
        let history = PositionHistory::initial(hash);
        let stop = Arc::new(AtomicBool::new(false));
        let budget = Budget::new(None, Some(2_048), stop.clone());

        assert_eq!(
            selective_countermate_probe(
                &budget,
                &mut board,
                &history,
                candidate,
                None,
                stop.clone(),
                true,
            ),
            Some(3),
        );
        assert!((1..=512).contains(&budget.nodes()));
        assert_eq!(board.hash(), hash);
        assert_eq!(board.acc, accumulator);
        assert_eq!(crate::sfen::board_to_sfen(&board), sfen);
        assert_eq!(history.entries().len(), 1);

        let small = Budget::new(None, Some(512), stop.clone());
        assert_eq!(
            selective_countermate_probe(&small, &mut board, &history, candidate, None, stop, true),
            None,
        );
        assert_eq!(small.nodes(), 0);
        assert_eq!(crate::sfen::board_to_sfen(&board), sfen);

        let mover = board.side_to_move;
        let token = board.do_move(candidate);
        let child = board.hash();
        board.undo_move(token);
        // A synthetic repetition history exercises adjudication before proof.
        let mut repetition = PositionHistory::initial(child);
        for _ in 0..2 {
            repetition.push_after_move(hash, mover.flip(), false);
            repetition.push_after_move(child, mover, false);
        }
        repetition.push_after_move(hash, mover.flip(), false);
        let stop = Arc::new(AtomicBool::new(false));
        let budget = Budget::new(None, Some(2_048), stop.clone());
        assert_eq!(
            selective_countermate_probe(
                &budget,
                &mut board,
                &repetition,
                candidate,
                None,
                stop,
                true
            ),
            None,
        );
        assert_eq!(budget.nodes(), 0);
        assert_eq!(crate::sfen::board_to_sfen(&board), sfen);
    }

    #[test]
    fn selective_probe_proves_the_2023_real_game_mate_within_its_budget() {
        // The 2023 real-game position reported in issue #280.
        let sfen = "l5snk/5BgLp/p2pp1gpP/2p2p1nN/4P1S2/2sB1Pl2/P2P2RP1/3S5/L+rG2K3 b G2Pn3p 97";
        let board = Board::from_sfen(sfen).unwrap();
        let history = PositionHistory::initial(board.hash());
        let stop = Arc::new(AtomicBool::new(false));
        let budget = Budget::new(None, Some(1_024), stop.clone());

        let line = selective_mate_probe(&budget, &board, &history, None, stop)
            .expect("bounded proof should recover the reported mate");
        assert_eq!(line.first(), Some(&move_from_usi("2b2a+", &board).unwrap()));
        assert_eq!(line.len(), 13);
        assert!((1..=512).contains(&budget.nodes()));

        let mut replay = board.clone();
        for mv in line {
            assert!(MoveBuffer::legal(&mut replay).as_slice().contains(&mv));
            replay.do_move(mv);
        }
        assert!(is_in_check(&replay, replay.side_to_move));
        assert!(MoveBuffer::legal(&mut replay).is_empty());
        assert_eq!(crate::sfen::board_to_sfen(&board), sfen);
    }

    #[test]
    fn selective_probe_respects_budget_and_returns_a_replayed_mate() {
        let board = Board::from_sfen("3pkp3/9/4P4/9/9/9/9/9/4K4 b G 97").unwrap();
        let before = board.hash();
        let history = PositionHistory::initial(before);
        let stop = Arc::new(AtomicBool::new(false));

        let small = Budget::new(None, Some(512), stop.clone());
        assert!(selective_mate_probe(&small, &board, &history, None, stop.clone()).is_none());
        assert_eq!(small.nodes(), 0);

        let budget = Budget::new(None, Some(1_024), stop.clone());
        let line = selective_mate_probe(&budget, &board, &history, None, stop.clone()).unwrap();
        assert_eq!(line, [move_from_usi("G*5b", &board).unwrap()]);
        assert!((1..=512).contains(&budget.nodes()));
        assert_eq!(board.hash(), before);

        stop.store(true, Ordering::Relaxed);
        let nodes = budget.nodes();
        assert!(selective_mate_probe(&budget, &board, &history, None, stop).is_none());
        assert_eq!(budget.nodes(), nodes);
    }
}
