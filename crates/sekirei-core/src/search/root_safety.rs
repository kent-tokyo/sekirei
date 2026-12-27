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
    MoveBuffer, discovered_check_candidates, has_king_only_contact_check_capture,
    has_single_reply_contact_check_drop, is_in_check, king_mobility_at_most,
    move_gives_direct_check,
};
use crate::mv::Move;
use crate::sfen::PositionHistory;

use super::{ProfileTimer, SearchState};

const ROOT_PROOF_SEARCH_NODES: u64 = 256;
const TRAPPED_KING_PROOF_SEARCH_NODES: u64 = 1_536;
const ROOT_PROOF_EXTRACTION_NODES: u64 = 128;
const ROOT_PROOF_VERIFICATION_NODES: u64 = 128;
const ROOT_PROOF_MAX_TIME: Duration = Duration::from_millis(2);
const TRAPPED_KING_PROOF_MAX_TIME: Duration = Duration::from_millis(64);

fn late_mate_position_with_hand(board: &Board) -> bool {
    board.ply >= 80 && !board.hand(board.side_to_move).is_empty()
}

pub(super) fn sealed_king_mate_target(board: &Board) -> bool {
    late_mate_position_with_hand(board)
        && king_mobility_at_most(board, board.side_to_move.flip(), 0)
}

pub(super) fn forcing_contact_mate_target(board: &mut Board) -> bool {
    late_mate_position_with_hand(board)
        && king_mobility_at_most(board, board.side_to_move.flip(), 1)
        && has_single_reply_contact_check_drop(board)
}

pub(super) fn king_only_contact_capture_target(board: &mut Board) -> bool {
    late_mate_position_with_hand(board)
        && king_mobility_at_most(board, board.side_to_move.flip(), 1)
        && has_king_only_contact_check_capture(board)
}

/// Try a bounded check-only proof and replay it against the actual game history.
pub(super) fn selective_mate_probe(
    budget: &Budget,
    board: &Board,
    history: &PositionHistory,
    hard_limit: Option<Duration>,
    stop: Arc<AtomicBool>,
    early_contact_capture: bool,
) -> Option<Vec<Move>> {
    let available_nodes = budget.nodes_remaining();
    let replay_nodes = ROOT_PROOF_EXTRACTION_NODES + ROOT_PROOF_VERIFICATION_NODES;
    if budget.should_abort()
        || !late_mate_position_with_hand(board)
        || (hard_limit.is_none() && available_nodes.is_none())
        || available_nodes.is_some_and(|nodes| nodes <= ROOT_PROOF_SEARCH_NODES + replay_nodes)
        || !king_mobility_at_most(board, board.side_to_move.flip(), 2)
    {
        return None;
    }

    let now = Instant::now();
    let remaining = hard_limit.map(|hard| hard.saturating_sub(budget.elapsed()));
    let trapped_king_time = hard_limit.map(|hard| (hard / 12).min(TRAPPED_KING_PROOF_MAX_TIME));
    // Reserve room for both proof replay passes. A deeper proof is worth
    // trying only when the defender has at most one safe king destination.
    // Leave another full probe interval on the clock for ordinary search.
    let deeper = available_nodes
        .is_none_or(|nodes| nodes > TRAPPED_KING_PROOF_SEARCH_NODES + replay_nodes)
        && trapped_king_time.is_none_or(|time| {
            time > ROOT_PROOF_MAX_TIME && remaining.is_some_and(|left| left >= time * 2)
        })
        && king_mobility_at_most(board, board.side_to_move.flip(), 1);
    let search_nodes = if deeper {
        TRAPPED_KING_PROOF_SEARCH_NODES
    } else {
        ROOT_PROOF_SEARCH_NODES
    };
    let deadline = if let Some((hard, left)) = hard_limit.zip(remaining) {
        let mut limit = trapped_king_time
            .filter(|_| deeper)
            .unwrap_or(ROOT_PROOF_MAX_TIME);
        if deeper && early_contact_capture {
            // Depth two already provides a fallback. Keep a quarter of the
            // original time budget for ordinary search after the longer probe.
            let extended = (hard * 2 / 5)
                .min(TRAPPED_KING_PROOF_MAX_TIME)
                .min(left.saturating_sub(hard / 4));
            limit = limit.max(extended);
        }
        if left < limit {
            return None;
        }
        Some(now + limit)
    } else {
        None
    };
    let proof = prove_game_mate(
        board,
        history,
        MateProofLimits {
            search_nodes,
            max_ply: 15,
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

    let tree = proof.tree?;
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
    fn early_mate_probe_requires_a_sealed_king_in_a_late_position() {
        let sfen = "l5snk/5BgLp/p2pp1gpP/2p2p1nN/4P1S2/2sB1Pl2/P2P2RP1/3S5/L+rG2K3 b G2Pn3p";
        let early = Board::from_sfen(&format!("{sfen} 79")).unwrap();
        let late = Board::from_sfen(&format!("{sfen} 97")).unwrap();
        let one_escape = Board::from_sfen(
            "lnSB1+B1nl/3+P2gk1/p1p1pPspp/3r1pp2/7P1/1pPpSGP2/PGN+n4P/4P1R2/L3K3L b GSp 89",
        )
        .unwrap();

        assert!(!sealed_king_mate_target(&early));
        assert!(sealed_king_mate_target(&late));
        assert!(!sealed_king_mate_target(&one_escape));
    }

    #[test]
    fn forcing_contact_trigger_checks_legal_replies_and_restores_the_root() {
        let cases = [
            (
                "1n7/l1S1+P4/k1p4p1/ppsN1bp1p/7N1/P1PLp1gP1/1P1P1+p2P/1K1S5/LN1S2+r2 b 2Grbgl3p 157",
                true,
            ),
            (
                "lnSB1+B1nl/3+P2gk1/p1p1pPspp/3r1pp2/7P1/1pPpSGP2/PGN+n4P/4P1R2/L3K3L b GSp 89",
                false,
            ),
            (
                "l5snk/5BgLp/p2pp1gpP/2p2p1nN/4P1S2/2sB1Pl2/P2P2RP1/3S5/L+rG2K3 b G2Pn3p 97",
                false,
            ),
        ];
        for (sfen, qualifies) in cases {
            let mut board = Board::from_sfen(sfen).unwrap();
            let hash = board.hash();
            assert_eq!(forcing_contact_mate_target(&mut board), qualifies);
            assert_eq!(board.hash(), hash);
            assert_eq!(crate::sfen::board_to_sfen(&board), sfen);
        }
    }

    #[test]
    fn selective_probe_proves_the_2023_real_game_mate_within_its_budget() {
        // The 2023 real-game position reported in issue #280.
        let sfen = "l5snk/5BgLp/p2pp1gpP/2p2p1nN/4P1S2/2sB1Pl2/P2P2RP1/3S5/L+rG2K3 b G2Pn3p 97";
        let board = Board::from_sfen(sfen).unwrap();
        let history = PositionHistory::initial(board.hash());
        let stop = Arc::new(AtomicBool::new(false));
        let budget = Budget::new(None, Some(1_024), stop.clone());

        let line = selective_mate_probe(&budget, &board, &history, None, stop, false)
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
    fn early_contact_capture_requires_two_king_evasions_and_restores_the_board() {
        for (sfen, expected) in [
            (
                "lnSB1+B1nl/3+P2gk1/p1p1pPspp/3r1pp2/7P1/1pPpSGP2/PGN+n4P/4P1R2/L3K3L b GSp 89",
                true,
            ),
            (
                "l5snk/5BgLp/p2pp1gpP/2p2p1nN/4P1S2/2sB1Pl2/P2P2RP1/3S5/L+rG2K3 b G2Pn3p 97",
                false,
            ),
        ] {
            let mut board = Board::from_sfen(sfen).unwrap();
            let hash = board.hash();
            assert_eq!(king_only_contact_capture_target(&mut board), expected);
            assert_eq!(board.hash(), hash);
            assert_eq!(crate::sfen::board_to_sfen(&board), sfen);
        }
    }

    #[test]
    fn selective_probe_uses_the_deeper_budget_for_the_2012_real_game_mate() {
        let sfen = "lnSB1+B1nl/3+P2gk1/p1p1pPspp/3r1pp2/7P1/1pPpSGP2/PGN+n4P/4P1R2/L3K3L b GSp 89";
        let board = Board::from_sfen(sfen).unwrap();
        let history = PositionHistory::initial(board.hash());
        let stop = Arc::new(AtomicBool::new(false));

        let small = Budget::new(None, Some(1_024), stop.clone());
        assert!(
            selective_mate_probe(&small, &board, &history, None, stop.clone(), false).is_none()
        );
        assert_eq!(small.nodes(), ROOT_PROOF_SEARCH_NODES);

        let budget = Budget::new(None, Some(2_048), stop.clone());
        let line = selective_mate_probe(&budget, &board, &history, None, stop, false)
            .expect("the deeper proof and both replay passes fit");
        assert_eq!(line.first(), Some(&move_from_usi("4a3b", &board).unwrap()));
        assert_eq!(line.len(), 13);
        assert!((1_024..=1_792).contains(&budget.nodes()));
        assert_eq!(crate::sfen::board_to_sfen(&board), sfen);
    }

    #[test]
    fn early_contact_capture_proves_mate_in_two_completed_search_iterations() {
        use crate::search::{MATE_SCORE, SearchBound, SearchConfig, Searcher};

        let sfen = "lnSB1+B1nl/3+P2gk1/p1p1pPspp/3r1pp2/7P1/1pPpSGP2/PGN+n4P/4P1R2/L3K3L b GSp 89";
        let mut board = Board::from_sfen(sfen).unwrap();
        let info = Searcher::new(crate::tt::Tt::new(4)).search(
            &mut board,
            SearchConfig {
                max_depth: 2,
                node_limit: Some(16_384),
                ..SearchConfig::default()
            },
        );
        assert_eq!(info.depth, 2);
        assert_eq!(info.best_move, Some(move_from_usi("4a3b", &board).unwrap()));
        assert_eq!(info.score, MATE_SCORE - 13);
        assert_eq!(info.completed_bound, SearchBound::Lower);
        assert_eq!(info.pv.len(), 13);
        assert_eq!(crate::sfen::board_to_sfen(&board), sfen);
    }

    #[test]
    fn selective_probe_respects_budget_and_returns_a_replayed_mate() {
        let board = Board::from_sfen("3pkp3/9/4P4/9/9/9/9/9/4K4 b G 97").unwrap();
        let before = board.hash();
        let history = PositionHistory::initial(before);
        let stop = Arc::new(AtomicBool::new(false));

        let small = Budget::new(None, Some(512), stop.clone());
        assert!(
            selective_mate_probe(&small, &board, &history, None, stop.clone(), false).is_none()
        );
        assert_eq!(small.nodes(), 0);

        let budget = Budget::new(None, Some(1_024), stop.clone());
        let line =
            selective_mate_probe(&budget, &board, &history, None, stop.clone(), false).unwrap();
        assert_eq!(line, [move_from_usi("G*5b", &board).unwrap()]);
        assert!((1..=512).contains(&budget.nodes()));
        assert_eq!(board.hash(), before);

        stop.store(true, Ordering::Relaxed);
        let nodes = budget.nodes();
        assert!(selective_mate_probe(&budget, &board, &history, None, stop, false).is_none());
        assert_eq!(budget.nodes(), nodes);
    }
}
