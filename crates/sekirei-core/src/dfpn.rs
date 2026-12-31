//! Bounded proof-number mate search (df-pn foundation).
//!
//! The solver is opt-in and independent from the normal alpha-beta path. It
//! keeps proof/disproof numbers at each node, applies OR/AND aggregation for
//! the mating side and the defender, and reports `Unknown` when a node budget
//! or depth boundary prevents a proof. This is the correctness-oriented S3
//! slice; threshold-driven selective expansion is bounded and opt-in, while
//! full threshold re-search scheduling and USI integration remain later work.

use crate::board::Board;
use crate::color::Color;
#[cfg(test)]
use crate::movegen::generate_legal_moves;
use crate::movegen::{MoveBuffer, is_in_check};
use crate::mv::Move;
use crate::sfen::PositionHistory;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

const INF: u64 = u64::MAX / 4;

/// Outcome of a bounded mate proof search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DfpnOutcome {
    /// The attacker has a forced checkmate within the configured boundary.
    Proven,
    /// The attacker cannot force checkmate within the configured boundary.
    Disproven,
    /// The boundary was reached before either conclusion was established.
    Unknown,
}

/// Configuration for the bounded df-pn foundation.
#[derive(Clone, Copy, Debug)]
pub struct DfpnConfig {
    /// Maximum number of plies searched from the root.
    pub max_depth: u16,
    /// Maximum number of visited nodes. Zero means no nodes may be visited.
    pub node_limit: u64,
    /// Proof threshold for selective expansion; `INF` disables it.
    pub proof_threshold: u64,
    /// Disproof threshold for selective expansion; `INF` disables it.
    pub disproof_threshold: u64,
    /// Re-run with unlimited thresholds if selective expansion stops early.
    pub re_search_on_threshold: bool,
}

impl Default for DfpnConfig {
    fn default() -> Self {
        Self {
            max_depth: 7,
            node_limit: 100_000,
            proof_threshold: INF,
            disproof_threshold: INF,
            re_search_on_threshold: false,
        }
    }
}

/// Result of a bounded df-pn search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DfpnResult {
    /// The proof status under the configured depth/node boundary.
    pub outcome: DfpnOutcome,
    /// Number of visited nodes.
    pub nodes: u64,
    /// Whether the node limit stopped the search.
    pub aborted: bool,
    /// A first move on a proven principal mate line, if available.
    pub best_move: Option<Move>,
    /// Number of completed subtree results reused from the df-pn cache.
    pub cache_hits: u64,
}

/// Bounded proof-number mate solver.
#[derive(Clone, Copy, Debug, Default)]
pub struct DfpnSolver;

#[derive(Clone, Copy, Debug)]
struct Numbers {
    proof: u64,
    disproof: u64,
    first_move: Option<Move>,
    complete: bool,
}

struct SearchState<'a> {
    attacker: Color,
    config: DfpnConfig,
    nodes: u64,
    aborted: bool,
    cache: HashMap<(u64, u16), Numbers>,
    cache_hits: u64,
    thresholded: bool,
    abort_signal: Option<&'a AtomicBool>,
}

impl DfpnSolver {
    /// Search whether the side to move can force checkmate.
    pub fn solve(&self, board: &Board, config: DfpnConfig) -> DfpnResult {
        self.solve_internal(board, config, None, None)
    }

    /// Search with cooperative cancellation for an owning controller thread.
    ///
    /// The solver never spawns a thread and does not retain the signal after
    /// returning. A set signal produces `Unknown` with `aborted = true`.
    pub fn solve_with_abort(
        &self,
        board: &Board,
        config: DfpnConfig,
        abort_signal: &AtomicBool,
    ) -> DfpnResult {
        self.solve_internal(board, config, Some(abort_signal), None)
    }

    /// Prove checkmate while respecting the game and search-path history.
    ///
    /// A fourfold repetition ends that branch before it can prove checkmate.
    /// A disproof describes checkmate within the requested search boundary.
    /// Use the history from the supplied position, including its last hash.
    pub fn solve_with_history_and_abort(
        &self,
        board: &Board,
        config: DfpnConfig,
        history: &PositionHistory,
        abort_signal: &AtomicBool,
    ) -> DfpnResult {
        if history.entries().last().map(|entry| entry.hash) != Some(board.hash()) {
            return DfpnResult {
                outcome: DfpnOutcome::Unknown,
                nodes: 0,
                aborted: abort_signal.load(Ordering::Relaxed),
                best_move: None,
                cache_hits: 0,
            };
        }
        self.solve_internal(board, config, Some(abort_signal), Some(history))
    }

    fn solve_internal(
        &self,
        board: &Board,
        config: DfpnConfig,
        abort_signal: Option<&AtomicBool>,
        history: Option<&PositionHistory>,
    ) -> DfpnResult {
        let attacker = board.side_to_move;
        // One working copy for the whole proof: every move is undone.
        let mut position = board.clone();
        let mut state = SearchState {
            attacker,
            config,
            nodes: 0,
            aborted: false,
            cache: HashMap::new(),
            cache_hits: 0,
            thresholded: false,
            abort_signal,
        };
        let mut numbers = solve_node(&mut position, config.max_depth, &mut state, history);
        if config.re_search_on_threshold && state.thresholded && !state.aborted {
            let mut retry_config = config;
            retry_config.proof_threshold = INF;
            retry_config.disproof_threshold = INF;
            retry_config.re_search_on_threshold = false;
            let mut retry_state = SearchState {
                attacker,
                config: retry_config,
                nodes: 0,
                aborted: false,
                cache: HashMap::new(),
                cache_hits: 0,
                thresholded: false,
                abort_signal,
            };
            numbers = solve_node(
                &mut position,
                retry_config.max_depth,
                &mut retry_state,
                history,
            );
            state.nodes = state.nodes.saturating_add(retry_state.nodes);
            state.aborted = retry_state.aborted;
            state.cache_hits = state.cache_hits.saturating_add(retry_state.cache_hits);
        }
        let outcome = if numbers.proof == 0 {
            DfpnOutcome::Proven
        } else if numbers.disproof == 0 {
            DfpnOutcome::Disproven
        } else {
            DfpnOutcome::Unknown
        };
        let best_move = (outcome == DfpnOutcome::Proven)
            .then_some(numbers.first_move)
            .flatten();
        DfpnResult {
            outcome,
            nodes: state.nodes,
            aborted: state.aborted,
            best_move,
            cache_hits: state.cache_hits,
        }
    }
}

fn solve_node(
    board: &mut Board,
    depth_left: u16,
    state: &mut SearchState<'_>,
    history: Option<&PositionHistory>,
) -> Numbers {
    if state
        .abort_signal
        .is_some_and(|signal| signal.load(Ordering::Relaxed))
    {
        state.aborted = true;
        return Numbers {
            proof: 1,
            disproof: 1,
            first_move: None,
            complete: false,
        };
    }
    if state.nodes >= state.config.node_limit {
        state.aborted = true;
        return Numbers {
            proof: 1,
            disproof: 1,
            first_move: None,
            complete: false,
        };
    }
    let cache_key = (board.hash(), depth_left);
    // A board/depth key has no repetition context. It is usable only in
    // the existing standalone search that was called without game history.
    if history.is_none()
        && let Some(&numbers) = state.cache.get(&cache_key)
    {
        state.cache_hits += 1;
        return numbers;
    }
    state.nodes += 1;
    if history.is_some_and(|line| line.outcome_at_current_position().is_some()) {
        return Numbers {
            proof: INF,
            disproof: 0,
            first_move: None,
            complete: true,
        };
    }

    let moves = MoveBuffer::legal(board);
    if moves.is_empty() {
        let attacker_won =
            board.side_to_move != state.attacker && is_in_check(board, board.side_to_move);
        let numbers = if attacker_won {
            Numbers {
                proof: 0,
                disproof: INF,
                first_move: None,
                complete: true,
            }
        } else {
            Numbers {
                proof: INF,
                disproof: 0,
                first_move: None,
                complete: true,
            }
        };
        if history.is_none() {
            state.cache.insert(cache_key, numbers);
        }
        return numbers;
    }
    if depth_left == 0 {
        let numbers = Numbers {
            proof: 1,
            disproof: 1,
            first_move: None,
            complete: false,
        };
        if history.is_none() {
            state.cache.insert(cache_key, numbers);
        }
        return numbers;
    }

    let is_or = board.side_to_move == state.attacker;
    let mut aggregate = if is_or {
        Numbers {
            proof: INF,
            disproof: 0,
            first_move: None,
            complete: true,
        }
    } else {
        Numbers {
            proof: 0,
            disproof: INF,
            first_move: None,
            complete: true,
        }
    };

    let mut complete = true;
    let mut searched = 0;
    for &mv in moves.as_slice() {
        let mover = board.side_to_move;
        // Proof search never evaluates, so evaluator state stays untouched.
        let token = board.do_move_without_eval(mv);
        let child_history = history.map(|line| {
            line.after_move(board.hash(), mover, is_in_check(board, board.side_to_move))
        });
        let numbers = solve_node(board, depth_left - 1, state, child_history.as_ref());
        board.undo_move_without_eval(token);
        searched += 1;
        if is_or {
            if numbers.proof < aggregate.proof {
                aggregate.proof = numbers.proof;
                aggregate.first_move = Some(mv);
            }
            aggregate.disproof = saturating_add(aggregate.disproof, numbers.disproof);
        } else {
            aggregate.proof = saturating_add(aggregate.proof, numbers.proof);
            if numbers.disproof < aggregate.disproof {
                aggregate.disproof = numbers.disproof;
                aggregate.first_move = Some(mv);
            }
        }
        complete &= numbers.complete;
        if state.aborted {
            complete = false;
            break;
        }
        if history.is_some()
            && ((is_or && aggregate.proof == 0) || (!is_or && aggregate.disproof == 0))
        {
            break;
        }
        if threshold_reached(aggregate.proof, state.config.proof_threshold)
            || threshold_reached(aggregate.disproof, state.config.disproof_threshold)
        {
            state.thresholded = true;
            complete = false;
            break;
        }
    }
    // The empty sum is zero initially. A partial sum over defensive moves
    // cannot prove mate, and a partial sum over attacking moves cannot
    // disprove it. An already decisive minimum remains valid.
    if searched < moves.len() {
        if is_or {
            aggregate.disproof = aggregate.disproof.max(1);
        } else {
            aggregate.proof = aggregate.proof.max(1);
        }
    }
    aggregate.complete = complete || aggregate.proof == 0 || aggregate.disproof == 0;
    if aggregate.complete && history.is_none() {
        state.cache.insert(cache_key, aggregate);
    }
    aggregate
}

fn saturating_add(left: u64, right: u64) -> u64 {
    left.saturating_add(right).min(INF)
}

fn threshold_reached(value: u64, threshold: u64) -> bool {
    threshold < INF && value >= threshold
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATE_IN_1: &str = "k8/2K6/9/9/4R4/9/9/9/9 b - 1";

    #[test]
    fn proves_known_mate_in_one() {
        let board = Board::from_sfen(MATE_IN_1).unwrap();
        let result = DfpnSolver.solve(
            &board,
            DfpnConfig {
                max_depth: 1,
                node_limit: 1_000,
                ..DfpnConfig::default()
            },
        );
        assert_eq!(result.outcome, DfpnOutcome::Proven);
        assert!(!result.aborted);
        let best_move = result.best_move.expect("proven mate must provide a move");
        let mut after = board.clone();
        after.do_move_for_search(best_move);
        assert!(generate_legal_moves(&mut after).is_empty());
        assert!(is_in_check(&after, after.side_to_move));
        assert_eq!(result.cache_hits, 0);
    }

    #[test]
    fn history_search_still_proves_mate_outside_repetition() {
        let board = Board::from_sfen(MATE_IN_1).unwrap();
        let history = PositionHistory::initial(board.hash());
        let abort = AtomicBool::new(false);
        let result = DfpnSolver.solve_with_history_and_abort(
            &board,
            DfpnConfig {
                max_depth: 1,
                node_limit: 1_000,
                ..DfpnConfig::default()
            },
            &history,
            &abort,
        );
        assert_eq!(result.outcome, DfpnOutcome::Proven);
        let mut after = board.clone();
        after.do_move_for_search(result.best_move.unwrap());
        assert!(generate_legal_moves(&mut after).is_empty());
        assert_eq!(result.cache_hits, 0);
    }

    #[test]
    fn history_search_stops_at_legal_fourfold_repetition() {
        use crate::sfen::parse_position_cmd_with_history;

        for (sfen, cycle) in [
            (
                "k8/9/4g4/9/9/9/4G4/9/8K b - 1",
                ["5g5f", "5c5d", "5f5g", "5d5c"],
            ),
            (
                "4k4/4R4/9/9/9/9/9/9/8K w - 1",
                ["5a4a", "5b4b", "4a5a", "4b5b"],
            ),
        ] {
            let moves = cycle.join(" ");
            let input = format!("sfen {sfen} moves {moves} {moves} {moves}");
            let (board, history) = parse_position_cmd_with_history(&input).unwrap();
            assert!(history.outcome_at_current_position().is_some());
            let abort = AtomicBool::new(false);
            let result = DfpnSolver.solve_with_history_and_abort(
                &board,
                DfpnConfig::default(),
                &history,
                &abort,
            );
            assert_eq!(result.outcome, DfpnOutcome::Disproven);
            assert_eq!(result.nodes, 1);
            assert_eq!(result.best_move, None);
            assert_eq!(history.entries().len(), 13);
        }
    }

    #[test]
    fn selective_boundary_cannot_disprove_unsearched_attacking_moves() {
        let mut board = Board::startpos();
        let moves = MoveBuffer::legal(&mut board);
        assert!(moves.len() > 1);
        let token = board.do_move_for_search(moves.as_slice()[0]);
        let child_hash = board.hash();
        board.undo_move_for_search(token);
        let mut history = PositionHistory::initial(child_hash);
        history.push_after_move(child_hash, Color::Black, false);
        history.push_after_move(child_hash, Color::Black, false);
        history.push_after_move(board.hash(), Color::White, false);
        let result = DfpnSolver.solve_with_history_and_abort(
            &board,
            DfpnConfig {
                max_depth: 1,
                proof_threshold: 1,
                ..DfpnConfig::default()
            },
            &history,
            &AtomicBool::new(false),
        );
        assert_eq!(result.nodes, 2);
        assert_eq!(result.outcome, DfpnOutcome::Unknown);
    }

    #[test]
    fn disproves_empty_position_without_searching() {
        let board = Board::from_sfen("9/9/9/9/9/9/9/9/9 b - 1").unwrap();
        let result = DfpnSolver.solve(&board, DfpnConfig::default());
        assert_eq!(result.outcome, DfpnOutcome::Disproven);
        assert_eq!(result.nodes, 1);
        assert_eq!(result.best_move, None);
        assert_eq!(result.cache_hits, 0);
    }

    #[test]
    fn reports_unknown_when_node_budget_is_exhausted() {
        let board = Board::from_sfen(MATE_IN_1).unwrap();
        let result = DfpnSolver.solve(
            &board,
            DfpnConfig {
                max_depth: 3,
                node_limit: 1,
                ..DfpnConfig::default()
            },
        );
        assert_eq!(result.outcome, DfpnOutcome::Unknown);
        assert!(result.aborted);
        assert_eq!(result.nodes, 1);
        assert_eq!(result.best_move, None);
        assert_eq!(result.cache_hits, 0);
    }

    #[test]
    fn threshold_boundary_returns_unknown_without_caching_partial_numbers() {
        let board = Board::startpos();
        let result = DfpnSolver.solve(
            &board,
            DfpnConfig {
                max_depth: 3,
                node_limit: 1_000,
                proof_threshold: 1,
                disproof_threshold: INF,
                ..DfpnConfig::default()
            },
        );
        assert_eq!(result.outcome, DfpnOutcome::Unknown);
        assert!(!result.aborted);
        assert_eq!(result.cache_hits, 0);
    }

    #[test]
    fn threshold_research_can_recover_a_proven_mate() {
        let board = Board::from_sfen(MATE_IN_1).unwrap();
        let result = DfpnSolver.solve(
            &board,
            DfpnConfig {
                max_depth: 1,
                node_limit: 1_000,
                disproof_threshold: 1,
                re_search_on_threshold: true,
                ..DfpnConfig::default()
            },
        );
        assert_eq!(result.outcome, DfpnOutcome::Proven);
        assert!(!result.aborted);
        assert!(result.best_move.is_some());
        assert!(result.nodes > 1);
    }

    #[test]
    fn cooperative_abort_returns_unknown_without_visiting_a_node() {
        let board = Board::startpos();
        let abort = AtomicBool::new(true);
        let result = DfpnSolver.solve_with_abort(&board, DfpnConfig::default(), &abort);
        assert_eq!(result.outcome, DfpnOutcome::Unknown);
        assert!(result.aborted);
        assert_eq!(result.nodes, 0);
        assert_eq!(result.best_move, None);
    }

    #[test]
    fn disabled_thresholds_match_explicit_unlimited_configuration() {
        let board = Board::from_sfen(MATE_IN_1).unwrap();
        let default_result = DfpnSolver.solve(
            &board,
            DfpnConfig {
                max_depth: 2,
                node_limit: 1_000,
                ..DfpnConfig::default()
            },
        );
        let explicit_result = DfpnSolver.solve(
            &board,
            DfpnConfig {
                max_depth: 2,
                node_limit: 1_000,
                proof_threshold: INF,
                disproof_threshold: INF,
                ..DfpnConfig::default()
            },
        );
        assert_eq!(default_result, explicit_result);
    }

    #[test]
    fn deterministic_mate_corpus_preserves_expected_boundaries() {
        let corpus = [
            (
                MATE_IN_1,
                DfpnOutcome::Proven,
                DfpnConfig {
                    max_depth: 1,
                    node_limit: 1_000,
                    ..DfpnConfig::default()
                },
            ),
            (
                "K8/2k6/9/9/4r4/9/9/9/9 w - 1",
                DfpnOutcome::Proven,
                DfpnConfig {
                    max_depth: 1,
                    node_limit: 1_000,
                    ..DfpnConfig::default()
                },
            ),
            (
                "k8/2K6/9/9/4R4/9/9/9/P8 b - 1",
                DfpnOutcome::Proven,
                DfpnConfig {
                    max_depth: 1,
                    node_limit: 1_000,
                    ..DfpnConfig::default()
                },
            ),
            (
                "k8/2K6/9/9/4R4/9/9/p8/9 b - 1",
                DfpnOutcome::Proven,
                DfpnConfig {
                    max_depth: 1,
                    node_limit: 1_000,
                    ..DfpnConfig::default()
                },
            ),
            (
                "9/9/9/9/9/9/9/9/9 b - 1",
                DfpnOutcome::Disproven,
                DfpnConfig::default(),
            ),
            (
                crate::sfen::STARTPOS_SFEN,
                DfpnOutcome::Unknown,
                DfpnConfig {
                    max_depth: 1,
                    node_limit: 1_000,
                    ..DfpnConfig::default()
                },
            ),
        ];

        for (sfen, expected, config) in corpus {
            let board = Board::from_sfen(sfen).unwrap();
            let result = DfpnSolver.solve(&board, config);
            assert_eq!(result.outcome, expected, "unexpected result for {sfen}");
            assert!(!result.aborted, "unexpected abort for {sfen}");
            if expected == DfpnOutcome::Proven {
                let best_move = result.best_move.expect("proven corpus entry needs a move");
                let mut legal_board = board.clone();
                assert!(
                    generate_legal_moves(&mut legal_board).contains(&best_move),
                    "proven move is not legal for {sfen}"
                );
            }
        }
    }
}
