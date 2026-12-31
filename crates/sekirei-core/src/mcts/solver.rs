//! An opt-in tree search that carries game history and solved outcomes.

use super::*;
use crate::dfpn::{DfpnConfig, DfpnOutcome, DfpnSolver};
use crate::movegen::CheckSquares;
use crate::sfen::RepetitionOutcome;

/// A game outcome proved from the current side's perspective.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum MctsOutcome {
    /// Every available continuation leads to a loss.
    Loss,
    /// A draw can be forced and there is no winning continuation.
    Draw,
    /// A winning continuation has been proved.
    Win,
}

impl MctsOutcome {
    fn flip(self) -> Self {
        match self {
            Self::Win => Self::Loss,
            Self::Draw => Self::Draw,
            Self::Loss => Self::Win,
        }
    }

    pub(super) fn value(self) -> f32 {
        match self {
            Self::Win => 1.0,
            Self::Draw => 0.0,
            Self::Loss => -1.0,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct SolvedNode {
    pub(super) outcome: MctsOutcome,
    best_move: Option<Move>,
}

impl SolvedNode {
    pub(super) fn from_repetition(board: &Board, history: &PositionHistory) -> Option<Self> {
        let outcome = match history.outcome_at_current_position()? {
            RepetitionOutcome::Draw => MctsOutcome::Draw,
            RepetitionOutcome::PerpetualCheck(loser) if loser == board.side_to_move => {
                MctsOutcome::Loss
            }
            RepetitionOutcome::PerpetualCheck(_) => MctsOutcome::Win,
        };
        Some(Self {
            outcome,
            best_move: None,
        })
    }

    pub(super) fn from_no_moves(board: &Board) -> Option<Self> {
        is_in_check(board, board.side_to_move).then_some(Self {
            outcome: MctsOutcome::Loss,
            best_move: None,
        })
    }

    pub(super) fn from_children(children: &[TreeChild]) -> Option<Self> {
        let mut best: Option<Self> = None;
        let mut all_solved = true;
        for child in children {
            let Some(solved) = child.node.solved else {
                all_solved = false;
                continue;
            };
            let outcome = solved.outcome.flip();
            let result = Self {
                outcome,
                best_move: Some(child.mv),
            };
            if outcome == MctsOutcome::Win {
                return Some(result);
            }
            if best.is_none_or(|previous| outcome > previous.outcome) {
                best = Some(result);
            }
        }
        // The tree expands every legal move at once. A possible draw or loss
        // is conclusive only when the whole move list has been solved.
        all_solved.then_some(best).flatten()
    }
}

/// Budgets for the full-tree MCTS solver and its tactical probes.
#[derive(Clone, Copy, Debug)]
pub struct SolverMctsConfig {
    /// MCTS simulation budget, horizon and static-value caching.
    pub tree: TreeMctsConfig,
    /// Maximum depth of each DFPN search.
    pub mate_depth: u16,
    /// Maximum DFPN nodes spent at one MCTS node.
    pub mate_nodes_per_probe: u64,
    /// Maximum DFPN nodes across this invocation. Zero disables DFPN.
    pub mate_nodes_total: u64,
}

impl Default for SolverMctsConfig {
    fn default() -> Self {
        Self {
            tree: TreeMctsConfig::default(),
            mate_depth: 3,
            mate_nodes_per_probe: 256,
            mate_nodes_total: 4096,
        }
    }
}

/// Result of a history-aware MCTS solver invocation.
pub struct SolverMctsInfo {
    /// The move, score, work and tree size from the MCTS search.
    pub tree: TreeMctsInfo,
    /// Result of a completed game proof, if available.
    pub outcome: Option<MctsOutcome>,
    /// DFPN nodes used in this invocation, including unfinished probes.
    pub mate_nodes: u64,
    /// Visits at the current root before this invocation.
    pub reused_visits: u32,
}

pub(super) struct ProofSearch {
    config: SolverMctsConfig,
    nodes: u64,
}

impl ProofSearch {
    pub(super) fn probe_mate(
        &mut self,
        board: &mut Board,
        history: &PositionHistory,
        abort: &AtomicBool,
    ) -> Option<SolvedNode> {
        let budget = self
            .config
            .mate_nodes_total
            .saturating_sub(self.nodes)
            .min(self.config.mate_nodes_per_probe);
        if budget == 0 || self.config.mate_depth == 0 {
            return None;
        }
        let checks = CheckSquares::new(board);
        if !MoveBuffer::legal(board)
            .as_slice()
            .iter()
            .any(|&mv| checks.gives_direct_check(mv))
        {
            return None;
        }
        let result = DfpnSolver.solve_with_history_and_abort(
            board,
            DfpnConfig {
                max_depth: self.config.mate_depth,
                node_limit: budget,
                ..DfpnConfig::default()
            },
            history,
            abort,
        );
        self.nodes += result.nodes;
        if !result.aborted
            && result.outcome == DfpnOutcome::Proven
            && let Some(mv) = result.best_move
        {
            return Some(SolvedNode {
                outcome: MctsOutcome::Win,
                best_move: Some(mv),
            });
        }
        None
    }
}

/// Experimental MCTS solver for one game. A subtree follows moves played
/// through this session and keeps the history in which its proofs hold.
/// Uses board moves, checkmate and repetition without entering-king declarations.
pub struct SolverMcts<P, V> {
    board: Board,
    history: PositionHistory,
    root: TreeNode,
    policy: P,
    value: V,
    nodes: u32,
}

impl<P: MctsPolicy, V: MctsValue> SolverMcts<P, V> {
    /// Start a new solver session. A mismatched final history hash is rejected.
    pub fn new(board: Board, history: PositionHistory, policy: P, value: V) -> Option<Self> {
        (history.entries().last()?.hash == board.hash()).then(|| Self {
            board,
            history,
            root: TreeNode::new(),
            policy,
            value,
            nodes: 1,
        })
    }

    /// Advance over a legal game move, reusing the corresponding child when
    /// the search already visited or expanded it.
    pub fn advance(&mut self, mv: Move) -> bool {
        if self.history.outcome_at_current_position().is_some()
            || !MoveBuffer::legal(&mut self.board).as_slice().contains(&mv)
        {
            return false;
        }
        let mover = self.board.side_to_move;
        self.board.do_move(mv);
        self.history.push_after_move(
            self.board.hash(),
            mover,
            is_in_check(&self.board, self.board.side_to_move),
        );
        self.root = self
            .root
            .children
            .iter()
            .position(|child| child.mv == mv)
            .map_or_else(TreeNode::new, |i| self.root.children.swap_remove(i).node);
        self.nodes = subtree_size(&self.root);
        true
    }

    /// Run simulations and bounded DFPN probes while observing the caller's
    /// stop signal. A canceled simulation adds no completed root visit.
    pub fn search(&mut self, config: SolverMctsConfig, abort: &AtomicBool) -> SolverMctsInfo {
        let legal = MoveBuffer::legal(&mut self.board);
        if let Some(terminal) =
            SolvedNode::from_repetition(&self.board, &self.history).or_else(|| {
                if legal.is_empty() {
                    SolvedNode::from_no_moves(&self.board)
                } else {
                    None
                }
            })
        {
            self.root.solved = Some(terminal);
        }
        let reused_visits = self.root.visits;
        let mut value_cache = HashMap::new();
        let mut value_cache_hits = 0;
        let mut proof_search = ProofSearch { config, nodes: 0 };
        let mut simulations = 0;
        // Every simulation undoes its moves, so one working board serves all.
        let mut board = self.board.clone();
        for _ in 0..config.tree.simulations {
            if abort.load(Ordering::Relaxed) || self.root.solved.is_some() || legal.is_empty() {
                break;
            }
            let mut context = TreeSimulationContext {
                exploration: TreeMcts::default().exploration,
                policy: &self.policy,
                value: &self.value,
                nodes: &mut self.nodes,
                cache_enabled: config.tree.value_cache,
                value_cache: &mut value_cache,
                value_cache_hits: &mut value_cache_hits,
                abort,
                proof_search: Some(&mut proof_search),
            };
            if tree_simulate(
                &mut board,
                &mut self.root,
                config.tree.max_depth,
                &mut context,
                Some(&self.history),
            )
            .is_none()
            {
                break;
            }
            simulations += 1;
        }

        let best = self.root.children.iter().max_by(|a, b| {
            // Prefer any unknown branch to a proved loss. A solved root
            // uses the winning or drawing witness instead of the visit count.
            let lost = |c: &TreeChild| {
                c.node
                    .solved
                    .is_some_and(|solved| solved.outcome == MctsOutcome::Win)
            };
            lost(b)
                .cmp(&lost(a))
                .then_with(|| a.node.visits.cmp(&b.node.visits))
                .then_with(|| move_key(b.mv).cmp(&move_key(a.mv)))
        });
        let best_move = self.root.solved.map_or_else(
            || {
                best.map(|child| child.mv)
                    .or_else(|| legal.as_slice().first().copied())
            },
            |solved| solved.best_move,
        );
        let score = self.root.solved.map_or_else(
            || {
                best.filter(|child| child.node.visits > 0)
                    .map_or(0.0, |child| {
                        -child.node.value_sum / child.node.visits as f32
                    })
            },
            |solved| solved.outcome.value(),
        );
        SolverMctsInfo {
            tree: TreeMctsInfo {
                best_move,
                score: (score.clamp(-1.0, 1.0) * 1_000.0) as i32,
                simulations,
                nodes: self.nodes,
                root_children: legal.len(),
                value_cache_hits,
            },
            outcome: self.root.solved.map(|solved| solved.outcome),
            mate_nodes: proof_search.nodes,
            reused_visits,
        }
    }
}

fn subtree_size(node: &TreeNode) -> u32 {
    node.children.iter().fold(1u32, |size, child| {
        size.saturating_add(subtree_size(&child.node))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loss_or_draw_requires_every_legal_child() {
        let mut board = Board::startpos();
        let moves = MoveBuffer::legal(&mut board);
        let mut node = TreeNode::new();
        expand_node(&board, &mut node, &UniformPolicy, moves.as_slice());
        let known = |outcome| {
            Some(SolvedNode {
                outcome,
                best_move: None,
            })
        };
        node.children[0].node.solved = known(MctsOutcome::Draw);
        assert!(SolvedNode::from_children(&node.children).is_none());
        node.children[0].node.solved = known(MctsOutcome::Loss);
        let solved = SolvedNode::from_children(&node.children).unwrap();
        assert_eq!(solved.outcome, MctsOutcome::Win);
        assert_eq!(solved.best_move, Some(node.children[0].mv));
        for child in &mut node.children {
            child.node.solved = known(MctsOutcome::Win);
        }
        assert_eq!(
            SolvedNode::from_children(&node.children).unwrap().outcome,
            MctsOutcome::Loss
        );
        node.children[0].node.solved = known(MctsOutcome::Draw);
        assert_eq!(
            SolvedNode::from_children(&node.children).unwrap().outcome,
            MctsOutcome::Draw
        );
    }

    #[test]
    fn proved_mate_overrides_visits_and_abort_keeps_the_budget() {
        let board = Board::from_sfen("k8/2K6/9/9/4R4/9/9/9/9 b - 1").unwrap();
        let history = PositionHistory::initial(board.hash());
        let mut solver = SolverMcts::new(board, history, UniformPolicy, MaterialValue).unwrap();
        let config = SolverMctsConfig {
            mate_depth: 1,
            mate_nodes_total: 128,
            ..SolverMctsConfig::default()
        };
        let abort = AtomicBool::new(true);
        let stopped = solver.search(config, &abort);
        assert_eq!(stopped.tree.simulations, 0);
        assert_eq!(stopped.mate_nodes, 0);
        assert!(stopped.outcome.is_none());
        abort.store(false, Ordering::Relaxed);
        let won = solver.search(config, &abort);
        assert_eq!(won.outcome, Some(MctsOutcome::Win));
        assert_eq!(won.tree.simulations, 1);
        assert!(won.mate_nodes <= config.mate_nodes_total);
        assert!(solver.advance(won.tree.best_move.unwrap()));
        let ended = solver.search(config, &abort);
        assert_eq!(ended.outcome, Some(MctsOutcome::Loss));
        assert_eq!(ended.tree.best_move, None);
        assert_eq!(ended.tree.simulations, 0);
    }

    #[test]
    fn exhausted_mate_budget_leaves_the_result_unproved() {
        let board = Board::from_sfen("k8/2K6/9/9/4R4/9/9/9/9 b - 1").unwrap();
        let history = PositionHistory::initial(board.hash());
        let mut solver = SolverMcts::new(board, history, UniformPolicy, MaterialValue).unwrap();
        let config = SolverMctsConfig {
            tree: TreeMctsConfig {
                simulations: 1,
                max_depth: 0,
                ..TreeMctsConfig::default()
            },
            mate_nodes_total: 1,
            ..SolverMctsConfig::default()
        };
        let result = solver.search(config, &AtomicBool::new(false));
        assert_eq!(result.mate_nodes, 1);
        assert!(result.outcome.is_none());
    }

    #[test]
    fn adjudicates_repetition_without_spending_any_search_budget() {
        use crate::sfen::parse_position_cmd_with_history;

        for (sfen, moves, outcome) in [
            (
                "k8/9/4g4/9/9/9/4G4/9/8K b - 1",
                "5g5f 5c5d 5f5g 5d5c",
                MctsOutcome::Draw,
            ),
            (
                "4k4/4R4/9/9/9/9/9/9/8K w - 1",
                "5a4a 5b4b 4a5a 4b5b",
                MctsOutcome::Win,
            ),
        ] {
            let input = format!("sfen {sfen} moves {moves} {moves} {moves}");
            let (board, history) = parse_position_cmd_with_history(&input).unwrap();
            let mut solver = SolverMcts::new(board, history, UniformPolicy, MaterialValue).unwrap();
            let result = solver.search(
                SolverMctsConfig {
                    tree: TreeMctsConfig {
                        simulations: 0,
                        ..TreeMctsConfig::default()
                    },
                    ..SolverMctsConfig::default()
                },
                &AtomicBool::new(true),
            );
            assert_eq!(result.outcome, Some(outcome));
            assert_eq!(result.tree.best_move, None);
            assert_eq!(result.tree.simulations, 0);
            assert_eq!(result.mate_nodes, 0);
        }
    }

    #[test]
    fn visited_subtrees_follow_a_played_move() {
        let board = Board::startpos();
        let history = PositionHistory::initial(board.hash());
        let mut solver = SolverMcts::new(board, history, UniformPolicy, MaterialValue).unwrap();
        let config = SolverMctsConfig {
            tree: TreeMctsConfig {
                simulations: 32,
                ..TreeMctsConfig::default()
            },
            mate_nodes_total: 1,
            ..SolverMctsConfig::default()
        };
        let abort = AtomicBool::new(false);
        let first = solver.search(config, &abort);
        assert_eq!(first.reused_visits, 0);
        assert!(first.outcome.is_none());
        assert!(solver.advance(first.tree.best_move.unwrap()));
        let next = solver.search(config, &abort);
        assert!(next.reused_visits > 0);
        assert!(next.mate_nodes <= config.mate_nodes_total);
    }
}
