//! Deterministic PV-MCTS root pilot.
//!
//! This module is deliberately opt-in and independent from the production
//! alpha-beta search path. It provides the first vertical slice for the
//! Sinfonietta breadth track: policy priors and value evaluation are injected
//! through small safe traits, while the root visit accounting is fully
//! deterministic for a fixed board and simulation count.

use crate::board::Board;
use crate::eval::evaluate;
use crate::movegen::{MoveBuffer, count_legal_moves, is_in_check};
use crate::mv::Move;
use crate::nnue::NnueWeights;
use crate::sfen::PositionHistory;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

mod solver;
pub use solver::{MctsOutcome, SolverMcts, SolverMctsConfig, SolverMctsInfo};
use solver::{ProofSearch, SolvedNode};

/// Supplies a non-negative prior for a root move.
pub trait MctsPolicy {
    /// Return the prior weight for `mv` in `board`.
    fn prior(&self, board: &Board, mv: Move) -> f32;
}

/// Supplies a value in the range `[-1.0, 1.0]` from the side-to-move view.
pub trait MctsValue {
    /// Evaluate `board` from its side-to-move perspective.
    fn value(&self, board: &Board) -> f32;
}

/// Uniform policy used by the pilot when no trained policy is available.
#[derive(Clone, Copy, Debug, Default)]
pub struct UniformPolicy;

impl MctsPolicy for UniformPolicy {
    fn prior(&self, _board: &Board, _mv: Move) -> f32 {
        1.0
    }
}

/// Bounded material value used by the pilot when no NNUE value is injected.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaterialValue;

impl MctsValue for MaterialValue {
    fn value(&self, board: &Board) -> f32 {
        (evaluate(board) as f32 / 2_000.0).tanh()
    }
}

/// Fixed, process-isolated NNUE value provider for the MCTS pilot.
pub struct NnueValue {
    weights: NnueWeights,
    /// Centipawn scale mapped to the MCTS value range with `tanh`.
    pub scale: f32,
}

impl NnueValue {
    /// Create a provider from an explicitly loaded checkpoint.
    pub fn new(weights: NnueWeights) -> Self {
        Self {
            weights,
            scale: 2_000.0,
        }
    }

    /// Create a deterministic provider using the built-in diagnostic weights.
    pub fn default_lcg() -> Self {
        Self::new(NnueWeights::default_lcg())
    }
}

impl MctsValue for NnueValue {
    fn value(&self, board: &Board) -> f32 {
        (board.evaluate_with_weights(&self.weights) as f32 / self.scale.max(1.0)).tanh()
    }
}

/// Root-level PV-MCTS pilot.
#[derive(Clone, Copy, Debug)]
pub struct RootMcts {
    /// Exploration coefficient used by the UCB selection rule.
    pub exploration: f32,
}

impl Default for RootMcts {
    fn default() -> Self {
        Self {
            exploration: std::f32::consts::SQRT_2,
        }
    }
}

/// Configuration for a deterministic root pilot.
#[derive(Clone, Copy, Debug)]
pub struct MctsConfig {
    /// Number of simulations to run.
    pub simulations: u32,
    /// Optional visit period for root progressive widening. `None` expands
    /// every legal root move; a finite value starts with one move and adds a
    /// move after each period of root visits.
    pub root_widening: Option<u32>,
    /// Cache deterministic child values by position hash.
    pub value_cache: bool,
}

impl Default for MctsConfig {
    fn default() -> Self {
        Self {
            simulations: 128,
            root_widening: None,
            value_cache: false,
        }
    }
}

/// Result of a root pilot search.
#[derive(Clone, Copy, Debug)]
pub struct MctsInfo {
    /// Most visited root move, with deterministic score tie-breaking.
    pub best_move: Option<Move>,
    /// Root value converted to centipawns.
    pub score: i32,
    /// Number of simulations actually completed.
    pub simulations: u32,
    /// Number of legal root children.
    pub root_children: usize,
    /// Number of root children eligible for selection after widening.
    pub expanded_root_children: usize,
    /// Number of child-value lookups served by the local cache.
    pub value_cache_hits: u32,
}

/// Configuration for the opt-in full-tree MCTS pilot.
#[derive(Clone, Copy, Debug)]
pub struct TreeMctsConfig {
    /// Number of simulations to run.
    pub simulations: u32,
    /// Maximum number of plies sampled below the root.
    pub max_depth: u16,
    /// Cache deterministic leaf values by position and remaining depth.
    pub value_cache: bool,
}

impl Default for TreeMctsConfig {
    fn default() -> Self {
        Self {
            simulations: 128,
            max_depth: 4,
            value_cache: false,
        }
    }
}

/// Result of the opt-in full-tree MCTS pilot.
#[derive(Clone, Copy, Debug)]
pub struct TreeMctsInfo {
    /// Most visited root move, with deterministic tie-breaking.
    pub best_move: Option<Move>,
    /// Root value in centipawns from the root side's perspective.
    pub score: i32,
    /// Number of completed simulations.
    pub simulations: u32,
    /// Number of visited tree nodes.
    pub nodes: u32,
    /// Number of legal root children.
    pub root_children: usize,
    /// Number of leaf-value lookups served by the local cache.
    pub value_cache_hits: u32,
}

#[derive(Clone)]
struct RootChild {
    mv: Move,
    prior: f32,
    visits: u32,
    value_sum: f32,
    position: Board,
    terminal_value: Option<f32>,
}

struct TreeNode {
    visits: u32,
    value_sum: f32,
    children: Vec<TreeChild>,
    solved: Option<SolvedNode>,
}

struct TreeChild {
    mv: Move,
    prior: f32,
    node: TreeNode,
}

struct TreeSimulationContext<'a, P, V> {
    exploration: f32,
    policy: &'a P,
    value: &'a V,
    nodes: &'a mut u32,
    cache_enabled: bool,
    value_cache: &'a mut HashMap<(u64, u16), f32>,
    value_cache_hits: &'a mut u32,
    abort: &'a AtomicBool,
    proof_search: Option<&'a mut ProofSearch>,
}

impl TreeNode {
    fn new() -> Self {
        Self {
            visits: 0,
            value_sum: 0.0,
            children: Vec::new(),
            solved: None,
        }
    }
}

/// Full-tree MCTS pilot. This is deliberately separate from the production
/// alpha-beta path and does not yet merge transpositions between branches.
#[derive(Clone, Copy, Debug)]
pub struct TreeMcts {
    /// Exploration coefficient used by UCB selection.
    pub exploration: f32,
}

impl Default for TreeMcts {
    fn default() -> Self {
        Self {
            exploration: std::f32::consts::SQRT_2,
        }
    }
}

impl TreeMcts {
    /// Run a bounded full-tree MCTS search with injected policy and value.
    pub fn search<P: MctsPolicy, V: MctsValue>(
        &self,
        board: &Board,
        config: TreeMctsConfig,
        policy: &P,
        value: &V,
    ) -> TreeMctsInfo {
        let abort = AtomicBool::new(false);
        self.search_with_abort(board, config, policy, value, &abort)
    }

    /// Run a bounded full-tree search that cooperatively observes `abort`.
    ///
    /// The flag is checked between simulations and at every recursive node.
    /// Partial simulations are discarded, so the returned visit totals only
    /// include completed simulations.
    pub fn search_with_abort<P: MctsPolicy, V: MctsValue>(
        &self,
        board: &Board,
        config: TreeMctsConfig,
        policy: &P,
        value: &V,
        abort: &AtomicBool,
    ) -> TreeMctsInfo {
        let mut root_probe = board.clone();
        let root_moves = MoveBuffer::legal(&mut root_probe);
        if root_moves.is_empty() {
            return TreeMctsInfo {
                best_move: None,
                score: if is_in_check(&root_probe, root_probe.side_to_move) {
                    -1_000
                } else {
                    0
                },
                simulations: 0,
                nodes: 1,
                root_children: 0,
                value_cache_hits: 0,
            };
        }

        let mut root = TreeNode::new();
        expand_node(board, &mut root, policy, root_moves.as_slice());
        let mut nodes = 1;
        let mut completed = 0;
        let mut value_cache = HashMap::new();
        let mut value_cache_hits = 0;
        // Every simulation undoes its moves, so one working board serves all.
        let mut current = board.clone();
        for _ in 0..config.simulations {
            if abort.load(Ordering::Relaxed) {
                break;
            }
            let mut context = TreeSimulationContext {
                exploration: self.exploration,
                policy,
                value,
                nodes: &mut nodes,
                cache_enabled: config.value_cache,
                value_cache: &mut value_cache,
                value_cache_hits: &mut value_cache_hits,
                abort,
                proof_search: None,
            };
            if tree_simulate(
                &mut current,
                &mut root,
                config.max_depth,
                &mut context,
                None,
            )
            .is_none()
            {
                break;
            }
            completed += 1;
        }

        let best = root.children.iter().max_by(|left, right| {
            left.node
                .visits
                .cmp(&right.node.visits)
                .then_with(|| move_key(right.mv).cmp(&move_key(left.mv)))
        });
        let root_value = best
            .filter(|child| child.node.visits > 0)
            .map(|child| -child.node.value_sum / child.node.visits as f32)
            .unwrap_or(0.0);
        TreeMctsInfo {
            best_move: best.map(|child| child.mv),
            score: (root_value.clamp(-1.0, 1.0) * 1_000.0) as i32,
            simulations: completed,
            nodes,
            root_children: root.children.len(),
            value_cache_hits,
        }
    }
}

/// Configuration for the arena-backed transposition pilot.
#[derive(Clone, Copy, Debug)]
pub struct SharedTreeMctsConfig {
    /// Number of simulations to run.
    pub simulations: u32,
    /// Maximum number of plies sampled below the root.
    pub max_depth: u16,
    /// Reuse nodes with the same position and remaining depth.
    pub share_transpositions: bool,
}

impl Default for SharedTreeMctsConfig {
    fn default() -> Self {
        Self {
            simulations: 128,
            max_depth: 4,
            share_transpositions: true,
        }
    }
}

/// Result of the arena-backed transposition pilot.
#[derive(Clone, Copy, Debug)]
pub struct SharedTreeMctsInfo {
    /// Most visited root move.
    pub best_move: Option<Move>,
    /// Root value in centipawns.
    pub score: i32,
    /// Number of completed simulations.
    pub simulations: u32,
    /// Number of allocated arena nodes.
    pub nodes: u32,
    /// Number of legal root children.
    pub root_children: usize,
    /// Number of child links that reused an existing position/depth node.
    pub transposition_hits: u32,
}

struct SharedTreeNode {
    visits: u32,
    value_sum: f32,
    children: Vec<SharedTreeChild>,
}

struct SharedTreeChild {
    mv: Move,
    prior: f32,
    node: usize,
}

struct SharedSearchContext<'a, P, V> {
    policy: &'a P,
    value: &'a V,
    arena: &'a mut Vec<SharedTreeNode>,
    index: &'a mut HashMap<(u64, u16), usize>,
    transposition_hits: &'a mut u32,
    share_transpositions: bool,
    abort: &'a AtomicBool,
}

/// Arena-backed full-tree MCTS pilot with safe node sharing.
///
/// A node is shared only when both the position hash and remaining depth
/// match. The arena indices avoid reference-counting and runtime borrow
/// cycles, while all mutation remains local to one search call.
#[derive(Clone, Copy, Debug)]
pub struct SharedTreeMcts {
    /// Exploration coefficient used by UCB selection.
    pub exploration: f32,
}

impl Default for SharedTreeMcts {
    fn default() -> Self {
        Self {
            exploration: std::f32::consts::SQRT_2,
        }
    }
}

impl SharedTreeMcts {
    /// Run an arena-backed search with transposition sharing.
    pub fn search<P: MctsPolicy, V: MctsValue>(
        &self,
        board: &Board,
        config: SharedTreeMctsConfig,
        policy: &P,
        value: &V,
    ) -> SharedTreeMctsInfo {
        let abort = AtomicBool::new(false);
        self.search_with_abort(board, config, policy, value, &abort)
    }

    /// Run an arena-backed search while cooperatively observing `abort`.
    pub fn search_with_abort<P: MctsPolicy, V: MctsValue>(
        &self,
        board: &Board,
        config: SharedTreeMctsConfig,
        policy: &P,
        value: &V,
        abort: &AtomicBool,
    ) -> SharedTreeMctsInfo {
        let mut probe = board.clone();
        let root_moves = MoveBuffer::legal(&mut probe);
        if root_moves.is_empty() {
            return SharedTreeMctsInfo {
                best_move: None,
                score: if is_in_check(&probe, probe.side_to_move) {
                    -1_000
                } else {
                    0
                },
                simulations: 0,
                nodes: 1,
                root_children: 0,
                transposition_hits: 0,
            };
        }

        let mut arena = vec![SharedTreeNode {
            visits: 0,
            value_sum: 0.0,
            children: Vec::new(),
        }];
        let mut index = HashMap::new();
        let mut transposition_hits = 0;
        let mut completed = 0;
        {
            let mut context = SharedSearchContext {
                policy,
                value,
                arena: &mut arena,
                index: &mut index,
                transposition_hits: &mut transposition_hits,
                share_transpositions: config.share_transpositions,
                abort,
            };
            shared_expand(
                board,
                0,
                config.max_depth,
                root_moves.as_slice(),
                &mut context,
            );
            // Every simulation undoes its moves, so one working board serves all.
            let mut current = board.clone();
            for _ in 0..config.simulations {
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                if shared_simulate(
                    &mut current,
                    0,
                    config.max_depth,
                    self.exploration,
                    &mut context,
                )
                .is_none()
                {
                    break;
                }
                completed += 1;
            }
        }

        let root = &arena[0];
        let best = root.children.iter().max_by(|left, right| {
            arena[left.node]
                .visits
                .cmp(&arena[right.node].visits)
                .then_with(|| move_key(right.mv).cmp(&move_key(left.mv)))
        });
        let root_value = best
            .filter(|child| arena[child.node].visits > 0)
            .map(|child| -arena[child.node].value_sum / arena[child.node].visits as f32)
            .unwrap_or(0.0);
        SharedTreeMctsInfo {
            best_move: best.map(|child| child.mv),
            score: (root_value.clamp(-1.0, 1.0) * 1_000.0) as i32,
            simulations: completed,
            nodes: arena.len() as u32,
            root_children: root.children.len(),
            transposition_hits,
        }
    }
}

fn shared_expand<P: MctsPolicy, V: MctsValue>(
    board: &Board,
    node_index: usize,
    depth_left: u16,
    moves: &[Move],
    context: &mut SharedSearchContext<'_, P, V>,
) {
    let mut children = Vec::with_capacity(moves.len());
    // One scratch copy per expansion; only each child's hash is needed.
    let mut scratch = board.clone();
    for &mv in moves {
        let token = scratch.do_move_without_eval(mv);
        let key = (scratch.hash(), depth_left.saturating_sub(1));
        scratch.undo_move_without_eval(token);
        let child_index = if context.share_transpositions {
            if let Some(&existing) = context.index.get(&key) {
                *context.transposition_hits += 1;
                existing
            } else {
                let created = context.arena.len();
                context.arena.push(SharedTreeNode {
                    visits: 0,
                    value_sum: 0.0,
                    children: Vec::new(),
                });
                context.index.insert(key, created);
                created
            }
        } else {
            let created = context.arena.len();
            context.arena.push(SharedTreeNode {
                visits: 0,
                value_sum: 0.0,
                children: Vec::new(),
            });
            created
        };
        children.push(SharedTreeChild {
            mv,
            prior: sanitized_prior(context.policy.prior(board, mv)),
            node: child_index,
        });
    }
    if children.iter().all(|child| child.prior == 0.0) {
        for child in &mut children {
            child.prior = 1.0;
        }
    }
    children.sort_by(|left, right| {
        right
            .prior
            .total_cmp(&left.prior)
            .then_with(|| move_key(left.mv).cmp(&move_key(right.mv)))
    });
    context.arena[node_index].children = children;
}

fn shared_simulate<P: MctsPolicy, V: MctsValue>(
    board: &mut Board,
    node_index: usize,
    depth_left: u16,
    exploration: f32,
    context: &mut SharedSearchContext<'_, P, V>,
) -> Option<f32> {
    board.materialize_hkp();
    if context.abort.load(Ordering::Relaxed) {
        return None;
    }
    if context.arena[node_index].children.is_empty() {
        if depth_left == 0 {
            if count_legal_moves(board) == 0 {
                let result = if is_in_check(board, board.side_to_move) {
                    -1.0
                } else {
                    0.0
                };
                if context.abort.load(Ordering::Relaxed) {
                    return None;
                }
                context.arena[node_index].visits += 1;
                context.arena[node_index].value_sum += result;
                return Some(result);
            }
            let result = context.value.value(board).clamp(-1.0, 1.0);
            if context.abort.load(Ordering::Relaxed) {
                return None;
            }
            context.arena[node_index].visits += 1;
            context.arena[node_index].value_sum += result;
            return Some(result);
        }
        let moves = MoveBuffer::legal(board);
        if moves.is_empty() {
            let result = if is_in_check(board, board.side_to_move) {
                -1.0
            } else {
                0.0
            };
            if context.abort.load(Ordering::Relaxed) {
                return None;
            }
            context.arena[node_index].visits += 1;
            context.arena[node_index].value_sum += result;
            return Some(result);
        }
        shared_expand(board, node_index, depth_left, moves.as_slice(), context);
    } else if depth_left == 0 {
        let result = context.value.value(board).clamp(-1.0, 1.0);
        context.arena[node_index].visits += 1;
        context.arena[node_index].value_sum += result;
        return Some(result);
    }
    let total_visits = context.arena[node_index].visits;
    let exploration_scale = exploration_scale(total_visits);
    let children = &context.arena[node_index].children;
    let mut selected_index = 0;
    let mut best_score = f32::NEG_INFINITY;
    for (index, child) in children.iter().enumerate() {
        let score = shared_ucb(child, context.arena, exploration_scale, exploration);
        // Prefer the later child on equal scores, matching the previous
        // max_by tie-break while evaluating each candidate only once.
        if index == 0 || score >= best_score {
            selected_index = index;
            best_score = score;
        }
    }
    let (selected_move, selected_node) = {
        let selected = &children[selected_index];
        (selected.mv, selected.node)
    };
    let token = board.do_move_for_search(selected_move);
    let child_value = shared_simulate(board, selected_node, depth_left - 1, exploration, context);
    board.undo_move_for_search(token);
    if context.abort.load(Ordering::Relaxed) {
        return None;
    }
    let result = -child_value?;
    context.arena[node_index].visits += 1;
    context.arena[node_index].value_sum += result;
    Some(result)
}

fn shared_ucb(
    child: &SharedTreeChild,
    arena: &[SharedTreeNode],
    exploration_scale: f32,
    exploration: f32,
) -> f32 {
    let node = &arena[child.node];
    if node.visits == 0 {
        return f32::INFINITY;
    }
    -node.value_sum / node.visits as f32
        + exploration * child.prior * exploration_scale / (node.visits as f32).sqrt()
}

fn expand_node<P: MctsPolicy>(board: &Board, node: &mut TreeNode, policy: &P, moves: &[Move]) {
    node.children = moves
        .iter()
        .copied()
        .map(|mv| TreeChild {
            mv,
            prior: sanitized_prior(policy.prior(board, mv)),
            node: TreeNode::new(),
        })
        .collect();
    if node.children.iter().all(|child| child.prior == 0.0) {
        for child in &mut node.children {
            child.prior = 1.0;
        }
    }
    node.children.sort_by(|left, right| {
        right
            .prior
            .total_cmp(&left.prior)
            .then_with(|| move_key(left.mv).cmp(&move_key(right.mv)))
    });
}

fn tree_simulate<P: MctsPolicy, V: MctsValue>(
    board: &mut Board,
    node: &mut TreeNode,
    depth_left: u16,
    context: &mut TreeSimulationContext<'_, P, V>,
    history: Option<&PositionHistory>,
) -> Option<f32> {
    board.materialize_hkp();
    if context.abort.load(Ordering::Relaxed) {
        return None;
    }
    if let Some(history) = history {
        if node.visits == 0 && node.solved.is_none() {
            node.solved = SolvedNode::from_repetition(board, history).or_else(|| {
                context
                    .proof_search
                    .as_deref_mut()?
                    .probe_mate(board, history, context.abort)
            });
        }
        if node.solved.is_none() && !node.children.is_empty() {
            node.solved = SolvedNode::from_children(&node.children);
        }
        if context.abort.load(Ordering::Relaxed) {
            return None;
        }
        if let Some(solved) = node.solved {
            let result = solved.outcome.value();
            node.visits += 1;
            node.value_sum += result;
            return Some(result);
        }
    }
    if node.children.is_empty() {
        if depth_left == 0 {
            if count_legal_moves(board) == 0 {
                let solved = SolvedNode::from_no_moves(board);
                if history.is_some() {
                    node.solved = solved;
                }
                let result = solved.map_or(0.0, |solved| solved.outcome.value());
                node.visits += 1;
                node.value_sum += result;
                return Some(result);
            }
            let key = (board.hash(), depth_left);
            let result = if context.cache_enabled {
                if let Some(&cached) = context.value_cache.get(&key) {
                    *context.value_cache_hits += 1;
                    cached
                } else {
                    let computed = context.value.value(board).clamp(-1.0, 1.0);
                    context.value_cache.insert(key, computed);
                    computed
                }
            } else {
                context.value.value(board).clamp(-1.0, 1.0)
            };
            if context.abort.load(Ordering::Relaxed) {
                return None;
            }
            node.visits += 1;
            node.value_sum += result;
            return Some(result);
        }
        let moves = MoveBuffer::legal(board);
        if moves.is_empty() {
            let solved = SolvedNode::from_no_moves(board);
            if history.is_some() {
                node.solved = solved;
            }
            let result = solved.map_or(0.0, |solved| solved.outcome.value());
            if context.abort.load(Ordering::Relaxed) {
                return None;
            }
            node.visits += 1;
            node.value_sum += result;
            return Some(result);
        }
        expand_node(board, node, context.policy, moves.as_slice());
        *context.nodes = context.nodes.saturating_add(node.children.len() as u32);
    } else if depth_left == 0 {
        let key = (board.hash(), depth_left);
        let result = if context.cache_enabled {
            if let Some(&cached) = context.value_cache.get(&key) {
                *context.value_cache_hits += 1;
                cached
            } else {
                let computed = context.value.value(board).clamp(-1.0, 1.0);
                context.value_cache.insert(key, computed);
                computed
            }
        } else {
            context.value.value(board).clamp(-1.0, 1.0)
        };
        if context.abort.load(Ordering::Relaxed) {
            return None;
        }
        node.visits += 1;
        node.value_sum += result;
        return Some(result);
    }

    let total_visits = node.visits;
    let exploration_scale = exploration_scale(total_visits);
    let mut selected = None;
    let mut best_score = f32::NEG_INFINITY;
    for (index, child) in node.children.iter().enumerate() {
        if history.is_some() && child.node.solved.is_some() {
            continue;
        }
        let score = ucb_score_cached(
            child.node.visits,
            -child.node.value_sum,
            child.prior,
            exploration_scale,
            context.exploration,
        );
        // The old max_by tie-break preferred the later child. `>=` preserves
        // that deterministic rule while evaluating each score only once.
        if selected.is_none() || score >= best_score {
            selected = Some(index);
            best_score = score;
        }
    }
    let child = &mut node.children[selected?];
    let mover = board.side_to_move;
    let token = board.do_move_for_search(child.mv);
    let child_history = history
        .map(|line| line.after_move(board.hash(), mover, is_in_check(board, board.side_to_move)));
    let child_value = tree_simulate(
        board,
        &mut child.node,
        depth_left - 1,
        context,
        child_history.as_ref(),
    );
    board.undo_move_for_search(token);
    if context.abort.load(Ordering::Relaxed) {
        return None;
    }
    let result = -child_value?;
    if history.is_some() {
        node.solved = SolvedNode::from_children(&node.children);
    }
    let result = node.solved.map_or(result, |solved| solved.outcome.value());
    node.visits += 1;
    node.value_sum += result;
    Some(result)
}

impl RootMcts {
    /// Run a deterministic root pilot with injected policy and value models.
    pub fn search<P: MctsPolicy, V: MctsValue>(
        &self,
        board: &Board,
        config: MctsConfig,
        policy: &P,
        value: &V,
    ) -> MctsInfo {
        let mut root = board.clone();
        let moves = MoveBuffer::legal(&mut root);
        if moves.is_empty() {
            let terminal = if is_in_check(&root, root.side_to_move) {
                -1.0
            } else {
                0.0
            };
            return MctsInfo {
                best_move: None,
                score: (terminal * 1_000.0) as i32,
                simulations: 0,
                root_children: 0,
                expanded_root_children: 0,
                value_cache_hits: 0,
            };
        }

        let mut children: Vec<RootChild> = moves
            .as_slice()
            .iter()
            .copied()
            .map(|mv| {
                let mut position = board.clone();
                position.do_move_for_search(mv);
                position.materialize_hkp();
                let terminal_value = {
                    let mut probe = position.clone();
                    (count_legal_moves(&mut probe) == 0).then(|| {
                        if is_in_check(&probe, probe.side_to_move) {
                            1.0
                        } else {
                            0.0
                        }
                    })
                };
                RootChild {
                    mv,
                    prior: sanitized_prior(policy.prior(board, mv)),
                    visits: 0,
                    value_sum: 0.0,
                    position,
                    terminal_value,
                }
            })
            .collect();
        if children.iter().all(|child| child.prior == 0.0) {
            for child in &mut children {
                child.prior = 1.0;
            }
        }
        children.sort_by(|left, right| {
            right
                .prior
                .total_cmp(&left.prior)
                .then_with(|| move_key(left.mv).cmp(&move_key(right.mv)))
        });

        let mut completed = 0;
        let mut value_cache = HashMap::new();
        let mut value_cache_hits = 0;
        for _ in 0..config.simulations {
            // Every completed iteration increments exactly one root child, so
            // the root visit total is already available without rescanning the
            // whole child list.
            let total_visits = completed;
            let exploration_scale = exploration_scale(total_visits);
            let expanded_len = config
                .root_widening
                .map(|period| 1 + (total_visits / period.max(1)) as usize)
                .unwrap_or(children.len())
                .min(children.len());
            let mut selected = 0;
            let mut best_score = f32::NEG_INFINITY;
            for (index, child) in children[..expanded_len].iter().enumerate() {
                let score = ucb_score_cached(
                    child.visits,
                    child.value_sum,
                    child.prior,
                    exploration_scale,
                    self.exploration,
                );
                // Prefer the later child on equal scores, matching max_by's
                // existing deterministic tie-break.
                if index == 0 || score >= best_score {
                    selected = index;
                    best_score = score;
                }
            }

            let child = &mut children[selected];
            let next = &child.position;
            let child_value = if config.value_cache {
                if let Some(&cached) = value_cache.get(&next.hash()) {
                    value_cache_hits += 1;
                    cached
                } else {
                    let computed = child
                        .terminal_value
                        .unwrap_or_else(|| -value.value(next).clamp(-1.0, 1.0));
                    value_cache.insert(next.hash(), computed);
                    computed
                }
            } else {
                child
                    .terminal_value
                    .unwrap_or_else(|| -value.value(next).clamp(-1.0, 1.0))
            };
            child.visits += 1;
            child.value_sum += child_value;
            completed += 1;
        }

        let best = children
            .iter()
            .enumerate()
            .max_by(|(left_index, left), (right_index, right)| {
                left.visits.cmp(&right.visits).then_with(|| {
                    left.value_sum
                        .total_cmp(&right.value_sum)
                        .then_with(|| right_index.cmp(left_index))
                })
            })
            .map(|(_, child)| child);
        let root_value = best
            .filter(|child| child.visits > 0)
            .map(|child| child.value_sum / child.visits as f32)
            .unwrap_or(0.0);

        MctsInfo {
            best_move: best.map(|child| child.mv),
            score: (root_value * 1_000.0) as i32,
            simulations: completed,
            root_children: children.len(),
            expanded_root_children: config
                .root_widening
                .map(|period| {
                    1 + (children.iter().map(|child| child.visits).sum::<u32>() / period.max(1))
                        as usize
                })
                .unwrap_or(children.len())
                .min(children.len()),
            value_cache_hits,
        }
    }

    /// Run independent root searches in parallel and select one result using
    /// deterministic score/move tie-breaking. This is root parallelism only:
    /// worker visit trees are intentionally not merged yet.
    pub fn search_parallel<P: MctsPolicy + Sync, V: MctsValue + Sync>(
        &self,
        board: &Board,
        config: MctsConfig,
        policy: &P,
        value: &V,
        workers: usize,
    ) -> MctsInfo {
        (0..workers.max(1))
            .into_par_iter()
            .map(|_| self.search(board, config, policy, value))
            .reduce_with(select_parallel_result)
            .expect("root parallelism always has at least one worker")
    }
}

fn select_parallel_result(left: MctsInfo, right: MctsInfo) -> MctsInfo {
    let left_key = (left.score, left.best_move.map(move_key));
    let right_key = (right.score, right.best_move.map(move_key));
    if right_key > left_key { right } else { left }
}

#[inline(always)]
fn ucb_score_cached(
    visits: u32,
    value_sum: f32,
    prior: f32,
    exploration_scale: f32,
    exploration: f32,
) -> f32 {
    if visits == 0 {
        return f32::INFINITY;
    }
    value_sum / visits as f32 + exploration * prior * exploration_scale / (visits as f32).sqrt()
}

#[inline(always)]
fn exploration_scale(total_visits: u32) -> f32 {
    (total_visits.max(1) as f32).ln().sqrt()
}

fn move_key(mv: Move) -> (u8, u8, bool, u8) {
    (
        mv.from.map_or(81, |sq| sq.index()),
        mv.to.index(),
        mv.promote,
        mv.piece_kind.index() as u8,
    )
}

fn sanitized_prior(prior: f32) -> f32 {
    if prior.is_finite() {
        prior.max(0.0)
    } else {
        0.0
    }
}

#[cfg(test)]
#[path = "mcts/unit.rs"]
mod tests;
