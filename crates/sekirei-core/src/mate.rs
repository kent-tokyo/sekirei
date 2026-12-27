//! Check-only mate solver (depth-first proof-number search).
//!
//! The attacker (side to move at the root) may only play checking moves;
//! the defender plays every legal reply. Proof and disproof numbers are
//! kept in a hash table and the most-proving child is expanded under
//! thresholds (Nagai's df-pn). Positions repeated on the current path count
//! as failed attacks, since perpetual check loses in shogi. The search is
//! bounded by a node limit and a ply limit and returns a proven first move.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
// These tables live only for one bounded mate search. Zobrist keys are already
// dispersed; HashMap still compares full keys when hash buckets collide.
#[derive(Default)]
struct MateHasher(u64);

impl Hasher for MateHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte))
                .rotate_left(27)
                .wrapping_mul(0x9e3779b185ebca87);
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0 ^ value)
            .rotate_left(27)
            .wrapping_mul(0x9e3779b185ebca87);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }
}

type MateMap<K, V> = HashMap<K, V, BuildHasherDefault<MateHasher>>;

use web_time::Instant;

use crate::board::Board;
use crate::color::Color;
use crate::movegen::{
    CheckSquares, MoveBuffer, discovered_check_candidates, generate_legal_moves, is_in_check,
    is_legal_move,
};
use crate::mv::Move;
use crate::piece::PieceKind;
use crate::sfen::PositionHistory;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const INF: u64 = 1 << 40;

/// Result of a bounded mate search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MateResult {
    /// First move of a proven forced mate, if one was found.
    pub mate_move: Option<Move>,
    /// Number of expanded nodes.
    pub nodes: u64,
}

/// Why a position cannot be treated as a mate-in-one problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MateInOneInvalidReason {
    /// The attacking side (the side to move) has no king.
    MissingAttackerKing,
    /// The defending side has no king.
    MissingDefenderKing,
    /// The attacking side has more than one king.
    MultipleAttackerKings,
    /// The defending side has more than one king.
    MultipleDefenderKings,
    /// The defending king is already in check in the initial position.
    DefenderAlreadyInCheck,
}

impl MateInOneInvalidReason {
    /// Stable machine-readable reason used by non-Rust adapters.
    pub const fn code(self) -> &'static str {
        match self {
            Self::MissingAttackerKing => "missing_attacker_king",
            Self::MissingDefenderKing => "missing_defender_king",
            Self::MultipleAttackerKings => "multiple_attacker_kings",
            Self::MultipleDefenderKings => "multiple_defender_kings",
            Self::DefenderAlreadyInCheck => "defender_already_in_check",
        }
    }
}

/// King-presence policy used when validating a mate-problem position.
///
/// Ordinary game positions should use [`Self::RequireBothKings`]. Tsume
/// diagrams conventionally omit the attacking king, so callers that are
/// explicitly handling those diagrams may select
/// [`Self::AllowMissingAttackerKing`]. Neither policy relaxes validation of
/// the defending king, duplicate kings, or an initially checked defender.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatePositionPolicy {
    /// Require exactly one king for both the attacker and defender.
    #[default]
    RequireBothKings,
    /// Permit the attacking king to be absent, while allowing at most one.
    AllowMissingAttackerKing,
}

impl MatePositionPolicy {
    /// Stable machine-readable value used by non-Rust adapters.
    pub const fn code(self) -> &'static str {
        match self {
            Self::RequireBothKings => "both_kings_required",
            Self::AllowMissingAttackerKing => "attacker_king_optional",
        }
    }
}

/// Rule used to count a proven mate's length.
///
/// Sekirei currently proves mate against every legal defending reply. This
/// can be longer than a Japanese tsume-shogi problem's published move count,
/// because that convention omits futile interpositions (muda-ai).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MateDistanceRule {
    /// Count every legal defending reply, including futile interpositions.
    AllLegalDefenderReplies,
}

impl MateDistanceRule {
    /// Stable machine-readable value used by non-Rust adapters.
    pub const fn code(self) -> &'static str {
        match self {
            Self::AllLegalDefenderReplies => "all_legal_defender_replies",
        }
    }
}

/// Complete mate-in-one analysis for a problem position.
///
/// The side to move is always the attacker. Unlike the search-oriented
/// [`crate::movegen::mate_in_one`], this result checks every legal attacking
/// move and every legal defending reply, so it also covers distant slider
/// checks and discovered checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MateInOneAnalysis {
    /// Side treated as the attacker.
    pub attacker: Color,
    /// Why the initial position is not a valid mate-in-one problem.
    pub invalid_reason: Option<MateInOneInvalidReason>,
    /// Every legal move that checkmates immediately.
    pub solutions: Vec<Move>,
}

/// Result category for a complete bounded tsume analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MateAnalysisOutcome {
    /// A forced mate was completely proven within the requested ply bound.
    Mate,
    /// The complete search proved that no forced mate exists within the bound.
    NoMate,
    /// The node budget expired before the requested bound was completely searched.
    Unknown,
}

impl MateAnalysisOutcome {
    /// Stable machine-readable value used by non-Rust adapters.
    pub const fn code(self) -> &'static str {
        match self {
            Self::Mate => "mate",
            Self::NoMate => "no_mate",
            Self::Unknown => "unknown",
        }
    }
}

/// Why a bounded tsume analysis stopped before completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MateAnalysisAbortReason {
    /// The configured node limit was reached.
    NodeLimit,
}

impl MateAnalysisAbortReason {
    /// Stable machine-readable value used by non-Rust adapters.
    pub const fn code(self) -> &'static str {
        match self {
            Self::NodeLimit => "node_limit",
        }
    }
}

/// Complete shortest-mate analysis under explicit ply and node limits.
///
/// The side to move is the attacker. The attacker may play only checking
/// moves, while the defender may choose any legal reply. `solutions` contains
/// every legal first move that forces mate in exactly `shortest_mate_ply`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MateAnalysis {
    /// Side treated as the attacker.
    pub attacker: Color,
    /// Why the initial position is not a valid tsume problem.
    pub invalid_reason: Option<MateInOneInvalidReason>,
    /// Complete result under the requested limits.
    pub outcome: MateAnalysisOutcome,
    /// Shortest proof distance against every legal defending reply, in plies.
    ///
    /// This is not a tsume-shogi convention distance with futile
    /// interpositions removed. Prefer [`Self::shortest_proof_ply`] in new UI.
    pub shortest_mate_ply: Option<u32>,
    /// Every first move that forces mate at the shortest proven length.
    pub solutions: Vec<Move>,
    /// Number of positions visited across all iterative-deepening passes.
    pub nodes: u64,
    /// Whether a resource limit stopped the analysis.
    pub aborted: bool,
    /// Resource limit that stopped the analysis, when `aborted` is true.
    pub abort_reason: Option<MateAnalysisAbortReason>,
}

impl MateAnalysis {
    /// Whether the initial position satisfies the problem-position contract.
    pub fn valid_position(&self) -> bool {
        self.invalid_reason.is_none()
    }

    /// Whether the completed shortest-depth search found exactly one first move.
    pub fn unique_solution(&self) -> bool {
        self.outcome == MateAnalysisOutcome::Mate && !self.aborted && self.solutions.len() == 1
    }

    /// Rule used by [`Self::shortest_proof_ply`] to count defending replies.
    pub const fn distance_rule(&self) -> MateDistanceRule {
        MateDistanceRule::AllLegalDefenderReplies
    }

    /// Shortest proven distance against every legal defending reply.
    ///
    /// This is an explicit alias for [`Self::shortest_mate_ply`]. It is not a
    /// tsume-shogi convention distance with futile interpositions removed.
    pub const fn shortest_proof_ply(&self) -> Option<u32> {
        self.shortest_mate_ply
    }
}

impl MateInOneAnalysis {
    /// Whether the initial position satisfies the problem-position contract.
    pub fn valid_position(&self) -> bool {
        self.invalid_reason.is_none()
    }

    /// Whether the defender was already in check before the attacking move.
    pub fn defender_already_in_check(&self) -> bool {
        self.invalid_reason == Some(MateInOneInvalidReason::DefenderAlreadyInCheck)
    }

    /// Whether exactly one mate-in-one solution exists.
    pub fn unique_solution(&self) -> bool {
        self.solutions.len() == 1
    }
}

/// Analyze a position as a complete mate-in-one problem.
///
/// The board's side to move is the attacker. Invalid problem positions return
/// an empty solution list with an [`MateInOneInvalidReason`] instead of
/// panicking.
pub fn analyze_mate_in_one(board: &Board) -> MateInOneAnalysis {
    analyze_mate_in_one_with_policy(board, MatePositionPolicy::RequireBothKings)
}

/// Analyze a complete mate-in-one problem under an explicit king policy.
///
/// Use [`MatePositionPolicy::AllowMissingAttackerKing`] only for tsume
/// diagrams that intentionally omit the attacking king. If that king exists,
/// ordinary self-check and countercheck legality remains enforced by legal
/// move generation.
pub fn analyze_mate_in_one_with_policy(
    board: &Board,
    position_policy: MatePositionPolicy,
) -> MateInOneAnalysis {
    let attacker = board.side_to_move;
    let defender = attacker.flip();
    let invalid_reason = validate_problem_position(board, position_policy);

    if invalid_reason.is_some() {
        return MateInOneAnalysis {
            attacker,
            invalid_reason,
            solutions: Vec::new(),
        };
    }

    let mut position = board.clone();
    let legal = generate_legal_moves(&mut position);
    let mut solutions = Vec::new();
    for mv in legal {
        let token = position.do_move_for_search(mv);
        let mates =
            is_in_check(&position, defender) && generate_legal_moves(&mut position).is_empty();
        position.undo_move_for_search(token);
        if mates {
            solutions.push(mv);
        }
    }
    solutions.sort_unstable_by_key(|mv| mv.raw());

    MateInOneAnalysis {
        attacker,
        invalid_reason: None,
        solutions,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proof {
    Mate,
    NoMate,
    Unknown,
}

struct CompleteMateSearch {
    attacker: Color,
    nodes: u64,
    node_limit: u64,
    deadline: Option<Instant>,
    aborted: bool,
    deadline_expired: bool,
    path: Vec<u64>,
}

impl CompleteMateSearch {
    fn visit(&mut self) -> bool {
        if self.nodes >= self.node_limit {
            self.aborted = true;
            return false;
        }
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.aborted = true;
            self.deadline_expired = true;
            return false;
        }
        self.nodes += 1;
        true
    }

    fn checking_moves(&mut self, board: &mut Board) -> Vec<Move> {
        let defender = self.attacker.flip();
        let legal = generate_legal_moves(board);
        let mut checks = Vec::new();
        for mv in legal {
            let token = board.do_move_for_search(mv);
            let gives_check = is_in_check(board, defender);
            board.undo_move_for_search(token);
            if gives_check {
                checks.push(mv);
            }
        }
        checks.sort_unstable_by_key(|mv| mv.raw());
        checks
    }

    fn repeated(&self, board: &Board) -> bool {
        self.path.contains(&board.hash())
    }

    fn with_child(
        &mut self,
        board: &mut Board,
        mv: Move,
        search: impl FnOnce(&mut Self, &mut Board) -> Proof,
    ) -> Proof {
        let token = board.do_move_for_search(mv);
        let proof = if self.repeated(board) {
            Proof::NoMate
        } else {
            self.path.push(board.hash());
            let proof = search(self, board);
            self.path.pop();
            proof
        };
        board.undo_move_for_search(token);
        proof
    }

    fn attacker(&mut self, board: &mut Board, plies_left: u32) -> Proof {
        if !self.visit() {
            return Proof::Unknown;
        }
        if plies_left == 0 {
            return Proof::NoMate;
        }
        for mv in self.checking_moves(board) {
            let proof = self.with_child(board, mv, |state, child| {
                state.defender(child, plies_left - 1)
            });
            match proof {
                Proof::Mate => return Proof::Mate,
                Proof::Unknown => return Proof::Unknown,
                Proof::NoMate => {}
            }
        }
        Proof::NoMate
    }

    fn defender(&mut self, board: &mut Board, plies_left: u32) -> Proof {
        if !self.visit() {
            return Proof::Unknown;
        }
        let mut replies = generate_legal_moves(board);
        replies.sort_unstable_by_key(|mv| mv.raw());
        if replies.is_empty() {
            return if is_in_check(board, board.side_to_move) {
                Proof::Mate
            } else {
                Proof::NoMate
            };
        }
        if plies_left == 0 {
            return Proof::NoMate;
        }
        for mv in replies {
            let proof = self.with_child(board, mv, |state, child| {
                state.attacker(child, plies_left - 1)
            });
            match proof {
                Proof::NoMate => return Proof::NoMate,
                Proof::Unknown => return Proof::Unknown,
                Proof::Mate => {}
            }
        }
        Proof::Mate
    }

    fn root_solutions(&mut self, board: &mut Board, plies: u32) -> Result<Vec<Move>, ()> {
        if !self.visit() {
            return Err(());
        }
        let mut solutions = Vec::new();
        for mv in self.checking_moves(board) {
            let proof = self.with_child(board, mv, |state, child| state.defender(child, plies - 1));
            match proof {
                Proof::Mate => solutions.push(mv),
                Proof::NoMate => {}
                Proof::Unknown => return Err(()),
            }
        }
        Ok(solutions)
    }
}

fn validate_problem_position(
    board: &Board,
    position_policy: MatePositionPolicy,
) -> Option<MateInOneInvalidReason> {
    let attacker = board.side_to_move;
    let defender = attacker.flip();
    let attacker_kings = board.pieces(attacker, PieceKind::Ou).popcount();
    let defender_kings = board.pieces(defender, PieceKind::Ou).popcount();
    if attacker_kings == 0 && position_policy == MatePositionPolicy::RequireBothKings {
        Some(MateInOneInvalidReason::MissingAttackerKing)
    } else if defender_kings == 0 {
        Some(MateInOneInvalidReason::MissingDefenderKing)
    } else if attacker_kings > 1 {
        Some(MateInOneInvalidReason::MultipleAttackerKings)
    } else if defender_kings > 1 {
        Some(MateInOneInvalidReason::MultipleDefenderKings)
    } else if is_in_check(board, defender) {
        Some(MateInOneInvalidReason::DefenderAlreadyInCheck)
    } else {
        None
    }
}

/// Analyze the shortest forced mate up to `max_ply`, under `node_limit`.
///
/// Odd depths are searched in increasing order. A completed result therefore
/// proves both the shortest all-legal-reply distance and the complete set of
/// first moves at that distance. Futile interpositions are not omitted. If the
/// node budget expires, the result is `Unknown`; partial solutions are
/// discarded so callers never mistake an incomplete set for a unique
/// solution. Repetition on the current line is treated as a failed attack,
/// matching shogi perpetual-check rules.
pub fn analyze_mate(board: &Board, max_ply: u32, node_limit: u64) -> MateAnalysis {
    analyze_mate_with_policy(
        board,
        max_ply,
        node_limit,
        MatePositionPolicy::RequireBothKings,
    )
}

/// Analyze the shortest forced mate under an explicit king policy.
///
/// The returned distance always follows
/// [`MateDistanceRule::AllLegalDefenderReplies`]. In particular, selecting
/// [`MatePositionPolicy::AllowMissingAttackerKing`] changes only validation of
/// a deliberately omitted attacking king; it does not remove futile
/// interpositions or otherwise change legal reply generation.
pub fn analyze_mate_with_policy(
    board: &Board,
    max_ply: u32,
    node_limit: u64,
    position_policy: MatePositionPolicy,
) -> MateAnalysis {
    analyze_mate_with_policy_until(board, max_ply, node_limit, position_policy, None).0
}

/// Complete mate analysis with a shared deadline for bounded diagnostics.
///
/// The deadline is checked at each visited position. Move generation within
/// one position is non-preemptive, so elapsed time may slightly exceed it.
pub(crate) fn analyze_mate_with_policy_until(
    board: &Board,
    max_ply: u32,
    node_limit: u64,
    position_policy: MatePositionPolicy,
    deadline: Option<Instant>,
) -> (MateAnalysis, bool) {
    let attacker = board.side_to_move;
    let invalid_reason = validate_problem_position(board, position_policy);
    if invalid_reason.is_some() {
        return (
            MateAnalysis {
                attacker,
                invalid_reason,
                outcome: MateAnalysisOutcome::Unknown,
                shortest_mate_ply: None,
                solutions: Vec::new(),
                nodes: 0,
                aborted: false,
                abort_reason: None,
            },
            false,
        );
    }

    let mut position = board.clone();
    let mut search = CompleteMateSearch {
        attacker,
        nodes: 0,
        node_limit,
        deadline,
        aborted: false,
        deadline_expired: false,
        path: vec![board.hash()],
    };

    for plies in (1..=max_ply).step_by(2) {
        match search.root_solutions(&mut position, plies) {
            Ok(mut solutions) if !solutions.is_empty() => {
                solutions.sort_unstable_by_key(|mv| mv.raw());
                return (
                    MateAnalysis {
                        attacker,
                        invalid_reason: None,
                        outcome: MateAnalysisOutcome::Mate,
                        shortest_mate_ply: Some(plies),
                        solutions,
                        nodes: search.nodes,
                        aborted: false,
                        abort_reason: None,
                    },
                    false,
                );
            }
            Ok(_) => {}
            Err(()) => {
                return (
                    MateAnalysis {
                        attacker,
                        invalid_reason: None,
                        outcome: MateAnalysisOutcome::Unknown,
                        shortest_mate_ply: None,
                        solutions: Vec::new(),
                        nodes: search.nodes,
                        aborted: true,
                        abort_reason: (!search.deadline_expired)
                            .then_some(MateAnalysisAbortReason::NodeLimit),
                    },
                    search.deadline_expired,
                );
            }
        }
    }

    (
        MateAnalysis {
            attacker,
            invalid_reason: None,
            outcome: MateAnalysisOutcome::NoMate,
            shortest_mate_ply: None,
            solutions: Vec::new(),
            nodes: search.nodes,
            aborted: false,
            abort_reason: None,
        },
        false,
    )
}

// Completed results may be shared only in their monotone depth direction.
// `path_dependent == false` means no repetition cutoff supported that result;
// this does not repair all history dependence of the existing exact table.
#[derive(Clone, Copy, Default)]
struct SolvedBounds {
    proof_min_remaining: Option<u32>,
    disproof_max_remaining: Option<u32>,
    conflicted: bool,
}

fn aggregate_path_dependency(
    attacker: bool,
    pn: u64,
    dn: u64,
    any_path_dependency: bool,
    independent_proof_child: bool,
    independent_disproof_child: bool,
) -> bool {
    if attacker && pn == 0 {
        !independent_proof_child
    } else if !attacker && dn == 0 {
        !independent_disproof_child
    } else {
        any_path_dependency
    }
}

#[derive(Default)]
struct PositionFacts {
    terminal: Option<(u64, u64)>,
    bounds: SolvedBounds,
}

/// A node's moves and the hash after each, in the same order.
type Expansion = (Vec<Move>, Vec<u64>);

/// df-pn re-enters a node many times; caching its expansion avoids
/// regenerating moves and child hashes. Bounded so memory stays near the
/// tables' own size; nodes beyond the bound are simply expanded again.
const EXPANSION_CACHE_LIMIT: usize = 1 << 20;

struct Solver {
    table: MateMap<(u64, u32), (u64, u64, bool)>,
    expansions: MateMap<u64, Rc<Expansion>>,
    /// df-pn+ starting proof numbers of unvisited defender nodes (their
    /// legal reply count), shared across depths. Only a search-order hint.
    seeds: MateMap<u64, u64>,
    /// Latest unfinished (pn, dn) of each position at any depth.
    progress: MateMap<u64, (u64, u64)>,
    facts: MateMap<u64, PositionFacts>,
    path: Vec<u64>,
    nodes: u64,
    node_limit: u64,
    max_ply: u32,
    deadline: Option<Instant>,
    aborted: bool,
    /// Cooperative cancellation shared with an owning controller.
    stop_flag: Option<Arc<AtomicBool>>,
    /// Set when an attacker node was cut by `max_ply`, so a root disproof
    /// only means "no mate within the bound".
    depth_cutoff: bool,
}

/// Search for a forced mate by the side to move within the given budgets.
/// `deadline`, when set, stops the search once passed.
pub fn solve_mate(
    board: &Board,
    node_limit: u64,
    max_ply: u32,
    deadline: Option<Instant>,
) -> MateResult {
    let mut solver = Solver {
        table: MateMap::default(),
        expansions: MateMap::default(),
        seeds: MateMap::default(),
        progress: MateMap::default(),
        facts: MateMap::default(),
        path: Vec::new(),
        nodes: 0,
        node_limit,
        max_ply,
        deadline,
        aborted: false,
        stop_flag: None,
        depth_cutoff: false,
    };
    let mut root = board.clone();
    solver.mid(&mut root, INF - 1, INF - 1, true, 0);
    let mut mate_move = None;
    if solver.lookup(root.hash(), 0).0 == 0 {
        for m in solver.children(&mut root, true) {
            let tok = root.do_move_without_eval(m);
            let proven = solver.lookup(root.hash(), 1).0 == 0;
            root.undo_move_without_eval(tok);
            if proven {
                mate_move = Some(m);
                break;
            }
        }
    }
    MateResult {
        mate_move,
        nodes: solver.nodes,
    }
}

/// Why a [`solve_mate_report`] search returned [`MateAnalysisOutcome::Unknown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MateSearchStop {
    /// The node budget was exhausted.
    NodeLimit,
    /// The absolute deadline passed.
    Deadline,
    /// The caller's stop flag was raised (for example USI `stop`).
    Stopped,
    /// The search finished, but only disproved mate within `max_ply`.
    /// A longer mate may still exist, so no-mate is not claimed.
    DepthLimit,
    /// The search proved mate, but no verified line could be extracted within
    /// the extraction or replay budget.
    LineUnverified,
}

impl MateSearchStop {
    /// Stable machine-readable value used by adapters and oracle reports.
    pub const fn code(self) -> &'static str {
        match self {
            Self::NodeLimit => "node_limit",
            Self::Deadline => "deadline",
            Self::Stopped => "stopped",
            Self::DepthLimit => "depth_limit",
            Self::LineUnverified => "line_unverified",
        }
    }
}

/// Limits for [`solve_mate_report`].
#[derive(Clone, Debug)]
pub struct MateSearchLimits {
    /// Maximum visited positions in the df-pn search.
    pub node_limit: u64,
    /// Maximum plies in any searched line.
    pub max_ply: u32,
    /// Optional absolute deadline, sampled every 64 visits.
    pub deadline: Option<Instant>,
    /// Optional cooperative stop flag, sampled every 64 visits.
    pub stop_flag: Option<Arc<AtomicBool>>,
    /// Maximum positions used to extract and replay the mating line.
    pub line_nodes: u64,
}

impl Default for MateSearchLimits {
    fn default() -> Self {
        Self {
            node_limit: 1_000_000,
            max_ply: 31,
            deadline: None,
            stop_flag: None,
            line_nodes: 1_000_000,
        }
    }
}

/// Three-valued result of a check-only mate search.
///
/// `Mate` carries a mating line whose full strategy was replayed against
/// every legal defense. `NoMate` is returned only when the search completed
/// without hitting any limit, including the ply limit. Everything else is
/// `Unknown` with the reason in `stop`, so a budget cut-off is never reported
/// as a proven absence of mate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MateSearchReport {
    /// Proven, disproven, or undecided under the limits.
    pub outcome: MateAnalysisOutcome,
    /// Why the result is `Unknown`; `None` for `Mate` and `NoMate`.
    pub stop: Option<MateSearchStop>,
    /// First move of the verified mating strategy.
    pub mate_move: Option<Move>,
    /// One verified mating line (attacker and defender moves), for USI
    /// `checkmate` output. The defender's replies are representative, not
    /// necessarily the longest resistance.
    pub line: Vec<Move>,
    /// Positions visited by the df-pn search.
    pub nodes: u64,
}

/// Three-valued, cancellable form of [`solve_mate`].
///
/// Unlike [`solve_mate`], which returns `mate_move: None` both when no mate
/// exists and when the budget ran out, this reports `Mate`, `NoMate` or
/// `Unknown` with the stop reason.
pub fn solve_mate_report(board: &Board, limits: MateSearchLimits) -> MateSearchReport {
    let mut solver = Solver {
        table: MateMap::default(),
        expansions: MateMap::default(),
        seeds: MateMap::default(),
        progress: MateMap::default(),
        facts: MateMap::default(),
        path: Vec::new(),
        nodes: 0,
        node_limit: limits.node_limit,
        max_ply: limits.max_ply,
        deadline: limits.deadline,
        aborted: false,
        stop_flag: limits.stop_flag.clone(),
        depth_cutoff: false,
    };
    let mut report = MateSearchReport {
        outcome: MateAnalysisOutcome::Unknown,
        stop: None,
        mate_move: None,
        line: Vec::new(),
        nodes: 0,
    };
    let mut root = board.clone();
    solver.mid(&mut root, INF - 1, INF - 1, true, 0);
    report.nodes = solver.nodes;
    if solver.aborted {
        report.stop = Some(if solver.nodes > solver.node_limit {
            MateSearchStop::NodeLimit
        } else if limits
            .stop_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            MateSearchStop::Stopped
        } else {
            MateSearchStop::Deadline
        });
        return report;
    }
    let (pn, dn) = solver.lookup(root.hash(), 0);
    if dn == 0 {
        if solver.depth_cutoff {
            report.stop = Some(MateSearchStop::DepthLimit);
        } else {
            report.outcome = MateAnalysisOutcome::NoMate;
        }
        return report;
    }
    if pn != 0 {
        // Neither proven nor disproven without an abort: should not happen,
        // but never turn it into a claim.
        report.stop = Some(MateSearchStop::NodeLimit);
        return report;
    }
    let mut extraction_nodes = 0;
    let tree = extract_proof_tree(
        &solver,
        &mut root,
        true,
        0,
        &mut vec![board.hash()],
        &mut extraction_nodes,
        ReplayLimits {
            nodes: limits.line_nodes,
            max_ply: limits.max_ply,
            interrupt: ProofInterrupt::default(),
        },
    );
    let verified = tree.ok().filter(|tree| {
        verify_mate_proof_tree(
            board,
            tree,
            limits.max_ply,
            limits.line_nodes,
            MatePositionPolicy::AllowMissingAttackerKing,
        )
        .verified
    });
    match verified {
        Some(tree) => {
            report.outcome = MateAnalysisOutcome::Mate;
            report.line = tree.representative_line();
            report.mate_move = report.line.first().copied();
        }
        None => report.stop = Some(MateSearchStop::LineUnverified),
    }
    report
}

impl Solver {
    fn lookup(&self, hash: u64, ply: u32) -> (u64, u64) {
        let (pn, dn, _) = self.lookup_with_dependency(hash, ply);
        (pn, dn)
    }

    fn lookup_with_dependency(&self, hash: u64, ply: u32) -> (u64, u64, bool) {
        let facts = self.facts.get(&hash);
        if let Some((pn, dn)) = facts.and_then(|entry| entry.terminal) {
            return (pn, dn, false);
        }
        let remaining = self.max_ply.saturating_sub(ply);
        let bounds = facts.map(|entry| &entry.bounds);
        let conflicted = bounds.is_some_and(|entry| entry.conflicted);
        if let Some(entry) = bounds.filter(|entry| !entry.conflicted) {
            if entry
                .proof_min_remaining
                .is_some_and(|min| remaining >= min)
            {
                return (0, INF, false);
            }
            if entry
                .disproof_max_remaining
                .is_some_and(|max| remaining <= max)
            {
                return (INF, 0, false);
            }
        }
        let (pn, dn, path_dependent) = self
            .table
            .get(&(hash, remaining))
            .copied()
            .or_else(|| self.progress.get(&hash).map(|&(pn, dn)| (pn, dn, false)))
            .unwrap_or_else(|| (self.seeds.get(&hash).copied().unwrap_or(1), 1, false));
        (pn, dn, path_dependent || conflicted)
    }

    fn save_result(&mut self, hash: u64, ply: u32, pn: u64, dn: u64, path_dependent: bool) {
        let remaining = self.max_ply.saturating_sub(ply);
        if pn != 0 && dn != 0 {
            // Unfinished numbers only order the search, so they are shared
            // across depths. Conclusions stay depth-keyed below.
            self.table.remove(&(hash, remaining));
            self.progress.insert(hash, (pn, dn));
            return;
        }
        self.table
            .insert((hash, remaining), (pn, dn, path_dependent));
        if path_dependent || self.aborted {
            return;
        }
        let entry = &mut self.facts.entry(hash).or_default().bounds;
        if entry.conflicted {
            return;
        }
        if pn == 0 {
            entry.proof_min_remaining = Some(
                entry
                    .proof_min_remaining
                    .map_or(remaining, |old| old.min(remaining)),
            );
        }
        if dn == 0 {
            entry.disproof_max_remaining = Some(
                entry
                    .disproof_max_remaining
                    .map_or(remaining, |old| old.max(remaining)),
            );
        }
        if let (Some(proof_min), Some(disproof_max)) =
            (entry.proof_min_remaining, entry.disproof_max_remaining)
        {
            // Overlap contradicts the claimed independent conclusions. Never
            // select one bound arbitrarily or generalize this hash upstream.
            // Exact-context behavior remains the legacy fallback, now tainted.
            entry.conflicted = proof_min <= disproof_max;
        }
    }

    /// Moves of this node and the hash after each. An attacker node also
    /// seeds its defender children (see [`Solver::seed_defender_child`]).
    fn expand(&mut self, board: &mut Board, attacker: bool, ply: u32) -> Rc<Expansion> {
        let moves = self.children(board, attacker);
        let child_hashes = moves
            .iter()
            .map(|&m| {
                let tok = board.do_move_without_eval(m);
                let h = board.hash();
                if attacker && ply < self.max_ply {
                    self.seed_defender_child(board, h);
                }
                board.undo_move_without_eval(tok);
                h
            })
            .collect();
        Rc::new((moves, child_hashes))
    }

    /// Give an unvisited defender child (the position after a check) its
    /// df-pn+ starting numbers: a reply-less position is a terminal mate,
    /// and otherwise the proof number starts at the number of legal replies.
    /// Only the terminal case is a conclusion; the count is a search order
    /// hint that the child's own expansion overwrites.
    fn seed_defender_child(&mut self, board: &mut Board, hash: u64) {
        if self.facts.contains_key(&hash) || self.seeds.contains_key(&hash) {
            return;
        }
        let replies = MoveBuffer::legal(board).as_slice().len() as u64;
        if replies == 0 {
            self.facts.entry(hash).or_default().terminal = Some((0, INF));
        } else {
            self.seeds.insert(hash, replies);
        }
    }

    /// Attacker: checking moves only. Defender: every legal reply.
    fn children(&self, board: &mut Board, attacker: bool) -> Vec<Move> {
        if !attacker {
            return MoveBuffer::legal(board).as_slice().to_vec();
        }
        legal_checks(board)
    }

    fn mid(&mut self, board: &mut Board, th_pn: u64, th_dn: u64, attacker: bool, ply: u32) {
        let hash = board.hash();
        self.nodes += 1;
        if self.nodes > self.node_limit
            || (self.nodes.is_multiple_of(64)
                && (self.deadline.is_some_and(|d| Instant::now() >= d)
                    || self
                        .stop_flag
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed))))
        {
            self.aborted = true;
        }
        if self.aborted {
            return;
        }
        let expansion = match self.expansions.get(&hash) {
            Some(expansion) => Rc::clone(expansion),
            None => {
                let expansion = self.expand(board, attacker, ply);
                if self.expansions.len() < EXPANSION_CACHE_LIMIT {
                    self.expansions.insert(hash, Rc::clone(&expansion));
                }
                expansion
            }
        };
        let (moves, child_hashes) = (&expansion.0, &expansion.1);
        if moves.is_empty() {
            // No checks: the attack fails. No replies to a check: mate.
            let value = if attacker { (INF, 0) } else { (0, INF) };
            self.facts.entry(hash).or_default().terminal = Some(value);
            return;
        }
        if attacker && ply >= self.max_ply {
            self.depth_cutoff = true;
            self.save_result(hash, ply, INF, 0, false);
            return;
        }
        // At a defender node, interpositions dropped on the same square are
        // usually refuted the same way, so their proof numbers count once
        // (the group maximum) instead of adding up. This only orders the
        // search: the node is still proven only when every reply is.
        let (groups, group_count) = if attacker {
            (Vec::new(), 0)
        } else {
            interposition_groups(moves)
        };
        let mut group_max = vec![0u64; group_count];
        self.path.push(hash);
        loop {
            let mut best = 0;
            let mut min = INF;
            let mut second = INF;
            let mut sum = 0u64;
            group_max.fill(0);
            let mut any_path_dependency = false;
            let mut independent_proof_child = false;
            let mut independent_disproof_child = false;
            for (i, &child) in child_hashes.iter().enumerate() {
                // A repetition on the path is a failed attack either way.
                let (cp, cd, path_dependent) = if self.path.contains(&child) {
                    (INF, 0, true)
                } else {
                    self.lookup_with_dependency(child, ply + 1)
                };
                any_path_dependency |= path_dependent;
                independent_proof_child |= cp == 0 && !path_dependent;
                independent_disproof_child |= cd == 0 && !path_dependent;
                let (selected, summed) = if attacker { (cp, cd) } else { (cd, cp) };
                if selected < min {
                    second = min;
                    min = selected;
                    best = i;
                } else if selected < second {
                    second = selected;
                }
                if attacker {
                    sum = (sum + summed).min(INF);
                } else {
                    let slot = &mut group_max[groups[i]];
                    *slot = (*slot).max(summed);
                }
            }
            if !attacker {
                sum = group_max.iter().fold(0u64, |acc, &v| (acc + v).min(INF));
            }
            let (pn, dn) = if attacker { (min, sum) } else { (sum, min) };
            if pn >= th_pn || dn >= th_dn || self.aborted {
                let path_dependent = aggregate_path_dependency(
                    attacker,
                    pn,
                    dn,
                    any_path_dependency,
                    independent_proof_child,
                    independent_disproof_child,
                );
                self.save_result(hash, ply, pn, dn, path_dependent);
                break;
            }
            let (_, cd) = self.lookup(child_hashes[best], ply + 1);
            let (child_pn, child_dn) = if attacker {
                (
                    th_pn.min(second.saturating_add(second / 4).saturating_add(1)),
                    th_dn - dn + cd,
                )
            } else {
                // The node's proof number only moves once the chosen reply
                // passes its group's maximum.
                (
                    th_pn - pn + group_max[groups[best]],
                    th_dn.min(second.saturating_add(second / 4).saturating_add(1)),
                )
            };
            let tok = board.do_move_without_eval(moves[best]);
            self.mid(board, child_pn, child_dn, !attacker, ply + 1);
            board.undo_move_without_eval(tok);
        }
        self.path.pop();
    }
}

/// Every legal move of the side to move that gives check, direct or
/// discovered. Only check candidates are generated (drops on checking squares,
/// any move that lands on a checking square or uncovers a slider), and each
/// candidate is then confirmed legal, so the result equals the legal moves
/// filtered by "gives check".
fn legal_checks(board: &mut Board) -> Vec<Move> {
    let discoverers = discovered_check_candidates(board);
    let check_squares = CheckSquares::new(board);
    let pseudo = MoveBuffer::pseudo_with_drop_mask(board, check_squares.drop_squares());
    let mut checks = Vec::new();
    for &m in pseudo.as_slice() {
        let direct = check_squares.gives_direct_check(m);
        let discovering = m.from.is_some_and(|from| discoverers.contains(from));
        if !direct && !discovering {
            continue;
        }
        if !is_legal_move(board, m) {
            continue;
        }
        if direct {
            checks.push(m);
            continue;
        }
        let tok = board.do_move_without_eval(m);
        let check = is_in_check(board, board.side_to_move);
        board.undo_move_without_eval(tok);
        if check {
            checks.push(m);
        }
    }
    checks
}

/// Group index per defender reply: drops on the same square share a group,
/// every other reply has its own. Returns the indices and the group count.
fn interposition_groups(moves: &[Move]) -> (Vec<usize>, usize) {
    let mut drop_group = [usize::MAX; 81];
    let mut count = 0;
    let groups = moves
        .iter()
        .map(|m| {
            if m.from.is_none() {
                let slot = &mut drop_group[m.to.index() as usize];
                if *slot == usize::MAX {
                    *slot = count;
                    count += 1;
                }
                *slot
            } else {
                count += 1;
                count - 1
            }
        })
        .collect();
    (groups, count)
}

/// A check-only mating strategy: one checking move at each attacker node and
/// every legal answer at each defender node. Empty defender replies are a
/// checked terminal mate, including otherwise futile interpositions upstream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MateProofTree {
    /// The attacker chooses one legal check.
    Attack {
        /// Legal checking move chosen by the attacker.
        mv: Move,
        /// Defender node after the check.
        next: Box<MateProofTree>,
    },
    /// The defender may choose any of these legal replies.
    Defense {
        /// All legal replies and their checked continuations.
        replies: Vec<(Move, MateProofTree)>,
    },
}

impl MateProofTree {
    /// One legal representative line, choosing the first defender reply.
    pub fn representative_line(&self) -> Vec<Move> {
        match self {
            Self::Attack { mv, next } => {
                let mut line = vec![*mv];
                line.extend(next.representative_line());
                line
            }
            Self::Defense { replies } => replies.first().map_or_else(Vec::new, |(mv, next)| {
                let mut line = vec![*mv];
                line.extend(next.representative_line());
                line
            }),
        }
    }

    /// Longest proven branch in plies. This does not prove shortest mate.
    pub fn longest_line_ply(&self) -> u32 {
        match self {
            Self::Attack { next, .. } => 1 + next.longest_line_ply(),
            Self::Defense { replies } => replies
                .iter()
                .map(|(_, next)| 1 + next.longest_line_ply())
                .max()
                .unwrap_or(0),
        }
    }
}

/// Why a bounded existence proof did not finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MateProofStop {
    /// The search node budget was exhausted.
    SearchNodes,
    /// The search deadline was reached.
    SearchDeadline,
    /// The search ended without a verified mate; no-mate is not claimed.
    SearchNoProof,
    /// The proof-table extraction node budget was exhausted.
    ExtractionNodes,
    /// The proof table did not contain a complete bounded strategy.
    ExtractionIncomplete,
    /// The independent replay node budget was exhausted.
    VerificationNodes,
    /// Legal replay rejected the extracted tree.
    VerificationFailed,
}

/// Separate limits for fast search, proof-table extraction, and legal replay.
#[derive(Clone, Copy, Debug)]
pub struct MateProofLimits {
    /// Maximum visited positions in the fast df-pn search.
    pub search_nodes: u64,
    /// Maximum plies in any proved line.
    pub max_ply: u32,
    /// Optional absolute deadline for search, extraction and replay.
    pub deadline: Option<Instant>,
    /// Maximum positions examined while extracting the candidate tree.
    pub extraction_nodes: u64,
    /// Maximum positions checked while independently replaying the tree.
    pub verification_nodes: u64,
}

/// A bounded existence proof. A present tree has been replayed across every
/// legal defense; absence never means a proven no-mate result.
#[derive(Clone, Debug)]
pub struct MateExistenceProof {
    /// Invalid problem position, if any.
    pub invalid_reason: Option<MateInOneInvalidReason>,
    /// Why no verified proof was returned.
    pub stop_reason: Option<MateProofStop>,
    /// Verified tree, present only after complete extraction and replay.
    pub tree: Option<MateProofTree>,
    /// Actual search positions visited.
    pub search_nodes: u64,
    /// Actual extraction positions visited.
    pub extraction_nodes: u64,
    /// Actual verification positions visited.
    pub verification_nodes: u64,
    /// The limits supplied by the caller.
    pub limits: MateProofLimits,
}

/// Result of replaying a proof tree against freshly generated legal moves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MateProofVerification {
    /// Whether every branch reached a checked no-reply leaf.
    pub verified: bool,
    /// Invalid initial position, if any.
    pub invalid_reason: Option<MateInOneInvalidReason>,
    /// Replay positions visited; never exceeds the supplied node limit.
    pub nodes: u64,
    /// Why replay did not verify the tree.
    pub stop_reason: Option<MateProofStop>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TreeWorkStop {
    Limit,
    Invalid,
    Interrupted,
}

#[derive(Clone, Copy, Default)]
struct ProofInterrupt<'a> {
    deadline: Option<Instant>,
    stop: Option<&'a AtomicBool>,
}

impl ProofInterrupt<'_> {
    fn reason(self) -> Option<MateProofStop> {
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            Some(MateProofStop::SearchDeadline)
        } else if self.stop.is_some_and(|stop| stop.load(Ordering::Relaxed)) {
            Some(MateProofStop::SearchNoProof)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct ReplayLimits<'a> {
    nodes: u64,
    max_ply: u32,
    interrupt: ProofInterrupt<'a>,
}

/// Find a bounded mating strategy for a position in an actual game.
///
/// A line that reaches a fourth occurrence in the supplied history is not
/// usable as a mate proof, regardless of which side would be blamed for a
/// continuous check. The search still conservatively rejects cycles within
/// its new proof path. Unknown history before the first supplied position is
/// outside the scope of the result.
pub fn prove_mate_existence_with_history(
    board: &Board,
    history: &PositionHistory,
    limits: MateProofLimits,
) -> MateExistenceProof {
    prove_game_mate(board, history, limits, None)
}

pub(crate) fn prove_game_mate(
    board: &Board,
    history: &PositionHistory,
    limits: MateProofLimits,
    stop: Option<Arc<AtomicBool>>,
) -> MateExistenceProof {
    let policy = MatePositionPolicy::RequireBothKings;
    if history.entries().last().map(|entry| entry.hash) != Some(board.hash())
        || history.outcome_at_current_position().is_some()
    {
        let mut result = unfinished_proof(board, limits, policy);
        result.stop_reason = Some(MateProofStop::VerificationFailed);
        return result;
    }

    // A new branch can visit any given hash at most once: a second visit
    // would be rejected as a cycle. Only hashes already seen three times
    // can therefore end the game on their first visit in a proof branch.
    // The third visit to the root itself is legal. The path already starts
    // at that root and handles any return to it as a cycle.
    let mut counts = MateMap::<u64, u8>::default();
    let mut blocked = Vec::new();
    for entry in history.entries() {
        if entry.hash != board.hash() {
            let count = counts.entry(entry.hash).or_default();
            if *count < 3 {
                *count += 1;
                if *count == 3 {
                    blocked.push(entry.hash);
                }
            }
        }
    }
    prove_mate_on_path(board, limits, policy, &blocked, stop)
}

/// Find and independently verify one bounded check-only mating strategy.
///
/// The fast solver's table only nominates a candidate. A separate replay
/// checks legal attacks, every legal defense, checkmate leaves, path
/// repetition, the ply limit, and board restoration. No shortest-distance or
/// no-mate assertion is made. The [`solve_mate`] signature and result shape
/// remain unchanged; both entry points use the same internal search machinery.
pub fn prove_mate_existence(
    board: &Board,
    limits: MateProofLimits,
    position_policy: MatePositionPolicy,
) -> MateExistenceProof {
    prove_mate_on_path(board, limits, position_policy, &[], None)
}

fn unfinished_proof(
    board: &Board,
    limits: MateProofLimits,
    position_policy: MatePositionPolicy,
) -> MateExistenceProof {
    MateExistenceProof {
        invalid_reason: validate_problem_position(board, position_policy),
        stop_reason: None,
        tree: None,
        search_nodes: 0,
        extraction_nodes: 0,
        verification_nodes: 0,
        limits,
    }
}

fn prove_mate_on_path(
    board: &Board,
    limits: MateProofLimits,
    position_policy: MatePositionPolicy,
    blocked: &[u64],
    stop: Option<Arc<AtomicBool>>,
) -> MateExistenceProof {
    let interrupt = ProofInterrupt {
        deadline: limits.deadline,
        stop: stop.as_deref(),
    };
    let mut result = unfinished_proof(board, limits, position_policy);
    if result.invalid_reason.is_some() {
        return result;
    }
    if limits.search_nodes == 0 {
        result.stop_reason = Some(MateProofStop::SearchNodes);
        return result;
    }
    if let Some(reason) = interrupt.reason() {
        result.stop_reason = Some(reason);
        return result;
    }
    let mut solver = Solver {
        table: MateMap::default(),
        expansions: MateMap::default(),
        seeds: MateMap::default(),
        progress: MateMap::default(),
        facts: MateMap::default(),
        path: blocked.to_vec(),
        nodes: 0,
        // Legacy Solver counts the rejected visit. Reserve that one visit so
        // this new API never reports more than the caller's search budget.
        node_limit: limits.search_nodes - 1,
        max_ply: limits.max_ply,
        deadline: limits.deadline,
        aborted: false,
        stop_flag: stop.clone(),
        depth_cutoff: false,
    };
    let mut position = board.clone();
    solver.mid(&mut position, INF - 1, INF - 1, true, 0);
    result.search_nodes = solver.nodes;
    if solver.aborted {
        result.stop_reason = Some(if solver.nodes > solver.node_limit {
            MateProofStop::SearchNodes
        } else {
            interrupt.reason().unwrap_or(MateProofStop::SearchNoProof)
        });
        return result;
    }
    // The solver samples the deadline only every 64 visits.
    if let Some(reason) = interrupt.reason() {
        result.stop_reason = Some(reason);
        return result;
    }
    if solver.lookup(position.hash(), 0).0 != 0 {
        result.stop_reason = Some(MateProofStop::SearchNoProof);
        return result;
    }
    let mut path = blocked.to_vec();
    path.push(board.hash());
    let candidate = extract_proof_tree(
        &solver,
        &mut position,
        true,
        0,
        &mut path,
        &mut result.extraction_nodes,
        ReplayLimits {
            nodes: limits.extraction_nodes,
            max_ply: limits.max_ply,
            interrupt,
        },
    );
    let tree = match candidate {
        Ok(tree) => tree,
        Err(TreeWorkStop::Limit) => {
            result.stop_reason = Some(MateProofStop::ExtractionNodes);
            return result;
        }
        Err(TreeWorkStop::Invalid) => {
            result.stop_reason = Some(MateProofStop::ExtractionIncomplete);
            return result;
        }
        Err(TreeWorkStop::Interrupted) => {
            result.stop_reason = interrupt.reason().or(Some(MateProofStop::SearchNoProof));
            return result;
        }
    };
    let verification = verify_mate_proof_tree_with_limits(
        board,
        &tree,
        position_policy,
        &mut path,
        ReplayLimits {
            nodes: limits.verification_nodes,
            max_ply: limits.max_ply,
            interrupt,
        },
    );
    result.verification_nodes = verification.nodes;
    if verification.verified {
        result.tree = Some(tree);
    } else {
        result.stop_reason = verification.stop_reason;
    }
    result
}

/// Replay a claimed strategy with a separate node limit. The verifier
/// regenerates legal moves and does not consult the fast solver's proof table.
pub fn verify_mate_proof_tree(
    board: &Board,
    tree: &MateProofTree,
    max_ply: u32,
    node_limit: u64,
    position_policy: MatePositionPolicy,
) -> MateProofVerification {
    verify_mate_proof_tree_on_path(
        board,
        tree,
        max_ply,
        node_limit,
        position_policy,
        &mut vec![board.hash()],
    )
}

fn verify_mate_proof_tree_on_path(
    board: &Board,
    tree: &MateProofTree,
    max_ply: u32,
    node_limit: u64,
    position_policy: MatePositionPolicy,
    path: &mut Vec<u64>,
) -> MateProofVerification {
    verify_mate_proof_tree_with_limits(
        board,
        tree,
        position_policy,
        path,
        ReplayLimits {
            nodes: node_limit,
            max_ply,
            interrupt: ProofInterrupt::default(),
        },
    )
}

fn verify_mate_proof_tree_with_limits(
    board: &Board,
    tree: &MateProofTree,
    position_policy: MatePositionPolicy,
    path: &mut Vec<u64>,
    limits: ReplayLimits<'_>,
) -> MateProofVerification {
    let invalid_reason = validate_problem_position(board, position_policy);
    if invalid_reason.is_some() {
        return MateProofVerification {
            verified: false,
            invalid_reason,
            nodes: 0,
            stop_reason: None,
        };
    }
    let mut position = board.clone();
    let mut nodes = 0;
    let checked = verify_proof_tree(tree, &mut position, true, 0, path, &mut nodes, limits);
    let stop_reason = match checked {
        Ok(()) => limits.interrupt.reason(),
        Err(TreeWorkStop::Limit) => Some(MateProofStop::VerificationNodes),
        Err(TreeWorkStop::Invalid) => Some(MateProofStop::VerificationFailed),
        Err(TreeWorkStop::Interrupted) => limits
            .interrupt
            .reason()
            .or(Some(MateProofStop::SearchNoProof)),
    };
    let verified = stop_reason.is_none();
    MateProofVerification {
        verified,
        invalid_reason: None,
        nodes,
        stop_reason,
    }
}

fn with_proof_child<T>(
    board: &mut Board,
    mv: Move,
    path: &mut Vec<u64>,
    step: impl FnOnce(&mut Board, &mut Vec<u64>) -> Result<T, TreeWorkStop>,
) -> Result<T, TreeWorkStop> {
    let token = board.do_move_without_eval(mv);
    let hash = board.hash();
    let outcome = if path.contains(&hash) {
        Err(TreeWorkStop::Invalid)
    } else {
        path.push(hash);
        let outcome = step(board, path);
        path.pop();
        outcome
    };
    board.undo_move_without_eval(token);
    outcome
}

fn extract_proof_tree(
    solver: &Solver,
    board: &mut Board,
    attacker: bool,
    ply: u32,
    path: &mut Vec<u64>,
    nodes: &mut u64,
    limits: ReplayLimits<'_>,
) -> Result<MateProofTree, TreeWorkStop> {
    if limits.interrupt.reason().is_some() {
        return Err(TreeWorkStop::Interrupted);
    }
    if *nodes >= limits.nodes {
        return Err(TreeWorkStop::Limit);
    }
    *nodes += 1;
    if ply > solver.max_ply || solver.lookup(board.hash(), ply).0 != 0 {
        return Err(TreeWorkStop::Invalid);
    }
    if attacker {
        if ply >= solver.max_ply {
            return Err(TreeWorkStop::Invalid);
        }
        // A cached expansion already has each legal check's child hash.
        // Skip unproven checks before making them and entering the recursion.
        let generated;
        let (moves, child_hashes) = if let Some(expansion) = solver.expansions.get(&board.hash()) {
            (expansion.0.as_slice(), Some(expansion.1.as_slice()))
        } else {
            generated = solver.children(board, true);
            (generated.as_slice(), None)
        };
        for (index, &mv) in moves.iter().enumerate() {
            if child_hashes.is_some_and(|hashes| solver.lookup(hashes[index], ply + 1).0 != 0) {
                continue;
            }
            let outcome = with_proof_child(board, mv, path, |board, path| {
                extract_proof_tree(solver, board, false, ply + 1, path, nodes, limits)
            });
            match outcome {
                Ok(next) => {
                    return Ok(MateProofTree::Attack {
                        mv,
                        next: Box::new(next),
                    });
                }
                Err(TreeWorkStop::Limit) => return Err(TreeWorkStop::Limit),
                Err(TreeWorkStop::Invalid) => {}
                Err(TreeWorkStop::Interrupted) => return Err(TreeWorkStop::Interrupted),
            }
        }
        Err(TreeWorkStop::Invalid)
    } else {
        let mut legal = generate_legal_moves(board);
        legal.sort_unstable_by_key(|mv| mv.raw());
        if legal.is_empty() {
            return is_in_check(board, board.side_to_move)
                .then_some(MateProofTree::Defense {
                    replies: Vec::new(),
                })
                .ok_or(TreeWorkStop::Invalid);
        }
        if ply >= solver.max_ply {
            return Err(TreeWorkStop::Invalid);
        }
        let mut replies = Vec::with_capacity(legal.len());
        for mv in legal {
            let next = with_proof_child(board, mv, path, |board, path| {
                extract_proof_tree(solver, board, true, ply + 1, path, nodes, limits)
            })?;
            replies.push((mv, next));
        }
        Ok(MateProofTree::Defense { replies })
    }
}

fn verify_proof_tree(
    tree: &MateProofTree,
    board: &mut Board,
    attacker: bool,
    ply: u32,
    path: &mut Vec<u64>,
    nodes: &mut u64,
    limits: ReplayLimits<'_>,
) -> Result<(), TreeWorkStop> {
    if limits.interrupt.reason().is_some() {
        return Err(TreeWorkStop::Interrupted);
    }
    if *nodes >= limits.nodes {
        return Err(TreeWorkStop::Limit);
    }
    *nodes += 1;
    if ply > limits.max_ply {
        return Err(TreeWorkStop::Invalid);
    }
    match (attacker, tree) {
        (true, MateProofTree::Attack { mv, next }) => {
            if ply >= limits.max_ply || !generate_legal_moves(board).contains(mv) {
                return Err(TreeWorkStop::Invalid);
            }
            with_proof_child(board, *mv, path, |board, path| {
                if !is_in_check(board, board.side_to_move) {
                    return Err(TreeWorkStop::Invalid);
                }
                verify_proof_tree(next, board, false, ply + 1, path, nodes, limits)
            })
        }
        (false, MateProofTree::Defense { replies }) => {
            let mut legal = generate_legal_moves(board);
            legal.sort_unstable_by_key(|mv| mv.raw());
            if legal.len() != replies.len()
                || !legal
                    .iter()
                    .zip(replies)
                    .all(|(expected, (actual, _))| expected == actual)
            {
                return Err(TreeWorkStop::Invalid);
            }
            if legal.is_empty() {
                return is_in_check(board, board.side_to_move)
                    .then_some(())
                    .ok_or(TreeWorkStop::Invalid);
            }
            if ply >= limits.max_ply {
                return Err(TreeWorkStop::Invalid);
            }
            for (mv, next) in replies {
                with_proof_child(board, *mv, path, |board, path| {
                    verify_proof_tree(next, board, true, ply + 1, path, nodes, limits)
                })?;
            }
            Ok(())
        }
        _ => Err(TreeWorkStop::Invalid),
    }
}

#[cfg(test)]
#[path = "mate/unit.rs"]
mod tests;
