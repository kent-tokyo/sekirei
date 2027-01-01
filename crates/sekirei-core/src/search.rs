//! Parallel Alpha-Beta search — Young Brothers Wait (YBW) variant.
//!
//! Algorithm:
//!   1. Search the first (highest-priority) child sequentially to establish alpha.
//!   2. Remaining siblings ("young brothers") are searched in parallel via rayon,
//!      each with a null window [-alpha-1, -alpha] (PVS probe).
//!   3. Any sibling that fails high gets a sequential re-search with the full window.
//!   4. A shared AtomicBool aborts all sibling tasks the moment a beta cutoff is found.
//!
//! Parallelism is only activated at depth >= MIN_SPLIT_DEPTH to avoid spawning
//! threads for trivial leaf subtrees where overhead would dominate.
//!
//! Additional techniques:
//!   - Killer Move Heuristic (2 killers per ply)
//!   - History Heuristic (indexed by color × piece_kind × to_square)
//!   - Late Move Reduction (LMR)
//!   - Null Move Pruning (NMP, R=3)
//!   - Reverse Futility Pruning (RFP) at depth ≤ 3
//!   - Futility Pruning at depth 1
//!   - Late Move Pruning (LMP) at depth ≤ 2
//!   - Check Extension (+1 depth when a move gives check)
//!   - Aspiration Window (iterative deepening)
//!   - Delta Pruning in Quiescence Search

use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;
use web_time::Instant;

use crate::board::Board;
pub use crate::budget::{AbortDeadline, DeferredSoftLimit};
use crate::budget::{Budget, active_soft_limit, soft_limit_expired};
use crate::color::Color;
use crate::eval::{PIECE_VALUE, evaluate, evaluation_cache_key};
use crate::movegen::{MoveBuffer, is_in_check, mate_in_one};
#[cfg(test)]
use crate::movegen::{discovered_check_candidates, generate_legal_captures, generate_legal_moves};
use crate::mv::{Move, MoveToken};
use crate::nnue::weights_active;
use crate::piece::PieceKind;
use crate::sfen::{PositionHistory, PositionHistoryEntry, RepetitionOutcome};
use crate::speculative::{SpecGroup, SpecState};
#[cfg(test)]
use crate::square::Square;
use crate::tt::{Bound, Tt, TtEntry};

/// Score for the fastest forced mate; actual mate scores are offset by ply distance to mate.
pub const MATE_SCORE: i32 = 900_000;
/// Lower search score bound (effectively -infinity).
pub const NEG_INF: i32 = -1_000_000;
/// Upper search score bound (effectively +infinity).
pub const POS_INF: i32 = 1_000_000;

/// Minimum remaining depth to activate parallel young-brother search.
const MIN_SPLIT_DEPTH: u32 = 3;

/// Stack budget for workers that execute recursive alpha-beta searches.
///
/// A legal depth-50 search can combine alpha-beta, extensions, and
/// quiescence frames. The platform default can overflow before a `stop`
/// request is observed, so every dedicated speculative pool uses this budget.
pub const RECURSIVE_SEARCH_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Run a recursive-search regression with the production stack contract.
#[cfg(test)]
pub(crate) fn on_search_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .name("sekirei-search-regression".to_owned())
        .stack_size(RECURSIVE_SEARCH_STACK_BYTES)
        .spawn(test)
        .expect("spawn search regression")
        .join()
        .expect("search regression panicked");
}

mod aspiration;
mod child_search;
mod eval_samples;
#[cfg(feature = "tune")]
mod probcut_study;
#[cfg(feature = "tune")]
mod prune_study;
#[cfg(feature = "tune")]
mod quiet_study;
#[cfg(feature = "tune")]
mod rfp_study;
#[cfg(feature = "tune")]
mod root_study;
#[cfg(feature = "tune")]
mod v2_research;
pub use eval_samples::{
    MAX_QUIESCENCE_EVAL_SAMPLES, MAX_ROOT_CHILD_EVAL_SAMPLES, QuiescenceEvalSample,
    RootChildEvalSample,
};
#[cfg(feature = "tune")]
pub use probcut_study::{ProbCutOutcome, ProbCutSample};
#[cfg(feature = "tune")]
pub use prune_study::{PruneCut, PruneKind, PruneSample, PruneSamples};
#[cfg(feature = "tune")]
pub use quiet_study::QuietSample;
#[cfg(feature = "tune")]
pub use rfp_study::{RfpCut, RfpSample, RfpSamples};
#[cfg(feature = "tune")]
pub use root_study::{RootOrderStudy, SoftStopStudy, set_root_order_study, set_soft_stop_study};
#[cfg(feature = "tune")]
pub use v2_research::{RootPass, V2ResearchSnapshot};
mod helper_retirement;
mod heuristics;
mod late_move;
mod move_order;
mod node;
mod node_moves;
pub mod outcome;
pub mod params;
mod path;
mod pruning;
mod root_hint_retry;
mod root_safety;
mod root_split;
pub mod rules;
mod singular;
mod static_pruning;
mod tt_probe;
mod v2;
pub use aspiration::AspirationSnapshot;
use child_search::pvs_child;
pub(crate) use helper_retirement::{HelperRetirement, RetirementEndpoint};
use heuristics::{
    CorrKeys, CountermoveTable, HistoryTable, KillerTable, history_bonus, history_malus,
    pack_killer, unpack_killer,
};
use late_move::{
    LateMoveNode, LmrContext, check_reduction_cap, lmr_adjust, lmr_base_reduction, lmr_reduce,
    promotion_counts_as_quiet,
};
#[cfg(test)]
use move_order::sort_by_cached_i32_key_small;
use move_order::{
    QSEARCH_TT_ORDER_OFFSET, order_moves_in_place, qsearch_order_key, sort_moves_by_cached_key,
};
use node::NodeKey;
use node_moves::{MoveListContext, MovePreparation, NodeMoveList};
use params as p;
use path::{
    ContMoves, current_move_at, cut_at, doubles_at, restore_stack_path, set_current_move, set_cut,
    set_doubles, stack_path,
};
use pruning::{nmp_eval_allows, null_move_pruning, probcut};
use root_safety::{RootMateSafetyCache, RootSafety, root_mate_safety_filter};
#[cfg(test)]
use root_safety::{may_give_check, safe_root_moves};
pub use root_split::{
    CooperativeRootHelperLmrStats, CooperativeRootLatencyStats, CooperativeRootOutcomeStats,
    CooperativeRootPrestartCapStats, CooperativeRootPrestartDiagnostics,
    CooperativeRootPrestartStats, CooperativeRootStats, CooperativeRootWaitStats,
};
use singular::{SingularContext, SingularOutcome};
use static_pruning::{prepare_node_evaluation, razoring_score, reverse_futility_score};
use tt_probe::TtProbe;
pub use v2::NmpSnapshot;

// ============================================================
// Public API
// ============================================================

/// Iterative-deepening search parameters.
#[derive(Clone, Copy, Debug)]
pub struct SearchConfig {
    /// Maximum depth to search via iterative deepening.
    pub max_depth: u32,
    /// Hard time budget; the search aborts as soon as this elapses.
    pub time_limit: Option<Duration>,
    /// Hard node budget for the search. Lazy SMP shares it among workers.
    /// Unlike a wall-clock limit, this is reproducible for deterministic
    /// single-thread searches.
    pub node_limit: Option<u64>,
    /// Soft limit: exit after completing a depth if elapsed >= soft_limit and bestmove is stable.
    pub soft_limit: Option<Duration>,
    /// Number of PV lines to return (1 = normal, >1 = MultiPV).
    pub multi_pv: u32,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig {
            max_depth: 6,
            time_limit: None,
            node_limit: None,
            soft_limit: None,
            multi_pv: 1,
        }
    }
}

/// Result of a completed (or aborted) search.
pub struct SearchInfo {
    /// Best move found, if any. An interrupted deeper pass can update this
    /// without replacing the last completed score, depth, or PV.
    pub best_move: Option<Move>,
    /// Score of the last completed pass in centipawns (or a mate score).
    /// When an interrupted pass changes `best_move`, do not attribute this
    /// score to that move. With depth zero no completed pass backs this value.
    pub score: i32,
    /// Deepest iterative-deepening depth completed.
    pub depth: u32,
    /// Total nodes visited across all depths.
    pub nodes: u64,
    /// Wall-clock time spent searching.
    pub elapsed: Duration,
    /// Transposition table occupancy, in permille (0-1000).
    pub hashfull: u32,
    /// Proof status of the returned root score.
    pub bound: SearchBound,
    /// Proof status of the last fully completed iterative-deepening pass.
    ///
    /// This remains useful when a later, deeper pass hits a node or time
    /// budget and therefore makes [`Self::bound`] unknown. Consumers must
    /// still require `depth > 0` before using the accompanying score, and
    /// check the completed PV before associating it with `best_move`.
    pub completed_bound: SearchBound,
    /// Whether the search stopped before completing its current budget.
    pub aborted: bool,
    /// Observed stop source: `none`, `budget`, or `external_stop`.
    pub abort_reason: &'static str,
    /// Legal principal-variation prefix reconstructed from exact TT entries.
    pub pv: Vec<Move>,
}

/// One fully completed iterative-deepening pass captured for diagnostics.
///
/// Normal production searches do not allocate or populate this record.  The
/// trace is intended to distinguish root-order and iteration effects without
/// changing pruning, evaluation, or the search budget.
pub struct SearchIteration {
    /// Completed root depth.
    pub depth: u32,
    /// Principal root move after this pass, if the position has a legal move.
    pub best_move: Option<Move>,
    /// Root score after this pass.
    pub score: i32,
    /// Cumulative nodes consumed through this pass.
    pub nodes: u64,
    /// Proof status returned by the root pass.
    pub bound: SearchBound,
    /// Legal principal-variation prefix captured before a later iteration can
    /// replace transposition-table entries.
    pub pv: Vec<Move>,
    /// Cumulative nodes spent in root mate-in-one checks, if a diagnostic
    /// observer was attached.
    pub root_mate_in_one_nodes: Option<u64>,
    /// Cumulative nodes spent filtering root mate blunders, if observed.
    pub root_mate_blunder_nodes: Option<u64>,
}

/// One ranked root candidate from a fully completed MultiPV iteration.
#[derive(Clone, Debug)]
pub struct MultiPvCandidate {
    /// One-based rank within this iteration.
    pub rank: u32,
    /// Legal root move represented by this candidate.
    pub root_move: Move,
    /// Root score from the side-to-move perspective.
    pub score: i32,
    /// Proof status returned by the candidate's root search.
    pub bound: SearchBound,
    /// Legal PV prefix captured before another candidate can replace TT data.
    pub pv: Vec<Move>,
}

/// Ranked candidates from one fully completed iterative-deepening pass.
#[derive(Clone, Debug)]
pub struct MultiPvIteration {
    /// Completed root depth shared by every candidate.
    pub depth: u32,
    /// Cumulative nodes consumed by the whole request through this pass.
    pub nodes: u64,
    /// Unique candidates in rank order.
    pub candidates: Vec<MultiPvCandidate>,
}

#[derive(Default)]
struct SearchInvocation<'a> {
    deferred_soft_limit: Option<&'a DeferredSoftLimit>,
    iterations: Option<&'a mut Vec<SearchIteration>>,
    multi_pv: Option<&'a mut Vec<MultiPvIteration>>,
    budget: Option<Arc<Budget>>,
}

/// Result for one explicitly requested root move in a diagnostic comparison.
///
/// This is separate from [`SearchInfo`]: normal search remains a
/// single-best-move API, while root-candidate evidence is opt-in.
pub struct RootCandidateInfo {
    /// The legal root move that was searched.
    pub root_move: Move,
    /// Search result restricted to `root_move`.
    pub info: SearchInfo,
}

/// Proof status for a completed root score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchBound {
    /// The root score was obtained with a complete window.
    Exact,
    /// The score is known to be at least the reported value.
    Lower,
    /// The score is known to be at most the reported value.
    Upper,
    /// The search was interrupted or otherwise did not prove a bound.
    Unknown,
}

impl SearchBound {
    /// Return the stable schema spelling used by diagnostic records.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Lower => "lower",
            Self::Upper => "upper",
            Self::Unknown => "unknown",
        }
    }
}

/// Convert a ply-relative score to position-relative for TT storage.
/// Mate scores encode the distance to mate; we strip the ply component so the stored
/// score is "mate in N from THIS position" independent of when we found it.
///
/// `pub(crate)`: also called from `speculative.rs`, which writes to this same shared
/// TT and must use the identical encoding, or `alpha_beta`'s `score_from_tt` on read
/// will misinterpret an un-adjusted mate score as already ply-relative.
#[inline]
pub(crate) fn score_to_tt(score: i32, ply: u32) -> i32 {
    let p = ply as i32;
    if score > MATE_SCORE - 1000 {
        score + p
    }
    // winning mate: add ply
    else if score < -MATE_SCORE + 1000 {
        score - p
    }
    // losing mate:  subtract ply
    else {
        score
    }
}

/// Convert a position-relative TT score back to a ply-relative search score.
///
/// `pub(crate)`: exercised directly from `speculative.rs`'s own tests, which assert
/// entries `speculative.rs` stores decode correctly through this same function (the
/// one `alpha_beta` actually calls on a real TT probe), not a reimplementation of its
/// logic in the test that could hide a matching bug in both places.
#[inline]
pub(crate) fn score_from_tt(stored: i32, ply: u32) -> i32 {
    let p = ply as i32;
    if stored > MATE_SCORE - 1000 {
        stored - p
    }
    // winning mate: subtract ply
    else if stored < -MATE_SCORE + 1000 {
        stored + p
    }
    // losing mate:  add ply
    else {
        stored
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn store_tt(
    state: &SearchState,
    hash: u64,
    score: i32,
    depth: u32,
    bound: Bound,
    mv: Option<Move>,
    ply: u32,
    skip_move: Option<Move>,
    pv: bool,
) {
    // A singular-extension verification search excludes one legal move from
    // the move set. Its result is therefore not a valid TT result for the
    // unrestricted position. PR #4 fixes the read-side self-hit; keep the
    // corresponding write-side invariant explicit rather than relying on
    // Tt's incidental depth-preferred replacement policy.
    if skip_move.is_some() {
        return;
    }
    store_tt_for_search_pv(
        state,
        hash,
        TtEntry {
            score: score_to_tt(score, ply),
            depth: crate::tt::depth_to_tt(depth),
            bound,
            mv,
        },
        pv,
    );
}

/// A non-promotion of a pawn, bishop or rook that could have promoted (and,
/// with `SKIP_NONPROMO` 2, of a lance to the second rank). The promoted
/// piece moves like the original and more (a lance on the second rank can
/// only step to the last rank, where it must promote), so these moves are
/// skipped below the root when `SKIP_NONPROMO` is set.
#[inline]
fn useless_non_promotion(m: Move, stm: Color) -> bool {
    if m.promote {
        return false;
    }
    let Some(from) = m.from else {
        return false;
    };
    match m.piece_kind {
        PieceKind::Fu | PieceKind::Kaku | PieceKind::Hisha => {
            let zone = match stm {
                Color::Black => crate::bitboard::Bitboard::PROMOTE_BLACK,
                Color::White => crate::bitboard::Bitboard::PROMOTE_WHITE,
            };
            zone.contains(from) || zone.contains(m.to)
        }
        PieceKind::Kyou => {
            p::SKIP_NONPROMO() >= 2
                && m.to.rank()
                    == match stm {
                        Color::Black => 2,
                        Color::White => 8,
                    }
        }
        _ => false,
    }
}

/// Update killer, history, and countermove tables when a quiet move causes a beta cutoff.
/// Must be called with `board` in the state BEFORE `do_move(m)` (so side_to_move is correct).
/// Capture-history bonus for a capture that caused a cutoff.
#[inline]
fn reward_capture(history: &HistoryTable, board: &Board, stm: Color, m: Move, depth: u32) {
    if m.from.is_some()
        && let Some(victim) = board.piece_at(m.to)
    {
        history.capture_add(
            stm,
            m,
            victim.kind,
            history_bonus(depth) * p::CAPT_UPDATE() / 16,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn update_quiet_heuristics(
    killers: &KillerTable,
    history: &HistoryTable,
    countermoves: &CountermoveTable,
    m: Move,
    stm: Color,
    ply: u32,
    depth: u32,
    board: &Board,
    prev_mv: Option<Move>,
) {
    // Quiet = neither capture nor promotion; drops included.
    if board.piece_at(m.to).is_none() && !m.promote {
        killers.add(ply as usize, m);
        history.update(stm, m, depth);
        if p::PAWN_HIST_WEIGHT() > 0 {
            history.pawnh_add(
                HistoryTable::pawn_bucket(board),
                stm,
                m,
                history_bonus(depth),
            );
        }
        ContMoves::at(ply, prev_mv).update(history, stm, m, history_bonus(depth));
        if let Some(pm) = prev_mv {
            countermoves.update(stm.flip(), pm, m);
        }
    }
}

#[cfg(test)]
#[path = "search/unit_see.rs"]
mod see_tests;

#[cfg(test)]
#[path = "search/unit_regression.rs"]
mod regression_tests;

#[cfg(all(test, feature = "tune"))]
#[path = "search/unit_research.rs"]
mod research_tests;

mod diagnostics;
pub use diagnostics::*;
mod state;
use state::*;
mod searcher;
pub use searcher::*;
mod root_hint;
pub(crate) use root_hint::*;
mod history;
use history::*;
mod root;
use root::*;
mod alpha_beta;
use alpha_beta::*;
mod qsearch;
use qsearch::*;
mod speculative_searcher;
pub use speculative_searcher::*;
