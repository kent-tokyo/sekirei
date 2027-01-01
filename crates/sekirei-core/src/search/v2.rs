//! SEARCH_V2: the search below the root as one consistent rule set.
//!
//! The main search grew its pruning one switch at a time, and the
//! switches interact: aggressive late-move pruning, deep reverse futility
//! and strong extensions each lost strength there on their own. This module
//! searches the same tree with a single design instead:
//!
//! - its own move histories, one set per searcher (per Lazy SMP worker):
//!   butterfly from-to, continuation histories one to six plies back,
//!   pawn-structure and capture histories, updated with a larger penalty
//!   for failed moves than the bonus for the cutoff move, and quiet moves
//!   ordered by all of them with safe checks first;
//! - TT cutoffs that depend on the expected node type, a TT move that a
//!   node failing low does not overwrite, and small TT-based ProbCut;
//! - reverse futility to depth 13, null move only at expected cut nodes,
//!   razoring, ProbCut, internal iterative reduction;
//! - move-count, futility, continuation-history and exchange pruning over
//!   the reduced depth (move-count pruning only at non-PV nodes not in
//!   check unless `V2_LMP_NODES` says otherwise);
//! - singular, double and triple extensions, negative extensions and
//!   multi-cut;
//! - reductions in 1/1024 ply adjusted by node type, the TT move and the
//!   move's history, with deeper or shallower re-searches.
//!
//! The root, the quiescence search, the evaluation and its correction
//! history, the transposition table and the repetition rules are the main
//! search's. All constants here are this module's own.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

#[cfg(feature = "tune")]
use super::diagnostics::V2MovePruning;
use super::heuristics::{CorrKeys, HistoryTable};
use super::params as p;
#[cfg(feature = "tune")]
use super::probcut_study::{ProbCutOutcome, Trial};
#[cfg(feature = "tune")]
use super::prune_study::{PruneCut, PruneKind};
#[cfg(feature = "tune")]
use super::quiet_study::QuietSample;
#[cfg(feature = "tune")]
use super::rfp_study::RfpCut;
use super::{
    MATE_SCORE, SearchHistory, SearchState, TtEntry, current_move_at, cut_at, evaluate_for_search,
    evaluate_with_cached, play, probe_eval_cache, probe_tt_for_search_pv, quiescence_with_pending,
    repetition_score, score_from_tt, score_to_tt, set_current_move, store_tt_for_search_pv,
    useless_non_promotion,
};
use crate::bitboard::Bitboard;
use crate::board::{Board, QuietHalfKpToken};
use crate::color::Color;
use crate::eval::PIECE_VALUE;
use crate::movegen::{
    CheckSquares, MoveBuffer, attacks_by_class, contact_check_limits_king_mobility,
    generate_legal_v2_quiets_into, is_in_check, is_legal_move, mate_in_one, see_at_least,
    see_exchange, threat_class,
};
use crate::mv::{Move, MoveToken};
use crate::piece::PieceKind;
use crate::tt::Bound;

/// Scores at or beyond this magnitude are mates.
const MATE_BOUND: i32 = MATE_SCORE - 1000;
const INF: i32 = MATE_SCORE + 1;
const NO_EVAL: i32 = i32::MIN;
const NO_PT: u32 = u32::MAX;
/// Frames below ply 0 that continuation histories may look at.
const OFF: usize = 8;
const MAX_PLY: usize = 240;

const SQ: usize = 81;
/// Piece-to keys: color × kind after the move (promoted kinds included) × to.
const PT_NB: usize = 2 * PieceKind::COUNT * SQ;
/// From-to keys: color × (from square, or the dropped kind) × to.
const FT_NB: usize = 2 * (SQ + 7) * SQ;
const PAWN_NB: usize = 512;
const LOW_PLIES: usize = 4;

/// At the parent move-ordering boundary, correction keys are still valid
/// after ProbCut has undone its children. In-check nodes have no such keys.
#[inline]
fn parent_pawn_history_bucket(board: &Board, corr: Option<&(CorrKeys, i32)>) -> usize {
    corr.map_or_else(
        || HistoryTable::pawn_bucket(board),
        |(keys, _)| keys.pawn_history_bucket(),
    )
}

/// References remain live only while one quiet batch is scored; no history
/// update or recursive search runs during that batch.
struct ContRows<'a>([Option<&'a [i16; PT_NB]>; 5]);

impl ContRows<'_> {
    #[inline]
    fn score(&self, pt: u32) -> i32 {
        let pt = pt as usize;
        let mut sum = 0;
        // Fixed predecessor order avoids a descriptor iterator in the hot loop.
        if let Some(row) = self.0[0] {
            sum += i32::from(row[pt]);
        }
        if let Some(row) = self.0[1] {
            sum += i32::from(row[pt]);
        }
        if let Some(row) = self.0[2] {
            sum += i32::from(row[pt]);
        }
        if let Some(row) = self.0[3] {
            sum += i32::from(row[pt]);
        }
        if let Some(row) = self.0[4] {
            sum += i32::from(row[pt]);
        }
        sum
    }
}

#[cfg(test)]
thread_local! {
    static CONT_ROW_BATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Test-only observations of the real guarded transform below. No observer,
// atomic counters, or observer branches exist in normal or tune native builds.
#[cfg(test)]
mod fh_blend_test_observer {
    use super::{is_decisive, p};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    pub(super) static ACTIVE: AtomicBool = AtomicBool::new(false);
    static COUNTERS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

    #[cfg(feature = "tune")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct Snapshot {
        pub samples: u64,
        pub eligible: u64,
        pub applied: u64,
        pub changed: u64,
        pub negative_beta: u64,
        pub negative_window: u64,
        pub negative_changed: u64,
        pub decisive_guard_rejections: u64,
    }

    #[cfg(feature = "tune")]
    pub(super) fn reset() {
        for counter in &COUNTERS {
            counter.store(0, Ordering::Relaxed);
        }
    }

    #[cfg(feature = "tune")]
    pub(super) fn snapshot() -> Snapshot {
        let values = COUNTERS
            .each_ref()
            .map(|counter| counter.load(Ordering::Relaxed));
        Snapshot {
            samples: values[0],
            eligible: values[1],
            applied: values[2],
            changed: values[3],
            negative_beta: values[4],
            negative_window: values[5],
            negative_changed: values[6],
            decisive_guard_rejections: values[7],
        }
    }

    pub(super) fn before(value: i32) -> Option<i32> {
        // OFF records no samples or atomic writes. The isolated owner enables
        // this observer only for its explicit test process, never benchmarks.
        (p::V2_FH_BLEND() != 0 && ACTIVE.load(Ordering::Relaxed)).then_some(value)
    }

    pub(super) fn after(old: i32, new: i32, alpha: i32, beta: i32, applied: bool) {
        COUNTERS[0].fetch_add(1, Ordering::Relaxed);
        let decisive = is_decisive(old) || is_decisive(alpha) || is_decisive(beta);
        let eligible = old >= beta && !decisive;
        assert_eq!(
            applied, eligible,
            "actual FH blend branch differs from its guarded domain"
        );
        if eligible {
            COUNTERS[1].fetch_add(1, Ordering::Relaxed);
        }
        if applied {
            assert!(
                beta <= new && new <= old,
                "FH blend must preserve a conservative fail-high bound: alpha={alpha} beta={beta} old={old} new={new}"
            );
            assert!(
                !is_decisive(new),
                "FH blend must not create a decisive score"
            );
            COUNTERS[2].fetch_add(1, Ordering::Relaxed);
            if new != old {
                COUNTERS[3].fetch_add(1, Ordering::Relaxed);
            }
            if beta < 0 {
                COUNTERS[4].fetch_add(1, Ordering::Relaxed);
            }
            if alpha < 0 && beta < 0 {
                COUNTERS[5].fetch_add(1, Ordering::Relaxed);
            }
            if beta < 0 && new != old {
                COUNTERS[6].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            assert_eq!(
                new, old,
                "guarded-out FH blend must leave the score unchanged"
            );
            if old >= beta && decisive {
                COUNTERS[7].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

// Read-only shadow of the quiet-pruning branch skipped by PVQ. This module
// and its call site are absent from native builds, including native tune builds.
#[cfg(all(test, feature = "tune"))]
mod pvq_test_observer {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    pub(super) static ACTIVE: AtomicBool = AtomicBool::new(false);
    static COUNTERS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct Snapshot {
        pub candidates: u64,
        pub history: u64,
        pub futility: u64,
        pub see: u64,
        pub retained: u64,
    }

    impl Snapshot {
        pub(super) fn rescued(self) -> u64 {
            self.history + self.futility + self.see
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Rejection {
        History,
        Futility,
        See,
    }

    pub(super) fn first_rejection(
        history: bool,
        futility: impl FnOnce() -> bool,
        see: impl FnOnce() -> bool,
    ) -> Option<Rejection> {
        if history {
            Some(Rejection::History)
        } else if futility() {
            Some(Rejection::Futility)
        } else if see() {
            Some(Rejection::See)
        } else {
            None
        }
    }

    pub(super) fn record(rejection: Option<Rejection>) {
        COUNTERS[0].fetch_add(1, Ordering::Relaxed);
        let index = match rejection {
            Some(Rejection::History) => 1,
            Some(Rejection::Futility) => 2,
            Some(Rejection::See) => 3,
            None => 4,
        };
        COUNTERS[index].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn reset() {
        for counter in &COUNTERS {
            counter.store(0, Ordering::Relaxed);
        }
    }

    pub(super) fn snapshot() -> Snapshot {
        let values = COUNTERS
            .each_ref()
            .map(|counter| counter.load(Ordering::Relaxed));
        Snapshot {
            candidates: values[0],
            history: values[1],
            futility: values[2],
            see: values[3],
            retained: values[4],
        }
    }
}

const MAIN_LIM: i32 = 7000;
const CORR_CONT_BITS: u32 = 16;
const CORR_CONT_NB: usize = 1 << CORR_CONT_BITS;
const CORR_CONT_LIM: i32 = 1024;
const CONT_LIM: i32 = 16000;
const CAPT_LIM: i32 = 10000;
const PAWN_LIM: i32 = 8000;

#[inline]
fn is_decisive(v: i32) -> bool {
    v.abs() >= MATE_BOUND
}

#[inline]
fn pt_key(color: Color, m: Move) -> u32 {
    let kind = if m.promote {
        m.piece_kind.promoted()
    } else {
        m.piece_kind
    };
    ((color.index() * PieceKind::COUNT + kind.index()) * SQ + m.to.index() as usize) as u32
}

#[inline]
fn ft_key(color: Color, m: Move) -> usize {
    let from = m
        .from
        .map_or(SQ + m.piece_kind.index(), |f| f.index() as usize);
    (color.index() * (SQ + 7) + from) * SQ + m.to.index() as usize
}

/// Tactical moves: captures and pawn promotions (ordered and pruned as
/// captures; everything else, drops included, is quiet).
#[inline]
pub(super) fn is_tactical(board: &Board, m: Move) -> bool {
    (m.from.is_some() && board.piece_at(m.to).is_some())
        || (m.promote && m.piece_kind == PieceKind::Fu)
}

/// Independently validated quiet TT hint for the optional staged path.
#[inline]
fn staged_quiet_tt(
    board: &mut Board,
    tt_move: Option<Move>,
    in_check: bool,
    pv: bool,
) -> Option<Move> {
    if p::V2_QUIET_TT_STAGE() == 0 || p::V2_STAGE_GEN() == 0 || in_check || pv {
        return None;
    }
    tt_move.filter(|&m| {
        !is_tactical(board, m)
            && (p::SKIP_NONPROMO() == 0 || !useless_non_promotion(m, board.side_to_move))
            && is_legal_move(board, m)
    })
}

/// Captured kind index for the capture history (7: a pawn promotion).
#[inline]
fn victim_index(board: &Board, m: Move) -> usize {
    board
        .piece_at(m.to)
        .filter(|_| m.from.is_some())
        .map_or(7, |v| v.kind.unpromoted().index().min(6))
}

/// Material swing of capturing on `m.to`: the captured piece leaves the
/// board and its unpromoted kind goes to the capturer's hand.
#[inline]
fn victim_value(board: &Board, m: Move) -> i32 {
    board
        .piece_at(m.to)
        .filter(|_| m.from.is_some())
        .map_or(0, |v| {
            PIECE_VALUE[v.kind.index()] + PIECE_VALUE[v.kind.unpromoted().index()]
        })
}

/// Whether `m` captures a piece worth at least the capturing piece (its
/// exchange is then at least zero).
#[inline]
fn captures_up(board: &Board, m: Move) -> bool {
    m.from.is_some()
        && board
            .piece_at(m.to)
            .is_some_and(|v| PIECE_VALUE[v.kind.index()] >= PIECE_VALUE[m.piece_kind.index()])
}

/// Static exchange evaluation in evaluation units. `see_exchange` counts a
/// capture once (the piece leaving the board); the evaluation also sees it
/// arrive in the capturer's hand, about twice the swing.
#[inline]
fn see2(board: &Board, m: Move) -> i32 {
    2 * see_exchange(board, m)
}

/// `see2(board, m) >= threshold`, without playing the exchange out further
/// than the answer needs.
#[inline]
fn see2_at_least(board: &Board, m: Move, threshold: i32) -> bool {
    see_at_least(board, m, threshold.saturating_add(1).div_euclid(2))
}

/// What [`see2`] cannot fall below: the victim, less the piece that moved, as
/// if it were lost at once. It settles most shallow thresholds without the
/// exchange search.
#[inline]
fn see_floor(board: &Board, m: Move) -> i32 {
    let victim = board
        .piece_at(m.to)
        .map_or(0, |piece| PIECE_VALUE[piece.kind.index()]);
    2 * (victim - PIECE_VALUE[m.piece_kind.index()])
}

/// Compare a cached exchange or a proven lower bound without pretending the
/// bound is an exact score. Positive thresholds always need the exact value.
/// The caller supplies the compile-time feature gate, so normal default-off
/// builds retain the original exact/unknown comparison with no flag test.
#[inline]
fn see_below(
    cached: i32,
    proven_non_negative: bool,
    threshold: i32,
    below: impl FnOnce() -> bool,
) -> bool {
    if cached != i32::MIN {
        cached < threshold
    } else if proven_non_negative && threshold <= 0 {
        false
    } else {
        below()
    }
}

#[inline]
fn gravity(e: &mut i16, bonus: i32, limit: i32) {
    let b = bonus.clamp(-limit, limit);
    let v = i32::from(*e);
    *e = (v + b - v * b.abs() / limit).clamp(-limit, limit) as i16;
}

#[inline]
fn stat_bonus(depth: i32) -> i32 {
    (p::V2_BONUS_LIN() * depth - p::V2_BONUS_OFF()).clamp(0, p::V2_BONUS_MAX())
}

#[inline]
fn stat_malus(depth: i32) -> i32 {
    (p::V2_MALUS_LIN() * depth - p::V2_MALUS_OFF()).clamp(0, p::V2_MALUS_MAX())
}

/// `ln(x)` for x below 256.
static LN_TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();

#[inline]
fn ln_table() -> &'static [f32] {
    LN_TABLE.get_or_init(|| (0..256).map(|x: i32| (x.max(1) as f32).ln()).collect())
}

/// `V2_RED_SCALE ln(d) ln(n)` for depths below 64 and move numbers below
/// 256 (row `d`, column `n`).
fn reduction_table(scale: i32) -> Vec<i32> {
    let ln = ln_table();
    (0..64 * 256)
        .map(|k| (scale as f32 * ln[(k / 256).max(1)] * ln[(k % 256).max(1)]) as i32)
        .collect()
}

/// Base reduction of the `n`-th move at `depth`, in 1/1024 ply (`table`
/// from [`reduction_table`]).
#[inline]
fn base_reduction(table: &[i32], improving: bool, depth: i32, n: u32) -> i32 {
    let d = depth.clamp(1, 255) as usize;
    let n = (n as usize).clamp(1, 255);
    let scale = if d < 64 {
        table[d * 256 + n]
    } else {
        let ln = ln_table();
        (p::V2_RED_SCALE() as f32 * ln[d] * ln[n]) as i32
    };
    scale
        + p::V2_RED_BASE()
        + if improving {
            0
        } else {
            scale * p::V2_RED_NONIMP() / 512
        }
}

/// Move-count pruning limit at `depth`.
#[inline]
fn lmp_limit(depth: i32, improving: bool) -> u32 {
    ((p::V2_LMP_BASE() + depth * depth) / (2 - i32::from(improving))) as u32
}

/// Number of quiet entries whose first non-excluded move already reaches
/// LMP. An empty/all-excluded list is eligible but must not set skip_quiets:
/// no move would have executed the pruning gate in the ordinary loop.
#[inline]
fn dead_quiet_count(
    quiets: &[Move],
    excluded: Option<Move>,
    move_count: u32,
    best_value: i32,
    lmp_allowed: bool,
    limit: u32,
) -> Option<u32> {
    if best_value <= -MATE_BOUND || !lmp_allowed || move_count + 1 < limit {
        return None;
    }
    Some(if excluded.is_some() {
        quiets.iter().filter(|&&m| Some(m) != excluded).count() as u32
    } else {
        quiets.len() as u32
    })
}

/// Ordering term of a quiet move from the squares that cheaper enemy pieces
/// attack (`attacks` from [`attacks_by_class`] for the enemy).
#[inline]
fn threat_order(attacks: &[Bitboard; 7], m: Move) -> i32 {
    let kind = if m.promote {
        m.piece_kind.promoted()
    } else {
        m.piece_kind
    };
    let class = threat_class(kind);
    if !(1..7).contains(&class) {
        return 0;
    }
    if attacks[class - 1].contains(m.to) {
        return -p::V2_QTO_PENALTY();
    }
    let from_class = threat_class(m.piece_kind);
    if (1..7).contains(&from_class)
        && m.from
            .is_some_and(|from| attacks[from_class - 1].contains(from))
    {
        return p::V2_QTO_ESCAPE();
    }
    0
}

/// A move-list entry: ordering key, move, flags (bits 0-1: gives check, 0
/// unknown, 1 no, 2 yes; bit 2: tactical; bit 3: exchange proven non-negative)
/// and cached exchange value
/// (`i32::MIN`: not computed).
type Entry = (i32, Move, u8, i32);

/// Order only the quiet moves whose history score reaches `-3000 * depth`,
/// best first; the rest follow unordered. Most of a full sort is spent on
/// moves that late move pruning or a reduced depth make unimportant.
fn partial_sort_quiets(list: &mut [Entry], depth: i32) {
    let limit = -3000 * depth;
    let mut sorted = 0;
    for p in 0..list.len() {
        let entry = list[p];
        if entry.0 < limit {
            continue;
        }
        list[p] = list[sorted];
        let mut j = sorted;
        while j > 0 && list[j - 1].0 < entry.0 {
            list[j] = list[j - 1];
            j -= 1;
        }
        list[j] = entry;
        sorted += 1;
    }
}

/// Resolve tactical entries saved behind a quiet TT move. Their keys were
/// computed before that move (and its singular search) could update capture
/// history. Only board-dependent exchange work is delayed until this point.
#[inline]
fn finish_pending_tacticals(
    board: &Board,
    list: &mut Vec<Entry>,
    bad_list: &mut Vec<Entry>,
    goodcap_div: i32,
    cache_see_bound: bool,
) {
    debug_assert!(!list.is_empty());
    debug_assert!(!is_tactical(board, list[0].1));
    debug_assert!(bad_list.is_empty());
    let mut good_end = 1;
    for read in 1..list.len() {
        let (s, m, _, _) = list[read];
        let (se, proven) = if s >= 0 && captures_up(board, m) {
            (i32::MIN, cache_see_bound)
        } else {
            (see2(board, m), false)
        };
        let entry = (s, m, 4 | if proven { 8 } else { 0 }, se);
        if se == i32::MIN || se >= -s / goodcap_div.max(1) {
            list[good_end] = entry;
            good_end += 1;
        } else {
            bad_list.push(entry);
        }
    }
    list.truncate(good_end);
    list[1..].sort_unstable_by_key(|&(k, _, _, _)| std::cmp::Reverse(k));
}

/// Per-depth V2 null-move counters. The final bucket includes depths 31+.
/// Columns are attempts, fail-highs, verification attempts, verification
/// successes, verification overturns, later PV returns and tracking overflow.
/// These counters are populated only by opt-in per-node diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NmpSnapshot {
    /// Null-move searches started, including an eventual budget abort.
    pub attempts: u64,
    /// Completed null-move searches scoring at least beta, including decisive scores.
    pub fail_high: u64,
    /// Fail-highs for which a verification search was started.
    pub verification_attempts: u64,
    /// Completed verification searches that retained the fail-high.
    pub verification_successes: u64,
    /// Completed verification searches that fell below beta.
    pub verification_overturns: u64,
    /// Exact positions revisited at a PV node after a completed null search
    /// by the same worker in the same search. Counted once per tracked attempt.
    /// This describes a PV search call, not membership in the final root PV.
    pub pv_returns: u64,
    /// Completed attempts omitted from PV-return tracking when its bounded
    /// exact-position table was full. Other counters remain exact.
    pub tracking_overflow: u64,
    /// Null searches that used the opt-in ancestor one-ply correction.
    pub prior_reductions: u64,
    /// The seven counters above by attempted depth (bucket 31 includes 31+).
    pub by_depth: [[u64; 7]; 32],
}

#[derive(Clone, Copy)]
enum NmpEvent {
    Attempt,
    FailHigh,
    VerificationAttempt,
    VerificationSuccess,
    VerificationOverturn,
    PvReturn,
    TrackingOverflow,
}

/// Atomics are independent of the shared TT and never acquire a search lock.
pub(super) struct NmpDiagnostics {
    by_depth: [[AtomicU64; 7]; 32],
    prior_reductions: AtomicU64,
}

impl Default for NmpDiagnostics {
    fn default() -> Self {
        Self {
            by_depth: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            prior_reductions: AtomicU64::new(0),
        }
    }
}

impl NmpDiagnostics {
    fn record(&self, depth: u32, event: NmpEvent) {
        self.by_depth[(depth as usize).min(31)][event as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn snapshot(&self) -> NmpSnapshot {
        let by_depth = std::array::from_fn(|i| {
            std::array::from_fn(|j| self.by_depth[i][j].load(Ordering::Relaxed))
        });
        let totals: [u64; 7] = std::array::from_fn(|j| by_depth.iter().map(|r| r[j]).sum());
        NmpSnapshot {
            attempts: totals[0],
            fail_high: totals[1],
            verification_attempts: totals[2],
            verification_successes: totals[3],
            verification_overturns: totals[4],
            pv_returns: totals[5],
            tracking_overflow: totals[6],
            prior_reductions: self.prior_reductions.load(Ordering::Relaxed),
            by_depth,
        }
    }
}

/// Keep PV-return tracking bounded even for long diagnostic searches.
const NMP_PV_TRACK_CAPACITY: usize = 16_384;

#[derive(Default)]
struct NmpPvTracker {
    positions: HashMap<u64, u32>,
}

impl NmpPvTracker {
    /// Existing positions can always refresh their attempted depth.
    fn remember(&mut self, hash: u64, depth: u32) -> bool {
        if self.positions.len() < NMP_PV_TRACK_CAPACITY || self.positions.contains_key(&hash) {
            self.positions.insert(hash, depth);
            true
        } else {
            false
        }
    }

    fn pv_return(&mut self, hash: u64) -> Option<u32> {
        self.positions.remove(&hash)
    }

    fn clear(&mut self) {
        self.positions.clear();
    }
}

/// Conservative one-ply correction for the opt-in ancestor NMP experiment.
/// Sparse boards and pawn-only material avoid the most obvious zugzwang risk;
/// this guard is not a proof that a position cannot be zugzwang.
fn prior_nmp_reduction(
    board: &Board,
    in_check: bool,
    eval: i32,
    beta: i32,
    depth: i32,
    ancestor_fail_high: u8,
) -> i32 {
    if ancestor_fail_high == 0
        || in_check
        || depth < 6
        || is_decisive(eval)
        || is_decisive(beta)
        || board.occ().popcount() < 12
    {
        return 0;
    }
    let non_pawns = board.occ_for(board.side_to_move)
        & !board.pieces(board.side_to_move, PieceKind::Fu)
        & !board.pieces(board.side_to_move, PieceKind::Ou);
    i32::from(!non_pawns.is_empty())
}

fn update_prior_nmp(frame: &mut Frame, hash: u64) {
    if frame.nmp_hash != Some(hash) {
        frame.nmp_hash = Some(hash);
        frame.prior_nmp_fail_high = 0;
    }
}

/// A node's move lists: ordered moves, unscored quiet moves, losing
/// tactical moves.
type Lists = (Vec<Entry>, Vec<Move>, Vec<Entry>);

#[derive(Clone, Copy)]
struct Frame {
    /// Corrected static evaluation (NO_EVAL in check or unknown).
    eval: i32,
    /// The move searched from this ply (None: a null move or nothing).
    mv: Option<Move>,
    /// Its piece-to key (NO_PT for a null move or nothing).
    pt: u32,
    capture: bool,
    in_check: bool,
    tt_pv: bool,
    cutoff_cnt: u32,
    move_count: u32,
    excluded: Option<Move>,
    /// Plies by which the move searched from this ply is being reduced
    /// (V2_HINDSIGHT; 0 outside a reduced search).
    reduction: i32,
    /// Strong null fail-high evidence for this exact position only. A frame
    /// for another sibling position must never inherit this evidence.
    prior_nmp_fail_high: u8,
    nmp_hash: Option<u64>,
}

impl Frame {
    const EMPTY: Frame = Frame {
        eval: NO_EVAL,
        mv: None,
        pt: NO_PT,
        capture: false,
        in_check: false,
        tt_pv: false,
        cutoff_cnt: 0,
        move_count: 0,
        excluded: None,
        reduction: 0,
        prior_nmp_fail_high: 0,
        nmp_hash: None,
    };
}

pub(super) struct Data {
    main: Vec<i16>,
    cont: Vec<i16>,
    capt: Vec<i16>,
    pawn: Vec<i16>,
    low: Vec<i16>,
    ss: Vec<Frame>,
    lists: Vec<Vec<Entry>>,
    /// Per ply: quiet moves not yet scored, and losing tactical moves.
    quiet_lists: Vec<Vec<Move>>,
    bad_lists: Vec<Vec<Entry>>,
    nmp_min_ply: u32,
    nmp_pv: NmpPvTracker,
    nmp_budget: Weak<super::Budget>,
    /// Evaluation corrections keyed by the two moves before a node
    /// (V2_CORR_CONT_W), hashed into `CORR_CONT_NB` entries.
    corr_cont: Vec<i16>,
    /// Base reductions (`reduction_table`) and the V2_RED_SCALE they were
    /// built for.
    red: Vec<i32>,
    red_scale: i32,
    /// V2_CONT_SPLIT the continuation tables were sized for.
    cont_split: i32,
    epoch: u64,
    /// The TT's search count when these tables last saw a search.
    search: u64,
}

impl Data {
    fn new() -> Self {
        Data {
            main: vec![0; FT_NB],
            cont: vec![0; PT_NB * PT_NB],
            capt: vec![0; PT_NB * 8],
            pawn: vec![0; PAWN_NB * PT_NB],
            low: vec![0; LOW_PLIES * FT_NB],
            ss: vec![Frame::EMPTY; MAX_PLY + OFF + 8],
            lists: (0..MAX_PLY + 8).map(|_| Vec::with_capacity(128)).collect(),
            quiet_lists: (0..MAX_PLY + 8).map(|_| Vec::with_capacity(128)).collect(),
            bad_lists: (0..MAX_PLY + 8).map(|_| Vec::with_capacity(16)).collect(),
            nmp_min_ply: 0,
            nmp_pv: NmpPvTracker::default(),
            nmp_budget: Weak::new(),
            corr_cont: vec![0; CORR_CONT_NB],
            red: Vec::new(),
            red_scale: i32::MIN,
            cont_split: 0,
            epoch: u64::MAX,
            search: u64::MAX,
        }
    }

    /// Scale every history by `num / 16` (a new search, V2_KEEP 2).
    fn age(&mut self, num: i32) {
        for t in [
            &mut self.main,
            &mut self.cont,
            &mut self.capt,
            &mut self.pawn,
            &mut self.low,
        ] {
            for e in t.iter_mut() {
                *e = (i32::from(*e) * num / 16) as i16;
            }
        }
    }

    fn clear(&mut self) {
        for t in [
            &mut self.main,
            &mut self.cont,
            &mut self.capt,
            &mut self.pawn,
            &mut self.low,
            &mut self.corr_cont,
        ] {
            t.fill(0);
        }
    }

    /// Index in `corr_cont` of the node at frame `i` (its two previous moves).
    #[inline]
    fn corr_cont_key(&self, i: usize) -> usize {
        let a = u64::from(self.ss[i - 1].pt);
        let b = u64::from(self.ss[i - 2].pt);
        ((a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
            >> (64 - CORR_CONT_BITS)) as usize
    }

    /// Index in `cont` of `pt` following the move of frame `f`: with
    /// V2_CONT_SPLIT, one table per (was that side in check, did the move
    /// capture).
    #[inline]
    fn cont_index(&self, f: &Frame, pt: u32) -> usize {
        let table = if self.cont_split != 0 {
            (usize::from(f.in_check) * 2 + usize::from(f.capture)) * PT_NB * PT_NB
        } else {
            0
        };
        table + f.pt as usize * PT_NB + pt as usize
    }

    /// Continuation-history sum of `pt` against the moves 1, 2, 3, 4 and 6
    /// plies before frame `i`.
    #[inline]
    fn cont_score(&self, i: usize, pt: u32) -> i32 {
        let mut s = 0;
        let rows: &[usize] = if p::V2_DIAG() & 1 != 0 {
            &[1, 2]
        } else {
            &[1, 2, 3, 4, 6]
        };
        for &k in rows {
            let f = &self.ss[i - k];
            if f.pt != NO_PT {
                s += i32::from(self.cont[self.cont_index(f, pt)]);
            }
        }
        s
    }

    /// Prepare only the selected preceding frames. In short mode even their
    /// unused frame addresses must not be evaluated.
    #[inline]
    fn cont_rows(&self, i: usize, short: bool) -> ContRows<'_> {
        let mut rows = [None; 5];
        for (slot, k) in [1, 2, 3, 4, 6]
            .into_iter()
            .enumerate()
            .take(if short { 2 } else { 5 })
        {
            let f = &self.ss[i - k];
            if f.pt != NO_PT {
                let start = self.cont_index(f, 0);
                rows[slot] = Some(
                    self.cont[start..start + PT_NB]
                        .try_into()
                        .expect("complete continuation row"),
                );
            }
        }
        ContRows(rows)
    }

    #[inline]
    fn cont_at(&self, i: usize, k: usize, pt: u32) -> i32 {
        let f = &self.ss[i - k];
        if f.pt == NO_PT {
            0
        } else {
            i32::from(self.cont[self.cont_index(f, pt)])
        }
    }

    /// Update the continuation histories of `pt` played at frame `i`.
    fn update_cont(&mut self, i: usize, pt: u32, bonus: i32) {
        let in_check = self.ss[i].in_check;
        for (k, w) in [(1usize, 1024), (2, 1024), (3, 512), (4, 512), (6, 512)] {
            if in_check && k > 2 {
                break;
            }
            let f = self.ss[i - k];
            if f.pt != NO_PT {
                let idx = self.cont_index(&f, pt);
                gravity(&mut self.cont[idx], bonus * w / 1024, CONT_LIM);
            }
        }
    }

    fn update_quiet(
        &mut self,
        i: usize,
        ply: usize,
        stm: Color,
        m: Move,
        pawn_bucket: usize,
        bonus: i32,
    ) {
        let ft = ft_key(stm, m);
        gravity(&mut self.main[ft], bonus, MAIN_LIM);
        if ply < LOW_PLIES {
            gravity(&mut self.low[ply * FT_NB + ft], bonus, MAIN_LIM);
        }
        let pt = pt_key(stm, m);
        self.update_cont(i, pt, bonus);
        gravity(
            &mut self.pawn[pawn_bucket * PT_NB + pt as usize],
            bonus / 2,
            PAWN_LIM,
        );
    }

    #[inline]
    fn capt_score(&self, board: &Board, stm: Color, m: Move) -> i32 {
        i32::from(self.capt[pt_key(stm, m) as usize * 8 + victim_index(board, m)])
    }

    fn update_capture(&mut self, board: &Board, stm: Color, m: Move, bonus: i32) {
        let idx = pt_key(stm, m) as usize * 8 + victim_index(board, m);
        gravity(&mut self.capt[idx], bonus, CAPT_LIM);
    }
}

#[inline]
fn diag(state: &SearchState, depth: i32, k: usize) {
    if let Some(d) = state.counters() {
        d.at_depth(depth.max(0) as u32, k);
    }
}

/// Run `f` on this searcher's tables (created on first use, then kept with
/// the searcher's history from one search to the next), clearing or aging
/// them when a new game or a new search starts.
fn with_data<R>(state: &SearchState, f: impl FnOnce(&mut Data) -> R) -> R {
    let mut d = state
        .history
        .v2_tables
        .lock()
        .ok()
        .and_then(|mut tables| tables.pop())
        .unwrap_or_else(|| {
            let mut fresh = Data::new();
            // New tables and frames already contain their reset values.
            fresh.epoch = state.history.epoch();
            fresh.search = state.tt.search_count();
            Box::new(fresh)
        });
    {
        let d = &mut *d;
        if d.red_scale != p::V2_RED_SCALE() {
            d.red_scale = p::V2_RED_SCALE();
            d.red = reduction_table(d.red_scale);
        }
        let split = p::V2_CONT_SPLIT();
        if d.cont_split != split {
            d.cont_split = split;
            let tables = if split != 0 { 4 } else { 1 };
            d.cont = vec![0; tables * PT_NB * PT_NB];
        }
        let epoch = state.history.epoch();
        if d.epoch != epoch {
            d.clear();
            // Later plies still hold the last game's stack otherwise.
            d.ss.fill(Frame::EMPTY);
            d.epoch = epoch;
        }
        let search_no = state.tt.search_count();
        if d.search != search_no {
            d.search = search_no;
            d.nmp_pv.clear();
            match p::V2_KEEP() {
                0 => d.clear(),
                1 => {}
                k => d.age(16 / k),
            }
            for t in d.low.iter_mut() {
                *t = 0;
            }
        }
    }
    if state.counters().is_some() {
        let budget = Arc::downgrade(&state.budget);
        if !Weak::ptr_eq(&d.nmp_budget, &budget) {
            d.nmp_budget = budget;
            d.nmp_pv.clear();
        }
    }
    let result = f(&mut d);
    if let Ok(mut tables) = state.history.v2_tables.lock() {
        tables.push(d);
    }
    result
}

/// Root move order from these tables (V2_ROOT): the TT move, winning
/// tactical moves, quiet moves by history (root-ply history weighted
/// most; safe checks first), losing tactical moves.
pub(super) fn order_root(state: &SearchState, board: &Board, moves: &mut [Move], tt: Option<Move>) {
    with_data(state, |d| {
        let stm = board.side_to_move;
        let bucket = HistoryTable::pawn_bucket(board);
        let checks = CheckSquares::new(board);
        let mut keyed: Vec<(i32, Move)> = moves
            .iter()
            .map(|&m| {
                let k = if Some(m) == tt {
                    i32::MAX
                } else if is_tactical(board, m) {
                    let s = p::V2_MVV_W() * victim_value(board, m) + d.capt_score(board, stm, m);
                    if see2_at_least(board, m, -s / p::V2_GOODCAP_DIV().max(1)) {
                        1_000_000_000 + s
                    } else {
                        -1_000_000_000 + s
                    }
                } else {
                    let ft = ft_key(stm, m);
                    let pt = pt_key(stm, m) as usize;
                    let mut s = 2 * i32::from(d.main[ft])
                        + 2 * i32::from(d.pawn[bucket * PT_NB + pt])
                        + p::V2_LOWPLY_W() * i32::from(d.low[ft]);
                    if checks.gives_direct_check(m)
                        && p::V2_CHECK_BONUS() > 0
                        && see2_at_least(board, m, -p::V2_CHECK_SEE())
                    {
                        s += p::V2_CHECK_BONUS();
                    }
                    s
                };
                (k, m)
            })
            .collect();
        keyed.sort_by_key(|&(k, _)| std::cmp::Reverse(k));
        for (slot, (_, m)) in moves.iter_mut().zip(keyed) {
            *slot = m;
        }
    });
}

/// Root learning (V2_ROOT): the move that raised alpha last gets the
/// history bonus of `depth`, the other quiet moves searched the malus.
pub(super) fn root_learn(
    state: &SearchState,
    board: &Board,
    best: Move,
    searched: &[Move],
    depth: u32,
) {
    with_data(state, |d| {
        let stm = board.side_to_move;
        let bucket = HistoryTable::pawn_bucket(board);
        let i = OFF;
        for k in 1..=OFF {
            d.ss[i - k] = Frame::EMPTY;
        }
        d.ss[i] = Frame::EMPTY;
        let depth = depth as i32;
        let (bonus, malus) = (stat_bonus(depth), stat_malus(depth));
        if is_tactical(board, best) {
            d.update_capture(board, stm, best, bonus);
        } else {
            d.update_quiet(i, 0, stm, best, bucket, bonus);
        }
        for &m in searched.iter().filter(|&&m| m != best).take(32) {
            if is_tactical(board, m) {
                d.update_capture(board, stm, m, -malus);
            } else if !is_tactical(board, best) {
                d.update_quiet(i, 0, stm, m, bucket, -malus);
            }
        }
    });
}

/// Entry from the main search (the children of the root and below).
#[allow(clippy::too_many_arguments)]
pub(super) fn entry(
    state: &Arc<SearchState>,
    board: &mut Board,
    alpha: i32,
    beta: i32,
    depth: u32,
    ply: u32,
    known_in_check: Option<bool>,
    history: &SearchHistory<'_>,
) -> i32 {
    with_data(state, |d| {
        let stm = board.side_to_move;
        let i = ply as usize + OFF;
        // The path above the entry ply as the main search's stack records it.
        for k in 1..=OFF {
            let f = &mut d.ss[i - k];
            *f = Frame::EMPTY;
            if (k as u32) <= ply
                && let Some(m) = current_move_at(ply - k as u32)
            {
                let mover = if k % 2 == 1 { stm.flip() } else { stm };
                f.mv = Some(m);
                f.pt = pt_key(mover, m);
                f.move_count = 2;
            }
        }
        d.nmp_min_ply = 0;
        let in_check = known_in_check.unwrap_or_else(|| is_in_check(board, stm));
        d.ss[i] = Frame {
            in_check,
            ..Frame::EMPTY
        };
        let pv = beta - alpha > 1;
        let cut_node = !pv && cut_at(ply);
        search(
            d,
            state,
            board,
            alpha,
            beta,
            depth as i32,
            ply,
            cut_node,
            pv,
            history,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn qs(
    state: &Arc<SearchState>,
    board: &mut Board,
    alpha: i32,
    beta: i32,
    ply: u32,
    in_check: bool,
    prev: Option<Move>,
    history: &SearchHistory<'_>,
) -> i32 {
    qs_with_pending(
        state, board, alpha, beta, ply, in_check, prev, history, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn qs_with_pending(
    state: &Arc<SearchState>,
    board: &mut Board,
    alpha: i32,
    beta: i32,
    ply: u32,
    in_check: bool,
    prev: Option<Move>,
    history: &SearchHistory<'_>,
    pending: Option<&mut QuietHalfKpToken>,
) -> i32 {
    // Quiescence exempts recaptures on the square just moved to; it reads that
    // move from the shared path, which SEARCH_V2 does not keep otherwise.
    if let Some(parent) = ply.checked_sub(1) {
        set_current_move(parent, prev);
    }
    if state.budget.should_abort() {
        return 0;
    }
    let alpha = alpha.max(-(MATE_SCORE - ply as i32));
    let beta = beta.min(MATE_SCORE - ply as i32);
    if alpha >= beta {
        return alpha;
    }
    quiescence_with_pending(
        state,
        board,
        alpha,
        beta,
        ply,
        0,
        Some(in_check),
        history,
        pending,
    )
}

pub(super) fn probe_root_quiescence(
    state: &Arc<SearchState>,
    board: &mut Board,
    history: &SearchHistory<'_>,
) -> i32 {
    with_data(state, |data| {
        data.ss[OFF] = Frame::EMPTY;
        data.ss[OFF].in_check = is_in_check(board, board.side_to_move);
        qs2(data, state, board, -INF, INF, 0, 0, history)
    })
}

/// SEARCH_V2's own quiescence (`V2_QS`). Every ply probes and stores the
/// TT (no quiet checks are generated, so all quiescence plies answer the
/// same question and share depth-0 entries; deeper entries cut too). The
/// stand-pat is the corrected static evaluation, refined by a TT bound.
/// Outside check it searches captures and promotions that capture nothing,
/// ordered by the captured value and the capture history, skipping futile
/// captures, losing exchanges and captures after the first few (checks and
/// recaptures excepted). In check it searches every evasion, captures first,
/// quiet ones by history, and once one avoids mate skips quiet evasions with
/// a poor history or a losing exchange.
#[allow(clippy::too_many_arguments)]
fn qs2(
    d: &mut Data,
    state: &Arc<SearchState>,
    board: &mut Board,
    alpha: i32,
    beta: i32,
    ply: u32,
    qply: u32,
    history: &SearchHistory<'_>,
) -> i32 {
    qs2_with_pending(d, state, board, alpha, beta, ply, qply, history, None)
}

#[allow(clippy::too_many_arguments)]
fn qs2_with_pending(
    d: &mut Data,
    state: &Arc<SearchState>,
    board: &mut Board,
    mut alpha: i32,
    beta: i32,
    ply: u32,
    qply: u32,
    history: &SearchHistory<'_>,
    pending: Option<&mut QuietHalfKpToken>,
) -> i32 {
    let i = ply as usize + OFF;
    if let Some(c) = state.counters() {
        c.quiescence_calls.fetch_add(1, Ordering::Relaxed);
        c.record_work_sample(board.hash());
    }
    if let Some(outcome) = history.outcome_at_current_position() {
        return repetition_score(outcome, board.side_to_move, ply);
    }
    if state.budget.tick() {
        return 0;
    }
    let in_check = d.ss[i].in_check;
    let stm = board.side_to_move;
    if ply as usize >= MAX_PLY || qply >= 16 {
        return if in_check {
            0
        } else {
            materialize_pending(board, pending);
            evaluate_for_search(state, board)
        };
    }
    alpha = alpha.max(-(MATE_SCORE - ply as i32));
    let beta = beta.min(MATE_SCORE - ply as i32 - 1);
    if alpha >= beta {
        return alpha;
    }
    let pv = beta - alpha > 1;

    let hash = board.hash();
    let entry = probe_tt_for_search_pv(state, hash);
    let (tt_move, tt_score, tt_bound) = match entry {
        Some((e, _)) => (e.mv, score_from_tt(e.score, ply), Some(e.bound)),
        None => (None, 0, None),
    };
    let has_lower = matches!(tt_bound, Some(Bound::Lower | Bound::Exact));
    let has_upper = matches!(tt_bound, Some(Bound::Upper | Bound::Exact));
    if !pv
        && tt_bound.is_some()
        && (if tt_score >= beta {
            has_lower
        } else {
            has_upper
        })
    {
        #[cfg(test)]
        super::record_quiet_halfkp_qs_tt_skip(pending.as_deref(), true);
        return tt_score;
    }

    // Also flush in check: there is no stand-pat evaluation on that path,
    // but all QS make/undo and recursive calls retain their eager contract.
    materialize_pending(board, pending);

    // Stand-pat.
    let mut best;
    let fut_base;
    if in_check {
        best = -INF;
        fut_base = -INF;
    } else {
        let raw = evaluate_for_search(state, board);
        let mut c = state.history.correction(CorrKeys::of(board, stm));
        if p::V2_CORR_CONT_W() != 0 {
            c += i32::from(d.corr_cont[d.corr_cont_key(i)]) * p::V2_CORR_CONT_W() / 64;
        }
        let se = (raw + c).clamp(-(MATE_BOUND - 1000), MATE_BOUND - 1000);
        let mut sp = se;
        if tt_bound.is_some()
            && !is_decisive(tt_score)
            && (if tt_score > sp { has_lower } else { has_upper })
        {
            sp = tt_score;
        }
        if let Some(samples) = state
            .diagnostics
            .as_ref()
            .and_then(|d| d.qsearch_samples.as_ref())
        {
            samples.record(board, raw, se, sp, ply, qply, history, "v2");
        }
        if sp >= beta {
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
                        corrected_eval: se,
                        cut_node: false,
                        improving: false,
                        tt_hit: tt_bound.is_some(),
                        tt_depth: 0,
                        in_check,
                        gives_check: false,
                        move_count: 0,
                        reduction: 0,
                    },
                );
            }
            if tt_bound.is_none() && !state.budget.should_abort() {
                store_tt_for_search_pv(
                    state,
                    hash,
                    TtEntry {
                        score: score_to_tt(sp, ply),
                        depth: 0,
                        bound: Bound::Lower,
                        mv: None,
                    },
                    false,
                );
            }
            return sp;
        }
        if qply == 0
            && let Some(mate_move) = mate_in_one(board)
        {
            let score = MATE_SCORE - (ply as i32 + 1);
            store_tt_for_search_pv(
                state,
                hash,
                TtEntry {
                    score: score_to_tt(score, ply),
                    depth: 0,
                    bound: Bound::Exact,
                    mv: Some(mate_move),
                },
                pv,
            );
            return score;
        }
        if sp > alpha {
            alpha = sp;
        }
        best = sp;
        fut_base = se + p::V2_QS_FUT();
    }

    // Moves with their order keys.
    let p_idx = ply as usize;
    let mut list = std::mem::take(&mut d.lists[p_idx]);
    list.clear();
    {
        let buf = if in_check {
            MoveBuffer::legal_with_in_check(board, true)
        } else {
            MoveBuffer::captures_with_in_check(board, false)
        };
        for &m in buf.as_slice() {
            if p::SKIP_NONPROMO() != 0 && useless_non_promotion(m, stm) {
                continue;
            }
            let capture = m.from.is_some() && board.piece_at(m.to).is_some();
            let key = if Some(m) == tt_move {
                i32::MAX
            } else if capture {
                1_000_000 + p::V2_MVV_W() * victim_value(board, m) + d.capt_score(board, stm, m)
            } else {
                // A quiet evasion (drops included).
                let pt = pt_key(stm, m);
                2 * i32::from(d.main[ft_key(stm, m)]) + d.cont_at(i, 1, pt) + d.cont_at(i, 2, pt)
            };
            list.push((key, m, u8::from(capture), i32::MIN));
        }
    }
    let promo = p::V2_QS_PROMO();
    if !in_check && promo != 0 {
        crate::movegen::quiet_promotions(board, promo & 1 != 0, promo & 2 != 0, |m| {
            let key = if Some(m) == tt_move {
                i32::MAX
            } else {
                500_000
            };
            list.push((key, m, 0, i32::MIN));
        });
    }
    list.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));

    let prev_to = d.ss[i - 1].mv.map(|m| m.to);
    let checks = if in_check {
        None
    } else {
        Some(CheckSquares::new(board))
    };
    let mut best_move = None;
    let mut move_count = 0u32;
    let mut idx = 0;
    while idx < list.len() {
        let (_, m, flags, _) = list[idx];
        idx += 1;
        let capture = flags & 1 != 0;
        move_count += 1;
        if best > -MATE_BOUND {
            if let Some(checks) = &checks {
                // Outside check: only captures and promotions are here.
                let gives_check = checks.gives_direct_check(m);
                if !gives_check && Some(m.to) != prev_to && !m.promote {
                    let fut = fut_base + victim_value(board, m);
                    if fut <= alpha {
                        best = best.max(fut);
                        continue;
                    }
                    let mc = p::V2_QS_MC();
                    if mc > 0 && move_count > mc as u32 {
                        continue;
                    }
                }
                if !gives_check
                    && !captures_up(board, m)
                    && !see2_at_least(board, m, -p::V2_QS_SEE())
                {
                    continue;
                }
            } else if !capture {
                // A quiet evasion once one evasion avoids mate.
                let pt = pt_key(stm, m);
                let h = 2 * i32::from(d.main[ft_key(stm, m)])
                    + d.cont_at(i, 1, pt)
                    + d.cont_at(i, 2, pt);
                if h < -p::V2_QS_EVH() || !see2_at_least(board, m, 0) {
                    continue;
                }
            }
        }
        let pt = pt_key(stm, m);
        d.ss[i].mv = Some(m);
        d.ss[i].pt = pt;
        d.ss[i].capture = capture;
        let (tok, child_check, child_history) = play(board, m, history);
        d.ss[i + 1].in_check = child_check;
        d.ss[i + 1].excluded = None;
        let v = -qs2(
            d,
            state,
            board,
            -beta,
            -alpha,
            ply + 1,
            qply + 1,
            &child_history,
        );
        board.undo_move_for_search(tok);
        if state.budget.should_abort() {
            d.lists[p_idx] = list;
            return 0;
        }
        if v > best {
            best = v;
            if v > alpha {
                best_move = Some(m);
                if v >= beta {
                    break;
                }
                alpha = v;
            }
        }
    }
    d.lists[p_idx] = list;

    if in_check && best == -INF {
        return -(MATE_SCORE - ply as i32);
    }
    let bound = if best >= beta {
        Bound::Lower
    } else if pv && best_move.is_some() {
        Bound::Exact
    } else {
        Bound::Upper
    };
    store_tt_for_search_pv(
        state,
        hash,
        TtEntry {
            score: score_to_tt(best, ply),
            depth: 0,
            bound,
            mv: best_move,
        },
        false,
    );
    best
}

/// Owned by one main move loop, borrowed by re-searches, consumed by undo.
enum V2MoveToken {
    Eager(MoveToken),
    QuietHalfKp(QuietHalfKpToken),
}
impl V2MoveToken {
    #[inline]
    fn pending(&mut self) -> Option<&mut QuietHalfKpToken> {
        match self {
            Self::Eager(_) => None,
            Self::QuietHalfKp(token) => Some(token),
        }
    }
    #[inline]
    fn undo(self, board: &mut Board) {
        match self {
            Self::Eager(token) => board.undo_move_for_search(token),
            Self::QuietHalfKp(token) => board.undo_quiet_halfkp_for_search(token),
        }
    }
}
#[inline]
fn play_main<'a>(
    board: &mut Board,
    m: Move,
    history: &'a SearchHistory<'a>,
) -> (V2MoveToken, bool, SearchHistory<'a>) {
    if p::V2_LAZY_QUIET_HKP() != 0
        && let Some(token) = board.try_do_quiet_halfkp_for_search(m)
    {
        let in_check = is_in_check(board, board.side_to_move);
        let child = history.after_move(board.hash(), board.side_to_move.flip(), in_check);
        (V2MoveToken::QuietHalfKp(token), in_check, child)
    } else {
        let (token, in_check, child) = play(board, m, history);
        (V2MoveToken::Eager(token), in_check, child)
    }
}
#[inline]
fn materialize_pending(board: &mut Board, pending: Option<&mut QuietHalfKpToken>) {
    if let Some(token) = pending {
        board.materialize_quiet_halfkp_for_search(token);
    }
}

#[cfg(test)]
thread_local! {
    // Fallback child probes and those actually searched below new_depth.
    static FALLBACK_DEPTH_OBSERVER: std::cell::Cell<Option<[u64; 2]>> = const { std::cell::Cell::new(None) };
}

#[allow(clippy::too_many_arguments)]
fn search(
    d: &mut Data,
    state: &Arc<SearchState>,
    board: &mut Board,
    alpha: i32,
    beta: i32,
    depth: i32,
    ply: u32,
    cut_node: bool,
    pv: bool,
    history: &SearchHistory<'_>,
) -> i32 {
    search_with_pending(
        d, state, board, alpha, beta, depth, ply, cut_node, pv, history, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_with_pending(
    d: &mut Data,
    state: &Arc<SearchState>,
    board: &mut Board,
    alpha: i32,
    beta: i32,
    depth: i32,
    ply: u32,
    cut_node: bool,
    pv: bool,
    history: &SearchHistory<'_>,
    pending: Option<&mut QuietHalfKpToken>,
) -> i32 {
    let i = ply as usize + OFF;
    if depth <= 0 {
        // Keep this one main edge pending through the QS prefix only.
        // QS descendants still make and undo their own moves eagerly.
        if let Some(c) = state.counters() {
            c.exit(0);
        }
        if p::V2_QS() != 0 {
            return qs2_with_pending(d, state, board, alpha, beta, ply, 0, history, pending);
        }
        let in_check = d.ss[i].in_check;
        let prev = d.ss[i - 1].mv;
        return qs_with_pending(
            state, board, alpha, beta, ply, in_check, prev, history, pending,
        );
    }
    let p = ply as usize;
    let mut lists = (
        std::mem::take(&mut d.lists[p]),
        std::mem::take(&mut d.quiet_lists[p]),
        std::mem::take(&mut d.bad_lists[p]),
    );
    lists.0.clear();
    lists.1.clear();
    lists.2.clear();
    let v = node(
        d, &mut lists, state, board, alpha, beta, depth, ply, cut_node, pv, history, pending,
    );
    d.lists[p] = lists.0;
    d.quiet_lists[p] = lists.1;
    d.bad_lists[p] = lists.2;
    v
}

#[allow(clippy::too_many_arguments)]
fn node(
    d: &mut Data,
    lists: &mut Lists,
    state: &Arc<SearchState>,
    board: &mut Board,
    mut alpha: i32,
    mut beta: i32,
    mut depth: i32,
    ply: u32,
    cut_node: bool,
    pv: bool,
    history: &SearchHistory<'_>,
    mut pending: Option<&mut QuietHalfKpToken>,
) -> i32 {
    let i = ply as usize + OFF;
    if let Some(c) = state.counters() {
        c.alpha_beta_calls.fetch_add(1, Ordering::Relaxed);
        c.record_work_sample(board.hash());
        if pv {
            c.pv_calls.fetch_add(1, Ordering::Relaxed);
        }
    }
    if let Some(outcome) = history.outcome_at_current_position() {
        return repetition_score(outcome, board.side_to_move, ply);
    }
    if state.budget.tick() {
        return 0;
    }
    let entry_depth = depth;
    diag(state, entry_depth, 0);
    let in_check = d.ss[i].in_check;
    let excluded = d.ss[i].excluded;
    let stm = board.side_to_move;
    if ply as usize >= MAX_PLY {
        return if in_check {
            0
        } else {
            materialize_pending(board, pending.as_deref_mut());
            evaluate_for_search(state, board)
        };
    }

    // Mate distance pruning.
    alpha = alpha.max(-(MATE_SCORE - ply as i32));
    beta = beta.min(MATE_SCORE - ply as i32);
    if alpha >= beta {
        return alpha;
    }

    d.ss[i + 1].excluded = None;
    d.ss[i + 2].cutoff_cnt = 0;
    d.ss[i].move_count = 0;
    let prior = d.ss[i - 1];
    let hash = board.hash();
    if p::V2_NMP_PRIOR() != 0 {
        update_prior_nmp(&mut d.ss[i], hash);
    }
    if pv
        && excluded.is_none()
        && let Some(c) = state.counters()
        && let Some(attempted_depth) = d.nmp_pv.pv_return(hash)
    {
        c.v2_nmp.record(attempted_depth, NmpEvent::PvReturn);
    }

    // Transposition table.
    let entry = if excluded.is_none() {
        probe_tt_for_search_pv(state, hash)
    } else {
        None
    };
    let tt_hit = entry.is_some();
    if let Some(c) = state.counters() {
        c.record_tt_probe(
            depth.max(0) as u32,
            tt_hit,
            entry.map_or(0, |(e, _)| e.depth),
        );
    }
    let (tt_move, tt_score, tt_depth, tt_bound, tt_pv_flag) = match entry {
        Some((e, pvf)) => (
            e.mv,
            score_from_tt(e.score, ply),
            i32::from(e.depth),
            Some(e.bound),
            pvf,
        ),
        None => (None, 0, -1, None, false),
    };
    let has_lower = matches!(tt_bound, Some(Bound::Lower | Bound::Exact));
    let has_upper = matches!(tt_bound, Some(Bound::Upper | Bound::Exact));
    let tt_pv = if excluded.is_some() {
        d.ss[i].tt_pv
    } else {
        pv || (tt_hit && tt_pv_flag)
    };
    d.ss[i].tt_pv = tt_pv;
    let tt_capture = tt_move.is_some_and(|m| is_tactical(board, m));

    if !pv
        && excluded.is_none()
        && tt_hit
        && tt_depth > depth - i32::from(tt_score <= beta)
        && (if tt_score >= beta {
            has_lower
        } else {
            has_upper
        })
        && (cut_node == (tt_score >= beta) || depth > 5)
    {
        // A quiet TT move that cuts teaches the histories.
        if tt_score >= beta
            && let Some(m) = tt_move
            && !is_tactical(board, m)
            && board.piece_at(m.to).is_none()
        {
            let bucket = HistoryTable::pawn_bucket(board);
            d.update_quiet(i, ply as usize, stm, m, bucket, stat_bonus(depth) * 3 / 4);
            if prior.mv.is_some() && prior.move_count <= 2 && !prior.capture {
                let pt = prior.pt;
                d.update_cont(i - 1, pt, -stat_malus(depth + 1) / 2);
            }
        }
        if let Some(c) = state.counters() {
            c.exit(1);
        }
        diag(state, entry_depth, 1);
        return tt_score;
    }

    let cached = if in_check {
        None
    } else {
        probe_eval_cache(state, board)
    };
    // A mate in one ends the node.
    let probe_mate = !in_check && excluded.is_none() && !tt_hit && p::V2_DIAG() & 4 == 0;
    if probe_mate
        && !cached.is_some_and(|entry| entry.no_mate_in_one)
        && let Some(mate_move) = mate_in_one(board)
    {
        diag(state, entry_depth, 6);
        let score = MATE_SCORE - (ply as i32 + 1);
        store_tt_for_search_pv(
            state,
            hash,
            TtEntry {
                score: score_to_tt(score, ply),
                depth: depth.clamp(0, 255) as u8,
                bound: Bound::Exact,
                mv: Some(mate_move),
            },
            tt_pv,
        );
        return score;
    }

    // Every operation after this prefix retains a clean accumulator,
    // including in-check nodes that skip static evaluation.
    materialize_pending(board, pending);

    // Static evaluation.
    #[cfg(feature = "tune")]
    let mut raw_eval = NO_EVAL;
    // The correction history alone lifted the evaluation to beta: no search
    // result backs it, and such cutoffs are often overturned.
    let mut only_corrected = false;
    let mut corr: Option<(CorrKeys, i32)> = None;
    let (static_eval, eval) = if in_check {
        (NO_EVAL, NO_EVAL)
    } else {
        let raw = evaluate_with_cached(state, board, cached, probe_mate);
        #[cfg(feature = "tune")]
        {
            raw_eval = raw;
        }
        let keys = CorrKeys::of(board, stm);
        let mut c = state.history.correction(keys);
        if p::V2_CORR_CONT_W() != 0 {
            c += i32::from(d.corr_cont[d.corr_cont_key(i)]) * p::V2_CORR_CONT_W() / 64;
        }
        let se = (raw + c).clamp(-(MATE_BOUND - 1000), MATE_BOUND - 1000);
        corr = Some((keys, se));
        let mut ev = se;
        if tt_hit && !is_decisive(tt_score) && (if tt_score > se { has_lower } else { has_upper }) {
            ev = tt_score;
        }
        only_corrected = ev == se && raw < beta && se >= beta;
        if ply == 1
            && excluded.is_none()
            && let Some(samples) = state
                .diagnostics
                .as_ref()
                .and_then(|d| d.root_child_eval_samples.as_ref())
        {
            samples.record(
                board,
                super::RootChildEvalSample {
                    sfen: String::new(),
                    depth: entry_depth,
                    raw_cp: raw,
                    corrected_cp: se,
                    used_cp: ev,
                    tt_replaced: ev != se,
                    pv,
                    cut_node,
                    alpha,
                    beta,
                },
            );
        }
        (se, ev)
    };
    d.ss[i].eval = static_eval;
    if let Some(c) = state.counters()
        && excluded.is_none()
    {
        c.record_v2_node(
            depth.max(0) as u32,
            tt_pv,
            static_eval != NO_EVAL && eval >= beta,
            in_check,
        );
    }
    let prev2 = d.ss[i - 2].eval;
    let improving = static_eval != NO_EVAL && prev2 != NO_EVAL && static_eval > prev2;
    let opp_worsening =
        static_eval != NO_EVAL && prior.eval != NO_EVAL && static_eval > -prior.eval;

    // Offline study of the pruning below; see `prune_study`.
    macro_rules! study {
        ($kind:ident, $mv:expr, $check:expr, $count:expr, $red:expr) => {
            #[cfg(feature = "tune")]
            if excluded.is_none()
                && let Some(sampler) = state.counters().and_then(|c| c.prune_samples.as_ref())
            {
                sampler.record(
                    board,
                    history,
                    $mv,
                    PruneCut {
                        kind: PruneKind::$kind,
                        ply,
                        depth,
                        alpha,
                        beta,
                        raw_eval,
                        corrected_eval: static_eval,
                        cut_node,
                        improving,
                        tt_hit,
                        tt_depth,
                        in_check,
                        gives_check: $check,
                        move_count: $count,
                        reduction: $red,
                    },
                );
            }
        };
    }

    // The opponent's quiet move learns from how the evaluation moved.
    if static_eval != NO_EVAL
        && prior.eval != NO_EVAL
        && let Some(pm) = prior.mv
        && !prior.capture
        && !prior.in_check
        && excluded.is_none()
    {
        let bonus = (-p::V2_OPP_EVAL() * (prior.eval + static_eval)).clamp(-1500, 1300);
        gravity(&mut d.main[ft_key(stm.flip(), pm)], bonus, MAIN_LIM);
    }

    // V2_HINDSIGHT: a node reached by a strongly reduced move goes one ply
    // deeper unless the opponent's position got worse; one reduced while both
    // sides' evaluations agree it is quiet goes one ply shallower.
    if p::V2_HINDSIGHT() != 0 && static_eval != NO_EVAL && excluded.is_none() {
        if prior.reduction >= 3 && !opp_worsening {
            depth += 1;
        }
        if prior.reduction >= 2
            && depth >= 2
            && prior.eval != NO_EVAL
            && static_eval + prior.eval > p::V2_HS_MARGIN()
        {
            depth -= 1;
        }
    }

    // Internal iterative reduction.
    if tt_move.is_none() && ((pv && depth >= 4) || (cut_node && depth >= 7)) {
        depth -= 1;
    }

    if !in_check && excluded.is_none() {
        // Razoring.
        if !pv && eval < alpha - p::V2_RAZOR_BASE() - p::V2_RAZOR_QUAD() * depth * depth {
            let v = qs(
                state,
                board,
                alpha - 1,
                alpha,
                ply,
                false,
                prior.mv,
                history,
            );
            if v < alpha && !is_decisive(v) {
                if let Some(c) = state.counters() {
                    c.exit(4);
                }
                diag(state, entry_depth, 2);
                study!(Razor, None, false, 0, 0);
                return v;
            }
        }

        // Reverse futility pruning.
        let mult = p::V2_RFP_MULT() - p::V2_RFP_CUT() * i32::from(cut_node && !tt_hit);
        let margin = mult * depth
            - if improving { 2 * mult } else { 0 }
            - if opp_worsening { mult / 3 } else { 0 };
        if !tt_pv
            && depth <= p::V2_RFP_DEPTH()
            && eval - margin >= beta
            && eval >= beta
            && !only_corrected
            && !is_decisive(eval)
            && !is_decisive(beta)
            && (tt_move.is_none() || tt_capture)
        {
            if let Some(c) = state.counters() {
                c.exit(3);
            }
            diag(state, entry_depth, 3);
            let score = beta + (eval - beta) / 3;
            #[cfg(feature = "tune")]
            if let Some(sampler) = state.counters().and_then(|c| c.rfp_samples.as_ref()) {
                sampler.record(
                    board,
                    history,
                    RfpCut {
                        ply,
                        depth,
                        entry_depth,
                        alpha,
                        beta,
                        raw_eval,
                        corrected_eval: static_eval,
                        eval,
                        margin,
                        improving,
                        opponent_worsening: opp_worsening,
                        cut_node,
                        tt_hit,
                        tt_capture,
                        returned: score,
                    },
                );
            }
            return score;
        }

        // Null move at expected cut nodes (V2_NMP 1: at every non-PV node).
        if state.pruning.null_move
            && (cut_node || (p::V2_NMP() == 1 && !pv))
            && prior.mv.is_some()
            && eval >= beta
            && static_eval >= beta - p::V2_NMP_EV_PER() * depth + p::V2_NMP_EV_BASE()
            && ply >= d.nmp_min_ply
            && !is_decisive(beta)
        {
            let mut r = if p::V2_NMP() == 1 {
                3 + depth / 4
            } else {
                ((eval - beta) / p::V2_NMP_DIV().max(1)).min(6) + depth / 3 + 5
            };
            if p::V2_NMP_PRIOR() != 0 {
                // Same-side ancestors on the current path only. Each active
                // frame's hash guard clears evidence when its position changes.
                let prior_fail_high = d.ss[i - 2]
                    .prior_nmp_fail_high
                    .max(d.ss[i - 4].prior_nmp_fail_high);
                let extra =
                    prior_nmp_reduction(board, in_check, eval, beta, depth, prior_fail_high);
                r += extra;
                if extra != 0
                    && let Some(c) = state.counters()
                {
                    c.v2_nmp.prior_reductions.fetch_add(1, Ordering::Relaxed);
                }
            }
            if let Some(c) = state.counters() {
                c.v2_nmp.record(depth.max(0) as u32, NmpEvent::Attempt);
            }
            d.ss[i].mv = None;
            d.ss[i].pt = NO_PT;
            d.ss[i].capture = false;
            d.ss[i + 1].in_check = false;
            let tok = board.do_null_move();
            let null = -search(
                d,
                state,
                board,
                -beta,
                -beta + 1,
                depth - r,
                ply + 1,
                false,
                false,
                history,
            );
            board.undo_null_move(tok);
            if state.budget.should_abort() {
                return 0;
            }
            if let Some(c) = state.counters() {
                let attempted_depth = depth.max(0) as u32;
                if null >= beta {
                    c.v2_nmp.record(attempted_depth, NmpEvent::FailHigh);
                }
                if !d.nmp_pv.remember(hash, attempted_depth) {
                    c.v2_nmp.record(attempted_depth, NmpEvent::TrackingOverflow);
                }
            }
            if p::V2_NMP_PRIOR() != 0 && !is_decisive(null) && null >= beta + 200 {
                d.ss[i].prior_nmp_fail_high = d.ss[i].prior_nmp_fail_high.saturating_add(1).min(3);
            }
            if null >= beta && !is_decisive(null) {
                let verify_from = if p::V2_NMP() == 1 { 6 } else { 16 };
                if d.nmp_min_ply != 0 || depth < verify_from {
                    if let Some(c) = state.counters() {
                        c.exit(6);
                    }
                    diag(state, entry_depth, 4);
                    study!(NullMove, None, false, 0, 0);
                    return null;
                }
                d.nmp_min_ply = ply + 3 * (depth - r).max(0) as u32 / 4;
                if let Some(c) = state.counters() {
                    c.v2_nmp
                        .record(depth.max(0) as u32, NmpEvent::VerificationAttempt);
                }
                let v = search(
                    d,
                    state,
                    board,
                    beta - 1,
                    beta,
                    depth - r,
                    ply,
                    false,
                    false,
                    history,
                );
                d.nmp_min_ply = 0;
                if p::V2_NMP_PRIOR() != 0 && !state.budget.should_abort() && v < beta {
                    d.ss[i].prior_nmp_fail_high = d.ss[i].prior_nmp_fail_high.saturating_sub(1);
                }
                if !state.budget.should_abort()
                    && let Some(c) = state.counters()
                {
                    c.v2_nmp.record(
                        depth.max(0) as u32,
                        if v >= beta {
                            NmpEvent::VerificationSuccess
                        } else {
                            NmpEvent::VerificationOverturn
                        },
                    );
                }
                if v >= beta {
                    diag(state, entry_depth, 4);
                    study!(NullMove, None, false, 0, 0);
                    return null;
                }
            }
        }
    }

    // ProbCut stays before TT search; capture keys are frozen before child search.
    // Quiet TT nodes defer tactical SEE and sorting until the TT move is exhausted.
    // A validated quiet TT move can avoid generating its quiet siblings
    // until they are needed. Invalid quiet candidates keep the old path.
    let quiet_tt = staged_quiet_tt(board, tt_move, in_check, pv);
    let staged_generation = p::V2_STAGE_GEN() != 0
        && !in_check
        && (tt_move.is_none_or(|m| is_tactical(board, m)) || quiet_tt.is_some());
    let mut buf = if staged_generation {
        if quiet_tt.is_some() {
            MoveBuffer::v2_tacticals_after_validated_quiet_tt(board)
        } else {
            MoveBuffer::v2_tacticals_outside_check(board)
        }
    } else {
        MoveBuffer::legal_with_in_check(board, in_check)
    };
    if !staged_generation && buf.is_empty() {
        return if excluded.is_some() {
            alpha
        } else {
            -(MATE_SCORE - ply as i32)
        };
    }
    if p::SKIP_NONPROMO() != 0 {
        buf.as_mut_list()
            .retain(|m| !useless_non_promotion(*m, stm));
    }
    let moves = buf.as_slice();
    let mut any_generated_move = !moves.is_empty() || quiet_tt.is_some();
    let tt_move = quiet_tt.or_else(|| tt_move.filter(|t| moves.contains(t)));

    // ProbCut.
    let pc_beta = beta + p::V2_PC_MARGIN() - p::V2_PC_IMP() * i32::from(improving);
    if p::V2_PROBCUT() != 0
        && !pv
        && !in_check
        && excluded.is_none()
        && depth >= 5
        && !is_decisive(beta)
        && !(tt_hit && tt_depth >= depth - 3 && tt_score < pc_beta)
        && static_eval != NO_EVAL
    {
        #[cfg(feature = "tune")]
        let probcut = state.counters().map(|c| &c.v2_research.probcut);
        #[cfg(feature = "tune")]
        if let Some(counters) = probcut {
            counters[0].fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "tune")]
        let sample = state.counters().and_then(|c| c.probcut_samples.as_ref());
        // The losing-tactical list is free until the move loop: use it here.
        let caps = &mut lists.2;
        caps.clear();
        for &m in moves {
            if is_tactical(board, m) {
                let k = p::V2_MVV_W() * victim_value(board, m) + d.capt_score(board, stm, m);
                caps.push((k, m, 0, i32::MIN));
            }
        }
        caps.sort_unstable_by_key(|&(k, _, _, _)| std::cmp::Reverse(k));
        for &(_, m, _, _) in caps.iter() {
            #[cfg(feature = "tune")]
            let trial = Trial {
                mv: m,
                ply,
                depth,
                beta,
                threshold: pc_beta,
                improving,
            };
            if !see2_at_least(board, m, pc_beta - static_eval) {
                #[cfg(feature = "tune")]
                if let Some(sampler) = sample {
                    sampler.record(board, history, trial, ProbCutOutcome::SeeRejected);
                }
                continue;
            }
            d.ss[i].mv = Some(m);
            d.ss[i].pt = pt_key(stm, m);
            d.ss[i].capture = true;
            let (tok, child_check, child_history) = play(board, m, history);
            d.ss[i + 1].in_check = child_check;
            #[cfg(feature = "tune")]
            if let Some(counters) = probcut {
                counters[1].fetch_add(1, Ordering::Relaxed);
            }
            let mut v = -qs(
                state,
                board,
                -pc_beta,
                -pc_beta + 1,
                ply + 1,
                child_check,
                Some(m),
                &child_history,
            );
            #[cfg(feature = "tune")]
            let passed_qsearch = v >= pc_beta;
            if v >= pc_beta {
                #[cfg(feature = "tune")]
                if let Some(counters) = probcut {
                    counters[2].fetch_add(1, Ordering::Relaxed);
                }
                v = -search(
                    d,
                    state,
                    board,
                    -pc_beta,
                    -pc_beta + 1,
                    depth - 4,
                    ply + 1,
                    !cut_node,
                    false,
                    &child_history,
                );
            }
            board.undo_move_for_search(tok);
            if state.budget.should_abort() {
                return 0;
            }
            #[cfg(feature = "tune")]
            if let Some(sampler) = sample {
                let outcome = if v >= pc_beta {
                    ProbCutOutcome::Cutoff
                } else if passed_qsearch {
                    ProbCutOutcome::ReducedSearchRejected
                } else {
                    ProbCutOutcome::QuiescenceRejected
                };
                sampler.record(board, history, trial, outcome);
            }
            if v >= pc_beta {
                #[cfg(feature = "tune")]
                if let Some(counters) = probcut {
                    counters[3].fetch_add(1, Ordering::Relaxed);
                }
                store_tt_for_search_pv(
                    state,
                    hash,
                    TtEntry {
                        score: score_to_tt(v, ply),
                        depth: (depth - 3).clamp(0, 255) as u8,
                        bound: Bound::Lower,
                        mv: Some(m),
                    },
                    tt_pv,
                );
                if let Some(c) = state.counters() {
                    c.exit(5);
                }
                diag(state, entry_depth, 5);
                study!(ProbCut, None, false, 0, 0);
                return if is_decisive(v) {
                    v
                } else {
                    v - (pc_beta - beta)
                };
            }
        }
        lists.2.clear();
    }

    // Small ProbCut on a TT lower bound well above beta.
    let pc2 = beta + p::V2_PC2_MARGIN();
    if p::V2_PROBCUT() != 0
        && excluded.is_none()
        && has_lower
        && tt_depth >= depth - 4
        && tt_score >= pc2
        && !is_decisive(beta)
        && !is_decisive(tt_score)
    {
        diag(state, entry_depth, 5);
        study!(SmallProbCut, None, false, 0, 0);
        return pc2;
    }

    let checks = CheckSquares::new(board);

    // Order in stages: the TT move, winning tactical moves, quiet moves
    // (scored only when the loop reaches them), losing tactical moves.
    let (list, quiet_list, bad_list) = lists;
    // Preserve eager losing-sort experiments and every other TT path. A
    // quiet hint exists only for the enabled non-PV staged path.
    let mut pending_tacticals = quiet_tt.is_some() && p::V2_EAGER_LOSING_SORT() == 0;
    let pawn_bucket = parent_pawn_history_bucket(board, corr.as_ref());
    let low_ply = (ply as usize) < LOW_PLIES;
    let mut first_sorted = 0;
    if let Some(t) = tt_move {
        list.push((
            i32::MAX,
            t,
            if is_tactical(board, t) { 4 } else { 0 },
            i32::MIN,
        ));
        first_sorted = 1;
    }
    for &m in moves {
        if Some(m) == tt_move {
            continue;
        }
        if is_tactical(board, m) {
            let s = p::V2_MVV_W() * victim_value(board, m) + d.capt_score(board, stm, m);
            if pending_tacticals {
                // Snapshot keys in the original order after ProbCut, before
                // the TT child can change this worker's capture-history table.
                list.push((s, m, 4, i32::MIN));
                continue;
            }
            // A capture of a piece worth at least the capturer cannot lose
            // the exchange: with a non-negative key it is a winning move
            // without computing the exchange (computed later only if needed).
            let (se, proven) = if s >= 0 && captures_up(board, m) {
                (i32::MIN, p::V2_SEE_BOUND_CACHE() != 0)
            } else {
                (see2(board, m), false)
            };
            let flags = 4 | if proven { 8 } else { 0 };
            if se == i32::MIN || se >= -s / p::V2_GOODCAP_DIV().max(1) {
                list.push((s, m, flags, se));
            } else {
                bad_list.push((s, m, flags, se));
            }
        } else {
            quiet_list.push(m);
        }
    }
    drop(buf);
    if !pending_tacticals {
        list[first_sorted..].sort_unstable_by_key(|&(k, _, _, _)| std::cmp::Reverse(k));
    }
    if p::V2_EAGER_LOSING_SORT() != 0 {
        bad_list.sort_unstable_by_key(|&(k, _, _, _)| std::cmp::Reverse(k));
    }
    diag(state, entry_depth, 7);
    if let Some(c) = state.counters() {
        c.loop_nodes[usize::from(tt_move.is_some())].fetch_add(1, Ordering::Relaxed);
        c.loop_by_window[usize::from(pv)].fetch_add(1, Ordering::Relaxed);
    }

    let mut best_value = -INF;
    let mut best_move: Option<Move> = None;
    let mut move_count: u32 = 0;
    let mut quiets: [Option<Move>; 32] = [None; 32];
    let mut nq = 0usize;
    let mut caps_tried: [Option<Move>; 32] = [None; 32];
    let mut nc = 0usize;
    let mut skip_quiets = false;
    let lmp_nodes = p::V2_LMP_NODES();
    let lmp_allowed = (!pv || lmp_nodes & 1 != 0) && (!in_check || lmp_nodes & 2 != 0);

    let mut stage = 0;
    let mut idx = 0;
    // The quiet moves occupy list[quiet_start..quiet_end] once scored.
    let (mut quiet_start, mut quiet_end) = (0, 0);
    // V2_SORT 1: the first quiet moves are picked one at a time (best
    // first, earlier on ties), the rest sorted stably when more are needed.
    let lazy_sort = p::V2_SORT() != 0;
    let (mut picks, mut tail_sorted) = (0u32, false);
    loop {
        // Resolve before testing list exhaustion: even zero winning captures,
        // zero captures or an excluded TT move must enter the original stages.
        if pending_tacticals && idx == 1 {
            pending_tacticals = false;
            finish_pending_tacticals(
                board,
                list,
                bad_list,
                p::V2_GOODCAP_DIV(),
                p::V2_SEE_BOUND_CACHE() != 0,
            );
        }
        if idx < quiet_end {
            if skip_quiets {
                // Every remaining quiet move would be counted and skipped.
                let n = if excluded.is_some() {
                    list[idx..quiet_end]
                        .iter()
                        .filter(|e| Some(e.1) != excluded)
                        .count()
                } else {
                    quiet_end - idx
                };
                move_count += n as u32;
                d.ss[i].move_count = move_count;
                #[cfg(feature = "tune")]
                if let Some(c) = state.counters() {
                    c.record_v2_move_pruning(V2MovePruning::LateMove, n as u64);
                }
                #[cfg(feature = "tune")]
                for e in &list[idx..quiet_end] {
                    if Some(e.1) != excluded {
                        study!(MoveCount, Some(e.1), e.2 & 3 == 2, move_count, 0);
                    }
                }
                idx = quiet_end;
                continue;
            }
            if lazy_sort && idx >= quiet_start && !tail_sorted {
                if picks < 4 {
                    let mut j = idx;
                    for k in idx + 1..quiet_end {
                        if list[k].0 > list[j].0 {
                            j = k;
                        }
                    }
                    list[idx..=j].rotate_right(1);
                    picks += 1;
                } else {
                    list[idx..quiet_end].sort_by_key(|&(k, _, _, _)| std::cmp::Reverse(k));
                    tail_sorted = true;
                }
            }
        }
        if idx == list.len() {
            match stage {
                0 => {
                    stage = 1;
                    if let Some(c) = state.counters() {
                        c.move_stages[0].fetch_add(1, Ordering::Relaxed);
                    }
                    if !skip_quiets {
                        if staged_generation {
                            let skip = p::SKIP_NONPROMO() != 0;
                            let quiet_hint = tt_move.filter(|_| quiet_tt.is_some());
                            generate_legal_v2_quiets_into(board, quiet_list, |m| {
                                Some(m) != quiet_hint && !(skip && useless_non_promotion(m, stm))
                            });
                            // A validated quiet TT move already set any_generated_move.
                            any_generated_move |= !quiet_list.is_empty();
                        }
                        // Generate/filter legal quiets above even when none will
                        // be searched: terminal detection still needs them.
                        // Their scores, check tags and SEE cannot be consumed
                        // when the first non-excluded quiet already reaches LMP.
                        if p::V2_QUIET_LMP_SKIP() != 0
                            && let Some(n) = dead_quiet_count(
                                quiet_list,
                                excluded,
                                move_count,
                                best_value,
                                lmp_allowed,
                                lmp_limit(depth, improving),
                            )
                        {
                            if n != 0 {
                                move_count += n;
                                d.ss[i].move_count = move_count;
                                skip_quiets = true;
                                if let Some(c) = state.counters() {
                                    c.move_stages[1].fetch_add(1, Ordering::Relaxed);
                                    #[cfg(feature = "tune")]
                                    c.record_v2_move_pruning(V2MovePruning::LateMove, u64::from(n));
                                }
                            }
                            continue;
                        }
                        // These references expire before searching a child or
                        // updating histories. Empty and dead batches prepare none.
                        let cont_rows = if p::V2_CONT_ROWS() != 0 && !quiet_list.is_empty() {
                            #[cfg(test)]
                            CONT_ROW_BATCHES.with(|batches| batches.set(batches.get() + 1));
                            Some(d.cont_rows(i, p::V2_DIAG() & 1 != 0))
                        } else {
                            None
                        };
                        let threats = (p::V2_QTO_PENALTY() > 0 || p::V2_QTO_ESCAPE() > 0)
                            .then(|| attacks_by_class(board, stm.flip()));
                        let start = list.len();
                        for &m in quiet_list.iter() {
                            let ft = ft_key(stm, m);
                            let pt = pt_key(stm, m);
                            let continuation = if let Some(rows) = &cont_rows {
                                rows.score(pt)
                            } else {
                                d.cont_score(i, pt)
                            };
                            let mut s = 2 * i32::from(d.main[ft]) + continuation;
                            if p::V2_DIAG() & 2 == 0 {
                                s += 2 * i32::from(d.pawn[pawn_bucket * PT_NB + pt as usize]);
                            }
                            if low_ply {
                                s += p::V2_LOWPLY_W() * i32::from(d.low[ply as usize * FT_NB + ft])
                                    / (1 + ply as i32);
                            }
                            let check = checks.gives_direct_check(m);
                            let no_see = p::V2_DIAG() & 8 != 0;
                            let se = if check && !no_see {
                                see2(board, m)
                            } else {
                                i32::MIN
                            };
                            if check
                                && p::V2_CHECK_BONUS() > 0
                                && (no_see || se >= -p::V2_CHECK_SEE())
                            {
                                s += p::V2_CHECK_BONUS();
                            }
                            if let Some(threats) = &threats {
                                s += threat_order(threats, m);
                            }
                            list.push((s, m, 1 + u8::from(check), se));
                        }
                        if let Some(c) = state.counters() {
                            c.move_stages[2]
                                .fetch_add((list.len() - start) as u64, Ordering::Relaxed);
                        }
                        #[cfg(feature = "tune")]
                        if excluded.is_none()
                            && let Some(sampler) =
                                state.counters().and_then(|c| c.quiet_samples.as_ref())
                        {
                            sampler.record(board, depth, |sfen| QuietSample {
                                sfen,
                                depth,
                                beta,
                                cut_node,
                                tt_move,
                                quiets: list[start..].iter().map(|&(s, m, _, _)| (m, s)).collect(),
                            });
                        }
                        if !lazy_sort {
                            partial_sort_quiets(&mut list[start..], depth);
                        }
                        quiet_start = start;
                        quiet_end = list.len();
                    } else if let Some(c) = state.counters() {
                        c.move_stages[1].fetch_add(1, Ordering::Relaxed);
                    }
                    continue;
                }
                1 => {
                    stage = 2;
                    // Losing tactical moves are searched only after every
                    // winning tactical and quiet move. Delay their ordering
                    // until this stage so beta cutoffs and pruned quiet stages
                    // do not pay for a sort whose result is never consumed.
                    // The saved keys and input order are unchanged, so nodes
                    // that reach this stage retain the exact move order.
                    if p::V2_EAGER_LOSING_SORT() == 0 {
                        bad_list.sort_unstable_by_key(|&(k, _, _, _)| std::cmp::Reverse(k));
                    }
                    if let Some(c) = state.counters() {
                        c.move_stages[3].fetch_add(1, Ordering::Relaxed);
                    }
                    list.extend_from_slice(bad_list);
                    continue;
                }
                _ => break,
            }
        }
        let (_, m, check_flag, see_cached) = list[idx];
        let see_below = |board: &Board, threshold| {
            see_floor(board, m) < threshold
                && see_below(
                    see_cached,
                    p::V2_SEE_BOUND_CACHE() != 0 && check_flag & 8 != 0,
                    threshold,
                    || !see2_at_least(board, m, threshold),
                )
        };
        idx += 1;
        if Some(m) == excluded {
            continue;
        }
        move_count += 1;
        d.ss[i].move_count = move_count;
        let tactical = check_flag & 4 != 0;
        // Move-count pruning first: skipped quiet moves (checks included)
        // need nothing else.
        if best_value > -MATE_BOUND {
            if lmp_allowed && move_count >= lmp_limit(depth, improving) {
                skip_quiets = true;
            }
            if !tactical && skip_quiets {
                #[cfg(feature = "tune")]
                if let Some(c) = state.counters() {
                    c.record_v2_move_pruning(V2MovePruning::LateMove, 1);
                }
                study!(MoveCount, Some(m), check_flag & 3 == 2, move_count, 0);
                continue;
            }
        }
        let capture = m.from.is_some() && board.piece_at(m.to).is_some();
        let pt = pt_key(stm, m);
        let ft = ft_key(stm, m);
        let gives_check = match check_flag & 3 {
            0 => checks.gives_direct_check(m),
            f => f == 2,
        };
        let mut new_depth = depth - 1;
        let mut r = base_reduction(&d.red, improving, depth, move_count);

        // Pruning at shallow depth.
        if best_value > -MATE_BOUND {
            // V2_SHAPE 1: PV-like nodes prune over a more reduced depth.
            let prune_r = r + if tt_pv && p::V2_SHAPE() & 1 != 0 {
                1000
            } else {
                0
            };
            let mut lmr_depth = new_depth - prune_r / 1024;
            #[cfg(all(test, feature = "tune"))]
            if !tactical
                && !gives_check
                && pv
                && p::V2_PVQ() != 0
                && pvq_test_observer::ACTIVE.load(Ordering::Relaxed)
            {
                // Mirror the first rejection in the OFF branch below, without
                // changing best_value, histories, the board or search control.
                // In-check quiet evasions can reach history/SEE; their futility
                // predicate remains disabled, exactly as in the real OFF path.
                let h = d.cont_at(i, 1, pt)
                    + d.cont_at(i, 2, pt)
                    + i32::from(d.pawn[pawn_bucket * PT_NB + pt as usize]);
                let shadow_depth =
                    lmr_depth + (h + 2 * i32::from(d.main[ft])) / p::V2_HIST_DIV().max(1);
                let rejection = pvq_test_observer::first_rejection(
                    h < -p::V2_HIST_PRUNE() * depth,
                    || {
                        if !in_check && static_eval != NO_EVAL && shadow_depth < 9 {
                            let fut = static_eval
                                + if best_value < static_eval - p::V2_FUT_GAP() {
                                    p::V2_FUT_BASE() + p::V2_FUT_NOBEST()
                                } else {
                                    p::V2_FUT_BASE()
                                }
                                + p::V2_FUT_PER() * shadow_depth;
                            fut <= alpha
                        } else {
                            false
                        }
                    },
                    || {
                        let ld = shadow_depth.max(0);
                        see_below(board, -p::V2_SEE_Q() * ld * ld)
                    },
                );
                pvq_test_observer::record(rejection);
            }
            if tactical || gives_check {
                let capt_hist = if tactical {
                    d.capt_score(board, stm, m)
                } else {
                    0
                };
                if !gives_check && lmr_depth < 7 && !in_check && static_eval != NO_EVAL {
                    let fut = static_eval
                        + p::V2_CFUT_BASE()
                        + p::V2_CFUT_PER() * lmr_depth
                        + victim_value(board, m)
                        + p::V2_CFUT_HIST() * capt_hist / 1024;
                    if fut <= alpha {
                        #[cfg(feature = "tune")]
                        if let Some(c) = state.counters() {
                            c.record_v2_move_pruning(V2MovePruning::TacticalFutility, 1);
                        }
                        study!(CaptureFutility, Some(m), gives_check, move_count, 0);
                        continue;
                    }
                }
                let see_hist = (capt_hist / 32).clamp(-150 * depth, 150 * depth);
                if (!gives_check || p::V2_CHK() & 1 == 0)
                    && (p::V2_SHAPE() & 2 == 0 || alpha >= 0)
                    && see_below(board, -p::V2_SEE_T() * depth - see_hist)
                {
                    #[cfg(feature = "tune")]
                    if let Some(c) = state.counters() {
                        c.record_v2_move_pruning(V2MovePruning::TacticalSee, 1);
                    }
                    study!(CaptureSee, Some(m), gives_check, move_count, 0);
                    continue;
                }
            } else if !(pv && p::V2_PVQ() != 0) {
                // V2_PVQ 1: quiet moves of PV nodes are not pruned by history,
                // futility or exchange.
                let mut h = d.cont_at(i, 1, pt)
                    + d.cont_at(i, 2, pt)
                    + i32::from(d.pawn[pawn_bucket * PT_NB + pt as usize]);
                if h < -p::V2_HIST_PRUNE() * depth {
                    #[cfg(feature = "tune")]
                    if let Some(c) = state.counters() {
                        c.record_v2_move_pruning(V2MovePruning::QuietHistory, 1);
                    }
                    study!(QuietHistory, Some(m), gives_check, move_count, 0);
                    continue;
                }
                h += 2 * i32::from(d.main[ft]);
                lmr_depth += h / p::V2_HIST_DIV().max(1);
                if !in_check && static_eval != NO_EVAL && lmr_depth < 9 {
                    let fut = static_eval
                        + if best_value < static_eval - p::V2_FUT_GAP() {
                            p::V2_FUT_BASE() + p::V2_FUT_NOBEST()
                        } else {
                            p::V2_FUT_BASE()
                        }
                        + p::V2_FUT_PER() * lmr_depth;
                    if fut <= alpha {
                        if best_value <= fut && !is_decisive(best_value) && !is_decisive(fut) {
                            best_value = fut;
                        }
                        #[cfg(feature = "tune")]
                        if let Some(c) = state.counters() {
                            c.record_v2_move_pruning(V2MovePruning::QuietFutility, 1);
                        }
                        study!(QuietFutility, Some(m), gives_check, move_count, 0);
                        continue;
                    }
                }
                let ld = lmr_depth.max(0);
                if see_below(board, -p::V2_SEE_Q() * ld * ld) {
                    #[cfg(feature = "tune")]
                    if let Some(c) = state.counters() {
                        c.record_v2_move_pruning(V2MovePruning::QuietSee, 1);
                    }
                    study!(QuietSee, Some(m), gives_check, move_count, 0);
                    continue;
                }
            }
        }

        // Extensions.
        let mut ext = 0;
        if Some(m) == tt_move
            && excluded.is_none()
            && depth >= 6
            && (ply as i32) < 2 * (depth + ply as i32).min(64)
            && has_lower
            && !is_decisive(tt_score)
            && tt_depth >= depth - 3
        {
            let sbeta = tt_score
                - (p::V2_SE_MARGIN() + p::V2_SE_TTPV() * i32::from(tt_pv && !pv)) * depth / 60;
            let sdepth = new_depth / 2;
            let saved = d.ss[i];
            d.ss[i].excluded = Some(m);
            let v = search(
                d,
                state,
                board,
                sbeta - 1,
                sbeta,
                sdepth,
                ply,
                cut_node,
                false,
                history,
            );
            d.ss[i] = saved;
            if state.budget.should_abort() {
                return 0;
            }
            #[cfg(feature = "tune")]
            if let Some(counters) = state.counters() {
                counters.v2_research.singular[0].fetch_add(1, Ordering::Relaxed);
            }
            if v < sbeta {
                let double_margin = p::V2_SE_DBL_PV() * i32::from(pv)
                    - p::V2_SE_DBL_QUIET() * i32::from(!tt_capture);
                let triple_margin = p::V2_SE_TRI_BASE() + p::V2_SE_TRI_PV() * i32::from(pv)
                    - p::V2_SE_TRI_QUIET() * i32::from(!tt_capture)
                    + p::V2_SE_TRI_TTPV() * i32::from(tt_pv);
                ext =
                    1 + i32::from(v < sbeta - double_margin) + i32::from(v < sbeta - triple_margin);
                #[cfg(feature = "tune")]
                if let Some(counters) = state.counters() {
                    counters.v2_research.singular[ext as usize].fetch_add(1, Ordering::Relaxed);
                }
                // The other moves of a node with a singular move go deeper too.
                if !pv && depth < 14 {
                    depth += 1;
                }
            } else if v >= beta && !is_decisive(v) {
                // Multi-cut: without the TT move the node still fails high.
                return v;
            } else if tt_score >= beta {
                ext = -3;
            } else if cut_node {
                ext = -2;
            }
        }
        new_depth += ext;

        // Read the histories before the move is played, after singular search
        // has made its final depth adjustment.
        let stat = if tactical {
            p::V2_MVV_W() * victim_value(board, m) + d.capt_score(board, stm, m)
                - p::V2_STAT_TACT_OFF()
        } else {
            2 * i32::from(d.main[ft]) + d.cont_at(i, 1, pt) + d.cont_at(i, 2, pt)
                - p::V2_STAT_QUIET_OFF()
        };

        // Play the move.
        if let Some(c) = state.counters() {
            c.searched_by_window[usize::from(pv)].fetch_add(1, Ordering::Relaxed);
            c.at_depth(entry_depth.max(0) as u32, 8);
        }
        d.ss[i].mv = Some(m);
        d.ss[i].pt = pt;
        d.ss[i].capture = capture;
        let (mut tok, child_check, child_history) = play_main(board, m, history);
        #[cfg(feature = "tune")]
        if let Some(c) = state.counters()
            && !pv
            && excluded.is_none()
            && move_count <= 4
            && depth >= 6
            && !is_decisive(beta)
            && child_history.outcome_at_current_position().is_none()
        {
            let counts = &c.v2_research.child_tt;
            counts[0].fetch_add(1, Ordering::Relaxed);
            if let Some(entry) = state.tt.probe(board.hash()) {
                counts[1].fetch_add(1, Ordering::Relaxed);
                if i32::from(entry.depth) >= depth - 1 {
                    counts[2].fetch_add(1, Ordering::Relaxed);
                    let score = score_from_tt(entry.score, ply + 1);
                    if matches!(entry.bound, Bound::Upper | Bound::Exact)
                        && !is_decisive(score)
                        && -score >= beta
                    {
                        counts[3].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        if let Some(c) = state.counters() {
            if move_count > 1 && child_check {
                c.searched_checks[usize::from(pv)].fetch_add(1, Ordering::Relaxed);
            }
            let kind = if move_count == 1 {
                0
            } else if capture {
                1
            } else if m.promote {
                2
            } else if child_check {
                if m.from.is_none() { 3 } else { 4 }
            } else if m.from.is_none() {
                5
            } else {
                6
            };
            c.record_move_kind(depth.max(0) as u32, in_check, kind);
        }
        d.ss[i + 1].in_check = child_check;
        d.ss[i + 1].excluded = None;

        let mut value;
        #[cfg(feature = "tune")]
        let mut failed_low = 0;
        if state.pruning.late_move_reduction && depth >= 2 && move_count > 1 {
            let all_node = !pv && !cut_node;
            // Nodes on (or once on) a principal variation are reduced much
            // less, expected cut nodes much more.
            if tt_pv {
                r -= p::V2_TTPV_R()
                    + if pv { p::V2_R_PV() } else { 0 }
                    + if tt_hit && tt_score > alpha {
                        p::V2_R_TTALPHA()
                    } else {
                        0
                    }
                    + if tt_depth >= depth {
                        p::V2_R_TTDEPTH() + if cut_node { p::V2_R_TTDEPTH_CUT() } else { 0 }
                    } else {
                        0
                    };
            }
            r += p::V2_LMR_MC_BASE() - p::V2_LMR_MC_PER() * move_count as i32;
            if cut_node {
                r += p::V2_CUT_R()
                    + if tt_move.is_none() {
                        p::V2_R_CUT_NOTT()
                    } else {
                        0
                    };
            }
            let shape = p::V2_SHAPE();
            if tt_capture && (!tactical || shape & 4 != 0) {
                r += if shape & 4 != 0 {
                    1050
                } else {
                    p::V2_R_TTCAPT()
                };
            }
            if shape & 4 != 0 {
                // V2_SHAPE 4: more reduction after several cutoffs among the
                // children, more at all-nodes in proportion.
                if d.ss[i + 1].cutoff_cnt > 1 {
                    r += 250
                        + if d.ss[i + 1].cutoff_cnt > 2 { 1120 } else { 0 }
                        + if all_node { 1040 } else { 0 };
                }
            } else if d.ss[i + 1].cutoff_cnt > 2 {
                r += p::V2_R_CUTOFFS() + if all_node { p::V2_R_CUTOFFS_ALL() } else { 0 };
            }
            if Some(m) == tt_move {
                r -= p::V2_LMR_TTMOVE();
            }
            r -= stat * p::V2_STAT_R() / 8192;
            if shape & 4 != 0 && all_node {
                r += r * 270 / (256 * depth + 260);
            }
            // V2_SHAPE 8: the reduced search of a PV node goes one ply deeper.
            let (lo, hi) = if shape & 8 != 0 {
                (1 + i32::from(pv), new_depth + 2 + i32::from(pv))
            } else {
                (
                    1,
                    new_depth + i32::from(!all_node) + i32::from(pv && best_move.is_none()),
                )
            };
            let mut dd = (new_depth - r / 1024 + if shape & 8 != 0 { i32::from(pv) } else { 0 })
                .clamp(lo.min(hi), hi.max(1));
            // V2_CHECK_R: a move that gives check is reduced at most this
            // many plies; V2_CAPT_LMR 0: tactical moves are not reduced.
            if child_check {
                dd = dd.max(new_depth - p::V2_CHECK_R());
                if p::V2_CONTACT_DROP_LMR() != 0
                    && m.from.is_none()
                    && dd < new_depth - 1
                    && contact_check_limits_king_mobility(board, m.to)
                {
                    dd = new_depth - 1;
                }
            }
            if tactical && p::V2_CAPT_LMR() == 0 {
                dd = dd.max(new_depth);
            }
            d.ss[i].reduction = new_depth - dd;
            if dd < new_depth
                && let Some(c) = state.counters()
            {
                c.research[0].fetch_add(1, Ordering::Relaxed);
            }
            value = -search_with_pending(
                d,
                state,
                board,
                -(alpha + 1),
                -alpha,
                dd,
                ply + 1,
                true,
                false,
                &child_history,
                tok.pending(),
            );
            d.ss[i].reduction = 0;
            #[cfg(feature = "tune")]
            if value <= alpha && dd < new_depth && !state.budget.should_abort() {
                failed_low = new_depth - dd;
            }
            if value > alpha && dd < new_depth {
                let deeper = value > best_value + p::V2_DEEPER_BASE() + 2 * new_depth;
                let shallower = value < best_value + p::V2_SHALLOWER();
                new_depth += i32::from(deeper) - i32::from(shallower);
                // An aborted child returns 0, which can look like a fail-high;
                // re-searching it would only tick the spent budget again.
                if new_depth > dd && !state.budget.should_abort() {
                    if let Some(c) = state.counters() {
                        c.research[1].fetch_add(1, Ordering::Relaxed);
                    }
                    value = -search_with_pending(
                        d,
                        state,
                        board,
                        -(alpha + 1),
                        -alpha,
                        new_depth,
                        ply + 1,
                        !cut_node,
                        false,
                        &child_history,
                        tok.pending(),
                    );
                }
                if !tactical {
                    let b = if value >= beta {
                        p::V2_RS_BONUS()
                    } else {
                        -p::V2_RS_MALUS()
                    };
                    d.update_cont(i, pt, b);
                }
            }
        } else if !pv || move_count > 1 {
            // The diagnostic opt-out covers the fallback probe too. Keep the
            // earlier reduction-derived shallow-pruning predicates unchanged.
            let nd = if state.pruning.late_move_reduction {
                if tt_move.is_none() {
                    r += p::V2_FULL_NOTT();
                }
                new_depth
                    - i32::from(r > p::V2_FULL_R1())
                    - i32::from(r > p::V2_FULL_R2() && new_depth > 2)
            } else {
                new_depth
            };
            #[cfg(test)]
            FALLBACK_DEPTH_OBSERVER.with(|observer| {
                if let Some(mut counts) = observer.get() {
                    counts[0] += 1;
                    counts[1] += u64::from(nd < new_depth);
                    observer.set(Some(counts));
                }
            });
            value = -search_with_pending(
                d,
                state,
                board,
                -(alpha + 1),
                -alpha,
                nd,
                ply + 1,
                !cut_node,
                false,
                &child_history,
                tok.pending(),
            );
        } else {
            value = -INF;
        }
        if pv && (move_count == 1 || value > alpha) && !state.budget.should_abort() {
            if move_count > 1
                && let Some(c) = state.counters()
            {
                c.research[2].fetch_add(1, Ordering::Relaxed);
            }
            let nd = if Some(m) == tt_move && tt_depth > 1 {
                new_depth.max(1)
            } else {
                new_depth
            };
            value = -search_with_pending(
                d,
                state,
                board,
                -beta,
                -alpha,
                nd,
                ply + 1,
                false,
                true,
                &child_history,
                tok.pending(),
            );
        }
        tok.undo(board);
        if state.budget.should_abort() {
            return 0;
        }
        #[cfg(feature = "tune")]
        if failed_low > 0 {
            study!(Lmr, Some(m), gives_check, move_count, failed_low);
        }

        if value > best_value {
            best_value = value;
            if value > alpha {
                best_move = Some(m);
                if value >= beta {
                    d.ss[i].cutoff_cnt += 1 + u32::from(ext < 2 || pv);
                    if let Some(c) = state.counters() {
                        c.record_cut(move_count as usize, !tactical, tt_move.is_some());
                        if let Some(t) = tt_move
                            && !is_tactical(board, t)
                        {
                            c.record_tt_quiet_cut(t == m, tt_bound, depth - tt_depth);
                        }
                    }
                    break;
                }
                alpha = value;
                if depth > 2 && depth < 14 && !is_decisive(value) {
                    depth -= 1;
                }
            }
        }
        if Some(m) != best_move {
            if tactical {
                if nc < 32 {
                    caps_tried[nc] = Some(m);
                    nc += 1;
                }
            } else if nq < 32 {
                quiets[nq] = Some(m);
                nq += 1;
            }
        }
    }

    if move_count == 0 {
        return if excluded.is_some() || any_generated_move {
            // Only the excluded move was legal.
            alpha
        } else {
            -(MATE_SCORE - ply as i32)
        };
    }

    // Learn from the result.
    if let Some(bm) = best_move {
        #[cfg(feature = "tune")]
        if let Some(c) = state.counters()
            && let Some(tt) = tt_move
        {
            c.v2_research.tt_move[usize::from(tt != bm)].fetch_add(1, Ordering::Relaxed);
        }
        let bonus = stat_bonus(depth);
        let malus = stat_malus(depth);
        if !is_tactical(board, bm) {
            d.update_quiet(i, ply as usize, stm, bm, pawn_bucket, bonus);
            for q in quiets[..nq].iter().flatten() {
                d.update_quiet(i, ply as usize, stm, *q, pawn_bucket, -malus);
            }
        } else {
            d.update_capture(board, stm, bm, bonus);
        }
        for c in caps_tried[..nc].iter().flatten() {
            d.update_capture(board, stm, *c, -malus);
        }
        // The opponent's quiet move that this one refuted early is penalised.
        if prior.mv.is_some() && prior.move_count <= 2 && !prior.capture && best_value >= beta {
            d.update_cont(i - 1, prior.pt, -malus / 2);
        }
    } else if let Some(pm) = prior.mv
        && !prior.capture
        && prior.pt != NO_PT
    {
        // The opponent's move that made this node fail low was good.
        let bonus = stat_bonus(depth) * if prior.move_count > 8 { 2 } else { 1 } / 2;
        d.update_cont(i - 1, prior.pt, bonus);
        gravity(&mut d.main[ft_key(stm.flip(), pm)], bonus / 2, MAIN_LIM);
    }

    // V2_FH_BLEND: a fail-high score is pulled toward beta, less so deeper.
    #[cfg(test)]
    let fh_blend_before = fh_blend_test_observer::before(best_value);
    #[cfg(test)]
    let mut fh_blend_applied = false;
    if p::V2_FH_BLEND() != 0
        && best_value >= beta
        && !is_decisive(best_value)
        && !is_decisive(beta)
        && !is_decisive(alpha)
    {
        best_value = (best_value * depth.max(1) + beta) / (depth.max(1) + 1);
        #[cfg(test)]
        {
            fh_blend_applied = true;
        }
    }
    #[cfg(test)]
    if let Some(old) = fh_blend_before {
        fh_blend_test_observer::after(old, best_value, alpha, beta, fh_blend_applied);
    }

    // A node failing low under a PV-like parent counts as PV-like.
    if best_value <= alpha && excluded.is_none() {
        d.ss[i].tt_pv = d.ss[i].tt_pv || (d.ss[i - 1].tt_pv && depth > 3);
    }
    let tt_pv = d.ss[i].tt_pv;
    if excluded.is_none() {
        let bound = if best_value >= beta {
            Bound::Lower
        } else if pv && best_move.is_some() {
            Bound::Exact
        } else {
            Bound::Upper
        };
        if bound == Bound::Upper
            && let Some(c) = state.counters()
        {
            c.fail_low_nodes.fetch_add(1, Ordering::Relaxed);
        }
        store_tt_for_search_pv(
            state,
            hash,
            TtEntry {
                score: score_to_tt(best_value, ply),
                depth: depth.clamp(0, 255) as u8,
                bound,
                mv: best_move,
            },
            tt_pv,
        );
        if let Some((keys, se)) = corr
            && !best_move.is_some_and(|m| is_tactical(board, m))
            && !is_decisive(best_value)
            && !(bound == Bound::Lower && best_value <= se)
            && !(bound == Bound::Upper && best_value >= se)
        {
            state
                .history
                .learn_correction(keys, best_value - se, depth.max(1) as u32);
            if p::V2_CORR_CONT_W() != 0 {
                let bonus = ((best_value - se) * depth.max(1) / p::CORR_RATE_DIV().max(1))
                    .clamp(-CORR_CONT_LIM / 4, CORR_CONT_LIM / 4);
                let k = d.corr_cont_key(i);
                gravity(&mut d.corr_cont[k], bonus, CORR_CONT_LIM);
            }
        }
    }
    best_value
}

#[cfg(test)]
#[path = "unit_v2.rs"]
mod tests;
