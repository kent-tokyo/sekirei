//! Bounded sampling of SEARCH_V2's pruning decisions other than RFP, so that
//! an independent, deeper search can check each of them.

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::eval_samples::replay_line;
use super::rfp_study::mix;
use super::{SearchDiagnostics, SearchHistory};
use crate::board::Board;
use crate::mv::Move;
use crate::sfen::{PositionHistoryEntry, board_to_sfen, move_to_usi};

/// Pruning decisions. A node decision claims a bound on the node; a move
/// decision claims the move does not beat alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PruneKind {
    /// Razoring returned a fail low.
    Razor,
    /// Null move pruning returned a fail high.
    NullMove,
    /// ProbCut returned a fail high.
    ProbCut,
    /// Small ProbCut on the TT bound alone.
    SmallProbCut,
    /// Quiescence stood pat on a fail high.
    QsStandPat,
    /// Late move count skipped a quiet move.
    MoveCount,
    /// Futility skipped a capture or promotion.
    CaptureFutility,
    /// Exchange value skipped a capture or check.
    CaptureSee,
    /// History skipped a quiet move.
    QuietHistory,
    /// Futility skipped a quiet move.
    QuietFutility,
    /// Exchange value skipped a quiet move.
    QuietSee,
    /// A reduced search failed low, with no re-search.
    Lmr,
}

impl PruneKind {
    /// Every kind, in declaration order.
    pub const ALL: [Self; 12] = [
        Self::Razor,
        Self::NullMove,
        Self::ProbCut,
        Self::SmallProbCut,
        Self::QsStandPat,
        Self::MoveCount,
        Self::CaptureFutility,
        Self::CaptureSee,
        Self::QuietHistory,
        Self::QuietFutility,
        Self::QuietSee,
        Self::Lmr,
    ];
    /// Short name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Razor => "razor",
            Self::NullMove => "nmp",
            Self::ProbCut => "probcut",
            Self::SmallProbCut => "probcut2",
            Self::QsStandPat => "qs_standpat",
            Self::MoveCount => "lmp",
            Self::CaptureFutility => "cfut",
            Self::CaptureSee => "tsee",
            Self::QuietHistory => "qhist",
            Self::QuietFutility => "qfut",
            Self::QuietSee => "qsee",
            Self::Lmr => "lmr",
        }
    }
}

/// One decision, as the live search had it. Scores are in centipawns from the
/// side to move of the node that decided.
#[derive(Clone, Copy, Debug)]
pub struct PruneCut {
    /// Which pruning.
    pub kind: PruneKind,
    /// Distance from the search root.
    pub ply: u32,
    /// Remaining depth of the node.
    pub depth: i32,
    /// Search window, lower end.
    pub alpha: i32,
    /// Search window, upper end.
    pub beta: i32,
    /// Evaluator output, or `i32::MIN` if none.
    pub raw_eval: i32,
    /// After correction history, or `i32::MIN` if none.
    pub corrected_eval: i32,
    /// Expected cut node.
    pub cut_node: bool,
    /// The corrected evaluation rose over the last own move.
    pub improving: bool,
    /// The node had a TT entry.
    pub tt_hit: bool,
    /// Depth of the TT entry, or 0.
    pub tt_depth: i32,
    /// The node is in check.
    pub in_check: bool,
    /// For a move decision: the move gives check.
    pub gives_check: bool,
    /// For a move decision: move count.
    pub move_count: u32,
    /// For LMR: plies reduced.
    pub reduction: i32,
}

/// One sampled decision with what is needed to rebuild it from the root.
#[derive(Clone, Debug)]
pub struct PruneSample {
    /// Position of the deciding node.
    pub sfen: String,
    /// Positions after the root on the way there.
    pub line: Vec<PositionHistoryEntry>,
    /// The pruned or reduced move.
    pub mv: Option<Move>,
    /// The values the decision used.
    pub cut: PruneCut,
}

impl PruneSample {
    /// The moves from `root` to the deciding node, checked against the
    /// recorded hashes. `None` if they do not match.
    pub fn replay_moves(&self, root: &Board) -> Option<Vec<Move>> {
        replay_line(root, &self.line, self.cut.ply, &self.sfen)
    }
}

/// What one observer collected.
#[derive(Clone, Debug, Default)]
pub struct PruneSamples {
    /// Samples by kind.
    pub samples: Vec<PruneSample>,
    /// Decisions by kind (the order of [`PruneKind::ALL`]), repeated visits
    /// included.
    pub events: Vec<u64>,
}

struct State {
    kept: Vec<BTreeMap<u64, PruneSample>>,
    events: Vec<u64>,
}

pub(super) struct PruneSampler {
    per_kind: usize,
    seed: u64,
    state: Mutex<State>,
}

impl PruneSampler {
    /// Keep the decision if its seeded priority is among the lowest of its
    /// kind: a uniform choice among distinct (position, move, depth, window)
    /// decisions, in bounded memory.
    pub(super) fn record(
        &self,
        board: &Board,
        history: &SearchHistory<'_>,
        mv: Option<Move>,
        cut: PruneCut,
    ) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let mut plies = 0;
        let mut frame = Some(history);
        while let Some(node) = frame {
            plies += u32::from(node.entry.is_some());
            frame = node.parent;
        }
        // Null moves leave no history entry, so such nodes cannot be rebuilt.
        if plies != cut.ply {
            return;
        }
        let k = cut.kind as usize;
        state.events[k] += 1;
        let mut key = mix(board.hash() ^ self.seed);
        if let Some(m) = mv {
            for b in move_to_usi(m).bytes() {
                key = mix(key ^ u64::from(b));
            }
        }
        key = mix(key
            ^ (u64::from(cut.depth as u32) << 40)
            ^ (u64::from(cut.alpha as u32) << 8)
            ^ u64::from(cut.beta as u32));
        let kept = &mut state.kept[k];
        if kept.contains_key(&key) {
            return;
        }
        if kept.len() >= self.per_kind {
            if kept.last_key_value().is_none_or(|(last, _)| key > *last) {
                return;
            }
            kept.pop_last();
        }
        let mut line = Vec::new();
        let mut frame = Some(history);
        while let Some(node) = frame {
            line.extend(node.entry);
            frame = node.parent;
        }
        line.reverse();
        kept.insert(
            key,
            PruneSample {
                sfen: board_to_sfen(board),
                line,
                mv,
                cut,
            },
        );
    }
}

impl SearchDiagnostics {
    /// Sample at most `per_kind` pruning decisions of each kind. The same
    /// seed and search give the same samples.
    pub fn with_prune_samples(mut self, per_kind: u8, seed: u64) -> Self {
        let n = PruneKind::ALL.len();
        self.prune_samples = Some(PruneSampler {
            per_kind: usize::from(per_kind),
            seed: mix(seed),
            state: Mutex::new(State {
                kept: vec![BTreeMap::new(); n],
                events: vec![0; n],
            }),
        });
        self
    }

    /// Copy what the observer collected; read it after the search has stopped.
    pub fn prune_samples(&self) -> PruneSamples {
        self.prune_samples
            .as_ref()
            .and_then(|sampler| sampler.state.lock().ok())
            .map(|state| PruneSamples {
                samples: state
                    .kept
                    .iter()
                    .flat_map(|kept| kept.values().cloned())
                    .collect(),
                events: state.events.clone(),
            })
            .unwrap_or_default()
    }
}
