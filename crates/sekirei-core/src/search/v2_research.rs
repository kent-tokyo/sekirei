//! Counters compiled only for search experiments.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use crate::mv::Move;
use crate::sfen::move_to_usi;

#[derive(Default)]
pub(super) struct V2Research {
    pub(super) tt_move: [AtomicU64; 2],
    pub(super) singular: [AtomicU64; 4],
    pub(super) probcut: [AtomicU64; 4],
    pub(super) child_tt: [AtomicU64; 4],
    root_move_nodes: Mutex<HashMap<(u32, u32), (Move, u64)>>,
    /// Filled only after `SearchDiagnostics::with_root_passes`.
    pub(super) root_passes: Option<Mutex<Vec<RootPass>>>,
}

/// One pass over the root moves: an iteration, or its repetition with a wider
/// aspiration window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootPass {
    /// Iteration depth.
    pub depth: u32,
    /// Lower end of the root window.
    pub alpha: i32,
    /// Upper end of the root window.
    pub beta: i32,
    /// Root moves in search order, after the root mate-safety filter.
    pub order: Vec<Move>,
    /// Length of the prefix of `order` whose searches finished.
    pub searched: usize,
    /// Last move that raised alpha, if any.
    pub best_move: Option<Move>,
    /// Final alpha.
    pub score: i32,
    /// Nodes of the whole search at the end of this pass.
    pub nodes: u64,
    /// Time since the search started.
    pub elapsed: Duration,
    /// Whether the budget ran out during this pass.
    pub aborted: bool,
}

/// SEARCH_V2 observations accumulated by one diagnostic observer.
#[derive(Debug, Default)]
pub struct V2ResearchSnapshot {
    /// Completed results with a legal TT move: agreement, disagreement.
    pub tt_move: [u64; 2],
    /// Completed excluded-move probes, then extensions of one, two and three plies.
    pub singular: [u64; 4],
    /// Eligible nodes, quiescence probes, reduced-depth probes and cutoffs.
    /// These counts are for capture ProbCut.
    pub probcut: [u64; 4],
    /// Visited-child queries, hits, hits with sufficient depth, and usable
    /// bounds that would cut at the parent. Eligibility uses the first four
    /// ordered moves, non-PV nodes of depth six or more, and ordinary scores.
    pub child_tt: [u64; 4],
    /// Depth, USI move, and cumulative nodes across root search passes at
    /// that depth. Includes aspiration retries and partial work before abort.
    pub root_move_nodes: Vec<(u32, String, u64)>,
}

impl V2Research {
    pub(super) fn record_root_move(&self, depth: u32, mv: Move, nodes: u64) {
        if let Ok(mut counts) = self.root_move_nodes.lock() {
            counts.entry((depth, mv.raw())).or_insert((mv, 0)).1 += nodes;
        }
    }

    pub(super) fn record_root_pass(&self, pass: impl FnOnce() -> RootPass) {
        if let Some(Ok(mut passes)) = self.root_passes.as_ref().map(Mutex::lock) {
            passes.push(pass());
        }
    }

    pub(super) fn snapshot(&self) -> V2ResearchSnapshot {
        let mut root_move_nodes = self
            .root_move_nodes
            .lock()
            .map(|counts| {
                counts
                    .iter()
                    .map(|(&(depth, _), &(mv, nodes))| (depth, move_to_usi(mv), nodes))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        root_move_nodes.sort_unstable();
        V2ResearchSnapshot {
            tt_move: self.tt_move.each_ref().map(|counter| counter.load(Relaxed)),
            singular: self
                .singular
                .each_ref()
                .map(|counter| counter.load(Relaxed)),
            probcut: self.probcut.each_ref().map(|counter| counter.load(Relaxed)),
            child_tt: self
                .child_tt
                .each_ref()
                .map(|counter| counter.load(Relaxed)),
            root_move_nodes,
        }
    }
}
