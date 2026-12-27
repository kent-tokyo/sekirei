//! Bounded capture ProbCut sampling for offline reference searches.

use std::collections::HashSet;
use std::sync::Mutex;

use super::{SearchDiagnostics, SearchHistory};
use crate::board::Board;
use crate::mv::Move;
use crate::sfen::PositionHistory;

/// Furthest stage reached by an observed capture ProbCut trial.
#[derive(Clone, Copy, Debug)]
pub enum ProbCutOutcome {
    /// Static exchange evaluation did not reach the margin.
    SeeRejected,
    /// Quiescence did not reach the threshold.
    QuiescenceRejected,
    /// Reduced-depth search did not reach the threshold.
    ReducedSearchRejected,
    /// The live search accepted the capture as a cutoff.
    Cutoff,
}

#[derive(Clone, Copy)]
pub(super) struct Trial {
    pub(super) mv: Move,
    pub(super) ply: u32,
    pub(super) depth: i32,
    pub(super) beta: i32,
    pub(super) threshold: i32,
    pub(super) improving: bool,
}

/// One observed candidate with sufficient state for independent replay.
pub struct ProbCutSample {
    /// Parent board, before trying the tactical move.
    pub board: Board,
    /// Game history and the legal search path to the parent.
    pub history: PositionHistory,
    /// Move tested for cutoff.
    pub mv: Move,
    /// Live parent search depth. The reduced parent-equivalent depth is three
    /// plies lower, since the actual reduced call searches the child.
    pub depth: u32,
    /// Original parent beta, from the parent's perspective.
    pub beta: i32,
    /// Parent beta with the current ProbCut margin applied.
    pub threshold: i32,
    /// Whether the live search classified this parent as improving.
    pub improving: bool,
    /// Result of the live trial.
    pub outcome: ProbCutOutcome,
}

struct Samples {
    trials: HashSet<(u64, u32, i32, i32, bool)>,
    values: Vec<ProbCutSample>,
    by_depth: Vec<usize>,
}

pub(super) struct ProbCutSampler {
    samples_per_depth: usize,
    samples: Mutex<Samples>,
}

impl ProbCutSampler {
    pub(super) fn record(
        &self,
        board: &Board,
        history: &SearchHistory<'_>,
        trial: Trial,
        outcome: ProbCutOutcome,
    ) {
        let hash = board.hash();
        // Selection depends on the position and move. Keep a quota per
        // depth so the first iterations cannot fill the whole observer.
        let key = hash ^ u64::from(trial.mv.raw()).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if key >> 61 != 0 {
            return;
        }
        let Ok(mut samples) = self.samples.lock() else {
            return;
        };
        let depth = trial.depth as usize;
        if samples
            .by_depth
            .get(depth)
            .is_none_or(|&count| count >= self.samples_per_depth)
        {
            return;
        }
        let mut line = Vec::new();
        let mut frame = Some(history);
        while let Some(node) = frame {
            line.extend(node.entry);
            frame = node.parent;
        }
        // Null moves have no history frame and cannot be replayed as part of
        // an ordinary legal game. The hash also checks the recorded endpoint.
        if line.len() != trial.ply as usize
            || line.first().is_none_or(|entry| entry.hash != hash)
            || !samples.trials.insert((
                hash,
                trial.mv.raw(),
                trial.depth,
                trial.beta,
                trial.improving,
            ))
        {
            return;
        }
        let mut full_history = history.game.clone();
        for entry in line.into_iter().rev() {
            full_history.push_after_move(
                entry.hash,
                entry.mover.expect("search moves record their mover"),
                entry.gave_check,
            );
        }
        samples.by_depth[depth] += 1;
        samples.values.push(ProbCutSample {
            board: board.clone(),
            history: full_history,
            mv: trial.mv,
            depth: trial.depth as u32,
            beta: trial.beta,
            threshold: trial.threshold,
            improving: trial.improving,
            outcome,
        });
    }
}

impl SearchDiagnostics {
    /// Capture a bounded number of observations per remaining search depth.
    pub fn with_probcut_samples(mut self, max_depth: u8, samples_per_depth: u8) -> Self {
        self.probcut_samples = Some(ProbCutSampler {
            samples_per_depth: usize::from(samples_per_depth),
            samples: Mutex::new(Samples {
                trials: HashSet::new(),
                values: Vec::new(),
                by_depth: vec![0; usize::from(max_depth) + 1],
            }),
        });
        self
    }

    /// Move collected samples out of the observer for offline validation.
    /// Use a fresh observer to collect samples for another root.
    pub fn take_probcut_samples(&self) -> Vec<ProbCutSample> {
        self.probcut_samples
            .as_ref()
            .and_then(|sampler| sampler.samples.lock().ok())
            .map(|mut samples| std::mem::take(&mut samples.values))
            .unwrap_or_default()
    }
}
