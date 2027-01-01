//! Bounded sampling of reverse futility pruning cutoffs for offline
//! verification by an independent, deeper search.

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::eval_samples::replay_line;
use super::{SearchDiagnostics, SearchHistory};
use crate::board::Board;
use crate::mv::Move;
use crate::sfen::{PositionHistoryEntry, board_to_sfen};

/// The values one RFP cutoff used, as the live search had them. Scores are in
/// centipawns from the side to move.
#[derive(Clone, Copy, Debug)]
pub struct RfpCut {
    /// Distance from the search root.
    pub ply: u32,
    /// Remaining depth at the cutoff, after internal depth adjustments.
    pub depth: i32,
    /// Remaining depth the parent asked for.
    pub entry_depth: i32,
    /// Search window, lower end.
    pub alpha: i32,
    /// Search window, upper end.
    pub beta: i32,
    /// Evaluator output.
    pub raw_eval: i32,
    /// After correction history.
    pub corrected_eval: i32,
    /// After a usable TT bound: the value RFP compared.
    pub eval: i32,
    /// Margin RFP subtracted from `eval`.
    pub margin: i32,
    /// The corrected evaluation rose over the last own move.
    pub improving: bool,
    /// The opponent's evaluation fell over their last move.
    pub opponent_worsening: bool,
    /// Expected cut node.
    pub cut_node: bool,
    /// The node had a TT entry.
    pub tt_hit: bool,
    /// Its TT move is a capture or promotion; RFP skips other TT moves.
    pub tt_capture: bool,
    /// Score RFP returned, drawn toward beta.
    pub returned: i32,
}

/// One sampled cutoff with what is needed to rebuild it from the root.
#[derive(Clone, Debug)]
pub struct RfpSample {
    /// Position RFP cut.
    pub sfen: String,
    /// Positions after the root on the way there.
    pub line: Vec<PositionHistoryEntry>,
    /// The values RFP used on the first retained visit.
    pub cut: RfpCut,
    /// Later cutoffs of the same position, depth and beta.
    pub revisits: u32,
}

impl RfpSample {
    /// The moves from `root` to the sample, checked against the recorded
    /// hashes, checks and final position. `None` if they do not match.
    pub fn replay_moves(&self, root: &Board) -> Option<Vec<Move>> {
        replay_line(root, &self.line, self.cut.ply, &self.sfen)
    }
}

/// What one observer collected.
#[derive(Clone, Debug, Default)]
pub struct RfpSamples {
    /// Samples by depth, then in selection order.
    pub samples: Vec<RfpSample>,
    /// Replayable cutoffs by depth, repeated visits included.
    pub events_by_depth: Vec<u64>,
    /// Cutoffs below a null move, which no legal game reaches; not sampled.
    pub below_null_move: u64,
}

struct State {
    // Per depth, the samples with the lowest priorities.
    kept: Vec<BTreeMap<(u64, u64, i32), RfpSample>>,
    events: Vec<u64>,
    below_null_move: u64,
}

pub(super) struct RfpSampler {
    per_depth: usize,
    seed: u64,
    state: Mutex<State>,
}

/// `V2_RFP_DEPTH` is at most 16.
const EVENT_DEPTHS: usize = 17;

/// SplitMix64 finalizer.
pub(super) fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl RfpSampler {
    /// Keep the cutoff if its seeded priority is among the lowest of its
    /// depth. That is a uniform choice among distinct (position, depth, beta)
    /// cutoffs, whenever in the search they occur, in bounded memory.
    pub(super) fn record(&self, board: &Board, history: &SearchHistory<'_>, cut: RfpCut) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let mut plies = 0;
        let mut frame = Some(history);
        while let Some(node) = frame {
            plies += u32::from(node.entry.is_some());
            frame = node.parent;
        }
        // Null moves leave no history entry.
        if plies != cut.ply {
            state.below_null_move += 1;
            return;
        }
        let depth = cut.depth.max(0) as usize;
        let last = state.events.len() - 1;
        state.events[depth.min(last)] += 1;
        if depth >= state.kept.len() {
            return;
        }
        let hash = board.hash();
        let stratum = (depth as u64) << 32 | u64::from(cut.beta as u32);
        let key = (mix(mix(hash ^ self.seed) ^ stratum), hash, cut.beta);
        let kept = &mut state.kept[depth];
        if let Some(sample) = kept.get_mut(&key) {
            sample.revisits += 1;
            return;
        }
        if kept.len() >= self.per_depth {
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
            RfpSample {
                sfen: board_to_sfen(board),
                line,
                cut,
                revisits: 0,
            },
        );
    }
}

impl SearchDiagnostics {
    /// Sample at most `per_depth` RFP cutoffs at each remaining depth up to
    /// `max_depth`. The same seed and search give the same samples.
    pub fn with_rfp_samples(mut self, max_depth: u8, per_depth: u8, seed: u64) -> Self {
        self.rfp_samples = Some(RfpSampler {
            per_depth: usize::from(per_depth),
            seed: mix(seed),
            state: Mutex::new(State {
                kept: vec![BTreeMap::new(); usize::from(max_depth) + 1],
                events: vec![0; EVENT_DEPTHS],
                below_null_move: 0,
            }),
        });
        self
    }

    /// Copy what the observer collected; read it after the search has stopped.
    pub fn rfp_samples(&self) -> RfpSamples {
        self.rfp_samples
            .as_ref()
            .and_then(|sampler| sampler.state.lock().ok())
            .map(|state| RfpSamples {
                samples: state
                    .kept
                    .iter()
                    .flat_map(|kept| kept.values().cloned())
                    .collect(),
                events_by_depth: state.events.clone(),
                below_null_move: state.below_null_move,
            })
            .unwrap_or_default()
    }
}
