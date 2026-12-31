//! Bounded sampling of the live order of quiet moves for offline comparison
//! with another order.

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::SearchDiagnostics;
use super::rfp_study::mix;
use crate::board::Board;
use crate::mv::Move;
use crate::sfen::board_to_sfen;

/// A node that reached its quiet moves: no winning capture and no TT move
/// ended it before.
#[derive(Clone, Debug)]
pub struct QuietSample {
    /// The position, without its history.
    pub sfen: String,
    /// Remaining depth.
    pub depth: i32,
    /// Search window, upper end, in centipawns from the side to move.
    pub beta: i32,
    /// Expected cut node.
    pub cut_node: bool,
    /// The TT move, which was searched already.
    pub tt_move: Option<Move>,
    /// Every other quiet move with the key the search orders it by, best
    /// first. Equal keys keep the order of generation.
    pub quiets: Vec<(Move, i32)>,
}

type Kept = BTreeMap<(u64, u64), QuietSample>;

pub(super) struct QuietSampler {
    per_depth: usize,
    seed: u64,
    // Per depth, the samples with the lowest priorities.
    kept: Mutex<Vec<Kept>>,
}

impl QuietSampler {
    /// Keep the first visit of the position at this depth if its seeded
    /// priority is among the lowest of the depth.
    pub(super) fn record(
        &self,
        board: &Board,
        depth: i32,
        sample: impl FnOnce(String) -> QuietSample,
    ) {
        let Ok(mut kept) = self.kept.lock() else {
            return;
        };
        let Some(kept) = usize::try_from(depth).ok().and_then(|d| kept.get_mut(d)) else {
            return;
        };
        let key = (mix(board.hash() ^ self.seed), board.hash());
        if self.per_depth == 0 || kept.contains_key(&key) {
            return;
        }
        if kept.len() >= self.per_depth {
            if kept.last_key_value().is_none_or(|(last, _)| key > *last) {
                return;
            }
            kept.pop_last();
        }
        let mut sample = sample(board_to_sfen(board));
        sample.quiets.sort_by_key(|&(_, s)| std::cmp::Reverse(s));
        kept.insert(key, sample);
    }
}

impl SearchDiagnostics {
    /// Sample at most `per_depth` nodes that reach their quiet moves at each
    /// remaining depth up to `max_depth`. The same seed and search give the
    /// same samples.
    pub fn with_quiet_samples(mut self, max_depth: u8, per_depth: u8, seed: u64) -> Self {
        self.quiet_samples = Some(QuietSampler {
            per_depth: usize::from(per_depth),
            seed: mix(seed),
            kept: Mutex::new(vec![BTreeMap::new(); usize::from(max_depth) + 1]),
        });
        self
    }

    /// The samples by depth; read them after the search has stopped.
    pub fn quiet_samples(&self) -> Vec<QuietSample> {
        self.quiet_samples
            .as_ref()
            .and_then(|sampler| sampler.kept.lock().ok())
            .map(|kept| kept.iter().flat_map(|k| k.values().cloned()).collect())
            .unwrap_or_default()
    }
}
