//! Comparing root moves by separate searches.

use sekirei_core::board::Board;
use sekirei_core::mv::Move;
use sekirei_core::search::{MATE_SCORE, SearchInfo};
use sekirei_core::sfen::{PositionHistory, move_to_usi};

use super::arena::{limits, new_searcher};
use super::support::position;

/// The score, unless no iteration finished or it is a mate.
fn cp(info: &SearchInfo) -> Option<i32> {
    (info.depth > 0 && info.score.abs() < MATE_SCORE - 1000).then_some(info.score)
}

/// A position whose moves are searched one at a time with empty tables.
pub struct Root<'a> {
    pub moves: &'a [String],
    pub board: Board,
    pub history: PositionHistory,
}

impl Root<'_> {
    fn alone(&self, mv: Move, max_depth: u32, nodes: u64) -> SearchInfo {
        let mut config = limits(nodes);
        config.max_depth = max_depth.min(config.max_depth);
        new_searcher().search_root_move_with_history(
            &mut self.board.clone(),
            config,
            mv,
            &self.history,
        )
    }

    /// Value of `other` minus that of `mv` at the depth both reach.
    pub fn gap(&self, mv: Move, other: Move, nodes: u64) -> Option<i32> {
        let found = [other, mv].map(|m| (m, self.alone(m, u32::MAX, nodes)));
        let depth = found[0].1.depth.min(found[1].1.depth);
        let [other, own] = found.map(|(m, info)| {
            if info.depth == depth {
                cp(&info)
            } else {
                cp(&self.alone(m, depth, nodes))
            }
        });
        Some(other? - own?)
    }

    /// Value of `mv` after the best of the opponent's replies.
    pub fn after_replies(&self, mv: Move, replies: u32, nodes: u64) -> Option<i32> {
        let mut moves = self.moves.to_vec();
        moves.push(move_to_usi(mv));
        let (mut board, history) = position(&moves);
        let mut config = limits(nodes);
        config.multi_pv = replies;
        let (_, lines) =
            new_searcher().search_multi_pv_with_history_trace(&mut board, config, &history);
        let best = lines.last()?.candidates.iter().map(|c| c.score).max()?;
        (best.abs() < MATE_SCORE - 1000).then_some(-best)
    }
}
