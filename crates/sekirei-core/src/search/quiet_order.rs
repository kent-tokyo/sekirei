//! A small linear model for ordering quiet moves in the first plies.

use crate::{board::Board, mv::Move, piece::PieceKind, square::Square};

const DISTANCES: usize = 10;
const PIECE_SLOTS: usize = PieceKind::COUNT + 7;

/// Number of signed integer weights in a v1 quiet-order model.
pub const QUIET_ORDER_WEIGHTS: usize = PIECE_SLOTS + 4 * DISTANCES;
const HEADER: &str = "sekirei-quiet-order-v1";

/// Indices for a move's piece, its destination's distance to its own king,
/// and the destination's distance to the opposing king. Drops use their own
/// piece and distance weights. The move must be legal on this board.
pub fn feature_indices(board: &Board, mv: Move) -> [usize; 3] {
    let drop_offset = usize::from(mv.from.is_none());
    let stm = board.side_to_move;
    let distance = |king: Option<Square>| {
        king.map_or(9, |sq| {
            usize::from(
                mv.to
                    .file_0()
                    .abs_diff(sq.file_0())
                    .max(mv.to.rank_0().abs_diff(sq.rank_0())),
            )
        })
    };
    [
        drop_offset * PieceKind::COUNT + mv.piece_kind.index(),
        PIECE_SLOTS + drop_offset * DISTANCES + distance(board.king_square(stm)),
        PIECE_SLOTS + (2 + drop_offset) * DISTANCES + distance(board.king_square(stm.flip())),
    ]
}

/// Immutable model fitted from self-search candidate moves.
pub struct QuietOrderModel {
    weights: [i16; QUIET_ORDER_WEIGHTS],
}

impl QuietOrderModel {
    /// Read the v1 header and exactly 61 signed 16-bit integer weights.
    pub fn parse(text: &str) -> Result<Self, &'static str> {
        let mut words = text.split_whitespace();
        if words.next() != Some(HEADER) {
            return Err("expected sekirei-quiet-order-v1");
        }
        let mut weights = [0; QUIET_ORDER_WEIGHTS];
        for weight in &mut weights {
            *weight = words
                .next()
                .and_then(|value| value.parse().ok())
                .ok_or("missing or invalid quiet-order weight")?;
        }
        if words.next().is_some() {
            return Err("extra quiet-order weights");
        }
        Ok(Self { weights })
    }

    /// An additive search-history bonus measured in existing history units.
    pub(super) fn bonus(&self, board: &Board, mv: Move) -> i32 {
        feature_indices(board, mv)
            .into_iter()
            .map(|index| i32::from(self.weights[index]))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfen::move_from_usi;

    #[test]
    fn weights_validate_and_drops_use_distinct_slots() {
        let board = Board::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b P 1").unwrap();
        let drop = move_from_usi("P*5d", &board).unwrap();
        assert_eq!(feature_indices(&board, drop), [14, 36, 54]);

        let mut file = format!("{HEADER} {}", "0 ".repeat(QUIET_ORDER_WEIGHTS));
        assert_eq!(
            QuietOrderModel::parse(&file).unwrap().bonus(&board, drop),
            0
        );
        file.push('1');
        assert!(QuietOrderModel::parse(&file).is_err());
        assert!(QuietOrderModel::parse(HEADER).is_err());
    }
    #[test]
    fn search_root_keys_add_the_model_to_quiet_scores() {
        use crate::search::Searcher;
        use crate::tt::Tt;
        use std::sync::Arc;

        let mut board = Board::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b P 1").unwrap();
        let drop = move_from_usi("P*5d", &board).unwrap();
        let searcher = Searcher::new(Tt::new(1));
        let base = searcher.initial_v2_quiet_scores(&mut board);
        let mut weights = [0; QUIET_ORDER_WEIGHTS];
        weights[14] = 123;
        searcher.set_quiet_order_model(Arc::new(QuietOrderModel { weights }));
        let learned = searcher.initial_v2_quiet_scores(&mut board);
        assert_eq!(base.len(), learned.len());
        assert!(learned.iter().any(|(mv, _)| *mv == drop));
        for ((before, base_key), (after, learned_key)) in base.into_iter().zip(learned) {
            assert_eq!(before, after);
            assert_eq!(
                learned_key - base_key,
                if before.from.is_none() { 123 } else { 0 }
            );
        }
    }

    #[test]
    fn root_diagnostics_distinguish_changed_and_reused_orders() {
        use crate::search::{SearchConfig, SearchDiagnostics, Searcher, on_search_stack};
        use crate::tt::Tt;
        use std::sync::Arc;

        on_search_stack(|| {
            let mut board = Board::startpos();
            let diagnostics =
                Arc::new(SearchDiagnostics::counters_only().with_quiet_root_order_comparison());
            let searcher = Searcher::with_diagnostics(Tt::new(1), diagnostics.clone());
            let mut quiet = searcher.initial_v2_quiet_scores(&mut board);
            quiet.sort_by_key(|(_, key)| std::cmp::Reverse(*key));
            let mut weights = [0; QUIET_ORDER_WEIGHTS];
            weights[quiet[0].0.piece_kind.index()] = -30000;
            searcher.set_quiet_order_model(Arc::new(QuietOrderModel { weights }));
            let info = searcher.search(
                &mut board,
                SearchConfig {
                    max_depth: 3,
                    node_limit: Some(4096),
                    ..SearchConfig::default()
                },
            );
            assert!(info.depth >= 2);
            let [compared, changed, reused] = diagnostics.quiet_root_order_counts();
            assert!(compared > 0 && changed > 0 && changed <= compared);
            assert!(reused > 0);
        });
    }
}
