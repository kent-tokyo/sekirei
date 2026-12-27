//! Experimental integer residual using attacks on squares around each king.

use std::sync::OnceLock;

use crate::board::Board;
use crate::color::Color;
use crate::movegen::attackers_to_square;
use crate::square::Square;

/// Number of weights in a version 1 king-zone table.
pub const WEIGHTS: usize = 9 * 9;
const HEADER: &str = "sekirei-king-zone-v1";
const OFF_BOARD: u8 = u8::MAX;

/// Counts opposing and defending pseudo-legal attacks, capped at two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KingZone {
    pub(crate) hash: u64,
    kings: [Option<Square>; 2],
    cells: [[u8; 9]; 2],
}

/// Integer score in centipawns for each relative square and attack-count pair.
pub struct KingZoneWeights([i16; WEIGHTS]);

static ACTIVE: OnceLock<KingZoneWeights> = OnceLock::new();

impl KingZoneWeights {
    /// Parse an integer table with the v1 header and 81 values in ±128.
    pub fn parse(text: &str) -> Result<Self, &'static str> {
        let mut words = text.split_whitespace();
        if words.next() != Some(HEADER) {
            return Err("expected sekirei-king-zone-v1");
        }
        let mut weights = [0; WEIGHTS];
        for weight in &mut weights {
            *weight = words
                .next()
                .and_then(|word| word.parse().ok())
                .filter(|v| (-128..=128).contains(v))
                .ok_or("missing or invalid king-zone weight")?;
        }
        if words.next().is_some() {
            return Err("extra king-zone weights");
        }
        Ok(Self(weights))
    }

    /// Install an optional residual before starting the experiment.
    pub fn install(self) -> Result<(), &'static str> {
        ACTIVE
            .set(self)
            .map_err(|_| "king-zone weights already installed")
    }
}

pub(crate) fn active() -> Option<&'static KingZoneWeights> {
    ACTIVE.get()
}

impl KingZone {
    /// Build the attack counts from the current board.
    pub fn from_board(board: &Board) -> Self {
        let mut zone = Self {
            hash: board.hash(),
            kings: [None; 2],
            cells: [[OFF_BOARD; 9]; 2],
        };
        zone.update(board, None);
        zone
    }

    /// Update the counts after a move or its inverse, using the same endpoints.
    /// Every square whose attacks can change through a step or ray is
    /// recalculated. A moved king's own zone is always rebuilt.
    pub fn after_move(&mut self, board: &Board, from: Option<Square>, to: Square) {
        self.update(board, Some((from, to)));
    }

    fn update(&mut self, board: &Board, delta: Option<(Option<Square>, Square)>) {
        for color in [Color::Black, Color::White] {
            let owner = color.index();
            let king = board.king_square(color);
            let rebuild = self.kings[owner] != king || delta.is_none();
            self.kings[owner] = king;
            let Some(king) = king else {
                self.cells[owner] = [OFF_BOARD; 9];
                continue;
            };
            for (cell, value) in self.cells[owner].iter_mut().enumerate() {
                let sign = if color == Color::Black { 1 } else { -1 };
                let file = i16::from(king.file_0()) + sign * (cell as i16 % 3 - 1);
                let rank = i16::from(king.rank_0()) + sign * (cell as i16 / 3 - 1);
                if !(0..9).contains(&file) || !(0..9).contains(&rank) {
                    *value = OFF_BOARD;
                    continue;
                }
                let target = Square::from_fr(file as u8, rank as u8);
                if rebuild
                    || delta.is_some_and(|(from, to)| {
                        can_affect(target, to) || from.is_some_and(|sq| can_affect(target, sq))
                    })
                {
                    let count = |by| {
                        attackers_to_square(board, target, by, board.occ())
                            .popcount()
                            .min(2) as u8
                    };
                    *value = 3 * count(color.flip()) + count(color);
                }
            }
        }
        self.hash = board.hash();
    }

    /// Sparse signed features in the perspective of the side to move.
    pub fn features(&self, side: Color) -> impl Iterator<Item = (usize, i32)> + '_ {
        [side, side.flip()]
            .into_iter()
            .zip([1, -1])
            .flat_map(|(color, sign)| {
                self.cells[color.index()]
                    .iter()
                    .enumerate()
                    .filter_map(move |(cell, &pattern)| {
                        (pattern != OFF_BOARD).then_some((9 * cell + usize::from(pattern), sign))
                    })
            })
    }

    /// Score the feature table as a side-to-move centipawn adjustment.
    pub fn score(&self, side: Color, weights: &KingZoneWeights) -> i32 {
        self.features(side)
            .map(|(index, sign)| sign * i32::from(weights.0[index]))
            .sum::<i32>()
            .clamp(-300, 300)
    }
}

fn can_affect(target: Square, endpoint: Square) -> bool {
    let dx = target.file_0().abs_diff(endpoint.file_0());
    let dy = target.rank_0().abs_diff(endpoint.rank_0());
    dx == 0 || dy == 0 || dx == dy || (dx <= 2 && dy <= 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::generate_legal_moves;

    #[test]
    fn incremental_equals_rebuild_on_make_and_unmake() {
        let weights = KingZoneWeights(std::array::from_fn(|i| i as i16 - 40));
        let mut seed = 0x8cc5_8452_4a79_17a5_u64;
        let mut checked = [0; 4];
        for _ in 0..10 {
            let mut board = Board::startpos();
            let mut zone = KingZone::from_board(&board);
            let mut path = Vec::new();
            for _ in 0..100 {
                let moves = generate_legal_moves(&mut board);
                if moves.is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let mv = moves[seed as usize % moves.len()];
                checked[0] += usize::from(mv.from.is_none());
                checked[1] += usize::from(board.piece_at(mv.to).is_some());
                checked[2] += usize::from(mv.promote);
                checked[3] += usize::from(mv.piece_kind == crate::piece::PieceKind::Ou);
                path.push((mv, board.do_move(mv)));
                zone.after_move(&board, mv.from, mv.to);
                let full = KingZone::from_board(&board);
                assert_eq!(zone, full);
                assert_eq!(
                    zone.score(board.side_to_move, &weights),
                    full.score(board.side_to_move, &weights)
                );
            }
            while let Some((mv, token)) = path.pop() {
                board.undo_move(token);
                zone.after_move(&board, mv.from, mv.to);
                assert_eq!(zone, KingZone::from_board(&board));
            }
        }
        assert!(checked.into_iter().all(|count| count > 0), "{checked:?}");
    }
}
