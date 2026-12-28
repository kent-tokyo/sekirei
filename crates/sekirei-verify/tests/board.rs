//! Plays random games and compares `Board` with a plain mailbox model.

use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::mv::Move;
use sekirei_core::piece::{Piece, PieceKind};
use sekirei_core::square::Square;
use sekirei_core::zobrist::compute_hash;
use sekirei_verify::{HAND_KINDS, HAND_LIMITS, SplitMix64};

#[derive(Clone, PartialEq, Debug)]
struct Model {
    squares: [Option<Piece>; 81],
    hands: [[u8; 7]; 2],
    side: Color,
    ply: u32,
}

impl Model {
    fn of(board: &Board) -> Self {
        Model {
            squares: std::array::from_fn(|i| board.piece_at(Square::from_index(i as u8))),
            hands: [Color::Black, Color::White]
                .map(|color| HAND_KINDS.map(|kind| board.hand(color).get(kind))),
            side: board.side_to_move,
            ply: board.ply,
        }
    }

    fn hand_index(kind: PieceKind) -> usize {
        HAND_KINDS
            .iter()
            .position(|&k| k == kind)
            .expect("a hand kind")
    }

    fn apply(&mut self, m: Move) {
        let side = self.side.index();
        let to = usize::from(m.to.index());
        let kind = if let Some(from) = m.from {
            let from = usize::from(from.index());
            assert_eq!(
                self.squares[from],
                Some(Piece::new(self.side, m.piece_kind))
            );
            self.squares[from] = None;
            if let Some(captured) = self.squares[to] {
                assert_ne!(captured.color, self.side);
                self.hands[side][Self::hand_index(captured.kind.unpromoted())] += 1;
            }
            if m.promote {
                m.piece_kind.promoted()
            } else {
                m.piece_kind
            }
        } else {
            assert_eq!(self.squares[to], None);
            self.hands[side][Self::hand_index(m.piece_kind)] -= 1;
            m.piece_kind
        };
        self.squares[to] = Some(Piece::new(self.side, kind));
        self.side = self.side.flip();
        self.ply += 1;
    }

    fn hash(&self) -> u64 {
        let cells = self.squares.map(|cell| cell.map(|p| (p.color, p.kind)));
        compute_hash(&cells, &self.hands, self.side)
    }

    /// Every piece of the initial position is on the board or in a hand.
    fn assert_no_piece_lost(&self) {
        for (index, kind) in HAND_KINDS.into_iter().enumerate() {
            let on_board = self
                .squares
                .iter()
                .flatten()
                .filter(|p| p.kind.unpromoted() == kind)
                .count();
            let held = self.hands[0][index] + self.hands[1][index];
            assert_eq!(
                on_board + usize::from(held),
                usize::from(HAND_LIMITS[index])
            );
        }
    }

    /// The public reads of `board` agree with the model.
    fn assert_matches(&self, board: &Board) {
        assert_eq!(&Model::of(board), self);
        assert_eq!(board.hash(), self.hash());
        for color in [Color::Black, Color::White] {
            let mut occupied = 0u128;
            for kind in (0..PieceKind::COUNT as u8).filter_map(PieceKind::from_u8) {
                let expected = self
                    .squares
                    .iter()
                    .enumerate()
                    .filter(|&(_, &p)| p == Some(Piece::new(color, kind)))
                    .fold(0u128, |bits, (i, _)| bits | 1 << i);
                assert_eq!(board.pieces(color, kind).0, expected, "{color:?} {kind:?}");
                occupied |= expected;
            }
            assert_eq!(board.occ_for(color).0, occupied);
            assert_eq!(
                board.king_square(color).map(Square::index),
                self.squares
                    .iter()
                    .position(|&p| p == Some(Piece::new(color, PieceKind::Ou)))
                    .map(|i| i as u8)
            );
        }
        assert_eq!(
            board.occ(),
            board.occ_for(Color::Black) | board.occ_for(Color::White)
        );
    }
}

/// Random games from the start position until `target` moves have been made
/// and unmade. Each game is also unwound to the start at its end.
fn walk(seed: u64, target: u32) {
    let mut random = SplitMix64(seed);
    let mut moves_made = 0;
    let (mut captures, mut promotions, mut drops) = (0u32, 0u32, 0u32);
    while moves_made < target {
        let mut board = Board::startpos();
        let mut model = Model::of(&board);
        let mut history = Vec::new();
        for _ in 0..300 {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            // Try a sample of moves from this position, then play one.
            for _ in 0..24 {
                let m = moves[random.next_u64() as usize % moves.len()];
                let mut child = model.clone();
                captures += u32::from(
                    m.from.is_some() && child.squares[usize::from(m.to.index())].is_some(),
                );
                promotions += u32::from(m.promote);
                drops += u32::from(m.from.is_none());
                child.apply(m);

                let token = board.do_move(m);
                child.assert_matches(&board);
                board.undo_move(token);
                model.assert_matches(&board);

                let token = board.do_move_for_search(m);
                child.assert_matches(&board);
                board.undo_move_for_search(token);
                model.assert_matches(&board);
                moves_made += 2;
            }

            let null = board.do_null_move();
            assert_ne!(board.side_to_move, model.side);
            board.undo_null_move(null);
            model.assert_matches(&board);

            let m = moves[random.next_u64() as usize % moves.len()];
            let token = board.do_move(m);
            history.push((token, model.clone()));
            model.apply(m);
            model.assert_matches(&board);
            model.assert_no_piece_lost();
            moves_made += 1;
        }
        while let Some((token, before)) = history.pop() {
            board.undo_move(token);
            model = before;
            model.assert_matches(&board);
        }
        assert_eq!(model, Model::of(&Board::startpos()));
    }
    assert!(captures > 0 && promotions > 0 && drops > 0);
}

#[test]
fn random_games_seed_1() {
    walk(1, 260_000);
}

#[test]
fn random_games_seed_2() {
    walk(2, 260_000);
}

#[test]
fn random_games_seed_3() {
    walk(3, 260_000);
}

#[test]
fn random_games_seed_4() {
    walk(4, 260_000);
}
