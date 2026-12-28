//! Every value of `Color`, `PieceKind`, `Square` and `Move`.

use std::collections::HashSet;

use sekirei_core::color::Color;
use sekirei_core::mv::Move;
use sekirei_core::piece::PieceKind;
use sekirei_core::square::{Direction, Square};
use sekirei_verify::HAND_KINDS;

const PROMOTIONS: [(PieceKind, PieceKind); 6] = [
    (PieceKind::Fu, PieceKind::Tokin),
    (PieceKind::Kyou, PieceKind::Narikyo),
    (PieceKind::Kei, PieceKind::Narikei),
    (PieceKind::Gin, PieceKind::Narigin),
    (PieceKind::Kaku, PieceKind::Uma),
    (PieceKind::Hisha, PieceKind::Ryu),
];

const DIRECTIONS: [Direction; 12] = [
    Direction::N,
    Direction::S,
    Direction::E,
    Direction::W,
    Direction::NE,
    Direction::NW,
    Direction::SE,
    Direction::SW,
    Direction::KnightN1,
    Direction::KnightN2,
    Direction::KnightS1,
    Direction::KnightS2,
];

fn kinds() -> impl Iterator<Item = PieceKind> {
    (0..=u8::MAX).filter_map(PieceKind::from_u8)
}

#[test]
fn colors_flip_back() {
    assert_eq!(Color::Black.flip(), Color::White);
    assert_eq!(Color::White.flip(), Color::Black);
    assert_eq!([Color::Black.index(), Color::White.index()], [0, 1]);
}

#[test]
fn piece_kinds_follow_the_promotion_table() {
    assert_eq!(kinds().count(), PieceKind::COUNT);
    for (value, kind) in kinds().enumerate() {
        assert_eq!(kind.index(), value);
        let pair = PROMOTIONS.iter().find(|&&(b, p)| b == kind || p == kind);
        assert_eq!(kind.promoted(), pair.map_or(kind, |&(_, p)| p));
        assert_eq!(kind.unpromoted(), pair.map_or(kind, |&(b, _)| b));
        assert_eq!(kind.is_promotable(), pair.is_some_and(|&(b, _)| b == kind));
        assert_eq!(kind.is_promoted(), pair.is_some_and(|&(_, p)| p == kind));
        assert_eq!(kind.is_hand_piece(), HAND_KINDS.contains(&kind));
    }
}

#[test]
fn squares_map_one_to_one_to_shogi_coordinates() {
    let mut seen = HashSet::new();
    for file in 1..=9 {
        for rank in 1..=9 {
            let square = Square::from_shogi(file, rank);
            assert!(usize::from(square.index()) < Square::NUM);
            assert!(seen.insert(square.index()));
            assert_eq!((square.file(), square.rank()), (file, rank));
            assert_eq!(Square::from_fr(square.file_0(), square.rank_0()), square);
            assert_eq!(Square::from_index(square.index()), square);
            assert_eq!(
                square.king_zone(),
                usize::from((9 - file) / 3 * 3 + (rank - 1) / 3)
            );
        }
    }
    assert_eq!(seen.len(), Square::NUM);
}

#[test]
fn steps_stay_on_the_board() {
    for index in 0..81 {
        let square = Square::from_index(index);
        for direction in DIRECTIONS {
            let (df, dr) = direction.delta();
            let file_0 = square.file_0() as i8 + df;
            let rank_0 = square.rank_0() as i8 + dr;
            let expected = ((0..9).contains(&file_0) && (0..9).contains(&rank_0))
                .then(|| Square::from_fr(file_0 as u8, rank_0 as u8));
            assert_eq!(square.step(direction), expected, "{square:?} {direction:?}");
        }
    }
}

/// Inverse of `Move::raw`; the engine itself never needs one.
fn decode(raw: u32) -> Move {
    let from = (raw & 0x7f) as u8;
    Move {
        from: (from != 81).then(|| Square::from_index(from)),
        to: Square::from_index((raw >> 7 & 0x7f) as u8),
        promote: raw >> 14 & 1 == 1,
        piece_kind: PieceKind::from_u8((raw >> 15) as u8).expect("a piece kind"),
    }
}

#[test]
fn move_encoding_round_trips_for_every_field_combination() {
    let squares = || (0..81).map(Square::from_index);
    let mut checked = 0;
    for from in squares().map(Some).chain([None]) {
        for to in squares() {
            for piece_kind in kinds() {
                for promote in [false, true] {
                    let mv = Move {
                        from,
                        to,
                        piece_kind,
                        promote,
                    };
                    assert_eq!(decode(mv.raw()), mv);
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 82 * 81 * 14 * 2);
}
