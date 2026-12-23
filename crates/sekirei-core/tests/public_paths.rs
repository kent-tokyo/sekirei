//! The types that moved to `sekirei-types` keep their `sekirei_core` paths and
//! signatures. `cargo-semver-checks` cannot follow a re-export into another
//! crate, so this compiles the old paths instead.

use sekirei_core::color::Color;
use sekirei_core::mv::{Move, MoveToken};
use sekirei_core::piece::{Piece, PieceKind};
use sekirei_core::square::{Direction, Square};

#[test]
fn moved_types_keep_their_paths_and_signatures() {
    let _: fn(Color) -> Color = Color::flip;
    let _: fn(Color) -> usize = Color::index;
    let _: (Color, Color) = (Color::Black, Color::White);

    let _: [fn(PieceKind) -> bool; 3] = [
        PieceKind::is_promotable,
        PieceKind::is_hand_piece,
        PieceKind::is_promoted,
    ];
    let _: [fn(PieceKind) -> PieceKind; 2] = [PieceKind::promoted, PieceKind::unpromoted];
    let _: fn(PieceKind) -> usize = PieceKind::index;
    let _: fn(u8) -> Option<PieceKind> = PieceKind::from_u8;
    let _: usize = PieceKind::COUNT;
    let _: fn(Color, PieceKind) -> Piece = Piece::new;

    let _: usize = Square::NUM;
    let _: fn(u8) -> Square = Square::from_index;
    let _: [fn(u8, u8) -> Square; 2] = [Square::from_fr, Square::from_shogi];
    let _: [fn(Square) -> u8; 5] = [
        Square::index,
        Square::file_0,
        Square::rank_0,
        Square::file,
        Square::rank,
    ];
    let _: fn(Square, Direction) -> Option<Square> = Square::step;
    let _: fn(Square) -> usize = Square::king_zone;
    let _: fn(Direction) -> (i8, i8) = Direction::delta;

    let _: fn(Square, Square, PieceKind, bool) -> Move = Move::normal;
    let _: fn(Square, PieceKind) -> Move = Move::drop;
    let _: fn(Move) -> bool = Move::is_drop;
    let _: fn(Move) -> u32 = Move::raw;
    let _: Option<MoveToken> = None;
}
