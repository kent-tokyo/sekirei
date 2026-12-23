use super::*;

#[test]
fn check_squares_match_direct_check() {
    // Pseudo-random games from the start position: every legal move of
    // every position agrees with `move_gives_direct_check`.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for _game in 0..12 {
        let mut b = Board::startpos();
        for _ply in 0..160 {
            let moves: Vec<Move> = MoveBuffer::legal(&mut b).as_slice().to_vec();
            if moves.is_empty() {
                break;
            }
            let cs = CheckSquares::new(&b);
            for &m in &moves {
                assert_eq!(
                    cs.gives_direct_check(m),
                    move_gives_direct_check(&b, m),
                    "{m:?} in {}",
                    crate::sfen::board_to_sfen(&b)
                );
            }
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let m = moves[(seed >> 33) as usize % moves.len()];
            b.do_move(m);
        }
    }
}

#[test]
fn see_swap_matches_known_exchanges() {
    // Rook takes a pawn defended by a pawn: 100 - 1040.
    let mut b = Board::from_sfen("k8/9/9/4p4/4p4/9/4R4/9/8K b - 1").unwrap();
    let m = generate_legal_captures(&mut b)
        .into_iter()
        .find(|m| m.to == Square::from_shogi(5, 5))
        .unwrap();
    assert_eq!(see_swap(&b, m), -940);
    // Undefended pawn.
    let mut b = Board::from_sfen("k8/9/9/9/4p4/9/4R4/9/8K b - 1").unwrap();
    let m = generate_legal_captures(&mut b)
        .into_iter()
        .find(|m| m.to == Square::from_shogi(5, 5))
        .unwrap();
    assert_eq!(see_swap(&b, m), 100);
    // Pawn takes a pawn defended by a rook, which a lance behind the pawn
    // backs up (x-ray): the exchange ends a pawn up.
    let mut b = Board::from_sfen("k3r4/9/9/9/4p4/4P4/4L4/9/8K b - 1").unwrap();
    let m = generate_legal_captures(&mut b)
        .into_iter()
        .find(|m| m.to == Square::from_shogi(5, 5))
        .unwrap();
    assert!(see_swap(&b, m) >= 100, "{}", see_swap(&b, m));
}
use crate::piece::Piece;

fn board_with_attacker(color: Color, kind: PieceKind, from: Square) -> Board {
    let mut board = Board::empty();
    board.setup_piece(from, Piece::new(color, kind));
    board
}

#[test]
fn pre_unioned_attack_sets_cover_every_piece_family() {
    let target = Square::from_shogi(5, 5);
    let cases = [
        (Color::Black, PieceKind::Fu, Direction::S),
        (Color::Black, PieceKind::Kyou, Direction::S),
        (Color::Black, PieceKind::Kei, Direction::KnightS1),
        (Color::Black, PieceKind::Gin, Direction::SW),
        (Color::Black, PieceKind::Kin, Direction::S),
        (Color::Black, PieceKind::Tokin, Direction::S),
        (Color::Black, PieceKind::Narikyo, Direction::S),
        (Color::Black, PieceKind::Narikei, Direction::S),
        (Color::Black, PieceKind::Narigin, Direction::S),
        (Color::Black, PieceKind::Kaku, Direction::NE),
        (Color::Black, PieceKind::Hisha, Direction::N),
        (Color::Black, PieceKind::Uma, Direction::E),
        (Color::Black, PieceKind::Ryu, Direction::NE),
        (Color::Black, PieceKind::Ou, Direction::W),
        (Color::White, PieceKind::Fu, Direction::N),
        (Color::White, PieceKind::Kyou, Direction::N),
        (Color::White, PieceKind::Kei, Direction::KnightN2),
        (Color::White, PieceKind::Gin, Direction::NW),
        (Color::White, PieceKind::Kin, Direction::N),
    ];

    for (color, kind, direction_from_target) in cases {
        let from = target.step(direction_from_target).unwrap();
        let board = board_with_attacker(color, kind, from);
        assert!(
            is_attacked(&board, target, color),
            "{color:?} {kind:?} at {from:?} did not attack {target:?}"
        );
    }
}

#[test]
fn slider_union_stops_at_the_first_blocker() {
    let target = Square::from_shogi(5, 5);
    let mut board = board_with_attacker(Color::Black, PieceKind::Hisha, Square::from_shogi(5, 1));
    board.setup_piece(
        Square::from_shogi(5, 3),
        Piece::new(Color::White, PieceKind::Fu),
    );
    assert!(!is_attacked(&board, target, Color::Black));
}
