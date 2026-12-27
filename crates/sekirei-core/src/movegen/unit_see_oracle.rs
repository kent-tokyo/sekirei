use super::*;
use crate::piece::Piece;

// Frozen pre-candidate implementation: independent selector, exchange
// progression and back propagation, rather than a call through the feature.
fn scalar_exchange_oracle(board: &Board, m: Move) -> i32 {
    use crate::eval::PIECE_VALUE;
    let value = |kind: PieceKind| PIECE_VALUE[kind.index()];
    let to = m.to;
    let mut gain = [0i32; 40];
    let mut on_square = value(m.piece_kind);
    gain[0] = board.piece_at(to).map_or(0, |victim| value(victim.kind));
    if m.promote {
        let promoted = value(m.piece_kind.promoted());
        gain[0] += promoted - on_square;
        on_square = promoted;
    }
    let mut occupied = match m.from {
        Some(from) => board.occ().and_not(Bitboard::from_square(from)),
        None => board.occ(),
    };
    let mut side = board.side_to_move.flip();
    let mut depth = 0;
    loop {
        let attackers = attackers_to_square(board, to, side, occupied) & occupied;
        let mut remaining = attackers;
        let mut least: Option<(Square, i32, PieceKind)> = None;
        while let Some(sq) = remaining.pop_lsb() {
            let Some(piece) = board.piece_at(sq) else {
                continue;
            };
            let v = value(piece.kind);
            if least.is_none_or(|(_, best, _)| v < best) {
                least = Some((sq, v, piece.kind));
            }
        }
        let Some((sq, v, kind)) = least else { break };
        let after = occupied.and_not(Bitboard::from_square(sq));
        if kind == PieceKind::Ou
            && !(attackers_to_square(board, to, side.flip(), after) & after).is_empty()
        {
            break;
        }
        depth += 1;
        if depth == gain.len() {
            break;
        }
        gain[depth] = on_square - gain[depth - 1];
        on_square = v;
        occupied = after;
        side = side.flip();
    }
    while depth > 0 {
        gain[depth - 1] = -(-gain[depth - 1]).max(gain[depth]);
        depth -= 1;
    }
    gain[0]
}

fn orient(square: Square, color: Color) -> Square {
    if color == Color::Black {
        square
    } else {
        Square::from_index(80 - square.index())
    }
}

#[test]
fn exchange_oracle_covers_promotions_drops_and_king_stop_rule() {
    for color in [Color::Black, Color::White] {
        let sq = |file, rank| orient(Square::from_shogi(file, rank), color);
        for moved_index in 0..PieceKind::COUNT {
            let moved = PieceKind::from_u8(moved_index as u8).unwrap();
            for victim_index in 0..PieceKind::COUNT {
                let victim = PieceKind::from_u8(victim_index as u8).unwrap();
                let mut board = Board::empty();
                board.side_to_move = color;
                board.setup_piece(sq(5, 6), Piece::new(color, moved));
                board.setup_piece(sq(5, 5), Piece::new(color.flip(), victim));
                board.setup_piece(sq(4, 4), Piece::new(color.flip(), PieceKind::Gin));
                board.setup_piece(sq(6, 4), Piece::new(color.flip(), PieceKind::Tokin));
                board.setup_piece(sq(4, 6), Piece::new(color, PieceKind::Kin));
                board.setup_piece(sq(5, 8), Piece::new(color, PieceKind::Hisha));
                for promote in [false, true] {
                    if promote && !moved.is_promotable() {
                        continue;
                    }
                    let mv = Move::normal(sq(5, 6), sq(5, 5), moved, promote);
                    assert_eq!(
                        see_exchange(&board, mv),
                        scalar_exchange_oracle(&board, mv),
                        "{color:?} {moved:?} takes {victim:?} promote={promote}"
                    );
                    assert_threshold_agrees(&board, mv);
                }
                let drop = Move::drop(sq(5, 7), PieceKind::Gin);
                assert_eq!(
                    see_exchange(&board, drop),
                    scalar_exchange_oracle(&board, drop)
                );
                assert_threshold_agrees(&board, drop);
            }
        }
        // King has value zero and is selected before a silver. If that
        // recapture is unsafe the OLD algorithm stops; it does not try silver.
        for protected in [false, true] {
            let mut board = Board::empty();
            board.side_to_move = color;
            board.setup_piece(sq(5, 6), Piece::new(color, PieceKind::Hisha));
            board.setup_piece(sq(5, 5), Piece::new(color.flip(), PieceKind::Fu));
            board.setup_piece(sq(5, 4), Piece::new(color.flip(), PieceKind::Ou));
            board.setup_piece(sq(6, 4), Piece::new(color.flip(), PieceKind::Gin));
            if protected {
                board.setup_piece(sq(4, 6), Piece::new(color, PieceKind::Gin));
            }
            let mv = Move::normal(sq(5, 6), sq(5, 5), PieceKind::Hisha, false);
            let expected = if protected { 100 } else { -940 };
            assert_eq!(scalar_exchange_oracle(&board, mv), expected);
            assert_eq!(see_exchange(&board, mv), expected);
            assert_threshold_agrees(&board, mv);
        }
    }
}

#[test]
fn a_defended_target_keeps_king_priority_over_pawn_recapture() {
    for color in [Color::Black, Color::White] {
        let sq = |file, rank| orient(Square::from_shogi(file, rank), color);
        let mut board = Board::empty();
        board.side_to_move = color;
        board.setup_piece(sq(5, 6), Piece::new(color, PieceKind::Hisha));
        board.setup_piece(sq(4, 6), Piece::new(color, PieceKind::Kin));
        board.setup_piece(sq(5, 5), Piece::new(color.flip(), PieceKind::Gin));
        board.setup_piece(sq(5, 4), Piece::new(color.flip(), PieceKind::Fu));
        board.setup_piece(sq(6, 4), Piece::new(color.flip(), PieceKind::Ou));
        let capture = Move::normal(sq(5, 6), sq(5, 5), PieceKind::Hisha, false);
        assert_eq!(scalar_exchange_oracle(&board, capture), 640);
        assert_eq!(see_exchange(&board, capture), 640);
        assert_threshold_agrees(&board, capture);
    }
}

/// The threshold form must agree with the exact exchange on both sides of it.
fn assert_threshold_agrees(board: &Board, mv: Move) {
    let exact = see_exchange(board, mv);
    for t in [exact - 1, exact, exact + 1, -1000, -100, 0, 1, 100, 1000] {
        assert_eq!(
            see_at_least(board, mv, t),
            exact >= t,
            "{mv:?} threshold {t} (exchange {exact}) in {}",
            crate::sfen::board_to_sfen(board)
        );
    }
}

fn next_random(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn legal_differential(visits: u64, all_moves: bool) -> (u64, u64, u64, u64) {
    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let mut board = Board::startpos();
    let (mut comparisons, mut captures, mut promotions, mut drops) = (0, 0, 0, 0);
    let mut visited = 0;
    while visited < visits {
        if board.ply >= 192 {
            board = Board::startpos();
        }
        let moves = MoveBuffer::legal(&mut board);
        if moves.is_empty() {
            board = Board::startpos();
            continue;
        }
        let index = (next_random(&mut seed) as usize) % moves.len();
        let check = |mv: Move| {
            assert_eq!(
                see_exchange(&board, mv),
                scalar_exchange_oracle(&board, mv),
                "SEE differs for {mv:?} in {}",
                crate::sfen::board_to_sfen(&board)
            );
            assert_threshold_agrees(&board, mv);
        };
        if all_moves {
            for &mv in moves.as_slice() {
                check(mv);
                comparisons += 1;
            }
        } else {
            check(moves.as_slice()[index]);
            comparisons += 1;
        }
        let mv = moves.as_slice()[index];
        captures += u64::from(board.piece_at(mv.to).is_some());
        promotions += u64::from(mv.promote);
        drops += u64::from(mv.from.is_none());
        board.do_move_for_search(mv);
        visited += 1;
    }
    (comparisons, captures, promotions, drops)
}

#[test]
fn legal_playout_exact_see_differential() {
    let (comparisons, captures, promotions, drops) = legal_differential(512, true);
    assert!(comparisons > 512 && captures > 0 && promotions > 0 && drops > 0);
}

#[test]
fn selected_move_playout_exact_see_differential() {
    let (comparisons, captures, promotions, drops) = legal_differential(512, false);
    assert_eq!(comparisons, 512);
    assert!(captures > 0 && promotions > 0 && drops > 0);
}
