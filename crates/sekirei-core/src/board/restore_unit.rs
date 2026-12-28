//! Every make/unmake pair restores every field of `Board`, and leaves the
//! derived fields consistent with the mailbox.

use super::*;
use crate::movegen::generate_legal_moves;

/// The fields that describe the position, without the legality cache.
fn assert_same_position(a: &Board, b: &Board) {
    assert_eq!(a.piece_bb, b.piece_bb);
    assert_eq!(a.occ, b.occ);
    assert_eq!(a.occupied, b.occupied);
    assert_eq!(a.gold_like, b.gold_like);
    assert_eq!(a.bishop_sliders, b.bishop_sliders);
    assert_eq!(a.rook_sliders, b.rook_sliders);
    assert_eq!(a.mailbox, b.mailbox);
    assert_eq!(a.king_square, b.king_square);
    assert_eq!(a.pawn_files, b.pawn_files);
    assert_eq!(a.hand, b.hand);
    assert_eq!(a.side_to_move, b.side_to_move);
}

/// Rebuild the derived fields from the mailbox and compare.
fn assert_derived_fields(board: &Board) {
    let mut rebuilt = Board::empty();
    for index in 0..81 {
        let square = Square::from_index(index);
        if let Some(piece) = board.piece_at(square) {
            rebuilt.put(square, piece);
        }
    }
    rebuilt.hand = board.hand;
    rebuilt.side_to_move = board.side_to_move;
    assert_same_position(board, &rebuilt);
}

fn assert_restored(board: &Board, before: &Board) {
    assert_same_position(board, before);
    assert_eq!(board.ply, before.ply);
    assert_eq!(board.hash, before.hash);
    assert_eq!(board.acc, before.acc);
    assert!(!board.legality_cache_valid);
}

#[test]
fn every_make_unmake_pair_restores_every_field() {
    let mut random = 0x5ec1_4e17_u64;
    let mut pairs = 0u32;
    let mut game = 0;
    while pairs < 200_000 {
        game += 1;
        assert!(game < 1_000, "games ended too early");
        let mut board = Board::startpos();
        for _ in 0..200 {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            let before = board.clone();
            for &m in moves.iter() {
                let token = board.do_move(m);
                assert_derived_fields(&board);
                let after = board.clone();
                board.undo_move(token);
                assert_restored(&board, &before);

                let token = board.do_move_for_search(m);
                assert_same_position(&board, &after);
                assert_eq!(board.hash, after.hash);
                board.undo_move_for_search(token);
                assert_restored(&board, &before);

                let token = board.do_move_without_eval(m);
                assert_same_position(&board, &after);
                assert_eq!(board.hash, after.hash);
                assert_eq!(board.acc, before.acc);
                board.undo_move_without_eval(token);
                assert_restored(&board, &before);

                let token = board.do_move_for_perft(m);
                assert_same_position(&board, &after);
                assert_eq!((board.hash, board.ply), (before.hash, before.ply));
                board.undo_move_for_perft(token);
                assert_restored(&board, &before);
                pairs += 4;
            }
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            board.do_move(moves[(random >> 32) as usize % moves.len()]);
        }
    }
}
