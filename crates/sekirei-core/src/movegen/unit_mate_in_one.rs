use super::*;

#[test]
fn finds_head_gold_drop_mate() {
    let mut board = Board::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
    let m = mate_in_one(&mut board).expect("gold drop mate");
    assert_eq!(m, Move::drop(Square::from_shogi(5, 2), PieceKind::Kin));
    let mut start = Board::startpos();
    assert_eq!(mate_in_one(&mut start), None);
}

#[test]
fn ignores_pawn_drop_mate() {
    // Pawn drop on 1b would mate, which is illegal; nothing else mates.
    let mut board = Board::from_sfen("8k/9/7GK/9/9/9/9/9/9 b P 1").unwrap();
    let found = mate_in_one(&mut board);
    assert!(found.is_none_or(|m| m.piece_kind != PieceKind::Fu || !m.is_drop()));
}

/// Every reported mate is a legal mating move, and every mate by a
/// non-pawn-drop direct check next to the king or from a knight square
/// is found, on positions from random play.
#[test]
fn matches_brute_force_on_contact_and_knight_mates() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let mut positions = 0;
    let mut mates = 0;
    for _ in 0..300 {
        let mut board = Board::startpos();
        for _ in 0..(10 + rand(200)) {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            if !is_in_check(&board, board.side_to_move) {
                let us = board.side_to_move;
                let ksq = board.king_square(us.flip()).unwrap();
                let near = KING_ATTACKS[ksq.index() as usize]
                    | KNIGHT_ATTACKS[us.flip().index()][ksq.index() as usize];
                let mut expected = false;
                let mut mating = Vec::new();
                for &m in &moves {
                    let mut after = board.clone();
                    after.do_move(m);
                    if generate_legal_moves(&mut after).is_empty() {
                        mating.push(m);
                        let pawn_drop = m.is_drop() && m.piece_kind == PieceKind::Fu;
                        if !pawn_drop && near.contains(m.to) && move_gives_direct_check(&board, m) {
                            expected = true;
                        }
                    }
                }
                let before = board.hash();
                let found = mate_in_one(&mut board);
                assert_eq!(board.hash(), before);
                if let Some(m) = found {
                    assert!(mating.contains(&m), "unsound mate {m:?}");
                    mates += 1;
                }
                assert!(
                    found.is_some() || !expected,
                    "missed a contact mate {} {:?}",
                    crate::sfen::board_to_sfen(&board),
                    mating
                );
                positions += 1;
            }
            board.do_move(moves[rand(moves.len())]);
        }
    }
    assert!(positions > 10_000);
    assert!(mates > 20, "only {mates} mates in {positions} positions");
}
