//! Exercise the live HalfKP evaluation path with an optional king-zone table.
#![cfg(feature = "king-zone")]

use sekirei_core::{board::Board, eval, halfkp, king_zone, movegen::generate_legal_moves};

#[test]
fn halfkp_residual_matches_full_board_through_search_transitions() {
    let net = halfkp::HalfKpNetwork::random(19);
    halfkp::install_network(net).unwrap();
    let net = halfkp::active_network().unwrap();
    let file = format!(
        "sekirei-king-zone-v1\n{}",
        (0..king_zone::WEIGHTS)
            .map(|i| (i as i16 - 40).to_string())
            .collect::<Vec<_>>()
            .join(" ")
    );
    let reference = king_zone::KingZoneWeights::parse(&file).unwrap();
    king_zone::KingZoneWeights::parse(&file)
        .unwrap()
        .install()
        .unwrap();

    let mut board = Board::startpos();
    let check = |board: &mut Board| {
        board.materialize_hkp();
        let base = board.evaluate_halfkp(net, halfkp::fv_scale());
        let full = king_zone::KingZone::from_board(board);
        assert_eq!(
            eval::evaluate(board),
            base + full.score(board.side_to_move, &reference)
        );
    };

    for mv in generate_legal_moves(&mut board) {
        let child = board.do_move_for_search(mv);
        check(&mut board);
        let null = board.do_null_move();
        check(&mut board);
        board.undo_null_move(null);
        check(&mut board);
        for reply in generate_legal_moves(&mut board).into_iter().take(5) {
            let grandchild = board.do_move_for_search(reply);
            check(&mut board);
            board.undo_move_for_search(grandchild);
            check(&mut board);
        }
        board.undo_move_for_search(child);
        check(&mut board);
    }
}
