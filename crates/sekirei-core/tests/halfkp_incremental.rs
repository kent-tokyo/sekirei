//! Process-level HalfKP checks. The evaluator is a process-wide `OnceLock`,
//! so everything that needs it active lives in this one test binary.

use sekirei_core::board::Board;
use sekirei_core::eval::evaluate;
use sekirei_core::halfkp::{self, HalfKpNetwork};
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::nnue::{
    EvalFileFormat, NnueWeights, load_evaluator, load_weights, weights_to_bytes,
};
use sekirei_core::sfen::{board_to_sfen, move_from_usi};
use std::path::PathBuf;

fn temp_network() -> PathBuf {
    let path = std::env::temp_dir().join(format!("sekirei-halfkp-{}.bin", std::process::id()));
    std::fs::write(&path, HalfKpNetwork::random(11).to_bytes()).unwrap();
    path
}

fn assert_matches_refresh(board: &Board) {
    let net = halfkp::active_network().unwrap();
    let mut fresh = board.clone();
    fresh.refresh_acc();
    assert_eq!(board.hkp, fresh.hkp);
    assert!(!board.hkp.needs_refresh());
    assert_eq!(
        evaluate(board),
        fresh.evaluate_halfkp(net, halfkp::fv_scale())
    );
}

/// After a search move the accumulator may still be dirty: evaluation must be
/// exact either way, and materializing must equal a rebuild.
fn assert_search_matches_refresh(board: &mut Board) {
    let net = halfkp::active_network().unwrap();
    let mut fresh = board.clone();
    fresh.refresh_acc();
    assert_eq!(
        evaluate(board),
        fresh.evaluate_halfkp(net, halfkp::fv_scale())
    );
    board.materialize_hkp();
    assert_matches_refresh(board);
}

#[test]
fn halfkp_file_is_detected_and_incremental_updates_stay_exact() {
    // A board created before evaluator activation starts with a dirty HalfKP
    // accumulator. Direct evaluation must rebuild a private accumulator rather
    // than depending on process-global activation order.
    let board_before_activation = Board::startpos();
    let path = temp_network();
    assert!(halfkp::is_halfkp_file(&path).unwrap());
    assert_eq!(load_evaluator(&path).unwrap(), EvalFileFormat::HalfKp);
    std::fs::remove_file(&path).ok();
    assert!(halfkp::is_active());
    let net = halfkp::active_network().unwrap();
    assert_eq!(
        board_before_activation.evaluate_halfkp(net, halfkp::fv_scale()),
        {
            let mut refreshed = board_before_activation.clone();
            refreshed.refresh_acc();
            refreshed.evaluate_halfkp(net, halfkp::fv_scale())
        }
    );

    // A second evaluator of either format is rejected.
    assert!(halfkp::install_network(HalfKpNetwork::random(12)).is_err());
    let flat_weights =
        std::env::temp_dir().join(format!("sekirei-flat-{}.bin", std::process::id()));
    std::fs::write(
        &flat_weights,
        weights_to_bytes(&NnueWeights::default_lcg()).unwrap(),
    )
    .unwrap();
    let rejected = load_weights(&flat_weights);
    std::fs::remove_file(&flat_weights).unwrap();
    assert_eq!(
        rejected.unwrap_err().kind(),
        std::io::ErrorKind::AlreadyExists
    );

    // Boards created before or after activation evaluate identically once
    // refreshed; the search-path move functions keep them exact.
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut rand = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    for _game in 0..6 {
        let mut board = Board::startpos();
        board.refresh_acc();
        assert_matches_refresh(&board);
        let mut tokens = Vec::new();
        for _ in 0..120 {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            let m = moves[rand(moves.len())];
            tokens.push(board.do_move_for_search(m));
            // Skip most plies so that several moves are computed at once.
            if rand(3) == 0 {
                assert_search_matches_refresh(&mut board);
            }
        }
        while let Some(token) = tokens.pop() {
            board.undo_move_for_search(token);
            if rand(2) == 0 {
                assert_search_matches_refresh(&mut board);
                // A sibling built on a level that was computed late.
                if let Some(&m) = generate_legal_moves(&mut board).first() {
                    let sibling = board.do_move_for_search(m);
                    assert_search_matches_refresh(&mut board);
                    board.undo_move_for_search(sibling);
                }
            }
        }
        board.materialize_hkp();
        assert_eq!(board.hkp, {
            let mut start = Board::startpos();
            start.refresh_acc();
            start.hkp
        });
    }

    // Both kings revisit their original squares with the active global
    // network. Pawn moves between visits change the cached feature sets.
    let mut board = Board::from_sfen("4k4/9/4p4/9/9/9/4P4/9/4K4 b - 1").unwrap();
    board.refresh_acc();
    let original_sfen = board_to_sfen(&board);
    let original_acc = board.hkp.clone();
    assert_matches_refresh(&board);
    let mut tokens = Vec::new();
    for usi in [
        "5i6i", "5a6a", "6i5i", "6a5a", "5g5f", "5c5d", "5i6i", "5a6a", "6i5i", "6a5a",
    ] {
        let mv = move_from_usi(usi, &board).unwrap();
        assert!(generate_legal_moves(&mut board).contains(&mv), "{usi}");
        tokens.push(board.do_move_for_search(mv));
        assert_search_matches_refresh(&mut board);
    }
    while let Some(token) = tokens.pop() {
        board.undo_move_for_search(token);
        assert_search_matches_refresh(&mut board);
    }
    assert_eq!(board_to_sfen(&board), original_sfen);
    assert_eq!(board.hkp, original_acc);

    // A search undo with no saved accumulator (the move was made by
    // `do_move`) rebuilds it.
    let mv = move_from_usi("5g5f", &board).unwrap();
    let token = board.do_move(mv);
    board.undo_move_for_search(token);
    assert_matches_refresh(&board);
    assert_eq!(board.hkp, original_acc);

    // FV_SCALE changes the divisor only.
    let board =
        Board::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2")
            .unwrap();
    let net = halfkp::active_network().unwrap();
    let raw = {
        let us = board.side_to_move.index();
        let mut b = board.clone();
        b.refresh_acc();
        net.forward(&b.hkp.values[us], &b.hkp.values[1 - us])
    };
    halfkp::set_fv_scale(24).unwrap();
    let mut refreshed = board.clone();
    refreshed.refresh_acc();
    assert_eq!(
        evaluate(&refreshed),
        (raw / 24).clamp(-halfkp::MAX_EVAL, halfkp::MAX_EVAL)
    );
    assert!(halfkp::set_fv_scale(0).is_err());
    halfkp::set_fv_scale(halfkp::DEFAULT_FV_SCALE).unwrap();
}
