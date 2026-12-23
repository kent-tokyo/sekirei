use super::*;

fn assert_legal_moves_restore_everything(sfen: &str) {
    let mut board = Board::from_sfen(sfen).expect("boundary fixture must parse");
    let before_hash = board.hash();
    let before_side = board.side_to_move;
    let before_ply = board.ply;
    let before_acc = board.acc.clone();
    let legal = generate_legal_moves(&mut board);
    for mv in legal {
        let token = board.do_move(mv);
        board.undo_move(token);
        assert_eq!(
            board.hash(),
            before_hash,
            "hash must restore after {mv:?} in {sfen}"
        );
        assert_eq!(
            board.side_to_move, before_side,
            "side must restore after {mv:?} in {sfen}"
        );
        assert_eq!(
            board.ply, before_ply,
            "ply must restore after {mv:?} in {sfen}"
        );
        assert_eq!(
            board.acc, before_acc,
            "accumulator must restore after {mv:?} in {sfen}"
        );
    }
}

#[test]
fn boundary_check_corpus_keeps_only_legal_evasions_and_restores_state() {
    // Black's king on 5i is attacked by both the rook on 5a and bishop
    // on 1e.  A double check admits king moves only.
    const DOUBLE_CHECK: &str = "k3r4/9/9/9/8b/9/9/9/4K4 b - 1";
    // A white promoted pawn moves like a gold; from 5h it checks 5i.
    const GOLD_LIKE_CHECK: &str = "k8/9/9/9/9/9/9/4+p4/4K4 b - 1";
    // Moving the black silver off 5g would expose the rook's file check.
    const OPEN_CHECK: &str = "k3r4/9/9/9/9/9/4S4/9/4K4 b - 1";
    // The bishop captures the checking rook from outside its file.
    const CAPTURE_EVADER: &str = "k3r4/9/9/9/8B/9/9/9/4K4 b - 1";
    // A black pawn reaching the first rank must promote.
    const LAST_RANK_PAWN: &str = "k8/4P4/9/9/9/9/9/9/4K4 b - 1";

    let mut double_check = Board::from_sfen(DOUBLE_CHECK).unwrap();
    let king = Square::from_shogi(5, 9);
    assert!(is_in_check(&double_check, Color::Black));
    assert!(
        generate_legal_moves(&mut double_check)
            .iter()
            .all(|mv| mv.from == Some(king)),
        "non-king evasion escaped a double check"
    );

    let gold_like = Board::from_sfen(GOLD_LIKE_CHECK).unwrap();
    assert!(is_in_check(&gold_like, Color::Black));

    let mut open_check = Board::from_sfen(OPEN_CHECK).unwrap();
    let expose = Move::normal(
        Square::from_shogi(5, 7),
        Square::from_shogi(4, 6),
        PieceKind::Gin,
        false,
    );
    assert!(generate_moves(&open_check).contains(&expose));
    assert!(
        !generate_legal_moves(&mut open_check).contains(&expose),
        "a move exposing the king to a rook must be illegal"
    );

    let mut capture_evader = Board::from_sfen(CAPTURE_EVADER).unwrap();
    let capture = crate::sfen::move_from_usi("1e5a", &capture_evader).unwrap();
    assert!(is_in_check(&capture_evader, Color::Black));
    assert!(
        generate_legal_moves(&mut capture_evader).contains(&capture),
        "capturing the checking rook must remain a legal evasion"
    );

    let mut last_rank_pawn = Board::from_sfen(LAST_RANK_PAWN).unwrap();
    let pawn_to_last_rank = generate_legal_moves(&mut last_rank_pawn)
        .into_iter()
        .filter(|mv| mv.from == Some(Square::from_shogi(5, 2)) && mv.to == Square::from_shogi(5, 1))
        .collect::<Vec<_>>();
    assert_eq!(pawn_to_last_rank.len(), 1);
    assert!(
        pawn_to_last_rank[0].promote,
        "a last-rank pawn move must promote"
    );

    for sfen in [
        DOUBLE_CHECK,
        GOLD_LIKE_CHECK,
        OPEN_CHECK,
        CAPTURE_EVADER,
        LAST_RANK_PAWN,
    ] {
        assert_legal_moves_restore_everything(sfen);
    }
}

fn is_uchifuzume_reference(board: &mut Board, opponent: Color) -> bool {
    if !is_in_check(board, opponent) {
        return false;
    }
    let pseudos = generate_moves(board);
    !pseudos.into_iter().any(|m| {
        let tok = board.do_move_for_perft(m);
        let escapes = !is_in_check(board, opponent);
        board.undo_move_for_perft(tok);
        escapes
    })
}

fn legal_moves_with_full_nnue_updates(board: &mut Board) -> Vec<Move> {
    let mover = board.side_to_move;
    let opponent = mover.flip();
    let mut legals = Vec::new();
    for m in generate_moves(board) {
        if board
            .piece_at(m.to)
            .is_some_and(|piece| piece.kind == PieceKind::Ou)
        {
            continue;
        }
        let token = board.do_move(m);
        if !is_in_check(board, mover) {
            let uchifuzume = m.is_drop()
                && m.piece_kind == PieceKind::Fu
                && is_uchifuzume_reference(board, opponent);
            if !uchifuzume {
                legals.push(m);
            }
        }
        board.undo_move(token);
    }
    legals
}

#[test]
fn pawn_drop_mate_fast_probe_matches_full_move_probe() {
    let cases = [
        (
            "l+N4knl/6g2/4+P2p1/p2s1Pp1p/1pp1l2P1/P1sK2P1P/1P3S1r1/5G3/LN7 w R2BGSN4Pgp 106",
            false,
        ),
        (
            "l+N4knl/6g2/4+P2p1/p1s2Pp1p/1pp1l2P1/P1sK2P1P/1P3S1r1/5G3/LN7 w R2BGSN3Pg2p 1",
            true,
        ),
    ];
    let to = Square::from_shogi(6, 5);
    for (sfen, expected) in cases {
        let mut board = Board::from_sfen(sfen).expect("pawn-drop fixture must parse");
        let opponent = board.side_to_move.flip();
        let token = board.do_move(Move::drop(to, PieceKind::Fu));
        let actual = is_uchifuzume(&mut board, opponent, to);
        let reference = is_uchifuzume_reference(&mut board, opponent);
        assert_eq!(actual, reference, "fast probe differs for {sfen}");
        assert_eq!(actual, !expected, "unexpected pawn-drop result for {sfen}");
        board.undo_move(token);
    }
}

fn legal_captures_with_full_nnue_updates(board: &mut Board) -> Vec<Move> {
    let mover = board.side_to_move;
    let enemy = board.occ_for(mover.flip());
    let mut legals = Vec::new();
    for m in generate_moves(board) {
        if m.from.is_none() || !enemy.contains(m.to) {
            continue;
        }
        if board
            .piece_at(m.to)
            .is_some_and(|piece| piece.kind == PieceKind::Ou)
        {
            continue;
        }
        let token = board.do_move(m);
        if !is_in_check(board, mover) {
            legals.push(m);
        }
        board.undo_move(token);
    }
    legals
}

#[test]
fn accumulator_skipping_probe_matches_full_update_reference() {
    let mut position = Board::startpos();
    for ply in 0..64usize {
        let original_hash = position.hash();
        let original_acc = position.acc.clone();

        let mut fast = position.clone();
        let fast_moves = generate_legal_moves(&mut fast);
        assert_eq!(
            fast.hash(),
            original_hash,
            "hash changed after legal probe at ply {ply}"
        );
        assert_eq!(
            fast.acc, original_acc,
            "accumulator changed after legal probe at ply {ply}"
        );

        let mut reference = position.clone();
        let reference_moves = legal_moves_with_full_nnue_updates(&mut reference);
        assert_eq!(
            fast_moves, reference_moves,
            "legal moves differ at ply {ply}"
        );
        assert_eq!(reference.hash(), original_hash);
        assert_eq!(reference.acc, original_acc);

        let mut fast_captures_board = position.clone();
        let fast_captures = generate_legal_captures(&mut fast_captures_board);
        let mut reference_captures_board = position.clone();
        let reference_captures =
            legal_captures_with_full_nnue_updates(&mut reference_captures_board);
        assert_eq!(
            fast_captures, reference_captures,
            "legal captures differ at ply {ply}"
        );
        assert_eq!(fast_captures_board.acc, original_acc);

        if fast_moves.is_empty() {
            break;
        }
        let selected = fast_moves[(ply * 17 + 3) % fast_moves.len()];
        position.do_move(selected);
    }
}

#[test]
fn pin_and_evasion_corpus_matches_full_update_reference() {
    const CORPUS: [&str; 3] = [
        // Initial position: pins and evasions absent, but establishes the baseline.
        "lnsgkgsnl/1r5b1/p1ppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        // A rook line toward the king exercises pinned-piece filtering and king safety.
        "4k4/9/9/9/4R4/9/9/9/4K4 b - 1",
        // A checking position exercises the evasion-only legal move path.
        "4k4/9/9/9/4R4/9/9/4r4/4K4 w - 1",
    ];

    for (index, sfen) in CORPUS.iter().enumerate() {
        let mut actual = Board::from_sfen(sfen).expect("corpus SFEN must parse");
        let actual_moves = generate_legal_moves(&mut actual);
        let mut reference = Board::from_sfen(sfen).expect("corpus SFEN must parse");
        let reference_moves = legal_moves_with_full_nnue_updates(&mut reference);
        assert_eq!(
            actual_moves, reference_moves,
            "legal moves differ at corpus {index}"
        );

        let mut actual_captures = Board::from_sfen(sfen).expect("corpus SFEN must parse");
        let actual_captures = generate_legal_captures(&mut actual_captures);
        let mut reference_captures = Board::from_sfen(sfen).expect("corpus SFEN must parse");
        let reference_captures = legal_captures_with_full_nnue_updates(&mut reference_captures);
        assert_eq!(
            actual_captures, reference_captures,
            "legal captures differ at corpus {index}"
        );
    }
}

#[test]
fn branched_legality_corpus_matches_full_update_reference() {
    // Deterministic branches exercise different pins, checks, promotions,
    // captures, and hand-drop states without invoking a long measurement.
    for branch in 0..4usize {
        let mut position = Board::startpos();
        for ply in 0..96usize {
            let mut actual = position.clone();
            let actual_moves = generate_legal_moves(&mut actual);
            let mut reference = position.clone();
            let reference_moves = legal_moves_with_full_nnue_updates(&mut reference);
            assert_eq!(
                actual_moves, reference_moves,
                "legal moves differ at branch {branch}, ply {ply}"
            );

            if actual_moves.is_empty() {
                break;
            }
            let move_index = (branch * 17 + ply * 13) % actual_moves.len();
            let token = position.do_move(actual_moves[move_index]);
            // Keep the state evolution deterministic while also checking
            // that the generated move can be applied and remains reversible.
            if ply % 31 == 30 {
                position.undo_move(token);
                let replay = actual_moves[move_index];
                position.do_move(replay);
            }
        }
    }
}

#[test]
fn extended_seeded_legality_corpus_matches_full_update_reference() {
    // This is intentionally a bounded, deterministic preflight for the
    // future randomized Perft gate: enough branches to revisit checks and
    // pins without turning a unit test into a long measurement.
    const SEEDS: [usize; 8] = [3, 11, 29, 47, 71, 101, 149, 197];
    for seed in SEEDS.iter().copied() {
        let mut position = Board::startpos();
        for ply in 0..256usize {
            let mut actual = position.clone();
            let actual_moves = generate_legal_moves(&mut actual);
            let mut reference = position.clone();
            let reference_moves = legal_moves_with_full_nnue_updates(&mut reference);
            assert_eq!(
                actual_moves, reference_moves,
                "legal moves differ at seed {seed}, ply {ply}"
            );

            if actual_moves.is_empty() {
                break;
            }
            let move_index = (seed + ply * 37 + (ply / 7) * 11) % actual_moves.len();
            position.do_move(actual_moves[move_index]);
        }
    }
}
