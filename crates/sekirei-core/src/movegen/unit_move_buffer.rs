use super::*;

#[test]
fn adaptive_vec_generation_matches_fixed_sink_with_multiple_hands() {
    let sfen = "lnsg1gsnl/5k3/p1pppp1pp/6p2/9/1P4P2/P1PPPP1PP/2G1KG1S1/L+rS4NL w Brbnp 22";
    let mut adaptive_board = Board::from_sfen(sfen).expect("fixture must parse");
    let expected = generate_legal_moves(&mut adaptive_board);

    let mut fixed_board = Board::from_sfen(sfen).expect("fixture must parse");
    let mut fixed = FixedMoveList::new();
    generate_legal_moves_into_fixed(&mut fixed_board, &mut fixed);

    assert_eq!(expected.as_slice(), fixed.as_slice());
    assert_eq!(adaptive_board.hash(), fixed_board.hash());
}

#[test]
fn reusable_buffers_match_owned_move_lists() {
    let mut owned_board = Board::startpos();
    let expected = generate_legal_moves(&mut owned_board);
    let mut buffered_board = Board::startpos();
    let buffered = MoveBuffer::legal(&mut buffered_board);

    assert_eq!(buffered.as_slice(), expected.as_slice());
    assert_eq!(buffered.len(), expected.len());
    assert_eq!(buffered_board.hash(), Board::startpos().hash());

    let mut owned_captures_board =
        Board::from_sfen("lnsgkgsnl/1r5b1/p1ppppppp/6P2/9/9/PPPPPP1PP/1B5R1/LNSGKGSNL b - 1")
            .unwrap();
    let expected_captures = generate_legal_captures(&mut owned_captures_board);
    let mut buffered_captures_board =
        Board::from_sfen("lnsgkgsnl/1r5b1/p1ppppppp/6P2/9/9/PPPPPP1PP/1B5R1/LNSGKGSNL b - 1")
            .unwrap();
    let buffered_captures = MoveBuffer::captures(&mut buffered_captures_board);

    assert_eq!(buffered_captures.as_slice(), expected_captures.as_slice());
    assert_eq!(buffered_captures.len(), expected_captures.len());
}

#[test]
fn quiet_promotion_buffer_does_not_truncate_slider_moves() {
    // Four unpromoted sliders already in the promotion zone can produce
    // more than the old qsearch-local limit of 16 quiet promotions.
    let board = Board::from_sfen("8k/9/R1RB1B3/9/9/9/9/9/4K4 b - 1")
        .expect("promotion-heavy fixture must parse");
    let mut expected = Vec::new();
    quiet_promotions(&board, true, true, |m| expected.push(m));

    assert!(
        expected.len() > 16,
        "fixture must cover the former 16-move truncation"
    );
    let buffered = MoveBuffer::quiet_promotions(&board, true, true);
    assert_eq!(buffered.as_slice(), expected.as_slice());
}

#[test]
fn v2_tactical_buffer_matches_filtered_legal_moves_outside_check() {
    for sfen in [
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "lnsgkgsnl/1r5b1/p1ppppppp/6P2/9/9/PPPPPP1PP/1B5R1/LNSGKGSNL b - 1",
        "4k4/9/4P4/9/9/9/9/9/4K4 b - 1",
    ] {
        let mut full_board = Board::from_sfen(sfen).expect("fixture must parse");
        assert!(!is_in_check(&full_board, full_board.side_to_move));
        let expected: Vec<Move> = MoveBuffer::legal_with_in_check(&mut full_board, false)
            .as_slice()
            .iter()
            .copied()
            .filter(|m| {
                (m.from.is_some() && full_board.piece_at(m.to).is_some())
                    || (m.promote && m.piece_kind == PieceKind::Fu)
            })
            .collect();

        let mut tactical_board = Board::from_sfen(sfen).expect("fixture must parse");
        let actual = MoveBuffer::v2_tacticals_outside_check(&mut tactical_board);
        assert_eq!(actual.as_slice(), expected.as_slice(), "{sfen}");
    }
}

#[test]
fn v2_tactical_buffer_matches_seeded_legal_playouts() {
    for seed in [5usize, 23, 61, 127] {
        let mut position = Board::startpos();
        for ply in 0..128usize {
            let mut full_board = position.clone();
            let legal = MoveBuffer::legal(&mut full_board).as_slice().to_vec();
            if legal.is_empty() {
                break;
            }
            if !is_in_check(&position, position.side_to_move) {
                let expected: Vec<Move> = legal
                    .iter()
                    .copied()
                    .filter(|m| {
                        (m.from.is_some() && position.piece_at(m.to).is_some())
                            || (m.promote && m.piece_kind == PieceKind::Fu)
                    })
                    .collect();
                let actual = MoveBuffer::v2_tacticals_outside_check(&mut position);
                assert_eq!(
                    actual.as_slice(),
                    expected.as_slice(),
                    "seed {seed} ply {ply}"
                );
            }
            let selected = legal[(seed * 17 + ply * 13) % legal.len()];
            position.do_move(selected);
        }
    }
}

#[test]
fn v2_quiet_buffer_matches_filtered_legal_moves_outside_check() {
    for seed in [5usize, 23, 61, 127] {
        let mut position = Board::startpos();
        for ply in 0..128usize {
            let mut full_board = position.clone();
            let legal = MoveBuffer::legal(&mut full_board).as_slice().to_vec();
            if legal.is_empty() {
                break;
            }
            if !is_in_check(&position, position.side_to_move) {
                let expected: Vec<Move> = legal
                    .iter()
                    .copied()
                    .filter(|m| {
                        !((m.from.is_some() && position.piece_at(m.to).is_some())
                            || (m.promote && m.piece_kind == PieceKind::Fu))
                    })
                    .collect();
                let mut actual = Vec::new();
                generate_legal_v2_quiets_into(&mut position, &mut actual, |_| true);
                assert_eq!(
                    actual.as_slice(),
                    expected.as_slice(),
                    "seed {seed} ply {ply}"
                );
            }
            let selected = legal[(seed * 17 + ply * 13) % legal.len()];
            position.do_move(selected);
        }
    }
}

#[test]
fn two_ply_undo_cannot_reuse_a_grandchild_legality_cache() {
    // Exact FG5-C correctness-soak root where stale same-side cache data
    // made an illegal silver drop appear to evade check. A grandchild is
    // also Black-to-move; after two undos its cached constraints must not
    // be accepted for the restored parent board.
    const SFEN: &str = "6snl/1k3g3/lN2pp1pp/bnpp1P3/p8/4P2P1/P1P3P1P/BS7/LNG2K2L b 2RGS2Pgs2p 67";
    let mut expected_board = Board::from_sfen(SFEN).expect("fixture must parse");
    let expected = generate_legal_moves(&mut expected_board);

    let mut board = Board::from_sfen(SFEN).expect("fixture must parse");
    let hash = board.hash();
    let acc = board.acc.clone();
    let first = MoveBuffer::legal(&mut board).as_slice()[0];
    let first_token = board.do_move_for_search(first);
    let reply = MoveBuffer::legal(&mut board).as_slice()[0];
    let reply_token = board.do_move_for_search(reply);
    // Populate a Black-to-move cache in the grandchild, then unwind to
    // the Black-to-move parent. This used to leave the stale mask valid.
    let _grandchild_moves = MoveBuffer::legal(&mut board);
    board.undo_move_for_search(reply_token);
    board.undo_move_for_search(first_token);

    let actual = MoveBuffer::legal(&mut board);
    assert_eq!(actual.as_slice(), expected.as_slice());
    assert_eq!(board.hash(), hash);
    assert_eq!(board.acc, acc);
}

#[test]
fn packed_buffer_round_trips_legal_moves() {
    let mut ordinary_board = Board::startpos();
    let expected = generate_legal_moves(&mut ordinary_board);
    let mut packed_board = Board::startpos();
    let mut packed = PackedMoveList::new();
    generate_legal_moves_into_packed(&mut packed_board, &mut packed);

    let expanded: Vec<Move> = packed
        .as_slice()
        .iter()
        .map(|mv| mv.to_move().expect("generated move must decode"))
        .collect();
    assert_eq!(expanded, expected);
}

#[test]
fn narrow_buffer_round_trips_startpos_and_drop_positions() {
    for sfen in [
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "4k4/9/9/9/9/9/9/9/4K4 b RBGSNLrbgsnlp 1",
    ] {
        let mut expected_board = Board::from_sfen(sfen).expect("fixture must parse");
        let expected = generate_legal_moves(&mut expected_board);
        let mut narrow_board = Board::from_sfen(sfen).expect("fixture must parse");
        let mut narrow = NarrowMoveList::new();
        generate_legal_moves_into_narrow(&mut narrow_board, &mut narrow);

        let expanded: Vec<Move> = narrow
            .as_slice()
            .iter()
            .map(|mv| {
                mv.to_move(&narrow_board)
                    .expect("generated move must decode")
            })
            .collect();
        assert_eq!(expanded, expected, "narrow move round trip for {sfen}");
    }
}

#[test]
fn known_check_state_buffers_match_self_contained_generation() {
    for sfen in [
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "4k4/9/9/9/4R4/9/9/4r4/4K4 w - 1",
    ] {
        let mut reference = Board::from_sfen(sfen).expect("fixture must parse");
        let in_check = is_in_check(&reference, reference.side_to_move);
        let expected = generate_legal_moves(&mut reference);

        let mut hinted = Board::from_sfen(sfen).expect("fixture must parse");
        let actual = MoveBuffer::legal_with_in_check(&mut hinted, in_check);
        assert_eq!(actual.as_slice(), expected.as_slice());

        let mut hinted_into = Board::from_sfen(sfen).expect("fixture must parse");
        let mut hinted_moves = FixedMoveList::new();
        diagnostic_legal_with_check_hint_into(&mut hinted_into, in_check, &mut hinted_moves);
        assert_eq!(hinted_moves.as_slice(), expected.as_slice());

        let mut capture_reference = Board::from_sfen(sfen).expect("fixture must parse");
        let expected_captures = generate_legal_captures(&mut capture_reference);
        let mut capture_hinted = Board::from_sfen(sfen).expect("fixture must parse");
        let actual_captures = MoveBuffer::captures_with_in_check(&mut capture_hinted, in_check);
        assert_eq!(actual_captures.as_slice(), expected_captures.as_slice());
    }
}

#[test]
fn legal_move_cache_survives_nested_do_undo() {
    for sfen in [
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "lnsg1gsnl/5k3/p1pppp1pp/6p2/9/1P4P2/P1PPPP1PP/2G1KG1S1/L+rS4NL w Brbnp 22",
    ] {
        let mut board = Board::from_sfen(sfen).expect("fixture must parse");
        let original = generate_legal_moves(&mut board).to_vec();
        let first = original[0];
        let first_token = board.do_move_for_search(first);

        let after_first = generate_legal_moves(&mut board).to_vec();
        let second = after_first.first().copied();
        let second_token = second.map(|mv| board.do_move_for_search(mv));
        let _after_second = generate_legal_moves(&mut board).to_vec();

        if let Some(token) = second_token {
            board.undo_move_for_search(token);
        }
        assert_eq!(
            generate_legal_moves(&mut board).as_slice(),
            after_first.as_slice(),
            "legal cache after nested undo for {sfen}"
        );

        board.undo_move_for_search(first_token);
        assert_eq!(
            generate_legal_moves(&mut board).as_slice(),
            original.as_slice(),
            "legal cache after root undo for {sfen}"
        );
    }
}

#[test]
fn legal_vec_cold_path_reserves_reusable_capacity() {
    let mut board = Board::startpos();
    let mut moves = Vec::new();
    generate_legal_moves_into(&mut board, &mut moves);
    assert!(moves.capacity() >= 128);
    assert!(!moves.is_empty());
}

#[test]
fn pawn_file_cache_skips_same_file_quiet_and_handles_fallback() {
    let mut board = Board::startpos();
    let original = board.pawn_files(board.side_to_move);

    let same_file = Move::normal(
        Square::from_shogi(7, 7),
        Square::from_shogi(7, 6),
        PieceKind::Fu,
        false,
    );
    let token = board.do_move_for_search(same_file);
    assert_eq!(board.pawn_files(Color::Black), original);
    board.undo_move_for_search(token);
    assert_eq!(board.pawn_files(Color::Black), original);

    // The public transition accepts a low-level non-standard move too;
    // retain the old cross-file update for callers that rely on it.
    let cross_file = Move::normal(
        Square::from_shogi(7, 7),
        Square::from_shogi(6, 8),
        PieceKind::Fu,
        false,
    );
    let expected = original.and_not(Bitboard::file_bb(Square::from_shogi(7, 7).file_0()))
        | Bitboard::file_bb(Square::from_shogi(6, 8).file_0());
    let token = board.do_move_for_search(cross_file);
    assert_eq!(board.pawn_files(Color::Black), expected);
    board.undo_move_for_search(token);
    assert_eq!(board.pawn_files(Color::Black), original);
}

#[test]
fn kingless_diagnostic_positions_fail_closed_without_inventing_checks() {
    let board = Board::from_sfen("9/9/9/9/9/9/9/9/9 b R 1").unwrap();
    let drop = Move::drop(Square::from_shogi(5, 5), PieceKind::Hisha);

    assert!(!move_gives_direct_check(&board, drop));
    assert!(
        CheckSquares::new(&board)
            .0
            .iter()
            .all(|squares| squares.is_empty())
    );
    assert!(discovered_check_candidates(&board).is_empty());
    assert!(!king_destination_is_safe(&board, Color::Black, drop));
    assert!(!pawn_drop_has_king_escape(
        &board,
        Color::Black,
        Square::from_shogi(5, 5)
    ));
    assert_eq!(diagnostic_king_safety_scan(&board), 0);
}

#[test]
fn contact_check_limits_king_mobility_only_when_the_king_is_constrained() {
    let contact = Square::from_shogi(5, 2);
    let distant = Square::from_shogi(5, 3);
    for (sfen, checker, expected) in [
        ("3gkg3/4G4/4R4/9/9/9/9/9/K8 w - 1", contact, true),
        ("3gk4/4R4/4R4/9/9/9/9/9/K8 w - 1", contact, true),
        ("4k4/4P4/4R4/9/9/9/9/9/K8 w - 1", contact, false),
        ("3gkg3/9/4R4/9/9/9/9/9/K8 w - 1", distant, false),
    ] {
        let mut board = Board::from_sfen(sfen).unwrap();
        assert!(is_in_check(&board, board.side_to_move));
        let legal_king_moves = generate_legal_moves(&mut board)
            .iter()
            .filter(|m| m.piece_kind == PieceKind::Ou && m.from.is_some())
            .count();
        let king = board.king_square(board.side_to_move).unwrap();
        let neighbors = KING_ATTACKS[king.index() as usize];
        assert_eq!(
            neighbors.contains(checker) && legal_king_moves <= 1,
            expected
        );
        assert_eq!(
            contact_check_limits_king_mobility(&board, checker),
            expected
        );
    }
}
