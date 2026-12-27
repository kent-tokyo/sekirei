use super::*;
use crate::sfen::{move_from_usi, move_to_usi};

#[test]
fn shared_facts_keep_terminal_priority_and_both_fields() {
    let mut solver = bounds_test_solver(7);
    solver.save_result(123, 2, 0, INF, false);
    let bound = solver.facts.get(&123).unwrap().bounds.proof_min_remaining;
    solver.facts.entry(123).or_default().terminal = Some((INF, 0));
    assert_eq!(solver.lookup_with_dependency(123, 2), (INF, 0, false));
    assert_eq!(
        solver.facts.get(&123).unwrap().bounds.proof_min_remaining,
        bound
    );
    solver.save_result(123, 2, INF, 0, false);
    assert!(solver.facts.get(&123).unwrap().bounds.conflicted);
    assert_eq!(solver.lookup_with_dependency(123, 2), (INF, 0, false));
}

#[test]
fn mate_hasher_byte_writes_preserve_stream_order() {
    let mut together = MateHasher::default();
    together.write(b"mate");
    let mut split = MateHasher::default();
    split.write(b"ma");
    split.write(b"te");
    let mut reordered = MateHasher::default();
    reordered.write(b"team");
    assert_eq!(together.finish(), split.finish());
    assert_ne!(together.finish(), reordered.finish());
}

#[test]
fn proof_table_preserves_three_ply_mate_after_shallow_prewarm() {
    let original = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let before = crate::sfen::board_to_sfen(&original);
    let hash = original.hash();
    let oracle = analyze_mate(&original, 3, 10_000);
    assert_eq!(oracle.invalid_reason, None);
    assert!(!oracle.aborted);
    assert_eq!(oracle.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(oracle.shortest_proof_ply(), Some(3));

    // Artificial cache-context contrast, not a public legal-history reproducer.
    // Remaining zero is the direct-root-cut control; remaining one stores
    // shallow child results that previously suppressed the three-ply proof.
    for remaining in [0, 1] {
        let mut board = original.clone();
        let mut solver = Solver {
            table: MateMap::default(),
            expansions: MateMap::default(),
            seeds: MateMap::default(),
            progress: MateMap::default(),
            facts: MateMap::default(),
            path: Vec::new(),
            nodes: 0,
            node_limit: 10_000,
            max_ply: 3,
            deadline: None,
            aborted: false,
            stop_flag: None,
            depth_cutoff: false,
        };
        let starting_ply = 3 - remaining;
        solver.mid(&mut board, INF - 1, INF - 1, true, starting_ply);
        assert!(!solver.aborted);
        assert_eq!(solver.lookup(hash, starting_ply), (INF, 0));
        assert!(solver.path.is_empty());
        assert_eq!(board.hash(), hash);
        assert_eq!(crate::sfen::board_to_sfen(&board), before);

        // Reuse the same solver, table, board and total node budget.
        solver.mid(&mut board, INF - 1, INF - 1, true, 0);
        assert!(!solver.aborted, "prewarm remaining={remaining}");
        assert_eq!(solver.lookup(hash, 0).0, 0, "remaining={remaining}");
        assert!(solver.path.is_empty());
        assert_eq!(board.hash(), hash);
        assert_eq!(crate::sfen::board_to_sfen(&board), before);

        // A proof-number flag alone is insufficient: extract and replay all
        // defending replies using the same warmed solver's table.
        let mut extraction_nodes = 0;
        let mut proof_path = vec![hash];
        let tree = extract_proof_tree(
            &solver,
            &mut board,
            true,
            0,
            &mut proof_path,
            &mut extraction_nodes,
            ReplayLimits {
                nodes: 10_000,
                max_ply: 3,
                interrupt: ProofInterrupt::default(),
            },
        )
        .expect("warmed table must supply a complete three-ply proof");
        assert_eq!(proof_path, vec![hash]);
        assert!(tree.longest_line_ply() <= 3);
        let replay = verify_mate_proof_tree(
            &board,
            &tree,
            3,
            10_000,
            MatePositionPolicy::RequireBothKings,
        );
        assert_eq!(replay.invalid_reason, None);
        assert_eq!(replay.stop_reason, None);
        assert!(replay.verified);
        assert_eq!(board.hash(), hash);
        assert_eq!(crate::sfen::board_to_sfen(&board), before);
    }
}

#[test]
fn existence_proof_and_replay_respect_three_ply_boundary() {
    let board = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let before = crate::sfen::board_to_sfen(&board);
    let hash = board.hash();
    for max_ply in [1, 2] {
        let proof = prove_mate_existence(
            &board,
            proof_limits(max_ply, 10_000),
            MatePositionPolicy::RequireBothKings,
        );
        assert_eq!(proof.invalid_reason, None);
        assert_eq!(proof.stop_reason, Some(MateProofStop::SearchNoProof));
        assert!(proof.tree.is_none());
        // SearchNoProof is an incomplete existence result, not a NoMate label.
        assert_eq!(board.hash(), hash);
        assert_eq!(crate::sfen::board_to_sfen(&board), before);
    }

    let proof = prove_mate_existence(
        &board,
        proof_limits(3, 10_000),
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(proof.invalid_reason, None);
    assert_eq!(proof.stop_reason, None);
    let tree = proof.tree.expect("three-ply proof");
    assert_eq!(tree.longest_line_ply(), 3);
    let too_short = verify_mate_proof_tree(
        &board,
        &tree,
        2,
        10_000,
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(too_short.invalid_reason, None);
    assert!(!too_short.verified);
    assert_eq!(
        too_short.stop_reason,
        Some(MateProofStop::VerificationFailed)
    );
    let replay = verify_mate_proof_tree(
        &board,
        &tree,
        3,
        10_000,
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(replay.invalid_reason, None);
    assert_eq!(replay.stop_reason, None);
    assert!(replay.verified);
    assert_eq!(board.hash(), hash);
    assert_eq!(crate::sfen::board_to_sfen(&board), before);
}

#[test]
#[ignore = "run explicitly in CI without coverage instrumentation"]
fn existence_proof_handles_fourth_public_diagram_within_fixed_budget() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let board =
                Board::from_sfen("4pR3/2n4p1/4k4/6p2/2p2B3/5L3/2N6/9/9 b 2Srb4g2s2n3l14p 1")
                    .unwrap();
            let before = crate::sfen::board_to_sfen(&board);
            let hash = board.hash();
            // Fixed work bounds, with no machine-dependent elapsed-time test.
            let mut limits = proof_limits(25, 4_000_000);
            limits.extraction_nodes = 100_000;
            limits.verification_nodes = 100_000;
            let proof =
                prove_mate_existence(&board, limits, MatePositionPolicy::AllowMissingAttackerKing);
            assert_eq!(proof.invalid_reason, None);
            assert_eq!(proof.stop_reason, None);
            assert!(proof.search_nodes <= 4_000_000);
            assert!(proof.extraction_nodes <= 100_000);
            assert!(proof.verification_nodes <= 100_000);
            let tree = proof.tree.expect("verified proof within fixed budget");
            // This bounds the returned strategy; it does not assert the
            // shortest mate distance or uniqueness of the first move.
            assert!(tree.longest_line_ply() <= 25);
            let replay = verify_mate_proof_tree(
                &board,
                &tree,
                25,
                100_000,
                MatePositionPolicy::AllowMissingAttackerKing,
            );
            assert_eq!(replay.invalid_reason, None);
            assert_eq!(replay.stop_reason, None);
            assert!(replay.verified);
            assert_eq!(board.hash(), hash);
            assert_eq!(crate::sfen::board_to_sfen(&board), before);
        })
        .unwrap()
        .join()
        .unwrap();
}

// These tests exercise the direction and provenance of shared conclusions,
// not performance qualification.
fn bounds_test_solver(max_ply: u32) -> Solver {
    Solver {
        table: MateMap::default(),
        expansions: MateMap::default(),
        seeds: MateMap::default(),
        progress: MateMap::default(),
        facts: MateMap::default(),
        path: Vec::new(),
        nodes: 0,
        node_limit: 10_000,
        max_ply,
        deadline: None,
        aborted: false,
        stop_flag: None,
        depth_cutoff: false,
    }
}

#[test]
fn bounded_disproof_is_shared_only_toward_smaller_remaining() {
    let mut board = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let hash = board.hash();
    let before = crate::sfen::board_to_sfen(&board);
    let oracle = analyze_mate(&board, 1, 10_000);
    assert_eq!(oracle.invalid_reason, None);
    assert!(!oracle.aborted);
    assert_eq!(oracle.outcome, MateAnalysisOutcome::NoMate);

    let mut solver = bounds_test_solver(5);
    solver.mid(&mut board, INF - 1, INF - 1, true, 4);
    assert!(!solver.aborted);
    assert_eq!(solver.lookup_with_dependency(hash, 4), (INF, 0, false));
    assert_eq!(solver.lookup_with_dependency(hash, 5), (INF, 0, false));
    assert_eq!(solver.lookup(hash, 3), (1, 1)); // remaining two
    assert_eq!(solver.lookup(hash, 2), (1, 1)); // remaining three
    assert!(solver.path.is_empty());
    assert_eq!(board.hash(), hash);
    assert_eq!(crate::sfen::board_to_sfen(&board), before);
}

#[test]
fn completed_proof_is_shared_only_toward_larger_remaining() {
    let mut board = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let hash = board.hash();
    let before = crate::sfen::board_to_sfen(&board);
    let oracle = analyze_mate(&board, 3, 10_000);
    assert_eq!(oracle.invalid_reason, None);
    assert!(!oracle.aborted);
    assert_eq!(oracle.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(oracle.shortest_proof_ply(), Some(3));

    let mut solver = bounds_test_solver(5);
    solver.mid(&mut board, INF - 1, INF - 1, true, 2);
    assert!(!solver.aborted);
    assert_eq!(solver.lookup_with_dependency(hash, 2), (0, INF, false));
    assert_eq!(solver.lookup_with_dependency(hash, 1), (0, INF, false));
    assert_eq!(solver.lookup_with_dependency(hash, 0), (0, INF, false));
    assert_ne!(solver.lookup(hash, 3).0, 0); // remaining two is insufficient

    // Replay a strategy extracted using the larger-remaining shared root.
    let mut path = vec![hash];
    let mut nodes = 0;
    let tree = extract_proof_tree(
        &solver,
        &mut board,
        true,
        0,
        &mut path,
        &mut nodes,
        ReplayLimits {
            nodes: 10_000,
            max_ply: 5,
            interrupt: ProofInterrupt::default(),
        },
    )
    .expect("shared positive bound must retain an extractable proof");
    let replay = verify_mate_proof_tree(
        &board,
        &tree,
        5,
        10_000,
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(replay.invalid_reason, None);
    assert_eq!(replay.stop_reason, None);
    assert!(replay.verified);
    assert!(solver.path.is_empty());
    assert_eq!(path, vec![hash]);
    assert_eq!(board.hash(), hash);
    assert_eq!(crate::sfen::board_to_sfen(&board), before);
}

#[test]
fn tainted_and_unfinished_results_stay_in_the_exact_depth_table() {
    let mut solver = bounds_test_solver(7);
    solver.save_result(11, 4, 0, INF, true);
    assert_eq!(solver.lookup_with_dependency(11, 4), (0, INF, true));
    assert_eq!(solver.lookup(11, 3), (1, 1));
    assert!(!solver.facts.contains_key(&11));
    solver.save_result(12, 4, INF, 0, true);
    assert_eq!(solver.lookup_with_dependency(12, 4), (INF, 0, true));
    assert_eq!(solver.lookup(12, 5), (1, 1));
    assert!(!solver.facts.contains_key(&12));
    // Unfinished numbers are a search-order hint shared across depths;
    // they never become a conclusion at any depth.
    solver.save_result(13, 4, 2, 9, false);
    assert_eq!(solver.lookup_with_dependency(13, 4), (2, 9, false));
    assert_eq!(solver.lookup(13, 3), (2, 9));
    assert_eq!(solver.lookup(13, 5), (2, 9));
    assert!(!solver.facts.contains_key(&13));
    // A later unfinished save replaces an exact-depth conclusion at that
    // depth only; other depths keep theirs.
    solver.save_result(14, 4, 0, INF, true);
    solver.save_result(14, 3, 0, INF, true);
    solver.save_result(14, 4, 3, 3, false);
    assert_eq!(solver.lookup(14, 4), (3, 3));
    assert_eq!(solver.lookup_with_dependency(14, 3), (0, INF, true));
}

#[test]
fn solved_dependency_requires_the_relevant_independent_children() {
    // OR proof and AND disproof need one independent witnessing child.
    assert!(aggregate_path_dependency(true, 0, INF, true, false, false));
    assert!(!aggregate_path_dependency(true, 0, INF, true, true, false));
    assert!(aggregate_path_dependency(false, INF, 0, true, false, false));
    assert!(!aggregate_path_dependency(false, INF, 0, true, false, true));
    // OR disproof and AND proof depend on all children, even when one child
    // supplies an independent result. An unfinished result is conservative.
    assert!(aggregate_path_dependency(true, INF, 0, true, false, true));
    assert!(aggregate_path_dependency(false, 0, INF, true, true, false));
    assert!(aggregate_path_dependency(true, 3, 5, true, false, false));
    assert!(!aggregate_path_dependency(true, INF, 0, false, false, true));
    assert!(!aggregate_path_dependency(
        false, 0, INF, false, true, false
    ));
}

#[test]
fn contradictory_completed_bounds_disable_range_reuse_and_taint_fallback() {
    let mut solver = bounds_test_solver(7);
    solver.save_result(21, 4, 0, INF, false); // mate within remaining three
    solver.save_result(21, 3, INF, 0, false); // incompatible no mate within four
    assert!(solver.facts.get(&21).unwrap().bounds.conflicted);
    assert_eq!(solver.lookup_with_dependency(21, 4), (0, INF, true));
    assert_eq!(solver.lookup_with_dependency(21, 3), (INF, 0, true));
    assert_eq!(solver.lookup_with_dependency(21, 2), (1, 1, true));
    assert_eq!(solver.lookup_with_dependency(21, 5), (1, 1, true));
    solver.save_result(21, 6, INF, 0, false);
    assert!(solver.facts.get(&21).unwrap().bounds.conflicted);
    assert_eq!(solver.lookup_with_dependency(21, 7), (1, 1, true));
}

const ALREADY_CHECKED_SFEN: &str = "4k4/2S3S2/3S1S3/4R4/9/9/9/9/4K4 b - 1";
const DISTANT_ROOK_MATE_SFEN: &str = "4k4/2S3S2/2SGpGS2/9/4R4/9/9/9/4K4 b - 1";
const SHORTEST_THREE_SFEN: &str = "4k4/9/2G3S2/5R3/2GG5/9/9/9/4K4 b - 1";
// This position was generated by a deterministic legal playout and then
// independently verified by the complete analyzer below.
const UNIQUE_FIVE_SFEN: &str =
    "lnS1k2nl/3sr1G2/2p+Pb3p/p3Sp1p1/PpP2P1P1/5Gp2/LPN2gP1P/2+p+pr1G1L/Kb2S2N1 w P 110";
const MISLABELLED_FIVE_SFEN: &str = "2S1k4/2G6/5R3/9/2RG5/9/9/9/4K4 b - 1";
const SINGLE_KING_SEVEN_SFEN: &str = "6p1p/5g3/6kBR/9/6Ns1/9/9/9/9 b rb3g3s3n4l16p 1";
const FUTILE_INTERPOSITION_ELEVEN_SFEN: &str = "6s2/7Pk/5B3/4+B4/7N1/9/9/9/K8 b 2r4g3s3n4l17p 1";
const FUTILE_INTERPOSITION_NINE_SFEN: &str = "9/6p1k/7P1/6nB1/5R3/7L1/9/9/K8 b rb4g4s3n3l16p 1";

fn proof_limits(max_ply: u32, search_nodes: u64) -> MateProofLimits {
    MateProofLimits {
        search_nodes,
        max_ply,
        deadline: None,
        extraction_nodes: 20_000,
        verification_nodes: 20_000,
    }
}

#[test]
fn existence_proof_replays_one_ply_and_respects_separate_limits() {
    let board = Board::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
    let before = crate::sfen::board_to_sfen(&board);
    let verified = prove_mate_existence(
        &board,
        proof_limits(1, 100_000),
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(verified.stop_reason, None);
    let tree = verified.tree.unwrap();
    assert_eq!(tree.longest_line_ply(), 1);
    assert_eq!(tree.representative_line().len(), 1);
    assert!(
        verify_mate_proof_tree(&board, &tree, 1, 100, MatePositionPolicy::RequireBothKings,)
            .verified
    );
    assert_eq!(
        verify_mate_proof_tree(
            &board,
            &MateProofTree::Defense {
                replies: Vec::new()
            },
            1,
            100,
            MatePositionPolicy::RequireBothKings,
        )
        .stop_reason,
        Some(MateProofStop::VerificationFailed),
    );
    assert_eq!(crate::sfen::board_to_sfen(&board), before);

    let mut cut = proof_limits(1, 100_000);
    cut.extraction_nodes = 0;
    let result = prove_mate_existence(&board, cut, MatePositionPolicy::RequireBothKings);
    assert_eq!(result.stop_reason, Some(MateProofStop::ExtractionNodes));
    assert!(result.tree.is_none());
    cut.extraction_nodes = 100;
    cut.verification_nodes = 0;
    let result = prove_mate_existence(&board, cut, MatePositionPolicy::RequireBothKings);
    assert_eq!(result.stop_reason, Some(MateProofStop::VerificationNodes));
    assert!(result.tree.is_none());
    cut.search_nodes = 0;
    let result = prove_mate_existence(&board, cut, MatePositionPolicy::RequireBothKings);
    assert_eq!(result.stop_reason, Some(MateProofStop::SearchNodes));
    assert_eq!(result.search_nodes, 0);
    cut.search_nodes = 1;
    let result = prove_mate_existence(&board, cut, MatePositionPolicy::RequireBothKings);
    assert_eq!(result.stop_reason, Some(MateProofStop::SearchNodes));
    assert_eq!(result.search_nodes, 1);
}

#[test]
fn existence_proof_validates_problem_position_and_deadline() {
    let missing = Board::from_sfen("4k4/9/4P4/9/9/9/9/9/9 b G 1").unwrap();
    let invalid = prove_mate_existence(
        &missing,
        proof_limits(1, 100),
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(
        invalid.invalid_reason,
        Some(MateInOneInvalidReason::MissingAttackerKing)
    );
    assert_eq!(invalid.search_nodes, 0);
    let forged = MateProofTree::Defense {
        replies: Vec::new(),
    };
    let invalid_replay = verify_mate_proof_tree(
        &missing,
        &forged,
        1,
        100,
        MatePositionPolicy::RequireBothKings,
    );
    assert!(!invalid_replay.verified);
    assert_eq!(
        invalid_replay.invalid_reason,
        Some(MateInOneInvalidReason::MissingAttackerKing)
    );
    assert_eq!(invalid_replay.nodes, 0);

    let no_proof = prove_mate_existence(
        &Board::startpos(),
        proof_limits(1, 100),
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(no_proof.stop_reason, Some(MateProofStop::SearchNoProof));
    assert!(no_proof.tree.is_none());

    let mut cut = proof_limits(1, 100);
    cut.deadline = Some(Instant::now());
    let timed = prove_mate_existence(
        &Board::startpos(),
        cut,
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(timed.stop_reason, Some(MateProofStop::SearchDeadline));
    assert_eq!(timed.search_nodes, 0);
}

#[test]
fn existence_proof_handles_three_public_diagrams() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let cases = [
                ("6knl/4+R4/8p/8g/7rb/6p2/9/9/9 b SLb3g3s3n2l16p 1", "L*3e"),
                ("5n2k/4+b3l/4+R4/9/9/6N2/9/9/9 b BSNr4g3sn3l18p 1", "N*2c"),
                ("9/2l6/r2G1B3/2k6/1R7/9/2+B6/9/9 b GN2g4s3n3l18p 1", "6c7c"),
            ];
            for (sfen, first) in cases {
                let board = Board::from_sfen(sfen).unwrap();
                let proof = prove_mate_existence(
                    &board,
                    proof_limits(17, 1_000_000),
                    MatePositionPolicy::AllowMissingAttackerKing,
                );
                assert_eq!(proof.stop_reason, None, "{sfen}: {proof:?}");
                let tree = proof.tree.expect("verified proof");
                assert_eq!(move_to_usi(tree.representative_line()[0]), first);
                assert!(tree.longest_line_ply() <= 17);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn existence_proof_replays_white_drop_and_promotion() {
    let white = Board::from_sfen("9/9/9/9/9/9/4p4/9/4K4 w g 1").unwrap();
    let proof = prove_mate_existence(
        &white,
        proof_limits(1, 100_000),
        MatePositionPolicy::AllowMissingAttackerKing,
    );
    assert_eq!(proof.stop_reason, None);
    let tree = proof.tree.expect("white proof");
    assert_eq!(move_to_usi(tree.representative_line()[0]), "G*5h");
    assert!(
        verify_mate_proof_tree(
            &white,
            &tree,
            1,
            100,
            MatePositionPolicy::AllowMissingAttackerKing,
        )
        .verified
    );

    let promotion = Board::from_sfen(DISTANT_ROOK_MATE_SFEN).unwrap();
    let proof = prove_mate_existence(
        &promotion,
        proof_limits(1, 100_000),
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(proof.stop_reason, None);
    assert!(proof.tree.is_some());
    for first in ["5e5c", "5e5c+"] {
        let forged = MateProofTree::Attack {
            mv: move_from_usi(first, &promotion).unwrap(),
            next: Box::new(MateProofTree::Defense { replies: vec![] }),
        };
        assert!(
            verify_mate_proof_tree(
                &promotion,
                &forged,
                1,
                100,
                MatePositionPolicy::RequireBothKings,
            )
            .verified,
            "{first}"
        );
    }
}

#[test]
fn verification_rejects_illegal_pawn_drop_mate_and_missing_reply() {
    let pawn = Board::from_sfen("8k/9/7G1/9/9/9/9/9/9 b P 1").unwrap();
    let forged = MateProofTree::Attack {
        mv: Move::drop(crate::square::Square::from_shogi(1, 2), PieceKind::Fu),
        next: Box::new(MateProofTree::Defense { replies: vec![] }),
    };
    let result = verify_mate_proof_tree(
        &pawn,
        &forged,
        1,
        100,
        MatePositionPolicy::AllowMissingAttackerKing,
    );
    assert_eq!(result.stop_reason, Some(MateProofStop::VerificationFailed));

    let start = Board::startpos();
    let non_check = MateProofTree::Attack {
        mv: move_from_usi("7g7f", &start).unwrap(),
        next: Box::new(MateProofTree::Defense {
            replies: Vec::new(),
        }),
    };
    assert_eq!(
        verify_mate_proof_tree(
            &start,
            &non_check,
            1,
            100,
            MatePositionPolicy::RequireBothKings,
        )
        .stop_reason,
        Some(MateProofStop::VerificationFailed),
    );

    let board = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let proof = prove_mate_existence(
        &board,
        proof_limits(3, 100_000),
        MatePositionPolicy::RequireBothKings,
    );
    assert_eq!(proof.stop_reason, None);
    let mut tree = proof.tree.expect("three-ply proof");
    let MateProofTree::Attack { ref mut next, .. } = tree else {
        panic!("root must attack")
    };
    let MateProofTree::Defense { ref mut replies } = **next else {
        panic!("defender must have replies")
    };
    assert!(!replies.is_empty());
    replies.pop();
    let result =
        verify_mate_proof_tree(&board, &tree, 3, 100, MatePositionPolicy::RequireBothKings);
    assert_eq!(result.stop_reason, Some(MateProofStop::VerificationFailed));
}

#[test]
fn in_game_proof_avoids_a_fourth_occurrence_of_a_proof_child() {
    let board = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let limits = proof_limits(3, 100_000);
    let root = board.hash();
    let baseline =
        prove_mate_existence_with_history(&board, &PositionHistory::initial(root), limits);
    let baseline = baseline.tree.expect("three-ply proof in a fresh game");
    let first_move = baseline.representative_line()[0];
    let mut child = board.clone();
    child.do_move_for_search(first_move);
    let child_hash = child.hash();

    // Synthetic history: the positions with these hashes were recorded
    // before the proof root. The repetition rule depends on their count.
    let history_with_occurrences = |occurrences| {
        let mut history = PositionHistory::initial(child_hash);
        for _ in 1..occurrences {
            history.push_after_move(child_hash, board.side_to_move, true);
        }
        history.push_after_move(root, board.side_to_move.flip(), false);
        history
    };
    let twice = prove_mate_existence_with_history(&board, &history_with_occurrences(2), limits);
    assert_eq!(twice.tree.unwrap().representative_line()[0], first_move);

    let thrice = prove_mate_existence_with_history(&board, &history_with_occurrences(3), limits);
    if let Some(tree) = thrice.tree {
        assert_ne!(tree.representative_line()[0], first_move);
    }
    let replay = verify_mate_proof_tree_on_path(
        &board,
        &baseline,
        3,
        100,
        MatePositionPolicy::RequireBothKings,
        &mut vec![child_hash, root],
    );
    assert_eq!(replay.stop_reason, Some(MateProofStop::VerificationFailed));
    assert_eq!(board.hash(), root);
}

#[test]
fn in_game_proof_rejects_a_terminal_or_mismatched_history() {
    let board = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let root = board.hash();
    let limits = proof_limits(3, 100_000);
    let mut history = PositionHistory::initial(root);
    for _ in 0..3 {
        history.push_after_move(root, board.side_to_move.flip(), false);
    }
    assert!(history.outcome_at_current_position().is_some());
    for history in [history, PositionHistory::initial(root ^ 1)] {
        let proof = prove_mate_existence_with_history(&board, &history, limits);
        assert!(proof.tree.is_none());
        assert_eq!(proof.search_nodes, 0);
        assert_eq!(proof.stop_reason, Some(MateProofStop::VerificationFailed));
    }
}

#[test]
fn proof_replay_rejects_repeated_path_and_restores_board() {
    let mut board = Board::startpos();
    let mv = move_from_usi("7g7f", &board).unwrap();
    let before = crate::sfen::board_to_sfen(&board);
    let mut after = board.clone();
    after.do_move_for_search(mv);
    let mut path = vec![board.hash(), after.hash()];
    let outcome: Result<(), TreeWorkStop> = with_proof_child(&mut board, mv, &mut path, |_, _| {
        panic!("repeated position must not be replayed")
    });
    assert_eq!(outcome, Err(TreeWorkStop::Invalid));
    assert_eq!(crate::sfen::board_to_sfen(&board), before);
    assert_eq!(path.len(), 2);
}

fn solution_strings(sfen: &str) -> Vec<String> {
    let board = Board::from_sfen(sfen).expect("fixture must parse");
    analyze_mate_in_one(&board)
        .solutions
        .into_iter()
        .map(move_to_usi)
        .collect()
}

fn assert_mates(sfen: &str) {
    let board = Board::from_sfen(sfen).unwrap();
    let result = solve_mate(&board, 100_000, 15, None);
    let m = result.mate_move.expect("mate expected");
    let mut after = board.clone();
    after.do_move_for_search(m);
    assert!(is_in_check(&after, after.side_to_move));
}

#[test]
fn finds_mate_in_one() {
    assert_mates("k8/2K6/9/9/4R4/9/9/9/9 b - 1");
}

#[test]
fn finds_head_gold_drop_mate() {
    // Gold drop on the king's head, supported by a pawn.
    assert_mates("4k4/9/4P4/9/9/9/9/9/4K4 b G 1");
}

#[test]
fn discovered_check_candidates_find_the_single_blocker() {
    // Black rook 5i behind a black silver 5e on the white king's file.
    let board = Board::from_sfen("4k4/9/9/9/4S4/9/9/9/4R4 b - 1").unwrap();
    let candidates = discovered_check_candidates(&board);
    assert!(candidates.contains(crate::square::Square::from_shogi(5, 5)));
    assert_eq!(candidates.popcount(), 1);
    // Every silver move leaves the file or stays on it; the solver's
    // check filter must agree with playing the move.
    let mut probe = board.clone();
    for m in generate_legal_moves(&mut probe) {
        let direct = crate::movegen::move_gives_direct_check(&board, m);
        let mut after = board.clone();
        after.do_move_for_search(m);
        let check = is_in_check(&after, after.side_to_move);
        if check && !direct {
            assert!(m.from.is_some_and(|f| candidates.contains(f)));
        }
    }
}

#[test]
fn attacker_moves_are_exactly_the_checks() {
    let solver = Solver {
        table: MateMap::default(),
        expansions: MateMap::default(),
        seeds: MateMap::default(),
        progress: MateMap::default(),
        facts: MateMap::default(),
        path: Vec::new(),
        nodes: 0,
        node_limit: 0,
        max_ply: 0,
        deadline: None,
        aborted: false,
        stop_flag: None,
        depth_cutoff: false,
    };
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut rand = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    // Tsume-style starts (no attacker king, large hands on both sides)
    // exercise drop checks and replies to counter-checks.
    let starts = [
        None,
        Some("9/1p2S4/2k6/1Pp1G4/S8/9/9/9/9 b RG2S2L2Pr2b2g4n2l13p 1"),
        Some("lk1S5/9/3S5/1G7/9/9/9/9/9 b RBGNL6Prb2g2s3n2l12p 1"),
        Some("lr7/2+B6/k8/9/9/2G6/9/9/9 b BG2S2N8Pr2g2s2n3l10p 1"),
        Some("6B1l/3r4k/5+R3/9/9/9/9/9/9 b N2Pb4g4s3n3l16p 1"),
        Some("9/8R/3+N5/4k4/4B4/4+L4/9/9/9 b rb4g4s3n3l18p 1"),
        Some("4k4/9/4P4/9/9/9/9/9/4K4 b RBGSNLPrbgsnl2p 1"),
    ];
    let mut compared = 0;
    for game in 0..140 {
        let mut board = match starts[game % starts.len()] {
            None => Board::startpos(),
            Some(sfen) => Board::from_sfen(sfen).unwrap(),
        };
        for _ in 0..(20 + rand(120)) {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            let mut expected: Vec<Move> = moves
                .iter()
                .copied()
                .filter(|&m| {
                    let mut after = board.clone();
                    after.do_move_for_search(m);
                    is_in_check(&after, after.side_to_move)
                })
                .collect();
            let mut got = solver.children(&mut board, true);
            expected.sort_by_key(|m| format!("{m:?}"));
            got.sort_by_key(|m| format!("{m:?}"));
            assert_eq!(got, expected);
            compared += 1;
            board.do_move(moves[rand(moves.len())]);
        }
    }
    assert!(compared > 1500);
}

#[test]
fn no_mate_without_checks() {
    let board = Board::startpos();
    let result = solve_mate(&board, 10_000, 15, None);
    assert_eq!(result.mate_move, None);
    let mut b = board.clone();
    assert!(!generate_legal_moves(&mut b).is_empty());
}

#[test]
fn complete_mate_in_one_rejects_an_initial_check() {
    let board = Board::from_sfen(ALREADY_CHECKED_SFEN).unwrap();
    let analysis = analyze_mate_in_one(&board);
    assert!(!analysis.valid_position());
    assert!(analysis.defender_already_in_check());
    assert_eq!(
        analysis.invalid_reason,
        Some(MateInOneInvalidReason::DefenderAlreadyInCheck)
    );
    assert!(analysis.solutions.is_empty());
}

#[test]
fn complete_mate_in_one_finds_distant_promotion_and_non_promotion() {
    let solutions = solution_strings(DISTANT_ROOK_MATE_SFEN);
    assert!(solutions.contains(&"5e5c".to_owned()));
    assert!(solutions.contains(&"5e5c+".to_owned()));
}

#[test]
fn complete_mate_in_one_finds_discovered_checks() {
    // Moving the silver away from the fifth file opens the rook's line to
    // the white king. The silver itself does not give check from 4d/6d.
    let solutions = solution_strings("4k4/2S3S2/2SGSGS2/9/4R4/9/9/9/4K4 b - 1");
    assert!(
        solutions.contains(&"5c4d".to_owned()) || solutions.contains(&"5c6d".to_owned()),
        "expected a discovered mate, got {solutions:?}"
    );
}

#[test]
fn complete_mate_in_one_finds_a_drop() {
    let board = Board::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
    let analysis = analyze_mate_in_one(&board);
    assert!(analysis.valid_position());
    assert_eq!(
        analysis.solutions,
        vec![Move::drop(
            crate::square::Square::from_shogi(5, 2),
            PieceKind::Kin
        )]
    );
    assert!(analysis.unique_solution());
}

#[test]
fn complete_mate_in_one_keeps_pawn_drop_mate_illegal() {
    // P*1b would geometrically mate, but uchifuzume makes it illegal.
    let board = Board::from_sfen("8k/9/7GK/9/9/9/9/9/9 b P 1").unwrap();
    let analysis = analyze_mate_in_one(&board);
    assert!(analysis.valid_position());
    assert!(
        analysis
            .solutions
            .iter()
            .all(|mv| !(mv.is_drop() && mv.piece_kind == PieceKind::Fu))
    );
}

#[test]
fn optional_attacker_king_policy_handles_both_sides_and_uchifuzume() {
    let black = Board::from_sfen("4k4/9/4P4/9/9/9/9/9/9 b G 1").unwrap();
    let strict = analyze_mate_in_one(&black);
    assert_eq!(
        strict.invalid_reason,
        Some(MateInOneInvalidReason::MissingAttackerKing)
    );
    let optional =
        analyze_mate_in_one_with_policy(&black, MatePositionPolicy::AllowMissingAttackerKing);
    assert!(optional.valid_position());
    assert_eq!(
        optional
            .solutions
            .iter()
            .copied()
            .map(move_to_usi)
            .collect::<Vec<_>>(),
        vec!["G*5b"]
    );

    let white = Board::from_sfen("9/9/9/9/9/9/4p4/9/4K4 w g 1").unwrap();
    let optional =
        analyze_mate_in_one_with_policy(&white, MatePositionPolicy::AllowMissingAttackerKing);
    assert!(optional.valid_position());
    assert_eq!(
        optional
            .solutions
            .iter()
            .copied()
            .map(move_to_usi)
            .collect::<Vec<_>>(),
        vec!["G*5h"]
    );

    // Removing the attacking king must not make pawn-drop mate legal.
    let pawn_drop = Board::from_sfen("8k/9/7G1/9/9/9/9/9/9 b P 1").unwrap();
    let optional =
        analyze_mate_in_one_with_policy(&pawn_drop, MatePositionPolicy::AllowMissingAttackerKing);
    assert!(optional.valid_position());
    assert!(
        optional
            .solutions
            .iter()
            .all(|mv| !(mv.is_drop() && mv.piece_kind == PieceKind::Fu))
    );
}

#[test]
fn optional_attacker_king_policy_keeps_other_validation_and_two_king_legality() {
    let missing_defender = Board::from_sfen("9/9/9/9/9/9/9/9/9 b - 1").unwrap();
    assert_eq!(
        analyze_mate_in_one_with_policy(
            &missing_defender,
            MatePositionPolicy::AllowMissingAttackerKing,
        )
        .invalid_reason,
        Some(MateInOneInvalidReason::MissingDefenderKing)
    );

    let duplicate_attacker = Board::from_sfen("4k4/9/9/9/9/9/9/4K4/4K4 b - 1").unwrap();
    assert_eq!(
        analyze_mate_in_one_with_policy(
            &duplicate_attacker,
            MatePositionPolicy::AllowMissingAttackerKing,
        )
        .invalid_reason,
        Some(MateInOneInvalidReason::MultipleAttackerKings)
    );

    let checked = Board::from_sfen(ALREADY_CHECKED_SFEN).unwrap();
    assert_eq!(
        analyze_mate_in_one_with_policy(&checked, MatePositionPolicy::AllowMissingAttackerKing,)
            .invalid_reason,
        Some(MateInOneInvalidReason::DefenderAlreadyInCheck)
    );

    let two_king = Board::from_sfen(DISTANT_ROOK_MATE_SFEN).unwrap();
    assert_eq!(
        analyze_mate_in_one(&two_king),
        analyze_mate_in_one_with_policy(&two_king, MatePositionPolicy::AllowMissingAttackerKing,)
    );
}

#[test]
fn complete_mate_in_one_distinguishes_zero_one_and_multiple_solutions() {
    let none = analyze_mate_in_one(&Board::startpos());
    assert!(none.valid_position());
    assert!(none.solutions.is_empty());
    assert!(!none.unique_solution());

    let one = analyze_mate_in_one(&Board::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap());
    assert_eq!(one.solutions.len(), 1);
    assert!(one.unique_solution());

    let multiple = analyze_mate_in_one(&Board::from_sfen(DISTANT_ROOK_MATE_SFEN).unwrap());
    assert!(multiple.solutions.len() > 1);
    assert!(!multiple.unique_solution());
}

#[test]
fn complete_mate_in_one_reports_missing_and_duplicate_kings() {
    let missing = analyze_mate_in_one(&Board::from_sfen("4k4/9/9/9/9/9/9/9/9 b - 1").unwrap());
    assert_eq!(
        missing.invalid_reason,
        Some(MateInOneInvalidReason::MissingAttackerKing)
    );

    let duplicate = analyze_mate_in_one(&Board::from_sfen("3kk4/9/9/9/9/9/9/9/4K4 b - 1").unwrap());
    assert_eq!(
        duplicate.invalid_reason,
        Some(MateInOneInvalidReason::MultipleDefenderKings)
    );
}

#[test]
fn complete_bounded_analysis_finds_all_shortest_mate_in_one_moves() {
    let board = Board::from_sfen(DISTANT_ROOK_MATE_SFEN).unwrap();
    let analysis = analyze_mate(&board, 5, 100_000);
    let solutions = analysis
        .solutions
        .iter()
        .copied()
        .map(move_to_usi)
        .collect::<Vec<_>>();
    assert_eq!(analysis.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(analysis.shortest_mate_ply, Some(1));
    assert!(solutions.contains(&"5e5c".to_owned()));
    assert!(solutions.contains(&"5e5c+".to_owned()));
    assert!(!analysis.unique_solution());
    assert!(!analysis.aborted);
}

#[test]
fn complete_bounded_analysis_reports_three_instead_of_requested_five() {
    let board = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let analysis = analyze_mate(&board, 5, 1_000_000);
    assert_eq!(analysis.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(analysis.shortest_mate_ply, Some(3));
    assert!(!analysis.solutions.is_empty());
    assert!(!analysis.aborted);
}

#[test]
fn complete_bounded_analysis_distinguishes_completed_no_mate() {
    let analysis = analyze_mate(&Board::startpos(), 5, 100_000);
    assert_eq!(analysis.outcome, MateAnalysisOutcome::NoMate);
    assert_eq!(analysis.shortest_mate_ply, None);
    assert!(analysis.solutions.is_empty());
    assert!(!analysis.unique_solution());
    assert!(!analysis.aborted);
    assert_eq!(analysis.abort_reason, None);
}

#[test]
fn complete_bounded_analysis_finds_unique_five_and_reuses_intermediate_position() {
    let board = Board::from_sfen(UNIQUE_FIVE_SFEN).unwrap();
    let analysis = analyze_mate(&board, 5, 1_000_000);
    let solutions = analysis
        .solutions
        .iter()
        .copied()
        .map(move_to_usi)
        .collect::<Vec<_>>();
    assert_eq!(analysis.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(
        analysis.shortest_mate_ply,
        Some(5),
        "unexpected solutions: {solutions:?}"
    );
    assert_eq!(solutions, vec!["7h8h"]);
    assert!(analysis.unique_solution());

    let mut intermediate = board.clone();
    for usi in ["7h8h", "9i8h"] {
        let mv = move_from_usi(usi, &intermediate).unwrap();
        intermediate.do_move(mv);
    }
    let continuation = analyze_mate(&intermediate, 3, 1_000_000);
    assert_eq!(continuation.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(continuation.shortest_mate_ply, Some(3));
    assert!(continuation.unique_solution());
    assert_eq!(
        continuation
            .solutions
            .iter()
            .copied()
            .map(move_to_usi)
            .collect::<Vec<_>>(),
        vec!["6h7h"]
    );
}

#[test]
fn complete_bounded_analysis_corrects_the_mislabelled_issue_fixture() {
    // Issue #85 originally described this as a unique mate in five. A
    // complete search proves two mate-in-one moves instead, including the
    // promoted variant of the proposed first move.
    let board = Board::from_sfen(MISLABELLED_FIVE_SFEN).unwrap();
    let analysis = analyze_mate(&board, 5, 1_000_000);
    let solutions = analysis
        .solutions
        .iter()
        .copied()
        .map(move_to_usi)
        .collect::<Vec<_>>();
    assert_eq!(analysis.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(analysis.shortest_mate_ply, Some(1));
    assert_eq!(solutions, vec!["7a6b+", "7b6b"]);
    assert!(!analysis.unique_solution());
}

#[test]
fn complete_bounded_analysis_never_promotes_a_partial_result() {
    let board = Board::from_sfen(UNIQUE_FIVE_SFEN).unwrap();
    let analysis = analyze_mate(&board, 5, 1);
    assert_eq!(analysis.outcome, MateAnalysisOutcome::Unknown);
    assert_eq!(analysis.shortest_mate_ply, None);
    assert!(analysis.solutions.is_empty());
    assert!(!analysis.unique_solution());
    assert!(analysis.aborted);
    assert_eq!(
        analysis.abort_reason,
        Some(MateAnalysisAbortReason::NodeLimit)
    );
    assert_eq!(analysis.nodes, 1);
}

#[test]
fn complete_search_propagates_exhausted_child_budgets_and_restores_board() {
    let mut root = Board::from_sfen(SHORTEST_THREE_SFEN).unwrap();
    let original = crate::sfen::board_to_sfen(&root);
    let root_hash = root.hash();
    let attacker = root.side_to_move;
    let state = |hash, node_limit| CompleteMateSearch {
        attacker,
        nodes: 0,
        node_limit,
        deadline: None,
        aborted: false,
        deadline_expired: false,
        path: vec![hash],
    };
    for limit in [0, 1] {
        let mut search = state(root_hash, limit);
        assert_eq!(search.attacker(&mut root, 3), Proof::Unknown);
        assert!(search.aborted);
        assert_eq!(root.hash(), root_hash);
        assert_eq!(crate::sfen::board_to_sfen(&root), original);
    }

    let mut search = state(root_hash, 10);
    let checking_move = search
        .checking_moves(&mut root)
        .into_iter()
        .find(|&mv| {
            let token = root.do_move_for_search(mv);
            let has_reply = !generate_legal_moves(&mut root).is_empty();
            root.undo_move_for_search(token);
            has_reply
        })
        .expect("mate-in-three fixture must have a nonterminal check");
    let token = root.do_move_for_search(checking_move);
    let child_hash = root.hash();
    for limit in [0, 1] {
        let mut search = state(child_hash, limit);
        assert_eq!(search.defender(&mut root, 2), Proof::Unknown);
        assert!(search.aborted);
        assert_eq!(root.hash(), child_hash);
    }
    root.undo_move_for_search(token);
    assert_eq!(root.hash(), root_hash);
    assert_eq!(crate::sfen::board_to_sfen(&root), original);
}

#[test]
fn optional_attacker_king_policy_solves_the_original_seven_ply_diagram() {
    let board = Board::from_sfen(SINGLE_KING_SEVEN_SFEN).unwrap();
    let strict = analyze_mate(&board, 13, 2_000_000);
    assert_eq!(
        strict.invalid_reason,
        Some(MateInOneInvalidReason::MissingAttackerKing)
    );

    let analysis = analyze_mate_with_policy(
        &board,
        13,
        2_000_000,
        MatePositionPolicy::AllowMissingAttackerKing,
    );
    assert!(analysis.valid_position());
    assert_eq!(analysis.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(analysis.shortest_proof_ply(), Some(7));
    assert_eq!(
        analysis.distance_rule(),
        MateDistanceRule::AllLegalDefenderReplies
    );
    assert!(!analysis.solutions.is_empty());
    assert!(!analysis.aborted);
}

#[test]
fn proof_distance_counts_futile_interpositions_and_keeps_bounds_distinct() {
    let eleven = Board::from_sfen(FUTILE_INTERPOSITION_ELEVEN_SFEN).unwrap();
    let bounded = analyze_mate(&eleven, 7, 2_000_000);
    assert_eq!(bounded.outcome, MateAnalysisOutcome::NoMate);
    assert_eq!(bounded.shortest_proof_ply(), None);
    assert!(!bounded.aborted);

    let proof = analyze_mate(&eleven, 11, 2_000_000);
    assert_eq!(proof.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(proof.shortest_proof_ply(), Some(11));
    assert_eq!(proof.shortest_mate_ply, proof.shortest_proof_ply());
    assert_eq!(
        proof.distance_rule(),
        MateDistanceRule::AllLegalDefenderReplies
    );

    let nine = Board::from_sfen(FUTILE_INTERPOSITION_NINE_SFEN).unwrap();
    let proof = analyze_mate(&nine, 9, 2_000_000);
    assert_eq!(proof.outcome, MateAnalysisOutcome::Mate);
    assert_eq!(proof.shortest_proof_ply(), Some(9));

    let cutoff = analyze_mate(&nine, 9, 1);
    assert_eq!(cutoff.outcome, MateAnalysisOutcome::Unknown);
    assert_eq!(cutoff.shortest_proof_ply(), None);
    assert!(cutoff.aborted);
}

#[test]
fn bounded_extraction_recovers_issue_280_mate_from_cached_children() {
    let sfen = "lnSB1+B1nl/3+P2gk1/p1p1pPspp/3r1pp2/7P1/1pPpSGP2/PGN+n4P/4P1R2/L3K3L b GSp 89";
    let board = Board::from_sfen(sfen).unwrap();
    let policy = MatePositionPolicy::RequireBothKings;
    let proof = prove_mate_existence(
        &board,
        MateProofLimits {
            search_nodes: 4096,
            max_ply: 15,
            deadline: None,
            extraction_nodes: 128,
            verification_nodes: 128,
        },
        policy,
    );
    let tree = proof
        .tree
        .expect("the verified strategy fits the extraction cap");
    assert_eq!(tree.longest_line_ply(), 13);
    assert_eq!(
        tree.representative_line().first().copied(),
        crate::sfen::move_from_usi("4a3b", &board).ok()
    );
    assert!(verify_mate_proof_tree(&board, &tree, 15, 128, policy).verified);
    assert_eq!(crate::sfen::board_to_sfen(&board), sfen);
}
