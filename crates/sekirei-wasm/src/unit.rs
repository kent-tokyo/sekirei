use super::*;

#[test]
fn search_evaluator_choice_is_strict() {
    assert_eq!(
        SearchEvaluator::parse("active").unwrap(),
        SearchEvaluator::Active
    );
    assert_eq!(
        SearchEvaluator::parse("material").unwrap(),
        SearchEvaluator::Material
    );
    for bad in ["", "nnue", "Material", "material "] {
        assert_eq!(
            SearchEvaluator::parse(bad).unwrap_err().code,
            "invalid_evaluator_choice"
        );
    }
    // Without a loaded network both choices run the same material search.
    let active =
        computer_move_with_evaluator_impl(STARTPOS_SFEN, 2, 10_000, SearchEvaluator::Active)
            .unwrap();
    let material =
        computer_move_with_evaluator_impl(STARTPOS_SFEN, 2, 10_000, SearchEvaluator::Material)
            .unwrap();
    assert_eq!(active, material);
    assert_eq!(material.evaluator, EvaluatorMetadata::material());
}

const ASYMMETRIC_BLACK: &str = "4k4/9/9/9/9/9/9/9/4K4 b P 1";
const ASYMMETRIC_WHITE: &str = "4k4/9/9/9/9/9/9/9/4K4 w P 1";

#[test]
fn release_contract_accepts_only_lowercase_full_commit_ids() {
    let valid = "0123456789abcdef0123456789abcdef01234567";
    assert!(valid_commit(valid));
    assert!(!valid_commit(&valid[..39]));
    assert!(!valid_commit(&format!("{valid}0")));
    assert!(!valid_commit(&valid.replace('a', "A")));
    assert!(!valid_commit(&valid.replace('a', "g")));
}

#[test]
fn release_contract_multi_pv_rejects_missing_or_checked_nonmoving_king() {
    for sfen in ["9/9/9/9/9/9/9/9/4K4 b - 1", ALREADY_CHECKED_MATE_SFEN] {
        let error = analyze_position_multi_pv_impl(sfen, 1, 1000, 2).unwrap_err();
        assert_eq!(error.code, "invalid_position");
        assert!(error.message.contains("non-moving king"));
    }
}

#[test]
fn release_contract_single_king_mate_in_one_exposes_policy() {
    let strict = analyze_mate_in_one(SINGLE_KING_SEVEN_SFEN).unwrap();
    assert!(!strict.valid_position());
    assert_eq!(
        strict.invalid_reason().as_deref(),
        Some("missing_attacker_king")
    );

    let single = analyze_single_king_mate_in_one(SINGLE_KING_SEVEN_SFEN).unwrap();
    assert!(single.valid_position());
    assert_eq!(single.position_policy(), "attacker_king_optional");
    assert_eq!(single.invalid_reason(), None);
    assert!(!single.defender_already_in_check());

    let ordinary = analyze_single_king_mate_in_one(VALID_MATE_SFEN).unwrap();
    let ordinary_strict = analyze_mate_in_one(VALID_MATE_SFEN).unwrap();
    assert!(ordinary.valid_position());
    assert_eq!(ordinary.position_policy(), "attacker_king_optional");
    assert!(!ordinary.result.solutions.is_empty());
    assert_eq!(ordinary.result.solutions, ordinary_strict.result.solutions);
}

#[test]
fn package_provenance_is_available_without_board_or_evaluator() {
    let info = package_info();
    assert_eq!(info.api_version(), 4);
    assert_eq!(info.engine_version(), env!("CARGO_PKG_VERSION"));
    assert_eq!(info.initial_evaluator_id(), "material");
    assert_eq!(info.initial_evaluator_version(), "material-v1");
    assert_eq!(info.initial_evaluator_weight_sha256(), None);
    match info.source_commit_status().as_str() {
        "known" => {
            assert!(valid_commit(info.source_commit().as_deref().unwrap()));
            assert!(valid_commit(info.build_commit().as_deref().unwrap()));
            assert!(matches!(
                info.provenance().as_str(),
                "release" | "candidate"
            ));
        }
        "unknown" => {
            assert_eq!(info.source_commit(), None);
            assert_eq!(info.build_commit(), None);
            assert_eq!(info.provenance(), "local");
        }
        other => panic!("invalid source commit status: {other}"),
    }
}

fn assert_legal_line(mut sfen: String, line: &[String]) {
    for mv in line {
        assert!(
            legal_move_strings(&sfen).unwrap().contains(mv),
            "illegal PV move {mv} from {sfen}"
        );
        sfen = apply_move_impl(&sfen, mv).unwrap();
    }
}

#[test]
fn evaluator_byte_validation_rejects_oversized_and_malformed_images() {
    let oversized = vec![0; MAX_EVALUATOR_BYTES + 1];
    let error = load_evaluator_bytes_impl(&oversized).unwrap_err();
    assert_eq!(error.code, "evaluator_too_large");
    assert!(error.message.contains("at most"));

    let error = load_evaluator_bytes_impl(b"not an evaluator").unwrap_err();
    assert_eq!(error.code, "invalid_evaluator");
    assert!(!error.message.is_empty());
    assert!(EVALUATOR_METADATA.get().is_none());
}

#[test]
fn analysis_rejects_oversized_inventory_before_board_parsing() {
    for hand in [
        "255r255b255g255s255n255l255p",
        "2R2R",
        "2Rr",
        "19P",
        "99999999999999999999999999999999999P",
    ] {
        let sfen = format!("4k4/9/9/9/9/9/9/9/4K4 b {hand} 1");
        assert_eq!(
            analyze_position_impl(&sfen, 1, 1000).unwrap_err().code,
            "invalid_position"
        );
    }
    for sfen in [
        "4k4/9/9/9/4R4/9/9/9/4K4 b 2R 1",
        "4k4/9/9/9/2+R+R+R4/9/9/9/4K4 b - 1",
    ] {
        assert_eq!(
            analyze_position_impl(sfen, 1, 1000).unwrap_err().code,
            "invalid_position"
        );
    }
    let legal = analyze_position_impl("4k4/9/9/9/9/9/9/9/4K4 b 18P4L4N4S4G2B2R 1", 1, 1).unwrap();
    assert_eq!(legal.kind, "unknown");
    assert_eq!(legal.score_cp, None);
}

#[test]
fn position_analysis_matches_core_score_and_side_to_move() {
    for (sfen, side, sign) in [(ASYMMETRIC_BLACK, "b", 1), (ASYMMETRIC_WHITE, "w", -1)] {
        let result = analyze_position_impl(sfen, 1, 10_000).unwrap();
        let core = computer_move_impl(sfen, 1, 10_000).unwrap();
        assert_eq!(result.kind, "cp");
        assert_eq!(result.side_to_move, side);
        assert_eq!(result.score_cp, Some(core.score));
        assert_eq!(result.score_cp.unwrap().signum(), sign);
        assert_eq!(result.depth, core.depth);
        assert_eq!(result.bound, "exact");
        assert!(!result.aborted);
        assert!(result.mate_plies.is_none());
        assert_eq!(
            result.principal_variation.first(),
            result.best_move.as_ref()
        );
        assert_legal_line(sfen.to_owned(), &result.principal_variation);
    }
}

#[test]
fn completed_analysis_exposes_only_a_legal_primary_pv() {
    let result = analyze_position_impl(STARTPOS_SFEN, 3, MAX_SEARCH_NODES).unwrap();
    assert!(!result.principal_variation.is_empty());
    assert!(result.principal_variation.len() <= result.depth as usize);
    assert_eq!(
        result.principal_variation.first(),
        result.best_move.as_ref()
    );
    assert_legal_line(STARTPOS_SFEN.to_owned(), &result.principal_variation);

    // The same replay path accepts the two USI forms that are easiest for
    // browser clients to mishandle: drops and promotions.
    assert_legal_line(
        "4k4/9/9/9/9/9/9/9/4K4 b P 1".to_owned(),
        &["P*5e".to_owned()],
    );
    assert_legal_line(VALID_MATE_SFEN.to_owned(), &["5e5c+".to_owned()]);
}

#[test]
fn multi_pv_returns_unique_ranked_legal_lines_under_one_budget() {
    let result = analyze_position_multi_pv_impl(STARTPOS_SFEN, 2, MAX_SEARCH_NODES, 3).unwrap();
    assert_eq!(result.depth, 2);
    assert_eq!(result.candidates.len(), 3);
    assert!(result.completed_nodes <= result.nodes);
    let mut roots = std::collections::HashSet::new();
    for (index, candidate) in result.candidates.iter().enumerate() {
        assert_eq!(candidate.rank, index as u32 + 1);
        assert_eq!(candidate.side_to_move, "b");
        assert_eq!(candidate.depth, result.depth);
        assert_eq!(candidate.nodes, result.completed_nodes);
        assert_eq!(
            candidate.principal_variation.first(),
            Some(&candidate.root_move)
        );
        assert!(roots.insert(candidate.root_move.clone()));
        assert_legal_line(STARTPOS_SFEN.to_owned(), &candidate.principal_variation);
    }
}

#[test]
fn one_line_multi_pv_matches_position_analysis_primary() {
    let single = analyze_position_impl(ASYMMETRIC_BLACK, 2, MAX_SEARCH_NODES).unwrap();
    let multi = analyze_position_multi_pv_impl(ASYMMETRIC_BLACK, 2, MAX_SEARCH_NODES, 1).unwrap();
    assert_eq!(multi.candidates.len(), 1);
    let primary = &multi.candidates[0];
    assert_eq!(primary.root_move, single.best_move.unwrap());
    assert_eq!(primary.kind, single.kind);
    assert_eq!(primary.score_cp, single.score_cp);
    assert_eq!(primary.mate_plies, single.mate_plies);
    assert_eq!(primary.winner, single.winner);
    assert_eq!(primary.depth, single.depth);
    assert_eq!(primary.bound, single.bound);
    assert_eq!(primary.principal_variation, single.principal_variation);
}

#[test]
fn multi_pv_never_fabricates_partial_or_terminal_candidates() {
    let cutoff = analyze_position_multi_pv_impl(STARTPOS_SFEN, 8, 1, 4).unwrap();
    assert!(cutoff.aborted && cutoff.used_fallback);
    assert_eq!(cutoff.abort_reason, Some("node_limit"));
    assert_eq!(cutoff.depth, 0);
    assert!(cutoff.candidates.is_empty());

    let terminal = apply_move_impl(VALID_MATE_SFEN, "5e5c+").unwrap();
    let terminal = analyze_position_multi_pv_impl(&terminal, 1, 1000, 4).unwrap();
    assert_eq!(terminal.terminal_reason, Some("checkmate"));
    assert!(terminal.candidates.is_empty());
    assert!(!terminal.aborted && !terminal.used_fallback);

    assert_eq!(
        analyze_position_multi_pv_impl(STARTPOS_SFEN, 1, 1000, 0)
            .unwrap_err()
            .code,
        "invalid_candidate_lines"
    );
    assert_eq!(
        analyze_position_multi_pv_impl(STARTPOS_SFEN, 1, 1000, 5)
            .unwrap_err()
            .code,
        "invalid_candidate_lines"
    );
}

#[test]
fn initial_cutoff_has_no_score_and_marks_fallback() {
    let result = analyze_position_impl(STARTPOS_SFEN, 8, 1).unwrap();
    assert_eq!(result.kind, "unknown");
    assert_eq!(result.score_cp, None);
    assert_eq!(result.mate_plies, None);
    assert_eq!(result.depth, 0);
    assert_eq!(result.bound, "unknown");
    assert!(result.aborted && result.used_fallback);
    assert_eq!(result.abort_reason, Some("node_limit"));
    assert!(
        legal_move_strings(STARTPOS_SFEN)
            .unwrap()
            .contains(&result.best_move.unwrap())
    );
    assert!(result.principal_variation.is_empty());
}

#[test]
fn later_cutoff_retains_the_exact_completed_iteration() {
    let first = analyze_position_impl(STARTPOS_SFEN, 1, MAX_SEARCH_NODES).unwrap();
    let later = analyze_position_impl(STARTPOS_SFEN, 8, first.nodes + 1).unwrap();
    assert!(later.aborted);
    assert!(!later.used_fallback);
    assert_eq!(later.abort_reason, Some("node_limit"));
    assert_eq!(later.kind, first.kind);
    assert_eq!(later.score_cp, first.score_cp);
    assert_eq!(later.depth, first.depth);
    assert_eq!(later.bound, first.bound);
    assert_eq!(later.best_move, first.best_move);
    assert_eq!(later.principal_variation, first.principal_variation);
    assert_eq!(later.depth, 1);
}

#[test]
fn mate_score_classification_handles_both_signs_without_cp() {
    for (side, sign, winner) in [
        (Color::Black, 1, "b"),
        (Color::Black, -1, "w"),
        (Color::White, 1, "w"),
        (Color::White, -1, "b"),
    ] {
        let mut result = analyze_position_impl(STARTPOS_SFEN, 8, 1).unwrap();
        classify_score(&mut result, sign * (MATE_SCORE - 5), side);
        assert_eq!(result.kind, "mate");
        assert_eq!(result.score_cp, None);
        assert_eq!(result.mate_plies, Some(5));
        assert_eq!(result.winner, Some(winner));
    }
    let mate = analyze_position_impl(VALID_MATE_SFEN, 3, MAX_SEARCH_NODES).unwrap();
    assert_eq!(mate.kind, "mate");
    assert_eq!(mate.mate_plies, Some(1));
    assert_eq!(mate.winner, Some("b"));
    assert!(mate.score_cp.is_none());
    let forcing = analyze_mate_impl(SHORTEST_THREE_SFEN, 3, MAX_MATE_NODES).unwrap();
    let defending = apply_move_impl(SHORTEST_THREE_SFEN, &forcing.solutions[0]).unwrap();
    let loss = analyze_position_impl(&defending, 3, MAX_SEARCH_NODES).unwrap();
    assert_eq!(loss.kind, "mate");
    assert_eq!(loss.side_to_move, "w");
    assert_eq!(loss.winner, Some("b"));
    assert_eq!(loss.mate_plies, Some(2));
    assert!(loss.score_cp.is_none());
}

#[test]
fn terminal_and_invalid_positions_are_not_cp() {
    let terminal = apply_move_impl(VALID_MATE_SFEN, "5e5c+").unwrap();
    let result = analyze_position_impl(&terminal, 1, 1000).unwrap();
    assert_eq!(result.kind, "terminal");
    assert_eq!(result.terminal_reason, Some("checkmate"));
    assert_eq!(result.winner, Some("b"));
    assert!(result.in_check);
    assert_eq!(result.bound, "exact");
    assert!(result.score_cp.is_none() && result.mate_plies.is_none());
    assert!(!result.aborted && !result.used_fallback);
    assert_eq!(result.nodes, 0);
    assert!(result.principal_variation.is_empty());
    let no_moves = analyze_position_impl("3PKP3/3PPP3/9/9/9/9/9/9/4k4 b - 1", 1, 1000).unwrap();
    assert_eq!(no_moves.kind, "terminal");
    assert_eq!(no_moves.terminal_reason, Some("no_moves"));
    assert!(!no_moves.in_check);
    assert_eq!(no_moves.winner, Some("w"));
    assert_eq!(
        analyze_position_impl("not sfen", 1, 1000).unwrap_err().code,
        "invalid_sfen"
    );
    assert_eq!(
        analyze_position_impl("9/9/9/9/9/9/9/9/9 b - 1", 1, 1000)
            .unwrap_err()
            .code,
        "invalid_position"
    );
    assert_eq!(
        analyze_position_impl(ALREADY_CHECKED_MATE_SFEN, 1, 1000)
            .unwrap_err()
            .code,
        "invalid_position"
    );
    assert_eq!(
        analyze_position_impl(STARTPOS_SFEN, 0, 1).unwrap_err().code,
        "invalid_search_limit"
    );
}

#[test]
fn start_position_has_thirty_legal_moves() {
    let moves = legal_move_strings(STARTPOS_SFEN).unwrap();
    assert_eq!(moves.len(), 30);
    assert!(moves.contains(&"7g7f".to_owned()));
}

#[test]
fn apply_move_round_trips_through_sfen_and_usi() {
    let next = apply_move_impl(STARTPOS_SFEN, "7g7f").unwrap();
    let reparsed = parse_board(&next).unwrap();
    assert_eq!(board_to_sfen(&reparsed), next);
    assert!(
        legal_move_strings(&next)
            .unwrap()
            .contains(&"3c3d".to_owned())
    );
}

#[test]
fn malformed_inputs_are_structured_errors() {
    let sfen_error = legal_move_strings("not sfen").unwrap_err();
    assert_eq!(sfen_error.code, "invalid_sfen");

    let move_error = apply_move_impl(STARTPOS_SFEN, "7g7z").unwrap_err();
    assert_eq!(move_error.code, "invalid_move");

    let oversized_sfen = "x".repeat(MAX_SFEN_BYTES + 1);
    assert_eq!(
        parse_board(&oversized_sfen).err().unwrap().code,
        "input_too_large"
    );
    assert_eq!(
        validate_analysis_inventory(&oversized_sfen)
            .unwrap_err()
            .code,
        "input_too_large"
    );
    assert_eq!(
        apply_move_impl(STARTPOS_SFEN, &"7".repeat(MAX_MOVE_BYTES + 1))
            .unwrap_err()
            .code,
        "input_too_large"
    );
}

#[test]
fn search_limits_are_enforced() {
    assert_eq!(
        computer_move_impl(STARTPOS_SFEN, 0, 1_000)
            .unwrap_err()
            .code,
        "invalid_search_limit"
    );
    assert_eq!(
        computer_move_impl(STARTPOS_SFEN, 1, MAX_SEARCH_NODES + 1)
            .unwrap_err()
            .code,
        "invalid_search_limit"
    );
}

#[test]
fn bounded_search_returns_a_legal_move() {
    let result = computer_move_impl(STARTPOS_SFEN, 1, 10_000).unwrap();
    assert!(
        legal_move_strings(STARTPOS_SFEN)
            .unwrap()
            .contains(&result.best_move)
    );
    assert!(result.nodes <= 10_000);

    let node_limited = computer_move_impl(STARTPOS_SFEN, MAX_SEARCH_DEPTH, 1).unwrap();
    assert!(
        legal_move_strings(STARTPOS_SFEN)
            .unwrap()
            .contains(&node_limited.best_move)
    );

    let terminal = apply_move_impl(VALID_MATE_SFEN, "5e5c+").unwrap();
    let error = computer_move_impl(&terminal, 1, 1_000).unwrap_err();
    assert_eq!(error.code, "terminal_position");
}

#[test]
fn browser_worker_contract_is_single_threaded_and_shared_memory_free() {
    let capabilities = search_capabilities();
    assert_eq!(capabilities.max_workers(), 1);
    assert_eq!(capabilities.effective_workers(), 1);
    assert!(!capabilities.worker_threads_supported());
    assert!(!capabilities.shared_array_buffer_required());
    assert_eq!(capabilities.max_candidate_lines(), 4);
    assert!(capabilities.multi_pv_supported());
    assert_eq!(
        capabilities.max_evaluator_bytes(),
        MAX_EVALUATOR_BYTES as u32
    );
    assert!(!capabilities.evaluator_reload_supported());

    let result = computer_move(STARTPOS_SFEN, 1, 10_000).unwrap();
    let repeated = computer_move(STARTPOS_SFEN, 1, 10_000).unwrap();
    assert_eq!(result.effective_workers(), 1);
    assert_eq!(result.best_move(), repeated.best_move());
    assert_eq!(result.score(), repeated.score());
    assert_eq!(result.depth(), repeated.depth());
    assert_eq!(result.nodes(), repeated.nodes());
}

#[test]
fn exported_analysis_getters_match_the_native_results() {
    assert_eq!(start_sfen(), STARTPOS_SFEN);

    let analysis = analyze_position(ASYMMETRIC_BLACK, 1, 10_000).unwrap();
    assert_eq!(analysis.kind(), "cp");
    assert!(analysis.score_cp().is_some());
    assert_eq!(analysis.mate_plies(), None);
    assert_eq!(analysis.winner(), None);
    assert_eq!(analysis.side_to_move(), "b");
    assert_eq!(analysis.score_perspective(), "sideToMove");
    assert_eq!(analysis.score_unit(), "cp");
    assert_eq!(analysis.depth(), 1);
    assert!(analysis.nodes() > 0);
    assert_eq!(analysis.bound(), "exact");
    assert!(!analysis.aborted());
    assert_eq!(analysis.abort_reason(), None);
    assert!(!analysis.used_fallback());
    assert!(analysis.best_move().is_some());
    assert_eq!(analysis.pv_source(), "completed_iteration");
    assert_eq!(analysis.candidate_line_count(), 1);
    assert_eq!(analysis.terminal_reason(), None);
    assert!(!analysis.in_check());
    assert_eq!(analysis.evaluator_id(), "material");
    assert_eq!(analysis.evaluator_version(), "material-v1");
    assert_eq!(analysis.evaluator_weight_sha256(), None);
    assert_eq!(analysis.engine_version(), env!("CARGO_PKG_VERSION"));
    assert_eq!(analysis.api_version(), 4);

    let multi = analyze_position_multi_pv(ASYMMETRIC_BLACK, 2, 10_000, 2).unwrap();
    assert_eq!(multi.side_to_move(), "b");
    assert_eq!(multi.score_perspective(), "sideToMove");
    assert_eq!(multi.depth(), 2);
    assert!(multi.nodes() >= multi.completed_nodes());
    assert!(!multi.aborted());
    assert_eq!(multi.abort_reason(), None);
    assert!(!multi.used_fallback());
    assert_eq!(multi.terminal_reason(), None);
    assert!(!multi.in_check());
    assert_eq!(multi.candidate_count(), 2);
    assert_eq!(multi.evaluator_id(), "material");
    assert_eq!(multi.evaluator_version(), "material-v1");
    assert_eq!(multi.evaluator_weight_sha256(), None);
    assert_eq!(multi.engine_version(), env!("CARGO_PKG_VERSION"));
    assert_eq!(multi.api_version(), 4);
    assert!(multi.candidate(2).is_none());
    let candidate = multi.candidate(0).unwrap();
    assert_eq!(candidate.rank(), 1);
    assert!(!candidate.root_move().is_empty());
    assert!(matches!(candidate.kind().as_str(), "cp" | "mate"));
    assert!(candidate.score_cp().is_some() || candidate.mate_plies().is_some());
    assert_eq!(candidate.winner(), None);
    assert_eq!(candidate.side_to_move(), "b");
    assert_eq!(candidate.score_perspective(), "sideToMove");
    assert_eq!(candidate.score_unit(), "cp");
    assert_eq!(candidate.depth(), multi.depth());
    assert_eq!(candidate.nodes(), multi.completed_nodes());
    assert!(matches!(
        candidate.bound().as_str(),
        "exact" | "lower" | "upper"
    ));
    assert_eq!(candidate.cutoff_state(), "completed_iteration");
    assert!(matches!(
        candidate.pv_source().as_str(),
        "root_only" | "completed_iteration"
    ));

    let unknown = analyze_position(STARTPOS_SFEN, 8, 1).unwrap();
    assert_eq!(unknown.pv_source(), "none");

    let bounded = computer_move(STARTPOS_SFEN, 8, 1).unwrap();
    let bounded_native = computer_move_impl(STARTPOS_SFEN, 8, 1).unwrap();
    assert_eq!(bounded.used_fallback(), bounded_native.used_fallback);
    assert_eq!(bounded.best_move(), bounded_native.best_move);
    assert_eq!(bounded.score(), bounded_native.score);
    assert_eq!(bounded.depth(), bounded_native.depth);
    assert_eq!(bounded.nodes(), bounded_native.nodes);
    assert_eq!(bounded.evaluator_id(), "material");
    assert_eq!(bounded.evaluator_version(), "material-v1");
    assert_eq!(bounded.evaluator_weight_sha256(), None);

    let mate_in_one = analyze_mate_in_one(VALID_MATE_SFEN).unwrap();
    let mate_in_one_native = analyze_mate_in_one_impl(VALID_MATE_SFEN).unwrap();
    assert!(mate_in_one.valid_position());
    assert!(!mate_in_one.defender_already_in_check());
    assert_eq!(mate_in_one.invalid_reason(), None);
    assert_eq!(
        mate_in_one.unique_solution(),
        mate_in_one_native.solutions.len() == 1
    );

    let invalid = analyze_mate_in_one(ALREADY_CHECKED_MATE_SFEN).unwrap();
    assert!(!invalid.valid_position());
    assert!(invalid.defender_already_in_check());
    assert_eq!(
        invalid.invalid_reason().as_deref(),
        Some("defender_already_in_check")
    );
    assert!(!invalid.unique_solution());

    let mate = analyze_mate(SHORTEST_THREE_SFEN, 3, MAX_MATE_NODES).unwrap();
    let mate_native = analyze_mate_impl(SHORTEST_THREE_SFEN, 3, MAX_MATE_NODES).unwrap();
    assert!(mate.valid_position());
    assert_eq!(mate.outcome(), "mate");
    assert_eq!(mate.shortest_mate_ply(), Some(3));
    assert_eq!(mate.unique_solution(), mate_native.unique_solution);
    assert!(mate.nodes() > 0);
    assert!(!mate.aborted());
    assert_eq!(mate.reason(), None);
}

#[test]
fn mate_in_one_adapter_matches_the_core_analysis() {
    let invalid = analyze_mate_in_one_impl(ALREADY_CHECKED_MATE_SFEN).unwrap();
    assert!(!invalid.valid_position);
    assert!(invalid.defender_already_in_check);
    assert_eq!(invalid.invalid_reason, Some("defender_already_in_check"));
    assert!(invalid.solutions.is_empty());

    let result = analyze_mate_in_one_impl(VALID_MATE_SFEN).unwrap();
    let board = Board::from_sfen(VALID_MATE_SFEN).unwrap();
    let mut expected =
        analyze_core_mate_in_one_with_policy(&board, MatePositionPolicy::RequireBothKings)
            .solutions
            .into_iter()
            .map(move_to_usi)
            .collect::<Vec<_>>();
    expected.sort_unstable();
    assert_eq!(result.solutions, expected);
    assert!(result.solutions.contains(&"5e5c".to_owned()));

    assert_eq!(
        analyze_mate_in_one_impl("not sfen").unwrap_err().code,
        "invalid_sfen"
    );
}

#[test]
fn bounded_mate_adapter_reports_shortest_unique_and_unknown_results() {
    let multiple = analyze_mate_impl(VALID_MATE_SFEN, 5, MAX_MATE_NODES).unwrap();
    assert_eq!(multiple.position_policy, "both_kings_required");
    assert_eq!(multiple.distance_rule, "all_legal_defender_replies");
    assert_eq!(multiple.outcome, "mate");
    assert_eq!(multiple.shortest_mate_ply, Some(1));
    assert!(!multiple.unique_solution);
    assert!(multiple.solutions.contains(&"5e5c".to_owned()));
    assert!(multiple.solutions.contains(&"5e5c+".to_owned()));

    let shorter = analyze_mate_impl(SHORTEST_THREE_SFEN, 5, MAX_MATE_NODES).unwrap();
    assert_eq!(shorter.outcome, "mate");
    assert_eq!(shorter.shortest_mate_ply, Some(3));

    let no_mate = analyze_mate_impl(STARTPOS_SFEN, 5, MAX_MATE_NODES).unwrap();
    assert_eq!(no_mate.outcome, "no_mate");
    assert!(no_mate.shortest_mate_ply.is_none());
    assert!(no_mate.solutions.is_empty());
    assert!(!no_mate.aborted);

    let unique = analyze_mate_impl(UNIQUE_FIVE_SFEN, 5, MAX_MATE_NODES).unwrap();
    assert_eq!(unique.outcome, "mate");
    assert_eq!(unique.shortest_mate_ply, Some(5));
    assert_eq!(unique.solutions, vec!["7h8h"]);
    assert!(unique.unique_solution);

    let cutoff = analyze_mate_impl(UNIQUE_FIVE_SFEN, 5, 1).unwrap();
    assert_eq!(cutoff.outcome, "unknown");
    assert!(cutoff.shortest_mate_ply.is_none());
    assert!(cutoff.solutions.is_empty());
    assert!(!cutoff.unique_solution);
    assert!(cutoff.aborted);
    assert_eq!(cutoff.reason, Some("node_limit"));
}

#[test]
fn single_king_adapter_is_explicit_and_uses_all_legal_reply_distance() {
    let strict = analyze_mate_impl(SINGLE_KING_SEVEN_SFEN, 13, MAX_MATE_NODES).unwrap();
    assert!(!strict.valid_position);
    assert_eq!(strict.reason, Some("missing_attacker_king"));
    assert_eq!(strict.position_policy, "both_kings_required");

    let single = analyze_mate_with_policy_impl(
        SINGLE_KING_SEVEN_SFEN,
        13,
        MAX_MATE_NODES,
        MatePositionPolicy::AllowMissingAttackerKing,
    )
    .unwrap();
    assert!(single.valid_position);
    assert_eq!(single.position_policy, "attacker_king_optional");
    assert_eq!(single.distance_rule, "all_legal_defender_replies");
    assert_eq!(single.outcome, "mate");
    assert_eq!(single.shortest_mate_ply, Some(7));
    assert!(!single.solutions.is_empty());

    let public = analyze_single_king_mate(SINGLE_KING_SEVEN_SFEN, 13, MAX_MATE_NODES).unwrap();
    assert!(public.valid_position());
    assert_eq!(public.position_policy(), "attacker_king_optional");
    assert_eq!(public.distance_rule(), "all_legal_defender_replies");
    assert_eq!(public.shortest_proof_ply(), Some(7));
    assert_eq!(public.shortest_mate_ply(), public.shortest_proof_ply());

    let cutoff = analyze_mate_with_policy_impl(
        SINGLE_KING_SEVEN_SFEN,
        13,
        1,
        MatePositionPolicy::AllowMissingAttackerKing,
    )
    .unwrap();
    assert_eq!(cutoff.outcome, "unknown");
    assert!(cutoff.shortest_mate_ply.is_none());
    assert!(cutoff.aborted);
}

#[test]
fn wasm_distance_rule_does_not_label_futile_interpositions_as_seven_ply() {
    let bounded = analyze_mate_impl(FUTILE_INTERPOSITION_NINE_SFEN, 7, MAX_MATE_NODES).unwrap();
    assert_eq!(bounded.outcome, "no_mate");
    assert!(bounded.shortest_mate_ply.is_none());
    assert!(!bounded.aborted);

    let proof = analyze_mate_impl(FUTILE_INTERPOSITION_NINE_SFEN, 9, MAX_MATE_NODES).unwrap();
    assert_eq!(proof.outcome, "mate");
    assert_eq!(proof.shortest_mate_ply, Some(9));
    assert_eq!(proof.distance_rule, "all_legal_defender_replies");
}

#[test]
fn bounded_mate_limits_are_enforced() {
    assert_eq!(
        analyze_mate_impl(VALID_MATE_SFEN, 0, 1_000)
            .unwrap_err()
            .code,
        "invalid_mate_limit"
    );
    assert_eq!(
        analyze_mate_impl(VALID_MATE_SFEN, 5, MAX_MATE_NODES + 1)
            .unwrap_err()
            .code,
        "invalid_mate_limit"
    );
}
