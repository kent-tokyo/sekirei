use super::*;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test]
fn position_analysis_contract_in_browser() {
    let oversized = match analyze_position(
        "4k4/9/9/9/9/9/9/9/4K4 b 255r255b255g255s255n255l255p 1",
        1,
        1000,
    ) {
        Ok(_) => panic!("oversized hand must fail without trapping"),
        Err(error) => error,
    };
    assert_eq!(
        Reflect::get(&oversized, &JsValue::from_str("code"))
            .unwrap()
            .as_string()
            .as_deref(),
        Some("invalid_position")
    );
    for (side, sign) in [("b", 1), ("w", -1)] {
        let sfen = format!("4k4/9/9/9/9/9/9/9/4K4 {side} P 1");
        let result = analyze_position(&sfen, 1, 10_000).unwrap();
        let core = computer_move_impl(&sfen, 1, 10_000).unwrap();
        assert_eq!(result.kind(), "cp");
        assert_eq!(result.score_cp(), Some(core.score));
        assert_eq!(result.score_cp().unwrap().signum(), sign);
        assert_eq!(result.side_to_move(), side);
        assert_eq!(result.score_perspective(), "sideToMove");
        assert_eq!(result.score_unit(), "cp");
        assert_eq!(result.evaluator_id(), "material");
        assert_eq!(result.evaluator_version(), "material-v1");
        assert_eq!(result.evaluator_weight_sha256(), None);
        assert_eq!(result.engine_version(), env!("CARGO_PKG_VERSION"));
        assert_eq!(result.api_version(), 4);
        assert_eq!(result.bound(), "exact");
        assert_eq!(result.pv_source(), "completed_iteration");
        assert_eq!(result.candidate_line_count(), 1);
        assert_eq!(result.principal_variation().length(), 1);
    }
    let initial = analyze_position(STARTPOS_SFEN, 8, 1).unwrap();
    assert_eq!(initial.kind(), "unknown");
    assert_eq!(initial.score_cp(), None);
    assert_eq!(initial.mate_plies(), None);
    assert_eq!(initial.bound(), "unknown");
    assert!(initial.aborted() && initial.used_fallback());
    assert_eq!(initial.abort_reason().as_deref(), Some("node_limit"));
    assert_eq!(initial.pv_source(), "none");
    assert_eq!(initial.candidate_line_count(), 0);
    assert_eq!(initial.principal_variation().length(), 0);
    let completed = analyze_position(STARTPOS_SFEN, 1, MAX_SEARCH_NODES).unwrap();
    let partial = analyze_position(STARTPOS_SFEN, 8, completed.nodes() + 1).unwrap();
    assert!(partial.aborted());
    assert!(!partial.used_fallback());
    assert_eq!(partial.score_cp(), completed.score_cp());
    assert_eq!(partial.depth(), completed.depth());
    assert_eq!(partial.bound(), completed.bound());
    assert_eq!(partial.best_move(), completed.best_move());
    let partial_pv = partial.principal_variation();
    let completed_pv = completed.principal_variation();
    assert_eq!(partial_pv.length(), completed_pv.length());
    for index in 0..partial_pv.length() {
        assert_eq!(partial_pv.get(index), completed_pv.get(index));
    }
    let mate = analyze_position(VALID_MATE_SFEN, 3, MAX_SEARCH_NODES).unwrap();
    assert_eq!(mate.kind(), "mate");
    assert_eq!(mate.score_cp(), None);
    assert_eq!(mate.mate_plies(), Some(1));
    assert_eq!(mate.winner().as_deref(), Some("b"));
    let forcing = analyze_mate_impl(SHORTEST_THREE_SFEN, 3, MAX_MATE_NODES).unwrap();
    let defending = apply_move_impl(SHORTEST_THREE_SFEN, &forcing.solutions[0]).unwrap();
    let loss = analyze_position(&defending, 3, MAX_SEARCH_NODES).unwrap();
    assert_eq!(loss.kind(), "mate");
    assert_eq!(loss.side_to_move(), "w");
    assert_eq!(loss.winner().as_deref(), Some("b"));
    assert_eq!(loss.mate_plies(), Some(2));
    assert_eq!(loss.score_cp(), None);
    let terminal = apply_move_impl(VALID_MATE_SFEN, "5e5c+").unwrap();
    let result = analyze_position(&terminal, 1, 1000).unwrap();
    assert_eq!(result.kind(), "terminal");
    assert_eq!(result.terminal_reason().as_deref(), Some("checkmate"));
    assert!(result.in_check());
    assert_eq!(result.score_cp(), None);
    assert_eq!(result.principal_variation().length(), 0);
    let error = match analyze_position("not sfen", 1, 1000) {
        Ok(_) => panic!("malformed SFEN must fail"),
        Err(error) => error,
    };
    assert_eq!(
        Reflect::get(&error, &JsValue::from_str("code"))
            .unwrap()
            .as_string()
            .as_deref(),
        Some("invalid_sfen")
    );
}

#[wasm_bindgen_test]
fn legal_moves_and_sfen_round_trip_in_browser() {
    let moves = legal_moves(&start_sfen()).expect("start position must be valid");
    assert_eq!(moves.length(), 30);
    let next = apply_move(&start_sfen(), "7g7f").expect("7g7f must be legal");
    let replies = legal_moves(&next).expect("resulting position must be valid");
    let reply = computer_move(&next, 1, 10_000).expect("bounded search must succeed");
    assert!(
        replies
            .iter()
            .any(|candidate| candidate.as_string().as_deref() == Some(&reply.best_move()))
    );
    assert!(reply.nodes() <= 10_000);
    assert_eq!(reply.effective_workers(), 1);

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

    let invalid = analyze_mate_in_one(ALREADY_CHECKED_MATE_SFEN)
        .expect("parseable invalid problem must return an analysis");
    assert!(!invalid.valid_position());
    assert!(invalid.defender_already_in_check());
    assert_eq!(
        invalid.invalid_reason().as_deref(),
        Some("defender_already_in_check")
    );
    assert_eq!(invalid.solutions().length(), 0);

    let mate = analyze_mate_in_one(VALID_MATE_SFEN).expect("mate fixture must be valid");
    assert!(mate.valid_position());
    assert_eq!(mate.position_policy(), "both_kings_required");
    assert!(
        mate.solutions()
            .iter()
            .any(|solution| solution.as_string().as_deref() == Some("5e5c"))
    );

    let shortest = analyze_mate(SHORTEST_THREE_SFEN, 5, MAX_MATE_NODES)
        .expect("bounded mate fixture must be valid");
    assert_eq!(shortest.outcome(), "mate");
    assert_eq!(shortest.shortest_mate_ply(), Some(3));
    assert_eq!(shortest.shortest_proof_ply(), Some(3));
    assert_eq!(shortest.distance_rule(), "all_legal_defender_replies");
    assert_eq!(shortest.position_policy(), "both_kings_required");
    assert!(!shortest.aborted());

    let single = analyze_single_king_mate(SINGLE_KING_SEVEN_SFEN, 13, MAX_MATE_NODES)
        .expect("single-king tsume fixture must be accepted explicitly");
    assert!(single.valid_position());
    assert_eq!(single.position_policy(), "attacker_king_optional");
    assert_eq!(single.distance_rule(), "all_legal_defender_replies");
    assert_eq!(single.shortest_proof_ply(), Some(7));

    let unique = analyze_mate(UNIQUE_FIVE_SFEN, 5, MAX_MATE_NODES)
        .expect("unique mate-in-five fixture must be valid");
    assert_eq!(unique.shortest_mate_ply(), Some(5));
    assert!(unique.unique_solution());
    assert_eq!(unique.solutions().length(), 1);

    let cutoff = analyze_mate(UNIQUE_FIVE_SFEN, 5, 1)
        .expect("resource exhaustion must be represented in the result");
    assert_eq!(cutoff.outcome(), "unknown");
    assert!(cutoff.shortest_mate_ply().is_none());
    assert_eq!(cutoff.solutions().length(), 0);
    assert!(!cutoff.unique_solution());
    assert!(cutoff.aborted());
    assert_eq!(cutoff.reason().as_deref(), Some("node_limit"));

    let error = legal_moves("not sfen").expect_err("malformed SFEN must fail");
    assert_eq!(
        Reflect::get(&error, &JsValue::from_str("code"))
            .expect("error must expose code")
            .as_string()
            .as_deref(),
        Some("invalid_sfen")
    );

    let mate_error = match analyze_mate_in_one("not sfen") {
        Ok(_) => panic!("malformed mate SFEN must fail"),
        Err(error) => error,
    };
    assert_eq!(
        Reflect::get(&mate_error, &JsValue::from_str("code"))
            .expect("error must expose code")
            .as_string()
            .as_deref(),
        Some("invalid_sfen")
    );
}
