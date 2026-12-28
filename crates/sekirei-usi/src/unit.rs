use super::*;
use sekirei_core::color::Color;
use std::sync::mpsc;

#[test]
fn evaluator_mutation_happens_after_inflight_search_has_joined() {
    let abort = Arc::new(AtomicBool::new(false));
    let worker_abort = Arc::clone(&abort);
    let (event_tx, event_rx) = mpsc::channel();
    let worker_tx = event_tx.clone();
    let handle = std::thread::spawn(move || {
        while !worker_abort.load(Ordering::Relaxed) {
            std::thread::yield_now();
        }
        worker_tx.send("search-finished").unwrap();
    });
    let mut search_abort = Some(abort);
    let mut search_handle = Some(handle);

    mutate_evaluator_after_join(&mut search_abort, &mut search_handle, || {
        event_tx.send("evaluator-mutated").unwrap();
    });

    assert_eq!(event_rx.recv().unwrap(), "search-finished");
    assert_eq!(event_rx.recv().unwrap(), "evaluator-mutated");
    assert!(search_abort.is_none());
    assert!(search_handle.is_none());
}

#[test]
fn prestart_wire_format_separates_intrinsic_census_from_observer() {
    let mut stats = CooperativeRootPrestartStats::default();
    stats.passes = 2;
    stats.first_beta_cuts = 1;
    stats.helper_nodes = 30;
    assert_eq!(
        cooperative_root_prestart_lines(stats),
        vec![
            "info string cooperative_root_prestart passes 2 first_beta_cuts 1 first_aborts 0 helper_nodes 30",
        ]
    );
    let mut diag = sekirei_core::search::CooperativeRootPrestartDiagnostics::default();
    diag.helper_jobs_before_first_return = 3;
    diag.helper_completed_probes_before_first_return = 2;
    diag.helper_fail_highs_before_first_return = 1;
    diag.first_main_nodes = 100;
    diag.first_main_us = 200;
    diag.first_beta_helper_nodes = 10;
    stats.diagnostics = Some(diag);
    assert_eq!(
        cooperative_root_prestart_lines(stats)[1],
        "info string cooperative_root_prestart_diag helper_jobs_before_first_return 3 helper_completed_probes_before_first_return 2 helper_fail_highs_before_first_return 1 first_main_nodes 100 first_main_us 200 first_beta_helper_nodes 10"
    );
}

#[test]
fn prestart_cap_wire_format_keeps_policy_census_before_optional_observer() {
    let mut stats = CooperativeRootPrestartStats::default();
    stats.passes = 2;
    let mut cap = sekirei_core::search::CooperativeRootPrestartCapStats::default();
    cap.limit = 1;
    cap.passes = 2;
    cap.initial_claims = 2;
    cap.park_calls = 5;
    cap.resumed_helpers = 3;
    cap.cancelled_helpers = 2;
    stats.cap = Some(cap);
    assert_eq!(
        cooperative_root_prestart_lines(stats),
        vec![
            "info string cooperative_root_prestart passes 2 first_beta_cuts 0 first_aborts 0 helper_nodes 0",
            "info string cooperative_root_prestart_cap limit 1 passes 2 initial_claims 2 park_calls 5 resumed_helpers 3 cancelled_helpers 2",
        ]
    );
    stats.diagnostics = Some(sekirei_core::search::CooperativeRootPrestartDiagnostics::default());
    let lines = cooperative_root_prestart_lines(stats);
    assert_eq!(lines.len(), 3);
    assert!(lines[1].starts_with("info string cooperative_root_prestart_cap "));
    assert!(lines[2].starts_with("info string cooperative_root_prestart_diag "));
}

#[test]
fn score_to_usi_preserves_cp_and_converts_mates() {
    assert_eq!(score_to_usi(137), "cp 137");
    assert_eq!(score_to_usi(-892), "cp -892");
    assert_eq!(score_to_usi(MATE_SCORE - 1), "mate 1");
    assert_eq!(score_to_usi(-(MATE_SCORE - 3)), "mate -3");
}

#[test]
fn score_to_usi_keeps_mate_threshold_consistent() {
    assert_eq!(score_to_usi(MATE_SCORE - 1000), "mate 1000");
    assert_eq!(score_to_usi(-(MATE_SCORE - 1000)), "mate -1000");
    assert_eq!(score_to_usi(MATE_SCORE - 1001), "cp 898999");
}

#[test]
fn dfpn_proof_does_not_turn_the_requested_limit_into_a_mate_distance() {
    let search = |max_depth| {
        let backend = SearchBackend::dfpn();
        let mut board = Board::from_sfen("k8/2K6/9/9/4R4/9/9/9/9 b - 1").unwrap();
        let history = PositionHistory::initial(board.hash());
        backend.search(
            &mut board,
            SearchConfig {
                max_depth,
                node_limit: Some(1_000),
                ..SearchConfig::default()
            },
            &history,
            None,
        )
    };

    let depth_one = search(1);
    let depth_two = search(2);
    for (limit, result) in [(1, depth_one), (2, depth_two)] {
        let report = result.dfpn.expect("DFPN status must survive the adapter");
        assert_eq!(report.outcome, DfpnOutcome::Proven);
        assert_eq!(report.limit_depth, limit);
        assert_eq!(result.depth, 0);
        assert!(report.best_move_from_proof);
        let (status, info) = render_dfpn_info(&result, 1, 1).unwrap();
        assert!(status.contains("outcome proven"));
        assert!(status.contains("distance unknown"));
        assert!(status.contains(&format!("limit_depth {limit}")));
        assert!(status.contains("bestmove_source proof"));
        assert!(info.contains("score mate +"));
        assert!(!info.contains(&format!("score mate {limit}")));
    }
}

#[test]
fn dfpn_unknown_and_disproven_are_not_rendered_as_cp_zero() {
    let backend = SearchBackend::dfpn();
    for node_limit in [0, 1] {
        backend.reset_abort_flag();
        let mut board = Board::from_sfen("k8/2K6/9/9/4R4/9/9/9/9 b - 1").unwrap();
        let history = PositionHistory::initial(board.hash());
        let result = backend.search(
            &mut board,
            SearchConfig {
                max_depth: 50,
                node_limit: Some(node_limit),
                ..SearchConfig::default()
            },
            &history,
            None,
        );
        let report = result.dfpn.unwrap();
        assert_eq!(report.outcome, DfpnOutcome::Unknown);
        assert!(report.aborted);
        assert!(!report.best_move_from_proof);
        assert!(
            result.best_move.is_some(),
            "USI still needs a legal fallback"
        );
        assert!(
            result.pv.is_empty(),
            "fallback must not be presented as proof PV"
        );
        let (status, info) = render_dfpn_info(&result, 1, 1).unwrap();
        assert!(status.contains("outcome unknown"));
        assert!(status.contains("completed false"));
        assert!(status.contains("bestmove_source fallback"));
        assert!(!info.contains("score cp 0"));
        assert!(!info.contains(" pv "));
    }

    let mut board = Board::from_sfen("9/9/9/9/9/9/9/9/9 b - 1").unwrap();
    let history = PositionHistory::initial(board.hash());
    let result = backend.search(
        &mut board,
        SearchConfig {
            max_depth: 7,
            node_limit: Some(1_000),
            ..SearchConfig::default()
        },
        &history,
        None,
    );
    let (status, info) = render_dfpn_info(&result, 1, 1).unwrap();
    assert!(status.contains("outcome disproven"));
    assert!(status.contains("completed true"));
    assert!(status.contains("bestmove_source none"));
    assert!(!info.contains("score cp 0"));
}

#[test]
fn parse_go_binc_winc() {
    // Black has 60s + 1s increment, moves_left = 30, IncrementUsePercent 75:
    // base = 60000/30 + 1000*75/100 = 2750, hard = 2750*3/2 = 4125,
    // soft = 2750*4/5 = 2200
    let cfg = parse_go(
        "btime 60000 wtime 60000 binc 1000 winc 1000",
        Color::Black,
        0,
        false,
        1,
    );
    assert!(cfg.time_limit.is_some(), "hard limit should be set");
    assert!(cfg.soft_limit.is_some(), "soft limit should be set");
    let hard = cfg.time_limit.unwrap().as_millis();
    let soft = cfg.soft_limit.unwrap().as_millis();
    assert!(soft < hard, "soft_limit must be less than hard time_limit");
}

#[test]
fn parse_go_movestogo() {
    // 60s, movestogo=20 → from_main = 60000/20 = 3000
    let cfg = parse_go(
        "btime 60000 wtime 60000 movestogo 20",
        Color::Black,
        0,
        false,
        1,
    );
    let hard = cfg.time_limit.unwrap().as_millis();
    // base = 3000, hard = 4500
    assert!((hard as i64 - 4500).abs() < 100, "hard={hard}");
}

#[test]
fn parse_go_byoyomi_only() {
    // byoyomi 5000, no main time → panic mode, no soft limit
    // byo_safe = 5000 and base = 5000: unused byoyomi is lost, so all of
    // it (minus the zero overhead) is available.
    let cfg = parse_go("byoyomi 5000", Color::Black, 0, false, 1);
    assert!(cfg.time_limit.is_some());
    assert!(cfg.soft_limit.is_none(), "panic mode: no soft limit");
    let hard = cfg.time_limit.unwrap().as_millis();
    assert_eq!(
        hard, 5000,
        "byoyomi-only search should use the full byoyomi"
    );
}

#[test]
fn parse_go_soft_less_than_hard() {
    // Normal case: ample time, no panic
    let cfg = parse_go("btime 120000 wtime 120000", Color::Black, 0, false, 1);
    let hard = cfg.time_limit.unwrap().as_millis();
    let soft = cfg.soft_limit.unwrap().as_millis();
    assert!(soft < hard, "soft={soft} hard={hard}");
}

#[test]
fn byoyomi_hard_within_overhead() {
    // byoyomi 5000, overhead 300 → hard must be <= byo - overhead = 4700
    let cfg = parse_go("byoyomi 5000", Color::Black, 300, false, 1);
    let hard = cfg.time_limit.unwrap().as_millis();
    assert!(hard <= 4700, "hard={hard} exceeds byoyomi - overhead");
}

#[test]
fn pondering_no_limits() {
    let cfg = parse_go("btime 60000 wtime 60000 ponder", Color::Black, 50, true, 1);
    assert!(cfg.time_limit.is_none());
    assert!(cfg.soft_limit.is_none());
}

#[test]
fn infinite_go_has_no_limits() {
    let cfg = parse_go("infinite", Color::White, 50, false, 1);
    assert!(cfg.time_limit.is_none());
    assert!(cfg.soft_limit.is_none());
}

#[test]
fn multipv_value_reaches_search_config() {
    let cfg = parse_go("depth 2", Color::Black, 0, false, 3);
    assert_eq!(cfg.multi_pv, 3);
    assert_eq!(cfg.max_depth, 2);
}

#[test]
fn nodes_value_reaches_search_config_without_a_time_limit() {
    let cfg = parse_go("nodes 4096", Color::Black, 0, false, 1);
    assert_eq!(cfg.node_limit, Some(4096));
    assert!(cfg.time_limit.is_none());
    assert!(cfg.soft_limit.is_none());
}

#[test]
fn malformed_nodes_value_is_ignored_without_panicking() {
    let cfg = parse_go("nodes not-a-number depth 1", Color::Black, 0, false, 1);
    assert_eq!(cfg.node_limit, None);
    assert_eq!(cfg.max_depth, 1);
}

#[test]
fn malformed_clock_value_is_ignored_without_panicking() {
    let cfg = parse_go("btime not-a-number depth 1", Color::Black, 0, false, 1);
    assert!(cfg.time_limit.is_none());
    assert_eq!(cfg.max_depth, 1);
}

#[test]
fn spin_option_parser_enforces_advertised_bounds() {
    let runtime_range = SpinRange::new(4, 9);
    assert_eq!(runtime_range.min, 4);
    assert_eq!(runtime_range.max, 9);
    assert_eq!(
        parse_spin_option(&["name", "Threads", "value", "0"], "Threads", THREADS_RANGE,),
        Ok(0)
    );
    assert_eq!(
        parse_spin_option(
            &["name", "LazyFlags", "value", "8191"],
            "LazyFlags",
            LAZY_FLAGS_RANGE,
        ),
        Ok(8191)
    );
    assert_eq!(
        parse_spin_option(
            &["name", "LazyFlags", "value", "4111"],
            "LazyFlags",
            LAZY_FLAGS_RANGE,
        ),
        Ok(4111)
    );
    assert!(
        parse_spin_option(
            &["name", "LazyFlags", "value", "32768"],
            "LazyFlags",
            LAZY_FLAGS_RANGE,
        )
        .is_err()
    );
    assert!(
        parse_spin_option(
            &["name", "Threads", "value", "513"],
            "Threads",
            THREADS_RANGE,
        )
        .is_err()
    );
    assert!(
        parse_spin_option(
            &["name", "Hash", "value", "18446744073709551616"],
            "Hash",
            HASH_MB_RANGE,
        )
        .is_err()
    );
    assert!(parse_spin_option(&["name", "MultiPV"], "MultiPV", MULTI_PV_RANGE).is_err());
    assert!(
        parse_spin_option(&["name", "Hash", "not-value", "64"], "Hash", HASH_MB_RANGE,).is_err()
    );
}

#[test]
fn check_option_parser_accepts_only_explicit_boolean_values() {
    assert_eq!(
        parse_check_option(
            &["name", "LazyDiagnostics", "value", "true"],
            "LazyDiagnostics",
        ),
        Ok(true)
    );
    assert_eq!(
        parse_check_option(
            &["name", "LazyDiagnostics", "value", "false"],
            "LazyDiagnostics",
        ),
        Ok(false)
    );
    for parts in [
        &["name", "LazyDiagnostics"][..],
        &["name", "LazyDiagnostics", "not-value", "true"][..],
        &["name", "LazyDiagnostics", "value", "yes"][..],
    ] {
        assert!(parse_check_option(parts, "LazyDiagnostics").is_err());
    }
}

#[test]
fn unit_interval_parser_rejects_malformed_non_finite_and_out_of_range_values() {
    assert!(
        parse_unit_interval_option(
            &["name", "BookMinConfidence", "not-value", "0.5"],
            "BookMinConfidence",
        )
        .is_err()
    );
    assert!(
        parse_unit_interval_option(&["name", "BookMinConfidence", "value"], "BookMinConfidence",)
            .is_err()
    );
    for invalid in ["garbage", "NaN", "inf", "-0.1", "1.1"] {
        assert!(
            parse_unit_interval_option(
                &["name", "BookMinConfidence", "value", invalid],
                "BookMinConfidence",
            )
            .is_err(),
            "accepted {invalid}"
        );
    }
    assert_eq!(
        parse_unit_interval_option(
            &["name", "BookMinConfidence", "value", "0.25"],
            "BookMinConfidence",
        ),
        Ok(0.25)
    );
}

#[test]
fn unit_interval_reporting_wrapper_preserves_valid_values_and_rejects_errors() {
    assert_eq!(
        parse_unit_interval_option_or_report(&["name", "x", "value", "0.25"], "x"),
        Some(0.25)
    );
    assert_eq!(
        parse_unit_interval_option_or_report(&["name", "x", "value", "NaN"], "x"),
        None
    );
}

#[test]
fn every_backend_supports_common_lifecycle_operations() {
    let backends = [
        SearchBackend::speculative(1, 0),
        SearchBackend::speculative(1, 1),
        SearchBackend::lazy_smp(1, 1),
        SearchBackend::dfpn(),
        SearchBackend::shared_mcts(),
    ];
    for backend in backends {
        backend.abort_flag().store(true, Ordering::Relaxed);
        backend.reset_abort_flag();
        assert!(!backend.abort_flag().load(Ordering::Relaxed));
        backend.clear_tt();
        assert_eq!(backend.probe_tt(0x1234), None);
    }
    assert_eq!(threads_for_lazy_smp(0), 1);
    assert_eq!(threads_for_lazy_smp(3), 3);
}

#[test]
fn lazy_root_hint_diagnostic_line_is_stable() {
    assert_eq!(
        lazy_smp_root_hint_diagnostic_line(LazySmpRootHintEffectiveness {
            publications: 7,
            eligible_reads: 5,
            applied: 3,
            ..LazySmpRootHintEffectiveness::default()
        }),
        "info string lazy_smp_root_hint publications 7 eligible_reads 5 applied 3 first_move_beta_cuts 0 researches 0 research_nodes 0 stale_research_nodes 0 stale_reads 0 depth_gap_sum 0 depth_gap_max 0 generation_gap_sum 0 generation_gap_max 0"
    );
}

#[test]
fn backend_adjudicates_draw_and_both_perpetual_check_perspectives() {
    fn repeated_history(current: u64, black_checks: bool, white_checks: bool) -> PositionHistory {
        let mut history = PositionHistory::initial(current);
        for (hash, mover, gave_check) in [
            (11, Color::Black, black_checks),
            (12, Color::White, white_checks),
            (13, Color::Black, black_checks),
            (current, Color::White, white_checks),
        ]
        .into_iter()
        .cycle()
        .take(12)
        {
            history.push_after_move(hash, mover, gave_check);
        }
        history
    }

    let backend = SearchBackend::speculative(1, 0);
    let config = SearchConfig {
        max_depth: 1,
        time_limit: None,
        node_limit: Some(1),
        soft_limit: None,
        multi_pv: 1,
    };
    let mut board = Board::startpos();
    let current = board.hash();

    let draw = backend.search(
        &mut board,
        config,
        &repeated_history(current, false, false),
        None,
    );
    assert_eq!(draw.score, 0);
    assert_eq!(draw.nodes, 0);
    assert!(draw.best_move.is_some());

    let losing = backend.search(
        &mut board,
        config,
        &repeated_history(current, true, false),
        None,
    );
    assert_eq!(losing.score, -MATE_SCORE + 1);

    let winning = backend.search(
        &mut board,
        config,
        &repeated_history(current, false, true),
        None,
    );
    assert_eq!(winning.score, MATE_SCORE - 1);
}

#[test]
fn movetime_overhead_deducted() {
    // movetime 1000, overhead 50 → hard = 950
    let cfg = parse_go("movetime 1000", Color::Black, 50, false, 1);
    let hard = cfg.time_limit.unwrap().as_millis();
    assert!(hard <= 950, "hard={hard}");
    assert!(cfg.soft_limit.is_none());
}

#[test]
fn oversized_clock_values_do_not_overflow_time_budget_arithmetic() {
    let cfg = parse_go(
        &format!("btime {} binc {} byoyomi {}", u64::MAX, u64::MAX, u64::MAX),
        Color::Black,
        0,
        false,
        1,
    );
    let hard = cfg.time_limit.expect("clock input should produce a limit");
    assert!(hard <= Duration::from_millis(u64::MAX));
}

#[test]
fn spec_top_n_zero_uses_the_root_safety_enabled_usi_backend() {
    let backend = SearchBackend::speculative(1, 0);
    assert!(
        matches!(backend, SearchBackend::Sequential(_)),
        "SpecTopN=0 must not bypass the regular root-safety search path"
    );

    let mut board = Board::startpos();
    let history = PositionHistory::initial(board.hash());
    let result = backend.search(
        &mut board,
        SearchConfig {
            max_depth: 2,
            time_limit: None,
            // Leave enough budget for a completed depth-one root-safety
            // scan to be reused on the next iterative-deepening pass.
            node_limit: Some(20_000),
            soft_limit: None,
            multi_pv: 1,
        },
        &history,
        None,
    );
    let best = result
        .best_move
        .expect("root search must return a legal move");
    assert!(generate_legal_moves(&mut board).contains(&best));
    let root_safety = result
        .root_safety
        .expect("sequential USI route must expose root-safety metrics");
    assert!(root_safety.root_mate_in_one_cache_hits > 0);
    assert!(root_safety.root_mate_blunder_cache_hits > 0);
}

#[test]
fn ponder_uses_the_completed_legal_pv_before_the_tt_reply() {
    use sekirei_core::sfen::{board_to_sfen, move_from_usi};

    let mut board = Board::startpos();
    let before = board_to_sfen(&board);
    let before_hash = board.hash();
    let best = move_from_usi("7g7f", &board).unwrap();
    let other_root = move_from_usi("2g2f", &board).unwrap();
    let backend = SearchBackend::speculative(1, 0);

    let token = board.do_move(best);
    let history = PositionHistory::initial(board.hash());
    backend.search(
        &mut board,
        SearchConfig {
            max_depth: 3,
            ..SearchConfig::default()
        },
        &history,
        None,
    );
    let tt_reply = backend
        .probe_tt(board.hash())
        .expect("child search stores a TT move");
    let pv_reply = generate_legal_moves(&mut board)
        .into_iter()
        .find(|&candidate| candidate != tt_reply)
        .expect("the opponent has another legal reply");
    let mut illegal = move_from_usi("3c3d", &board).unwrap();
    illegal.to = move_from_usi("8c8d", &board).unwrap().to;
    assert!(!generate_legal_moves(&mut board).contains(&illegal));
    board.undo_move(token);

    assert_eq!(
        report::legal_ponder_move(&backend, &mut board, best, &[best, pv_reply]),
        Some(pv_reply)
    );
    for pv in [
        &[best, illegal][..],
        &[other_root, pv_reply][..],
        &[best][..],
        &[],
    ] {
        assert_eq!(
            report::legal_ponder_move(&backend, &mut board, best, pv),
            Some(tt_reply)
        );
    }
    assert_eq!(board.hash(), before_hash);
    assert_eq!(board_to_sfen(&board), before);
}
