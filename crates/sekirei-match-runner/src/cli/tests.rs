use super::*;

use std::sync::atomic::{AtomicU64, Ordering};

static FAILURE_TEST_ID: AtomicU64 = AtomicU64::new(0);

fn failure_test_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "sekirei-match-{label}-{}-{}.jsonl",
        std::process::id(),
        FAILURE_TEST_ID.fetch_add(1, Ordering::Relaxed)
    ))
}

#[cfg(unix)]
fn synthetic_engine(go_action: &str) -> UsiEngine {
    let script = format!(
        r#"while IFS= read -r line; do
  case "$line" in
usi) echo 'id name synthetic'; echo 'usiok' ;;
isready) echo 'readyok' ;;
go*) {go_action} ;;
quit) exit 0 ;;
  esac
done"#
    );
    launch_and_init("/bin/sh", &["-c".to_string(), script], &[]).unwrap()
}

#[cfg(unix)]
fn failed_synthetic_move(go_action: &str) -> (serde_json::Value, EndReason) {
    let path = failure_test_path("failure");
    let mut failures = MoveFailureJournal {
        file: Some(fs::File::create(&path).unwrap()),
        path: Some(path.clone()),
    };
    let mut e1 = synthetic_engine(go_action);
    let mut e2 = synthetic_engine(":");
    let mut transcript = Transcript(None);
    let (outcome, moves, reason) = run_game(
        &mut e1,
        &mut e2,
        true,
        1,
        None,
        None,
        1,
        EnteringKingRule::NoEnteringKing,
        "startpos",
        7,
        &mut transcript,
        &mut failures,
    );
    e1.kill();
    e2.kill();
    assert_eq!(outcome, Outcome::E2Win);
    assert!(moves.is_empty());
    drop(failures);
    let content = fs::read_to_string(&path).unwrap();
    fs::remove_file(path).unwrap();
    let lines: Vec<_> = content.lines().collect();
    assert_eq!(lines.len(), 1);
    (serde_json::from_str(lines[0]).unwrap(), reason)
}

#[cfg(unix)]
#[test]
fn missing_bestmove_records_actual_timeout_and_budget() {
    let (record, reason) = failed_synthetic_move(":");
    assert_eq!(reason, EndReason::TimeForfeit);
    assert_eq!(record["error_kind"], "timeout");
    assert_eq!(record["io_error_kind"], "TimedOut");
    assert_eq!(record["timeout_budget_ms"], 3001);
    assert!(record["elapsed_ms"].as_u64().unwrap() >= 3000);
    assert_eq!(record["game_num"], 7);
    assert_eq!(record["ply"], 0);
    assert_eq!(record["engine_arm"], "e1");
    assert!(record["engine_pid"].as_u64().unwrap() > 0);
}

#[cfg(unix)]
#[test]
fn output_chatter_does_not_extend_failure_budget() {
    let (record, reason) =
        failed_synthetic_move("while :; do echo 'info depth 1'; sleep 0.05; done");
    assert_eq!(reason, EndReason::TimeForfeit);
    assert_eq!(record["error_kind"], "timeout");
    assert_eq!(record["timeout_budget_ms"], 3001);
    assert!(record["elapsed_ms"].as_u64().unwrap() < 10000);
}

#[cfg(unix)]
#[test]
fn disconnection_and_malformed_bestmove_have_distinct_failure_records() {
    let (disconnected, reason) = failed_synthetic_move("exit 0");
    assert_eq!(reason, EndReason::EngineError);
    assert_eq!(disconnected["error_kind"], "disconnected");
    assert_eq!(disconnected["io_error_kind"], "BrokenPipe");

    let (malformed, reason) = failed_synthetic_move("echo bestmove");
    assert_eq!(reason, EndReason::EngineError);
    assert_eq!(malformed["error_kind"], "protocol_failure");
    assert_eq!(malformed["io_error_kind"], "InvalidData");
    assert_eq!(malformed["error_message"], "bestmove has no move");
}

#[test]
fn move_failure_journal_propagates_write_errors() {
    let path = failure_test_path("failure-readonly");
    fs::write(&path, "").unwrap();
    let mut journal = MoveFailureJournal {
        file: Some(fs::File::open(&path).unwrap()),
        path: Some(path.clone()),
    };
    assert!(
        journal
            .record_go_error(
                1,
                0,
                "e1",
                12,
                100,
                3001,
                &io::Error::new(io::ErrorKind::TimedOut, "synthetic timeout"),
            )
            .is_err()
    );
    drop(journal);
    fs::remove_file(path).unwrap();
}

#[cfg(unix)]
#[test]
fn launch_and_init_returns_an_error_when_the_child_exits_during_handshake() {
    let args = vec!["-c".to_string(), "read line; exit 0".to_string()];
    assert!(launch_and_init("/bin/sh", &args, &[]).is_err());
}

#[test]
fn gameover_results_are_from_each_engine_perspective() {
    assert_eq!(gameover_results(Outcome::E1Win), ("win", "lose"));
    assert_eq!(gameover_results(Outcome::E2Win), ("lose", "win"));
    assert_eq!(gameover_results(Outcome::Draw), ("draw", "draw"));
}

#[test]
fn match_start_position_never_falls_back_to_startpos() {
    let (prefix, board) = parse_start_position("startpos").unwrap();
    assert_eq!(prefix, "position startpos");
    assert_eq!(board.hash(), Board::startpos().hash());

    let sfen = "4k4/9/9/9/9/9/9/9/4K4 w - 1";
    let (prefix, board) = parse_start_position(sfen).unwrap();
    assert_eq!(prefix, format!("position sfen {sfen}"));
    assert_eq!(board.side_to_move, Color::White);

    assert!(parse_start_position("not-a-valid-sfen").is_err());
}

#[test]
fn opening_prefix_retains_moves_and_appends_only_one_moves_token() {
    let opening = parse_opening("startpos moves 7g7f 3c3d").unwrap();
    assert_eq!(opening.history.entries().len(), 3);
    assert_eq!(opening.command, "position startpos moves 7g7f 3c3d");
    assert_eq!(
        append_position_moves(&opening.command, &[]),
        opening.command
    );
    let played = vec!["2g2f".to_string(), "8c8d".to_string()];
    let command = append_position_moves(&opening.command, &played);
    assert_eq!(command, "position startpos moves 7g7f 3c3d 2g2f 8c8d");
    assert_eq!(
        command
            .split_whitespace()
            .filter(|token| *token == "moves")
            .count(),
        1
    );
    let (board, history) = sekirei_core::sfen::parse_position_cmd_with_history(
        command.strip_prefix("position ").unwrap(),
    )
    .unwrap();
    assert_eq!(history.entries().len(), 5);
    let replayed = parse_opening(command.strip_prefix("position ").unwrap()).unwrap();
    assert_eq!(replayed.board.hash(), board.hash());
    assert_eq!(
        append_position_moves(&position_prefix("startpos"), &played),
        "position startpos moves 2g2f 8c8d"
    );
    // An empty explicit prefix remains appendable without a second keyword.
    assert_eq!(
        append_position_moves(&parse_opening("startpos moves").unwrap().command, &played),
        "position startpos moves 2g2f 8c8d"
    );
}

#[test]
fn raw_sfen_opening_prefix_preserves_white_to_move_history() {
    let base = "4k4/9/9/9/9/9/9/9/4K4 w - 1";
    let opening = parse_opening(&format!("{base} moves 5a5b 5i5h")).unwrap();
    assert_eq!(opening.initial_sfen.as_deref(), Some(base));
    assert_eq!(opening.history.entries().len(), 3);
    assert_eq!(opening.history.entries()[1].mover, Some(Color::White));
    assert_eq!(opening.history.entries()[2].mover, Some(Color::Black));
    assert_eq!(opening.board.side_to_move, Color::White);
    assert_eq!(
        opening.command,
        format!("position sfen {base} moves 5a5b 5i5h")
    );
    let played = vec!["5b5a".to_string()];
    assert_eq!(
        append_position_moves(&opening.command, &played),
        format!("position sfen {base} moves 5a5b 5i5h 5b5a")
    );
}

#[test]
fn opening_prefix_rejects_illegal_moves_and_unknown_suffixes() {
    let initial = board_to_sfen(&Board::startpos());
    for prefix in ["startpos".to_string(), initial] {
        let error = match parse_opening(&format!("{prefix} moves 7g7e")) {
            Ok(_) => panic!("a pawn cannot move two squares"),
            Err(error) => error,
        };
        assert!(error.contains("invalid opening move at ply 1"), "{error}");
        assert!(error.contains("illegal move"), "{error}");
    }
    assert!(parse_opening("startpos ignored").is_err());
    assert!(parse_opening("startpos moves 7g7f moves 3c3d").is_err());
}

#[test]
fn opening_prefix_rejects_repetition_at_or_before_its_last_move() {
    let base = "4k4/9/9/9/9/9/9/9/4K4 b - 1";
    let cycle = "5i5h 5a5b 5h5i 5b5a";
    let prefix = format!("{base} moves {cycle} {cycle} {cycle}");
    for opening in [prefix.clone(), format!("{prefix} 5i5h")] {
        let error = match parse_opening(&opening) {
            Ok(_) => panic!("fourfold repetition must not become a new opening"),
            Err(error) => error,
        };
        assert!(
            error.contains("already ended by repetition at ply 12"),
            "{error}"
        );
    }
}

#[test]
fn opening_prefix_history_adjudicates_repetition_on_the_next_cycle() {
    let base = "4k4/9/9/9/9/9/9/9/4K4 b - 1";
    let cycle = "5i5h 5a5b 5h5i 5b5a";
    let mut opening = parse_opening(&format!("{base} moves {cycle} {cycle}")).unwrap();
    assert_eq!(opening.history.entries().len(), 9);
    assert_eq!(opening.history.outcome_at_current_position(), None);
    for (index, text) in cycle.split_whitespace().enumerate() {
        let mover = opening.board.side_to_move;
        let mv = move_from_usi(text, &opening.board).unwrap();
        opening.board.do_move(mv);
        opening.history.push_after_move(
            opening.board.hash(),
            mover,
            is_in_check(&opening.board, opening.board.side_to_move),
        );
        assert_eq!(
            opening.history.outcome_at_current_position(),
            (index == 3).then_some(RepetitionOutcome::Draw)
        );
    }
}

#[test]
fn csa_replays_the_opening_prefix_before_played_moves() {
    let played = vec!["2g2f".to_string()];
    let csa = game_to_csa("startpos moves 7g7f 3c3d", &played, EndReason::Resign).unwrap();
    assert_eq!(csa, "V2.2\nPI\n+\n+7776FU\n-3334FU\n+2726FU\n%TORYO\n");
    let base = board_to_sfen(&Board::startpos());
    let csa = game_to_csa(
        &format!("{base} moves 7g7f 3c3d"),
        &played,
        EndReason::Resign,
    )
    .unwrap();
    assert_eq!(
        csa,
        format!("V2.2\n'sekirei_initial_sfen: {base}\n+7776FU\n-3334FU\n+2726FU\n%TORYO\n")
    );
    assert!(game_to_csa("startpos moves 7g7e", &played, EndReason::Resign).is_err());
}

#[test]
fn csa_win_declaration_records_the_turn_for_both_sides() {
    let black = "K1RPBPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 w - 1 moves 5e5f";
    let white = "9/9/9/9/4K4/9/1npnplpl1/1gpgpsps1/k1rpbppp1 b - 1 moves 5e5d";
    let cases = [
        (
            black,
            "black",
            include_str!("../../tests/fixtures/entering_king_black.csa"),
        ),
        (
            white,
            "white",
            include_str!("../../tests/fixtures/entering_king_white.csa"),
        ),
    ];
    for (sfen, side, expected) in cases {
        let csa =
            game_to_csa_with_rule(sfen, &[], EndReason::Win, EnteringKingRule::CsaRule27).unwrap();
        assert!(csa.contains(&format!("'sekirei_kachi_turn: {side}\n%KACHI\n")));
        assert_eq!(csa, expected);
        assert!(game_to_csa(sfen, &[], EndReason::Win).is_err());
    }
    assert!(
        game_to_csa_with_rule("startpos", &[], EndReason::Win, EnteringKingRule::CsaRule27)
            .is_err()
    );
}

#[cfg(unix)]
#[test]
fn unqualified_bestmove_win_loses_without_a_training_record() {
    let mut e1 = synthetic_engine("echo 'bestmove win'");
    let mut e2 = synthetic_engine(":");
    let mut transcript = Transcript(None);
    let mut failures = MoveFailureJournal {
        file: None,
        path: None,
    };
    let (outcome, moves, reason) = run_game(
        &mut e1,
        &mut e2,
        true,
        1000,
        None,
        None,
        1,
        EnteringKingRule::NoEnteringKing,
        "startpos",
        1,
        &mut transcript,
        &mut failures,
    );
    e1.kill();
    e2.kill();
    assert_eq!(outcome, Outcome::E2Win);
    assert_eq!(reason, EndReason::InvalidDeclaration);
    assert!(moves.is_empty());
    assert!(
        game_to_csa_with_rule("startpos", &moves, reason, EnteringKingRule::CsaRule27).is_err()
    );
}

#[cfg(unix)]
#[test]
fn late_byoyomi_declaration_is_invalid_even_with_response_grace() {
    let mut e1 = synthetic_engine("sleep 1; echo 'bestmove win'");
    let mut e2 = synthetic_engine(":");
    let mut transcript = Transcript(None);
    let mut failures = MoveFailureJournal {
        file: None,
        path: None,
    };
    let (outcome, _, reason) = run_game(
        &mut e1,
        &mut e2,
        true,
        100,
        None,
        None,
        1,
        EnteringKingRule::CsaRule27,
        "K1RPBPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 b - 1",
        1,
        &mut transcript,
        &mut failures,
    );
    e1.kill();
    e2.kill();
    assert_eq!(outcome, Outcome::E2Win);
    assert_eq!(reason, EndReason::InvalidDeclaration);
}

#[test]
fn opening_loader_reports_the_physical_source_line() {
    let path = std::env::temp_dir().join(format!(
        "sekirei-match-invalid-openings-{}-{}.sfen",
        std::process::id(),
        now_ms()
    ));
    fs::write(&path, "# comment\n\nnot-a-valid-sfen\n").unwrap();
    let error = load_positions(&path).unwrap_err();
    let _ = fs::remove_file(path);
    assert!(error.contains("at line 3"), "unexpected error: {error}");
}

#[test]
fn opening_loader_accepts_startpos_and_raw_sfen() {
    let path = std::env::temp_dir().join(format!(
        "sekirei-match-valid-openings-{}-{}.sfen",
        std::process::id(),
        now_ms()
    ));
    let sfen = "4k4/9/9/9/9/9/9/9/4K4 w - 1";
    let prefixed = "startpos moves 7g7f 3c3d";
    fs::write(&path, format!("startpos\n{sfen}\n{prefixed}\n")).unwrap();
    let positions = load_positions(&path).unwrap();
    let _ = fs::remove_file(path);
    assert_eq!(positions, ["startpos", sfen, prefixed]);
}

#[test]
fn selfplay_csa_replays_startpos_resignation_without_inventing_result() {
    let moves = vec!["7g7f".to_string(), "3c3d".to_string()];
    let csa = game_to_csa("startpos", &moves, EndReason::Resign).unwrap();
    assert!(csa.starts_with("V2.2\nPI\n+\n+7776FU\n-3334FU\n"));
    assert!(csa.ends_with("%TORYO\n"));
}

#[test]
fn selfplay_csa_rejects_non_game_results() {
    assert!(game_to_csa("startpos", &[], EndReason::MaxMoves).is_err());
    assert!(game_to_csa("startpos", &[], EndReason::TimeForfeit).is_err());
    assert!(game_to_csa("startpos", &[], EndReason::Win).is_err());
}

#[test]
fn perpetual_check_repetition_awards_a_loss_to_the_checking_side() {
    assert_eq!(
        repetition_result(true, RepetitionOutcome::PerpetualCheck(Color::Black)),
        (Outcome::E2Win, EndReason::PerpetualCheck(Color::Black))
    );
    assert_eq!(
        repetition_result(true, RepetitionOutcome::PerpetualCheck(Color::White)),
        (Outcome::E1Win, EndReason::PerpetualCheck(Color::White))
    );
    assert_eq!(
        repetition_result(false, RepetitionOutcome::PerpetualCheck(Color::Black)),
        (Outcome::E1Win, EndReason::PerpetualCheck(Color::Black))
    );
    assert_eq!(
        repetition_result(false, RepetitionOutcome::Draw),
        (Outcome::Draw, EndReason::Repetition)
    );
}

#[test]
fn perpetual_check_csa_retains_the_loser_for_training_replay() {
    let moves = vec!["7g7f".to_string(), "3c3d".to_string()];
    let csa = game_to_csa("startpos", &moves, EndReason::PerpetualCheck(Color::Black)).unwrap();
    assert!(csa.contains("'sekirei_perpetual_check_loser: black\n"));
    assert!(csa.ends_with("%SENNICHITE\n"));
}

#[test]
fn selfplay_manifest_preserves_each_scheduled_sfen_and_source() {
    let game_list = vec![
        (true, "sfenA".to_string()),
        (false, "sfenA".to_string()),
        (true, "sfenB".to_string()),
    ];
    let manifest =
        selfplay_start_positions_manifest(&game_list, Some(Path::new("data/gate/openings.sfen")));
    assert_eq!(manifest["mode"], "sfen");
    assert_eq!(manifest["positions_file"], "data/gate/openings.sfen");
    assert_eq!(manifest["unique_count"], 2);
    assert_eq!(
        manifest["scheduled"],
        serde_json::json!(["sfenA", "sfenA", "sfenB"])
    );
}

#[test]
fn selfplay_manifest_marks_single_startpos_run() {
    let game_list = vec![(true, "startpos".to_string())];
    let manifest = selfplay_start_positions_manifest(&game_list, None);
    assert_eq!(manifest["mode"], "startpos");
    assert!(manifest["positions_file"].is_null());
    assert_eq!(manifest["unique_count"], 1);
}

#[test]
fn csa_piece_names_cover_promotions() {
    assert_eq!(csa_piece_name(PieceKind::Tokin), "TO");
    assert_eq!(csa_piece_name(PieceKind::Uma), "UM");
    assert_eq!(csa_piece_name(PieceKind::Ryu), "RY");
}

fn rec(id: &str, result: &str) -> Game {
    let line = format!(r#"{{"id":"{id}","result":"{result}"}}"#);
    let mut game = parse_games(&line).unwrap().remove(0);
    game.line = 0;
    game
}

#[test]
fn tally_records_matches_elo_module_inputs() {
    // Same 46/14 split used by the gate tests below -- summarize's tally
    // must feed elo::elo_diff/los the exact counts a normal run would.
    let mut records: Vec<_> = (0..46)
        .map(|i| rec(&format!("c{i}"), "candidate_win"))
        .collect();
    records.extend((0..14).map(|i| rec(&format!("b{i}"), "baseline_win")));
    let (e1_wins, draws, e2_wins) = tally_records(&records);
    assert_eq!((e1_wins, draws, e2_wins), (46, 0, 14));
    let elo = elo::elo_diff(e1_wins, draws, e2_wins);
    let los = elo::los(e1_wins, draws, e2_wins);
    assert!(
        elo > 0.0,
        "candidate won more, elo_diff should be positive: {elo}"
    );
    assert!(
        los > 0.5,
        "candidate won more, los should exceed 50%: {los}"
    );
}

#[test]
fn tally_records_counts_draws_separately() {
    let records = vec![
        rec("a", "candidate_win"),
        rec("b", "baseline_win"),
        rec("c", "draw"),
        rec("d", "draw"),
    ];
    assert_eq!(tally_records(&records), (1, 2, 1));
}

#[test]
fn timed_out_go_error_becomes_time_forfeit() {
    let e = std::io::Error::new(std::io::ErrorKind::TimedOut, "engine read timeout");
    assert_eq!(end_reason_for_go_error(&e), EndReason::TimeForfeit);
}

#[test]
fn disconnected_go_error_stays_engine_error_not_time_forfeit() {
    // A dead/crashed process must not be misclassified as a time
    // forfeit -- see engine::map_recv_result, which is what makes this
    // distinction possible in the first place.
    let e = std::io::Error::new(
        std::io::ErrorKind::BrokenPipe,
        "engine process disconnected",
    );
    assert_eq!(end_reason_for_go_error(&e), EndReason::EngineError);
}

#[test]
fn fischer_clock_accounting_is_bounded_and_reports_flag_fall() {
    assert_eq!(fischer_clock_after_move(1_000, 100, 900, 50), Some(200));
    assert_eq!(fischer_clock_after_move(500, 1_000, 1_400, 100), Some(100));
    assert_eq!(fischer_clock_after_move(500, 1_000, 1_601, 100), None);
    assert_eq!(fischer_clock_after_move(1_000, 100, 1_151, 50), None);
    assert_eq!(
        fischer_clock_after_move(u64::MAX, u64::MAX, 1, 100),
        Some(u64::MAX - 1),
        "large CLI clock values must saturate instead of overflowing"
    );
}

#[test]
fn options_json_renders_name_value_pairs() {
    let options = vec!["Threads=1".to_string(), "MoveOverhead=100".to_string()];
    assert_eq!(
        options_json(&options),
        r#"{"Threads":"1","MoveOverhead":"100"}"#
    );
}

#[test]
fn options_json_on_empty_input_is_empty_object() {
    assert_eq!(options_json(&[]), "{}");
}

#[test]
fn json_number_uses_null_for_non_finite_values() {
    assert_eq!(json_number_or_null(12.345, 2), "12.35");
    assert_eq!(json_number_or_null(f64::INFINITY, 2), "null");
    assert_eq!(json_number_or_null(f64::NAN, 2), "null");
}

#[test]
fn json_string_or_null_is_valid_json() {
    assert_eq!(json_string_or_null(None), "null");
    assert_eq!(json_string_or_null(Some("a\\\"b")), "\"a\\\\\\\"b\"");
}

#[test]
fn json_f64_accepts_json_exponent_notation() {
    assert_eq!(
        json_f64(r#"{"los":2.87235595958224e-06}"#, "los"),
        Some(2.87235595958224e-06)
    );
}

fn moves(seq: &[&str]) -> Vec<String> {
    seq.iter().map(|s| s.to_string()).collect()
}

#[test]
fn diversity_stats_all_identical_games_has_low_ratio() {
    let game = moves(&["7g7f", "3c3d", "2g2f", "8c8d"]);
    let games = vec![game.clone(), game.clone(), game.clone(), game];
    let stats = diversity_stats(&games);
    assert_eq!(stats.unique_prefix20, 1);
    assert_eq!(stats.top_prefix20_count, 4);
    assert_eq!(stats.diversity_ratio, 0.25);
}

#[test]
fn diversity_stats_all_distinct_games_has_ratio_one() {
    let games = vec![
        moves(&["7g7f", "3c3d"]),
        moves(&["2g2f", "8c8d"]),
        moves(&["5g5f", "5c5d"]),
    ];
    let stats = diversity_stats(&games);
    assert_eq!(stats.unique_prefix20, 3);
    assert_eq!(stats.top_prefix20_count, 1);
    assert_eq!(stats.diversity_ratio, 1.0);
}

#[test]
fn diversity_stats_only_looks_at_first_20_plies() {
    // Two games sharing the same first 20 moves but diverging after --
    // e.g. a real opening book transposing back before deviating late --
    // still count as one repeated "opening", by design: the diversity
    // check is about whether the match is genuinely re-exploring the
    // position space, not about total game length.
    let mut a = vec!["m".to_string(); 20];
    let mut b = a.clone();
    a.push("tail_a".to_string());
    b.push("tail_b".to_string());
    let stats = diversity_stats(&[a, b]);
    assert_eq!(stats.unique_prefix20, 1);
    assert_eq!(stats.diversity_ratio, 0.5);
}

#[test]
fn diversity_stats_on_empty_input_is_zero() {
    let stats = diversity_stats(&[]);
    assert_eq!(stats.diversity_ratio, 0.0);
    assert_eq!(stats.top_prefix20_count, 0);
}

#[test]
fn duplicate_stats_counts_exact_replays() {
    let stats = duplicate_stats(&[
        "sfenA\n7g7f 3c3d".to_string(),
        "sfenA\n7g7f 3c3d".to_string(),
        "sfenB\n7g7f 3c3d".to_string(),
    ]);
    assert_eq!(stats.unique_games, 2);
    assert_eq!(stats.duplicate_games, 1);
    assert_eq!(stats.top_game_count, 2);
    assert!((stats.duplicate_ratio - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn engine_assignment_uses_board_side_not_ply_parity() {
    assert!(engine1_to_move(true, Color::Black));
    assert!(!engine1_to_move(true, Color::White));
    assert!(engine1_to_move(false, Color::White));
    assert!(!engine1_to_move(false, Color::Black));
}

#[test]
fn low_diversity_message_fires_below_threshold() {
    // A PASS-looking Elo must never matter here -- this check runs
    // before the statistics are even consulted, so it only ever sees the ratio.
    assert!(low_diversity_message(Some(0.1), 0.3).is_some());
}

#[test]
fn low_diversity_message_silent_at_or_above_threshold() {
    assert_eq!(low_diversity_message(Some(0.3), 0.3), None);
    assert_eq!(low_diversity_message(Some(0.9), 0.3), None);
}

#[test]
fn low_diversity_message_silent_when_field_missing() {
    // Legacy result files predating this check must not start failing.
    assert_eq!(low_diversity_message(None, 0.3), None);
}

fn gate_args(args: &[&str]) -> Vec<String> {
    args.iter().map(|value| (*value).to_string()).collect()
}

#[test]
fn gate_options_reject_invalid_values_instead_of_using_defaults() {
    let error = parse_gate_options(&gate_args(&["result.json", "--elo1", "2O"]))
        .err()
        .expect("invalid Elo must fail closed");
    assert!(
        error.contains("invalid --elo1"),
        "unexpected error: {error}"
    );

    let error = parse_gate_options(&gate_args(&["result.json", "--pass-los", "1.1"]))
        .err()
        .expect("out-of-range LOS must fail closed");
    assert!(error.contains("0..=1"), "unexpected error: {error}");
}

#[test]
fn gate_options_reject_unknown_or_ambiguous_arguments() {
    assert!(parse_gate_options(&gate_args(&["result.json", "--elol", "20"])).is_err());
    assert!(parse_gate_options(&gate_args(&["first.json", "second.json"])).is_err());
    assert!(parse_gate_options(&gate_args(&["result.json", "--alpha"])).is_err());
    assert!(parse_gate_options(&gate_args(&["result.json", "--require-complete-pairs"])).is_err());
}

#[test]
fn gate_options_parse_explicit_contract() {
    let options = parse_gate_options(&gate_args(&[
        "result.json",
        "--pass-elo",
        "12.5",
        "--sprt",
        "--elo0",
        "0",
        "--elo1",
        "10",
        "--sprt-variant",
        "trinomial",
        "--paired-by-id",
        "--require-complete-pairs",
    ]))
    .expect("valid gate contract");
    assert_eq!(options.path, "result.json");
    assert_eq!(options.pass_elo, 12.5);
    assert!(options.sprt);
    assert_eq!(options.elo1, 10.0);
    assert!(options.paired_by_id);
    assert!(options.require_complete_pairs);
}

#[test]
fn standalone_gate_requires_complete_clean_evidence() {
    let clean = r#"{
        "status": "complete",
        "artifact_write_failures": [],
        "invalid_games": []
    }"#;
    assert_eq!(gate_evidence_message(clean), None);
    assert!(gate_evidence_message(&clean.replace("complete", "running")).is_some());
    assert!(
        gate_evidence_message(&clean.replace(
            "\"artifact_write_failures\": []",
            "\"artifact_write_failures\": [\"game0001.txt\"]"
        ))
        .is_some()
    );
    assert!(
        gate_evidence_message(&clean.replace(
            "\"invalid_games\": []",
            "\"invalid_games\": [\"game0001: EngineError\"]"
        ))
        .is_some()
    );
    assert!(gate_evidence_message("not json").is_some());
}

#[test]
fn standalone_gate_reconciles_summary_and_per_game_counts() {
    let summary = r#"{
        "games": 3,
        "engine1_wins": 1,
        "draws": 1,
        "engine2_wins": 1
    }"#;
    let records = vec![
        rec("game0001", "candidate_win"),
        rec("game0002", "draw"),
        rec("game0003", "baseline_win"),
    ];
    assert_eq!(gate_record_counts_message(summary, &records), None);

    let stale = summary.replace("\"games\": 3", "\"games\": 4");
    assert!(gate_record_counts_message(&stale, &records).is_some());
    let contradictory = summary.replace("\"engine1_wins\": 1", "\"engine1_wins\": 2");
    assert!(gate_record_counts_message(&contradictory, &records).is_some());
    let missing = summary.replace("\"draws\": 1,", "");
    assert!(gate_record_counts_message(&missing, &records).is_some());
}

fn hypotheses(elo0: f64, elo1: f64, alpha: f64, beta: f64) -> Sprt {
    Sprt {
        elo0,
        elo1,
        alpha,
        beta,
    }
}

#[test]
fn passes_when_ci_lower_bound_clears_pass_elo() {
    let mut records: Vec<_> = (0..46)
        .map(|i| rec(&format!("c{i}"), "candidate_win"))
        .collect();
    records.extend((0..14).map(|i| rec(&format!("b{i}"), "baseline_win")));
    let report = elo_gate(&records, 20.0, -10.0).unwrap();
    assert_eq!(report.verdict, Verdict::Pass);
    assert!(report.effect > 0.0);
}

#[test]
fn inconclusive_on_small_mixed_sample() {
    let records = vec![
        rec("a", "candidate_win"),
        rec("b", "baseline_win"),
        rec("c", "draw"),
    ];
    let report = elo_gate(&records, 20.0, -10.0).unwrap();
    assert_eq!(report.verdict, Verdict::Inconclusive);
}

#[test]
fn fails_when_candidate_loses_every_game() {
    let records: Vec<_> = (0..20)
        .map(|i| rec(&format!("b{i}"), "baseline_win"))
        .collect();
    let report = elo_gate(&records, 20.0, -10.0).unwrap();
    assert_eq!(report.verdict, Verdict::Fail);
}

#[test]
fn zero_decisive_games_is_inconclusive_not_error() {
    let records = vec![rec("a", "draw"), rec("b", "draw")];
    let report = elo_gate(&records, 20.0, -10.0).unwrap();
    assert_eq!(report.verdict, Verdict::Inconclusive);
}

#[test]
fn build_game_list_pairs_same_position_opposite_colors() {
    let positions = vec!["sfenA".to_string(), "sfenB".to_string()];
    let mut rng = Lcg(1);
    let list = build_game_list(&positions, Some(4), 0, &mut rng);
    assert_eq!(list.len(), 8);
    // First position's 4-game block: alternating colors, same sfen.
    for (i, (is_black, pos)) in list[0..4].iter().enumerate() {
        assert_eq!(pos, "sfenA");
        assert_eq!(*is_black, i % 2 == 0);
    }
    // Second position's block.
    for (i, (is_black, pos)) in list[4..8].iter().enumerate() {
        assert_eq!(pos, "sfenB");
        assert_eq!(*is_black, i % 2 == 0);
    }
}

#[test]
fn build_game_list_random_sample_mode_ignores_games_per_position() {
    let positions = vec!["sfenA".to_string()];
    let mut rng = Lcg(1);
    let list = build_game_list(&positions, None, 5, &mut rng);
    assert_eq!(list.len(), 5);
    assert!(list.iter().all(|(_, pos)| pos == "sfenA"));
}

#[test]
fn random_mode_exhausts_each_opening_color_before_reuse() {
    let positions = vec!["sfenA".to_string(), "sfenB".to_string()];
    let mut rng = Lcg(1);
    let list = build_game_list(&positions, None, 4, &mut rng);
    let conditions: HashSet<_> = list.into_iter().collect();
    assert_eq!(conditions.len(), 4);
    assert!(conditions.contains(&(true, "sfenA".to_string())));
    assert!(conditions.contains(&(false, "sfenA".to_string())));
    assert!(conditions.contains(&(true, "sfenB".to_string())));
    assert!(conditions.contains(&(false, "sfenB".to_string())));
}

#[test]
fn sprt_passes_on_strong_candidate_run() {
    // elo0=0/elo1=20 is a narrow gap (p0=0.5 vs p1≈0.529), so a pure
    // winning streak needs ~53 games to cross the upper LLR bound at
    // alpha=beta=0.05 (verified by hand against stats::sprt's formula);
    // 60 gives headroom without relying on a knife-edge count.
    let records: Vec<_> = (0..60)
        .map(|i| rec(&format!("c{i}"), "candidate_win"))
        .collect();
    let report = sprt_gate(
        &records,
        &hypotheses(0.0, 20.0, 0.05, 0.05),
        Model::Wald,
        false,
    )
    .unwrap();
    assert_eq!(report.verdict, Verdict::Pass);
}

#[test]
fn sprt_retains_first_boundary_crossing_after_reversion() {
    let mut records: Vec<_> = (0..60)
        .map(|i| rec(&format!("candidate-{i}"), "candidate_win"))
        .collect();
    records.extend((0..60).map(|i| rec(&format!("baseline-{i}"), "baseline_win")));

    let report = sprt_gate(
        &records,
        &hypotheses(0.0, 20.0, 0.05, 0.05),
        Model::Wald,
        false,
    )
    .unwrap();

    assert_eq!(report.verdict, Verdict::Pass);
    assert!(report.decision_llr >= report.upper);
    assert!(report.llr < report.upper);
    assert!(report.analyzed < report.available);
}

#[test]
fn sprt_fails_on_strong_baseline_run() {
    let records: Vec<_> = (0..60)
        .map(|i| rec(&format!("b{i}"), "baseline_win"))
        .collect();
    let report = sprt_gate(
        &records,
        &hypotheses(0.0, 20.0, 0.05, 0.05),
        Model::Wald,
        false,
    )
    .unwrap();
    assert_eq!(report.verdict, Verdict::Fail);
}

#[test]
fn sprt_inconclusive_on_small_mixed_sample() {
    let records = vec![rec("a", "candidate_win"), rec("b", "baseline_win")];
    let report = sprt_gate(
        &records,
        &hypotheses(0.0, 20.0, 0.05, 0.05),
        Model::Wald,
        false,
    )
    .unwrap();
    assert_eq!(report.verdict, Verdict::Inconclusive);
}

#[test]
fn sprt_rejects_invalid_hypothesis_bounds() {
    let records = vec![rec("a", "candidate_win")];
    // elo0 >= elo1 is nonsensical (H0 must be strictly below H1).
    assert!(
        sprt_gate(
            &records,
            &hypotheses(20.0, 0.0, 0.05, 0.05),
            Model::Wald,
            false
        )
        .is_err()
    );
}

#[test]
fn sprt_rejects_error_rates_with_collapsed_bounds() {
    let records = vec![rec("a", "candidate_win")];
    assert!(
        sprt_gate(
            &records,
            &hypotheses(0.0, 20.0, 0.5, 0.5),
            Model::Wald,
            false
        )
        .is_err()
    );
}

#[test]
fn pair_id_groups_two_consecutive_games_per_position_without_crossing_blocks() {
    // games_per_position=4: offsets 0,1 -> pair0; 2,3 -> pair1; block boundary at game 5.
    assert_eq!(pair_id(1, 4), "pos0_pair0");
    assert_eq!(pair_id(2, 4), "pos0_pair0");
    assert_eq!(pair_id(3, 4), "pos0_pair1");
    assert_eq!(pair_id(4, 4), "pos0_pair1");
    assert_eq!(pair_id(5, 4), "pos1_pair0");
}

#[test]
fn pair_id_odd_games_per_position_leaves_a_singleton() {
    // games_per_position=3: offsets 0,1 -> pair0 (paired); offset 2 -> pair1 (singleton,
    // never grouped with the next position's offset 0).
    assert_eq!(pair_id(1, 3), "pos0_pair0");
    assert_eq!(pair_id(2, 3), "pos0_pair0");
    assert_eq!(pair_id(3, 3), "pos0_pair1");
    assert_eq!(pair_id(4, 3), "pos1_pair0");
}

#[test]
fn sprt_trinomial_paired_absorbs_a_split_pair_as_a_draw() {
    // Same position, opposite colors, 1-1 split: paired mode nets this to a single
    // Draw observation instead of counting it as a decisive win and a decisive loss.
    let records = vec![
        rec("pos0_pair0", "candidate_win"),
        rec("pos0_pair0", "baseline_win"),
    ];
    let report = sprt_gate(
        &records,
        &hypotheses(0.0, 20.0, 0.05, 0.05),
        Model::Trinomial,
        true,
    )
    .unwrap();
    assert_eq!(
        (
            report.counts.wins,
            report.counts.draws,
            report.counts.losses
        ),
        (0, 1, 0)
    );
}

#[test]
fn complete_pair_validation_accepts_only_two_records_per_id() {
    let complete = vec![
        rec("pos0_pair0", "candidate_win"),
        rec("pos0_pair0", "baseline_win"),
        rec("pos1_pair0", "draw"),
        rec("pos1_pair0", "draw"),
    ];
    assert!(incomplete_pair_message(&complete).is_none());

    let singleton = vec![rec("pos0_pair0", "candidate_win")];
    let message = incomplete_pair_message(&singleton).unwrap();
    assert!(message.contains("pos0_pair0 (1 record(s), lines [0])"));

    let missing_id = vec![rec("", "candidate_win"), rec("", "baseline_win")];
    let message = incomplete_pair_message(&missing_id).unwrap();
    assert!(message.contains("without an id at line 0"));
}

#[test]
fn write_verdict_sidecar_derives_path_and_writes_content() {
    let path =
        std::env::temp_dir().join(format!("sekirei_test_sidecar_{}.json", std::process::id()));
    write_verdict_sidecar(path.to_str().unwrap(), "{\"method\":\"sprt\"}\n").unwrap();
    let sidecar = path.with_extension("verdict.json");
    let content = fs::read_to_string(&sidecar).expect("sidecar should exist");
    assert_eq!(content, "{\"method\":\"sprt\"}\n");
    fs::remove_file(&sidecar).ok();
}

#[test]
fn write_verdict_sidecar_reports_an_unwritable_destination() {
    let missing_parent = std::env::temp_dir()
        .join(format!("sekirei_missing_parent_{}", std::process::id()))
        .join("gate.json");
    assert!(
        write_verdict_sidecar(missing_parent.to_str().unwrap(), "{\"method\":\"sprt\"}\n").is_err()
    );
}

#[test]
fn main_time_then_byoyomi_accounting() {
    // Main time is used first, then the byoyomi, which does not carry over.
    assert_eq!(byoyomi_clock_after_move(1_000, 200, 300, 50), Some(700));
    assert_eq!(byoyomi_clock_after_move(1_000, 200, 1_250, 50), Some(0));
    assert_eq!(byoyomi_clock_after_move(1_000, 200, 1_251, 50), None);
    assert_eq!(byoyomi_clock_after_move(0, 200, 200, 50), Some(0));
    assert_eq!(
        response_timeout_budget("go btime 3000 wtime 5000 byoyomi 100"),
        response_timeout_budget("go byoyomi 5100")
    );
}
