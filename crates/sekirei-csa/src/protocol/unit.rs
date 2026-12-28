fn history_lines(lines: &[&str]) -> Vec<String> {
    lines.iter().map(|line| line.to_string()).collect()
}

#[test]
fn resumed_position_debits_both_fischer_clocks() {
    let lines = history_lines(&["PI", "+", "+7776FU,T12", "-3334FU,T7", "+2726FU,T30"]);
    let clock = |remaining_ms| HistoryClock {
        remaining_ms,
        increment_ms: Some(5_000),
        unit_ms: 1_000,
    };
    let (ours, theirs, moves) =
        clocks_after_position_history(&lines, Color::Black, clock(900_000), clock(900_000))
            .unwrap();
    assert_eq!(moves, 3);
    assert_eq!(ours, 900_000 + 5_000 - 12_000 + 5_000 - 30_000);
    assert_eq!(theirs, 900_000 + 5_000 - 7_000);
    let (as_white, opponent, _) =
        clocks_after_position_history(&lines, Color::White, clock(900_000), clock(900_000))
            .unwrap();
    assert_eq!((as_white, opponent), (theirs, ours));
}

#[test]
fn consumed_time_is_totalled_per_side_and_shown() {
    let lines = history_lines(&["PI", "+", "+7776FU,T12", "-3334FU,T7", "+2726FU,T30"]);
    assert_eq!(
        used_in_position_history(&lines, Color::Black, 1_000, 1_000),
        (42_000, 7_000)
    );
    assert_eq!(
        used_in_position_history(&lines, Color::White, 100, 1_000),
        (700, 42_000)
    );
    let clock = |left_ms, used_ms| SideClock { left_ms, used_ms };
    assert_eq!(
        clock_line(3, clock(568_000, 42_000), clock(598_000, 7_000)),
        "[csa] position ply 3 remaining black 568.000s white 598.000s | used black 42.000s white 7.000s\n"
    );
}

#[test]
fn resumed_position_respects_time_unit_and_untimed_moves() {
    let lines = history_lines(&["PI", "+", "+7776FU", "-3334FU,T15"]);
    let ours = HistoryClock {
        remaining_ms: 60_000,
        increment_ms: None,
        unit_ms: 1_000,
    };
    let opponent = HistoryClock {
        remaining_ms: 60_000,
        increment_ms: None,
        unit_ms: 100,
    };
    assert_eq!(
        clocks_after_position_history(&lines, Color::Black, ours, opponent),
        Some((60_000, 58_500, 2))
    );
}

#[test]
fn server_lines_are_printed_without_control_characters() {
    assert_eq!(super::printable("#WIN\u{1b}[2J\u{7}"), "#WIN?[2J?");
}

#[test]
fn resumed_position_rejects_malformed_time() {
    let clock = HistoryClock {
        remaining_ms: 1_000,
        increment_ms: None,
        unit_ms: 1_000,
    };
    for bad in ["+7776FU,X3", "+7776FU,T-1", "+7776FU,T"] {
        let lines = history_lines(&["PI", "+", bad]);
        assert_eq!(
            clocks_after_position_history(&lines, Color::Black, clock, clock),
            None,
            "{bad}"
        );
    }
    let lines = history_lines(&["PI", "+", "+7776FU,T5"]);
    assert_eq!(
        clocks_after_position_history(&lines, Color::Black, clock, clock),
        Some((0, 1_000, 1))
    );
}

use super::framing::{CsaLineReader, MAX_CSA_LINE_BYTES};
use super::time_control::{CsaTimeControl, CsaTimeControlSet, parse_decimal, parse_time_unit_ms};
use super::{
    AnalysisLog, BetweenGameReceiveWindow, Color, Config, CsaClient, EnteringKingRule,
    EvaluationMode, FischerTimePolicy, GameRecord, GameResult, HistoryClock, KachiAttribution,
    LinkProbeTiming, RecordMetadata, RootCandidateRecord, RuntimeStatusDetails, ServerDialect,
    ServerLine, SideClock, ThinkResult, TimePolicy, advance_tournament_ply, attribute_server_kachi,
    bare_server_move, classify_server_line, clock_after_echo, clock_line,
    clocks_after_position_history, csa_fischer_bank_reserve_budget_ms, csa_search_limits,
    csa_think_budget_ms, current_timestamp_ms, game_result_name, json_string,
    opponent_receive_deadline, our_moves_left, parse_game_end, parse_max_moves, parse_our_color,
    parse_time_from_echo, pv_to_csa, root_candidates_json, score_kind, should_declare,
    tournament_ply_limit, update_run_manifest_game, update_run_manifest_progress,
    used_in_position_history, write_reconnect_exhausted_progress, write_runtime_status_progress,
    write_runtime_status_snapshot,
};
use sekirei_core::board::Board;
use sekirei_core::color::Color as CoreColor;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::sfen::{PositionHistory, move_to_usi};
use std::collections::VecDeque;
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

// Coverage instrumentation makes the depth-one engine response noticeably
// slower than a normal test build. Keep a finite deadline so a broken
// protocol test still terminates, but do not mistake instrumentation
// overhead for a CSA timeout failure.
const FAKE_SERVER_READ_TIMEOUT: Duration = Duration::from_secs(30);

#[test]
fn entering_king_root_needs_rule_and_available_time() {
    let board = Board::from_sfen("K1RPBPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 b - 1").unwrap();
    let history = PositionHistory::initial(board.hash());
    assert!(should_declare(
        &board,
        &history,
        EnteringKingRule::CsaRule27,
        1,
        0
    ));
    assert!(should_declare(
        &board,
        &history,
        EnteringKingRule::CsaRule27,
        0,
        1
    ));
    assert!(!should_declare(
        &board,
        &history,
        EnteringKingRule::CsaRule27,
        0,
        0
    ));
    assert!(!should_declare(
        &board,
        &history,
        EnteringKingRule::NoEnteringKing,
        1,
        1
    ));
}

#[test]
fn server_kachi_attribution_distinguishes_in_turn_from_after_move() {
    let black = Board::from_sfen("K1RPBPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 b - 1").unwrap();
    let white = Board::from_sfen("9/9/9/9/4K4/9/1npnplpl1/1gpgpsps1/k1rpbppp1 w - 1").unwrap();
    assert_eq!(
        attribute_server_kachi(&black, Color::White, GameResult::Lose, false),
        KachiAttribution::InTurn(Color::Black)
    );
    assert_eq!(
        attribute_server_kachi(&white, Color::Black, GameResult::Lose, false),
        KachiAttribution::InTurn(Color::White)
    );
    assert_eq!(
        attribute_server_kachi(&black, Color::White, GameResult::Win, false),
        KachiAttribution::AfterOwnMove
    );
    assert_eq!(
        attribute_server_kachi(&black, Color::White, GameResult::Win, true),
        KachiAttribution::Unknown
    );
}

#[test]
fn custom_csa_position_record_preserves_base_sfen_before_moves() {
    let root = unique_test_directory("custom-position-record");
    fs::create_dir_all(&root).unwrap();
    let mut lines = Vec::new();
    for rank in 1..=9 {
        let mut row = format!("P{rank}");
        for file in (1..=9).rev() {
            row.push_str(match (file, rank) {
                (5, 1) => "-OU",
                (9, 9) => "+OU",
                _ => " * ",
            });
        }
        lines.push(row);
    }
    lines.push("+".to_owned());

    let mut record = GameRecord::open(&root, test_metadata(), None, false).unwrap();
    record.append_position(&lines);
    record.append("+9998OU");
    record.append("%TORYO");
    record.finish_with_result(GameResult::Win);
    assert!(record.healthy());
    let path = fs::read_dir(&root).unwrap().next().unwrap().unwrap().path();
    let text = fs::read_to_string(path).unwrap();
    let base = "'sekirei_initial_sfen: 4k4/9/9/9/9/9/9/9/K8 b - 1";
    assert!(text.contains(base), "missing base position: {text}");
    assert!(text.find(base) < text.find("P1"));
    assert!(text.find("P1") < text.find("+9998OU"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn entering_king_server_result_records_the_declaring_side_for_both_colors() {
    use sekirei_core::search::Searcher;
    use sekirei_core::square::Square;
    use sekirei_core::tt::Tt;

    for (declarer, initial_sfen, prior_move) in [
        (
            Color::Black,
            "K1RPBPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 w - 1",
            "-5556OU",
        ),
        (
            Color::White,
            "9/9/9/9/4K4/9/1npnplpl1/1gpgpsps1/k1rpbppp1 b - 1",
            "+5554OU",
        ),
    ] {
        let initial = Board::from_sfen(initial_sfen).unwrap();
        let mut position = Vec::new();
        for rank in 1..=9 {
            let mut row = format!("P{rank}");
            for file in (1..=9).rev() {
                let cell = initial.piece_at(Square::from_shogi(file, rank));
                match cell {
                    Some(piece) => {
                        row.push(if piece.color == Color::Black {
                            '+'
                        } else {
                            '-'
                        });
                        row.push_str(crate::moves::piece_to_csa(piece.kind));
                    }
                    None => row.push_str(" * "),
                }
            }
            position.push(row);
        }
        position.push(if initial.side_to_move == Color::Black {
            "+".to_owned()
        } else {
            "-".to_owned()
        });
        position.push(prior_move.to_owned());
        let (ready_board, _) =
            crate::moves::position_with_history_from_csa_position(&position).unwrap();
        assert_eq!(ready_board.side_to_move, declarer);
        assert!(
            sekirei_core::entering_king::check_declaration(
                &ready_board,
                EnteringKingRule::CsaRule27
            )
            .eligible()
        );

        for own_declaration in [true, false] {
            let our_color = if own_declaration {
                declarer
            } else {
                declarer.flip()
            };
            let game_id = format!("declaration-{declarer:?}-{own_declaration}");
            let root = unique_test_directory(&game_id);
            fs::create_dir_all(&root).unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (mut server, _) = listener.accept().unwrap();
            server
                .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
                .unwrap();
            let sign = if our_color == Color::Black { '+' } else { '-' };
            let header = format!(
                "Game_ID:{game_id}\nYour_Turn:{sign}\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\n{}\nEND Position\nSTART:{game_id}\n",
                position.join("\n")
            );
            server.write_all(header.as_bytes()).unwrap();
            server.flush().unwrap();
            let server_thread = thread::spawn(move || {
                let mut reader = BufReader::new(server.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with("AGREE:"), "{line:?}");
                if own_declaration {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    assert_eq!(line.trim(), "%KACHI");
                    server.write_all(b"%KACHI,T8\n#JISHOGI\n#WIN\n").unwrap();
                } else {
                    server.write_all(b"%KACHI,T8\n#JISHOGI\n#LOSE\n").unwrap();
                }
                server.flush().unwrap();
            });
            let mut client = CsaClient {
                reader: CsaLineReader::new(stream.try_clone().unwrap()),
                writer: stream,
                searcher: Searcher::new(Tt::new(1)),
                lazy: None,
                ponderer: None,
                config: Config {
                    entering_king_rule: EnteringKingRule::CsaRule27,
                    record_dir: root.clone(),
                    ..Config::default()
                },
                status_state: "connected",
                status_event: None,
                status_details: RuntimeStatusDetails::default(),
                awaiting_aborted_game_result: false,
                saw_game_reject: false,
            };
            assert_eq!(
                client.play_game().unwrap(),
                if own_declaration {
                    GameResult::Win
                } else {
                    GameResult::Lose
                }
            );
            server_thread.join().unwrap();
            let path = fs::read_dir(&root).unwrap().next().unwrap().unwrap().path();
            let record = fs::read_to_string(path).unwrap();
            let side = if declarer == Color::Black {
                "black"
            } else {
                "white"
            };
            assert!(record.contains(&format!("'sekirei_kachi_turn: {side}")));
            assert_eq!(
                record
                    .lines()
                    .filter(|line| line.starts_with("%KACHI"))
                    .count(),
                1
            );
            assert!(record.lines().any(|line| line == "%KACHI"));
            let terminal = if own_declaration { "#WIN" } else { "#LOSE" };
            assert!(record.find("#JISHOGI").unwrap() < record.find(terminal).unwrap());
            assert!(record.contains(&format!("'sekirei_initial_sfen: {initial_sfen}")));
            assert!(record.contains(prior_move));
            fs::remove_dir_all(root).unwrap();
        }
    }
}

enum ReadStep {
    Bytes(Vec<u8>),
    Error(io::ErrorKind),
    Eof,
}

struct ScriptedRead {
    steps: VecDeque<ReadStep>,
}

impl ScriptedRead {
    fn new(steps: impl IntoIterator<Item = ReadStep>) -> Self {
        Self {
            steps: steps.into_iter().collect(),
        }
    }
}

impl Read for ScriptedRead {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        match self.steps.pop_front().unwrap_or(ReadStep::Eof) {
            ReadStep::Bytes(mut bytes) => {
                let copied = bytes.len().min(output.len());
                output[..copied].copy_from_slice(&bytes[..copied]);
                if copied < bytes.len() {
                    bytes.drain(..copied);
                    self.steps.push_front(ReadStep::Bytes(bytes));
                }
                Ok(copied)
            }
            ReadStep::Error(kind) => Err(io::Error::new(kind, "scripted read error")),
            ReadStep::Eof => Ok(0),
        }
    }
}

#[test]
fn csa_line_reader_retains_split_utf8_across_timeout() {
    let text = "対局開始\n".as_bytes();
    let reader = ScriptedRead::new([
        ReadStep::Bytes(text[..1].to_vec()),
        ReadStep::Error(io::ErrorKind::TimedOut),
        ReadStep::Bytes(text[1..].to_vec()),
    ]);
    let mut reader = CsaLineReader::new(reader);

    assert_eq!(reader.read_line().unwrap().as_deref(), Some("対局開始"));
    assert_eq!(reader.read_line().unwrap(), None);
}

#[test]
fn csa_line_reader_drains_oversized_line_before_next_command() {
    let mut input = vec![b'x'; MAX_CSA_LINE_BYTES + 1];
    input.extend_from_slice(b"\n#WIN\n");
    let mut reader = CsaLineReader::new(Cursor::new(input));

    let error = reader.read_line().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert_eq!(reader.read_line().unwrap().as_deref(), Some("#WIN"));
}

#[test]
fn csa_line_reader_rejects_invalid_utf8_at_line_boundary() {
    let mut reader = CsaLineReader::new(Cursor::new(b"\xff\n#DRAW\n".to_vec()));

    let error = reader.read_line().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert_eq!(reader.read_line().unwrap().as_deref(), Some("#DRAW"));
}

#[test]
fn csa_line_reader_rejects_eof_in_partial_line() {
    let mut reader = CsaLineReader::new(Cursor::new(b"START:game".to_vec()));

    let error = reader.read_line().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn jishogi_is_recorded_as_draw() {
    assert!(matches!(parse_game_end("#JISHOGI"), GameResult::Draw));
}

#[test]
fn denryu_asymmetric_fischer_clock_fixture_is_exact() {
    for (turn, total_seconds, expected_color) in
        [("+", 180, Color::Black), ("-", 600, Color::White)]
    {
        let mut control = CsaTimeControl::default();
        control.apply("Increment:2").unwrap();
        control.apply("Time_Unit:1sec").unwrap();
        control
            .apply(&format!("Total_Time:{total_seconds}"))
            .unwrap();
        let parsed = control.finish().unwrap();

        assert_eq!(parse_our_color(turn).unwrap(), expected_color);
        assert_eq!(parsed.total_time_ms, Some(total_seconds * 1_000));
        assert_eq!(parsed.increment_ms, Some(2_000));
        assert_eq!(parsed.byoyomi_ms, None);
    }
}

#[test]
fn csa_asymmetric_time_sections_select_our_clock_and_echo_unit() {
    let lines = [
        "BEGIN Time+",
        "Time_Unit:100msec",
        "Total_Time:1800",
        "Increment:20",
        "END Time+",
        "BEGIN Time-",
        "Time_Unit:1sec",
        "Total_Time:600",
        "Increment:2",
        "END Time-",
    ];
    for (color, expected) in [(Color::Black, 180_000), (Color::White, 600_000)] {
        let mut sections = CsaTimeControlSet::default();
        for line in lines {
            sections.apply(line).unwrap();
        }
        let selected = sections.finish(color).unwrap();
        assert_eq!(selected.total_time_ms, Some(expected));
        assert_eq!(selected.increment_ms, Some(2_000));
        assert_eq!(
            selected.unit_ms,
            if color == Color::Black { 100 } else { 1_000 }
        );
    }

    let mut incomplete = CsaTimeControlSet::default();
    incomplete.apply("BEGIN Time+").unwrap();
    incomplete.apply("END Time+").unwrap();
    assert!(incomplete.finish(Color::Black).is_err());

    let mut sections = CsaTimeControlSet::default();
    for line in lines {
        sections.apply(line).unwrap();
    }
    let opponent = sections.finish(Color::White).unwrap();
    assert_eq!(
        opponent_receive_deadline(
            opponent.total_time_ms.unwrap(),
            opponent.increment_ms.unwrap()
        ),
        Duration::from_secs(22 * 60 + 4)
    );
}

#[test]
fn fischer_clock_spends_this_turns_increment_before_clamping() {
    assert_eq!(
        clock_after_echo(500, Some(1_000), 14, 100),
        Some((100, 1_400))
    );
    assert_eq!(
        clock_after_echo(500, Some(1_000), 15, 100),
        Some((0, 1_500))
    );
    assert_eq!(clock_after_echo(500, None, 14, 100), Some((0, 1_400)));
    assert_eq!(clock_after_echo(500, Some(1_000), u64::MAX, 1_000), None);
    assert_eq!(csa_think_budget_ms(500, 1_000, true), 800);
    assert_eq!(csa_think_budget_ms(0, 100, true), 80);
    assert_eq!(csa_think_budget_ms(0, 0, true), 0);
}

#[test]
fn max_moves_parsing_and_remaining_move_estimate() {
    assert_eq!(parse_max_moves("320"), Some(Some(320)));
    assert_eq!(parse_max_moves("0"), Some(None));
    for bad in ["", "-1", "1e3", "abc", "99999999999999999999999"] {
        assert_eq!(parse_max_moves(bad), None, "{bad}");
    }
    assert_eq!(our_moves_left(None, 300), None);
    assert_eq!(our_moves_left(Some(320), 0), None);
    assert_eq!(our_moves_left(Some(320), 270), Some(25));
    assert_eq!(our_moves_left(Some(320), 319), Some(1));
    assert_eq!(our_moves_left(Some(320), 400), Some(1));
}

#[test]
fn standard_policy_spends_more_when_max_moves_is_near() {
    let far = csa_search_limits(
        TimePolicy::Standard,
        FischerTimePolicy::Legacy,
        200,
        300_000,
        5_000,
        true,
        None,
    );
    let near = csa_search_limits(
        TimePolicy::Standard,
        FischerTimePolicy::Legacy,
        200,
        300_000,
        5_000,
        true,
        Some(5),
    );
    assert!(far.1.is_some() && near.1.is_some());
    assert!(near.0 > far.0, "near={:?} far={:?}", near.0, far.0);
    assert!(near.0 < Duration::from_millis(305_000));
    let legacy = csa_search_limits(
        TimePolicy::Legacy,
        FischerTimePolicy::Legacy,
        200,
        900_000,
        5_000,
        true,
        Some(5),
    );
    assert_eq!(legacy, (Duration::from_millis(19_000), None));
}

#[test]
fn optional_fischer_budget_preserves_bank_and_transport_reserve() {
    assert_eq!(csa_think_budget_ms(300_000, 10_000, true), 18_000);
    for (bank, expected) in [
        (300_000, 20_000),
        (170_000, 13_500),
        (60_000, 8_000),
        (0, 8_000),
    ] {
        assert_eq!(csa_fischer_bank_reserve_budget_ms(bank, 10_000), expected);
    }
    let mut bank: u64 = 300_000;
    for _ in 0..200 {
        let budget = csa_fischer_bank_reserve_budget_ms(bank, 10_000);
        let surplus = bank.saturating_sub(60_000) / 20;
        assert!(budget <= 8_000 + surplus);
        assert!(budget.saturating_add(2_000) <= bank.saturating_add(10_000));
        bank = bank
            .saturating_add(10_000)
            .saturating_sub(budget.saturating_add(2_000));
        assert!(bank >= 60_000);
    }
    assert_eq!(csa_fischer_bank_reserve_budget_ms(0, 0), 0);
}

#[test]
fn time_control_honours_units_and_rejects_ambiguous_fields() {
    let mut milliseconds = CsaTimeControl::default();
    milliseconds.apply("Time_Unit:100msec").unwrap();
    milliseconds.apply("Total_Time:7").unwrap();
    assert_eq!(milliseconds.finish().unwrap().total_time_ms, Some(700));

    let mut duplicate = CsaTimeControl::default();
    duplicate.apply("Increment:2").unwrap();
    assert_eq!(
        duplicate.apply("Increment:3").unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );

    let mut invalid = CsaTimeControl::default();
    assert_eq!(
        invalid.apply("Total_Time:not-a-number").unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn time_control_and_manifest_fail_closed_on_every_ambiguous_boundary() {
    for (unit, expected) in [("2sec", 2_000), ("3min", 180_000), ("4msec", 4)] {
        assert_eq!(parse_time_unit_ms(unit).unwrap(), expected);
    }
    for unit in ["", "1hour", "0sec", "18446744073709551615min"] {
        assert_eq!(
            parse_time_unit_ms(unit).unwrap_err().kind(),
            io::ErrorKind::InvalidData,
            "{unit}"
        );
    }
    for value in ["", "-1", " 1", "18446744073709551616"] {
        assert_eq!(
            parse_decimal(value).unwrap_err().kind(),
            io::ErrorKind::InvalidData,
            "{value}"
        );
    }
    let mut duplicate_unit = CsaTimeControl::default();
    duplicate_unit.apply("Time_Unit:1sec").unwrap();
    assert_eq!(
        duplicate_unit.apply("Time_Unit:1sec").unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    let mut overflow = CsaTimeControl::default();
    overflow.apply("Time_Unit:1min").unwrap();
    overflow.apply("Total_Time:18446744073709551615").unwrap();
    assert_eq!(
        overflow.finish().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    let mut unrelated = CsaTimeControl::default();
    assert!(!unrelated.apply("Name+:player").unwrap());
    assert_eq!(
        parse_our_color("black").unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );

    let root = unique_test_directory("manifest-errors");
    fs::create_dir_all(&root).unwrap();
    let manifest = root.join("run.json");
    fs::write(&manifest, "[]").unwrap();
    assert_eq!(
        update_run_manifest_progress(&manifest, Some(1), 0, None)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    fs::write(&manifest, r#"{"games":{}}"#).unwrap();
    let position = vec!["PI".to_string(), "+".to_string()];
    assert_eq!(
        update_run_manifest_game(
            &manifest,
            super::RunManifestGame {
                game_id: "broken",
                color: Color::Black,
                black_player: None,
                white_player: None,
                total_time_ms: None,
                byoyomi_ms: None,
                increment_ms: None,
                effective_main_time_ms: 0,
                effective_period_ms: 0,
                initial_position: &position,
                initial_sfen: sekirei_core::sfen::STARTPOS_SFEN,
            },
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidData
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn direct_think_paths_cover_ordinary_and_no_legal_move_resignation() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client_stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server_stream, _) = listener.accept().unwrap();
    server_stream
        .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(client_stream.try_clone().unwrap()),
        writer: client_stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            max_depth: 1,
            resign_score: sekirei_core::search::MATE_SCORE,
            root_candidates: vec!["not-a-move".into()],
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: super::RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };

    let mut start = Board::startpos();
    let mut start_history = PositionHistory::initial(start.hash());
    let ordinary = client
        .think_and_send(
            &mut start,
            &mut start_history,
            Color::Black,
            60_000,
            0,
            false,
            None,
            None,
        )
        .unwrap();
    assert_eq!(ordinary.decision, "ordinary_cp_resign");
    assert!(ordinary.root_candidates.as_ref().is_some_and(Vec::is_empty));

    client.config.resign_score = -sekirei_core::search::MATE_SCORE;
    let mut mated = Board::from_sfen("k8/1R7/1K7/9/9/9/9/9/9 w - 1").unwrap();
    let mut mated_history = PositionHistory::initial(mated.hash());
    let terminal = client
        .think_and_send(
            &mut mated,
            &mut mated_history,
            Color::White,
            0,
            0,
            false,
            None,
            None,
        )
        .unwrap();
    assert_eq!(terminal.decision, "no_legal_move_resign");
    assert_eq!(terminal.abort_reason, "no_legal_move");

    drop(client);
    let mut received = String::new();
    BufReader::new(server_stream)
        .read_to_string(&mut received)
        .unwrap();
    assert_eq!(received.lines().filter(|line| *line == "%TORYO").count(), 2);
}

#[test]
fn several_workers_search_the_game_move_in_parallel() {
    use sekirei_core::tt::Tt;

    let tt = Tt::new(1);
    assert!(super::lazy_searcher(&tt, 1, 1).is_none());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client_stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server_stream, _) = listener.accept().unwrap();
    server_stream
        .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(client_stream.try_clone().unwrap()),
        writer: client_stream,
        searcher: sekirei_core::search::Searcher::new(tt.clone()),
        lazy: super::lazy_searcher(&tt, 2, 1).map(std::sync::Arc::new),
        ponderer: None,
        config: Config {
            max_depth: 2,
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: super::RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    assert!(client.lazy.is_some());

    let mut board = Board::startpos();
    let mut history = PositionHistory::initial(board.hash());
    let result = client
        .think_and_send(
            &mut board,
            &mut history,
            Color::Black,
            60_000,
            0,
            false,
            None,
            None,
        )
        .unwrap();
    assert!(result.move_made.is_some());
    assert_eq!(result.depth, 2);
    assert!(result.nodes > 0);

    // The next turn must search again: a finished group leaves its stop flag set.
    let info = client.search_move(
        &mut board,
        sekirei_core::search::SearchConfig {
            max_depth: 3,
            time_limit: None,
            node_limit: None,
            soft_limit: None,
            multi_pv: 1,
        },
        &history,
    );
    assert!(info.depth >= 1, "second search did not run");
    assert_ne!(info.abort_reason, "external_stop");

    drop(client);
    let mut received = String::new();
    BufReader::new(server_stream)
        .read_to_string(&mut received)
        .unwrap();
    assert!(received.lines().any(|line| line.starts_with('+')));
}

#[test]
fn direct_think_move_updates_game_history_once() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client_stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server_stream, _) = listener.accept().unwrap();
    server_stream
        .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(client_stream.try_clone().unwrap()),
        writer: client_stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            max_depth: 1,
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    let mut board = Board::startpos();
    let mut history = PositionHistory::initial(board.hash());
    let result = client
        .think_and_send(
            &mut board,
            &mut history,
            Color::Black,
            60_000,
            0,
            false,
            None,
            None,
        )
        .unwrap();
    assert!(result.move_made.is_some());
    assert_eq!(history.entries().len(), 2);
    assert_eq!(history.entries().last().unwrap().hash, board.hash());
    assert_eq!(history.entries().last().unwrap().mover, Some(Color::Black));

    drop(client);
    let mut received = String::new();
    BufReader::new(server_stream)
        .read_to_string(&mut received)
        .unwrap();
    assert_eq!(received.lines().count(), 1);
    assert_eq!(received.trim(), result.csa_move.as_deref().unwrap());
}

#[test]
fn direct_client_helpers_cover_limits_login_and_transport_errors() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let root = unique_test_directory("direct-client-helpers");
    fs::create_dir_all(&root).unwrap();
    let manifest = root.join("run.json");
    fs::write(&manifest, "{}").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_millis(10)))
        .unwrap();
    let (mut server, _) = listener.accept().unwrap();
    server
        .set_read_timeout(Some(Duration::from_secs(1)))
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(stream.try_clone().unwrap()),
        writer: stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            user: "test".into(),
            password: "secret".into(),
            max_games: Some(0),
            run_manifest: Some(manifest.clone()),
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    let mut completed = 0;
    client.run(&mut completed).unwrap();
    assert_eq!(client.status_state, "stopped");
    client.config.keep_alive = true;
    client.config.max_games = Some(3);
    assert!(client.can_reconnect_after_run_error(&io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "boundary eof"
    )));
    client.status_details.active_game_id = Some("active".into());
    assert!(!client.can_reconnect_after_run_error(&io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "in-game eof"
    )));
    client.status_details.active_game_id = None;
    assert!(!client.can_reconnect_after_run_error(&io::Error::new(
        io::ErrorKind::InvalidData,
        "protocol error"
    )));
    client.mark_reconnect_pending(2);
    assert_eq!(client.status_state, "reconnecting");
    assert_eq!(client.status_details.completed_attempts, 2);
    assert_eq!(client.status_details.terminal_stop_reason, None);
    client.mark_reconnect_exhausted(2).unwrap();
    assert!(client.has_terminal_client_error());
    assert_eq!(
        client.status_details.terminal_stop_reason.as_deref(),
        Some("post_game_reconnect_exhausted")
    );
    client.mark_run_error(3);
    assert_eq!(
        client.status_details.terminal_stop_reason.as_deref(),
        Some("post_game_reconnect_exhausted")
    );
    client.send_login().unwrap();
    let mut login = String::new();
    BufReader::new(server.try_clone().unwrap())
        .read_line(&mut login)
        .unwrap();
    assert_eq!(login, "LOGIN test secret\n");
    server.write_all(b"#WIN\n").unwrap();
    assert_eq!(
        client.recv_expect("LOGIN:").unwrap_err().kind(),
        io::ErrorKind::Other
    );
    server.write_all(b"LOGIN: test NG\n").unwrap();
    assert_eq!(
        client.login().unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );
    assert!(matches!(
        client.recv().unwrap_err().kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    ));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn between_game_receive_timeout_preserves_kind_errno_and_progress() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let root = unique_test_directory("between-game-receive-timeout");
    fs::create_dir_all(&root).unwrap();
    let cases = [
        (
            "would-block",
            "waiting_for_game",
            io::Error::from_raw_os_error(if cfg!(target_os = "macos") { 35 } else { 11 }),
            "WouldBlock",
            true,
        ),
        (
            "timed-out",
            "waiting_for_game",
            io::Error::new(io::ErrorKind::TimedOut, "scripted timeout"),
            "TimedOut",
            true,
        ),
        (
            "active-game",
            "in_game",
            io::Error::new(io::ErrorKind::WouldBlock, "scripted active receive"),
            "WouldBlock",
            false,
        ),
    ];
    for (name, state, read_error, expected_kind, between_games) in cases {
        let expected_os_error = read_error.raw_os_error();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_server, _) = listener.accept().unwrap();
        let status_file = root.join(format!("{name}.json"));
        let mut client = CsaClient {
            reader: CsaLineReader::new(stream.try_clone().unwrap()),
            writer: stream,
            searcher: Searcher::new(Tt::new(1)),
            lazy: None,
            ponderer: None,
            config: Config {
                keep_alive: true,
                max_games: Some(10),
                status_file: Some(status_file.clone()),
                ..Config::default()
            },
            status_state: state,
            status_event: None,
            status_details: RuntimeStatusDetails {
                active_game_id: (state == "in_game").then(|| "active-game".into()),
                last_server_received_ms: Some(current_timestamp_ms().saturating_sub(2_400)),
                completed_attempts: 3,
                ..RuntimeStatusDetails::default()
            },
            awaiting_aborted_game_result: false,
            saw_game_reject: false,
        };
        let error = client.process_received(Err(read_error)).unwrap_err();
        assert_eq!(format!("{:?}", error.kind()), expected_kind);
        assert!(!client.can_reconnect_after_run_error(&error));
        client.mark_run_error(3);
        let status: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
        assert_eq!(status["state"], "client_error");
        assert_eq!(status["completed_attempts"], 3);
        assert_eq!(status["max_games"], 10);
        if between_games {
            assert_eq!(status["event"], "between_game_receive_timeout");
            assert_eq!(
                status["terminal_stop_reason"],
                "between_game_receive_timeout"
            );
            assert_eq!(status["active_game_id"], serde_json::Value::Null);
            assert_eq!(status["between_game_receive_error_kind"], expected_kind);
            assert_eq!(
                status["between_game_receive_os_error"].as_i64(),
                expected_os_error.map(i64::from)
            );
            assert!(status["between_game_receive_idle_ms"].as_u64().unwrap() >= 2_400);
            assert_eq!(status["between_game_receive_partial_line_bytes"], 0);
        } else {
            assert_eq!(status["event"], "run_error");
            assert_eq!(status["terminal_stop_reason"], "run_error");
            assert_eq!(status["active_game_id"], "active-game");
            assert_eq!(
                status["between_game_receive_error_kind"],
                serde_json::Value::Null
            );
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn silent_socket_between_games_reports_timeout_without_reconnect() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let root = unique_test_directory("silent-between-game-socket");
    fs::create_dir_all(&root).unwrap();
    let status_file = root.join("status.json");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_millis(20)))
        .unwrap();
    let (_silent_server, _) = listener.accept().unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(stream.try_clone().unwrap()),
        writer: stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            keep_alive: true,
            max_games: Some(10),
            status_file: Some(status_file.clone()),
            ..Config::default()
        },
        status_state: "waiting_for_game",
        status_event: None,
        status_details: RuntimeStatusDetails {
            last_server_received_ms: Some(current_timestamp_ms()),
            completed_attempts: 3,
            ..RuntimeStatusDetails::default()
        },
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    let window = BetweenGameReceiveWindow::new(Duration::from_millis(100));
    let error = client
        .recv_between_games(&window, Duration::from_millis(20))
        .unwrap_err();
    assert!(matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    ));
    assert!(!client.can_reconnect_after_run_error(&error));
    client.mark_run_error(3);
    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(
        status["terminal_stop_reason"],
        "between_game_receive_timeout"
    );
    assert_eq!(status["completed_attempts"], 3);
    assert_eq!(status["active_game_id"], serde_json::Value::Null);
    assert_eq!(
        status["between_game_receive_os_error"].as_i64(),
        error.raw_os_error().map(i64::from)
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn waiting_heartbeat_and_partial_line_keep_an_absolute_deadline() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let root = unique_test_directory("waiting-heartbeat-partial-line");
    fs::create_dir_all(&root).unwrap();
    let status_file = root.join("status.json");
    let status_journal = root.join("status.jsonl");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    server
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(stream.try_clone().unwrap()),
        writer: stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            keep_alive: true,
            max_games: Some(10),
            status_file: Some(status_file.clone()),
            status_journal: Some(status_journal.clone()),
            ..Config::default()
        },
        status_state: "waiting_for_game",
        status_event: None,
        status_details: RuntimeStatusDetails {
            last_server_received_ms: Some(current_timestamp_ms()),
            completed_attempts: 3,
            ..RuntimeStatusDetails::default()
        },
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    client.request_game().unwrap();
    let mut request = String::new();
    BufReader::new(server.try_clone().unwrap())
        .read_line(&mut request)
        .unwrap();
    assert_eq!(request, "%%GAME floodgate-300-10F *\n");
    server.write_all(b"G").unwrap();
    let sender = thread::spawn(move || {
        for _ in 0..15 {
            thread::sleep(Duration::from_millis(40));
            if server.write_all(b"a").is_err() {
                break;
            }
        }
    });
    let window = BetweenGameReceiveWindow::new(Duration::from_millis(500));
    let error = client
        .recv_between_games(&window, Duration::from_millis(50))
        .unwrap_err();
    assert!(matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    ));
    assert!(window.started.elapsed() < Duration::from_secs(2));
    assert!(!client.can_reconnect_after_run_error(&error));
    client.mark_run_error(3);
    sender.join().unwrap();
    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(status["state"], "client_error");
    assert_eq!(
        status["terminal_stop_reason"],
        "between_game_receive_timeout"
    );
    assert_eq!(status["completed_attempts"], 3);
    assert!(status["last_game_request_sent_ms"].as_u64().is_some());
    assert!(status["between_game_receive_poll_count"].as_u64().unwrap() >= 1);
    assert!(
        status["between_game_receive_partial_line_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    let events: Vec<serde_json::Value> = fs::read_to_string(status_journal)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(
        events
            .iter()
            .any(|event| event["event"] == "game_request_sent")
    );
    assert!(
        events
            .iter()
            .any(|event| event["event"] == "between_game_idle")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn malformed_summary_fields_fail_closed_before_game_start() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let cases = [
        "Game_ID:a\nGame_ID:b\n",
        "Game_ID:a\nYour_Turn:x\n",
        "Game_ID:a\nYour_Turn:+\nYour_Turn:-\n",
        "END Game_Summary\n",
        "Game_ID:a\nYour_Turn:+\nEND Game_Summary\nEND Game_Summary\n",
        "Game_ID:a\nYour_Turn:+\nEND Game_Summary\nTotal_Time:1\n",
        "Game_ID:a\nYour_Turn:+\nTime_Unit:1sec\nTime_Unit:1msec\nEND Game_Summary\n",
        "Game_ID:a\nYour_Turn:+\nMax_Moves:x\nEND Game_Summary\n",
        "Game_ID:a\nYour_Turn:+\nMax_Moves:256\nMax_Moves:320\nEND Game_Summary\n",
        "Game_ID:a\nYour_Turn:+\nEND Game_Summary\nSTART:b\n",
    ];
    for payload in cases {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        server.write_all(payload.as_bytes()).unwrap();
        let mut client = CsaClient {
            reader: CsaLineReader::new(stream.try_clone().unwrap()),
            writer: stream,
            searcher: Searcher::new(Tt::new(1)),
            lazy: None,
            ponderer: None,
            config: Config::default(),
            status_state: "connected",
            status_event: None,
            status_details: RuntimeStatusDetails::default(),
            awaiting_aborted_game_result: false,
            saw_game_reject: false,
        };
        assert_eq!(client.play_game().unwrap(), GameResult::Aborted);
        assert_eq!(
            client.status_details.terminal_stop_reason.as_deref(),
            Some("invalid_game_summary")
        );
    }
}

#[test]
fn legacy_time_policy_uses_the_fischer_bank_reserve_budget() {
    use super::{FischerTimePolicy, TimePolicy};

    assert_eq!(TimePolicy::Legacy.as_str(), "legacy");
    let (hard, soft) = csa_search_limits(
        TimePolicy::Legacy,
        FischerTimePolicy::BankReserve,
        0,
        600_000,
        10_000,
        true,
        None,
    );
    let budget_ms = csa_fischer_bank_reserve_budget_ms(600_000, 10_000);
    assert_eq!(hard, std::time::Duration::from_millis(budget_ms));
    assert_eq!(soft, None);
    assert_eq!(FischerTimePolicy::BankReserve.as_str(), "bank-reserve");
}

#[test]
fn unusable_game_summaries_abort_the_game() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    for (body, expected) in [
        // An unterminated Time section, for each side.
        ("BEGIN Time+\nEND Game_Summary\n", "invalid_game_summary"),
        ("BEGIN Time-\nEND Game_Summary\n", "invalid_game_summary"),
        // A consumed time that is not a number.
        (
            "END Game_Summary\nBEGIN Position\nPI\n+\n+7776FU,Tx\nEND Position\nSTART:a\n",
            "invalid_initial_position",
        ),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        write!(server, "Game_ID:a\nYour_Turn:+\n{body}").unwrap();
        let mut client = CsaClient {
            reader: CsaLineReader::new(stream.try_clone().unwrap()),
            writer: stream,
            searcher: Searcher::new(Tt::new(1)),
            lazy: None,
            ponderer: None,
            config: Config::default(),
            status_state: "connected",
            status_event: None,
            status_details: RuntimeStatusDetails::default(),
            awaiting_aborted_game_result: false,
            saw_game_reject: false,
        };
        assert_eq!(client.play_game().unwrap(), GameResult::Aborted, "{body}");
        let reason = client
            .status_details
            .terminal_stop_reason
            .clone()
            .or(client.status_event.clone());
        assert_eq!(reason.as_deref(), Some(expected), "{body}");
    }
}

#[test]
fn oversized_position_block_aborts_the_game() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    let lines = "'\n".repeat(super::MAX_POSITION_LINES + 1);
    write!(server, "Game_ID:a\nYour_Turn:+\nBEGIN Position\n{lines}").unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(stream.try_clone().unwrap()),
        writer: stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config::default(),
        status_state: "connected",
        status_event: None,
        status_details: RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    assert_eq!(client.play_game().unwrap(), GameResult::Aborted);
    assert_eq!(
        client.status_details.terminal_stop_reason.as_deref(),
        Some("invalid_game_summary")
    );
}

#[test]
fn accepted_summary_rejects_invalid_position_and_manifest_destination() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let root = unique_test_directory("accepted-summary-errors");
    fs::create_dir_all(&root).unwrap();
    for (position, manifest, expected) in [
        ("P1bad", None, "invalid_initial_position"),
        ("PI", Some(root.clone()), "run_manifest_game_update_failed"),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        write!(server, "Game_ID:a\nYour_Turn:+\nEND Game_Summary\nBEGIN Position\n{position}\nEND Position\nSTART:a\n").unwrap();
        let mut client = CsaClient {
            reader: CsaLineReader::new(stream.try_clone().unwrap()),
            writer: stream,
            searcher: Searcher::new(Tt::new(1)),
            lazy: None,
            ponderer: None,
            config: Config {
                record_dir: root.join("records"),
                run_manifest: manifest,
                ..Config::default()
            },
            status_state: "connected",
            status_event: None,
            status_details: RuntimeStatusDetails::default(),
            awaiting_aborted_game_result: false,
            saw_game_reject: false,
        };
        assert_eq!(client.play_game().unwrap(), GameResult::Aborted);
        assert_eq!(client.status_event.as_deref(), Some(expected));
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn accepted_game_waits_for_server_adjudication_markers() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    for (suffix, tail, expected, marker) in [
        ("event", "%CHUDAN\n#DRAW\n", GameResult::Draw, "%CHUDAN"),
        ("impasse", "#JISHOGI\n#DRAW\n", GameResult::Draw, "#JISHOGI"),
        (
            "illegal",
            "+7775FU\n#ILLEGAL_MOVE\n#WIN\n",
            GameResult::Win,
            "#ILLEGAL_MOVE",
        ),
        (
            "repetition",
            "#SENNICHITE\n#DRAW\n",
            GameResult::Draw,
            "#SENNICHITE",
        ),
        (
            "perpetual",
            "#OUTE_SENNICHITE\n#LOSE\n",
            GameResult::Lose,
            "#OUTE_SENNICHITE",
        ),
    ] {
        let root = unique_test_directory(&format!("accepted-game-{suffix}"));
        fs::create_dir_all(&root).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        write!(
            server,
            "Game_ID:{suffix}\nYour_Turn:-\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:{suffix}\n{tail}"
        )
        .unwrap();
        let mut client = CsaClient {
            reader: CsaLineReader::new(stream.try_clone().unwrap()),
            writer: stream,
            searcher: Searcher::new(Tt::new(1)),
            lazy: None,
            ponderer: None,
            config: Config {
                record_dir: root.clone(),
                ..Config::default()
            },
            status_state: "connected",
            status_event: None,
            status_details: RuntimeStatusDetails::default(),
            awaiting_aborted_game_result: false,
            saw_game_reject: false,
        };
        assert_eq!(client.play_game().unwrap(), expected);
        assert_ne!(client.status_event.as_deref(), Some("protocol_error"));
        let record = fs::read_dir(&root).unwrap().next().unwrap().unwrap().path();
        let text = fs::read_to_string(record).unwrap();
        assert!(text.contains(marker));
        assert!(text.contains(match expected {
            GameResult::Win => "#WIN",
            GameResult::Lose => "#LOSE",
            GameResult::Draw => "#DRAW",
            GameResult::Aborted => "#CHUDAN",
        }));
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn overflowing_time_echo_aborts_the_game_fail_closed() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let root = unique_test_directory("overflowing-time-echo");
    fs::create_dir_all(&root).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    server
        .write_all(
            b"Game_ID:overflow\nYour_Turn:+\nTotal_Time:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:overflow\nT18446744073709551615\n",
        )
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(stream.try_clone().unwrap()),
        writer: stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            max_depth: 1,
            resign_score: -sekirei_core::search::MATE_SCORE,
            record_dir: root.clone(),
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    assert_eq!(client.play_game().unwrap(), GameResult::Aborted);
    assert_eq!(
        client.status_details.terminal_stop_reason.as_deref(),
        Some("invalid_time_echo")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn own_move_drain_accepts_resign_event_and_fischer_time_before_result() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let root = unique_test_directory("own-move-drain");
    fs::create_dir_all(&root).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    server
        .write_all(
            b"Game_ID:drain\nYour_Turn:+\nTotal_Time:2\nIncrement:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:drain\n",
        )
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(stream.try_clone().unwrap()),
        writer: stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            max_depth: 1,
            resign_score: -sekirei_core::search::MATE_SCORE,
            record_dir: root.clone(),
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };

    let server_thread = thread::spawn(move || {
        let mut reader = BufReader::new(server.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "AGREE:drain\n");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('+'), "expected a CSA move, got {line:?}");
        server.write_all(b"#RESIGN\n%CHUDAN\nT1\n#DRAW\n").unwrap();
        server.flush().unwrap();
    });

    assert_eq!(client.play_game().unwrap(), GameResult::Draw);
    server_thread.join().unwrap();
    let record =
        fs::read_to_string(fs::read_dir(&root).unwrap().next().unwrap().unwrap().path()).unwrap();
    assert!(record.contains("#RESIGN"));
    assert!(record.contains("%CHUDAN"));
    assert!(record.contains("#DRAW"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn own_move_reason_marker_precedes_final_result_without_time_echo() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let root = unique_test_directory("own-move-repetition-marker");
    fs::create_dir_all(&root).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    server
        .write_all(
            b"Game_ID:repetition\nYour_Turn:+\nTotal_Time:180\nIncrement:2\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:repetition\n",
        )
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(stream.try_clone().unwrap()),
        writer: stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            max_depth: 1,
            resign_score: -sekirei_core::search::MATE_SCORE,
            record_dir: root.clone(),
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    let server_thread = thread::spawn(move || {
        let mut reader = BufReader::new(server.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "AGREE:repetition");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('+'));
        server.write_all(b"#SENNICHITE\n#DRAW\n").unwrap();
        server.flush().unwrap();
    });
    assert_eq!(client.play_game().unwrap(), GameResult::Draw);
    server_thread.join().unwrap();
    let record =
        fs::read_to_string(fs::read_dir(&root).unwrap().next().unwrap().unwrap().path()).unwrap();
    let own_move = record
        .lines()
        .find(|line| line.starts_with('+') && line.len() == 7)
        .unwrap();
    assert!(record.find(own_move).unwrap() < record.find("#SENNICHITE").unwrap());
    assert!(record.find("#SENNICHITE").unwrap() < record.find("#DRAW").unwrap());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn best_effort_record_failure_keeps_playing() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    // A regular file where the record directory should be makes every
    // record write fail, as a full disk would. In best-effort mode the
    // client must still agree, move and finish the game.
    let blocked = unique_test_directory("best-effort-record-blocked");
    fs::write(&blocked, "not a directory\n").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    server
        .write_all(
            b"Game_ID:best-effort\nYour_Turn:+\nTotal_Time:180\nIncrement:2\nMax_Moves:256\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:best-effort\n",
        )
        .unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(stream.try_clone().unwrap()),
        writer: stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config {
            max_depth: 1,
            resign_score: -sekirei_core::search::MATE_SCORE,
            record_dir: blocked.clone(),
            analysis_dir: Some(blocked.join("analysis")),
            record_best_effort: true,
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    let server_thread = thread::spawn(move || {
        let mut reader = BufReader::new(server.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "AGREE:best-effort");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('+'));
        server.write_all(b"#SENNICHITE\n#DRAW\n").unwrap();
        server.flush().unwrap();
    });
    assert_eq!(client.play_game().unwrap(), GameResult::Draw);
    server_thread.join().unwrap();
    assert_ne!(client.status_state, "client_error");
    fs::remove_file(blocked).unwrap();
}

#[test]
fn best_effort_record_reports_one_failure_and_stays_playable() {
    // A read-only handle fails every write, like a disk that filled mid-game.
    let read_only = fs::File::open("/dev/null").unwrap();
    let mut record = GameRecord {
        writer: std::io::BufWriter::with_capacity(1, read_only),
        analysis: None,
        ply: 0,
        result_written: false,
        write_failed: false,
        best_effort: true,
    };
    record.append("+7776FU,T1");
    assert!(record.write_failed);
    assert!(record.healthy());
    // Later lines are skipped (not retried) but still advance the ply.
    record.append("-3334FU,T1");
    assert_eq!(record.ply, 2);
    record.finish_with_result(GameResult::Draw);
    assert!(record.healthy());
}

#[test]
fn summary_overflow_and_record_initialization_fail_before_play() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    for (label, summary, record_path, expected_reason) in [
        (
            "summary-overflow",
            "Game_ID:overflow-summary\nYour_Turn:+\nTime_Unit:1min\nTotal_Time:18446744073709551615\nEND Game_Summary\n",
            None,
            Some("invalid_game_summary"),
        ),
        (
            "record-init",
            "Game_ID:record-init\nYour_Turn:+\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:record-init\n",
            Some("not-a-directory"),
            None,
        ),
    ] {
        let root = unique_test_directory(label);
        fs::create_dir_all(&root).unwrap();
        let record_dir = record_path.map_or_else(|| root.join("records"), |name| root.join(name));
        if record_path.is_some() {
            fs::write(&record_dir, "file blocks directory creation\n").unwrap();
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        server.write_all(summary.as_bytes()).unwrap();
        let mut client = CsaClient {
            reader: CsaLineReader::new(stream.try_clone().unwrap()),
            writer: stream,
            searcher: Searcher::new(Tt::new(1)),
            lazy: None,
            ponderer: None,
            config: Config {
                record_dir,
                ..Config::default()
            },
            status_state: "connected",
            status_event: None,
            status_details: RuntimeStatusDetails::default(),
            awaiting_aborted_game_result: false,
            saw_game_reject: false,
        };
        assert_eq!(client.play_game().unwrap(), GameResult::Aborted);
        if let Some(reason) = expected_reason {
            assert_eq!(
                client.status_details.terminal_stop_reason.as_deref(),
                Some(reason)
            );
        } else {
            assert_eq!(
                client.status_event.as_deref(),
                Some("record_initialization_failed")
            );
        }
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn dropping_unfinished_record_marks_its_analysis_aborted() {
    let root = unique_test_directory("unfinished-record");
    fs::create_dir_all(&root).unwrap();
    let file = fs::File::create(root.join("game.csa")).unwrap();
    let analysis = AnalysisLog::open(Some(&root), "game.csa", &test_metadata()).unwrap();
    drop(GameRecord {
        writer: std::io::BufWriter::new(file),
        analysis: Some(analysis),
        ply: 0,
        result_written: false,
        write_failed: false,
        best_effort: false,
    });
    assert!(
        fs::read_to_string(root.join("game.analysis.jsonl"))
            .unwrap()
            .contains("\"result\":\"aborted\"")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn tournament_ply_boundary_accepts_the_limit_and_rejects_the_next_move() {
    for (max_moves, limit) in [
        (None, 512),
        (Some(1), 1),
        (Some(320), 320),
        (Some(600), 512),
    ] {
        let ply_limit = tournament_ply_limit(max_moves);
        assert_eq!(ply_limit, limit);
        let mut ply_count = limit - 1;
        advance_tournament_ply(&mut ply_count, ply_limit).unwrap();
        assert_eq!(ply_count, limit);
        assert_eq!(
            advance_tournament_ply(&mut ply_count, ply_limit)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(ply_count, limit);
    }
}

#[test]
fn terminal_markers_are_not_confused_with_protocol_abort() {
    assert!(matches!(parse_game_end("#WIN"), GameResult::Win));
    assert!(matches!(parse_game_end("#LOSE"), GameResult::Lose));
    assert!(matches!(parse_game_end("#DRAW"), GameResult::Draw));
    assert!(matches!(parse_game_end("#CHUDAN"), GameResult::Aborted));
    assert_eq!(game_result_name(GameResult::Win), "win");
    assert_eq!(game_result_name(GameResult::Lose), "lose");
    assert_eq!(game_result_name(GameResult::Draw), "draw");
    assert_eq!(game_result_name(GameResult::Aborted), "aborted");
    assert_eq!(EvaluationMode::Material.as_str(), "material");
    assert_eq!(EvaluationMode::Nnue.as_str(), "nnue");
    assert_eq!(score_kind(0), "cp");
    assert_eq!(score_kind(sekirei_core::search::MATE_SCORE), "mate");
}

#[test]
fn game_id_clock_fallbacks_cover_valid_suffixes_overflow_and_defaults() {
    use sekirei_core::search::Searcher;
    use sekirei_core::tt::Tt;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client_stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (_server_stream, _) = listener.accept().unwrap();
    let mut client = CsaClient {
        reader: CsaLineReader::new(client_stream.try_clone().unwrap()),
        writer: client_stream,
        searcher: Searcher::new(Tt::new(1)),
        lazy: None,
        ponderer: None,
        config: Config::default(),
        status_state: "connected",
        status_event: None,
        status_details: super::RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };

    for (game_id, main_ms, period_ms) in [
        ("floodgate-600-10", 600_000, 10_000),
        ("floodgate-180-2F", 180_000, 2_000),
        ("floodgate-300-3S", 300_000, 3_000),
        ("malformed", 600_000, 10_000),
        ("floodgate-x-y", 600_000, 10_000),
        (
            "floodgate-18446744073709551615-18446744073709551615F",
            600_000,
            10_000,
        ),
    ] {
        client.config.game_id = game_id.into();
        assert_eq!(client.initial_time_from_game_id(), main_ms, "{game_id}");
        assert_eq!(client.byoyomi_from_game_id(), period_ms, "{game_id}");
    }
}

#[test]
fn json_string_escapes_protocol_metadata_without_losing_unicode() {
    assert_eq!(
        json_string("a\"b\\c\nd\re\tf\u{0007}将棋"),
        "\"a\\\"b\\\\c\\nd\\re\\tf\\u0007将棋\""
    );
}

#[test]
fn protocol_helpers_fail_closed_without_hiding_io_or_shape_errors() {
    let root = unique_test_directory("protocol-helper-errors");
    fs::create_dir_all(&root).unwrap();

    let mut status_config = Config {
        status_file: Some(root.clone()),
        status_journal: Some(root.clone()),
        ..Config::default()
    };
    write_runtime_status_snapshot(
        &status_config,
        "testing",
        Some("io_error"),
        &RuntimeStatusDetails::default(),
    );
    let temporary = root.with_extension("json.tmp");
    assert!(temporary.exists());
    fs::remove_file(temporary).unwrap();
    status_config.status_file = None;
    status_config.status_journal = None;

    let manifest = root.join("manifest.json");
    fs::write(&manifest, "[]").unwrap();
    let position = vec!["PI".to_string(), "+".to_string()];
    assert_eq!(
        update_run_manifest_game(
            &manifest,
            super::RunManifestGame {
                game_id: "not-an-object",
                color: Color::Black,
                black_player: None,
                white_player: None,
                total_time_ms: None,
                byoyomi_ms: None,
                increment_ms: None,
                effective_main_time_ms: 0,
                effective_period_ms: 0,
                initial_position: &position,
                initial_sfen: sekirei_core::sfen::STARTPOS_SFEN,
            },
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidData
    );

    assert_eq!(root_candidates_json(&None), "null");
    let mut board = Board::startpos();
    let legal = generate_legal_moves(&mut board);
    let pv = pv_to_csa(&legal[..2], Color::Black).unwrap();
    assert!(pv[0].starts_with('+'));
    assert!(pv[1].starts_with('-'));

    let csa_name = "existing.csa";
    let analysis_path = root.join("existing.analysis.jsonl");
    fs::write(&analysis_path, "occupied").unwrap();
    let metadata = RecordMetadata {
        game_id: "game",
        user: "player",
        color: Color::Black,
        evaluation: EvaluationMode::Material,
        hash_mb: 1,
        max_depth: 1,
        resign_score: -1,
        run_manifest: None,
    };
    assert!(AnalysisLog::open(Some(&root), csa_name, &metadata).is_none());

    let read_only = fs::File::open("/dev/null").unwrap();
    let mut record = GameRecord {
        writer: std::io::BufWriter::new(read_only),
        analysis: None,
        ply: 0,
        result_written: true,
        write_failed: false,
        best_effort: false,
    };
    record.append(&"x".repeat(16 * 1024));
    record.finish();
    assert!(!record.healthy());

    let read_only = fs::File::open("/dev/null").unwrap();
    let mut analysis = AnalysisLog {
        writer: std::io::BufWriter::new(read_only),
        write_failed: false,
    };
    analysis.write_line(&"x".repeat(16 * 1024));
    analysis.finish();
    assert!(!analysis.healthy());

    let mut scripted = ScriptedRead::new([ReadStep::Bytes(vec![1, 2, 3])]);
    let mut one = [0u8; 1];
    assert_eq!(scripted.read(&mut one).unwrap(), 1);
    assert_eq!(one, [1]);
    assert_eq!(scripted.read(&mut one).unwrap(), 1);
    assert_eq!(one, [2]);

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn time_echo_parser_uses_the_last_time_field() {
    assert_eq!(parse_time_from_echo("T18"), Some(18));
    assert_eq!(parse_time_from_echo("+9796FU,T18"), Some(18));
    assert_eq!(parse_time_from_echo("+9796FU,Tbad"), None);
    assert_eq!(parse_time_from_echo("+9796FU"), None);
    assert_eq!(parse_time_from_echo(&format!("T{}", u64::MAX)), None);
}

#[test]
fn time_suffixed_moves_are_reduced_to_bare_csa_tokens() {
    assert_eq!(bare_server_move("+2726FU,T9"), Some("+2726FU"));
    assert_eq!(bare_server_move("-1112KY,T0"), Some("-1112KY"));
    assert_eq!(bare_server_move("+2726FU"), Some("+2726FU"));
    assert_eq!(bare_server_move("+2726FU,Tbad"), None);
    assert_eq!(bare_server_move(&format!("+2726FU,T{}", u64::MAX)), None);
    assert_eq!(bare_server_move("+2726FU,T1,extra"), None);
}

#[test]
fn server_line_classifier_keeps_protocol_kinds_separate() {
    assert!(matches!(
        classify_server_line("#WIN"),
        ServerLine::Terminal(GameResult::Win)
    ));
    assert!(matches!(
        classify_server_line("+7776FU,T3"),
        ServerLine::Move(_)
    ));
    assert!(matches!(
        classify_server_line("%KACHI"),
        ServerLine::Event("%KACHI")
    ));
    assert!(matches!(
        classify_server_line("%SENNICHITE"),
        ServerLine::Event("%SENNICHITE")
    ));
    assert!(matches!(
        classify_server_line("%OUTE_SENNICHITE"),
        ServerLine::Event("%OUTE_SENNICHITE")
    ));
    assert!(matches!(classify_server_line("T3"), ServerLine::Time));
    assert!(matches!(
        classify_server_line("START:game"),
        ServerLine::Other
    ));
}

#[test]
fn fake_server_eof_is_reported_as_connection_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut login = String::new();
        reader.read_line(&mut login).unwrap();
        assert!(login.starts_with("LOGIN test "));
        let mut writer = stream;
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();
        // Drop the stream: the client must surface EOF, not invent a result.
    });

    let status_dir = unique_test_directory("protocol-eof-status");
    fs::create_dir_all(&status_dir).unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        status_file: Some(status_dir.join("client-status.json")),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let error = client.recv().unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
    let status = fs::read_to_string(status_dir.join("client-status.json")).unwrap();
    assert!(status.contains("\"state\": \"connection_error\""));
    assert!(status.contains("\"event\": \"eof\""));
    server.join().unwrap();
    fs::remove_dir_all(status_dir).unwrap();
}

#[test]
fn fake_server_invalid_utf8_is_a_terminal_protocol_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut login = String::new();
        reader.read_line(&mut login).unwrap();
        assert!(login.starts_with("LOGIN test "));
        let mut writer = stream;
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.write_all(b"\xff\n").unwrap();
        writer.flush().unwrap();
    });

    let status_dir = unique_test_directory("protocol-invalid-utf8-status");
    fs::create_dir_all(&status_dir).unwrap();
    let status_path = status_dir.join("client-status.json");
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        status_file: Some(status_path.clone()),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let error = client.recv().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(client.has_terminal_client_error());
    let status = fs::read_to_string(status_path).unwrap();
    assert!(status.contains("\"state\": \"client_error\""));
    assert!(status.contains("\"event\": \"protocol_error\""));
    assert!(status.contains("\"terminal_stop_reason\": \"invalid_server_line\""));

    server.join().unwrap();
    fs::remove_dir_all(status_dir).unwrap();
}

#[test]
fn malformed_time_control_is_terminal_before_agree() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME malformed-time"));
        writer
            .write_all(
                b"BEGIN Game_Summary\nGame_ID:malformed-time\nYour_Turn:+\nBEGIN Time\nTime_Unit:1sec\nTotal_Time:180\nIncrement:bad\nEND Time\nEND Game_Summary\n",
            )
            .unwrap();
        writer.flush().unwrap();
    });

    let root = unique_test_directory("protocol-malformed-time");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let status_file = root.join("status.json");
    let run_manifest = root.join("run-manifest.json");
    fs::write(&run_manifest, b"{}\n").unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "malformed-time".into(),
        keep_alive: true,
        max_games: Some(5),
        record_dir: record_dir.clone(),
        status_file: Some(status_file.clone()),
        run_manifest: Some(run_manifest.clone()),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    client.run(&mut completed_attempts).unwrap();
    server.join().unwrap();

    assert_eq!(completed_attempts, 1);
    assert!(client.has_terminal_client_error());
    assert_eq!(fs::read_dir(record_dir).unwrap().count(), 0);
    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(status["terminal_stop_reason"], "invalid_game_summary");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn fake_server_full_game_transition_records_win() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();

        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("LOGIN test "));
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME fake-game"));
        writer
            .write_all(
                b"Game_ID:fake-game\nName+:black-player\nName-:white-player\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:fake-game\n",
            )
            .unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:fake-game"));
        // The client is White in this fixture, so exercise the opponent
        // move branch before its first search.
        // A standalone time line must not be interpreted as an opponent move.
        writer
            .write_all(b"T3\n%CHUDAN\nserver-noise\n#RESIGN\n+7776FU,T3\n")
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('-'));
        // Echo our move together with the server time, then send an
        // intermediate and final terminal marker. The client must not
        // record the echo twice.
        let echo = format!("{},T0\n#RESIGN\n#WIN\n", line.trim());
        writer.write_all(echo.as_bytes()).unwrap();
        writer.flush().unwrap();
    });

    let record_dir = unique_test_directory("protocol-full-game");
    let analysis_dir = unique_test_directory("protocol-full-analysis");
    let status_dir = unique_test_directory("protocol-full-status");
    fs::create_dir_all(&record_dir).unwrap();
    fs::create_dir_all(&analysis_dir).unwrap();
    fs::create_dir_all(&status_dir).unwrap();
    let run_manifest = status_dir.join("run-manifest.json");
    fs::write(&run_manifest, b"{}\n").unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "fake-game".into(),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        analysis_dir: Some(analysis_dir.clone()),
        status_file: Some(status_dir.join("client-status.json")),
        run_manifest: Some(run_manifest.clone()),
        root_candidates: vec!["3c3d".into(), "not-a-move".into()],
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    client.run(&mut completed_attempts).unwrap();
    assert_eq!(completed_attempts, 1);
    server.join().unwrap();

    let records: Vec<PathBuf> = fs::read_dir(&record_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(records.len(), 1);
    let record = fs::read_to_string(&records[0]).unwrap();
    assert!(record.contains("#WIN"));
    assert!(record.lines().any(|line| line == "PI"));
    assert!(record.lines().any(|line| line == "+7776FU,T3"));
    assert_eq!(
        record.lines().filter(|line| line.starts_with('+')).count(),
        1
    );
    assert_eq!(
        record.lines().filter(|line| line.starts_with('-')).count(),
        1
    );
    assert!(record.lines().any(|line| line == "#RESIGN"));
    assert!(record.lines().any(|line| line == "#WIN"));
    let analysis_files: Vec<PathBuf> = fs::read_dir(&analysis_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(analysis_files.len(), 1);
    let analysis = fs::read_to_string(&analysis_files[0]).unwrap();
    assert!(analysis.contains("\"session_id\":"));
    assert!(analysis.contains("\"run_manifest_path\":"));
    assert!(!analysis.contains("\"run_manifest\":"));
    assert!(analysis.contains("\"hash_mb\":256"));
    assert!(analysis.contains("\"max_depth\":1"));
    assert!(analysis.contains("\"search_backend\":\"alpha_beta\""));
    assert!(analysis.contains("\"resign_score_cp\":-900000"));
    assert!(analysis.contains("\"pv_csa\":["));
    assert!(analysis.contains("\"root_candidates\":[{"));
    assert!(analysis.contains("\"move_csa\":\"-3334FU\""));
    let status = fs::read_to_string(status_dir.join("client-status.json")).unwrap();
    assert!(status.contains("\"schema\": \"sekirei.csa-runtime-status.v1\""));
    assert!(status.contains("\"state\": \"game_finished\""));
    assert!(status.contains("\"event\": \"win\""));
    assert!(status.contains("\"request_game_id\": \"fake-game\""));
    assert!(status.contains("\"active_game_id\": null"));
    assert!(status.contains("\"session_id\": \""));
    assert!(status.contains("\"last_server_received_ms\":"));
    assert!(status.contains("\"last_our_move_sent_ms\":"));
    assert!(status.contains("\"last_opponent_move_ms\":"));
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&run_manifest).unwrap()).unwrap();
    let game = &manifest["game"];
    assert_eq!(game["game_id"], "fake-game");
    assert_eq!(manifest["games"].as_array().map(Vec::len), Some(1));
    assert_eq!(manifest["games"][0]["game_id"], "fake-game");
    assert_eq!(game["our_color"], "white");
    assert_eq!(game["players"]["black"], "black-player");
    assert_eq!(game["players"]["white"], "white-player");
    assert_eq!(game["server_time_control_ms"]["total"], 1000);
    assert_eq!(game["server_time_control_ms"]["byoyomi"], 1000);
    assert_eq!(game["initial_position"][0], "PI");
    assert_eq!(
        game["initial_sfen"],
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
    );
    fs::remove_dir_all(record_dir).unwrap();
    fs::remove_dir_all(analysis_dir).unwrap();
    fs::remove_dir_all(status_dir).unwrap();
}

#[test]
fn ordinary_resignation_is_recorded_and_drained_to_the_final_result() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();

        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("LOGIN test "));
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME resign-game"));
        writer
            .write_all(
                b"Game_ID:resign-game\nYour_Turn:+\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:resign-game\n",
            )
            .unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "AGREE:resign-game");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "%TORYO");
        writer.write_all(b"#LOSE\n").unwrap();
        writer.flush().unwrap();
    });

    let record_dir = unique_test_directory("ordinary-resignation");
    fs::create_dir_all(&record_dir).unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "resign-game".into(),
        max_depth: 1,
        resign_score: sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    client.request_game().unwrap();
    assert_eq!(client.play_game().unwrap(), GameResult::Lose);
    server.join().unwrap();

    let path = fs::read_dir(&record_dir)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let record = fs::read_to_string(path).unwrap();
    assert!(record.lines().any(|line| line == "%TORYO"));
    assert!(record.lines().any(|line| line == "#LOSE"));
    fs::remove_dir_all(record_dir).unwrap();
}

#[test]
fn malformed_server_move_is_terminal_and_not_recorded() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();

        reader.read_line(&mut line).unwrap();
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME malformed-game"));
        writer
            .write_all(
                b"Game_ID:malformed-game\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:malformed-game\n",
            )
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:malformed-game"));
        writer.write_all(b"+2726ZZ,T9\n").unwrap();
        writer.flush().unwrap();
    });

    let root = unique_test_directory("protocol-malformed-move");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let status_file = root.join("status.json");
    let run_manifest = root.join("run-manifest.json");
    fs::write(&run_manifest, b"{}\n").unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "malformed-game".into(),
        keep_alive: true,
        max_games: Some(5),
        max_depth: 1,
        record_dir: record_dir.clone(),
        status_file: Some(status_file.clone()),
        run_manifest: Some(run_manifest.clone()),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    client.run(&mut completed_attempts).unwrap();
    assert!(client.has_terminal_client_error());
    assert_eq!(completed_attempts, 1);
    drop(client);
    server.join().unwrap();

    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(status["state"], "client_error");
    assert_eq!(status["event"], "protocol_error");
    assert_eq!(status["completed_attempts"], 1);
    assert_eq!(status["terminal_stop_reason"], "unparseable_server_move");
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(run_manifest).unwrap()).unwrap();
    assert_eq!(manifest["completed_attempts"], 1);
    assert_eq!(manifest["terminal_stop_reason"], "unparseable_server_move");
    let record = fs::read_to_string(
        fs::read_dir(record_dir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path(),
    )
    .unwrap();
    assert!(!record.contains("2726ZZ"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn max_games_stops_before_a_sixth_request() {
    const LIMIT: u32 = 5;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();

        for index in 1..=LIMIT {
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with("%%GAME bounded-game"));
            let summary = format!(
                "Game_ID:bounded-{index}\nYour_Turn:+\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:bounded-{index}\n"
            );
            writer.write_all(summary.as_bytes()).unwrap();
            writer.flush().unwrap();
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with(&format!("AGREE:bounded-{index}")));
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with('+'));
            let echo = format!("{},T0\n#WIN\n", line.trim());
            writer.write_all(echo.as_bytes()).unwrap();
            writer.flush().unwrap();
        }
        line.clear();
        assert_eq!(reader.read_line(&mut line).unwrap(), 0);
    });

    let root = unique_test_directory("protocol-max-games");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let status_file = root.join("status.json");
    let run_manifest = root.join("run-manifest.json");
    fs::write(&run_manifest, b"{}\n").unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "bounded-game".into(),
        keep_alive: true,
        max_games: Some(LIMIT),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        status_file: Some(status_file.clone()),
        run_manifest: Some(run_manifest.clone()),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    client.run(&mut completed_attempts).unwrap();
    assert_eq!(completed_attempts, LIMIT);
    drop(client);
    server.join().unwrap();

    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(status["state"], "stopped");
    assert_eq!(status["event"], "max_games_reached");
    assert_eq!(status["max_games"], LIMIT);
    assert_eq!(status["completed_attempts"], LIMIT);
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(run_manifest).unwrap()).unwrap();
    assert_eq!(manifest["max_games"], LIMIT);
    assert_eq!(manifest["completed_attempts"], LIMIT);
    assert_eq!(manifest["terminal_stop_reason"], "max_games_reached");
    assert_eq!(fs::read_dir(record_dir).unwrap().count(), LIMIT as usize);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn active_receive_deadline_preserves_bounded_progress_and_partial_line() {
    // Coverage instrumentation and a busy hosted runner can delay the
    // first game's result processing beyond a 150 ms test deadline.
    const ACTIVE_DEADLINE: Duration = Duration::from_secs(1);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        writer.write_all(b"LOGIN: test OK\n").unwrap();

        for game in 1..=2 {
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with("%%GAME active-stall"));
            if game == 2 {
                // A healthy between-game pause may exceed the active deadline.
                thread::sleep(ACTIVE_DEADLINE + Duration::from_millis(200));
            }
            let summary = format!(
                "Game_ID:active-stall-{game}\nYour_Turn:+\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:active-stall-{game}\n"
            );
            writer.write_all(summary.as_bytes()).unwrap();
            writer.flush().unwrap();
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line.trim(), format!("AGREE:active-stall-{game}"));
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with('+'));
            if game == 1 {
                writer
                    .write_all(format!("{},T0\n#WIN\n", line.trim()).as_bytes())
                    .unwrap();
            } else {
                writer
                    .write_all(format!("{},T0\n+7776", line.trim()).as_bytes())
                    .unwrap();
            }
            writer.flush().unwrap();
        }
        line.clear();
        assert_eq!(reader.read_line(&mut line).unwrap(), 0);
    });

    let root = unique_test_directory("protocol-active-stall");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let status_file = root.join("status.json");
    let run_manifest = root.join("run-manifest.json");
    fs::write(&run_manifest, b"{}\n").unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "active-stall".into(),
        keep_alive: true,
        max_games: Some(3),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        status_file: Some(status_file.clone()),
        run_manifest: Some(run_manifest.clone()),
        active_receive_deadline_override: Some(ACTIVE_DEADLINE),
        active_receive_poll: Duration::from_millis(30),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    let error = client.run(&mut completed_attempts).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    assert_eq!(completed_attempts, 1);
    client.mark_run_error(completed_attempts);
    drop(client);
    server.join().unwrap();

    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(status["terminal_stop_reason"], "active_receive_deadline");
    assert_eq!(status["active_receive_phase"], "opponent_move_or_result");
    assert_eq!(
        status["active_receive_deadline_ms"],
        ACTIVE_DEADLINE.as_millis() as u64
    );
    assert!(
        status["active_receive_idle_ms"].as_u64().unwrap() >= ACTIVE_DEADLINE.as_millis() as u64
    );
    assert!(status["active_receive_wait_started_ms"].as_u64().is_some());
    assert_eq!(status["active_receive_partial_line_bytes"], 5);
    assert_eq!(status["completed_attempts"], 1);
    assert_eq!(status["active_game_id"], "active-stall-2");
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(run_manifest).unwrap()).unwrap();
    assert_eq!(manifest["completed_attempts"], 1);
    assert_eq!(fs::read_dir(record_dir).unwrap().count(), 2);
    fs::remove_dir_all(root).unwrap();
}

/// A tournament server speaks only CSA 1.2.1: it is sent no `%%GAME`, games
/// follow one another on one connection, and a keep-alive LF may arrive before
/// the echo of our move.
#[test]
fn csa_dialect_sends_only_protocol_commands() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut received = Vec::new();
        let mut receive = || {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            received.push(line.trim_end().to_string());
            line.trim_end().to_string()
        };
        receive();
        writer.write_all(b"LOGIN:test OK\n").unwrap();
        for (game, end) in [
            ("wcsc-1", "#MAX_MOVES\n#CENSORED"),
            ("wcsc-2", "#RESIGN\n#WIN"),
        ] {
            writer
                .write_all(
                    format!(
                        "BEGIN Game_Summary\nProtocol_Version:1.2\nProtocol_Mode:Server\nFormat:Shogi 1.0\nDeclaration:Jishogi 1.1\nGame_ID:{game}\nName+:test\nName-:other\nYour_Turn:+\nRematch_On_Draw:NO\nTo_Move:+\nMax_Moves:320\nBEGIN Time\nTime_Unit:1sec\nTotal_Time:60\nIncrement:5\nEND Time\nBEGIN Position\nPI\n+\nEND Position\nEND Game_Summary\n"
                    )
                    .as_bytes(),
                )
                .unwrap();
            assert_eq!(receive(), format!("AGREE {game}"));
            writer
                .write_all(format!("START:{game}\n").as_bytes())
                .unwrap();
            let our_move = receive();
            writer
                .write_all(format!("\n{our_move},T3\n{end}\n").as_bytes())
                .unwrap();
        }
        received
    });

    let root = unique_test_directory("protocol-csa-dialect");
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        dialect: ServerDialect::Csa,
        user: "test".into(),
        password: "secret".into(),
        keep_alive: true,
        max_games: Some(2),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: root.clone(),
        ..Config::default()
    };
    let mut completed_attempts = 0;
    let mut client = CsaClient::connect_with_progress(config, completed_attempts).unwrap();
    client.run(&mut completed_attempts).unwrap();
    let received = server.join().unwrap();
    assert_eq!(completed_attempts, 2);
    assert_eq!(received.len(), 5, "{received:?}");
    assert_eq!(received[0], "LOGIN test secret");
    let records: Vec<String> = fs::read_dir(&root)
        .unwrap()
        .map(|entry| fs::read_to_string(entry.unwrap().path()).unwrap())
        .collect();
    assert_eq!(records.len(), 2);
    assert!(
        records.iter().all(|record| record.contains(",T3\n")),
        "{records:?}"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn csa_waits_for_result_after_opponent_reaches_announced_ply_limit() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut receive = || {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            line
        };
        assert!(receive().starts_with("LOGIN "));
        stream
            .write_all(
                b"LOGIN:test OK\nBEGIN Game_Summary\nProtocol_Version:1.2\n\
                  Protocol_Mode:Server\nFormat:Shogi 1.0\nGame_ID:cap\n\
                  Name+:other\nName-:test\nYour_Turn:-\nTo_Move:+\nMax_Moves:1\n\
                  BEGIN Time\nTime_Unit:1sec\nTotal_Time:60\nIncrement:5\nEND Time\n\
                  BEGIN Position\nPI\n+\nEND Position\nEND Game_Summary\n",
            )
            .unwrap();
        assert_eq!(receive(), "AGREE cap\n");
        stream
            .write_all(b"START:cap\n+7776FU,T0\n#MAX_MOVES\n#CENSORED\n")
            .unwrap();
        receive()
    });

    let root = unique_test_directory("protocol-csa-announced-ply-limit");
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        dialect: ServerDialect::Csa,
        user: "test".into(),
        password: "secret".into(),
        keep_alive: false,
        max_depth: 1,
        record_dir: root.clone(),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let result = client.play_game().unwrap();
    drop(client);
    let extra = server.join().unwrap();
    assert!(extra.is_empty(), "command after Max_Moves: {extra:?}");
    assert_eq!(result, parse_game_end("#CENSORED"));
    let path = fs::read_dir(&root).unwrap().next().unwrap().unwrap().path();
    let record = fs::read_to_string(path).unwrap();
    assert!(record.contains("+7776FU,T0\n#MAX_MOVES\n#CENSORED\n"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn fourteen_game_rehearsal_preserves_progress_across_client_restart() {
    const FIRST_STOP: u32 = 7;
    const FINAL_STOP: u32 = 14;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        for (first, last) in [(1, FIRST_STOP), (FIRST_STOP + 1, FINAL_STOP)] {
            let (stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = stream;
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            writer.write_all(b"LOGIN: test OK\n").unwrap();
            writer.flush().unwrap();

            for index in first..=last {
                line.clear();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with("%%GAME denryu-rehearsal"));
                let our_turn = if index % 2 == 1 { "+" } else { "-" };
                let summary = format!(
                    "BEGIN Game_Summary\nGame_ID:denryu-rehearsal-{index}\nName+:sekirei\nName-:opponent\nYour_Turn:{our_turn}\nBEGIN Time+\nTime_Unit:1sec\nTotal_Time:180\nIncrement:2\nEND Time+\nBEGIN Time-\nTime_Unit:1sec\nTotal_Time:600\nIncrement:2\nEND Time-\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:denryu-rehearsal-{index}\n"
                );
                writer.write_all(summary.as_bytes()).unwrap();
                writer.flush().unwrap();
                line.clear();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with(&format!("AGREE:denryu-rehearsal-{index}")));
                if our_turn == "-" {
                    writer.write_all(b"+7776FU,T1\n").unwrap();
                    writer.flush().unwrap();
                }
                line.clear();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with(our_turn));
                let echo = format!("{},T1\n#WIN\n", line.trim());
                writer.write_all(echo.as_bytes()).unwrap();
                writer.flush().unwrap();
            }
        }
    });

    let root = unique_test_directory("protocol-fourteen-game-restart");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let status_file = root.join("status.json");
    let run_manifest = root.join("run-manifest.json");
    fs::write(
        &run_manifest,
        br#"{
  "binary_sha256": "test-binary-sha256",
  "model_sha256": null,
  "config_sha256": "test-config-sha256",
  "source_revision": "test-source-revision"
}
"#,
    )
    .unwrap();

    let base_config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "denryu-rehearsal".into(),
        keep_alive: true,
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        status_file: Some(status_file.clone()),
        run_manifest: Some(run_manifest.clone()),
        ..Config::default()
    };

    let mut completed_attempts = 0;
    let mut first_config = base_config.clone();
    first_config.max_games = Some(FIRST_STOP);
    let mut first_client =
        CsaClient::connect_with_progress(first_config, completed_attempts).unwrap();
    first_client.run(&mut completed_attempts).unwrap();
    assert_eq!(completed_attempts, FIRST_STOP);
    drop(first_client);

    let mut resumed_config = base_config;
    resumed_config.max_games = Some(FINAL_STOP);
    let mut resumed_client =
        CsaClient::connect_with_progress(resumed_config, completed_attempts).unwrap();
    resumed_client.run(&mut completed_attempts).unwrap();
    drop(resumed_client);
    server.join().unwrap();

    assert_eq!(completed_attempts, FINAL_STOP);
    assert_eq!(
        fs::read_dir(record_dir).unwrap().count(),
        FINAL_STOP as usize
    );
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(run_manifest).unwrap()).unwrap();
    assert_eq!(manifest["games"].as_array().map(Vec::len), Some(14));
    assert_eq!(manifest["completed_attempts"], FINAL_STOP);
    assert_eq!(manifest["terminal_stop_reason"], "max_games_reached");
    for (index, game) in manifest["games"].as_array().unwrap().iter().enumerate() {
        let black = index % 2 == 0;
        assert_eq!(game["our_color"], if black { "black" } else { "white" });
        assert_eq!(
            game["effective_time_control_ms"]["main"],
            if black { 180_000 } else { 600_000 }
        );
        assert_eq!(game["effective_time_control_ms"]["period"], 2_000);
    }
    assert_eq!(manifest["binary_sha256"], "test-binary-sha256");
    assert_eq!(manifest["config_sha256"], "test-config-sha256");
    assert_eq!(manifest["source_revision"], "test-source-revision");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn rejected_game_then_server_close_is_a_reconnectable_boundary() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        writer
            .write_all(b"BEGIN Game_Summary\nGame_ID:rejected\nYour_Turn:+\nEND Game_Summary\n")
            .unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "AGREE:rejected");
        // Floodgate closes the connection right after REJECT.
        writer
            .write_all(b"REJECT:rejected by the Server (timed out)\n")
            .unwrap();
    });

    let root = unique_test_directory("protocol-rejected-then-close");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "rejected-close".into(),
        keep_alive: true,
        max_games: Some(2),
        max_depth: 1,
        record_dir,
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    let error = client.run(&mut completed_attempts).unwrap_err();
    server.join().unwrap();
    assert_eq!(completed_attempts, 0);
    assert!(client.saw_game_reject());
    assert!(client.can_reconnect_after_run_error(&error));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn rejected_game_waits_for_next_summary_without_counting_an_attempt() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("LOGIN test "));
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME rejected-next *"));

        writer
            .write_all(b"BEGIN Game_Summary\nGame_ID:rejected\nYour_Turn:+\nEND Game_Summary\n")
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "AGREE:rejected");

        writer.write_all(b"REJECT:rejected by opponent\n").unwrap();
        writer
            .write_all(
                b"BEGIN Game_Summary\nGame_ID:accepted\nYour_Turn:+\nTotal_Time:180\nIncrement:2\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:accepted\n",
            )
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "AGREE:accepted");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('+'));
        let echo = format!("{},T1\n#WIN\n", line.trim());
        writer.write_all(echo.as_bytes()).unwrap();
        writer.flush().unwrap();
    });

    let root = unique_test_directory("protocol-rejected-next-summary");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let manifest_path = root.join("run.json");
    fs::write(&manifest_path, "{}").unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "rejected-next".into(),
        keep_alive: false,
        max_games: Some(1),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        run_manifest: Some(manifest_path.clone()),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    client.run(&mut completed_attempts).unwrap();
    server.join().unwrap();
    assert_eq!(completed_attempts, 1);
    assert_eq!(fs::read_dir(record_dir).unwrap().count(), 1);
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["games"].as_array().unwrap().len(), 1);
    assert_eq!(manifest["games"][0]["game_id"], "accepted");
    assert_eq!(manifest["completed_attempts"], 1);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn record_initialization_failure_is_exposed_in_runtime_status() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("LOGIN test "));
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME record-failure"));
        writer
            .write_all(
                b"Game_ID:record-failure\nYour_Turn:+\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:record-failure\n",
            )
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:record-failure"));
    });

    let record_path = unique_test_directory("record-initialization-status-file");
    let status_dir = unique_test_directory("record-initialization-status");
    fs::write(&record_path, "not a directory\n").unwrap();
    fs::create_dir_all(&status_dir).unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "record-failure".into(),
        record_dir: record_path.clone(),
        status_file: Some(status_dir.join("client-status.json")),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    client.request_game().unwrap();
    assert_eq!(client.play_game().unwrap(), GameResult::Aborted);
    server.join().unwrap();

    let status = fs::read_to_string(status_dir.join("client-status.json")).unwrap();
    assert!(status.contains("\"state\": \"client_error\""));
    assert!(status.contains("\"event\": \"record_initialization_failed\""));
    fs::remove_file(record_path).unwrap();
    fs::remove_dir_all(status_dir).unwrap();
}

#[test]
fn consecutive_games_do_not_carry_terminal_lines_forward() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();

        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("LOGIN test "));
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();

        for game_id in ["carry-game-1", "carry-game-2"] {
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with("%%GAME carry-games *"));
            let header = format!(
                "Game_ID:{game_id}\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:{game_id}\n"
            );
            writer.write_all(header.as_bytes()).unwrap();
            writer.flush().unwrap();

            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with(&format!("AGREE:{game_id}")));
            writer.write_all(b"+7776FU\n").unwrap();
            writer.flush().unwrap();

            line.clear();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with('-'));
            writer.write_all(b"#WIN\n").unwrap();
            writer.flush().unwrap();
        }
    });

    let record_dir = unique_test_directory("protocol-consecutive-games");
    fs::create_dir_all(&record_dir).unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "carry-games".into(),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    client.request_game().unwrap();
    assert_eq!(client.play_game().unwrap(), GameResult::Win);
    client.request_game().unwrap();
    assert_eq!(client.play_game().unwrap(), GameResult::Win);
    server.join().unwrap();

    let mut records: Vec<PathBuf> = fs::read_dir(&record_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    records.sort();
    assert_eq!(records.len(), 2);
    for (index, path) in records.iter().enumerate() {
        let record = fs::read_to_string(path).unwrap();
        assert_eq!(record.lines().filter(|line| *line == "#WIN").count(), 1);
        assert_eq!(record.lines().filter(|line| *line == "#RESIGN").count(), 0);
        assert!(record.contains("+7776FU"));
        assert!(record.contains(if index == 0 {
            "carry-game-1"
        } else {
            "carry-game-2"
        }));
    }
    fs::remove_dir_all(record_dir).unwrap();
}

#[test]
fn delayed_result_after_aborted_game_is_consumed_before_next_summary() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();

        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("LOGIN test "));
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME delayed-terminal"));
        writer
            .write_all(
                b"Game_ID:delayed-terminal-1\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:delayed-terminal-1\n",
            )
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:delayed-terminal-1"));
        writer.write_all(b"+7776FU\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('-'));
        writer.write_all(b"#TIME_UP\n").unwrap();
        writer.flush().unwrap();
        thread::sleep(Duration::from_millis(10));
        writer.write_all(b"#WIN\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME delayed-terminal"));
        writer
            .write_all(
                b"Game_ID:delayed-terminal-2\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:delayed-terminal-2\n",
            )
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:delayed-terminal-2"));
        writer.write_all(b"+7776FU\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('-'));
        writer.write_all(b"#WIN\n").unwrap();
        writer.flush().unwrap();
    });

    let root = unique_test_directory("protocol-delayed-terminal");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let status_file = root.join("status.json");
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "delayed-terminal".into(),
        keep_alive: true,
        max_games: Some(2),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        status_file: Some(status_file.clone()),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    client.run(&mut completed_attempts).unwrap();
    server.join().unwrap();

    assert_eq!(completed_attempts, 2);
    assert!(!client.has_terminal_client_error());
    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(status["terminal_stop_reason"], "max_games_reached");
    let mut records: Vec<PathBuf> = fs::read_dir(&record_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    records.sort();
    assert_eq!(records.len(), 2);
    let first = fs::read_to_string(&records[0]).unwrap();
    let second = fs::read_to_string(&records[1]).unwrap();
    assert!(first.contains("#TIME_UP"));
    assert!(first.contains("#WIN"));
    assert!(second.contains("#WIN"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn keep_alive_lines_before_a_delayed_result_are_ignored() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();

        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("LOGIN test "));
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME delayed-terminal"));
        writer
            .write_all(
                b"Game_ID:delayed-terminal-1\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:delayed-terminal-1\n",
            )
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:delayed-terminal-1"));
        writer.write_all(b"+7776FU\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('-'));
        writer.write_all(b"#CHUDAN\n").unwrap();
        writer.flush().unwrap();
        thread::sleep(Duration::from_millis(10));
        // Keep-alive LFs, then the result of the game already aborted.
        writer.write_all(b"\n\n#LOSE\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME delayed-terminal"));
        writer
            .write_all(
                b"Game_ID:delayed-terminal-2\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:delayed-terminal-2\n",
            )
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:delayed-terminal-2"));
        writer.write_all(b"+7776FU\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('-'));
        writer.write_all(b"#WIN\n").unwrap();
        writer.flush().unwrap();
    });

    let root = unique_test_directory("protocol-keep-alive-terminal");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let status_file = root.join("status.json");
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "delayed-terminal".into(),
        keep_alive: true,
        max_games: Some(2),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        status_file: Some(status_file.clone()),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    client.run(&mut completed_attempts).unwrap();
    server.join().unwrap();

    assert_eq!(completed_attempts, 2);
    assert!(!client.has_terminal_client_error());
    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(status["terminal_stop_reason"], "max_games_reached");
    let mut records: Vec<PathBuf> = fs::read_dir(&record_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    records.sort();
    assert_eq!(records.len(), 2);
    let first = fs::read_to_string(&records[0]).unwrap();
    let second = fs::read_to_string(&records[1]).unwrap();
    assert!(first.contains("#CHUDAN"));
    assert!(!first.contains("#LOSE"));
    assert!(second.contains("#WIN"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn duplicate_final_result_fails_closed_before_the_next_game() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();

        reader.read_line(&mut line).unwrap();
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME duplicate-terminal"));
        writer
            .write_all(
                b"Game_ID:duplicate-terminal-1\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:duplicate-terminal-1\n",
            )
            .unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:duplicate-terminal-1"));
        writer.write_all(b"+7776FU\n").unwrap();
        writer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('-'));
        writer.write_all(b"%KACHI\n#WIN\n#WIN\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME duplicate-terminal"));
    });

    let root = unique_test_directory("protocol-duplicate-terminal");
    let record_dir = root.join("records");
    fs::create_dir_all(&record_dir).unwrap();
    let status_file = root.join("status.json");
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "duplicate-terminal".into(),
        keep_alive: true,
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        status_file: Some(status_file.clone()),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let mut completed_attempts = 0;
    client.run(&mut completed_attempts).unwrap();
    server.join().unwrap();

    assert_eq!(completed_attempts, 2);
    assert!(client.has_terminal_client_error());
    let status: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(status_file).unwrap()).unwrap();
    assert_eq!(
        status["terminal_stop_reason"],
        "unexpected_terminal_before_game"
    );
    let records: Vec<PathBuf> = fs::read_dir(&record_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(records.len(), 1);
    assert!(fs::read_to_string(&records[0]).unwrap().contains("%KACHI"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn terminal_after_our_move_without_time_echo_is_recorded_immediately() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();

        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("LOGIN test "));
        writer.write_all(b"LOGIN: test OK\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("%%GAME terminal-without-time"));
        writer
            .write_all(
                b"Game_ID:terminal-without-time\nYour_Turn:-\nTotal_Time:1\nByoyomi:1\nEND Game_Summary\nBEGIN Position\nPI\nEND Position\nSTART:terminal-without-time\n",
            )
            .unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("AGREE:terminal-without-time"));
        writer.write_all(b"+7776FU\n").unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with('-'));
        // Deliberately omit the time echo. #RESIGN is an intermediate
        // marker and the following result must be consumed in this turn.
        writer.write_all(b"#RESIGN\n#WIN\n").unwrap();
        writer.flush().unwrap();
    });

    let record_dir = unique_test_directory("protocol-terminal-without-time");
    fs::create_dir_all(&record_dir).unwrap();
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        user: "test".into(),
        password: "secret".into(),
        game_id: "terminal-without-time".into(),
        max_depth: 1,
        resign_score: -sekirei_core::search::MATE_SCORE,
        record_dir: record_dir.clone(),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    client.request_game().unwrap();
    assert_eq!(client.play_game().unwrap(), GameResult::Win);
    server.join().unwrap();

    let records: Vec<PathBuf> = fs::read_dir(&record_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(records.len(), 1);
    let record = fs::read_to_string(&records[0]).unwrap();
    assert_eq!(
        record.lines().filter(|line| line.starts_with('+')).count(),
        1
    );
    assert_eq!(
        record.lines().filter(|line| line.starts_with('-')).count(),
        1
    );
    assert!(record.lines().any(|line| line == "#RESIGN"));
    assert!(record.lines().any(|line| line == "#WIN"));
    fs::remove_dir_all(record_dir).unwrap();
}

#[test]
fn record_initialization_failure_refuses_to_start_recorded_game() {
    let path = unique_test_directory("record-file");
    fs::write(&path, "not a directory\n").unwrap();
    assert!(GameRecord::open(&path, test_metadata(), None, false).is_none());
    fs::remove_file(path).unwrap();
}

#[test]
fn analysis_initialization_failure_leaves_no_orphan_csa_file() {
    let record_dir = unique_test_directory("analysis-record");
    let analysis_path = unique_test_directory("analysis-file");
    fs::create_dir_all(&record_dir).unwrap();
    fs::write(&analysis_path, "not a directory\n").unwrap();
    assert!(GameRecord::open(&record_dir, test_metadata(), Some(&analysis_path), false).is_none());
    assert_eq!(fs::read_dir(&record_dir).unwrap().count(), 0);
    fs::remove_dir_all(record_dir).unwrap();
    fs::remove_file(analysis_path).unwrap();
}

#[test]
fn server_game_id_is_never_used_as_a_record_filename() {
    let record_dir = unique_test_directory("untrusted-game-id");
    fs::create_dir_all(&record_dir).unwrap();
    let metadata = RecordMetadata {
        game_id: "../../outside/controlled-game",
        ..test_metadata()
    };
    let mut record = GameRecord::open(&record_dir, metadata, None, false).unwrap();
    record.finish();

    let records: Vec<PathBuf> = fs::read_dir(&record_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(records.len(), 1);
    let file_name = records[0].file_name().unwrap().to_string_lossy();
    assert!(file_name.starts_with("game_"));
    assert!(file_name.ends_with(".csa"));
    assert!(!file_name.contains("controlled"));
    assert!(
        fs::read_to_string(&records[0])
            .unwrap()
            .contains("$EVENT:../../outside/controlled-game")
    );
    fs::remove_dir_all(record_dir).unwrap();
}

#[test]
fn analysis_write_failure_marks_record_unhealthy() {
    use std::fs::OpenOptions;
    use std::io::BufWriter;

    let path = unique_test_directory("analysis-read-only");
    fs::write(&path, "header\n").unwrap();
    let file = OpenOptions::new().read(true).open(&path).unwrap();
    let mut log = super::AnalysisLog {
        writer: BufWriter::new(file),
        write_failed: false,
    };
    log.write_line("write must fail");
    assert!(!log.healthy());
    fs::remove_file(path).unwrap();
}

#[test]
fn direct_recording_writes_search_candidates_and_every_terminal_result() {
    let root = unique_test_directory("direct-recording");
    let records = root.join("records");
    let analyses = root.join("analyses");
    fs::create_dir_all(&root).unwrap();

    let mut board = Board::startpos();
    let best_move = generate_legal_moves(&mut board)[0];
    let bestmove_csa = crate::moves::move_to_csa(best_move, CoreColor::Black);
    let result = ThinkResult {
        move_made: Some(best_move),
        declared_win: false,
        csa_move: Some(bestmove_csa.clone()),
        score: 42,
        depth: 4,
        nodes: 123,
        elapsed_ms: 7,
        budget_ms: 100,
        time_left_before_ms: 1_000,
        byoyomi_ms: 100,
        hashfull: 3,
        score_kind: "cp",
        bound: "exact",
        completed_bound: "exact",
        completed_iteration_valid: true,
        abort_reason: "none",
        decision: "move",
        pv_csa: Some(vec![bestmove_csa.clone()]),
        root_candidates: Some(vec![RootCandidateRecord {
            move_csa: bestmove_csa.clone(),
            score: 42,
            score_kind: "cp",
            bound: "exact",
            depth: 4,
            nodes: 123,
            elapsed_ms: 7,
            aborted: false,
            abort_reason: "none",
        }]),
    };

    for (index, terminal) in [
        GameResult::Win,
        GameResult::Lose,
        GameResult::Draw,
        GameResult::Aborted,
    ]
    .into_iter()
    .enumerate()
    {
        let game_id = format!("game-{index}");
        let metadata = RecordMetadata {
            game_id: &game_id,
            user: "test\"user",
            color: if index % 2 == 0 {
                Color::Black
            } else {
                Color::White
            },
            evaluation: EvaluationMode::Material,
            hash_mb: 16,
            max_depth: 4,
            resign_score: -2_000,
            run_manifest: None,
        };
        let mut record = GameRecord::open(&records, metadata, Some(&analyses), false).unwrap();
        record.append_position(&["PI".to_string(), "+".to_string()]);
        record.append(&bestmove_csa);
        record.append_analysis(&board, Color::Black, &result);
        assert!(record.healthy());
        record.finish_with_result(terminal);
    }

    let analysis = fs::read_dir(&analyses)
        .unwrap()
        .map(|entry| fs::read_to_string(entry.unwrap().path()).unwrap())
        .collect::<String>();
    assert!(analysis.contains("\"root_candidates\":[{"));
    assert!(analysis.contains(&format!("\"bestmove_csa\":\"{bestmove_csa}\"")));
    for result in ["win", "lose", "draw", "aborted"] {
        assert!(analysis.contains(&format!("\"result\":\"{result}\"")));
    }
    assert_eq!(move_to_usi(best_move).len(), 4);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn runtime_status_and_manifest_updates_are_atomic_and_append_only() {
    let root = unique_test_directory("status-manifest");
    let status = root.join("nested/status.json");
    let journal = root.join("nested/status.jsonl");
    let manifest = root.join("run.json");
    fs::create_dir_all(&root).unwrap();
    fs::write(&manifest, "{}").unwrap();
    let config = Config {
        game_id: "floodgate-180-2F".into(),
        max_games: Some(14),
        run_manifest: Some(manifest.clone()),
        status_file: Some(status.clone()),
        status_journal: Some(journal.clone()),
        ..Config::default()
    };

    write_runtime_status_progress(&config, "running", Some("connected"), 3, None);
    write_runtime_status_progress(
        &config,
        "stopped",
        Some("max_games_reached"),
        14,
        Some("max_games_reached"),
    );
    let snapshot: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&status).unwrap()).unwrap();
    assert_eq!(snapshot["completed_attempts"], 14);
    assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 2);

    write_reconnect_exhausted_progress(&config, 3).unwrap();
    let exhausted: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&status).unwrap()).unwrap();
    assert_eq!(exhausted["state"], "client_error");
    assert_eq!(exhausted["event"], "reconnect_exhausted");
    assert_eq!(exhausted["completed_attempts"], 3);
    assert_eq!(
        exhausted["terminal_stop_reason"],
        "post_game_reconnect_exhausted"
    );
    assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 3);
    let exhausted_manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
    assert_eq!(exhausted_manifest["completed_attempts"], 3);
    assert_eq!(
        exhausted_manifest["terminal_stop_reason"],
        "post_game_reconnect_exhausted"
    );

    let initial = vec!["PI".to_string(), "+".to_string()];
    update_run_manifest_game(
        &manifest,
        super::RunManifestGame {
            game_id: "server-game",
            color: Color::White,
            black_player: Some("black"),
            white_player: Some("white"),
            total_time_ms: Some(180_000),
            byoyomi_ms: None,
            increment_ms: Some(2_000),
            effective_main_time_ms: 180_000,
            effective_period_ms: 2_000,
            initial_position: &initial,
            initial_sfen: sekirei_core::sfen::STARTPOS_SFEN,
        },
    )
    .unwrap();
    update_run_manifest_progress(&manifest, Some(14), 1, Some("test_stop")).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(manifest).unwrap()).unwrap();
    assert_eq!(manifest["games"].as_array().unwrap().len(), 1);
    assert_eq!(manifest["completed_attempts"], 1);
    assert_eq!(manifest["terminal_stop_reason"], "test_stop");
    fs::remove_dir_all(root).unwrap();
}

fn unique_test_directory(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sekirei-csa-{label}-{}", std::process::id()))
}

fn test_metadata() -> RecordMetadata<'static> {
    RecordMetadata {
        game_id: "game",
        user: "test",
        color: Color::Black,
        evaluation: EvaluationMode::Material,
        hash_mb: 256,
        max_depth: 50,
        resign_score: -2000,
        run_manifest: None,
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_full_disk_at_the_final_flush_marks_record_and_analysis_unhealthy() {
    use std::fs::OpenOptions;
    use std::io::{BufWriter, Write};

    let full = || {
        let file = OpenOptions::new().write(true).open("/dev/full").unwrap();
        let mut writer = BufWriter::new(file);
        writer.write_all(b"buffered").unwrap();
        writer
    };
    let mut log = super::AnalysisLog {
        writer: full(),
        write_failed: false,
    };
    log.finish();
    assert!(!log.healthy());
    log.finish();

    let mut record = super::GameRecord {
        writer: full(),
        analysis: None,
        ply: 0,
        result_written: false,
        write_failed: false,
        best_effort: false,
    };
    record.finish();
    assert!(!record.healthy());
}

#[test]
fn best_effort_recording_continues_without_an_analysis_log() {
    let root = unique_test_directory("best-effort-no-analysis");
    fs::create_dir_all(&root).unwrap();
    let blocked = root.join("analysis");
    fs::write(&blocked, "a file, not a directory").unwrap();
    let record =
        super::GameRecord::open(&root.join("records"), test_metadata(), Some(&blocked), true)
            .unwrap();
    assert!(record.analysis.is_none() && record.healthy());
    drop(record);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn pondering_fills_the_table_for_the_predicted_reply_and_stops() {
    use sekirei_core::tt::Tt;

    let tt = Tt::new(1);
    let ponderer = super::ponderer(&tt, None, 1);
    let board = Board::startpos();
    let history = PositionHistory::initial(board.hash());
    let predicted = sekirei_core::sfen::move_from_usi("7g7f", &board).unwrap();
    let ponder =
        super::ponder::Ponder::start(&ponderer.searcher, &board, &history, Some(predicted), 50);
    let mut after = board.clone();
    after.do_move(predicted);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while ponderer.searcher.probe_tt(after.hash()).is_none() {
        assert!(
            std::time::Instant::now() < deadline,
            "ponder search stored nothing"
        );
        std::thread::yield_now();
    }
    // Returns only after the unlimited search has stopped.
    drop(ponder);
}

#[test]
fn think_after_pondering_uses_the_hit_or_restarts_the_search() {
    use sekirei_core::tt::Tt;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client_stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (_server_stream, _) = listener.accept().unwrap();
    let tt = Tt::new(1);
    let mut client = CsaClient {
        reader: CsaLineReader::new(client_stream.try_clone().unwrap()),
        writer: client_stream,
        searcher: sekirei_core::search::Searcher::new(tt.clone()),
        lazy: None,
        ponderer: Some(super::ponderer(&tt, None, 1)),
        config: Config {
            max_depth: 2,
            ..Config::default()
        },
        status_state: "connected",
        status_event: None,
        status_details: RuntimeStatusDetails::default(),
        awaiting_aborted_game_result: false,
        saw_game_reject: false,
    };
    let start = Board::startpos();
    let predicted = sekirei_core::sfen::move_from_usi("7g7f", &start).unwrap();
    let other = sekirei_core::sfen::move_from_usi("2g2f", &start).unwrap();
    for played in [predicted, other] {
        let mut board = start.clone();
        let mut history = PositionHistory::initial(board.hash());
        let ponder = super::ponder::Ponder::start(
            &client.ponderer.as_ref().unwrap().searcher,
            &board,
            &history,
            Some(predicted),
            2,
        );
        super::do_move_with_history(&mut board, &mut history, played);
        let turn = ponder.on_reply(played, std::time::Instant::now());
        assert!(turn.is_some());
        let result = client
            .think_and_send(
                &mut board,
                &mut history,
                Color::White,
                60_000,
                0,
                false,
                None,
                turn,
            )
            .unwrap();
        assert!(result.move_made.is_some());
    }
}

/// Plays one game in which the opponent moves first and never does. The fake
/// server answers `replies` probes, then stays silent for `silent_for` before
/// ending the game. Returns the client's result and the probes it sent.
fn probe_link_session(replies: usize, silent_for: Duration) -> (io::Result<()>, usize) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(FAKE_SERVER_READ_TIMEOUT))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        writer.write_all(b"LOGIN:test OK\n").unwrap();
        writer
            .write_all(b"BEGIN Game_Summary\nProtocol_Version:1.2\nProtocol_Mode:Server\nFormat:Shogi 1.0\nGame_ID:probe\nName+:other\nName-:test\nYour_Turn:-\nTo_Move:+\nBEGIN Time\nTime_Unit:1sec\nTotal_Time:600\nIncrement:5\nEND Time\nBEGIN Position\nPI\n+\nEND Position\nEND Game_Summary\n")
            .unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        writer.write_all(b"START:probe\n").unwrap();
        let mut probes = 0;
        for _ in 0..replies {
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line, "\n");
            probes += 1;
            writer.write_all(b"\n").unwrap();
        }
        thread::sleep(silent_for);
        let _ = writer.write_all(b"#CHUDAN\n");
        let _ = writer.shutdown(std::net::Shutdown::Write);
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) if line == "\n" => probes += 1,
                Ok(_) => {}
            }
        }
        probes
    });

    let root = unique_test_directory("protocol-probe-link");
    let config = Config {
        server: "127.0.0.1".into(),
        port,
        dialect: ServerDialect::Csa,
        user: "test".into(),
        password: "secret".into(),
        max_depth: 1,
        record_dir: root.clone(),
        link_probe: Some(LinkProbeTiming {
            silence: Duration::from_millis(100),
            reply: Duration::from_millis(500),
        }),
        ..Config::default()
    };
    let mut client = CsaClient::connect_with_progress(config, 0).unwrap();
    let result = client.run(&mut 0);
    drop(client);
    let probes = server.join().unwrap();
    let _ = fs::remove_dir_all(root);
    (result, probes)
}

#[test]
fn link_probe_drops_a_server_that_stops_answering() {
    let (result, probes) = probe_link_session(2, Duration::from_secs(2));
    let error = result.unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    assert!(error.to_string().contains("keep-alive probes"), "{error}");
    assert_eq!(probes, 3);
}

/// A server that never replies to an LF is not dropped, and is sent only one.
#[test]
fn link_probe_waits_on_a_server_that_never_answers() {
    let (result, probes) = probe_link_session(0, Duration::from_secs(1));
    result.unwrap();
    assert_eq!(probes, 1);
}
