//! One match between two engines: the players, the running results, the
//! per-game artifacts and the final summary.

use crate::*;

/// The two engines and what they reported about themselves at start-up.
struct Players {
    e1: UsiEngine,
    e2: UsiEngine,
    e1_label: String,
    e2_label: String,
    e1_nnue_ack: Option<String>,
    e2_nnue_ack: Option<String>,
    e1_eval_file_ack: Option<String>,
    e2_eval_file_ack: Option<String>,
}

/// Everything accumulated over the games played so far.
#[derive(Default)]
struct Results {
    e1_wins: u32,
    e2_wins: u32,
    draws: u32,
    /// Every game's played move list, kept for the post-run diversity check
    /// (see `diversity_stats`): a `startpos`-only or narrow-opening match can
    /// otherwise replay the same handful of games hundreds of times, which
    /// makes the Elo/CI look far more confident than the data supports (see
    /// tasks/lessons.md).
    game_moves: Vec<Vec<String>>,
    game_keys: Vec<String>,
    artifact_write_failures: Vec<String>,
    /// Illegal moves, engine disconnects and time forfeits are game records
    /// worth preserving for diagnosis, but never statistical observations for
    /// a strength gate. An explicit machine-readable list keeps a completed
    /// runner process from making a contaminated JSON/JSONL pair look valid.
    invalid_games: Vec<String>,
    csa_written: Vec<String>,
    csa_skipped: Vec<String>,
    /// Per-game outcomes in the JSONL shape `gate` reads, persisted alongside
    /// --json so `gate` can be re-run against the raw trials without replaying
    /// any games. Engine1 is conventionally the candidate, engine2 the
    /// baseline (matches scripts/strength_regression.sh).
    game_records: String,
}

/// Rejects conflicting output paths and creates the output directories.
fn prepare_outputs(args: &Args) {
    if let (Some(transcript), Some(json)) = (&args.transcript_file, &args.json_file)
        && transcript == &json.with_extension("jsonl")
    {
        eprintln!(
            "error: --transcript must differ from the per-game records path {}",
            json.with_extension("jsonl").display()
        );
        std::process::exit(1);
    }

    if let (Some(transcript), Some(failures)) = (&args.transcript_file, move_failure_path(args))
        && transcript == &failures
    {
        eprintln!(
            "error: --transcript must differ from the move failure journal {}",
            failures.display()
        );
        std::process::exit(1);
    }

    if let Some(dir) = &args.output_dir
        && let Err(e) = fs::create_dir_all(dir)
    {
        eprintln!("output directory creation failed ({}): {e}", dir.display());
        std::process::exit(1);
    }
    if let Some(dir) = &args.csa_output_dir
        && let Err(e) = fs::create_dir_all(dir)
    {
        eprintln!(
            "CSA output directory creation failed ({}): {e}",
            dir.display()
        );
        std::process::exit(1);
    }
}

fn launch_players(args: &Args) -> Players {
    let mut e1 = launch_and_init(&args.engine1_path, &args.args1, &args.engine_options1)
        .unwrap_or_else(|error| {
            eprintln!("engine {} init failed: {error}", args.engine1_path);
            std::process::exit(1);
        });
    let e2 = launch_and_init(&args.engine2_path, &args.args2, &args.engine_options2)
        .unwrap_or_else(|error| {
            eprintln!("engine {} init failed: {error}", args.engine2_path);
            e1.kill();
            std::process::exit(1);
        });
    Players {
        e1_label: engine_display_label(&e1.name, &args.args1),
        e2_label: engine_display_label(&e2.name, &args.args2),
        e1_nnue_ack: e1.nnue_output_acknowledgement().map(str::to_owned),
        e2_nnue_ack: e2.nnue_output_acknowledgement().map(str::to_owned),
        e1_eval_file_ack: e1.eval_file_acknowledgement().map(str::to_owned),
        e2_eval_file_ack: e2.eval_file_acknowledgement().map(str::to_owned),
        e1,
        e2,
    }
}

/// Replaces the engine at fault after an abnormal game end.
fn retire_faulty_engines(
    args: &Args,
    players: &mut Players,
    outcome: Outcome,
    reason: EndReason,
    game_num: usize,
) {
    // The game's result already recorded a genuine outcome (an illegal
    // move or a timeout is a definite event, not a channel-trust
    // problem the way a protocol error is) -- but post-hardening,
    // either one is unexpected enough that the offending side's process
    // must not play another game before being fully replaced. This is
    // deliberately a kill-and-relaunch, not a trust-the-next-usinewgame:
    // the barrier fix is plausible but unreproduced against the actual
    // production failure, so retirement stays as an independent layer.
    // The next scheduled game is a different (position, color) pair, so
    // this never retries the same game against the same fault.
    if matches!(
        reason,
        EndReason::IllegalMove
            | EndReason::EngineError
            | EndReason::TimeForfeit
            | EndReason::InvalidDeclaration
    ) {
        let e1_at_fault = outcome == Outcome::E2Win;
        let e2_at_fault = outcome == Outcome::E1Win;
        if e1_at_fault {
            eprintln!(
                "  [match] retiring e1 (pid {}) after game {game_num} ({reason:?}); launching a fresh process",
                players.e1.pid()
            );
            players.e1.kill();
            players.e1 = launch_and_init(&args.engine1_path, &args.args1, &args.engine_options1)
                .unwrap_or_else(|error| {
                    fatal_protocol_error(
                        &mut players.e1,
                        &mut players.e2,
                        &format!("replacement e1 initialization failed: {error}"),
                    )
                });
        }
        if e2_at_fault {
            eprintln!(
                "  [match] retiring e2 (pid {}) after game {game_num} ({reason:?}); launching a fresh process",
                players.e2.pid()
            );
            players.e2.kill();
            players.e2 = launch_and_init(&args.engine2_path, &args.args2, &args.engine_options2)
                .unwrap_or_else(|error| {
                    fatal_protocol_error(
                        &mut players.e1,
                        &mut players.e2,
                        &format!("replacement e2 initialization failed: {error}"),
                    )
                });
        }
    }
}

/// Writes the kifu and CSA record of one game.
#[allow(clippy::too_many_arguments)]
fn write_game_artifacts(
    args: &Args,
    players: &mut Players,
    results: &mut Results,
    game_num: usize,
    start_pos: &str,
    moves: &[String],
    reason: EndReason,
    colors: (&str, &str),
    result_str: &str,
    reason_tag: &str,
) {
    let (e1_color, e2_color) = colors;
    if let Some(dir) = &args.output_dir {
        let path = dir.join(format!("game{game_num:04}.txt"));
        let mut content = String::new();
        let _ = writeln!(content, "# Engine1: {} ({})", players.e1_label, e1_color);
        let _ = writeln!(content, "# Engine2: {} ({})", players.e2_label, e2_color);
        if let Some(acknowledgement) = &players.e1_nnue_ack {
            let _ = writeln!(content, "# Engine1 NNUE: {acknowledgement}");
        }
        if let Some(acknowledgement) = &players.e2_nnue_ack {
            let _ = writeln!(content, "# Engine2 NNUE: {acknowledgement}");
        }
        let _ = writeln!(content, "# Result: {result_str}{reason_tag}");
        let pos_line = position_prefix(start_pos);
        let _ = writeln!(content, "{}", append_position_moves(&pos_line, moves));
        if let Err(e) = fs::write(&path, content) {
            fatal_evidence_error(
                &mut players.e1,
                &mut players.e2,
                &format!("kifu artifact write failed ({}): {e}", path.display()),
            );
        }
    }
    if let Some(dir) = &args.csa_output_dir {
        match game_to_csa_with_rule(start_pos, moves, reason, args.entering_king_rule) {
            Ok(content) => {
                let path = dir.join(format!("game{game_num:04}.csa"));
                if let Err(error) = fs::write(&path, content) {
                    fatal_evidence_error(
                        &mut players.e1,
                        &mut players.e2,
                        &format!(
                            "CSA self-play artifact write failed ({}): {error}",
                            path.display()
                        ),
                    );
                } else {
                    results
                        .csa_written
                        .push(path.file_name().unwrap().to_string_lossy().into_owned());
                }
            }
            Err(error) => {
                eprintln!(
                    "CSA self-play artifact skipped for game {game_num} ({reason:?}): {error}"
                );
                results
                    .csa_skipped
                    .push(format!("game{game_num:04}: {reason:?}: {error}"));
            }
        }
    }
}

/// Persists the incremental result snapshot and CSA manifest.
fn persist_progress(
    args: &Args,
    players: &mut Players,
    results: &Results,
    game_list: &[(bool, String)],
) {
    let completed = results.e1_wins + results.e2_wins + results.draws;
    if let Some(json_path) = &args.json_file
        && let Err(error) = persist_result_snapshot(
            json_path,
            &results.game_records,
            args,
            &players.e1_label,
            &players.e2_label,
            players.e1_eval_file_ack.as_deref(),
            players.e2_eval_file_ack.as_deref(),
            results.e1_wins,
            results.draws,
            results.e2_wins,
            &results.game_moves,
            &results.game_keys,
            &results.artifact_write_failures,
            &results.invalid_games,
            "running",
        )
    {
        fatal_evidence_error(
            &mut players.e1,
            &mut players.e2,
            &format!(
                "incremental result snapshot write failed ({}): {error}",
                json_path.display()
            ),
        );
    }
    if let Some(dir) = &args.csa_output_dir
        && let Err(error) = persist_csa_manifest(
            dir,
            args,
            game_list,
            completed,
            &results.csa_written,
            &results.csa_skipped,
            "running",
        )
    {
        let path = dir.join("manifest.json");
        fatal_evidence_error(
            &mut players.e1,
            &mut players.e2,
            &format!(
                "incremental CSA manifest write failed ({}): {error}",
                path.display()
            ),
        );
    }
}

/// Prints the Elo summary and flips the persisted artifacts to complete.
fn finish_match(
    args: &Args,
    players: &mut Players,
    results: &Results,
    game_list: &[(bool, String)],
) {
    // Summary
    let total = results.e1_wins + results.e2_wins + results.draws;
    let e1_pct = if total > 0 {
        (results.e1_wins as f64 * 100.0 + results.draws as f64 * 50.0) / total as f64
    } else {
        0.0
    };
    let e2_pct = 100.0 - e1_pct;
    let elo = elo::elo_diff(results.e1_wins, results.draws, results.e2_wins);
    let ci = elo::elo_ci(results.e1_wins, results.draws, results.e2_wins);
    let los = elo::los(results.e1_wins, results.draws, results.e2_wins);

    println!();
    println!("=== Results after {total} games ===");
    println!(
        "  {}: {}W {}D {}L  ({:.1}%)",
        players.e1_label, results.e1_wins, results.draws, results.e2_wins, e1_pct
    );
    println!(
        "  {}: {}W {}D {}L  ({:.1}%)",
        players.e2_label, results.e2_wins, results.draws, results.e1_wins, e2_pct
    );
    println!();
    println!("Elo difference: {:+.0} ± {:.0} (95% CI)", elo, ci);
    println!("LOS: {:.1}%", los * 100.0);

    let diversity = diversity_stats(&results.game_moves);
    let duplicates = duplicate_stats(&results.game_keys);
    println!(
        "Diversity: {}/{total} unique 20-ply openings (ratio {:.2}, top repeat ×{})",
        diversity.unique_prefix20, diversity.diversity_ratio, diversity.top_prefix20_count
    );
    println!(
        "Exact games: {}/{} unique ({} duplicates, ratio {:.2}, top repeat ×{})",
        duplicates.unique_games,
        total,
        duplicates.duplicate_games,
        duplicates.duplicate_ratio,
        duplicates.top_game_count
    );

    if let Some(dir) = &args.csa_output_dir {
        let path = dir.join("manifest.json");
        match persist_csa_manifest(
            dir,
            args,
            game_list,
            total,
            &results.csa_written,
            &results.csa_skipped,
            "complete",
        ) {
            Ok(()) => eprintln!("Self-play CSA manifest saved to {}", path.display()),
            Err(error) => {
                fatal_evidence_error(
                    &mut players.e1,
                    &mut players.e2,
                    &format!(
                        "CSA self-play manifest write failed ({}): {error}",
                        path.display()
                    ),
                );
            }
        }
    }

    // Final JSON/JSONL output. Incremental snapshots were already published
    // after every completed game; this only flips the status to complete.
    if let Some(json_path) = &args.json_file {
        match persist_result_snapshot(
            json_path,
            &results.game_records,
            args,
            &players.e1_label,
            &players.e2_label,
            players.e1_eval_file_ack.as_deref(),
            players.e2_eval_file_ack.as_deref(),
            results.e1_wins,
            results.draws,
            results.e2_wins,
            &results.game_moves,
            &results.game_keys,
            &results.artifact_write_failures,
            &results.invalid_games,
            "complete",
        ) {
            Ok(()) => {
                eprintln!("Result saved to {}", json_path.display());
                eprintln!(
                    "Per-game records saved to {}",
                    json_path.with_extension("jsonl").display()
                );
            }
            Err(error) => fatal_evidence_error(
                &mut players.e1,
                &mut players.e2,
                &format!("final result snapshot write failed: {error}"),
            ),
        }
    }
}

/// Plays the whole match described by `args`.
pub(crate) fn run_match(args: &Args) {
    prepare_outputs(args);
    let mut failures = MoveFailureJournal::open(args).unwrap_or_else(|error| {
        eprintln!("move failure journal initialization failed: {error}");
        std::process::exit(2);
    });

    let positions: Vec<String> = match args.positions_file.as_ref() {
        Some(path) => load_positions(path).unwrap_or_else(|error| {
            eprintln!("error: {error}");
            std::process::exit(1);
        }),
        None => Vec::new(),
    };
    let mut rng = Lcg(0x_dead_beef_cafe_0001);

    let mut players = launch_players(args);
    println!("Engine1: {}", players.e1_label);
    println!("Engine2: {}", players.e2_label);
    if !positions.is_empty() {
        println!("Opening positions: {} SFENs", positions.len());
    }
    if let Some(nodes) = args.nodes_per_move {
        println!("Node limit per move: {nodes}");
    }
    if let Some(gpp) = args.games_per_position {
        println!(
            "Mode: cover-all  ({} positions × {gpp} games = {} total)",
            positions.len().max(1),
            positions.len().max(1) * gpp
        );
    } else if args.nodes_per_move.is_some() {
        println!("Games: {}", args.games);
    } else {
        let clock = match args.fischer {
            Some((time, inc)) if args.byoyomi_ms > 0 => {
                format!(
                    "Time: {time}ms  Byoyomi: {}ms  Inc: {inc}ms",
                    args.byoyomi_ms
                )
            }
            Some((time, inc)) => format!("Time: {time}ms  Inc: {inc}ms"),
            None => format!("Byoyomi: {}ms", args.byoyomi_ms),
        };
        println!("Games: {}  {clock}", args.games);
    }
    println!();

    let mut results = Results::default();
    let mut transcript = Transcript::open(args.transcript_file.as_ref());

    // Build the game list: cover-all mode or random-sample mode
    let game_list: Vec<(bool, String)> =
        build_game_list(&positions, args.games_per_position, args.games, &mut rng);

    for (game_num, (e1_is_black, start_pos)) in
        game_list.iter().enumerate().map(|(i, v)| (i + 1, v))
    {
        let (e1_is_black, start_pos) = (*e1_is_black, start_pos.as_str());

        let (outcome, moves, reason) = run_game(
            &mut players.e1,
            &mut players.e2,
            e1_is_black,
            args.byoyomi_ms,
            args.fischer,
            args.nodes_per_move,
            args.max_moves,
            args.entering_king_rule,
            start_pos,
            game_num,
            &mut transcript,
            &mut failures,
        );
        let gameover_errors = notify_gameover(&mut players.e1, &mut players.e2, outcome);
        if !gameover_errors.is_empty() {
            eprintln!(
                "  [match] game {game_num} terminal notification failed: {}",
                gameover_errors.join("; ")
            );
            results
                .invalid_games
                .push(format!("game{game_num:04}: gameover notification failed"));
        }
        results.game_moves.push(moves.clone());
        results
            .game_keys
            .push(format!("{start_pos}\n{}", moves.join(" ")));

        if matches!(
            reason,
            EndReason::IllegalMove
                | EndReason::EngineError
                | EndReason::TimeForfeit
                | EndReason::InvalidDeclaration
        ) {
            results
                .invalid_games
                .push(format!("game{game_num:04}: {reason:?}"));
        }

        retire_faulty_engines(args, &mut players, outcome, reason, game_num);

        let (e1_color, e2_color) = if e1_is_black {
            ("Black", "White")
        } else {
            ("White", "Black")
        };

        // Positional ("Engine1"/"Engine2"), not the engine's own label: when
        // both sides share a base name (e.g. two Sekirei binaries with
        // different weight files, or plain material eval with no args at
        // all), "{label} Win" collapses to the same ambiguous text for
        // either winner. The engine identity is already shown earlier in
        // this same line ("<e1_label> (Black) vs <e2_label> (White)").
        let result_str = match outcome {
            Outcome::E1Win => {
                results.e1_wins += 1;
                "Engine1 Win".to_string()
            }
            Outcome::E2Win => {
                results.e2_wins += 1;
                "Engine2 Win".to_string()
            }
            Outcome::Draw => {
                results.draws += 1;
                "Draw".to_string()
            }
        };

        let record_result = match outcome {
            Outcome::E1Win => "candidate_win",
            Outcome::E2Win => "baseline_win",
            Outcome::Draw => "draw",
        };
        let record_id = match args.games_per_position {
            Some(gpp) => pair_id(game_num, gpp),
            None => format!("game{game_num:04}"),
        };
        // A false declaration is a protocol/rules fault, not a strength
        // observation. Keep it in invalid_games but out of the WDL stream.
        if reason != EndReason::InvalidDeclaration {
            let _ = writeln!(
                results.game_records,
                r#"{{"id":"{record_id}","result":"{record_result}"}}"#
            );
        }

        let reason_tag = match reason {
            EndReason::Resign => "",
            EndReason::Win => " (jishogi)",
            EndReason::InvalidDeclaration => " (invalid declaration)",
            EndReason::IllegalMove => " (illegal)",
            EndReason::Repetition => " (千日手)",
            EndReason::PerpetualCheck(Color::Black) => " (連続王手千日手: Black lose)",
            EndReason::PerpetualCheck(Color::White) => " (連続王手千日手: White lose)",
            EndReason::MaxMoves => " (max moves)",
            EndReason::EngineError => " (engine error)",
            EndReason::TimeForfeit => " (time forfeit)",
            EndReason::ClockLoss => " (time loss)",
        };

        write_game_artifacts(
            args,
            &mut players,
            &mut results,
            game_num,
            start_pos,
            &moves,
            reason,
            (e1_color, e2_color),
            &result_str,
            reason_tag,
        );
        persist_progress(args, &mut players, &results, &game_list);

        // Publish the machine-scraped result only after every enabled durable
        // artifact has been persisted and the incremental snapshot contains
        // this game.  An SPRT wrapper may terminate us as soon as it observes
        // this line; printing earlier could turn a statistically terminal game
        // into a missing kifu/JSONL record.
        println!(
            "Game {:>4}: {} ({}) vs {} ({}) → {}{}  ({} moves)",
            game_num,
            players.e1_label,
            e1_color,
            players.e2_label,
            e2_color,
            result_str,
            reason_tag,
            moves.len()
        );
    }

    finish_match(args, &mut players, &results, &game_list);
}
