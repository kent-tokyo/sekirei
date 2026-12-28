use crate::*;

/// Converts a clean game into CSA. Arbitrary SFEN starts are retained in a
/// Sekirei comment so the training reader can reconstruct the exact board.
/// Engine/protocol faults and capped games are deliberately rejected: assigning
/// them a WDL label would poison self-play data.
#[cfg(test)]
pub(crate) fn game_to_csa(
    start_pos: &str,
    moves: &[String],
    reason: EndReason,
) -> Result<String, String> {
    game_to_csa_with_rule(start_pos, moves, reason, EnteringKingRule::NoEnteringKing)
}

pub(crate) fn game_to_csa_with_rule(
    start_pos: &str,
    moves: &[String],
    reason: EndReason,
    entering_king_rule: EnteringKingRule,
) -> Result<String, String> {
    let result = match reason {
        EndReason::Resign => "%TORYO",
        EndReason::Repetition | EndReason::PerpetualCheck(_) => "%SENNICHITE",
        EndReason::Win => "%KACHI",
        EndReason::MaxMoves => {
            return Err(
                "max-moves draw is not a CSA game result suitable for training".to_string(),
            );
        }
        EndReason::IllegalMove
        | EndReason::InvalidDeclaration
        | EndReason::EngineError
        | EndReason::TimeForfeit
        | EndReason::ClockLoss => {
            return Err(format!("{reason:?} is not suitable for self-play training"));
        }
    };

    let opening = parse_opening(start_pos)?;
    let mut board = match &opening.initial_sfen {
        Some(sfen) => {
            Board::from_sfen(sfen).map_err(|error| format!("invalid initial SFEN: {error}"))?
        }
        None => Board::startpos(),
    };
    let mut text = match &opening.initial_sfen {
        None => String::from("V2.2\nPI\n+\n"),
        Some(sfen) => format!("V2.2\n'sekirei_initial_sfen: {sfen}\n"),
    };
    if let EndReason::PerpetualCheck(loser) = reason {
        let loser = match loser {
            Color::Black => "black",
            Color::White => "white",
        };
        // CSA represents all repetition outcomes with %SENNICHITE. Preserve
        // the decisive continuous-check adjudication in a Sekirei comment so
        // our replay-validated training reader never silently turns a loss
        // into a draw, while ordinary CSA consumers still see a repetition.
        let _ = writeln!(text, "'sekirei_perpetual_check_loser: {loser}");
    }
    for move_text in opening.prefix_moves.iter().chain(moves) {
        let mv = move_from_usi(move_text, &board)
            .map_err(|error| format!("cannot replay USI move {move_text:?}: {error}"))?;
        let sign = if board.side_to_move == Color::Black {
            '+'
        } else {
            '-'
        };
        let (from_file, from_rank) = mv
            .from
            .map(|square| (square.file(), square.rank()))
            .unwrap_or((0, 0));
        let piece_after = if mv.promote {
            mv.piece_kind.promoted()
        } else {
            mv.piece_kind
        };
        let piece = csa_piece_name(piece_after);
        let _ = writeln!(
            text,
            "{sign}{from_file}{from_rank}{}{}{}",
            mv.to.file(),
            mv.to.rank(),
            piece
        );
        board.do_move(mv);
    }
    if reason == EndReason::Win {
        if opening.prefix_moves.is_empty() && moves.is_empty() {
            return Err("zero-move declaration has no training position to replay".to_string());
        }
        if entering_king_rule != EnteringKingRule::CsaRule27
            || !check_declaration(&board, entering_king_rule).eligible()
        {
            return Err("unverified entering-king declaration cannot be saved as CSA".to_string());
        }
        let side = if board.side_to_move == Color::Black {
            "black"
        } else {
            "white"
        };
        let _ = writeln!(text, "'sekirei_kachi_turn: {side}");
    }
    text.push_str(result);
    text.push('\n');
    Ok(text)
}

/// Records the exact scheduled opening for each CSA artifact.  A corpus can
/// therefore be split by source opening rather than accidentally treating two
/// color-reversed games from one SFEN as independent examples.
pub(crate) fn selfplay_start_positions_manifest(
    game_list: &[(bool, String)],
    positions_file: Option<&Path>,
) -> serde_json::Value {
    let scheduled: Vec<&str> = game_list
        .iter()
        .map(|(_, position)| position.as_str())
        .collect();
    let unique: BTreeSet<&str> = scheduled.iter().copied().collect();
    serde_json::json!({
        "mode": if unique.len() == 1 && unique.contains("startpos") { "startpos" } else { "sfen" },
        "positions_file": positions_file.map(|path| path.display().to_string()),
        "unique_count": unique.len(),
        "scheduled": scheduled,
    })
}

pub(crate) const fn csa_piece_name(kind: PieceKind) -> &'static str {
    match kind {
        PieceKind::Fu => "FU",
        PieceKind::Kyou => "KY",
        PieceKind::Kei => "KE",
        PieceKind::Gin => "GI",
        PieceKind::Kin => "KI",
        PieceKind::Kaku => "KA",
        PieceKind::Hisha => "HI",
        PieceKind::Ou => "OU",
        PieceKind::Tokin => "TO",
        PieceKind::Narikyo => "NY",
        PieceKind::Narikei => "NK",
        PieceKind::Narigin => "NG",
        PieceKind::Uma => "UM",
        PieceKind::Ryu => "RY",
    }
}

/// Appends one line per move to an optional transcript file -- timestamp,
/// PID, side, game/ply sequencing, SFEN, legal-move count, and the raw
/// bestmove received. Absent unless `--transcript` is passed: this is
/// forensics instrumentation for the hardened game-boundary work (see
/// results/elo_gate/forensics/REPORT.md), not something every ordinary run
/// needs to pay for.
pub(crate) struct Transcript(pub(crate) Option<std::io::BufWriter<fs::File>>);

impl Transcript {
    pub(crate) fn open(path: Option<&PathBuf>) -> Self {
        Transcript(path.and_then(|p| {
            fs::File::create(p)
                .inspect_err(|e| eprintln!("  [match] failed to open transcript {p:?}: {e}"))
                .ok()
                .map(std::io::BufWriter::new)
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn log_move(
        &mut self,
        game_num: usize,
        ply: usize,
        side_pid: u32,
        side_name: &str,
        sfen_before: &str,
        legal_move_count: usize,
        raw_bestmove: &str,
        verdict: &str,
        search: Option<&SearchInfo>,
    ) {
        if let Some(w) = &mut self.0 {
            let search = search.map(|info| {
                let mut search = serde_json::json!({
                    "multipv": info.multipv,
                    "depth": info.depth,
                    "nodes": info.nodes,
                    "time_ms": info.time_ms,
                    "nps": info.nps,
                    "score_cp": info.score_cp,
                    "score_mate": info.score_mate,
                    "bound": info.bound,
                    "pv": info.pv,
                    "completed_iteration": info.completed_iteration,
                    "raw": info.raw,
                    "root_mate_safety": info.root_mate_safety.map(|metrics| serde_json::json!({
                        "mate1_cache_hits": metrics.mate1_cache_hits,
                        "blunder_cache_hits": metrics.blunder_cache_hits,
                        "mate1_nodes": metrics.mate1_nodes,
                        "blunder_nodes": metrics.blunder_nodes,
                    })),
                });
                if let Some(nodes) = info.max_reported_nodes {
                    search["max_reported_nodes"] = serde_json::json!(nodes);
                }
                search
            });
            let record = serde_json::json!({
                "ts_ms": now_ms(),
                "game_num": game_num,
                "seq": ply,
                "pid": side_pid,
                "side": side_name,
                "sfen_before": sfen_before,
                "legal_move_count": legal_move_count,
                "raw_bestmove": raw_bestmove,
                "verdict": verdict,
                "search": search,
            });
            let _ = serde_json::to_writer(&mut *w, &record);
            let _ = writeln!(w);
            let _ = w.flush(); // rare (one per move), forensics value outweighs the syscall
        }
    }
}

/// Durable, bounded diagnostics for failed `go` calls. The sidecar is opened
/// before engine launch and synced before an invalid game is scored.
pub(crate) struct MoveFailureJournal {
    pub(crate) path: Option<PathBuf>,
    pub(crate) file: Option<fs::File>,
}

pub(crate) fn move_failure_path(args: &Args) -> Option<PathBuf> {
    args.json_file
        .as_ref()
        .map(|path| path.with_extension("failures.jsonl"))
        .or_else(|| {
            args.output_dir
                .as_ref()
                .map(|dir| dir.join("move-failures.jsonl"))
        })
        .or_else(|| {
            args.csa_output_dir
                .as_ref()
                .map(|dir| dir.join("move-failures.jsonl"))
        })
}

pub(crate) fn go_error_kind(error: &io::Error) -> &'static str {
    match error.kind() {
        io::ErrorKind::TimedOut => "timeout",
        io::ErrorKind::BrokenPipe | io::ErrorKind::NotConnected | io::ErrorKind::UnexpectedEof => {
            "disconnected"
        }
        _ => "protocol_failure",
    }
}

impl MoveFailureJournal {
    pub(crate) fn open(args: &Args) -> io::Result<Self> {
        let path = move_failure_path(args);
        let file = path.as_ref().map(fs::File::create).transpose()?;
        Ok(Self { path, file })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_go_error(
        &mut self,
        game_num: usize,
        ply: usize,
        engine_arm: &str,
        engine_pid: u32,
        elapsed_ms: u128,
        timeout_budget_ms: u128,
        error: &io::Error,
    ) -> io::Result<()> {
        let message: String = error.to_string().chars().take(256).collect();
        let record = serde_json::json!({
            "schema": "sekirei.match-move-failure.v1",
            "ts_ms": now_ms(),
            "game_num": game_num,
            "ply": ply,
            "engine_arm": engine_arm,
            "engine_pid": engine_pid,
            "elapsed_ms": elapsed_ms,
            "timeout_budget_ms": timeout_budget_ms,
            "error_kind": go_error_kind(error),
            "io_error_kind": format!("{:?}", error.kind()),
            "error_message": message,
        });
        if let Some(file) = &mut self.file {
            let mut line = serde_json::to_vec(&record).map_err(io::Error::other)?;
            line.push(b'\n');
            file.write_all(&line)?;
            file.sync_data()?;
        } else {
            // Runs without an artifact destination still retain a bounded
            // machine-readable record in their captured stderr stream.
            eprintln!("  [match] move failure: {record}");
        }
        Ok(())
    }
}

pub(crate) fn write_atomic(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let temporary = path.with_extension(format!(
        "{}.tmp",
        path.extension()
            .and_then(|value| value.to_str())
            .unwrap_or("file")
    ));
    let mut file = fs::File::create(&temporary)?;
    file.write_all(contents)?;
    file.sync_all()?;
    fs::rename(temporary, path)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn persist_result_snapshot(
    path: &Path,
    records: &str,
    args: &Args,
    e1_label: &str,
    e2_label: &str,
    e1_eval_file_ack: Option<&str>,
    e2_eval_file_ack: Option<&str>,
    e1_wins: u32,
    draws: u32,
    e2_wins: u32,
    game_moves: &[Vec<String>],
    game_keys: &[String],
    artifact_write_failures: &[String],
    invalid_games: &[String],
    status: &str,
) -> std::io::Result<()> {
    // Raw trials are the source of truth. Publish them before the aggregate
    // so an interruption can leave, at worst, an obviously stale summary.
    write_atomic(&path.with_extension("jsonl"), records.as_bytes())?;
    let summary = result_summary_text(
        args,
        e1_label,
        e2_label,
        e1_eval_file_ack,
        e2_eval_file_ack,
        e1_wins,
        draws,
        e2_wins,
        game_moves,
        game_keys,
        artifact_write_failures,
        invalid_games,
        status,
    );
    write_atomic(path, summary.as_bytes())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn persist_csa_manifest(
    dir: &Path,
    args: &Args,
    game_list: &[(bool, String)],
    games_completed: u32,
    csa_written: &[String],
    csa_skipped: &[String],
    status: &str,
) -> std::io::Result<()> {
    let mut manifest = serde_json::json!({
        "schema": "sekirei.selfplay-csa-manifest.v1",
        "status": status,
        "strength_claim": false,
        "start_positions": selfplay_start_positions_manifest(
            game_list,
            args.positions_file.as_deref(),
        ),
        "games_scheduled": game_list.len(),
        "games_completed": games_completed,
        "csa_games_written": csa_written,
        "csa_games_skipped": csa_skipped,
        "engine1": {"command": &args.engine1_path, "args": &args.args1, "options": &args.engine_options1},
        "engine2": {"command": &args.engine2_path, "args": &args.args2, "options": &args.engine_options2},
        "byoyomi_ms": args.byoyomi_ms,
        "max_moves": args.max_moves,
        "entering_king_rule": match args.entering_king_rule {
            EnteringKingRule::NoEnteringKing => "off",
            EnteringKingRule::CsaRule27 => "csa27",
        },
    });
    if let Some(nodes) = args.nodes_per_move {
        manifest["nodes_per_move"] = serde_json::json!(nodes);
    }
    let bytes = serde_json::to_vec_pretty(&manifest).map_err(std::io::Error::other)?;
    write_atomic(&dir.join("manifest.json"), &bytes)
}
