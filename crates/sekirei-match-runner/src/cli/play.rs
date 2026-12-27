use crate::*;

pub(crate) fn notify_gameover(
    e1: &mut UsiEngine,
    e2: &mut UsiEngine,
    outcome: Outcome,
) -> Vec<String> {
    let (e1_result, e2_result) = gameover_results(outcome);
    let mut errors = Vec::new();
    if let Err(error) = e1.end_game(e1_result) {
        errors.push(format!("e1 gameover {e1_result}: {error}"));
    }
    if let Err(error) = e2.end_game(e2_result) {
        errors.push(format!("e2 gameover {e2_result}: {error}"));
    }
    errors
}

/// Launch an engine and run its `usi`/`setoption`/`isready` handshake, or
/// return the failure after reaping the launched child. Used both for the
/// initial launch and to replace a retired engine process mid-run (see the
/// `IllegalMove`/`EngineError` handling in `main`).
pub(crate) fn launch_and_init(
    path: &str,
    args: &[String],
    options: &[String],
) -> std::io::Result<UsiEngine> {
    let mut e = UsiEngine::launch(path, args, options)?;
    if let Err(error) = e.initialize(options) {
        e.kill();
        return Err(error);
    }
    Ok(e)
}

pub(crate) fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// A protocol invariant broken badly enough that the channel state (and
/// therefore every game left in this process) can no longer be trusted --
/// e.g. the new-game barrier itself failed, or an engine sent output it
/// wasn't asked for. Exits the whole process rather than returning a normal
/// `EndReason`: nothing already scored in this invocation is discarded (the
/// caller re-launches fresh engine processes for the whole shard/pair), and
/// nothing further gets a chance to fold a distrusted line into a result.
/// Kills both engine processes first so nothing keeps running (and no
/// zombie is left) once this process exits.
pub(crate) fn fatal_protocol_error(e1: &mut UsiEngine, e2: &mut UsiEngine, detail: &str) -> ! {
    eprintln!("  [match] FATAL protocol error: {detail}");
    e1.kill();
    e2.kill();
    std::process::exit(2);
}

/// Durable evidence requested by the caller could not be committed. Do not
/// publish a scrapeable game result or continue with a shorter, apparently
/// valid sample: a strength wrapper may stop on the very next line.
pub(crate) fn fatal_evidence_error(e1: &mut UsiEngine, e2: &mut UsiEngine, detail: &str) -> ! {
    eprintln!("  [match] FATAL evidence error: {detail}");
    e1.kill();
    e2.kill();
    std::process::exit(2);
}

/// Join both opening and played moves into one USI move sequence.
/// Every caller uses the same representation for engine requests and kifu.
pub(crate) fn append_position_moves(prefix: &str, moves: &[String]) -> String {
    if moves.is_empty() {
        prefix.to_string()
    } else {
        let separator = if prefix.split_whitespace().any(|token| token == "moves") {
            " "
        } else {
            " moves "
        };
        format!("{prefix}{separator}{}", moves.join(" "))
    }
}

pub(crate) fn position_prefix(start_pos: &str) -> String {
    let position = start_pos.split_whitespace().collect::<Vec<_>>().join(" ");
    if position.split_whitespace().next() == Some("startpos") {
        format!("position {position}")
    } else {
        format!("position sfen {position}")
    }
}

pub(crate) struct Opening {
    pub(crate) command: String,
    pub(crate) board: Board,
    pub(crate) history: PositionHistory,
    // The CSA exporter replays the complete prefix from this initial board.
    pub(crate) initial_sfen: Option<String>,
    pub(crate) prefix_moves: Vec<String>,
}

/// Parse an opening once with the real repetition history, rejecting a
/// prefix that already ended rather than reviving it as a fresh SFEN.
pub(crate) fn parse_opening(start_pos: &str) -> Result<Opening, String> {
    let tokens: Vec<&str> = start_pos.split_whitespace().collect();
    let moves_index = tokens.iter().position(|token| *token == "moves");
    let base_end = moves_index.unwrap_or(tokens.len());
    let initial_sfen = if tokens.first() == Some(&"startpos") {
        if base_end != 1 {
            return Err(format!("invalid match startpos suffix: {start_pos:?}"));
        }
        None
    } else {
        if !(3..=4).contains(&base_end) {
            return Err(format!(
                "invalid match start position {start_pos:?}: expected 3 or 4 SFEN fields"
            ));
        }
        Some(tokens[..base_end].join(" "))
    };
    let mut board = match &initial_sfen {
        Some(sfen) => Board::from_sfen(sfen)
            .map_err(|error| format!("invalid match start position {start_pos:?}: {error}"))?,
        None => Board::startpos(),
    };
    let mut history = PositionHistory::initial(board.hash());
    let prefix_moves: Vec<String> = moves_index
        .map(|index| {
            tokens[index + 1..]
                .iter()
                .map(|token| (*token).to_string())
                .collect()
        })
        .unwrap_or_default();
    for (ply, move_text) in prefix_moves.iter().enumerate() {
        let mover = board.side_to_move;
        // move_from_usi validates the candidate against legal move generation.
        let mv = move_from_usi(move_text, &board)
            .map_err(|error| format!("invalid opening move at ply {}: {error}", ply + 1))?;
        board.do_move(mv);
        history.push_after_move(board.hash(), mover, is_in_check(&board, board.side_to_move));
        if let Some(outcome) = history.outcome_at_current_position() {
            return Err(format!(
                "opening prefix already ended by repetition at ply {}: {outcome:?}",
                ply + 1
            ));
        }
    }
    Ok(Opening {
        command: position_prefix(start_pos),
        board,
        history,
        initial_sfen,
        prefix_moves,
    })
}

pub(crate) fn parse_start_position(start_pos: &str) -> Result<(String, Board), String> {
    let opening = parse_opening(start_pos)?;
    Ok((opening.command, opening.board))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_game(
    e1: &mut UsiEngine,
    e2: &mut UsiEngine,
    e1_is_black: bool,
    byoyomi_ms: u64,
    fischer: Option<(u64, u64)>,
    nodes_per_move: Option<u64>,
    max_moves: usize,
    entering_king_rule: EnteringKingRule,
    start_pos: &str, // startpos or raw SFEN, each with an optional moves prefix
    game_num: usize,
    transcript: &mut Transcript,
    failures: &mut MoveFailureJournal,
) -> (Outcome, Vec<String>, EndReason) {
    let fixed_go = match nodes_per_move {
        Some(nodes) => format!("go nodes {nodes}"),
        None => format!("go byoyomi {byoyomi_ms}"),
    };
    // Remaining Fischer clock of Black and White (ms).
    let mut clocks = fischer.map(|(t, _)| [t, t]);
    // Allowance for pipe and scheduling latency before a move counts as late.
    const CLOCK_MARGIN_MS: u64 = 100;
    let mut moves: Vec<String> = Vec::new();

    // Game-boundary barrier (usinewgame -> isready -> readyok on each side)
    // -- see UsiEngine::begin_new_game's doc comment for why this isn't
    // cosmetic. Failure here means the engine is unresponsive or the
    // channel already holds something we can't account for; either way this
    // whole process's remaining games can no longer be trusted.
    if let Err(e) = e1.begin_new_game() {
        let msg = format!(
            "e1 ({}, pid {}) new-game barrier failed before game {game_num}: {e}",
            e1.name,
            e1.pid()
        );
        fatal_protocol_error(e1, e2, &msg);
    }
    if let Err(e) = e2.begin_new_game() {
        let msg = format!(
            "e2 ({}, pid {}) new-game barrier failed before game {game_num}: {e}",
            e2.name,
            e2.pid()
        );
        fatal_protocol_error(e1, e2, &msg);
    }

    // Opening files are validated before either engine starts. Keep this
    // boundary fail-closed as well: silently falling back to startpos would
    // leave the engines and the runner's legality board on different
    // positions and misreport the first move as illegal.
    let Opening {
        command: pos_prefix,
        mut board,
        history: mut position_history,
        ..
    } = parse_opening(start_pos).unwrap_or_else(|error| {
        fatal_protocol_error(e1, e2, &format!("game {game_num} cannot start: {error}"))
    });

    for ply in 0..max_moves {
        // Arbitrary SFENs may begin with White to move. Engine assignment is
        // a board-color property, not a ply-parity property.
        let e1_turn = engine1_to_move(e1_is_black, board.side_to_move);
        let mover = if e1_turn { &mut *e1 } else { &mut *e2 };
        let mover_pid = mover.pid();
        let mover_name = mover.name.clone();

        let pos_cmd = append_position_moves(&pos_prefix, &moves);
        let sfen_before = board_to_sfen(&board);
        let side_idx = usize::from(board.side_to_move != Color::Black);
        let go_cmd = match (clocks, fischer) {
            (Some([b, w]), Some(_)) if byoyomi_ms > 0 => {
                format!("go btime {b} wtime {w} byoyomi {byoyomi_ms}")
            }
            (Some([b, w]), Some((_, inc))) => {
                format!("go btime {b} wtime {w} binc {inc} winc {inc}")
            }
            _ => fixed_go.clone(),
        };
        let started = std::time::Instant::now();

        let go_result = match mover.go(&pos_cmd, &go_cmd) {
            Ok(result) => result,
            Err(e) => {
                let elapsed_ms = started.elapsed().as_millis();
                let timeout_budget_ms = response_timeout_budget(&go_cmd).as_millis();
                // Let the search actually wind down now instead of leaving
                // it running until the next game's new-game barrier aborts
                // it -- pure cleanup, begin_new_game()'s barrier is what
                // actually guarantees no stale output leaks forward.
                mover.stop();
                if let Err(write_error) = failures.record_go_error(
                    game_num,
                    ply,
                    if e1_turn { "e1" } else { "e2" },
                    mover_pid,
                    elapsed_ms,
                    timeout_budget_ms,
                    &e,
                ) {
                    fatal_evidence_error(
                        e1,
                        e2,
                        &format!(
                            "move failure journal write failed ({}): {write_error}",
                            failures.path.as_ref().unwrap().display()
                        ),
                    );
                }
                transcript.log_move(
                    game_num,
                    ply,
                    mover_pid,
                    &mover_name,
                    &sfen_before,
                    0,
                    "",
                    go_error_kind(&e),
                    None,
                );
                let outcome = if e1_turn {
                    Outcome::E2Win
                } else {
                    Outcome::E1Win
                };
                return (outcome, moves, end_reason_for_go_error(&e));
            }
        };
        if let Some(limit) = nodes_per_move
            && let Err(error) = go_result.check_node_limit(limit)
        {
            fatal_protocol_error(
                e1,
                e2,
                &format!("{mover_name} (pid {mover_pid}), game {game_num}, ply {ply}: {error}"),
            );
        }
        let mv_str = go_result.bestmove;
        let mut search_info = go_result.info;
        if nodes_per_move.is_none() {
            search_info.max_reported_nodes = None;
        }
        let elapsed_ms = started.elapsed().as_millis() as u64;
        if let (Some(c), Some((_, inc))) = (clocks.as_mut(), fischer) {
            let updated = if byoyomi_ms > 0 {
                byoyomi_clock_after_move(c[side_idx], byoyomi_ms, elapsed_ms, CLOCK_MARGIN_MS)
            } else {
                fischer_clock_after_move(c[side_idx], inc, elapsed_ms, CLOCK_MARGIN_MS)
            };
            let Some(updated_clock) = updated else {
                transcript.log_move(
                    game_num,
                    ply,
                    mover_pid,
                    &mover_name,
                    &sfen_before,
                    0,
                    &mv_str,
                    "time-loss",
                    Some(&search_info),
                );
                let outcome = if e1_turn {
                    Outcome::E2Win
                } else {
                    Outcome::E1Win
                };
                return (outcome, moves, EndReason::ClockLoss);
            };
            c[side_idx] = updated_clock;
        }

        if mv_str == "resign" {
            transcript.log_move(
                game_num,
                ply,
                mover_pid,
                &mover_name,
                &sfen_before,
                0,
                &mv_str,
                "resign",
                Some(&search_info),
            );
            let outcome = if e1_turn {
                Outcome::E2Win
            } else {
                Outcome::E1Win
            };
            return (outcome, moves, EndReason::Resign);
        }
        if mv_str == "win" {
            let has_time = match clocks {
                // A late move has already lost above.
                Some(c) => byoyomi_ms > 0 || c[side_idx] > 0,
                None => {
                    nodes_per_move.is_some()
                        || (byoyomi_ms > 0
                            && elapsed_ms <= byoyomi_ms.saturating_add(CLOCK_MARGIN_MS))
                }
            };
            let valid = has_time
                && position_history.outcome_at_current_position().is_none()
                && check_declaration(&board, entering_king_rule).eligible();
            transcript.log_move(
                game_num,
                ply,
                mover_pid,
                &mover_name,
                &sfen_before,
                0,
                &mv_str,
                if valid { "win" } else { "invalid-declaration" },
                Some(&search_info),
            );
            let outcome = match (e1_turn, valid) {
                (true, true) | (false, false) => Outcome::E1Win,
                (false, true) | (true, false) => Outcome::E2Win,
            };
            return (
                outcome,
                moves,
                if valid {
                    EndReason::Win
                } else {
                    EndReason::InvalidDeclaration
                },
            );
        }

        // Verify legality
        let legal_moves = generate_legal_moves(&mut board);
        let parsed = move_from_usi(&mv_str, &board).ok();
        let is_legal = parsed.is_some_and(|m| legal_moves.contains(&m));

        if !is_legal {
            let legal_usi: Vec<String> = legal_moves.iter().map(|&m| move_to_usi(m)).collect();
            eprintln!(
                "  [match] illegal move {mv_str:?} by {mover_name} (pid {mover_pid}) at ply {ply}, game {game_num}, ts_ms {}",
                now_ms()
            );
            eprintln!("  [match]   sfen: {sfen_before}");
            eprintln!(
                "  [match]   legal moves ({}): {}",
                legal_usi.len(),
                legal_usi.join(" ")
            );
            transcript.log_move(
                game_num,
                ply,
                mover_pid,
                &mover_name,
                &sfen_before,
                legal_usi.len(),
                &mv_str,
                "illegal",
                Some(&search_info),
            );
            let outcome = if e1_turn {
                Outcome::E2Win
            } else {
                Outcome::E1Win
            };
            return (outcome, moves, EndReason::IllegalMove);
        }

        transcript.log_move(
            game_num,
            ply,
            mover_pid,
            &mover_name,
            &sfen_before,
            legal_moves.len(),
            &mv_str,
            "ok",
            Some(&search_info),
        );

        // Anything already queued right after the one bestmove we asked for
        // is unrequested output -- the channel can no longer be trusted, so
        // this is fatal rather than a per-game result (see
        // fatal_protocol_error's doc comment).
        if let Some(stray) = mover.check_no_stray_output() {
            let msg = format!(
                "{mover_name} (pid {mover_pid}) sent unrequested output right after its bestmove at ply {ply}, game {game_num}: {stray:?}"
            );
            fatal_protocol_error(e1, e2, &msg);
        }

        // Apply move
        let mover_color = board.side_to_move;
        let mv = parsed.unwrap();
        board.do_move(mv);
        moves.push(mv_str);

        position_history.push_after_move(
            board.hash(),
            mover_color,
            is_in_check(&board, board.side_to_move),
        );
        if let Some(repetition) = position_history.outcome_at_current_position() {
            let (outcome, reason) = repetition_result(e1_is_black, repetition);
            return (outcome, moves, reason);
        }
    }

    (Outcome::Draw, moves, EndReason::MaxMoves)
}

// ---- Opening positions ----

pub(crate) fn load_positions(path: &Path) -> Result<Vec<String>, String> {
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("cannot read opening file {}: {error}", path.display()))?;
    let mut positions = Vec::new();
    for (index, line) in contents.lines().enumerate() {
        let sfen = line.trim();
        if sfen.is_empty() || sfen.starts_with('#') {
            continue;
        }
        parse_start_position(sfen).map_err(|error| {
            format!(
                "invalid start position in {} at line {}: {error}",
                path.display(),
                index + 1
            )
        })?;
        positions.push(sfen.to_string());
    }
    if positions.is_empty() {
        return Err(format!(
            "opening file contains no SFEN positions: {}",
            path.display()
        ));
    }
    Ok(positions)
}

pub(crate) fn run_validate_positions(args: &[String]) {
    if args.len() != 1 {
        eprintln!("usage: sekirei-match validate-positions <opening-file>");
        std::process::exit(2);
    }
    match load_positions(Path::new(&args[0])) {
        Ok(positions) => println!("{{\"status\":\"valid\",\"positions\":{}}}", positions.len()),
        Err(error) => {
            eprintln!("invalid opening positions: {error}");
            std::process::exit(1);
        }
    }
}

/// Simple LCG for deterministic random selection (no rand crate dependency).
pub(crate) struct Lcg(pub(crate) u64);
impl Lcg {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    pub(crate) fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.next() as usize) % (i + 1);
            items.swap(i, j);
        }
    }
}

/// Builds the ordered `(e1_is_black, start_position)` list for every game in
/// the match. In `--games-per-position` (cover-all) mode, the `gpp` games
/// for a given position are consecutive with alternating colors -- this
/// balances color assignment per position without needing any per-pair
/// statistical reduction (see the removed `pair_id` note below).
pub(crate) fn build_game_list(
    positions: &[String],
    games_per_position: Option<usize>,
    games: usize,
    rng: &mut Lcg,
) -> Vec<(bool, String)> {
    if let Some(gpp) = games_per_position {
        let pos_list: Vec<String> = if positions.is_empty() {
            vec!["startpos".to_string()]
        } else {
            positions.to_vec()
        };
        pos_list
            .into_iter()
            .flat_map(|pos| (0..gpp).map(move |g| (g % 2 == 0, pos.clone())))
            .collect()
    } else {
        let pos_list: Vec<String> = if positions.is_empty() {
            vec!["startpos".to_string()]
        } else {
            positions.to_vec()
        };
        let mut game_list = Vec::with_capacity(games);
        while game_list.len() < games {
            let mut indices: Vec<usize> = (0..pos_list.len()).collect();
            rng.shuffle(&mut indices);
            for index in indices {
                // Exhaust every opening/color condition once before any is
                // reused. This avoids random-with-replacement duplication and
                // keeps deterministic data collection color-balanced.
                for e1_is_black in [true, false] {
                    if game_list.len() == games {
                        break;
                    }
                    game_list.push((e1_is_black, pos_list[index].clone()));
                }
            }
        }
        game_list
    }
}

/// Groups consecutive games within a `--games-per-position` block into
/// same-position/opposite-color pairs, for the `id` field
/// (`--paired-by-id`). `game_num` is 1-indexed. Pairs never straddle a
/// position boundary: within a `games_per_position`-sized block, offsets
/// `0,1 -> pair 0`, `2,3 -> pair 1`, ...; an odd `games_per_position` leaves
/// the last game in each block unpaired (its own singleton id), which
/// `OutcomeCollector` already tallies as an ordinary unpaired observation.
///
/// Reintroduced 2026-07-12 (an earlier version existed here, removed
/// 2026-07-09 when `paired_by_id` looked like a net loss -- see
/// the sequential gate's history for why that conclusion didn't generalize:
/// it was specific to the CI/Wilson metric path, not SPRT/Trinomial).
pub(crate) fn pair_id(game_num: usize, games_per_position: usize) -> String {
    let idx = game_num - 1;
    let block = idx / games_per_position;
    let within_block = idx % games_per_position;
    let pair_in_block = within_block / 2;
    format!("pos{block}_pair{pair_in_block}")
}

// ---- Main ----

// ---- gate subcommand ----
