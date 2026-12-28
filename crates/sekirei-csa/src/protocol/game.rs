//! One game on an established connection: the Game_Summary handshake and the
//! two halves of the move loop.

use super::*;

/// What the server announced before `START`.
pub(super) struct GameHeader {
    pub(super) our_color: Color,
    pub(super) game_id: String,
    pub(super) black_player: Option<String>,
    pub(super) white_player: Option<String>,
    pub(super) time_control: ParsedTimeControl,
    pub(super) opponent_time_control: ParsedTimeControl,
    pub(super) max_moves: Option<usize>,
    pub(super) position_lines: Vec<String>,
}

/// The state of the game in progress.
pub(super) struct Game {
    pub(super) our_color: Color,
    pub(super) board: Board,
    pub(super) position_history: PositionHistory,
    pub(super) ply_count: usize,
    pub(super) ply_limit: usize,
    pub(super) max_moves: Option<usize>,
    pub(super) record: Option<GameRecord>,
    pub(super) ponder_hit: Option<(Instant, ponder::Ponder)>,
    pub(super) time_left_ms: u64,
    /// Time we have consumed in this game.
    pub(super) used_ms: u64,
    pub(super) increment_or_byoyomi_ms: u64,
    pub(super) is_fischer: bool,
    pub(super) unit_ms: u64,
    pub(super) opponent_time_left_ms: u64,
    pub(super) opponent_used_ms: u64,
    pub(super) opponent_period_ms: u64,
    pub(super) opponent_fischer_increment: Option<u64>,
    pub(super) opponent_unit_ms: u64,
    pub(super) resigned: bool,
    pub(super) declared: bool,
    pub(super) pending_kachi_event: bool,
    /// The server has replied to a `--probe-link` LF in this game.
    pub(super) probe_answered: bool,
}

impl CsaClient {
    /// Reads the game header until `START`, agreeing to a valid summary.
    /// `None` means the game was abandoned.
    pub(super) fn receive_game_header(&mut self) -> io::Result<Option<GameHeader>> {
        // Read game header until START
        let mut our_color: Option<Color> = None;
        let mut game_summary_id = String::new();
        let mut black_player: Option<String> = None;
        let mut white_player: Option<String> = None;
        // Parse time control from Game_Summary (authoritative over game_id heuristics)
        let mut time_control = CsaTimeControlSet::default();
        let mut parsed_time_control = ParsedTimeControl::default();
        let mut opponent_time_control = ParsedTimeControl::default();
        let mut summary_validated = false;
        // `Max_Moves:N` (CSA protocol 1.2.1): the game is a draw after ply N.
        let mut max_moves: Option<usize> = None;
        let mut in_position = false;
        let mut position_lines = Vec::new();
        let mut header_started = false;
        let between_game_window = BetweenGameReceiveWindow::new(BETWEEN_GAME_READ_TIMEOUT);
        self.status_details.between_game_wait_started_ms = Some(between_game_window.started_ms);
        self.status_details.between_game_receive_deadline_ms = Some(
            between_game_window
                .started_ms
                .saturating_add(between_game_window.duration.as_millis()),
        );
        self.status_details.between_game_receive_poll_count = 0;
        self.status_details
            .between_game_receive_last_poll_error_kind = None;
        self.status_details.between_game_receive_last_poll_os_error = None;
        self.status_details.between_game_receive_error_kind = None;
        self.status_details.between_game_receive_os_error = None;
        self.status_details.between_game_receive_idle_ms = None;
        self.status_details.between_game_receive_partial_line_bytes = None;
        self.emit_status(Some("between_game_wait_started"));

        loop {
            let line = if header_started {
                self.reader.set_read_timeout(BETWEEN_GAME_READ_TIMEOUT)?;
                self.recv()?
            } else {
                self.recv_between_games(&between_game_window, BETWEEN_GAME_READ_POLL)?
            };
            if line.is_empty() {
                // A keep-alive LF is not the start of the next header.
                continue;
            }
            if let Some(rejected) = line.strip_prefix("REJECT:") {
                let rejected_id = rejected.split_once(" by ").map_or(rejected, |(id, _)| id);
                if !summary_validated || rejected_id != game_summary_id {
                    self.stop_for_protocol_error("unexpected_game_reject");
                    return Ok(None);
                }
                self.status_details.active_game_id = None;
                self.saw_game_reject = true;
                self.set_status("waiting_for_game", Some("game_rejected"));
                return Ok(None);
            }
            if line.starts_with('#') {
                let delayed_result = parse_game_end(&line);
                if !header_started
                    && self.awaiting_aborted_game_result
                    && delayed_result != GameResult::Aborted
                {
                    sekirei_core::elog!("[csa] consumed trailing result for aborted game: {line}");
                    self.awaiting_aborted_game_result = false;
                    continue;
                }
                sekirei_core::elog!("[csa] unexpected terminal before START: {line}");
                self.stop_for_protocol_error("unexpected_terminal_before_game");
                return Ok(None);
            }
            // Once any part of the next header arrives, a later terminal can
            // no longer be associated safely with the preceding game.
            header_started = true;
            self.awaiting_aborted_game_result = false;
            if let Some(rest) = line.strip_prefix("Game_ID:") {
                if !game_summary_id.is_empty() {
                    sekirei_core::elog!("[csa] duplicate Game_ID field");
                    self.stop_for_protocol_error("invalid_game_summary");
                    return Ok(None);
                }
                game_summary_id = rest.to_string();
                self.status_details.active_game_id = Some(game_summary_id.clone());
            } else if let Some(value) = line.strip_prefix("Your_Turn:") {
                let color = match parse_our_color(value) {
                    Ok(color) => color,
                    Err(_) => {
                        sekirei_core::elog!("[csa] invalid Your_Turn field: {line}");
                        self.stop_for_protocol_error("invalid_game_summary");
                        return Ok(None);
                    }
                };
                if our_color.replace(color).is_some() {
                    sekirei_core::elog!("[csa] duplicate Your_Turn field");
                    self.stop_for_protocol_error("invalid_game_summary");
                    return Ok(None);
                }
            } else if let Some(value) = line.strip_prefix("Max_Moves:") {
                match parse_max_moves(value) {
                    Some(parsed) if max_moves.is_none() && !summary_validated => {
                        max_moves = parsed;
                    }
                    _ => {
                        sekirei_core::elog!("[csa] invalid Max_Moves field: {line}");
                        self.stop_for_protocol_error("invalid_game_summary");
                        return Ok(None);
                    }
                }
            } else if let Some(rest) = line.strip_prefix("Name+:") {
                black_player = Some(rest.to_string());
            } else if let Some(rest) = line.strip_prefix("Name-:") {
                white_player = Some(rest.to_string());
            } else if CsaTimeControlSet::is_time_line(&line) {
                if summary_validated {
                    sekirei_core::elog!("[csa] time control field appeared after END Game_Summary");
                    self.stop_for_protocol_error("invalid_game_summary");
                    return Ok(None);
                }
                let result = time_control.apply(&line);
                if let Err(error) = result {
                    sekirei_core::elog!("[csa] invalid time control: {error}");
                    self.stop_for_protocol_error("invalid_game_summary");
                    return Ok(None);
                }
            } else if line == "END Game_Summary" {
                if game_summary_id.is_empty() || our_color.is_none() || summary_validated {
                    sekirei_core::elog!("[csa] Game_Summary is missing Game_ID or Your_Turn");
                    self.stop_for_protocol_error("invalid_game_summary");
                    return Ok(None);
                }
                opponent_time_control = match time_control
                    .clone()
                    .finish(our_color.expect("validated Your_Turn").flip())
                {
                    Ok(control) => control,
                    Err(error) => {
                        sekirei_core::elog!("[csa] invalid opponent time control: {error}");
                        self.stop_for_protocol_error("invalid_game_summary");
                        return Ok(None);
                    }
                };
                parsed_time_control = match std::mem::take(&mut time_control)
                    .finish(our_color.expect("validated Your_Turn"))
                {
                    Ok(control) => control,
                    Err(error) => {
                        sekirei_core::elog!("[csa] invalid time control: {error}");
                        self.stop_for_protocol_error("invalid_game_summary");
                        return Ok(None);
                    }
                };
                summary_validated = true;
                self.send(&self.config.dialect.agree(&game_summary_id))?;
            } else if let Some(start_id) = line.strip_prefix("START:") {
                if !summary_validated || start_id != game_summary_id {
                    sekirei_core::elog!(
                        "[csa] START does not match validated Game_Summary: {start_id:?}"
                    );
                    self.stop_for_protocol_error("invalid_game_summary");
                    return Ok(None);
                }
                break;
            } else if line == "BEGIN Position" {
                in_position = true;
            } else if line == "END Position" {
                in_position = false;
            } else if in_position {
                if position_lines.len() >= MAX_POSITION_LINES {
                    sekirei_core::elog!("[csa] position block is too long");
                    self.stop_for_protocol_error("invalid_game_summary");
                    return Ok(None);
                }
                position_lines.push(line);
            }
        }

        Ok(Some(GameHeader {
            our_color: our_color.expect("validated Game_Summary has Your_Turn"),
            game_id: game_summary_id,
            black_player,
            white_player,
            time_control: parsed_time_control,
            opponent_time_control,
            max_moves,
            position_lines,
        }))
    }

    /// Our move: search, send it and read the server's echo. `Some` ends the
    /// game.
    pub(super) fn play_our_turn(&mut self, game: &mut Game) -> io::Result<Option<GameResult>> {
        let our_color = game.our_color;
        let max_moves = game.max_moves;
        let increment_or_byoyomi_ms = game.increment_or_byoyomi_ms;
        let is_fischer = game.is_fischer;
        let unit_ms = game.unit_ms;
        let record = &mut game.record;
        // Our turn — search and send
        // Preserve the pre-move position for the sidecar. `think_and_send`
        // applies the selected move to `board` before returning.
        let analysis_board = self
            .config
            .analysis_dir
            .as_ref()
            .map(|_| game.board.clone());
        let result = self.think_and_send(
            &mut game.board,
            &mut game.position_history,
            our_color,
            game.time_left_ms,
            increment_or_byoyomi_ms,
            is_fischer,
            our_moves_left(max_moves, game.ply_count),
            game.ponder_hit.take(),
        )?;
        if let (Some(record), Some(analysis_board)) = (record.as_mut(), analysis_board) {
            record.append_analysis(&analysis_board, our_color, &result);
        }
        if record.as_ref().is_some_and(|record| !record.healthy()) {
            sekirei_core::elog!("[csa] aborting game: analysis record write failed");
            self.set_status("client_error", Some("analysis_record_write_failed"));
            return Ok(Some(GameResult::Aborted));
        }
        if result.declared_win {
            if let Some(record) = record.as_mut() {
                let side = if our_color == Color::Black {
                    "black"
                } else {
                    "white"
                };
                record.append(&format!("'sekirei_kachi_turn: {side}"));
            }
            if record.as_ref().is_some_and(|record| !record.healthy()) {
                sekirei_core::elog!("[csa] aborting game: declaration record write failed");
                return Ok(Some(GameResult::Aborted));
            }
            // The server, not the local board check, decides the result.
            game.declared = true;
        } else if result.move_made.is_some() {
            advance_tournament_ply(&mut game.ply_count, game.ply_limit)
                .expect("our move is guarded by the tournament ply boundary");
            // Read T{units} from the server echo and debit our clock.
            let mut our_move_recorded = false;
            let mut our_used_units: Option<u64> = None;
            let echo_window = self.active_receive_window(OWN_MOVE_ECHO_DEADLINE);
            loop {
                let t_line = self.recv_active("own_move_echo_or_result", &echo_window, None)?;
                if t_line.is_empty() {
                    // A keep-alive LF is not the echo of our move.
                    continue;
                }
                if is_adjudication_marker(&t_line) {
                    if let Some(record) = record.as_mut() {
                        if !our_move_recorded && let Some(csa_move) = result.csa_move.as_deref() {
                            record.append(csa_move);
                            our_move_recorded = true;
                        }
                        record.append(&t_line);
                        if !record.healthy() {
                            sekirei_core::elog!(
                                "[csa] aborting game: terminal record write failed"
                            );
                            return Ok(Some(GameResult::Aborted));
                        }
                    }
                    continue;
                }
                if t_line.starts_with('#') {
                    // A server may omit the time echo when the move
                    // ends the game. Do not consume the terminal
                    // result and then wait for a second one.
                    let terminal = parse_game_end(&t_line);
                    self.awaiting_aborted_game_result = terminal == GameResult::Aborted;
                    if let Some(record) = record.as_mut() {
                        if !our_move_recorded && let Some(csa_move) = result.csa_move.as_deref() {
                            record.append(csa_move);
                        }
                        if game.pending_kachi_event {
                            if terminal != GameResult::Win {
                                record.append("'sekirei_kachi_turn: unknown");
                            }
                            record.append("%KACHI");
                        }
                        record.append(&t_line);
                        record.finish_with_result(terminal);
                        if !record.healthy() {
                            return Ok(Some(GameResult::Aborted));
                        }
                    }
                    return Ok(Some(terminal));
                }
                if t_line.starts_with('%') {
                    if is_kachi_event(&t_line) {
                        game.pending_kachi_event = true;
                    } else if let Some(record) = record.as_mut() {
                        record.append(&t_line);
                        if !record.healthy() {
                            sekirei_core::elog!("[csa] aborting game: event record write failed");
                            return Ok(Some(GameResult::Aborted));
                        }
                    }
                    continue;
                }
                if let Some(used_units) = parse_time_from_echo(&t_line) {
                    let Some((remaining_ms, used_ms)) = clock_after_echo(
                        game.time_left_ms,
                        is_fischer.then_some(increment_or_byoyomi_ms),
                        used_units,
                        unit_ms,
                    ) else {
                        self.stop_for_protocol_error("invalid_time_echo");
                        return Ok(Some(GameResult::Aborted));
                    };
                    game.time_left_ms = remaining_ms;
                    game.used_ms = game.used_ms.saturating_add(used_ms);
                    our_used_units = Some(used_units);
                    sekirei_core::elog!(
                        "[csa] used {}ms, remaining {}s",
                        used_ms,
                        game.time_left_ms / 1000
                    );
                    display_position(
                        &game.board,
                        game.ply_count,
                        our_color,
                        SideClock {
                            left_ms: game.time_left_ms,
                            used_ms: game.used_ms,
                        },
                        SideClock {
                            left_ms: game.opponent_time_left_ms,
                            used_ms: game.opponent_used_ms,
                        },
                    );
                } else if t_line
                    .rsplit(',')
                    .next()
                    .is_some_and(|field| field.starts_with('T'))
                {
                    sekirei_core::elog!("[csa] invalid time echo: {t_line}");
                    self.stop_for_protocol_error("invalid_time_echo");
                    return Ok(Some(GameResult::Aborted));
                }
                break;
            }
            if let Some(record) = record.as_mut()
                && !our_move_recorded
                && let Some(csa_move) = result.csa_move.as_deref()
            {
                // Keep each move's consumed time (`+7776FU,T3`), as the
                // tournament rules require a move and time log.
                match our_used_units {
                    Some(units) => record.append(&format!("{csa_move},T{units}")),
                    None => record.append(csa_move),
                }
            }
            if record.as_ref().is_some_and(|record| !record.healthy()) {
                sekirei_core::elog!("[csa] aborting game: move record write failed");
                return Ok(Some(GameResult::Aborted));
            }
        } else {
            if let Some(record) = record.as_mut() {
                record.append("%TORYO");
            }
            if record.as_ref().is_some_and(|record| !record.healthy()) {
                sekirei_core::elog!("[csa] aborting game: resignation record write failed");
                return Ok(Some(GameResult::Aborted));
            }
            // %TORYO sent — wait for server's #LOSE so the buffer is clean
            game.resigned = true;
        }
        Ok(None)
    }

    /// The opponent's move (or draining after we resigned or declared). `Some`
    /// ends the game.
    pub(super) fn play_opponent_turn(&mut self, game: &mut Game) -> io::Result<Option<GameResult>> {
        let our_color = game.our_color;
        let opponent_period_ms = game.opponent_period_ms;
        let opponent_fischer_increment = game.opponent_fischer_increment;
        let opponent_unit_ms = game.opponent_unit_ms;
        let record = &mut game.record;
        // Opponent's turn (or post-resign drain) — wait for move or result
        // Transfer a matching search. All other exits cancel and join it.
        let mut ponder = self
            .ponderer
            .as_mut()
            .filter(|_| !game.resigned && !game.declared && game.ply_count < game.ply_limit)
            .map(|p| {
                ponder::Ponder::start(
                    &p.searcher,
                    &game.board,
                    &game.position_history,
                    p.predicted.take(),
                    self.config.max_depth,
                )
            });
        let mut awaiting_opponent_adjudication = None;
        let opponent_window = self.active_receive_window(opponent_receive_deadline(
            game.opponent_time_left_ms,
            opponent_period_ms,
        ));
        let mut probe = self
            .config
            .link_probe
            .map(|timing| LinkProbe::new(timing, &mut game.probe_answered));
        loop {
            let received =
                self.recv_active("opponent_move_or_result", &opponent_window, probe.as_mut());
            let line = match received {
                Ok(line) => line,
                Err(_)
                    if awaiting_opponent_adjudication.is_some()
                        && !matches!(
                            self.status_details.terminal_stop_reason.as_deref(),
                            Some("active_receive_deadline" | "link_probe_unanswered")
                        ) =>
                {
                    self.stop_for_protocol_error(
                        awaiting_opponent_adjudication.expect("checked above"),
                    );
                    return Ok(Some(GameResult::Aborted));
                }
                Err(error) => return Err(error),
            };
            match classify_server_line(&line) {
                ServerLine::Terminal(result) => {
                    // Reason markers precede the server's decisive
                    // #WIN/#LOSE/#DRAW/#CENSORED result.
                    if is_adjudication_marker(&line) {
                        if let Some(record) = record.as_mut() {
                            record.append(&line);
                        }
                        if record.as_ref().is_some_and(|record| !record.healthy()) {
                            sekirei_core::elog!(
                                "[csa] aborting game: terminal record write failed"
                            );
                            return Ok(Some(GameResult::Aborted));
                        }
                        continue;
                    }
                    self.awaiting_aborted_game_result = result == GameResult::Aborted;
                    if let Some(record) = record.as_mut() {
                        if game.declared && result == GameResult::Win {
                            record.append("%KACHI");
                        } else if game.pending_kachi_event {
                            match attribute_server_kachi(
                                &game.board,
                                our_color,
                                result,
                                game.resigned,
                            ) {
                                KachiAttribution::InTurn(side) => {
                                    let side = if side == Color::Black {
                                        "black"
                                    } else {
                                        "white"
                                    };
                                    record.append(&format!("'sekirei_kachi_turn: {side}"));
                                }
                                KachiAttribution::AfterOwnMove => {}
                                KachiAttribution::Unknown => {
                                    record.append("'sekirei_kachi_turn: unknown")
                                }
                            }
                            record.append("%KACHI");
                        }
                        record.append(&line);
                        if !record.healthy() {
                            sekirei_core::elog!(
                                "[csa] aborting game: terminal record write failed"
                            );
                            return Ok(Some(GameResult::Aborted));
                        }
                        record.finish_with_result(result);
                        if record.healthy() {
                            return Ok(Some(result));
                        }
                        sekirei_core::elog!(
                            "[csa] terminal record is incomplete; returning aborted"
                        );
                        return Ok(Some(GameResult::Aborted));
                    }
                    return Ok(Some(result));
                }
                ServerLine::Move(move_line)
                    if !game.resigned
                        && !game.declared
                        && !game.pending_kachi_event
                        && awaiting_opponent_adjudication.is_none() =>
                {
                    // The real clock starts at the opponent's move, before
                    // parsing, updating the game record or displaying it.
                    let received_at = Instant::now();
                    if let Err(error) = advance_tournament_ply(&mut game.ply_count, game.ply_limit)
                    {
                        sekirei_core::elog!("[csa] {error}");
                        self.stop_for_protocol_error("move_after_max_ply");
                        return Ok(Some(GameResult::Aborted));
                    }
                    let bare_move = match bare_server_move(move_line) {
                        Some(token) => token,
                        None => {
                            sekirei_core::elog!("[csa] malformed opponent move: {line}");
                            awaiting_opponent_adjudication = Some("unparseable_server_move");
                            self.emit_status(Some("awaiting_server_adjudication"));
                            continue;
                        }
                    };
                    let Some(m) = csa_to_move(&mut game.board, bare_move) else {
                        sekirei_core::elog!("[csa] illegal opponent move: {line}");
                        awaiting_opponent_adjudication = Some("illegal_server_move");
                        self.emit_status(Some("awaiting_server_adjudication"));
                        continue;
                    };
                    if let Some(record) = record.as_mut() {
                        match parse_time_from_echo(&line) {
                            Some(units) => record.append(&format!("{bare_move},T{units}")),
                            None => record.append(bare_move),
                        }
                        if !record.healthy() {
                            sekirei_core::elog!(
                                "[csa] aborting game: opponent move record write failed"
                            );
                            return Ok(Some(GameResult::Aborted));
                        }
                    }
                    do_move_with_history(&mut game.board, &mut game.position_history, m);
                    if let Some(used_units) = parse_time_from_echo(&line) {
                        let Some((remaining_ms, used_ms)) = clock_after_echo(
                            game.opponent_time_left_ms,
                            opponent_fischer_increment,
                            used_units,
                            opponent_unit_ms,
                        ) else {
                            self.stop_for_protocol_error("invalid_time_echo");
                            return Ok(Some(GameResult::Aborted));
                        };
                        game.opponent_time_left_ms = remaining_ms;
                        game.opponent_used_ms = game.opponent_used_ms.saturating_add(used_ms);
                    }
                    display_position(
                        &game.board,
                        game.position_history.entries().len() - 1,
                        our_color,
                        SideClock {
                            left_ms: game.time_left_ms,
                            used_ms: game.used_ms,
                        },
                        SideClock {
                            left_ms: game.opponent_time_left_ms,
                            used_ms: game.opponent_used_ms,
                        },
                    );
                    self.status_details.last_opponent_move_ms = Some(current_timestamp_ms());
                    self.emit_status(Some("opponent_move"));
                    if game.ply_count < TOURNAMENT_MAX_PLIES
                        && ponder.as_ref().is_some_and(|search| search.matches(m))
                    {
                        game.ponder_hit = ponder.take().map(|search| (received_at, search));
                    }
                    break;
                }
                ServerLine::Move(_) if game.declared || game.pending_kachi_event => {
                    self.stop_for_protocol_error("move_after_kachi_event");
                    return Ok(Some(GameResult::Aborted));
                }
                ServerLine::Move(_) if awaiting_opponent_adjudication.is_some() => {
                    self.stop_for_protocol_error("move_before_server_adjudication");
                    return Ok(Some(GameResult::Aborted));
                }
                ServerLine::Event(event) => {
                    if is_kachi_event(event) {
                        game.pending_kachi_event = true;
                    } else if let Some(record) = record.as_mut() {
                        record.append(event);
                        if !record.healthy() {
                            sekirei_core::elog!("[csa] aborting game: event record write failed");
                            return Ok(Some(GameResult::Aborted));
                        }
                    }
                }
                ServerLine::Time | ServerLine::Other | ServerLine::Move(_) => {
                    // Time lines, already-resigned moves, and other noise are skipped.
                }
            }
        }
        Ok(None)
    }
}
