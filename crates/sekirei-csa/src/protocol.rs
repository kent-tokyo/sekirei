//! CSA v2.2 TCP protocol client for floodgate.
//!
//! Protocol flow:
//!   1. LOGIN {user} {password}
//!   2. %%GAME {game_id} * (Floodgate only; skipped with `--protocol csa`)
//!   3. BEGIN → position lines → START
//!   4. Game loop: recv opponent's move / send our move / recv time
//!   5. #WIN / #LOSE / #DRAW / #CHUDAN → game over
//!   6. END → back to step 2 (if --loop)

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use std::time::{SystemTime, UNIX_EPOCH};

use sekirei_core::{
    board::Board,
    color::Color,
    entering_king::{EnteringKingRule, check_declaration},
    lazy_smp::{LAZY_DEFAULT_FLAGS, LazySmpSearcher},
    search::{AbortDeadline, SearchConfig, SearchInfo, Searcher},
    sfen::{PositionHistory, board_to_sfen},
    time_budget::{
        clock_limits, csa_fischer_bank_reserve_budget_ms,
        csa_legacy_budget_ms as csa_think_budget_ms,
    },
    tt::Tt,
};

use crate::moves::{
    base_board_from_csa_position, csa_to_move, do_move_with_history, is_csa_move_token,
    move_to_csa, position_with_history_from_csa_position,
};

mod config;
mod framing;
mod game;
mod ponder;
mod records;
mod server;
mod status;
mod time_control;
pub(crate) use config::*;
pub(crate) use records::*;
pub(crate) use server::*;
pub(crate) use status::*;

use framing::CsaLineReader;
use game::{Game, GameHeader};
use time_control::{CsaTimeControlSet, ParsedTimeControl};

const TOURNAMENT_MAX_PLIES: usize = 512;
// Floodgate pairs at :00 and :30. Span two slots even when the first is skipped,
// then allow ten minutes for a delayed server response before stopping the run.
const BETWEEN_GAME_READ_TIMEOUT: Duration = Duration::from_secs(70 * 60);
// Keep the supervisor's 120-second status freshness window valid while idle.
const BETWEEN_GAME_READ_POLL: Duration = Duration::from_secs(30);
const DEFAULT_ACTIVE_READ_POLL: Duration = Duration::from_secs(20);
/// Give up on an unanswered connection attempt instead of the OS default,
/// which exceeds a minute.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const OWN_MOVE_ECHO_DEADLINE: Duration = Duration::from_secs(2 * 60);

fn connect(server: &str, port: u16) -> io::Result<TcpStream> {
    let mut last_error = None;
    for address in (server, port).to_socket_addrs()? {
        match TcpStream::connect_timeout(&address, CONNECT_TIMEOUT) {
            Ok(stream) => {
                // The server clock runs until a move's final LF arrives.
                stream.set_nodelay(true)?;
                return Ok(stream);
            }
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.unwrap_or_else(|| io::Error::other("server name has no address")))
}

fn opponent_receive_deadline(main_ms: u64, period_ms: u64) -> Duration {
    // This is a silence-detection bound, not an opponent clock adjudication.
    // A Fischer bank can grow, so use twice the initial budget plus grace.
    let milliseconds = main_ms
        .saturating_mul(2)
        .saturating_add(period_ms.saturating_mul(2))
        .saturating_add(2 * 60_000)
        .clamp(5 * 60_000, 40 * 60_000);
    Duration::from_millis(milliseconds)
}

fn should_declare(
    board: &Board,
    position_history: &PositionHistory,
    rule: EnteringKingRule,
    time_left_ms: u64,
    period_ms: u64,
) -> bool {
    (time_left_ms > 0 || period_ms > 0)
        && position_history.outcome_at_current_position().is_none()
        && check_declaration(board, rule).eligible()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KachiAttribution {
    InTurn(Color),
    AfterOwnMove,
    Unknown,
}

fn attribute_server_kachi(
    board: &Board,
    our_color: Color,
    result: GameResult,
    resigned: bool,
) -> KachiAttribution {
    if result == GameResult::Lose
        && board.side_to_move == our_color.flip()
        && check_declaration(board, EnteringKingRule::CsaRule27).eligible()
    {
        KachiAttribution::InTurn(board.side_to_move)
    } else if result == GameResult::Win && !resigned && board.side_to_move == our_color.flip() {
        KachiAttribution::AfterOwnMove
    } else {
        KachiAttribution::Unknown
    }
}

struct ActiveReceiveWindow {
    started: Instant,
    started_ms: u128,
    duration: Duration,
}

/// Stop-and-wait probe of the connection during one opponent turn. A new LF is
/// sent only after a line has arrived since the last one, so a delayed network
/// never delivers two close together.
struct LinkProbe<'a> {
    timing: LinkProbeTiming,
    heard: Instant,
    sent: Option<Instant>,
    /// Whether this server has replied to a probe in this game. Silence only
    /// means a dead connection for a server that does.
    answered: &'a mut bool,
}

impl<'a> LinkProbe<'a> {
    fn new(timing: LinkProbeTiming, answered: &'a mut bool) -> Self {
        Self {
            timing,
            heard: Instant::now(),
            sent: None,
            answered,
        }
    }

    fn line_received(&mut self, line: &str) {
        self.heard = Instant::now();
        if line.is_empty() && self.sent.is_some() {
            *self.answered = true;
            self.sent = None;
        } else if self.sent.is_some() {
            self.sent = Some(self.heard);
        }
    }

    /// Time until the next probe action, if one is due at all.
    fn next_wait(&self) -> Option<Duration> {
        match self.sent {
            None => Some(self.timing.silence.saturating_sub(self.heard.elapsed())),
            Some(sent) if *self.answered => Some(self.timing.reply.saturating_sub(sent.elapsed())),
            Some(_) => None,
        }
    }
}

struct BetweenGameReceiveWindow {
    started: Instant,
    started_ms: u128,
    duration: Duration,
}

impl BetweenGameReceiveWindow {
    fn new(duration: Duration) -> Self {
        Self {
            started: Instant::now(),
            started_ms: current_timestamp_ms(),
            duration,
        }
    }

    fn deadline(&self) -> Instant {
        self.started + self.duration
    }
}

impl ActiveReceiveWindow {
    fn new(duration: Duration) -> Self {
        Self {
            started: Instant::now(),
            started_ms: current_timestamp_ms(),
            duration,
        }
    }

    fn deadline(&self) -> Instant {
        self.started + self.duration
    }
}

fn parse_our_color(value: &str) -> io::Result<Color> {
    match value {
        "+" => Ok(Color::Black),
        "-" => Ok(Color::White),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Your_Turn must be '+' or '-'",
        )),
    }
}

fn tournament_ply_limit(max_moves: Option<usize>) -> usize {
    max_moves
        .unwrap_or(TOURNAMENT_MAX_PLIES)
        .min(TOURNAMENT_MAX_PLIES)
}

fn advance_tournament_ply(ply_count: &mut usize, ply_limit: usize) -> io::Result<()> {
    if *ply_count >= ply_limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("server supplied a move beyond the {ply_limit}-ply tournament boundary"),
        ));
    }
    *ply_count += 1;
    Ok(())
}

// ---- Public config ----

struct Ponderer {
    searcher: Arc<LazySmpSearcher>,
    /// The opponent's reply expected by the last search.
    predicted: Option<sekirei_core::mv::Move>,
}

/// The pondering searcher: the game move's one when there is one, so that both
/// share move-ordering history, else a single worker on the same table.
fn ponderer(tt: &Arc<Tt>, lazy: Option<&Arc<LazySmpSearcher>>, hash_mb: usize) -> Ponderer {
    let searcher = lazy.map(Arc::clone).unwrap_or_else(|| {
        Arc::new(LazySmpSearcher::with_flags_and_hash_mb(
            tt.clone(),
            1,
            LAZY_DEFAULT_FLAGS,
            hash_mb,
        ))
    });
    Ponderer {
        searcher,
        predicted: None,
    }
}

/// Lazy SMP over `tt` when there is more than one worker, else `None`.
fn lazy_searcher(tt: &Arc<Tt>, workers: usize, hash_mb: usize) -> Option<LazySmpSearcher> {
    (workers > 1).then(|| {
        LazySmpSearcher::with_flags_and_hash_mb(tt.clone(), workers, LAZY_DEFAULT_FLAGS, hash_mb)
    })
}

pub struct CsaClient {
    reader: CsaLineReader<TcpStream>,
    writer: TcpStream,
    searcher: Searcher,
    /// Parallel search used for the game move when more than one Rayon worker
    /// is configured. `Searcher` alone reads the tree below the root on one
    /// thread.
    lazy: Option<Arc<LazySmpSearcher>>,
    /// Present with `--ponder`: the searcher used on the opponent's time.
    ponderer: Option<Ponderer>,
    config: Config,
    status_state: &'static str,
    status_event: Option<String>,
    status_details: RuntimeStatusDetails,
    /// A server may report an abort reason (for example `#TIME_UP`) before the
    /// decisive result for the same game.  Permit exactly one such result at
    /// the boundary before the next `Game_Summary`, then return to the normal
    /// fail-closed protocol handling.
    awaiting_aborted_game_result: bool,
    /// Floodgate closes the socket after `REJECT`; a reconnect is then safe
    /// even though no game was completed on this connection.
    saw_game_reject: bool,
}

impl CsaClient {
    /// Connect while preserving the process-wide completed-attempt count in
    /// the durable runtime status across reconnects.
    pub fn connect_with_progress(config: Config, completed_attempts: u32) -> io::Result<Self> {
        let addr = format!("{}:{}", config.server, config.port);
        sekirei_core::elog!("[csa] connecting to {addr}");
        write_runtime_status_progress(&config, "connecting", None, completed_attempts, None);
        let stream = connect(&config.server, config.port)?;
        // The inter-game wait may span a skipped pairing slot. Active reads use short
        // diagnostic ticks and a separate absolute deadline after START.
        stream.set_read_timeout(Some(BETWEEN_GAME_READ_TIMEOUT))?;

        let writer = stream.try_clone()?;
        let reader = CsaLineReader::new(stream);
        let tt = Tt::new_for_evaluation(config.hash_mb, config.evaluation == EvaluationMode::Nnue);
        let lazy = lazy_searcher(&tt, rayon::current_num_threads(), config.hash_mb).map(Arc::new);
        let ponderer = config
            .ponder
            .then(|| ponderer(&tt, lazy.as_ref(), config.hash_mb));
        let searcher = Searcher::new(tt);

        let mut client = CsaClient {
            reader,
            writer,
            searcher,
            lazy,
            ponderer,
            config,
            status_state: "connected",
            status_event: None,
            status_details: RuntimeStatusDetails {
                session_id: Some(format!("{}-{}", std::process::id(), current_timestamp_ms())),
                completed_attempts,
                ..RuntimeStatusDetails::default()
            },
            awaiting_aborted_game_result: false,
            saw_game_reject: false,
        };
        client.login()?;
        client.set_status("authenticated", None);
        Ok(client)
    }

    /// Main loop: request a game and play; repeat if `keep_alive`.
    pub fn run(&mut self, completed_attempts: &mut u32) -> io::Result<()> {
        self.status_details.completed_attempts = *completed_attempts;
        let mut request_game = true;
        loop {
            if self.limit_reached(*completed_attempts) {
                self.stop_for_limit(*completed_attempts)?;
                break;
            }
            self.reader.set_read_timeout(BETWEEN_GAME_READ_TIMEOUT)?;
            self.set_status("waiting_for_game", None);
            if request_game && self.config.dialect == ServerDialect::Floodgate {
                self.request_game()?;
            }
            let result = self.play_game()?;
            if self.status_state == "waiting_for_game"
                && self.status_event.as_deref() == Some("game_rejected")
            {
                // CSA returns to the waiting state on REJECT. The server may
                // send the next Game_Summary on this same connection.
                request_game = false;
                continue;
            }
            request_game = true;
            *completed_attempts = completed_attempts.saturating_add(1);
            self.status_details.completed_attempts = *completed_attempts;
            sekirei_core::elog!("[csa] game over: {result:?}");
            // Preserve a precise recording/operational error set by play_game.
            // Replacing it with `game_finished/aborted` would hide the reason
            // from the supervisor, even though the result is not a loss.
            let terminal_client_error =
                result == GameResult::Aborted && self.status_state == "client_error";
            if !terminal_client_error {
                // A completed game must not look active to a durable
                // supervisor. Clear it before publishing `game_finished`.
                self.status_details.active_game_id = None;
                self.set_status("game_finished", Some(game_result_name(result)));
            } else {
                // Publish the incremented attempt count without losing the
                // machine-readable protocol-error state set by play_game.
                self.write_status(self.status_state, self.status_event.as_deref());
            }
            let stop_reason = terminal_client_error
                .then_some(self.status_details.terminal_stop_reason.as_deref())
                .flatten()
                .map(str::to_owned);
            self.update_progress(*completed_attempts, stop_reason.as_deref())?;
            // A recording/configuration failure is not retryable. In loop mode,
            // requesting another game would repeat the same failure and could
            // create an unbounded stream of rejected sessions.
            if !self.config.keep_alive || terminal_client_error {
                break;
            }
            if self.limit_reached(*completed_attempts) {
                self.stop_for_limit(*completed_attempts)?;
                break;
            }
            sekirei_core::elog!("[csa] waiting for next game…");
        }
        Ok(())
    }

    /// Whether the last game stopped because a non-retryable client error was
    /// recorded in the runtime status.
    pub fn has_terminal_client_error(&self) -> bool {
        self.status_state == "client_error"
    }

    /// Whether the server rejected a game on this connection.
    pub fn saw_game_reject(&self) -> bool {
        self.saw_game_reject
    }

    /// Publish a terminal authenticated-session failure without discarding
    /// the session identity or bounded-run progress needed by the supervisor.
    pub fn mark_run_error(&mut self, completed_attempts: u32) {
        self.status_details.completed_attempts = completed_attempts;
        let reason = self
            .status_details
            .terminal_stop_reason
            .clone()
            .unwrap_or_else(|| "run_error".into());
        self.status_details.terminal_stop_reason = Some(reason.clone());
        self.set_status("client_error", Some(&reason));
    }

    /// A bounded run may reconnect only at a game boundary after a transport
    /// failure. Protocol, recording, and in-game failures remain terminal.
    pub fn can_reconnect_after_run_error(&self, error: &io::Error) -> bool {
        self.config.keep_alive
            && self.config.max_games.is_some()
            && self.status_details.active_game_id.is_none()
            && self.status_state != "client_error"
            && self.status_details.terminal_stop_reason.as_deref()
                != Some("between_game_receive_timeout")
            && matches!(
                error.kind(),
                io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::NotConnected
                    | io::ErrorKind::TimedOut
            )
    }

    /// Preserve completed progress while a bounded post-game reconnect is in
    /// flight. This is deliberately non-terminal so a reachable server can
    /// continue the same process-wide batch.
    pub fn mark_reconnect_pending(&mut self, completed_attempts: u32) {
        self.status_details.completed_attempts = completed_attempts;
        self.status_details.terminal_stop_reason = None;
        self.set_status("reconnecting", Some("post_game_disconnect"));
    }

    /// Record a distinct terminal outcome when bounded recovery cannot
    /// re-establish a usable session.
    pub fn mark_reconnect_exhausted(&mut self, completed_attempts: u32) -> io::Result<()> {
        self.status_details.completed_attempts = completed_attempts;
        self.status_details.terminal_stop_reason = Some("post_game_reconnect_exhausted".into());
        self.set_status("client_error", Some("reconnect_exhausted"));
        self.update_progress(completed_attempts, Some("post_game_reconnect_exhausted"))
    }

    // ---- Private ----

    fn write_status(&self, state: &str, event: Option<&str>) {
        write_runtime_status_snapshot(&self.config, state, event, &self.status_details);
    }

    fn set_status(&mut self, state: &'static str, event: Option<&str>) {
        self.status_state = state;
        self.status_event = event.map(str::to_owned);
        self.write_status(state, event);
    }

    fn emit_status(&self, event: Option<&str>) {
        self.write_status(self.status_state, event);
    }

    fn limit_reached(&self, completed_attempts: u32) -> bool {
        self.config
            .max_games
            .is_some_and(|limit| completed_attempts >= limit)
    }

    fn update_progress(
        &mut self,
        completed_attempts: u32,
        terminal_stop_reason: Option<&str>,
    ) -> io::Result<()> {
        if let Some(path) = self.config.run_manifest.as_deref() {
            update_run_manifest_progress(
                path,
                self.config.max_games,
                completed_attempts,
                terminal_stop_reason,
            )?;
        }
        Ok(())
    }

    fn stop_for_limit(&mut self, completed_attempts: u32) -> io::Result<()> {
        self.status_details.active_game_id = None;
        self.status_details.terminal_stop_reason = Some("max_games_reached".into());
        self.set_status("stopped", Some("max_games_reached"));
        self.update_progress(completed_attempts, Some("max_games_reached"))
    }

    fn stop_for_protocol_error(&mut self, reason: &str) {
        self.status_details.terminal_stop_reason = Some(reason.into());
        self.set_status("client_error", Some("protocol_error"));
    }

    fn send(&mut self, msg: &str) -> io::Result<()> {
        sekirei_core::elog!("[csa] >> {msg}");
        // One write, so that the LF is not held back behind the text.
        self.writer.write_all(format!("{msg}\n").as_bytes())?;
        self.writer.flush()
    }

    /// Sends credentials without constructing a value that the general
    /// protocol logger can receive.
    fn send_login(&mut self) -> io::Result<()> {
        sekirei_core::elog!("[csa] >> LOGIN <redacted>");
        writeln!(
            self.writer,
            "LOGIN {} {}",
            self.config.user, self.config.password
        )?;
        self.writer.flush()
    }

    fn recv(&mut self) -> io::Result<String> {
        let received = self.reader.read_line();
        self.process_received(received)
    }

    fn recv_between_games(
        &mut self,
        window: &BetweenGameReceiveWindow,
        poll: Duration,
    ) -> io::Result<String> {
        loop {
            let remaining = window.deadline().saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return self.process_received(Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "between-game receive deadline exceeded",
                )));
            }
            let tick_deadline = Instant::now() + poll.min(remaining);
            let deadline = tick_deadline.min(window.deadline());
            self.reader.set_read_timeout(
                deadline
                    .saturating_duration_since(Instant::now())
                    .max(Duration::from_millis(1)),
            )?;
            let received = self.reader.read_line_until(Some(deadline));
            match received {
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    self.status_details.between_game_receive_poll_count = self
                        .status_details
                        .between_game_receive_poll_count
                        .saturating_add(1);
                    self.status_details
                        .between_game_receive_last_poll_error_kind =
                        Some(format!("{:?}", error.kind()));
                    self.status_details.between_game_receive_last_poll_os_error =
                        error.raw_os_error();
                    self.status_details.between_game_receive_idle_ms = Some(
                        self.status_details
                            .last_server_received_ms
                            .map(|last| current_timestamp_ms().saturating_sub(last))
                            .unwrap_or_else(|| window.started.elapsed().as_millis()),
                    );
                    self.status_details.between_game_receive_partial_line_bytes =
                        Some(self.reader.pending_bytes());
                    if Instant::now() >= window.deadline() {
                        return self.process_received(Err(error));
                    }
                    self.emit_status(Some("between_game_idle"));
                    if self
                        .status_details
                        .between_game_receive_poll_count
                        .is_multiple_of(10)
                    {
                        sekirei_core::elog!(
                            "[csa] between-game receive idle: elapsed_ms={} pending_line_bytes={}",
                            window.started.elapsed().as_millis(),
                            self.reader.pending_bytes(),
                        );
                    }
                }
                result => return self.process_received(result),
            }
        }
    }

    fn clear_active_receive_wait(&mut self) {
        self.status_details.active_receive_phase = None;
        self.status_details.active_receive_wait_started_ms = None;
        self.status_details.active_receive_idle_ms = None;
        self.status_details.active_receive_deadline_ms = None;
        self.status_details.active_receive_partial_line_bytes = None;
    }

    fn active_receive_window(&self, default_deadline: Duration) -> ActiveReceiveWindow {
        ActiveReceiveWindow::new(
            self.config
                .active_receive_deadline_override
                .unwrap_or(default_deadline),
        )
    }

    fn recv_active(
        &mut self,
        phase: &'static str,
        window: &ActiveReceiveWindow,
        mut probe: Option<&mut LinkProbe<'_>>,
    ) -> io::Result<String> {
        self.status_details.active_receive_phase = Some(phase);
        self.status_details.active_receive_wait_started_ms = Some(window.started_ms);
        self.status_details.active_receive_idle_ms = Some(window.started.elapsed().as_millis());
        self.status_details.active_receive_deadline_ms = Some(window.duration.as_millis());
        self.status_details.active_receive_partial_line_bytes = Some(self.reader.pending_bytes());
        self.emit_status(Some("active_receive_wait"));
        loop {
            let elapsed = window.started.elapsed();
            if elapsed >= window.duration {
                self.status_details.active_receive_idle_ms = Some(elapsed.as_millis());
                self.status_details.active_receive_partial_line_bytes =
                    Some(self.reader.pending_bytes());
                self.status_details.terminal_stop_reason = Some("active_receive_deadline".into());
                self.set_status("connection_error", Some("active_receive_deadline"));
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "active-game {phase} receive deadline exceeded after {} ms",
                        elapsed.as_millis()
                    ),
                ));
            }
            let mut poll = self
                .config
                .active_receive_poll
                .min(window.duration - elapsed);
            if let Some(probe) = probe.as_deref_mut() {
                if probe.next_wait().is_some_and(|wait| wait.is_zero()) {
                    if probe.sent.is_some() {
                        self.status_details.terminal_stop_reason =
                            Some("link_probe_unanswered".into());
                        self.set_status("connection_error", Some("link_probe_unanswered"));
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "the server stopped answering keep-alive probes",
                        ));
                    }
                    self.send("")?;
                    probe.sent = Some(Instant::now());
                }
                if let Some(wait) = probe.next_wait() {
                    poll = poll.min(wait);
                }
            }
            let poll = poll.max(Duration::from_millis(1));
            self.reader.set_read_timeout(poll)?;
            let received = self.reader.read_line_until(Some(window.deadline()));
            match received {
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    let elapsed = window.started.elapsed();
                    self.status_details.active_receive_idle_ms = Some(elapsed.as_millis());
                    self.status_details.active_receive_partial_line_bytes =
                        Some(self.reader.pending_bytes());
                    if elapsed >= window.duration {
                        self.status_details.terminal_stop_reason =
                            Some("active_receive_deadline".into());
                        self.set_status("connection_error", Some("active_receive_deadline"));
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!(
                                "active-game {phase} receive deadline exceeded after {} ms",
                                elapsed.as_millis()
                            ),
                        ));
                    }
                    self.emit_status(Some("active_receive_idle"));
                    sekirei_core::elog!(
                        "[csa] active receive idle: phase={phase} elapsed={}ms pending_line_bytes={}",
                        elapsed.as_millis(),
                        self.reader.pending_bytes(),
                    );
                }
                result => {
                    if result.is_ok() {
                        self.clear_active_receive_wait();
                    }
                    let line = self.process_received(result)?;
                    if let Some(probe) = probe {
                        probe.line_received(&line);
                    }
                    return Ok(line);
                }
            }
        }
    }

    fn process_received(&mut self, received: io::Result<Option<String>>) -> io::Result<String> {
        let line = match received {
            Ok(Some(line)) => line,
            Ok(None) => {
                self.set_status("connection_error", Some("eof"));
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "connection closed",
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                self.stop_for_protocol_error("invalid_server_line");
                return Err(error);
            }
            Err(error)
                if self.status_state == "waiting_for_game"
                    && self.status_details.active_game_id.is_none()
                    && matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
            {
                let idle_ms = self
                    .status_details
                    .last_server_received_ms
                    .map(|last| current_timestamp_ms().saturating_sub(last));
                self.status_details.between_game_receive_error_kind =
                    Some(format!("{:?}", error.kind()));
                self.status_details.between_game_receive_os_error = error.raw_os_error();
                self.status_details.between_game_receive_idle_ms = idle_ms;
                self.status_details.between_game_receive_partial_line_bytes =
                    Some(self.reader.pending_bytes());
                self.status_details.terminal_stop_reason =
                    Some("between_game_receive_timeout".into());
                self.set_status("connection_error", Some("between_game_receive_timeout"));
                sekirei_core::elog!(
                    "[csa] between-game receive timeout: kind={:?}, os_error={:?}, \
                     idle_ms={idle_ms:?}, partial_line_bytes={}",
                    error.kind(),
                    error.raw_os_error(),
                    self.reader.pending_bytes()
                );
                return Err(error);
            }
            Err(error) => {
                self.set_status("connection_error", Some("read_error"));
                return Err(error);
            }
        };
        let trimmed = line.trim_end().to_string();
        sekirei_core::elog!("[csa] << {}", printable(&trimmed));
        let event = match classify_server_line(&trimmed) {
            ServerLine::Terminal(_) => "terminal",
            ServerLine::Event(_) => "event",
            ServerLine::Move(_) => "move",
            ServerLine::Time => "time",
            ServerLine::Other => "other",
        };
        self.status_details.last_server_received_ms = Some(current_timestamp_ms());
        self.emit_status(Some(event));
        Ok(trimmed)
    }

    fn recv_expect(&mut self, prefix: &str) -> io::Result<String> {
        loop {
            let line = self.recv()?;
            if line.starts_with(prefix) {
                return Ok(line);
            }
            if line.starts_with('#') || line.starts_with('%') {
                return Err(io::Error::other(format!("unexpected: {line}")));
            }
        }
    }

    fn login(&mut self) -> io::Result<()> {
        self.send_login()?;
        let resp = self.recv_expect("LOGIN:")?;
        if resp.contains(" OK") {
            sekirei_core::elog!("[csa] logged in");
            Ok(())
        } else {
            Err(io::Error::new(io::ErrorKind::PermissionDenied, resp))
        }
    }

    fn request_game(&mut self) -> io::Result<()> {
        let msg = format!("%%GAME {} *", self.config.game_id);
        self.send(&msg)?;
        // This proves only that the local write was flushed, not that the
        // server accepted this client into a pairing pool.
        self.status_details.last_game_request_sent_ms = Some(current_timestamp_ms());
        self.emit_status(Some("game_request_sent"));
        Ok(())
    }

    fn play_game(&mut self) -> io::Result<GameResult> {
        let Some(header) = self.receive_game_header()? else {
            return Ok(GameResult::Aborted);
        };

        let GameHeader {
            our_color,
            game_id: game_summary_id,
            black_player,
            white_player,
            time_control: parsed_time_control,
            opponent_time_control,
            max_moves,
            position_lines,
        } = header;
        let total_time_ms = parsed_time_control.total_time_ms;
        let byoyomi_from_header = parsed_time_control.byoyomi_ms;
        let increment_ms = parsed_time_control.increment_ms;
        let is_fischer = increment_ms.is_some_and(|increment| increment > 0);

        sekirei_core::elog!("[csa] game started, we are {:?}", our_color);
        // `emit_status` uses `status_state`.  Keeping only the serialized
        // snapshot at `in_game` made the next received line overwrite it with
        // the stale `waiting_for_game` state and led monitors to interrupt a
        // live game.
        self.set_status("in_game", Some("start"));

        let metadata = RecordMetadata {
            game_id: &game_summary_id,
            user: &self.config.user,
            color: our_color,
            evaluation: self.config.evaluation,
            hash_mb: self.config.hash_mb,
            max_depth: self.config.max_depth,
            resign_score: self.config.resign_score,
            run_manifest: self.config.run_manifest.as_deref(),
        };
        let mut record = GameRecord::open(
            &self.config.record_dir,
            metadata,
            self.config.analysis_dir.as_deref(),
            self.config.record_best_effort,
        );
        if record.is_none() && self.config.record_best_effort {
            sekirei_core::elog!("[csa] continuing without a local game record");
        } else if record.is_none() {
            sekirei_core::elog!("[csa] refusing game: local record initialization failed");
            self.set_status("client_error", Some("record_initialization_failed"));
            return Ok(GameResult::Aborted);
        }
        if let Some(record) = record.as_mut() {
            record.append_position(&position_lines);
            if !record.healthy() {
                sekirei_core::elog!("[csa] refusing game: initial position record failed");
                self.set_status("client_error", Some("initial_position_record_failed"));
                return Ok(GameResult::Aborted);
            }
        }

        let (mut board, position_history) =
            match position_with_history_from_csa_position(&position_lines) {
                Ok(position) => position,
                Err(error) => {
                    sekirei_core::elog!("[csa] invalid server position ({error}); refusing game");
                    self.set_status("client_error", Some("invalid_initial_position"));
                    return Ok(GameResult::Aborted);
                }
            };
        board.refresh_acc();
        let ply_count = position_history.entries().len() - 1;
        let ply_limit = tournament_ply_limit(max_moves);
        if ply_count > ply_limit {
            sekirei_core::elog!("[csa] initial position exceeds the {ply_limit}-ply boundary");
            self.stop_for_protocol_error("initial_position_past_max_ply");
            return Ok(GameResult::Aborted);
        }

        // Use server-provided time values; fall back to game_id heuristics if missing
        let mut time_left_ms: u64 =
            total_time_ms.unwrap_or_else(|| self.initial_time_from_game_id());
        let increment_or_byoyomi_ms: u64 = increment_ms
            .or(byoyomi_from_header)
            .unwrap_or_else(|| self.byoyomi_from_game_id());
        let mut opponent_time_left_ms = opponent_time_control
            .total_time_ms
            .unwrap_or_else(|| self.initial_time_from_game_id());
        let opponent_period_ms = opponent_time_control
            .increment_ms
            .or(opponent_time_control.byoyomi_ms)
            .unwrap_or_else(|| self.byoyomi_from_game_id());
        let opponent_fischer_increment = opponent_time_control
            .increment_ms
            .filter(|increment| *increment > 0);

        // A resumed game (CSA 1.2.1 "BEGIN Position" with prior moves) carries
        // each move's consumed time. Debit both clocks so a restart from an
        // interrupted tournament game resumes from the real remaining time.
        let our_increment = is_fischer.then_some(increment_or_byoyomi_ms);
        let Some((resumed_ours, resumed_opponent, history_moves)) = clocks_after_position_history(
            &position_lines,
            our_color,
            HistoryClock {
                remaining_ms: time_left_ms,
                increment_ms: our_increment,
                unit_ms: parsed_time_control.unit_ms,
            },
            HistoryClock {
                remaining_ms: opponent_time_left_ms,
                increment_ms: opponent_fischer_increment,
                unit_ms: opponent_time_control.unit_ms,
            },
        ) else {
            sekirei_core::elog!("[csa] invalid consumed time in server position; refusing game");
            self.set_status("client_error", Some("invalid_initial_position"));
            return Ok(GameResult::Aborted);
        };
        if history_moves > 0 {
            sekirei_core::elog!(
                "[csa] resumed after {history_moves} moves: our clock {}ms -> {}ms, opponent {}ms -> {}ms",
                time_left_ms,
                resumed_ours,
                opponent_time_left_ms,
                resumed_opponent
            );
        }
        let (our_used_ms, opponent_used_ms) = used_in_position_history(
            &position_lines,
            our_color,
            parsed_time_control.unit_ms,
            opponent_time_control.unit_ms,
        );
        time_left_ms = resumed_ours;
        opponent_time_left_ms = resumed_opponent;
        display_position(
            &board,
            ply_count,
            our_color,
            SideClock {
                left_ms: time_left_ms,
                used_ms: our_used_ms,
            },
            SideClock {
                left_ms: opponent_time_left_ms,
                used_ms: opponent_used_ms,
            },
        );

        if let Some(path) = self.config.run_manifest.as_deref()
            && let Err(error) = update_run_manifest_game(
                path,
                RunManifestGame {
                    game_id: &game_summary_id,
                    color: our_color,
                    black_player: black_player.as_deref(),
                    white_player: white_player.as_deref(),
                    total_time_ms,
                    byoyomi_ms: byoyomi_from_header,
                    increment_ms,
                    effective_main_time_ms: time_left_ms,
                    effective_period_ms: increment_or_byoyomi_ms,
                    initial_position: &position_lines,
                    initial_sfen: &board_to_sfen(&board),
                },
            )
        {
            sekirei_core::elog!("[csa] run manifest game update failed: {error}");
            self.set_status("client_error", Some("run_manifest_game_update_failed"));
            return Ok(GameResult::Aborted);
        }

        if let Some(limit) = max_moves {
            sekirei_core::elog!("[csa] max moves: {limit} (draw after this ply)");
        }
        sekirei_core::elog!(
            "[csa] time budget: {}s main + {}s {}",
            time_left_ms / 1000,
            increment_or_byoyomi_ms / 1000,
            if is_fischer { "increment" } else { "byoyomi" }
        );

        if let Some(ponderer) = &mut self.ponderer {
            ponderer.predicted = None;
        }
        let mut game = Game {
            our_color,
            board,
            position_history,
            ply_count,
            ply_limit,
            max_moves,
            record,
            time_left_ms,
            used_ms: our_used_ms,
            increment_or_byoyomi_ms,
            is_fischer,
            unit_ms: parsed_time_control.unit_ms,
            opponent_time_left_ms,
            opponent_used_ms,
            opponent_period_ms,
            opponent_fischer_increment,
            opponent_unit_ms: opponent_time_control.unit_ms,
            resigned: false,
            declared: false,
            pending_kachi_event: false,
            pondered_turn: None,
            probe_answered: false,
        };
        loop {
            let our_turn = game.board.side_to_move == our_color
                && !game.resigned
                && !game.declared
                && game.ply_count < game.ply_limit;
            let result = if our_turn {
                self.play_our_turn(&mut game)?
            } else {
                self.play_opponent_turn(&mut game)?
            };
            if let Some(result) = result {
                return Ok(result);
            }
        }
    }

    fn collect_root_candidates(
        &self,
        board: &mut Board,
        position_history: &PositionHistory,
    ) -> Option<Vec<RootCandidateRecord>> {
        if self.config.root_candidates.is_empty() {
            return None;
        }
        let candidates: Vec<_> = self
            .config
            .root_candidates
            .iter()
            .filter_map(|value| sekirei_core::sfen::move_from_usi(value, board).ok())
            .collect();
        if candidates.is_empty() {
            return Some(Vec::new());
        }
        let results = self.searcher.search_root_candidates_with_history(
            board,
            SearchConfig {
                max_depth: self.config.max_depth.min(4),
                time_limit: None,
                node_limit: Some(1_000),
                soft_limit: None,
                multi_pv: 1,
            },
            &candidates,
            position_history,
        );
        Some(
            results
                .into_iter()
                .map(|result| RootCandidateRecord {
                    move_csa: move_to_csa(result.root_move, board.side_to_move),
                    score: result.info.score,
                    score_kind: score_kind(result.info.score),
                    bound: result.info.bound.as_str(),
                    depth: result.info.depth,
                    nodes: result.info.nodes,
                    elapsed_ms: result.info.elapsed.as_millis(),
                    aborted: result.info.aborted,
                    abort_reason: result.info.abort_reason,
                })
                .collect(),
        )
    }

    /// Search the game move; with several workers, `nodes` counts all of them.
    fn search_move(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
    ) -> SearchInfo {
        let started = Instant::now();
        // Join the deadline below before reusing this flag on another turn.
        let abort = if let Some(lazy) = &self.lazy {
            lazy.reset_abort_flag();
            lazy.new_search();
            lazy.abort_flag()
        } else {
            self.searcher.reset_abort_flag();
            self.searcher.abort_flag()
        };
        let deadline = config
            .time_limit
            .map(|limit| AbortDeadline::starting_at(&abort, limit, started));
        let mut info = if let Some(lazy) = &self.lazy {
            let group = lazy.search_with_history(board, config, history);
            let mut info = group.result;
            info.nodes = group.total_nodes;
            info
        } else {
            self.searcher.search_with_history(board, config, history)
        };
        if deadline.is_some_and(AbortDeadline::finish) && info.abort_reason == "external_stop" {
            info.abort_reason = "budget";
        }
        info
    }

    fn search_after_ponder(
        &self,
        board: &mut Board,
        config: SearchConfig,
        history: &PositionHistory,
        received_at: Instant,
        missed: bool,
    ) -> SearchInfo {
        if missed {
            sekirei_core::elog!("[csa] ponder prediction missed");
        }
        let config = ponder::restart_config(config, received_at.elapsed(), missed);
        let mut info = self.search_move(board, config, history);
        info.elapsed = received_at.elapsed();
        info
    }

    #[allow(clippy::too_many_arguments)]
    fn think_and_send(
        &mut self,
        board: &mut Board,
        position_history: &mut PositionHistory,
        our_color: Color,
        time_left_ms: u64,
        byoyomi_ms: u64,
        is_fischer: bool,
        moves_to_go: Option<u64>,
        pondered_turn: Option<ponder::PonderedTurn>,
    ) -> io::Result<ThinkResult> {
        let search_side = board.side_to_move;
        if should_declare(
            board,
            position_history,
            self.config.entering_king_rule,
            time_left_ms,
            byoyomi_ms,
        ) {
            self.send("%KACHI")?;
            return Ok(ThinkResult {
                move_made: None,
                declared_win: true,
                csa_move: None,
                score: 0,
                depth: 0,
                nodes: 0,
                elapsed_ms: 0,
                budget_ms: 0,
                time_left_before_ms: time_left_ms,
                byoyomi_ms,
                hashfull: 0,
                score_kind: "declaration",
                bound: "terminal",
                completed_bound: "terminal",
                completed_iteration_valid: false,
                abort_reason: "none",
                decision: "declare_win",
                pv_csa: None,
                root_candidates: None,
            });
        }
        let (time_limit, soft_limit) = csa_search_limits(
            self.config.time_policy,
            self.config.fischer_time_policy,
            self.config.move_overhead_ms,
            time_left_ms,
            byoyomi_ms,
            is_fischer,
            moves_to_go,
        );
        let budget_ms = time_limit.as_millis();
        let config = SearchConfig {
            max_depth: self.config.max_depth,
            time_limit: Some(time_limit),
            node_limit: None,
            soft_limit,
            multi_pv: 1,
        };
        let info = match pondered_turn {
            Some(ponder::PonderedTurn::Hit {
                search,
                received_at,
            }) => {
                if let Some(info) = search.finish_for_turn(received_at, time_limit, soft_limit) {
                    sekirei_core::elog!("[csa] used the ponder search for the matched reply");
                    info
                } else {
                    self.search_after_ponder(board, config, position_history, received_at, false)
                }
            }
            Some(ponder::PonderedTurn::Restart {
                missed_prediction,
                received_at,
            }) => self.search_after_ponder(
                board,
                config,
                position_history,
                received_at,
                missed_prediction,
            ),
            None => self.search_move(board, config, position_history),
        };
        if let Some(ponderer) = &mut self.ponderer {
            ponderer.predicted = info.pv.get(1).copied();
        }
        let root_candidates = self.collect_root_candidates(board, position_history);

        // A budget-aborted iteration reports an unknown current bound. Its
        // score is still from the last completed iteration, but resignation
        // requires that completed result to be proved and recorded.
        let completed_iteration_valid =
            info.depth > 0 && info.completed_bound != sekirei_core::search::SearchBound::Unknown;
        let ordinary_loss = completed_iteration_valid
            && info.score < self.config.resign_score
            && info.score > -sekirei_core::search::MATE_SCORE + 1000;
        if ordinary_loss {
            sekirei_core::elog!("[csa] resigning (score={})", info.score);
            self.send("%TORYO")?;
            return Ok(ThinkResult {
                move_made: None,
                declared_win: false,
                csa_move: None,
                score: info.score,
                depth: info.depth,
                nodes: info.nodes,
                elapsed_ms: info.elapsed.as_millis(),
                budget_ms,
                time_left_before_ms: time_left_ms,
                byoyomi_ms,
                hashfull: info.hashfull,
                score_kind: score_kind(info.score),
                bound: info.bound.as_str(),
                completed_bound: info.completed_bound.as_str(),
                completed_iteration_valid,
                abort_reason: info.abort_reason,
                decision: "ordinary_cp_resign",
                pv_csa: pv_to_csa(&info.pv, search_side),
                root_candidates: root_candidates.clone(),
            });
        }

        if info.score <= -sekirei_core::search::MATE_SCORE + 1000 {
            sekirei_core::elog!(
                "[csa] mate-like score={} with bestmove={:?}; refusing automatic resign",
                info.score,
                info.best_move
            );
        }

        if let Some(m) = info.best_move {
            let csa_move = move_to_csa(m, our_color);
            do_move_with_history(board, position_history, m);
            self.send(&csa_move)?;
            self.status_details.last_our_move_sent_ms = Some(current_timestamp_ms());
            self.emit_status(Some("our_move"));
            Ok(ThinkResult {
                move_made: Some(m),
                declared_win: false,
                csa_move: Some(csa_move),
                score: info.score,
                depth: info.depth,
                nodes: info.nodes,
                elapsed_ms: info.elapsed.as_millis(),
                budget_ms,
                time_left_before_ms: time_left_ms,
                byoyomi_ms,
                hashfull: info.hashfull,
                score_kind: score_kind(info.score),
                bound: info.bound.as_str(),
                completed_bound: info.completed_bound.as_str(),
                completed_iteration_valid,
                abort_reason: info.abort_reason,
                decision: "move",
                pv_csa: pv_to_csa(&info.pv, search_side),
                root_candidates: root_candidates.clone(),
            })
        } else {
            self.send("%TORYO")?;
            Ok(ThinkResult {
                move_made: None,
                declared_win: false,
                csa_move: None,
                score: info.score,
                depth: info.depth,
                nodes: info.nodes,
                elapsed_ms: info.elapsed.as_millis(),
                budget_ms,
                time_left_before_ms: time_left_ms,
                byoyomi_ms,
                hashfull: info.hashfull,
                score_kind: score_kind(info.score),
                bound: "unknown",
                completed_bound: info.completed_bound.as_str(),
                completed_iteration_valid,
                abort_reason: "no_legal_move",
                decision: "no_legal_move_resign",
                pv_csa: pv_to_csa(&info.pv, search_side),
                root_candidates,
            })
        }
    }

    /// Parse initial main-time from game_id, e.g. "floodgate-600-10" → 600_000 ms.
    fn initial_time_from_game_id(&self) -> u64 {
        let id = &self.config.game_id;
        let parts: Vec<&str> = id.splitn(3, '-').collect();
        // "floodgate-600-10" → parts[1] = "600"
        if parts.len() >= 2
            && let Ok(secs) = parts[1].parse::<u64>()
            && let Some(milliseconds) = secs.checked_mul(1_000)
        {
            return milliseconds;
        }
        600_000 // default 10 min
    }

    fn byoyomi_from_game_id(&self) -> u64 {
        // Parse last segment, stripping optional trailing 'S'/'F', e.g. "10S", "10F", "10" → 10_000 ms
        let id = &self.config.game_id;
        if let Some(pos) = id.rfind('-') {
            let mut suffix = &id[pos + 1..];
            if suffix.ends_with('S') || suffix.ends_with('F') {
                suffix = &suffix[..suffix.len() - 1];
            }
            if let Ok(secs) = suffix.parse::<u64>()
                && let Some(milliseconds) = secs.checked_mul(1_000)
            {
                return milliseconds;
            }
        }
        10_000 // default 10 sec byoyomi
    }
}

pub(crate) struct ThinkResult {
    move_made: Option<sekirei_core::mv::Move>,
    declared_win: bool,
    csa_move: Option<String>,
    score: i32,
    depth: u32,
    nodes: u64,
    elapsed_ms: u128,
    budget_ms: u128,
    time_left_before_ms: u64,
    byoyomi_ms: u64,
    hashfull: u32,
    score_kind: &'static str,
    bound: &'static str,
    completed_bound: &'static str,
    completed_iteration_valid: bool,
    abort_reason: &'static str,
    decision: &'static str,
    pv_csa: Option<Vec<String>>,
    root_candidates: Option<Vec<RootCandidateRecord>>,
}

// Not named `tests.rs`: cargo-llvm-cov drops such files from the coverage gate.
#[cfg(test)]
#[path = "protocol/unit.rs"]
mod tests;
