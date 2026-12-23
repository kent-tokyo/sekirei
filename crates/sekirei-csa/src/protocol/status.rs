use super::*;

/// Write supervisor-visible progress when no authenticated client exists.
///
/// Reconnect failures happen outside [`CsaClient`], so the caller must carry
/// the process-wide attempt count explicitly instead of resetting it to zero.
pub fn write_runtime_status_progress(
    config: &Config,
    state: &str,
    event: Option<&str>,
    completed_attempts: u32,
    terminal_stop_reason: Option<&str>,
) {
    write_runtime_status_snapshot(
        config,
        state,
        event,
        &RuntimeStatusDetails {
            session_id: Some(format!("{}-{}", std::process::id(), current_timestamp_ms())),
            completed_attempts,
            terminal_stop_reason: terminal_stop_reason.map(str::to_owned),
            ..RuntimeStatusDetails::default()
        },
    );
}

/// Publish the terminal result of an exhausted bounded reconnect and mirror
/// it into the run manifest when one is active.
pub fn write_reconnect_exhausted_progress(
    config: &Config,
    completed_attempts: u32,
) -> io::Result<()> {
    const REASON: &str = "post_game_reconnect_exhausted";
    write_runtime_status_progress(
        config,
        "client_error",
        Some("reconnect_exhausted"),
        completed_attempts,
        Some(REASON),
    );
    if let Some(path) = config.run_manifest.as_deref() {
        update_run_manifest_progress(path, config.max_games, completed_attempts, Some(REASON))?;
    }
    Ok(())
}

pub(crate) fn current_timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default()
}

#[derive(Default)]
pub(crate) struct RuntimeStatusDetails {
    pub(crate) active_game_id: Option<String>,
    pub(crate) last_server_received_ms: Option<u128>,
    pub(crate) last_game_request_sent_ms: Option<u128>,
    pub(crate) between_game_wait_started_ms: Option<u128>,
    pub(crate) between_game_receive_deadline_ms: Option<u128>,
    pub(crate) between_game_receive_poll_count: u32,
    pub(crate) between_game_receive_last_poll_error_kind: Option<String>,
    pub(crate) between_game_receive_last_poll_os_error: Option<i32>,
    pub(crate) between_game_receive_error_kind: Option<String>,
    pub(crate) between_game_receive_os_error: Option<i32>,
    pub(crate) between_game_receive_idle_ms: Option<u128>,
    pub(crate) between_game_receive_partial_line_bytes: Option<usize>,
    pub(crate) last_our_move_sent_ms: Option<u128>,
    pub(crate) last_opponent_move_ms: Option<u128>,
    pub(crate) active_receive_phase: Option<&'static str>,
    pub(crate) active_receive_wait_started_ms: Option<u128>,
    pub(crate) active_receive_idle_ms: Option<u128>,
    pub(crate) active_receive_deadline_ms: Option<u128>,
    pub(crate) active_receive_partial_line_bytes: Option<usize>,
    pub(crate) session_id: Option<String>,
    pub(crate) completed_attempts: u32,
    pub(crate) terminal_stop_reason: Option<String>,
}

pub(crate) fn write_runtime_status_snapshot(
    config: &Config,
    state: &str,
    event: Option<&str>,
    details: &RuntimeStatusDetails,
) {
    if config.status_file.is_none() && config.status_journal.is_none() {
        return;
    }
    let document = serde_json::json!({
        "schema": "sekirei.csa-runtime-status.v1",
        "state": state,
        "event": event,
        "timestamp_ms": current_timestamp_ms(),
        "pid": std::process::id(),
        "request_game_id": config.game_id,
        "active_game_id": &details.active_game_id,
        "session_id": &details.session_id,
        "last_server_received_ms": details.last_server_received_ms,
        "last_game_request_sent_ms": details.last_game_request_sent_ms,
        "between_game_wait_started_ms": details.between_game_wait_started_ms,
        "between_game_receive_deadline_ms": details.between_game_receive_deadline_ms,
        "between_game_receive_poll_count": details.between_game_receive_poll_count,
        "between_game_receive_last_poll_error_kind": &details.between_game_receive_last_poll_error_kind,
        "between_game_receive_last_poll_os_error": details.between_game_receive_last_poll_os_error,
        "between_game_receive_error_kind": &details.between_game_receive_error_kind,
        "between_game_receive_os_error": details.between_game_receive_os_error,
        "between_game_receive_idle_ms": details.between_game_receive_idle_ms,
        "between_game_receive_partial_line_bytes": details.between_game_receive_partial_line_bytes,
        "last_our_move_sent_ms": details.last_our_move_sent_ms,
        "last_opponent_move_ms": details.last_opponent_move_ms,
        "active_receive_phase": details.active_receive_phase,
        "active_receive_wait_started_ms": details.active_receive_wait_started_ms,
        "active_receive_idle_ms": details.active_receive_idle_ms,
        "active_receive_deadline_ms": details.active_receive_deadline_ms,
        "active_receive_partial_line_bytes": details.active_receive_partial_line_bytes,
        "max_games": config.max_games,
        "completed_attempts": details.completed_attempts,
        "terminal_stop_reason": &details.terminal_stop_reason,
    });
    if let Some(path) = config.status_file.as_deref() {
        let result = (|| -> io::Result<()> {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let temporary = path.with_extension("json.tmp");
            let bytes = serde_json::to_vec_pretty(&document)
                .map_err(|error| io::Error::other(error.to_string()))?;
            fs::write(&temporary, bytes)?;
            fs::rename(temporary, path)
        })();
        if let Err(error) = result {
            sekirei_core::elog!("[csa] runtime status unavailable: {error}");
        }
    }
    if let Some(path) = config.status_journal.as_deref() {
        let result = (|| -> io::Result<()> {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            serde_json::to_writer(&mut file, &document)
                .map_err(|error| io::Error::other(error.to_string()))?;
            file.write_all(b"\n")?;
            file.flush()
        })();
        if let Err(error) = result {
            sekirei_core::elog!("[csa] runtime status journal unavailable: {error}");
        }
    }
}

pub(crate) struct RunManifestGame<'a> {
    pub(crate) game_id: &'a str,
    pub(crate) color: Color,
    pub(crate) black_player: Option<&'a str>,
    pub(crate) white_player: Option<&'a str>,
    pub(crate) total_time_ms: Option<u64>,
    pub(crate) byoyomi_ms: Option<u64>,
    pub(crate) increment_ms: Option<u64>,
    pub(crate) effective_main_time_ms: u64,
    pub(crate) effective_period_ms: u64,
    pub(crate) initial_position: &'a [String],
    pub(crate) initial_sfen: &'a str,
}

pub(crate) fn edit_run_manifest(
    path: &Path,
    edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>) -> io::Result<()>,
) -> io::Result<()> {
    let source = fs::read_to_string(path)?;
    let mut document: serde_json::Value = serde_json::from_str(&source)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
    let object = document.as_object_mut().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "run manifest is not an object")
    })?;
    edit(object)?;
    let temporary = path.with_extension("json.tmp");
    fs::write(
        &temporary,
        serde_json::to_vec_pretty(&document)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?,
    )?;
    fs::rename(temporary, path)
}

pub(crate) fn update_run_manifest_game(path: &Path, game: RunManifestGame<'_>) -> io::Result<()> {
    edit_run_manifest(path, |object| {
        let game_value = serde_json::json!({
            "game_id": game.game_id,
            "our_color": if game.color == Color::Black { "black" } else { "white" },
            "players": {
                "black": game.black_player,
                "white": game.white_player,
            },
            "server_time_control_ms": {
                "total": game.total_time_ms,
                "byoyomi": game.byoyomi_ms,
                "increment": game.increment_ms,
            },
            "effective_time_control_ms": {
                "main": game.effective_main_time_ms,
                "period": game.effective_period_ms,
            },
            "initial_position": game.initial_position,
            "initial_sfen": game.initial_sfen,
        });
        // Keep `game` as a compatibility view of the latest match, while `games`
        // preserves every accepted match in a looped diagnostic batch.
        object.insert("game".into(), game_value.clone());
        let games = object
            .entry("games")
            .or_insert_with(|| serde_json::Value::Array(Vec::new()))
            .as_array_mut()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "manifest games is not an array")
            })?;
        games.push(game_value);
        Ok(())
    })
}

pub(crate) fn update_run_manifest_progress(
    path: &Path,
    max_games: Option<u32>,
    completed_attempts: u32,
    terminal_stop_reason: Option<&str>,
) -> io::Result<()> {
    edit_run_manifest(path, |object| {
        object.insert("max_games".into(), serde_json::json!(max_games));
        object.insert(
            "completed_attempts".into(),
            serde_json::json!(completed_attempts),
        );
        object.insert(
            "terminal_stop_reason".into(),
            serde_json::json!(terminal_stop_reason),
        );
        Ok(())
    })
}

// ---- Client ----
