use super::*;

/// Upper bound on a `BEGIN Position` block: the board plus one line per move of
/// a resumed game, with ample room to spare.
pub(crate) const MAX_POSITION_LINES: usize = 4096;

/// A server line made safe to show on a terminal.
pub(crate) fn printable(line: &str) -> String {
    line.chars()
        .map(|c| if c.is_control() { '?' } else { c })
        .collect()
}

pub(crate) fn parse_game_end(line: &str) -> GameResult {
    if line.contains("WIN") {
        GameResult::Win
    } else if line.contains("LOSE") {
        GameResult::Lose
    } else if line.contains("JISHOGI") || line.contains("DRAW") {
        GameResult::Draw
    } else {
        GameResult::Aborted
    }
}

pub(crate) fn is_adjudication_marker(line: &str) -> bool {
    matches!(
        line,
        "#RESIGN"
            | "#TIME_UP"
            | "#ILLEGAL_MOVE"
            | "#SENNICHITE"
            | "#OUTE_SENNICHITE"
            | "#JISHOGI"
            | "#MAX_MOVES"
    )
}

/// Show the operator the current position and both remaining main times.
pub(crate) fn display_position(
    board: &Board,
    ply: usize,
    our_color: Color,
    ours_ms: u64,
    theirs_ms: u64,
) {
    let (black_ms, white_ms) = if our_color == Color::Black {
        (ours_ms, theirs_ms)
    } else {
        (theirs_ms, ours_ms)
    };
    let mut text = format!(
        "[csa] position ply {ply} remaining black {}.{:03}s white {}.{:03}s\n",
        black_ms / 1000,
        black_ms % 1000,
        white_ms / 1000,
        white_ms % 1000
    );
    for line in crate::moves::board_to_csa_diagram(board) {
        text.push_str("[csa]   ");
        text.push_str(&line);
        text.push('\n');
    }
    let _ = sekirei_core::diag::write_stderr_text(&text);
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HistoryClock {
    pub(crate) remaining_ms: u64,
    pub(crate) increment_ms: Option<u64>,
    pub(crate) unit_ms: u64,
}

/// Replay the consumed times of moves listed in the server's `BEGIN Position`
/// block. Returns `(our_remaining_ms, opponent_remaining_ms, moves_seen)`, or
/// `None` when a time field is malformed or overflows.
pub(crate) fn clocks_after_position_history(
    position_lines: &[String],
    our_color: Color,
    ours: HistoryClock,
    opponent: HistoryClock,
) -> Option<(u64, u64, usize)> {
    let mut our_left = ours.remaining_ms;
    let mut opponent_left = opponent.remaining_ms;
    let mut moves = 0usize;
    for line in position_lines {
        let (token, time) = match line.split_once(',') {
            Some((token, time)) => (token, Some(time)),
            None => (line.as_str(), None),
        };
        if !is_csa_move_token(token) {
            continue;
        }
        let mover = if token.starts_with('+') {
            Color::Black
        } else {
            Color::White
        };
        moves += 1;
        let Some(time) = time else { continue };
        let used_units = time.strip_prefix('T')?.parse::<u64>().ok()?;
        let clock = if mover == our_color { ours } else { opponent };
        let left = if mover == our_color {
            &mut our_left
        } else {
            &mut opponent_left
        };
        let (remaining, _) =
            clock_after_echo(*left, clock.increment_ms, used_units, clock.unit_ms)?;
        *left = remaining;
    }
    Some((our_left, opponent_left, moves))
}

/// The CSA increment is added immediately before this move's time is spent.
pub(crate) fn clock_after_echo(
    remaining_ms: u64,
    increment_ms: Option<u64>,
    used_units: u64,
    unit_ms: u64,
) -> Option<(u64, u64)> {
    let used_ms = used_units.checked_mul(unit_ms)?;
    let available_ms = remaining_ms.saturating_add(increment_ms.unwrap_or(0));
    Some((available_ms.saturating_sub(used_ms), used_ms))
}

/// Parse a `Max_Moves` value. `0` means no limit.
pub(crate) fn parse_max_moves(value: &str) -> Option<Option<usize>> {
    let value = value.trim();
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match value.parse::<usize>() {
        Ok(0) => Some(None),
        Ok(limit) => Some(Some(limit)),
        Err(_) => None,
    }
}

/// Our moves left before `Max_Moves` ends the game, counting this one, once
/// that is fewer than the 30 the time policy assumes by default.
pub(crate) fn our_moves_left(max_moves: Option<usize>, ply_count: usize) -> Option<u64> {
    let left = max_moves?.saturating_sub(ply_count).div_ceil(2).max(1) as u64;
    (left < 30).then_some(left)
}

/// Hard and soft limits for our move. `period_ms` is the increment in a
/// Fischer game and the byoyomi otherwise; `main_ms` excludes it.
pub(crate) fn csa_search_limits(
    policy: TimePolicy,
    fischer_policy: FischerTimePolicy,
    overhead_ms: u64,
    main_ms: u64,
    period_ms: u64,
    is_fischer: bool,
    moves_to_go: Option<u64>,
) -> (Duration, Option<Duration>) {
    match policy {
        TimePolicy::Standard => {
            let (increment_ms, byoyomi_ms) = if is_fischer {
                (period_ms, 0)
            } else {
                (0, period_ms)
            };
            clock_limits(
                main_ms,
                increment_ms,
                byoyomi_ms,
                moves_to_go,
                overhead_ms,
                75,
            )
        }
        TimePolicy::Legacy => {
            let budget_ms = match (is_fischer, fischer_policy) {
                (true, FischerTimePolicy::BankReserve) => {
                    csa_fischer_bank_reserve_budget_ms(main_ms, period_ms)
                }
                _ => csa_think_budget_ms(main_ms, period_ms, is_fischer),
            };
            (Duration::from_millis(budget_ms), None)
        }
    }
}

pub(crate) enum ServerLine<'a> {
    Terminal(GameResult),
    Event(&'a str),
    Move(&'a str),
    Time,
    Other,
}

pub(crate) fn classify_server_line(line: &str) -> ServerLine<'_> {
    if line.starts_with('#') {
        ServerLine::Terminal(parse_game_end(line))
    } else if line.starts_with('%') {
        ServerLine::Event(line)
    } else if line.starts_with('+') || line.starts_with('-') {
        ServerLine::Move(line)
    } else if parse_time_from_echo(line).is_some() {
        ServerLine::Time
    } else {
        ServerLine::Other
    }
}

/// Return a validated bare CSA move from a server line with an optional
/// `,T<units>` suffix. Extra fields and malformed time suffixes are protocol
/// errors rather than ignorable noise.
pub(crate) fn bare_server_move(line: &str) -> Option<&str> {
    let mut parts = line.split(',');
    let token = parts.next()?;
    if !is_csa_move_token(token) {
        return None;
    }
    if let Some(time) = parts.next() {
        parse_time_units(time)?;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(token)
}

/// Conservatively bound a raw CSA time field; our selected Time_Unit is
/// checked separately when the echo updates the clock.
pub(crate) fn parse_time_units(field: &str) -> Option<u64> {
    let units = field.strip_prefix('T')?.parse::<u64>().ok()?;
    units.checked_mul(1_000)?;
    Some(units)
}

/// Parse time units from a CSA echo: "T18" or "+9796FU,T18" → Some(18).
pub(crate) fn parse_time_from_echo(line: &str) -> Option<u64> {
    let t_part = line.rsplit(',').next().unwrap_or(line);
    parse_time_units(t_part)
}
