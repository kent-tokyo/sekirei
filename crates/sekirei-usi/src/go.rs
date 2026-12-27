//! Parsing and budgeting for the USI `go` command.

use std::time::Duration;

use sekirei_core::{color::Color, search::SearchConfig, time_budget};

/// Which per-move time policy `go` applies to clock-based searches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TimePolicy {
    /// Hard and soft limits (`time_budget::clock_limits`).
    #[default]
    Standard,
    /// The CSA client's historical hard-only budget, for comparison matches.
    CsaLegacy,
}

pub(crate) fn parse(
    args: &str,
    side: Color,
    overhead_ms: u64,
    pondering: bool,
    multi_pv: u32,
    increment_use_percent: u64,
    policy: TimePolicy,
) -> SearchConfig {
    let mut btime: Option<u64> = None;
    let mut wtime: Option<u64> = None;
    let mut byoyomi: Option<u64> = None;
    let mut binc: Option<u64> = None;
    let mut winc: Option<u64> = None;
    let mut movestogo: Option<u64> = None;
    let mut movetime: Option<u64> = None;
    let mut depth: Option<u32> = None;
    let mut nodes: Option<u64> = None;
    let mut infinite = false;

    let tokens: Vec<&str> = args.split_whitespace().collect();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "btime" => {
                i += 1;
                btime = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "wtime" => {
                i += 1;
                wtime = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "byoyomi" => {
                i += 1;
                byoyomi = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "binc" => {
                i += 1;
                binc = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "winc" => {
                i += 1;
                winc = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "movestogo" => {
                i += 1;
                movestogo = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "movetime" => {
                i += 1;
                movetime = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "depth" => {
                i += 1;
                depth = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "nodes" => {
                i += 1;
                nodes = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "infinite" => infinite = true,
            _ => {}
        }
        i += 1;
    }

    let has_clock = btime.is_some() || wtime.is_some() || byoyomi.is_some() || movetime.is_some();
    let (time_limit, soft_limit) = if infinite || pondering {
        (None, None)
    } else if let Some(mt) = movetime {
        (
            Some(Duration::from_millis(mt.saturating_sub(overhead_ms))),
            None,
        )
    } else if depth.is_some() && !has_clock {
        (None, None)
    } else if has_clock {
        let our_time = match side {
            Color::Black => btime.unwrap_or(0),
            Color::White => wtime.unwrap_or(0),
        };
        let increment = match side {
            Color::Black => binc.unwrap_or(0),
            Color::White => winc.unwrap_or(0),
        };
        let byo_ms = byoyomi.unwrap_or(0);
        match policy {
            TimePolicy::Standard => {
                let (hard, soft) = time_budget::clock_limits(
                    our_time,
                    increment,
                    byo_ms,
                    movestogo,
                    overhead_ms,
                    increment_use_percent,
                );
                (Some(hard), soft)
            }
            TimePolicy::CsaLegacy => {
                // The CSA client's historical budget: one hard limit, no soft
                // limit. CSA passes the increment, or else the byoyomi, as
                // the period.
                let is_fischer = increment > 0;
                let period = if is_fischer { increment } else { byo_ms };
                let budget = time_budget::csa_legacy_budget_ms(our_time, period, is_fischer);
                (Some(Duration::from_millis(budget.max(1))), None)
            }
        }
    } else {
        (None, None)
    };

    SearchConfig {
        max_depth: depth.unwrap_or(50),
        time_limit,
        node_limit: nodes,
        soft_limit,
        multi_pv,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_move_time_respects_short_requests_and_overhead() {
        for (requested, overhead, expected) in [(20, 4, 16), (2, 0, 2), (20, 30, 0), (300, 50, 250)]
        {
            let limits = parse(
                &format!("movetime {requested}"),
                Color::Black,
                overhead,
                false,
                1,
                75,
                TimePolicy::Standard,
            );
            assert_eq!(limits.time_limit, Some(Duration::from_millis(expected)));
            assert_eq!(limits.soft_limit, None);
        }
    }

    #[test]
    fn zero_increment_percentage_restores_the_combined_clock_budget() {
        let config = parse(
            "btime 60000 wtime 60000 binc 3000 winc 3000 movestogo 30",
            Color::Black,
            0,
            false,
            1,
            0,
            TimePolicy::Standard,
        );

        assert_eq!(config.time_limit, Some(Duration::from_millis(3150)));
        assert_eq!(config.soft_limit, Some(Duration::from_millis(1680)));
    }

    #[test]
    fn csa_legacy_policy_spends_one_hard_budget_without_a_soft_limit() {
        let config = parse(
            "btime 900000 wtime 900000 binc 5000 winc 5000",
            Color::White,
            50,
            false,
            1,
            75,
            TimePolicy::CsaLegacy,
        );
        assert_eq!(config.time_limit, Some(Duration::from_millis(19_000)));
        assert_eq!(config.soft_limit, None);

        let byoyomi = parse(
            "btime 0 wtime 0 byoyomi 5000",
            Color::Black,
            50,
            false,
            1,
            75,
            TimePolicy::CsaLegacy,
        );
        assert_eq!(byoyomi.time_limit, Some(Duration::from_millis(4_000)));
        assert_eq!(byoyomi.soft_limit, None);
    }
}
