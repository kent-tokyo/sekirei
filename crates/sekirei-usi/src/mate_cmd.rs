//! USI `go mate` (tsume search) on top of the three-valued mate solver.
//!
//! The reply keeps the three cases apart, as the USI protocol and cshogi
//! 1.3's DfPn results do:
//!
//! * proven mate: `checkmate <moves>`
//! * proven no mate (search completed without any limit): `checkmate nomate`
//! * anything else (time, `stop`, node budget, ply bound, unverified line):
//!   `checkmate timeout`, preceded by an `info string` naming the reason.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use sekirei_core::mate::{MateAnalysisOutcome, MateSearchLimits, MateSearchReport, MateSearchStop};
use sekirei_core::sfen::move_to_usi;

/// Node budget for one `go mate`; bounds memory of the proof tables.
pub(crate) const GO_MATE_NODE_LIMIT: u64 = 8_000_000;
/// Longest line `go mate` looks for, in plies.
pub(crate) const GO_MATE_MAX_PLY: u32 = 127;

/// Parse `mate <ms>` / `mate infinite` / bare `mate` after `go`.
///
/// Returns `None` when the command is not a mate search. The inner value is
/// the time limit; `None` there means no time limit.
pub(crate) fn parse_go_mate(args: &str) -> Option<Option<Duration>> {
    let mut tokens = args.split_whitespace();
    if tokens.next() != Some("mate") {
        return None;
    }
    Some(match tokens.next() {
        Some("infinite") | None => None,
        Some(ms) => ms.parse::<u64>().ok().map(Duration::from_millis),
    })
}

pub(crate) fn limits(time_limit: Option<Duration>, stop: Arc<AtomicBool>) -> MateSearchLimits {
    MateSearchLimits {
        node_limit: GO_MATE_NODE_LIMIT,
        max_ply: GO_MATE_MAX_PLY,
        deadline: time_limit.map(|limit| Instant::now() + limit),
        stop_flag: Some(stop),
        line_nodes: GO_MATE_NODE_LIMIT,
    }
}

/// USI lines for a finished `go mate`, in output order.
pub(crate) fn render(report: &MateSearchReport, elapsed_ms: u64) -> Vec<String> {
    let mut lines = Vec::with_capacity(2);
    match report.outcome {
        MateAnalysisOutcome::Mate => {
            let pv: Vec<String> = report.line.iter().map(|&m| move_to_usi(m)).collect();
            lines.push(format!(
                "info string mate outcome mate plies {} nodes {} time {elapsed_ms}",
                pv.len(),
                report.nodes
            ));
            lines.push(format!("checkmate {}", pv.join(" ")));
        }
        MateAnalysisOutcome::NoMate => {
            lines.push(format!(
                "info string mate outcome no_mate nodes {} time {elapsed_ms}",
                report.nodes
            ));
            lines.push("checkmate nomate".to_owned());
        }
        MateAnalysisOutcome::Unknown => {
            let reason = report.stop.unwrap_or(MateSearchStop::NodeLimit).code();
            lines.push(format!(
                "info string mate outcome unknown stop {reason} nodes {} time {elapsed_ms}",
                report.nodes
            ));
            lines.push("checkmate timeout".to_owned());
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use sekirei_core::mate::solve_mate_report;
    use sekirei_core::sfen::parse_position_cmd;

    // Mate in 3 (from the Generated Tsume-Shogi v5 test split, CC BY 4.0).
    const MATE3: &str = "sfen 9/9/9/9/9/3+PB4/3gkS3/9/2+R6 b rb3g3s4n4l17p 1";
    // Bare kings: the attacker has no check at all.
    const NO_MATE: &str = "sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1";

    fn run(sfen: &str, limits: MateSearchLimits) -> MateSearchReport {
        solve_mate_report(&parse_position_cmd(sfen).unwrap(), limits)
    }

    #[test]
    fn parses_go_mate_forms() {
        assert_eq!(
            parse_go_mate("mate 1000"),
            Some(Some(Duration::from_millis(1000)))
        );
        assert_eq!(parse_go_mate("mate infinite"), Some(None));
        assert_eq!(parse_go_mate("mate"), Some(None));
        assert_eq!(parse_go_mate("btime 0 wtime 0"), None);
    }

    #[test]
    fn three_outcomes_render_distinctly() {
        let stop = Arc::new(AtomicBool::new(false));
        let mate = run(MATE3, limits(None, Arc::clone(&stop)));
        let lines = render(&mate, 0);
        assert_eq!(lines[1], "checkmate 6f6g 5g4h G*3h");

        let none = run(NO_MATE, limits(None, Arc::clone(&stop)));
        assert_eq!(none.outcome, MateAnalysisOutcome::NoMate);
        assert_eq!(render(&none, 0)[1], "checkmate nomate");

        let budget = run(
            MATE3,
            MateSearchLimits {
                node_limit: 1,
                ..limits(None, Arc::clone(&stop))
            },
        );
        assert_eq!(budget.stop, Some(MateSearchStop::NodeLimit));
        let lines = render(&budget, 0);
        assert!(lines[0].contains("stop node_limit"));
        assert_eq!(lines[1], "checkmate timeout");

        let shallow = run(
            MATE3,
            MateSearchLimits {
                max_ply: 1,
                ..limits(None, Arc::clone(&stop))
            },
        );
        assert_eq!(shallow.outcome, MateAnalysisOutcome::Unknown);
        assert_eq!(shallow.stop, Some(MateSearchStop::DepthLimit));
        assert_eq!(render(&shallow, 0)[1], "checkmate timeout");
    }
}
