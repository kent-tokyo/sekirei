//! Run Sekirei's mate solvers on a tab-separated corpus for an oracle diff.
//!
//! ```text
//! mate_oracle_probe < cases.tsv > sekirei.jsonl
//! ```
//!
//! Each input line is `id<TAB>sfen<TAB>max_ply<TAB>node_limit`. Each output
//! line is a JSON object with the three-valued `solve_mate_report` result and
//! its verified mating line, plus the bounded `DfpnSolver` result. It is a
//! diagnostic for `scripts/compare_cshogi_mate_oracle.py`; neither solver's
//! answer is assumed correct here.
//!
//! Pass `--skip-dfpn` to leave out the bounded `DfpnSolver` run (its JSON
//! field becomes `null`); that solver is far slower at long ply limits.
//! Pass `--eval PATH` to load an evaluator first, as the USI engine does
//! before `go mate`; the mate solvers never evaluate, so this only measures
//! evaluator bookkeeping overhead.

use std::io::{BufRead, Write};

use sekirei_core::dfpn::{DfpnConfig, DfpnOutcome, DfpnSolver};
use sekirei_core::mate::{MateSearchLimits, solve_mate_report};
use sekirei_core::sfen::{move_to_usi, parse_position_cmd};

fn main() {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let args: Vec<String> = std::env::args().collect();
    let skip_dfpn = args.iter().any(|arg| arg == "--skip-dfpn");
    if let Some(path) = args
        .iter()
        .position(|arg| arg == "--eval")
        .and_then(|i| args.get(i + 1))
    {
        sekirei_core::nnue::load_evaluator(std::path::Path::new(path)).expect("load evaluator");
    }
    for line in stdin.lock().lines() {
        let line = line.expect("read stdin");
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 4, "expected id, sfen, max_ply, node_limit");
        let (id, sfen) = (fields[0], fields[1]);
        let max_ply: u32 = fields[2].parse().expect("max_ply");
        let node_limit: u64 = fields[3].parse().expect("node_limit");
        let board = match parse_position_cmd(&format!("sfen {sfen}")) {
            Ok(board) => board,
            Err(error) => {
                writeln!(out, "{{\"id\":\"{id}\",\"error\":{:?}}}", error).unwrap();
                continue;
            }
        };
        let started = std::time::Instant::now();
        let report = solve_mate_report(
            &board,
            MateSearchLimits {
                node_limit,
                max_ply,
                ..MateSearchLimits::default()
            },
        );
        let mate_ms = started.elapsed().as_secs_f64() * 1000.0;
        let pv: Vec<String> = report.line.iter().map(|&m| move_to_usi(m)).collect();
        let dfpn_json = if skip_dfpn {
            "null".to_string()
        } else {
            let dfpn = DfpnSolver.solve(
                &board,
                DfpnConfig {
                    max_depth: max_ply.min(u32::from(u16::MAX)) as u16,
                    node_limit,
                    ..DfpnConfig::default()
                },
            );
            let dfpn_outcome = match dfpn.outcome {
                DfpnOutcome::Proven => "mate",
                DfpnOutcome::Disproven => "no_mate",
                DfpnOutcome::Unknown => "unknown",
            };
            format!(
                "{{\"outcome\":\"{dfpn_outcome}\",\"aborted\":{},\"nodes\":{},\"move\":{}}}",
                dfpn.aborted,
                dfpn.nodes,
                dfpn.best_move
                    .map_or("null".to_string(), |m| format!("\"{}\"", move_to_usi(m))),
            )
        };
        writeln!(
            out,
            "{{\"id\":\"{id}\",\"outcome\":\"{}\",\"stop\":{},\"move\":{},\"pv\":[{}],\"nodes\":{},\"ms\":{mate_ms:.3},\"dfpn\":{dfpn_json}}}",
            report.outcome.code(),
            report
                .stop
                .map_or("null".to_string(), |s| format!("\"{}\"", s.code())),
            report
                .mate_move
                .map_or("null".to_string(), |m| format!("\"{}\"", move_to_usi(m))),
            pv.iter()
                .map(|m| format!("\"{m}\""))
                .collect::<Vec<_>>()
                .join(","),
            report.nodes,
        )
        .unwrap();
    }
}
