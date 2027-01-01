//! How much work the mate solver spends, and how little a proof needs.
//!
//! ```text
//! mate_headroom POSITIONS.sfen NODE_LIMIT MAX_PLY > OUT.jsonl
//! ```
//!
//! Each input line starts with an SFEN; text after a tab is copied to the
//! output. `nodes` is the work until the solver finished or reached the limit,
//! so a run with a large limit also answers every smaller one. `proof` is the
//! number of different positions in the proof the solver found: the work left
//! if a model always named the right check first. A shorter proof may exist.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::io::{BufWriter, Write as _};
use std::process::ExitCode;
use std::time::Instant;

use sekirei_core::board::Board;
use sekirei_core::mate::{
    MateAnalysisOutcome, MatePositionPolicy, MateProofLimits, MateProofTree, MateSearchLimits,
    prove_mate_existence, solve_mate_report,
};
use serde_json::{Value, json};

fn positions(board: &Board, tree: &MateProofTree, seen: &mut HashSet<u64>) {
    seen.insert(board.hash());
    let mut visit = |mv, next: &MateProofTree| {
        let mut after = board.clone();
        after.do_move_for_search(mv);
        positions(&after, next, seen);
    };
    match tree {
        MateProofTree::Attack { mv, next } => visit(*mv, next),
        MateProofTree::Defense { replies } => {
            for (mv, next) in replies {
                visit(*mv, next);
            }
        }
    }
}

/// The output for one position, or why it cannot be made.
pub fn measure(line: &str, node_limit: u64, max_ply: u32) -> Result<Value, String> {
    let (sfen, rest) = line.split_once('\t').unwrap_or((line, ""));
    let board = Board::from_sfen(sfen)?;
    let started = Instant::now();
    let report = solve_mate_report(
        &board,
        MateSearchLimits {
            node_limit,
            max_ply,
            ..MateSearchLimits::default()
        },
    );
    let ms = started.elapsed().as_secs_f64() * 1e3;
    let proof = (report.outcome == MateAnalysisOutcome::Mate)
        .then(|| {
            let limits = MateProofLimits {
                search_nodes: node_limit,
                max_ply,
                deadline: None,
                extraction_nodes: 1_000_000,
                verification_nodes: 1_000_000,
            };
            prove_mate_existence(&board, limits, MatePositionPolicy::RequireBothKings).tree
        })
        .flatten()
        .map(|tree| {
            let mut seen = HashSet::new();
            positions(&board, &tree, &mut seen);
            seen.len()
        });
    Ok(json!({
        "sfen": sfen, "rest": rest, "outcome": report.outcome.code(),
        "stop": report.stop.map(|s| s.code()), "nodes": report.nodes, "ms": ms,
        "line": report.line.len(), "proof": proof,
    }))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, nodes, ply] = args.as_slice() else {
        return Err("usage: mate_headroom POSITIONS NODE_LIMIT MAX_PLY".to_owned());
    };
    let nodes = nodes.parse().map_err(|_| "bad node limit")?;
    let ply = ply.parse().map_err(|_| "bad ply limit")?;
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    for line in text.lines() {
        writeln!(out, "{}", measure(line, nodes, ply)?).map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    // Deep proofs recurse further than the default stack allows.
    let worker = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(run)
        .map(std::thread::JoinHandle::join);
    match worker {
        Ok(Ok(Ok(()))) => ExitCode::SUCCESS,
        Ok(Ok(Err(error))) => {
            eprintln!("mate_headroom: {error}");
            ExitCode::FAILURE
        }
        _ => ExitCode::FAILURE,
    }
}
