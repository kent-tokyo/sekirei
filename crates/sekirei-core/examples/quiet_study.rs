//! Sample the live order of quiet moves and search each sampled position
//! deeper from a fresh state, for `sekirei-next-eval`'s `quiet_records`.
//!
//! ```text
//! quiet_study WEIGHTS.bin POSITIONS OUT.jsonl [ROOT_DEPTH] [PER_DEPTH] [SEED]
//! ```
//!
//! POSITIONS holds one SFEN a line. The deeper search goes two plies beyond the
//! depth the node had, without the game's history. `line` is the root.

#![forbid(unsafe_code)]

use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;

use sekirei_core::halfkp;
use sekirei_core::nnue::load_evaluator;
use sekirei_core::search::{SearchConfig, SearchDiagnostics, Searcher};
use sekirei_core::sfen::{move_to_usi, parse_position_cmd_with_history};
use sekirei_core::tt::Tt;

const HASH_MB: usize = 16;
const MAX_DEPTH: u8 = 10;
const MIN_DEPTH: i32 = 3;
const NODES: u64 = 1_000_000;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "usage: see the top of quiet_study.rs");
    let number = |i: usize, default| args.get(i).map_or(default, |a| a.parse().expect("number"));
    let (root_depth, per_depth, seed) = (number(3, 12), number(4, 1), number(5, 1));
    load_evaluator(Path::new(&args[0])).expect("load weights");
    assert!(halfkp::is_active(), "the study needs a HalfKP network");
    halfkp::set_fv_scale(24).expect("set FV_SCALE");
    let config = |depth: u32| SearchConfig {
        max_depth: depth,
        node_limit: Some(NODES),
        ..SearchConfig::default()
    };
    let positions = std::fs::read_to_string(&args[1]).expect("read positions");
    let mut out = std::fs::File::create(&args[2]).expect("create OUT");
    for (line, sfen) in positions.lines().enumerate() {
        let (root, history) =
            parse_position_cmd_with_history(&format!("sfen {sfen}")).expect("position");
        let observer = Arc::new(SearchDiagnostics::counters_only().with_quiet_samples(
            MAX_DEPTH,
            per_depth as u8,
            seed ^ line as u64,
        ));
        Searcher::with_diagnostics(Tt::new(HASH_MB), observer.clone()).search_with_history(
            &mut root.clone(),
            config(root_depth as u32),
            &history,
        );
        for sample in observer.quiet_samples() {
            if sample.depth < MIN_DEPTH || sample.quiets.is_empty() {
                continue;
            }
            let (board, history) =
                parse_position_cmd_with_history(&format!("sfen {}", sample.sfen)).expect("sample");
            let target = sample.depth as u32 + 2;
            let info = Searcher::new(Tt::new(HASH_MB)).search_with_history(
                &mut board.clone(),
                config(target),
                &history,
            );
            let text =
                |m: Option<_>| m.map_or("null".into(), |m| format!("\"{}\"", move_to_usi(m)));
            let moves: Vec<String> = sample.quiets.iter().map(|&(m, _)| text(Some(m))).collect();
            let keys: Vec<i32> = sample.quiets.iter().map(|&(_, s)| s).collect();
            writeln!(
                out,
                "{{\"line\":{line},\"sfen\":\"{}\",\"depth\":{},\"beta\":{},\"cut_node\":{},\"tt\":{},\
\"quiets\":[{}],\"keys\":{keys:?},\"best\":{},\"score\":{},\"complete\":{}}}",
                sample.sfen,
                sample.depth,
                sample.beta,
                sample.cut_node,
                text(sample.tt_move),
                moves.join(","),
                text(info.best_move),
                info.score,
                !info.aborted && info.depth >= target,
            )
            .expect("write OUT");
        }
    }
}
