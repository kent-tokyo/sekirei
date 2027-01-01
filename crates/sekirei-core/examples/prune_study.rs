//! Sample SEARCH_V2's pruning decisions, search each deeper from a cleared
//! table with warm histories, and write one JSON line per decision.
//!
//! prune_study WEIGHTS.bin POSITIONS OUT.jsonl [POSITIONS=400] [PER_KIND=2] [SEED=1] [FV_SCALE=24]

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;

use sekirei_core::entering_king::{EnteringKingRule, check_declaration};
use sekirei_core::halfkp;
use sekirei_core::nnue::load_evaluator;
use sekirei_core::search::{
    MATE_SCORE, PruneKind, SearchBound, SearchConfig, SearchDiagnostics, SearchInfo,
    SearchIteration, Searcher,
};
use sekirei_core::sfen::{move_to_usi, parse_position_cmd_with_history};
use sekirei_core::tt::Tt;

const HASH_MB: usize = 64;
const ROOT_DEPTH: u32 = 12;
const ROOT_NODES: u64 = 1_000_000;
const CHECK_NODES: u64 = 500_000;

/// One result line for `records.jsonl`: completed, bound, score, end reason.
type Verdict = (bool, Option<SearchBound>, Option<i32>, &'static str);

/// Read the result at `target` off a search that deepened through it. Each
/// iteration is the end state of a search limited to that depth.
fn verdict(info: &SearchInfo, trace: &[SearchIteration], target: u32) -> Verdict {
    let reached = trace.iter().find(|it| it.depth == target);
    // A proven mate stops the deepening early.
    let mate = trace
        .iter()
        .find(|it| it.depth <= target && it.score.abs() >= MATE_SCORE - 1000);
    match (mate, reached) {
        (Some(it), _) => (true, Some(it.bound), Some(it.score), "mate"),
        (None, Some(it)) if it.bound != SearchBound::Unknown => {
            (true, Some(it.bound), Some(it.score), "completed")
        }
        _ if info.abort_reason == "budget" => (false, None, None, "node_limit"),
        _ => (false, None, None, "aborted"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "usage: see the top of prune_study.rs");
    let arg = |i: usize, d: u64| args.get(i).map_or(d, |v| v.parse().expect("number"));
    let (positions, per_kind, seed) = (arg(3, 400), arg(4, 2), arg(5, 1));
    load_evaluator(Path::new(&args[0])).expect("load weights");
    halfkp::set_fv_scale(arg(6, 24) as i32).expect("set FV_SCALE");
    let input = std::fs::read_to_string(&args[1]).expect("read positions");
    let mut out = std::fs::File::create(&args[2]).expect("create output");
    let source = Path::new(&args[1]).file_name().unwrap().to_string_lossy();
    let config = SearchConfig {
        max_depth: ROOT_DEPTH,
        node_limit: Some(ROOT_NODES),
        ..SearchConfig::default()
    };

    for (index, line) in input
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .take(positions as usize)
        .enumerate()
    {
        let body = line.strip_prefix("position ").unwrap_or(line);
        let root_command = if body.starts_with("sfen ") || body.starts_with("startpos") {
            body.to_string()
        } else {
            format!("sfen {body}")
        };
        let (root, root_history) =
            parse_position_cmd_with_history(&root_command).expect("position");
        let observer =
            Arc::new(SearchDiagnostics::counters_only().with_prune_samples(per_kind as u8, seed));
        let tt = Tt::new(HASH_MB);
        Searcher::with_diagnostics(tt.clone(), observer.clone()).search_with_history(
            &mut root.clone(),
            config,
            &root_history,
        );
        let collected = observer.prune_samples();
        // One searcher per root keeps the histories the root search built up.
        let searcher = Searcher::new(tt.clone());
        searcher.search_with_history(&mut root.clone(), config, &root_history);
        for sample in collected.samples {
            let cut = sample.cut;
            let kind = cut.kind;
            let (threshold, claim_ge, ref_depth) = match kind {
                PruneKind::NullMove | PruneKind::ProbCut | PruneKind::SmallProbCut => {
                    (cut.beta, true, cut.depth)
                }
                PruneKind::QsStandPat => (cut.beta, true, 1),
                PruneKind::Razor => (cut.alpha, false, cut.depth),
                _ => (-cut.alpha, true, cut.depth - 1),
            };
            if threshold.abs() >= MATE_SCORE - 1000 {
                continue;
            }
            let Some(moves) = sample.replay_moves(&root) else {
                continue;
            };
            let mut moves: Vec<String> = moves.into_iter().map(move_to_usi).collect();
            moves.extend(sample.mv.map(move_to_usi));
            let mut full = root_command.clone();
            if !moves.is_empty() {
                if !full.contains(" moves ") {
                    full.push_str(" moves");
                }
                full.push(' ');
                full.push_str(&moves.join(" "));
            }
            let Ok((mut board, history)) = parse_position_cmd_with_history(&full) else {
                continue;
            };
            if history.outcome_at_current_position().is_some()
                || check_declaration(&board, EnteringKingRule::CsaRule27).eligible()
            {
                continue;
            }
            let base = ref_depth.max(1) as u32;
            tt.clear();
            let (info, trace) = searcher.search_with_history_trace_without_root_mate_safety(
                &mut board,
                SearchConfig {
                    max_depth: base + 4,
                    node_limit: Some(CHECK_NODES),
                    ..SearchConfig::default()
                },
                &history,
            );
            let mut results = String::new();
            for extra in [0, 2, 4] {
                let (_, _, score, _) = verdict(&info, &trace, base + extra);
                let _ = write!(
                    results,
                    "{}{}",
                    if results.is_empty() { "" } else { "," },
                    score.map_or("null".into(), |s| s.to_string())
                );
            }
            let events = collected.events[kind as usize];
            writeln!(
                out,
                "{{\"root\":\"{source}#{index}\",\"kind\":\"{}\",\"depth\":{},\"alpha\":{},\"beta\":{},\
\"raw\":{},\"se\":{},\"cut_node\":{},\"improving\":{},\"tt_hit\":{},\"tt_depth\":{},\
\"in_check\":{},\"check\":{},\"move_count\":{},\"reduction\":{},\"drop\":{},\
\"promote\":{},\"events\":{events},\"threshold\":{threshold},\"ge\":{claim_ge},\"scores\":[{results}]}}",
                kind.name(),
                cut.depth,
                cut.alpha,
                cut.beta,
                cut.raw_eval,
                cut.corrected_eval,
                cut.cut_node,
                cut.improving,
                cut.tt_hit,
                cut.tt_depth,
                cut.in_check,
                cut.gives_check,
                cut.move_count,
                cut.reduction,
                sample.mv.is_some_and(|m| m.from.is_none()),
                sample.mv.is_some_and(|m| m.promote),
            )
            .expect("write");
        }
        eprintln!("root {index}");
    }
}
