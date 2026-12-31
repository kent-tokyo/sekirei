//! Sample reverse futility pruning cutoffs, search each cut position deeper
//! from a fresh state, and write the records `sekirei-next-eval` reads.
//!
//! See crates/sekirei-next-eval/README.md for the files and their fields.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use sekirei_core::board::Board;
use sekirei_core::entering_king::{EnteringKingRule, check_declaration};
use sekirei_core::halfkp;
use sekirei_core::nnue::load_evaluator;
use sekirei_core::search::{
    MATE_SCORE, RfpSample, SearchBound, SearchConfig, SearchDiagnostics, SearchInfo,
    SearchIteration, Searcher,
};
use sekirei_core::sfen::{PositionHistory, move_to_usi, parse_position_cmd_with_history};
use sekirei_core::tt::Tt;

const USAGE: &str = "usage: rfp_study WEIGHTS.bin POSITIONS OUT_DIR [--positions 32] [--depth 12] \
[--max-rfp-depth 8] [--per-depth 1] [--nodes 1000000] [--seed 1] [--fv-scale 24] [--only SAMPLE_ID] \
[--max-samples 256] [--max-extra 2] [--warm-history true|false]";
const HASH_MB: usize = 64;

struct Options {
    positions: usize,
    depth: u32,
    max_rfp_depth: u8,
    per_depth: u8,
    nodes: u64,
    seed: u64,
    fv_scale: i32,
    only: Option<String>,
    /// Samples of one run, over all roots.
    max_samples: usize,
    /// Search to `d`, `d + 2`, ... up to `d` plus this.
    max_extra: u32,
    /// Start each repeated search with the histories the root search left
    /// (the table is still empty) instead of empty ones.
    warm_history: bool,
}

fn options(args: &[String]) -> Options {
    let mut o = Options {
        positions: 32,
        depth: 12,
        max_rfp_depth: 8,
        per_depth: 1,
        nodes: 1_000_000,
        seed: 1,
        fv_scale: 24,
        only: None,
        max_samples: 256,
        max_extra: 2,
        warm_history: false,
    };
    for pair in args.chunks(2) {
        let [name, value] = pair else {
            panic!("{USAGE}");
        };
        let number = || value.parse::<u64>().expect(USAGE);
        match name.as_str() {
            "--positions" => o.positions = number() as usize,
            "--depth" => o.depth = number() as u32,
            "--max-rfp-depth" => o.max_rfp_depth = number().try_into().expect(USAGE),
            "--per-depth" => o.per_depth = number().try_into().expect(USAGE),
            "--nodes" => o.nodes = number(),
            "--seed" => o.seed = number(),
            "--fv-scale" => o.fv_scale = number().try_into().expect(USAGE),
            "--only" => o.only = Some(value.clone()),
            "--max-samples" => o.max_samples = number() as usize,
            "--max-extra" => o.max_extra = number() as u32,
            "--warm-history" => o.warm_history = value.parse().expect(USAGE),
            _ => panic!("{USAGE}"),
        }
    }
    o
}

fn command(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn quoted(text: Option<&str>) -> String {
    text.map_or("null".into(), |t| {
        format!("\"{}\"", t.replace('\\', "\\\\").replace('"', "\\\""))
    })
}

fn signature(info: &SearchInfo) -> (Option<String>, i32, u32, u64, Vec<String>) {
    (
        info.best_move.map(move_to_usi),
        info.score,
        info.depth,
        info.nodes,
        info.pv.iter().map(|&m| move_to_usi(m)).collect(),
    )
}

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

/// Rebuild the sample from the root command and its moves alone, and check
/// that the position and its repetition history equal the recorded ones.
fn rebuild(
    root_command: &str,
    root: &Board,
    root_history: &PositionHistory,
    sample: &RfpSample,
) -> Option<(String, Board, PositionHistory)> {
    let moves: Vec<String> = sample
        .replay_moves(root)?
        .into_iter()
        .map(move_to_usi)
        .collect();
    let mut full = root_command.to_string();
    if !moves.is_empty() {
        if !full.contains(" moves ") {
            full.push_str(" moves");
        }
        full.push(' ');
        full.push_str(&moves.join(" "));
    }
    let (board, history) = parse_position_cmd_with_history(&full).ok()?;
    let expected = root_history.entries().iter().chain(&sample.line);
    history.entries().iter().eq(expected).then_some(())?;
    Some((full, board, history))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "{USAGE}");
    let o = options(&args[3..]);
    let weights = Path::new(&args[0]);
    load_evaluator(weights).expect("load weights");
    assert!(halfkp::is_active(), "RFP is studied with a HalfKP network");
    halfkp::set_fv_scale(o.fv_scale).expect("set FV_SCALE");
    let input = std::fs::read_to_string(&args[1]).expect("read positions");
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).expect("create OUT_DIR");

    let started = Instant::now();
    let source = Path::new(&args[1]).file_name().unwrap().to_string_lossy();
    let commit = command("git", &["rev-parse", "HEAD"]);
    let clean = command("git", &["status", "--porcelain", "-uno"]).map(|s| s.is_empty());
    let sha256 = |path: &str| {
        command("shasum", &["-a", "256", path])
            .or_else(|| command("sha256sum", &[path]))
            .and_then(|line| line.split_whitespace().next().map(str::to_string))
    };
    let weights_sha256 = sha256(&args[0]);
    let run_id = format!(
        "{}-{}-{source}-d{}-s{}{}",
        commit.as_deref().map_or("unknown", |c| &c[..7]),
        weights_sha256.as_deref().map_or("unknown", |c| &c[..8]),
        o.depth,
        o.seed,
        if o.warm_history { "-warm" } else { "" }
    );
    let config = SearchConfig {
        max_depth: o.depth,
        node_limit: Some(o.nodes),
        ..SearchConfig::default()
    };

    let mut records = String::new();
    let mut details = String::new();
    let (mut roots, mut kept, mut over_cap, mut mismatched) = (0, 0, 0, 0);
    let (mut below_null, mut incomplete_roots) = (0, 0);
    let mut events = Vec::new();
    let (mut plain_time, mut observed_time) = (Vec::new(), Vec::new());
    let mut research_nodes = 0;
    for (index, line) in input
        .lines()
        .map(str::trim)
        .enumerate()
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
        .take(o.positions)
    {
        let root_id = format!("{source}#{}", index + 1);
        if o.only
            .as_ref()
            .is_some_and(|id| !id.starts_with(&format!("{root_id}/")))
        {
            continue;
        }
        let body = line.strip_prefix("position ").unwrap_or(line);
        let root_command = if body.starts_with("sfen ") || body.starts_with("startpos") {
            body.to_string()
        } else {
            format!("sfen {body}")
        };
        let (root, root_history) =
            parse_position_cmd_with_history(&root_command).expect("position");
        roots += 1;

        // The observer must not change the search.
        let clock = Instant::now();
        let plain = Searcher::new(Tt::new(HASH_MB)).search_with_history(
            &mut root.clone(),
            config,
            &root_history,
        );
        plain_time.push(clock.elapsed().as_secs_f64());
        let observer = Arc::new(SearchDiagnostics::counters_only().with_rfp_samples(
            o.max_rfp_depth,
            o.per_depth,
            o.seed,
        ));
        let clock = Instant::now();
        let observed = Searcher::with_diagnostics(Tt::new(HASH_MB), observer.clone())
            .search_with_history(&mut root.clone(), config, &root_history);
        observed_time.push(clock.elapsed().as_secs_f64());
        assert_eq!(
            signature(&plain),
            signature(&observed),
            "observation changed the search of {root_id}"
        );
        incomplete_roots += u32::from(observed.aborted);

        let collected = observer.rfp_samples();
        below_null += collected.below_null_move;
        events.resize(events.len().max(collected.events_by_depth.len()), 0u64);
        for (sum, n) in events.iter_mut().zip(&collected.events_by_depth) {
            *sum += n;
        }
        let mut ordinals = vec![0u32; usize::from(o.max_rfp_depth) + 1];
        for sample in collected.samples {
            let cut = sample.cut;
            let depth = cut.depth as u32;
            ordinals[depth as usize] += 1;
            if kept == o.max_samples {
                over_cap += 1;
                continue;
            }
            kept += 1;
            let sample_id = format!("{root_id}/d{depth}/{}", ordinals[depth as usize]);
            if o.only.as_ref().is_some_and(|id| *id != sample_id) {
                continue;
            }
            let rebuilt = rebuild(&root_command, &root, &root_history, &sample);
            let targets: Vec<u32> = (0..=o.max_extra).step_by(2).map(|e| depth + e).collect();
            let mut verdicts: Vec<Verdict> =
                vec![(false, None, None, "history_mismatch"); targets.len()];
            let mut trace_json = String::new();
            if let Some((_, board, history)) = &rebuilt {
                let ended = if history.outcome_at_current_position().is_some() {
                    Some("repetition")
                } else if check_declaration(board, EnteringKingRule::CsaRule27).eligible() {
                    Some("declaration")
                } else {
                    None
                };
                if let Some(reason) = ended {
                    verdicts.fill((true, None, None, reason));
                } else {
                    // The cut node becomes the root, where RFP does not apply.
                    let tt = Tt::new(HASH_MB);
                    let searcher = Searcher::new(tt.clone());
                    if o.warm_history {
                        searcher.search_with_history(&mut root.clone(), config, &root_history);
                        tt.clear();
                    }
                    let (info, trace) = searcher
                        .search_with_history_trace_without_root_mate_safety(
                            &mut board.clone(),
                            SearchConfig {
                                max_depth: depth + o.max_extra,
                                node_limit: Some(o.nodes),
                                ..SearchConfig::default()
                            },
                            history,
                        );
                    research_nodes += info.nodes;
                    verdicts = targets
                        .iter()
                        .map(|&target| verdict(&info, &trace, target))
                        .collect();
                    for it in &trace {
                        let pv: Vec<String> = it.pv.iter().map(|&m| move_to_usi(m)).collect();
                        let _ = write!(
                            trace_json,
                            "{}{{\"depth\":{},\"bound\":\"{}\",\"score\":{},\"nodes\":{},\"pv\":\"{}\"}}",
                            if trace_json.is_empty() { "" } else { "," },
                            it.depth,
                            it.bound.as_str(),
                            it.score,
                            it.nodes,
                            pv.join(" ")
                        );
                    }
                }
            } else {
                mismatched += 1;
            }
            for (target, (completed, bound, score, end)) in targets.into_iter().zip(verdicts) {
                let _ = writeln!(
                    records,
                    "{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"sample_id\":\"{sample_id}\",\
\"root_id\":\"{root_id}\",\"depth\":{depth},\"beta\":{},\"raw_eval\":{},\"eval\":{},\"margin\":{},\"improving\":{},\
\"stratum_events\":{},\"target_depth\":{target},\"completed\":{completed},\"bound\":{},\"score\":{},\
\"end_reason\":\"{end}\"}}",
                    cut.beta,
                    cut.raw_eval,
                    cut.eval,
                    cut.margin,
                    cut.improving,
                    collected.events_by_depth[depth as usize],
                    quoted(bound.map(SearchBound::as_str)),
                    score.map_or("null".into(), |s| s.to_string()),
                );
            }
            let _ = writeln!(
                details,
                "{{\"run_id\":\"{run_id}\",\"sample_id\":\"{sample_id}\",\"root\":\"{root_command}\",\
\"position\":{},\"sfen\":\"{}\",\"ply\":{},\"depth\":{depth},\"entry_depth\":{},\"alpha\":{},\"beta\":{},\
\"raw_eval\":{},\"corrected_eval\":{},\"eval\":{},\"margin\":{},\"improving\":{},\"opponent_worsening\":{},\
\"cut_node\":{},\"tt_hit\":{},\"tt_capture\":{},\"returned\":{},\"revisits\":{},\"iterations\":[{trace_json}]}}",
                quoted(rebuilt.as_ref().map(|(full, _, _)| full.as_str())),
                sample.sfen,
                cut.ply,
                cut.entry_depth,
                cut.alpha,
                cut.beta,
                cut.raw_eval,
                cut.corrected_eval,
                cut.eval,
                cut.margin,
                cut.improving,
                cut.opponent_worsening,
                cut.cut_node,
                cut.tt_hit,
                cut.tt_capture,
                cut.returned,
                sample.revisits,
            );
        }
    }
    let cpu = command("sysctl", &["-n", "machdep.cpu.brand_string"]).or_else(|| {
        let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let line = info.lines().find(|l| l.starts_with("model name"))?;
        Some(line.split_once(':')?.1.trim().to_string())
    });
    let sum = |times: &[f64]| times.iter().sum::<f64>();
    let run = format!(
        "{{\n  \"schema_version\": 1,\n  \"run_id\": \"{run_id}\",\n  \"commit\": {},\n  \
\"tracked_files_clean\": {},\n  \"build\": \"{} tune\",\n  \"cpu\": {},\n  \"weights_sha256\": {},\n  \
\"fv_scale\": {},\n  \"positions_file\": {},\n  \"positions_sha256\": {},\n  \"roots\": {roots},\n  \
\"roots_stopped_by_node_limit\": {incomplete_roots},\n  \"threads\": 1,\n  \"hash_mb\": {HASH_MB},\n  \
\"search_depth\": {},\n  \"node_limit\": {},\n  \"seed\": {},\n  \"max_rfp_depth\": {},\n  \
\"samples_per_root_and_depth\": {},\n  \"max_extra\": {},\n  \"warm_history\": {},\n  \"samples\": {kept},\n  \"samples_over_cap\": {over_cap},\n  \
\"history_mismatches\": {mismatched},\n  \"rfp_cutoffs_by_depth\": {events:?},\n  \
\"rfp_cutoffs_below_null_move\": {below_null},\n  \"observation_changed_search\": false,\n  \
\"plain_seconds\": {:.3},\n  \"observed_seconds\": {:.3},\n  \"research_nodes\": {research_nodes},\n  \
\"total_seconds\": {:.1}\n}}\n",
        quoted(commit.as_deref()),
        clean.map_or("null".into(), |c| c.to_string()),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        quoted(cpu.as_deref()),
        quoted(weights_sha256.as_deref()),
        o.fv_scale,
        quoted(Some(&args[1])),
        quoted(sha256(&args[1]).as_deref()),
        o.depth,
        o.nodes,
        o.seed,
        o.max_rfp_depth,
        o.per_depth,
        o.max_extra,
        o.warm_history,
        sum(&plain_time),
        sum(&observed_time),
        started.elapsed().as_secs_f64(),
    );
    for (name, text) in [
        ("records.jsonl", &records),
        ("samples.jsonl", &details),
        ("run.json", &run),
    ] {
        std::fs::write(out.join(name), text).expect("write output");
    }
    print!("{run}");
}
