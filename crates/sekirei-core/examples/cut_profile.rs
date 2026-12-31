//! Move-ordering profile: where the beta cutoffs of the main search fall in
//! the move order, for fixed-depth or fixed-node searches of a position list.
//!
//! ```text
//! cut_profile <nn.bin|none> <positions.txt> [count] [depth] [fv_scale] [NAME=value ...] [--nodes=N] [--json]
//! ```
//!
//! Pass `none` as the evaluator to profile the material-only search without
//! reading an NNUE owned by another experiment. `positions.txt` holds USI
//! `position ...` lines. Every position gets one
//! fresh single-thread search to `depth` or the optional node cap. `NAME=value`
//! sets search parameters (tune builds). Prints the share of cutoffs by the position of the cutoff
//! move (quiet and other cutoff moves), fail-low nodes and total nodes.
//! A build with the tune feature also counts the first pruning reason for
//! each rejected move in the V2 move loop. Diagnostics only.

use sekirei_core::halfkp;
use sekirei_core::nnue::load_evaluator;
use sekirei_core::search::{CUT_BUCKETS, SearchConfig, SearchDiagnostics, Searcher, params};
use sekirei_core::sfen::{move_to_usi, parse_position_cmd_with_history};
use sekirei_core::tt::Tt;
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::Arc;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let json = args.iter().any(|arg| arg == "--json");
    let mut node_limit = None;
    args.retain(|arg| {
        if let Some(nodes) = arg.strip_prefix("--nodes=") {
            assert!(node_limit.is_none(), "only one --nodes limit is allowed");
            node_limit = Some(nodes.parse::<NonZeroU64>().expect("positive --nodes").get());
            return false;
        }
        arg != "--json"
    });
    assert!(
        args.len() >= 2,
        "usage: cut_profile <nn.bin|none> <positions.txt> [count] [depth] [fv_scale] [NAME=value ...] [--nodes=N] [--json]"
    );
    let king_zone = std::env::var_os("CP_KING_ZONE");
    #[cfg(not(feature = "king-zone"))]
    assert!(
        king_zone.is_none(),
        "CP_KING_ZONE requires --features king-zone"
    );
    let evaluator = if args[0] == "none" {
        "material"
    } else {
        load_evaluator(Path::new(&args[0])).expect("load evaluator");
        "nnue"
    };
    #[cfg(feature = "king-zone")]
    if let Some(path) = king_zone {
        assert!(halfkp::is_active(), "CP_KING_ZONE requires HalfKP weights");
        let text = std::fs::read_to_string(path).expect("king-zone weight file");
        sekirei_core::king_zone::KingZoneWeights::parse(&text)
            .expect("parse king-zone weight file")
            .install()
            .expect("load king-zone weight file");
    }
    let text = std::fs::read_to_string(&args[1]).expect("positions");
    let count: usize = args.get(2).map_or(40, |s| s.parse().unwrap());
    let depth: u32 = args.get(3).map_or(10, |s| s.parse().unwrap());
    if let Some(scale) = args.get(4) {
        halfkp::set_fv_scale(scale.parse().unwrap()).unwrap();
    }
    for kv in args.iter().skip(5) {
        let (k, v) = kv.split_once('=').expect("NAME=value");
        let k = k.strip_prefix("T_").unwrap_or(k);
        assert!(
            params::set(k, v.parse().unwrap()),
            "unknown or fixed parameter {k}"
        );
    }
    let positions: Vec<String> = text
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                None
            } else if let Some(body) = line.strip_prefix("position ") {
                Some(body.to_owned())
            } else if matches!(line.split_whitespace().next(), Some("startpos" | "sfen")) {
                Some(line.to_owned())
            } else {
                Some(format!("sfen {line}"))
            }
        })
        .take(count)
        .collect();
    assert!(
        !positions.is_empty(),
        "positions file has no usable positions"
    );
    let mut cuts = [[0u64; CUT_BUCKETS]; 4];
    let mut loops = [0u64; 2];
    let (mut pv_calls, mut lw, mut sw) = (0u64, [0u64; 2], [0u64; 2]);
    let mut rs = [0u64; 3];
    let mut stages = [0u64; 4];
    let mut ex = [0u64; 8];
    #[cfg(feature = "tune")]
    let mut move_pruning = [0u64; 6];
    let mut chk = [0u64; 2];
    let mut table = [[0u64; 9]; 17];
    let mut fail_low = 0u64;
    let mut ttq = [[0u64; 18]; 2];
    let mut ttp = [[0u64; 4]; 17];
    let mut v2n = [[0u64; 4]; 17];
    let mut mk = [[0u64; 8]; 16];
    let mut nodes = 0u64;
    let mut ab = 0u64;
    let mut qs = 0u64;
    let mut evals = 0u64;
    let mut qsearch = [0u64; 10];
    let mut elapsed_ns = 0u128;
    let mut decisions = Vec::with_capacity(positions.len());
    #[cfg(feature = "tune")]
    let mut research = Vec::with_capacity(positions.len());
    for body in &positions {
        let (mut board, history) = parse_position_cmd_with_history(body).expect("parse");
        let diagnostics = Arc::new(SearchDiagnostics::new());
        let searcher = Searcher::with_diagnostics(
            Tt::new(
                std::env::var("CP_HASH")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(64),
            ),
            diagnostics.clone(),
        );
        let info = searcher.search_with_history(
            &mut board,
            SearchConfig {
                max_depth: depth,
                node_limit,
                ..SearchConfig::default()
            },
            &history,
        );
        elapsed_ns += info.elapsed.as_nanos();
        decisions.push(format!(
            "{}:{}:{}",
            info.best_move
                .map(move_to_usi)
                .unwrap_or_else(|| "resign".to_owned()),
            info.score,
            info.depth,
        ));
        let t = diagnostics.depth_table();
        for d in 0..17 {
            for k in 0..9 {
                table[d][k] += t[d][k];
            }
        }
        let c2 = diagnostics.searched_check_counts();
        chk[0] += c2[0];
        chk[1] += c2[1];
        let e8 = diagnostics.exit_counts();
        for i in 0..8 {
            ex[i] += e8[i];
        }
        let r3 = diagnostics.research_counts();
        for i in 0..3 {
            rs[i] += r3[i];
        }
        #[cfg(feature = "tune")]
        for (total, count) in move_pruning
            .iter_mut()
            .zip(diagnostics.v2_move_pruning_counts())
        {
            *total += count;
        }
        let s4 = diagnostics.move_stage_counts();
        for i in 0..4 {
            stages[i] += s4[i];
        }
        let (pc, l2, s2) = diagnostics.window_counts();
        pv_calls += pc;
        for i in 0..2 {
            lw[i] += l2[i];
            sw[i] += s2[i];
        }
        let k = diagnostics.move_kind_counts();
        for r in 0..16 {
            for i in 0..8 {
                mk[r][i] += k[r][i];
            }
        }
        let vn = diagnostics.v2_node_counts();
        for r in 0..17 {
            for i in 0..4 {
                v2n[r][i] += vn[r][i];
            }
        }
        let tp = diagnostics.tt_probe_counts();
        for r in 0..17 {
            for i in 0..4 {
                ttp[r][i] += tp[r][i];
            }
        }
        let tq = diagnostics.tt_quiet_cut_counts();
        for r in 0..2 {
            for i in 0..18 {
                ttq[r][i] += tq[r][i];
            }
        }
        let (c, f, l) = diagnostics.cut_histogram();
        loops[0] += l[0];
        loops[1] += l[1];
        for r in 0..4 {
            for b in 0..CUT_BUCKETS {
                cuts[r][b] += c[r][b];
            }
        }
        fail_low += f;
        nodes += info.nodes;
        let snapshot = diagnostics.snapshot();
        ab += snapshot.alpha_beta_calls;
        qs += snapshot.quiescence_calls;
        evals += snapshot.static_evaluations;
        let q = diagnostics.qsearch_counts();
        for i in 0..qsearch.len() {
            qsearch[i] += q[i];
        }
        #[cfg(feature = "tune")]
        research.push(diagnostics.v2_research());
    }
    let total: u64 = cuts.iter().flatten().sum();
    let labels = [
        "1", "2", "3", "4", "5-6", "7-8", "9-12", "13-16", "17-32", "33+",
    ];
    let node_limit_label = node_limit.map_or_else(|| "null".to_owned(), |nodes| nodes.to_string());
    if json {
        #[cfg(feature = "tune")]
        let research_fields = format!(
            ",\"v2_research\":[{}]",
            research
                .iter()
                .map(|s| {
                    let root = s
                        .root_move_nodes
                        .iter()
                        .map(|(depth, mv, nodes)| format!("[{depth},{mv:?},{nodes}]"))
                        .collect::<Vec<_>>()
                        .join(",");
                    format!(
                        "{{\"tt_move\":{:?},\"singular\":{:?},\"probcut\":{:?},\"child_tt\":{:?},\"root_move_nodes\":[{root}]}}",
                        s.tt_move, s.singular, s.probcut, s.child_tt
                    )
                })
                .collect::<Vec<_>>()
                .join(",")
        );
        #[cfg(not(feature = "tune"))]
        let research_fields = "";
        #[cfg(feature = "tune")]
        let pruning = format!(
            ",\"v2_move_pruning\":{{\"late_move\":{},\"tactical_futility\":{},\"tactical_see\":{},\"quiet_history\":{},\"quiet_futility\":{},\"quiet_see\":{}}}",
            move_pruning[0],
            move_pruning[1],
            move_pruning[2],
            move_pruning[3],
            move_pruning[4],
            move_pruning[5],
        );
        #[cfg(not(feature = "tune"))]
        let pruning = "";
        println!(
            "{{\"schema\":\"sekirei.search-tree-profile.v1\",\"evaluator\":\"{evaluator}\",\"positions\":{},\"depth\":{depth},\"node_limit\":{node_limit_label},\"elapsed_ns\":{elapsed_ns},\"decisions\":{:?},\"nodes\":{nodes},\"alpha_beta_calls\":{ab},\"quiescence_calls\":{qs},\"static_evaluations\":{evals},\"cutoffs\":{total},\"fail_low_nodes\":{fail_low},\"loop_nodes\":{:?},\"pv_calls\":{pv_calls},\"loop_by_window\":{:?},\"searched_by_window\":{:?},\"research\":{:?},\"move_stages\":{:?},\"searched_checks\":{:?},\"exits\":{:?},\"qsearch\":{:?},\"depth_table\":{:?},\"cut_histogram\":{:?},\"move_kinds\":{:?},\"v2_nodes\":{:?},\"tt_probes\":{:?},\"tt_quiet_cut\":{:?}{pruning}{research_fields}}}",
            positions.len(),
            decisions,
            loops,
            lw,
            sw,
            rs,
            stages,
            chk,
            ex,
            qsearch,
            table,
            cuts,
            mk,
            v2n,
            ttp,
            ttq,
        );
        return;
    }
    #[cfg(feature = "tune")]
    for (index, stats) in research.iter().enumerate() {
        println!("position {} v2_research: {stats:?}", index + 1);
    }
    if let Some(nodes) = node_limit {
        println!("node cap {nodes} per position");
    }
    println!(
        "positions {} depth {depth} nodes/pos {} ab/pos {} cutoffs {total} fail-low nodes {fail_low} loop nodes without/with TT move {}/{}",
        positions.len(),
        nodes / positions.len() as u64,
        ab / positions.len() as u64,
        loops[0],
        loops[1]
    );
    let per = |a: u64, b: u64| a as f64 / b.max(1) as f64;
    println!(
        "pv calls/pos {}  loop nodes null/pv {}/{}  moves searched per loop node null {:.2} pv {:.2}",
        pv_calls / positions.len() as u64,
        lw[0],
        lw[1],
        per(sw[0], lw[0]),
        per(sw[1], lw[1])
    );
    println!(
        "reduced probes {}  full-depth re-searches {} ({:.1}%)  full-window re-searches {}",
        rs[0],
        rs[1],
        100.0 * per(rs[1], rs[0]),
        rs[2]
    );
    println!(
        "move stages: quiet entered {} skipped {} quiets scored {} losing tacticals entered {}",
        stages[0], stages[1], stages[2], stages[3]
    );
    #[cfg(feature = "tune")]
    println!(
        "V2 moves pruned: late move {}, tactical futility {}, tactical SEE {}, quiet history {}, quiet futility {}, quiet SEE {}",
        move_pruning[0],
        move_pruning[1],
        move_pruning[2],
        move_pruning[3],
        move_pruning[4],
        move_pruning[5]
    );
    let np = positions.len() as u64;
    println!(
        "later moves searched that give check: null {} of {} ({:.1}%), pv {} of {} ({:.1}%)",
        chk[0],
        sw[0] - lw[0],
        100.0 * per(chk[0], sw[0] - lw[0]),
        chk[1],
        sw[1] - lw[1],
        100.0 * per(chk[1], sw[1] - lw[1])
    );
    println!(
        "exits/pos: depth0 {} tt {} mate1 {} rfp {} razor {} probcut {} null-cut {} null-failed {}",
        ex[0] / np,
        ex[1] / np,
        ex[2] / np,
        ex[3] / np,
        ex[4] / np,
        ex[5] / np,
        ex[6] / np,
        ex[7] / np
    );
    println!(
        "qsearch: calls {} in-check {} tt-cut {} stand-pat-cut {} terminal {} moves {} beta-cut {} depth-cap {} mate1 {} delta {}",
        qsearch[0],
        qsearch[1],
        qsearch[2],
        qsearch[3],
        qsearch[4],
        qsearch[5],
        qsearch[6],
        qsearch[7],
        qsearch[8],
        qsearch[9],
    );
    println!(" r     calls    TT razor   RFP   NMP    PC mate1  loop ch/node ch/loop");
    for (d, row) in table.iter().enumerate().skip(1) {
        let n = row[0];
        if n == 0 {
            continue;
        }
        let f = |k: usize| 100.0 * row[k] as f64 / n as f64;
        println!(
            "{d:2} {n:9} {:5.1} {:5.1} {:5.1} {:5.1} {:5.1} {:5.1} {:5.1} {:7.2} {:7.2}",
            f(1),
            f(2),
            f(3),
            f(4),
            f(5),
            f(6),
            f(7),
            row[8] as f64 / n as f64,
            row[8] as f64 / row[7].max(1) as f64
        );
    }
    // Shares within each row: where the cutoff move stood.
    let names = ["no TT, quiet", "no TT, other", "TT, quiet", "TT, other"];
    for (r, name) in names.iter().enumerate() {
        let row: u64 = cuts[r].iter().sum();
        let cells: Vec<String> = labels
            .iter()
            .zip(&cuts[r])
            .map(|(l, &v)| format!("{l}:{:.1}", 100.0 * v as f64 / row.max(1) as f64))
            .collect();
        println!("{name:>13} {row:8} {}", cells.join(" "));
    }
    let first: u64 = (0..4).map(|r| cuts[r][0]).sum();
    let late: u64 = (0..4)
        .map(|r| (6..CUT_BUCKETS).map(|b| cuts[r][b]).sum::<u64>())
        .sum();
    let pct = |v: u64| 100.0 * v as f64 / total.max(1) as f64;
    println!("first move {:.2}%  move 9+ {:.2}%", pct(first), pct(late));
    if mk.iter().any(|row| row[0] > 0) {
        println!(
            "d chk    first     capt    promo  chkdrop  chkmove    qdrop    qmove  checks%(later)"
        );
        for d in 1..8 {
            for ic in 0..2 {
                let row = &mk[d * 2 + ic];
                let later: u64 = row[1..7].iter().sum();
                println!(
                    "{d} {ic}   {}  {:5.1}",
                    row[..7]
                        .iter()
                        .map(|v| format!("{v:8}"))
                        .collect::<Vec<_>>()
                        .join(" "),
                    100.0 * (row[3] + row[4]) as f64 / later.max(1) as f64
                );
            }
        }
    }
    if v2n.iter().any(|row| row[0] > 0) {
        println!(" r  v2nodes  ttpv%  eval>=beta%  incheck%");
        for (r, row) in v2n.iter().enumerate().skip(1) {
            if row[0] > 0 {
                let q = |i: usize| 100.0 * row[i] as f64 / row[0] as f64;
                println!("{r:2} {:8} {:6.1} {:11.1} {:9.1}", row[0], q(1), q(2), q(3));
            }
        }
    }
    println!(" r   probes   hit%  dep>=d%  dep>=d-1%");
    for (r, row) in ttp.iter().enumerate().skip(1) {
        if row[0] > 0 {
            let q = |i: usize| 100.0 * row[i] as f64 / row[0] as f64;
            println!("{r:2} {:8} {:6.1} {:7.1} {:8.1}", row[0], q(1), q(2), q(3));
        }
    }
    println!(
        "quiet TT move: share of its cutoffs made by the TT move, by bound and node depth - entry depth"
    );
    for (b, name) in ["exact", "lower", "upper"].iter().enumerate() {
        let cells: Vec<String> = ["<=0", "1", "2", "3", "4-5", "6+"]
            .iter()
            .enumerate()
            .map(|(g, lab)| {
                let (a, z) = (ttq[0][b * 6 + g], ttq[1][b * 6 + g]);
                format!(
                    "{lab}:{}/{:.1}%",
                    a + z,
                    100.0 * a as f64 / (a + z).max(1) as f64
                )
            })
            .collect();
        println!("  {name:5} {}", cells.join(" "));
    }
}
