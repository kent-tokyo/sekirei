//! Phase 5: self-play with a fixed engine, and what became of some of its
//! opening positions 10, 20 and 40 plies later.
//! See docs/next-opening/phase-5.md.

#![forbid(unsafe_code)]

#[path = "support/arena.rs"]
#[allow(dead_code)]
mod arena;
#[path = "support/games.rs"]
#[allow(dead_code)]
mod games;
mod support;

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use arena::{Turn, limits, new_searcher};
use games::{read_games, yardstick_keys};
use sekirei_book::position_key;
use sekirei_core::eval::evaluate;
use sekirei_core::search::MATE_SCORE;
use sekirei_core::sfen::{board_to_sfen, move_to_usi};
use support::{load_weights, manifest, option, parallel, position, sha256};

const USAGE: &str = "usage: opening_horizon WEIGHTS.bin STARTS_DIR OUT_DIR \
[--nodes 10000] [--games 5000] [--jobs 1]";
const HORIZONS: [usize; 3] = [10, 20, 40];
/// Positions are taken this many plies apart, up to the last opening ply.
const STEP: usize = 6;
const LAST_PLY: usize = 40;

struct Seen {
    sfen: String,
    mv: String,
    still: i32,
    /// `None` for a mate score.
    score: Option<i32>,
}

/// The game as one line, and one line for each chosen position.
fn record(id: usize, start: &[String], nodes: u64) -> (String, String) {
    let searchers = [new_searcher(), new_searcher()];
    let mut seen: Vec<Seen> = Vec::new();
    let (black, plies, end) = arena::play(start, |turn: &Turn| {
        let searcher = &searchers[turn.side as usize];
        searcher.new_search();
        let mut board = turn.board.clone();
        let info = searcher.search_with_history(&mut board, limits(nodes), turn.history);
        seen.push(Seen {
            sfen: board_to_sfen(turn.board),
            mv: info.best_move.map(move_to_usi).unwrap_or_default(),
            still: evaluate(turn.board),
            score: (info.score.abs() < MATE_SCORE - 1000).then_some(info.score),
        });
        (info.best_move, Some(info.score))
    });
    let name = format!("h{id:05}");
    let game = serde_json::json!({
        "game": name,
        "start": start.join(" "),
        "moves": seen.iter().map(|s| s.mv.as_str()).collect::<Vec<_>>().join(" "),
        "scores": seen.iter().map(|s| s.score).collect::<Vec<_>>(),
        "black": black,
        "plies": plies,
        "end": format!("{end:?}"),
    });
    let mut rows = String::new();
    for ply in (start.len() + id % STEP..=LAST_PLY).step_by(STEP) {
        let at = ply - start.len();
        let Some(now) = seen.get(at).filter(|now| now.score.is_some()) else {
            continue;
        };
        // An even number of plies later the same side is to move.
        let later = HORIZONS.map(|h| seen.get(at + h).and_then(|s| s.score));
        let row = serde_json::json!({
            "schema": "next-opening-horizon-v1",
            "game": name,
            "ply": ply,
            "sfen": now.sfen,
            "move": now.mv,
            "static": now.still,
            "short": now.score,
            "later": later,
            "outcome": if ply % 2 == 0 { black } else { -black },
            "plies_left": plies - ply,
        });
        rows.push_str(&row.to_string());
        rows.push('\n');
    }
    (game.to_string() + "\n", rows)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "{USAGE}");
    let nodes = option(&args, "--nodes", 10_000);
    let jobs = option(&args, "--jobs", 1) as usize;
    load_weights(&args[0]);
    let mut used = yardstick_keys();
    let mut unique = HashSet::new();
    let starts: Vec<Vec<String>> = read_games(&Path::new(&args[1]).join("games.tsv"))
        .into_iter()
        .map(|game| game.moves)
        .filter(|moves| {
            let key = position_key(&board_to_sfen(&position(moves).0)).to_string();
            used.insert(key.clone()) && unique.insert(key)
        })
        .take(option(&args, "--games", 5_000) as usize)
        .collect();
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).expect("create OUT_DIR");
    assert!(!out.join("rows.jsonl").exists(), "OUT_DIR is in use");
    let started = Instant::now();
    let done = parallel(starts.len(), jobs, |i| record(i, &starts[i], nodes));
    let (games, rows): (Vec<_>, Vec<_>) = done.into_iter().unzip();
    let rows = rows.concat();
    std::fs::write(out.join("games.jsonl"), games.concat()).expect("write games");
    std::fs::write(out.join("rows.jsonl"), &rows).expect("write rows");
    let run = manifest(serde_json::json!({
        "weights_sha256": sha256(&args[0]),
        "nodes": nodes,
        "games": starts.len(),
        "rows": rows.lines().count(),
        "horizons": HORIZONS,
        "seconds": started.elapsed().as_secs(),
    }));
    let text = serde_json::to_string_pretty(&run).unwrap();
    std::fs::write(out.join("manifest.json"), &text).expect("write manifest");
    println!("{text}");
}
