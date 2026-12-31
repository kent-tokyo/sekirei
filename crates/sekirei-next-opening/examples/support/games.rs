//! Shared by the programs that search positions of the held-out games.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use sekirei_book::position_key;
use sekirei_core::search::{MATE_SCORE, SearchBound};
use sekirei_core::sfen::{board_to_sfen, parse_position_cmd_with_history};
use sekirei_next_opening::book::{Decision, parse_decision};
use sekirei_next_opening::trace::{Score, ScoreBound, ScoreKind};

fn bound(bound: SearchBound) -> Option<ScoreBound> {
    match bound {
        SearchBound::Exact => Some(ScoreBound::Exact),
        SearchBound::Lower => Some(ScoreBound::Lower),
        SearchBound::Upper => Some(ScoreBound::Upper),
        SearchBound::Unknown => None,
    }
}

pub fn score(value: i32, proof: SearchBound) -> Option<Score> {
    let bound = bound(proof)?;
    Some(if value.abs() >= MATE_SCORE - 1000 {
        Score {
            kind: ScoreKind::Mate,
            bound,
            value: value.signum() * (MATE_SCORE - value.abs()),
        }
    } else {
        Score {
            kind: ScoreKind::Cp,
            bound,
            value,
        }
    })
}

/// Start positions of the official sets, only to keep them out of the sample.
pub fn yardstick_keys() -> HashSet<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/yardstick");
    ["sprt.sfen", "gauge.sfen"]
        .iter()
        .flat_map(|name| {
            let text = std::fs::read_to_string(root.join(name)).expect("yardstick set");
            text.lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| {
                    let (board, _) = parse_position_cmd_with_history(line).expect("yardstick");
                    position_key(&board_to_sfen(&board)).to_string()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

pub struct Game {
    pub id: String,
    pub moves: Vec<String>,
}

/// The held-out games of `games.tsv`, in order.
pub fn read_games(path: &Path) -> Vec<Game> {
    let text = std::fs::read_to_string(path).expect("read games");
    text.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            let [id, split, _, moves] = fields[..] else {
                panic!("broken game line: {line}");
            };
            (split == "held_out").then(|| Game {
                id: id.into(),
                moves: moves.split_whitespace().map(str::to_string).collect(),
            })
        })
        .collect()
}

/// The engine's decisions, one list per held-out game in the same order.
pub fn read_decisions(path: &Path, games: usize) -> Vec<Vec<Decision>> {
    let mut decisions: BTreeMap<String, Vec<Decision>> = BTreeMap::new();
    let log = std::fs::read_to_string(path).expect("read decisions");
    for line in log.lines() {
        // Every replay starts from the initial position.
        let decision = parse_decision(line, true).expect("book decision");
        let game = decisions.entry(decision.game_id.clone()).or_default();
        assert_eq!(game.len(), decision.ply as usize, "a gap in the log");
        game.push(decision);
    }
    assert_eq!(decisions.len(), games, "games in the log");
    // The engine numbers its games in the order they were sent.
    decisions.into_values().collect()
}
