//! Reviewing an opening book: which of its moves hold up against deeper
//! searches, and a candidate book without those that do not.
//!
//! The candidate only leaves moves out. A better move found by searching is
//! recorded in the review, not in the book, because the book format holds
//! results of played games and this crate does not make those up.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::book::Decision;

/// Schema of [`Review`] lines.
pub const REVIEW_SCHEMA: &str = "next-opening-book-review-v1";

/// A book move against one alternative. Every gap is the value of the
/// alternative minus that of the book move in centipawns for the side to move,
/// at a depth both searches completed; `None` if a search gave no such value.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct Challenge {
    /// The book move.
    pub book_move: String,
    /// Games that played it.
    pub count: u64,
    /// The alternative that did best in the first search.
    pub alternative: Option<String>,
    /// Who proposed it: `search`, `model` or `book`.
    pub proposed_by: Vec<String>,
    /// Gap of the first search.
    pub first: Option<i32>,
    /// Gap of the deeper search, made only if the first reached the margin.
    pub deeper: Option<i32>,
    /// Gap after the opponent's best replies to either move were compared.
    pub replies: Option<i32>,
}

/// What the evidence says about a book move.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The first search found nothing clearly better.
    Kept,
    /// The first search did, but a later check did not agree.
    Overturned,
    /// Every check found the same alternative clearly better.
    Refuted,
    /// A value is missing.
    Unsettled,
}

impl Challenge {
    /// A move is refuted only if every check exceeds `margin`.
    pub fn verdict(&self, margin: i32) -> Verdict {
        if self.alternative.is_none() {
            return Verdict::Kept;
        }
        for (gap, below) in [
            (self.first, Verdict::Kept),
            (self.deeper, Verdict::Overturned),
            (self.replies, Verdict::Overturned),
        ] {
            match gap {
                None => return Verdict::Unsettled,
                Some(gap) if gap < margin => return below,
                Some(_) => {}
            }
        }
        Verdict::Refuted
    }
}

/// The review of one position, one JSON line.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Review {
    /// Always [`REVIEW_SCHEMA`].
    pub schema: String,
    /// The position as the book keys it.
    pub key: String,
    /// One way to reach it, space separated.
    pub moves_usi: String,
    /// Whether the engine would play the book here.
    pub used: bool,
    /// The moves examined, in the order the engine would take them.
    pub challenges: Vec<Challenge>,
}

impl Review {
    /// The book moves to leave out.
    pub fn removed(&self, margin: i32) -> impl Iterator<Item = &str> {
        self.challenges
            .iter()
            .filter(move |c| c.verdict(margin) == Verdict::Refuted)
            .map(|c| c.book_move.as_str())
    }
}

#[derive(Deserialize)]
struct Line {
    state: String,
    actions: Vec<serde_json::Value>,
}

/// A copy of the book without the given moves of the given positions, and the
/// number of moves left out. Everything else keeps its text. A position without
/// moves is left out as well. Fails if a move to remove is not in the book.
pub fn prune(
    book: &str,
    removed: &BTreeMap<String, Vec<String>>,
) -> Result<(String, usize), String> {
    let mut left: BTreeSet<(&str, &str)> = removed
        .iter()
        .flat_map(|(key, moves)| moves.iter().map(|m| (key.as_str(), m.as_str())))
        .collect();
    let count = left.len();
    let mut out = String::with_capacity(book.len());
    for (i, text) in book.lines().enumerate() {
        let entry: Option<Line> = serde_json::from_str(text).ok();
        let Some(entry) = entry else {
            if i > 0 {
                return Err(format!("book line {}: not a position", i + 1));
            }
            out.push_str(text);
            out.push('\n');
            continue;
        };
        let Some((key, moves)) = removed.get_key_value(&entry.state) else {
            out.push_str(text);
            out.push('\n');
            continue;
        };
        let name = |action: &serde_json::Value| action["action"].as_str().map(str::to_string);
        let actions: Vec<_> = entry
            .actions
            .into_iter()
            .filter(|action| {
                let found = moves.iter().find(|m| Some(*m) == name(action).as_ref());
                found.is_none_or(|m| !left.remove(&(key.as_str(), m.as_str())))
            })
            .collect();
        if !actions.is_empty() {
            let line = serde_json::json!({ "state": entry.state, "actions": actions });
            out.push_str(&line.to_string());
            out.push('\n');
        }
    }
    match left.first() {
        Some((key, mv)) => Err(format!("{mv} at {key} is not in the book")),
        None => Ok((out, count)),
    }
}

/// How a finished game ended.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Finished {
    /// The engine's name of the game, as in its decision log.
    pub game_id: String,
    /// 1, 0 or -1 for Black; `None` if the game has no result.
    pub black: Option<i32>,
    /// Its moves, to recognize a game that was read twice.
    pub moves: Vec<String>,
}

/// Results of a book move, for the side that played it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Tally {
    /// Games won.
    pub won: u32,
    /// Games drawn.
    pub drawn: u32,
    /// Games lost.
    pub lost: u32,
}

/// Book decisions joined with the results of their games.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Joined {
    /// By SHA-256 of the position and the move, when the game followed the book.
    pub plays: BTreeMap<(String, String), Tally>,
    /// Decisions with a book move that the game did not play.
    pub not_followed: u32,
    /// Games given twice: the same name or the same moves.
    pub repeated: Vec<String>,
    /// Games without a result.
    pub unfinished: Vec<String>,
    /// Games with no decision, or decisions of no game.
    pub unmatched: Vec<String>,
}

/// Join the decision log with the finished games. The result of a game says
/// little about any one of its moves, so this only counts.
pub fn join(decisions: &[Decision], games: &[Finished]) -> Joined {
    let mut by_game: BTreeMap<&str, Vec<&Decision>> = BTreeMap::new();
    for decision in decisions {
        by_game.entry(&decision.game_id).or_default().push(decision);
    }
    let mut joined = Joined::default();
    let (mut names, mut lines) = (BTreeSet::new(), BTreeSet::new());
    for game in games {
        let new = names.insert(game.game_id.as_str());
        if !lines.insert(&game.moves) || !new {
            joined.repeated.push(game.game_id.clone());
            continue;
        }
        let Some(black) = game.black else {
            joined.unfinished.push(game.game_id.clone());
            continue;
        };
        let Some(found) = by_game.get(game.game_id.as_str()) else {
            joined.unmatched.push(game.game_id.clone());
            continue;
        };
        for decision in found {
            let Some(selected) = &decision.selected else {
                continue;
            };
            if game.moves.get(decision.ply as usize) != Some(selected) {
                joined.not_followed += 1;
                continue;
            }
            let key = (decision.state_sha256.clone(), selected.clone());
            let tally = joined.plays.entry(key).or_default();
            match if decision.ply % 2 == 0 { black } else { -black } {
                1 => tally.won += 1,
                0 => tally.drawn += 1,
                _ => tally.lost += 1,
            }
        }
    }
    let unknown = by_game.keys().filter(|name| !names.contains(*name));
    joined
        .unmatched
        .extend(unknown.map(|name| name.to_string()));
    joined
}
