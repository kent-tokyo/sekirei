//! Suite positions and search records, one JSON object per line.

use std::collections::HashSet;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// The record format this version writes and reads.
pub const SCHEMA_VERSION: u32 = 1;

/// One position to study.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Position {
    /// Unique within the suite.
    pub id: String,
    /// USI `position` arguments: `startpos [moves ...]` or `sfen ... [moves ...]`.
    pub position: String,
    /// A move already known to be a trap here, if any.
    pub trap: Option<String>,
    /// Where the position comes from.
    pub source: String,
}

impl Position {
    /// The `position` command after `mv` is also played.
    pub fn after(&self, mv: &str) -> String {
        if self.position.split_whitespace().any(|t| t == "moves") {
            format!("position {} {mv}", self.position)
        } else {
            format!("position {} moves {mv}", self.position)
        }
    }
}

/// A USI score from the side to move.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Score {
    /// Centipawns.
    Cp(i32),
    /// The side to move mates (`true`) or is mated (`false`).
    Mate(bool),
}

/// What a search was for.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// One rung of the node ladder, from the position itself.
    Ladder,
    /// The search of the position after `mv`.
    Verify,
}

/// One search.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// [`Position::id`].
    pub position_id: String,
    /// What the search was for.
    pub role: Role,
    /// Ladder rung or verification budget in nodes.
    pub budget: u64,
    /// Nodes asked for; repeats of a rung differ slightly.
    pub nodes: u64,
    /// The chosen move (ladder) or the move verified (verify).
    pub mv: String,
    /// Last score reported, from the side to move of the searched position.
    pub score: Score,
    /// Last depth reported.
    pub depth: u32,
}

fn lines<T: DeserializeOwned>(text: &str) -> Result<Vec<T>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1)))
        .collect()
}

/// Read a suite; ids must be unique.
pub fn parse_suite(text: &str) -> Result<Vec<Position>, String> {
    let suite: Vec<Position> = lines(text)?;
    let mut seen = HashSet::new();
    for p in &suite {
        if !seen.insert(p.id.as_str()) {
            return Err(format!("duplicate position id {}", p.id));
        }
    }
    Ok(suite)
}

/// Read records written by this schema version.
pub fn parse_records(text: &str) -> Result<Vec<Record>, String> {
    let records: Vec<Record> = lines(text)?;
    match records.iter().find(|r| r.schema_version != SCHEMA_VERSION) {
        Some(r) => Err(format!("unknown schema_version {}", r.schema_version)),
        None => Ok(records),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_move_is_appended_with_or_without_history() {
        let mut p = Position {
            id: "a".into(),
            position: "startpos".into(),
            trap: None,
            source: "test".into(),
        };
        assert_eq!(p.after("7g7f"), "position startpos moves 7g7f");
        p.position = "startpos moves 7g7f".into();
        assert_eq!(p.after("3c3d"), "position startpos moves 7g7f 3c3d");
    }

    #[test]
    fn damaged_input_names_its_line() {
        assert!(parse_records("\n{").unwrap_err().starts_with("line 2:"));
        let twice = r#"{"id":"a","position":"startpos","source":"t"}"#;
        assert!(parse_suite(&format!("{twice}\n{twice}")).is_err());
    }
}
