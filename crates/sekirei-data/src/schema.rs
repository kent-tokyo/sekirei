//! The position record JSONL format, schema versions 1 to 11.
//!
//! The format is the one `shogiesa` writes, so existing datasets stay
//! readable. Unknown fields are ignored; fields added after version 1 have
//! defaults.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Oldest schema version this reader accepts.
pub const MIN_SCHEMA_VERSION: u32 = 1;
/// Newest schema version this reader accepts.
pub const MAX_SCHEMA_VERSION: u32 = 11;

/// Why a line is not a usable position record.
#[derive(Debug)]
pub enum ParseError {
    /// Not JSON, or a required field is missing or has the wrong type.
    Json(serde_json::Error),
    /// The record declares a schema version outside the supported range.
    UnsupportedSchema(u32),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(f, "invalid shogiesa PositionRecord JSON: {error}"),
            Self::UnsupportedSchema(found) => write!(
                f,
                "unsupported shogiesa schema_version {found}; supported range is {MIN_SCHEMA_VERSION}..={MAX_SCHEMA_VERSION}"
            ),
        }
    }
}

impl std::error::Error for ParseError {}

/// Parse one JSONL line and check its schema version.
pub fn parse_json_line(line: &str) -> Result<PositionRecord, ParseError> {
    let record: PositionRecord = serde_json::from_str(line).map_err(ParseError::Json)?;
    if !(MIN_SCHEMA_VERSION..=MAX_SCHEMA_VERSION).contains(&record.schema_version) {
        return Err(ParseError::UnsupportedSchema(record.schema_version));
    }
    Ok(record)
}

/// One position with its provenance and engine observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionRecord {
    /// Format version of this record.
    pub schema_version: u32,
    /// The position.
    pub sfen: String,
    /// Where the position came from.
    pub source: SourceInfo,
    /// Properties of the position.
    pub tags: PositionTags,
    /// Engine search results for the position.
    pub observations: Vec<Observation>,
    /// Agreement between the observations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability: Option<StabilityInfo>,
    /// Result of the game the position came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_result: Option<GameResultInfo>,
}

/// Where a position came from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceInfo {
    /// Input format, such as `csa`.
    pub kind: String,
    /// Input file.
    pub path: String,
    /// Ply within the game.
    pub ply: u32,
    /// Shared by a game's mainline and its variations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_id: Option<String>,
    /// Variation identifier; absent on the mainline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation_id: Option<String>,
    /// Mainline ply the variation branched from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_from_ply: Option<u32>,
}

/// Properties of a position.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionTags {
    /// Game phase.
    pub phase: GamePhase,
    /// Side to move.
    pub side_to_move: SideToMove,
    /// The side to move is in check.
    pub in_check: bool,
    /// A capture is available.
    pub has_capture: bool,
}

/// Game phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GamePhase {
    /// Opening.
    Opening,
    /// Middlegame.
    Middlegame,
    /// Endgame.
    Endgame,
}

impl fmt::Display for GamePhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Opening => "opening",
            Self::Middlegame => "middlegame",
            Self::Endgame => "endgame",
        })
    }
}

/// A side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SideToMove {
    /// Black (sente).
    Black,
    /// White (gote).
    White,
}

impl fmt::Display for SideToMove {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Black => "black",
            Self::White => "white",
        })
    }
}

/// Who won a game.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameOutcome {
    /// Black won.
    BlackWins,
    /// White won.
    WhiteWins,
    /// Draw.
    Draw,
    /// Not resolved.
    Unknown,
}

/// Game result and how it was determined.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameResultInfo {
    /// Who won, independent of the side to move.
    pub outcome: GameOutcome,
    /// What the outcome was read from.
    pub result_source: String,
}

/// Agreement between observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilityInfo {
    /// Largest minus smallest cp score.
    pub score_swing_cp: Option<i32>,
    /// All observations chose the same move.
    pub bestmove_agreement: bool,
    /// All engines' deepest observations chose the same move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_bestmove_agreement: Option<bool>,
    /// Cp swing across the engines' deepest observations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_score_swing_cp: Option<i32>,
}

/// An engine score.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Score {
    /// Centipawns.
    Cp {
        /// Value.
        value: i32,
    },
    /// Forced mate.
    Mate {
        /// Plies to mate.
        moves: i32,
    },
}

/// Which side a cp score is relative to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScorePerspective {
    /// The side to move, as in USI.
    #[default]
    SideToMove,
    /// Always Black.
    Black,
}

/// Whether a score is exact or a search bound.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoreBound {
    /// Confirmed value.
    #[default]
    Exact,
    /// Lower bound.
    Lowerbound,
    /// Upper bound.
    Upperbound,
}

/// The kind of limit a search ran under.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchLimitKind {
    /// Fixed depth.
    #[default]
    Depth,
    /// Fixed node count.
    Nodes,
}

/// A `bestmove` token that is not a move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BestMoveKind {
    /// `resign`.
    Resign,
    /// `win`.
    Win,
    /// `none`.
    NoMove,
}

/// One MultiPV line.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateMove {
    /// Rank.
    pub multipv: u32,
    /// First move.
    pub bestmove: String,
    /// Score.
    pub score: Score,
    /// Bound of the score.
    #[serde(default)]
    pub score_bound: ScoreBound,
    /// Principal variation.
    pub pv: Option<Vec<String>>,
}

/// One engine search of a position.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    /// Engine name.
    pub engine: String,
    /// Engine version.
    pub engine_version: Option<String>,
    /// Depth reached.
    pub depth: u32,
    /// Depth asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_depth: Option<u32>,
    /// Nodes asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_nodes: Option<u64>,
    /// Kind of search limit.
    #[serde(default)]
    pub search_limit_kind: SearchLimitKind,
    /// Score.
    pub score: Score,
    /// Side the score is relative to.
    #[serde(default)]
    pub score_perspective: ScorePerspective,
    /// Bound of the score.
    #[serde(default)]
    pub score_bound: ScoreBound,
    /// Chosen move.
    pub bestmove: String,
    /// Set when `bestmove` is not a move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bestmove_kind: Option<BestMoveKind>,
    /// Nodes searched.
    pub nodes: Option<u64>,
    /// Search time in milliseconds.
    pub time_ms: Option<u64>,
    /// Selective depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seldepth: Option<u32>,
    /// Nodes per second.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nps: Option<u64>,
    /// Hash usage per mille.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hashfull: Option<u32>,
    /// Principal variation.
    pub pv: Option<Vec<String>>,
    /// Best score minus runner-up score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_margin_cp: Option<i32>,
    /// All MultiPV lines.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<CandidateMove>,
    /// Digest of the engine options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_options_hash: Option<String>,
    /// SHA-256 of the evaluation file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_sha256: Option<String>,
    /// The result was recovered after a timeout.
    #[serde(default)]
    pub was_timeout_salvaged: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: &str = r#"{"schema_version":1,"sfen":"s","source":{"kind":"csa","path":"g.csa","ply":3},"tags":{"phase":"endgame","side_to_move":"white","in_check":false,"has_capture":true},"observations":[{"engine":"e","depth":4,"score":{"kind":"mate","moves":3},"bestmove":"7g7f"}],"extra":1}"#;

    #[test]
    fn old_records_get_defaults() {
        let record = parse_json_line(LINE).unwrap();
        let observation = &record.observations[0];
        assert_eq!(observation.score, Score::Mate { moves: 3 });
        assert_eq!(observation.score_perspective, ScorePerspective::SideToMove);
        assert_eq!(observation.score_bound, ScoreBound::Exact);
        assert_eq!(observation.search_limit_kind, SearchLimitKind::Depth);
        assert!(record.game_result.is_none() && record.stability.is_none());
        assert_eq!(record.tags.phase.to_string(), "endgame");
        assert_eq!(record.tags.side_to_move.to_string(), "white");
    }

    #[test]
    fn rejects_other_versions_and_incomplete_records() {
        for version in [0, 12] {
            let line = LINE.replace(
                "\"schema_version\":1",
                &format!("\"schema_version\":{version}"),
            );
            let error = parse_json_line(&line).unwrap_err().to_string();
            assert!(
                error.contains(&format!("schema_version {version};")),
                "{error}"
            );
        }
        let missing = LINE.replace("\"in_check\":false,", "");
        assert!(matches!(
            parse_json_line(&missing),
            Err(ParseError::Json(_))
        ));
    }
}
