//! Reading and checking the RFP observation records.
//!
//! One JSON object per line; the fields are described in the crate's README.
//! A damaged file is an error with its line number, never an "unknown" result.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::Deserialize;

use crate::outcome::{Bound, EndReason, Outcome, classify};

/// The record format this version reads.
pub const SCHEMA_VERSION: u32 = 1;

/// One repeated search of one sampled RFP cutoff.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Record {
    /// Run that produced the record.
    pub run_id: String,
    /// Sampled cutoff, unique within the run.
    pub sample_id: String,
    /// Root position the sample was found under.
    pub root_id: String,
    /// Remaining depth when RFP cut the node.
    pub depth: u32,
    /// Beta at the cutoff, for the side to move.
    pub beta: i32,
    /// Evaluator output before correction history and TT bounds, if recorded.
    pub raw_eval: Option<i32>,
    /// Evaluation RFP compared, if recorded.
    pub eval: Option<i32>,
    /// Margin RFP subtracted from it, if recorded; can be negative.
    pub margin: Option<i32>,
    /// Whether the search called the node improving, if recorded.
    pub improving: Option<bool>,
    /// RFP cutoffs seen under this root at this depth, sampled or not.
    pub stratum_events: Option<u64>,
    /// Depth of the repeated search.
    pub target_depth: u32,
    /// Why the repeated search ended.
    pub end: EndReason,
    /// Its bound and score, if it has them.
    pub result: Option<(Bound, i32)>,
}

impl Record {
    /// What the repeated search says about the cutoff.
    pub fn outcome(&self) -> Outcome {
        classify(self.beta, self.end, self.result)
    }

    /// How far the evaluation was above what RFP needed. The search also
    /// requires `eval >= beta`, so a negative margin (shallow improving nodes)
    /// counts as zero.
    pub fn slack(&self) -> Option<i64> {
        Some(i64::from(self.eval?) - i64::from(self.margin?.max(0)) - i64::from(self.beta))
    }

    /// Whether the evaluator's own output reached beta. If not, correction
    /// history or a TT bound lifted it there.
    pub fn raw_reaches_beta(&self) -> Option<bool> {
        self.raw_eval.map(|raw| raw >= self.beta)
    }

    /// Repeated-search score minus beta.
    pub fn score_over_beta(&self) -> Option<i64> {
        self.result
            .map(|(_, score)| i64::from(score) - i64::from(self.beta))
    }
}

/// A rejected input line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputError {
    /// One-based line number.
    pub line: usize,
    /// What is wrong with it.
    pub reason: String,
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.reason)
    }
}

impl std::error::Error for InputError {}

#[derive(Deserialize)]
struct Header {
    schema_version: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    #[serde(rename = "schema_version")]
    _schema_version: u32,
    run_id: String,
    sample_id: String,
    root_id: String,
    depth: u32,
    beta: i32,
    raw_eval: Option<i32>,
    eval: Option<i32>,
    margin: Option<i32>,
    improving: Option<bool>,
    stratum_events: Option<u64>,
    target_depth: u32,
    completed: bool,
    bound: Option<RawBound>,
    score: Option<i32>,
    end_reason: RawEnd,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawBound {
    Exact,
    Lower,
    Upper,
    Unknown,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawEnd {
    Completed,
    NodeLimit,
    Aborted,
    HistoryMismatch,
    Mate,
    Repetition,
    Declaration,
}

impl From<RawEnd> for EndReason {
    fn from(raw: RawEnd) -> Self {
        match raw {
            RawEnd::Completed => Self::Completed,
            RawEnd::NodeLimit => Self::NodeLimit,
            RawEnd::Aborted => Self::Aborted,
            RawEnd::HistoryMismatch => Self::HistoryMismatch,
            RawEnd::Mate => Self::Mate,
            RawEnd::Repetition => Self::Repetition,
            RawEnd::Declaration => Self::Declaration,
        }
    }
}

fn parse_line(line: &str) -> Result<Record, String> {
    let header: Header = serde_json::from_str(line).map_err(|e| e.to_string())?;
    if header.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unknown schema_version {} (expected {SCHEMA_VERSION})",
            header.schema_version
        ));
    }
    let raw: Raw = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let end = EndReason::from(raw.end_reason);
    if raw.completed == end.is_unfinished() {
        return Err("completed contradicts end_reason".into());
    }
    let bound = match raw.bound {
        Some(RawBound::Exact) => Some(Bound::Exact),
        Some(RawBound::Lower) => Some(Bound::Lower),
        Some(RawBound::Upper) => Some(Bound::Upper),
        Some(RawBound::Unknown) | None => None,
    };
    let result = bound.zip(raw.score);
    if end == EndReason::Completed && result.is_none() {
        return Err("a completed search needs bound and score".into());
    }
    if raw.depth == 0 || raw.target_depth < raw.depth {
        return Err("depth must be positive and target_depth at least depth".into());
    }
    let record = Record {
        run_id: raw.run_id,
        sample_id: raw.sample_id,
        root_id: raw.root_id,
        depth: raw.depth,
        beta: raw.beta,
        raw_eval: raw.raw_eval,
        eval: raw.eval,
        margin: raw.margin,
        improving: raw.improving,
        stratum_events: raw.stratum_events,
        target_depth: raw.target_depth,
        end,
        result,
    };
    if record.slack().is_some_and(|slack| slack < 0) {
        return Err("eval is below beta plus the margin, so RFP did not cut here".into());
    }
    Ok(record)
}

/// The parts of a record that every search of one sample must share.
type Node = (
    String,
    u32,
    i32,
    [Option<i32>; 3],
    Option<bool>,
    Option<u64>,
);

/// Read every record of a JSON Lines text, or report the first bad line.
///
/// Blank lines are skipped. A repeated `(run_id, sample_id, target_depth)` is
/// an error, so a resumed run cannot be counted twice, and so is a sample
/// whose searches disagree about the cutoff they repeat.
pub fn parse(text: &str) -> Result<Vec<Record>, InputError> {
    let mut records = Vec::new();
    let mut seen = HashSet::new();
    let mut nodes: HashMap<(String, String), Node> = HashMap::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fail = |reason: String| InputError {
            line: index + 1,
            reason,
        };
        let r = parse_line(line).map_err(fail)?;
        let sample = (r.run_id.clone(), r.sample_id.clone());
        if !seen.insert((sample.clone(), r.target_depth)) {
            return Err(fail(format!(
                "duplicate search of sample {} to depth {}",
                r.sample_id, r.target_depth
            )));
        }
        let node = (
            r.root_id.clone(),
            r.depth,
            r.beta,
            [r.raw_eval, r.eval, r.margin],
            r.improving,
            r.stratum_events,
        );
        if *nodes.entry(sample).or_insert_with(|| node.clone()) != node {
            return Err(fail(format!(
                "sample {} differs from its earlier record",
                r.sample_id
            )));
        }
        records.push(r);
    }
    Ok(records)
}
