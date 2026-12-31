//! One experiment as the ledger records it, read from a runner's directory.

use std::path::{Path, PathBuf};

use sekirei_stats::{PairRecords, verify::verify};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{Error, at};

/// The format of `run.json`. Newer formats are never overwritten.
pub const SCHEMA_VERSION: u32 = 1;

/// How far the run got.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    /// The runner last said it was running: it may be running or cut off.
    Running,
    /// Stopped before a verdict.
    Interrupted,
    /// Too many failed pairs.
    Failed,
    /// The runner finished.
    Completed,
}

/// What the run decided, kept apart from how far it got.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Judgement {
    /// No verdict yet.
    #[serde(rename = "pending")]
    Pending,
    /// The SPRT accepted H1.
    #[serde(rename = "H1")]
    H1,
    /// The SPRT accepted H0.
    #[serde(rename = "H0")]
    H0,
    /// The pair limit was reached without a verdict.
    #[serde(rename = "cap")]
    Cap,
    /// The records do not reproduce the summary.
    #[serde(rename = "invalid")]
    Invalid,
    /// A measurement without an SPRT.
    #[serde(rename = "diagnostic")]
    Diagnostic,
}

macro_rules! display_as_serialized {
    ($($type:ty),*) => {$(
        impl std::fmt::Display for $type {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let value = serde_json::to_value(self).map_err(|_| std::fmt::Error)?;
                f.pad(value.as_str().ok_or(std::fmt::Error)?)
            }
        }
    )*};
}
display_as_serialized!(State, Judgement);

/// A file the run depends on, and whether it is still the same.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Artifact {
    /// `engine1`, `engine2`, `weights1`, `weights2` or `positions`.
    pub role: String,
    /// Where the runner read it.
    pub path: String,
    /// SHA-256 the run recorded.
    pub sha256: String,
    /// `matches`, `changed` or `missing`.
    pub status: String,
    /// Size in bytes, if the file exists.
    pub bytes: Option<u64>,
}

/// The ledger's record of one run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Run {
    /// Format of this record.
    pub schema_version: u32,
    /// Derived from the run's start and conditions, so re-imports agree.
    pub id: String,
    /// Research topic given at import.
    pub topic: String,
    /// The runner's directory, which the ledger only reads.
    pub source: PathBuf,
    /// Progress.
    pub state: State,
    /// Verdict.
    pub judgement: Judgement,
    /// The runner's own verdict string.
    pub runner_verdict: String,
    /// Start time the runner recorded (UTC).
    pub started_at: Option<String>,
    /// Last time the runner wrote its summary (UTC).
    pub updated_at: Option<String>,
    /// Times the run was resumed.
    pub resumes: usize,
    /// Pairs the records hold.
    pub pairs: u64,
    /// Pair wins, draws and losses for engine 1.
    pub pair_wdl: [u64; 3],
    /// Pairs that failed.
    pub failed_pairs: u64,
    /// Upper limit of pairs.
    pub pairs_limit: Option<u64>,
    /// SPRT log likelihood ratio, when the run had one.
    pub llr: Option<f64>,
    /// Pair Elo and its 95% margin; absent when it cannot be estimated.
    pub elo: Option<[f64; 2]>,
    /// Why Elo is absent.
    pub elo_note: Option<String>,
    /// Problems a reader should know about.
    pub notes: Vec<String>,
    /// SHA-256 of `summary.json` as imported.
    pub summary_sha256: String,
    /// SHA-256 of `pairs.jsonl` as imported.
    pub pairs_sha256: String,
    /// Files the run used.
    pub artifacts: Vec<Artifact>,
    /// The runner's recorded conditions, unchanged.
    pub conditions: Value,
}

impl Run {
    /// Whether the run cannot change any more.
    pub fn is_final(&self) -> bool {
        self.state == State::Completed
    }
}

/// Hex SHA-256 of `bytes`.
pub fn hex_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn artifact(role: &str, path: &str, sha256: &str, base: &Path) -> Artifact {
    let file = base.join(path);
    let (status, bytes) = match std::fs::read(&file) {
        Ok(data) if hex_sha256(&data) == sha256 => ("matches", Some(data.len() as u64)),
        Ok(data) => ("changed", Some(data.len() as u64)),
        Err(_) => ("missing", None),
    };
    Artifact {
        role: role.into(),
        path: path.into(),
        sha256: sha256.into(),
        status: status.into(),
        bytes,
    }
}

/// Engine binaries, weights and openings named by the summary. Relative paths
/// are taken from `base`, the directory the runner was started in.
fn artifacts(summary: &Value, base: &Path) -> Vec<Artifact> {
    let mut found = Vec::new();
    for (side, weights, options) in [
        ("engine1", "weights1", "options1"),
        ("engine2", "weights2", "options2"),
    ] {
        let engine = &summary[side];
        if let (Some(path), Some(sha)) = (engine["path"].as_str(), engine["sha256"].as_str()) {
            found.push(artifact(side, path, sha, base));
        }
        // The conditions hold the weight's hash, the engine entry its path.
        let option = |list: &Value| {
            list.as_array()?
                .iter()
                .find_map(|o| o.as_str()?.strip_prefix("EvalFile=").map(str::to_owned))
        };
        let path = option(&engine["options"]);
        let hash = option(&summary["conditions"][options]);
        if let (Some(path), Some(hash)) = (path, hash)
            && let Some(sha) = hash.strip_prefix("sha256:")
        {
            found.push(artifact(weights, &path, sha, base));
        }
    }
    let positions = &summary["positions"];
    if let (Some(path), Some(sha)) = (positions["path"].as_str(), positions["sha256"].as_str()) {
        found.push(artifact("positions", path, sha, base));
    }
    found
}

/// The runner's JSON. Python writes `Infinity` and `NaN` for an Elo that
/// cannot be estimated (no finished pair), which strict JSON does not allow.
pub fn summary_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .replace(": -Infinity", ": null")
        .replace(": Infinity", ": null")
        .replace(": NaN", ": null")
}

/// Reads a runner's directory without writing to it.
pub fn read(source: &Path, topic: &str, base: &Path) -> Result<Run, Error> {
    let summary_path = source.join("summary.json");
    let summary_bytes = std::fs::read(&summary_path).map_err(at(&summary_path))?;
    let text_summary = summary_text(&summary_bytes);
    let summary: Value = serde_json::from_str(&text_summary)
        .map_err(|e| Error::new(format!("{}: not valid JSON: {e}", summary_path.display())))?;
    if summary["schema"] != "sekirei.parallel-sprt.v1" {
        return Err(Error::new(format!(
            "{}: unknown schema {}",
            summary_path.display(),
            summary["schema"]
        )));
    }
    let pairs_path = source.join("pairs.jsonl");
    let pairs_bytes = match std::fs::read(&pairs_path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(at(&pairs_path)(e)),
    };

    let mut notes = Vec::new();
    // A line without a newline was cut off; the runner drops it on resume.
    let complete = pairs_bytes
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |end| end + 1);
    if complete < pairs_bytes.len() {
        notes.push("pairs.jsonl の末尾の行は書きかけです（再開時にランナーが捨てます）".into());
    }
    let text = String::from_utf8_lossy(&pairs_bytes[..complete]);

    let runner_verdict = summary["verdict"].as_str().unwrap_or("").to_owned();
    let state = match runner_verdict.as_str() {
        "running" => State::Running,
        "interrupted" => State::Interrupted,
        "aborted_errors" => State::Failed,
        "H1_accepted" | "H0_accepted" | "pairs_limit_reached" | "complete" => State::Completed,
        other => return Err(Error::new(format!("unknown verdict {other:?}"))),
    };
    let checked = PairRecords::parse(&text)
        .and_then(|records| verify(&text_summary, &records).map(|report| (records, report)));

    let pairs_limit = summary["pairs_limit"].as_u64();
    let mut run = Run {
        schema_version: SCHEMA_VERSION,
        id: run_id(&summary),
        topic: topic.into(),
        source: source.into(),
        state,
        judgement: Judgement::Pending,
        runner_verdict,
        started_at: summary["started_at"].as_str().map(str::to_owned),
        updated_at: summary["updated_at"].as_str().map(str::to_owned),
        resumes: summary["resumed_at"].as_array().map_or(0, Vec::len),
        pairs: 0,
        pair_wdl: [0; 3],
        failed_pairs: 0,
        pairs_limit,
        llr: None,
        elo: None,
        elo_note: Some("完了した組がありません".into()),
        notes,
        summary_sha256: hex_sha256(&summary_bytes),
        pairs_sha256: hex_sha256(&pairs_bytes),
        artifacts: artifacts(&summary, base),
        conditions: summary["conditions"].clone(),
    };

    let (records, report) = match checked {
        Ok(found) => found,
        Err(e) => {
            run.judgement = Judgement::Invalid;
            run.notes.push(format!("記録を読めません: {e}"));
            return Ok(run);
        }
    };
    let pairs = report.pairs;
    run.pairs = pairs.total();
    run.pair_wdl = [pairs.wins, pairs.draws, pairs.losses];
    run.failed_pairs = records.failed;
    run.llr = report.sprt.map(|sprt| sprt.llr);
    if pairs.total() > 0 {
        let estimate = sekirei_stats::elo::estimate(pairs);
        // A clean sweep has no finite Elo; the estimator only clamps it.
        if pairs.wins < pairs.total() && pairs.losses < pairs.total() {
            run.elo = Some([estimate.elo, estimate.margin]);
            run.elo_note = None;
        } else {
            run.elo_note = Some("全勝または全敗で推定できません".into());
        }
    }
    let mismatched = !report.mismatches.is_empty();
    run.notes.extend(
        report
            .mismatches
            .iter()
            .map(|m| format!("照合の不一致: {m}")),
    );
    if state != State::Completed {
        // An unfinished run is written pair by pair, so a mismatch may only be
        // the gap between the two files. It gets no verdict either way.
        return Ok(run);
    }
    let cut_short = run.runner_verdict == "pairs_limit_reached"
        && pairs_limit.is_none_or(|limit| pairs.total() + records.failed < limit);
    if cut_short {
        run.notes
            .push("上限到達とされていますが、組数が上限に届いていません".into());
    }
    run.judgement = if mismatched || cut_short {
        Judgement::Invalid
    } else if summary["sprt"].is_null() {
        Judgement::Diagnostic
    } else {
        match run.runner_verdict.as_str() {
            "H1_accepted" => Judgement::H1,
            "H0_accepted" => Judgement::H0,
            "pairs_limit_reached" => Judgement::Cap,
            _ => Judgement::Invalid,
        }
    };
    Ok(run)
}

/// The same for every import of one test: its start and what it compares.
fn run_id(summary: &Value) -> String {
    let key = serde_json::json!([
        summary["started_at"],
        summary["conditions"],
        summary["engine1"]["sha256"],
        summary["engine2"]["sha256"],
    ]);
    hex_sha256(key.to_string().as_bytes())[..16].to_owned()
}
