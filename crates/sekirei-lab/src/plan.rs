//! The runner's arguments, built from a plan or from a recorded run. Nothing
//! here goes through a shell.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::Error;
use crate::run::{Run, State};

/// What a match is meant to show. The settings follow
/// `docs/strength_testing.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A search change meant to be stronger.
    Strength,
    /// A change meant to be strength neutral.
    NonRegression,
    /// Two weights in one binary.
    Weights,
}

impl Kind {
    /// Parses `strength`, `non-regression` or `weights`.
    pub fn parse(text: &str) -> Result<Self, Error> {
        match text {
            "strength" => Ok(Self::Strength),
            "non-regression" => Ok(Self::NonRegression),
            "weights" => Ok(Self::Weights),
            _ => Err(Error::new(format!(
                "--kind must be strength, non-regression or weights, not {text:?}"
            ))),
        }
    }
}

/// The inputs of a new match.
#[derive(Debug, Clone)]
pub struct Plan {
    /// What the match is meant to show.
    pub kind: Kind,
    /// Engine under test.
    pub candidate: PathBuf,
    /// Engine it is compared with.
    pub baseline: PathBuf,
    /// Weight both use, or the candidate weight for [`Kind::Weights`].
    pub eval: PathBuf,
    /// The baseline weight, only for [`Kind::Weights`].
    pub eval_baseline: Option<PathBuf>,
    /// Output directory, which must be new or empty.
    pub out_dir: PathBuf,
}

/// Arguments after `python3`: the runner script and its options.
pub fn new_match(plan: &Plan, repo: &Path) -> Result<Vec<String>, Error> {
    let eval_baseline = match (plan.kind, &plan.eval_baseline) {
        (Kind::Weights, Some(path)) => Some(path),
        (Kind::Weights, None) => {
            return Err(Error::new("--kind weights needs --eval-baseline"));
        }
        (_, Some(_)) => {
            return Err(Error::new("--eval-baseline is only for --kind weights"));
        }
        (_, None) => None,
    };
    if plan.kind == Kind::Weights && plan.candidate != plan.baseline {
        return Err(Error::new(
            "--kind weights compares one binary: give it twice",
        ));
    }
    let positions = repo.join("docs/yardstick/sprt.sfen");
    let runner = repo.join("scripts/run_parallel_sprt.py");
    let inputs = [
        &plan.candidate,
        &plan.baseline,
        &plan.eval,
        &positions,
        &runner,
    ]
    .into_iter()
    .chain(eval_baseline);
    for input in inputs {
        if !input.is_file() {
            return Err(Error::new(format!("{} is not a file", input.display())));
        }
    }
    if plan.out_dir.exists()
        && std::fs::read_dir(&plan.out_dir).map_or(true, |mut d| d.next().is_some())
    {
        return Err(Error::new(format!(
            "{} is not an empty directory; a new test needs a new one",
            plan.out_dir.display()
        )));
    }
    let text = |path: &Path| path.display().to_string();
    let mut args = vec![
        text(&runner),
        "--engine1".into(),
        text(&plan.candidate),
        "--engine2".into(),
        text(&plan.baseline),
    ];
    match eval_baseline {
        Some(baseline) => args.extend([
            "--option1".into(),
            format!("EvalFile={}", text(&plan.eval)),
            "--option2".into(),
            format!("EvalFile={}", text(baseline)),
        ]),
        None => args.extend([
            "--option-both".into(),
            format!("EvalFile={}", text(&plan.eval)),
        ]),
    }
    let sprt = if plan.kind == Kind::NonRegression {
        "--sprt=-10,0"
    } else {
        "--sprt=0,10"
    };
    args.extend([
        "--option-both".into(),
        "FV_SCALE=24".into(),
        "--positions".into(),
        text(&positions),
        "--byoyomi".into(),
        "200".into(),
        sprt.into(),
        "--pairs".into(),
        "10000".into(),
        "--out-dir".into(),
        text(&plan.out_dir),
    ]);
    Ok(args)
}

/// The arguments that continue `run`, from what its summary recorded. The
/// runner makes the final decision whether it may be resumed.
pub fn resume(
    run: &Run,
    summary: &Value,
    repo: &Path,
    match_binary: &Path,
) -> Result<Vec<String>, Error> {
    if run.state == State::Completed || run.state == State::Failed {
        return Err(Error::new(format!(
            "run {} is {} and cannot be resumed",
            run.id, run.state
        )));
    }
    let conditions = &run.conditions;
    if !conditions.is_object() {
        return Err(Error::new("the run predates --resume; start a new test"));
    }
    let changed: Vec<_> = run
        .artifacts
        .iter()
        .filter(|a| a.status != "matches")
        .map(|a| format!("{} {} is {}", a.role, a.path, a.status))
        .collect();
    if !changed.is_empty() {
        return Err(Error::new(format!(
            "cannot resume: {}. The same files are needed; otherwise start a new test",
            changed.join(", ")
        )));
    }
    let binary_sha = std::fs::read(match_binary)
        .map(|bytes| crate::run::hex_sha256(&bytes))
        .map_err(crate::at(match_binary))?;
    if conditions["match_binary_sha256"] != binary_sha.as_str() {
        return Err(Error::new(format!(
            "cannot resume: {} is not the match runner the run used (--match-binary)",
            match_binary.display()
        )));
    }
    let missing = |what: &str| Error::new(format!("summary is missing {what}"));
    let path = |value: &Value, what| {
        value
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| missing(what))
    };
    let number = |key: &str| conditions[key].as_u64().ok_or_else(|| missing(key));
    let mut args = vec![
        repo.join("scripts/run_parallel_sprt.py")
            .display()
            .to_string(),
        "--engine1".into(),
        path(&summary["engine1"]["path"], "engine1.path")?,
        "--engine2".into(),
        path(&summary["engine2"]["path"], "engine2.path")?,
    ];
    for (flag, side) in [("--option1", "engine1"), ("--option2", "engine2")] {
        let options = summary[side]["options"]
            .as_array()
            .ok_or_else(|| missing("engine options"))?;
        for option in options {
            args.extend([flag.to_owned(), path(option, "option")?]);
        }
    }
    args.extend([
        "--positions".into(),
        path(&summary["positions"]["path"], "positions.path")?,
        "--match-binary".into(),
        match_binary.display().to_string(),
    ]);
    for (flag, key) in [
        ("--pairs", "pairs_limit"),
        ("--max-moves", "max_moves"),
        ("--max-errors", "max_errors"),
        ("--concurrency", "concurrency"),
    ] {
        args.extend([flag.to_owned(), number(key)?.to_string()]);
    }
    for (flag, key) in [
        ("--byoyomi", "byoyomi"),
        ("--time", "time"),
        ("--inc", "inc"),
    ] {
        if let Some(value) = conditions[key].as_u64() {
            args.extend([flag.to_owned(), value.to_string()]);
        }
    }
    if let Some([elo0, elo1]) = conditions["sprt"].as_array().map(Vec::as_slice) {
        let bound = |v: &Value| v.as_f64().ok_or_else(|| missing("sprt"));
        args.push(format!("--sprt={},{}", bound(elo0)?, bound(elo1)?));
        args.extend(["--alpha".into(), conditions["alpha"].to_string()]);
        args.extend(["--beta".into(), conditions["beta"].to_string()]);
    }
    if let Some([start, stop, step]) = conditions["only"].as_array().map(Vec::as_slice) {
        args.extend(["--only".into(), format!("{start}:{stop}:{step}")]);
    }
    if !conditions["pair_artifacts"].is_null() {
        args.push("--archive-pairs".into());
    }
    args.extend([
        "--out-dir".into(),
        run.source.display().to_string(),
        "--resume".into(),
    ]);
    Ok(args)
}

/// The command as a person would type it.
pub fn shell_line(args: &[String]) -> String {
    let quote = |word: &str| {
        let plain = |c: char| c.is_ascii_alphanumeric() || "-_=.,/:".contains(c);
        if !word.is_empty() && word.chars().all(plain) {
            word.to_owned()
        } else {
            format!("'{}'", word.replace('\'', r"'\''"))
        }
    };
    std::iter::once("python3".to_owned())
        .chain(args.iter().map(|a| quote(a)))
        .collect::<Vec<_>>()
        .join(" ")
}
