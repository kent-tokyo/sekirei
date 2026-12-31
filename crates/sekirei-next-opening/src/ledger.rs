//! Candidates for new opening ideas, and what became of each.
//!
//! A candidate stays in the ledger when it is rejected, with the value that
//! rejected it, so that the number of attempts stays known.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::split::order;

/// Schema of [`Candidate`] lines.
pub const LEDGER_SCHEMA: &str = "next-opening-ledger-v1";

/// Positions and moves of the games known so far. "New" means new to these.
#[derive(Clone, Debug, Default)]
pub struct Known {
    /// Version of the collection.
    pub version: String,
    played: BTreeSet<(String, String)>,
    positions: BTreeSet<String>,
}

impl Known {
    /// An empty collection.
    pub fn new(version: &str) -> Self {
        Self {
            version: version.into(),
            ..Self::default()
        }
    }

    /// Add a position without its move number, and the move played there.
    pub fn add(&mut self, position: &str, mv: Option<&str>) {
        self.positions.insert(position.into());
        if let Some(mv) = mv {
            self.played.insert((position.into(), mv.into()));
        }
    }

    /// Whether a game played `mv` at `position`.
    pub fn has_move(&self, position: &str, mv: &str) -> bool {
        self.played.contains(&(position.into(), mv.into()))
    }

    /// Whether a game reached `position`.
    pub fn has_position(&self, position: &str) -> bool {
        self.positions.contains(position)
    }

    /// Positions known.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether nothing is known.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// How new a candidate is.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// It only reaches a known position in another order.
    Transposition,
    /// What follows changes the setup in a known way.
    KnownPlan,
    /// It belongs to no known plan.
    Unsorted,
}

/// One comparison with the best other move.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Check {
    /// Name of the stage.
    pub stage: String,
    /// Weights used.
    pub evaluator: String,
    /// Nodes of each search.
    pub nodes: u64,
    /// The best other move.
    pub against: Option<String>,
    /// Value of the candidate minus that of `against`; `None` if unknown.
    pub gap: Option<i32>,
}

/// Games from the position after the candidate, and after the best other move.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Played {
    /// Name of the stage.
    pub stage: String,
    /// Weights used.
    pub evaluator: String,
    /// What the games were varied by.
    pub seed: u64,
    /// Games on each side.
    pub games: u32,
    /// Points of the side that played the candidate.
    pub points: f64,
    /// Points of the side that played the other move.
    pub other: f64,
}

/// Where a candidate stands.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// No stage rejected it so far.
    Open,
    /// The stage that rejected it.
    Rejected(String),
}

/// One line of the ledger.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Candidate {
    /// Always [`LEDGER_SCHEMA`].
    pub schema: String,
    /// The same for the same position and move.
    pub candidate_id: String,
    /// Version of the games it is new to.
    pub known: String,
    /// The game up to the position.
    pub moves_usi: String,
    /// The new move.
    #[serde(rename = "move")]
    pub mv: String,
    /// What followed when it was found, for both sides.
    pub line: Vec<String>,
    /// How new it is.
    pub kind: Kind,
    /// Number of the nearest known plan.
    pub plan: usize,
    /// Every comparison made.
    pub checks: Vec<Check>,
    /// Every set of games played.
    pub played: Vec<Played>,
    /// Where it stands.
    pub status: Status,
    /// When it is worth another look.
    pub retry: String,
}

impl Candidate {
    /// A candidate nothing speaks against yet.
    pub fn new(known: &Known, position: &str, moves_usi: &str, mv: &str) -> Self {
        Self {
            schema: LEDGER_SCHEMA.into(),
            candidate_id: format!("c{:016x}", order(0, &format!("{position} {mv}"))),
            known: known.version.clone(),
            moves_usi: moves_usi.into(),
            mv: mv.into(),
            line: Vec::new(),
            kind: Kind::Unsorted,
            plan: 0,
            checks: Vec::new(),
            played: Vec::new(),
            status: Status::Open,
            retry: "another evaluator or a larger collection of known games".into(),
        }
    }

    /// Whether it is still in the race.
    pub fn open(&self) -> bool {
        self.status == Status::Open
    }

    /// Reject it without a value, for example because only so many may go on.
    pub fn reject(&mut self, stage: &str) {
        if self.open() {
            self.status = Status::Rejected(stage.into());
        }
    }

    /// Record a comparison. A move worse than the best other one, or without a
    /// value, is rejected.
    pub fn check(&mut self, check: Check) {
        if check.gap.is_none_or(|gap| gap < 0) {
            self.reject(&check.stage.clone());
        }
        self.checks.push(check);
    }

    /// Record games. A move that scored less than the other one is rejected.
    pub fn play(&mut self, played: Played) {
        if played.points < played.other {
            self.reject(&played.stage.clone());
        }
        self.played.push(played);
    }
}

/// Keep the `most` open candidates with the largest gap in their last check.
pub fn limit(candidates: &mut [Candidate], most: usize, stage: &str) {
    let mut open: Vec<usize> = (0..candidates.len())
        .filter(|&i| candidates[i].open())
        .collect();
    let gap = |c: &Candidate| c.checks.last().and_then(|check| check.gap);
    open.sort_by_key(|&i| (std::cmp::Reverse(gap(&candidates[i])), i));
    for &i in open.iter().skip(most) {
        candidates[i].reject(stage);
    }
}

/// How many candidates of each kind stand where.
pub fn tally(candidates: &[Candidate]) -> BTreeMap<(Kind, String), usize> {
    let mut counts = BTreeMap::new();
    for candidate in candidates {
        let place = match &candidate.status {
            Status::Open => "open",
            Status::Rejected(stage) => stage,
        };
        *counts
            .entry((candidate.kind, place.to_string()))
            .or_default() += 1;
    }
    counts
}

/// Contradictions in a ledger, one line each.
pub fn check(candidates: &[Candidate]) -> Vec<String> {
    let mut problems = Vec::new();
    let mut seen = BTreeSet::new();
    for candidate in candidates {
        let id = &candidate.candidate_id;
        if candidate.schema != LEDGER_SCHEMA {
            problems.push(format!("{id}: another schema"));
        }
        if !seen.insert(id) {
            problems.push(format!("{id}: twice"));
        }
        let mut seeds = BTreeSet::new();
        if !candidate.played.iter().all(|p| seeds.insert(p.seed)) {
            problems.push(format!("{id}: a seed played twice"));
        }
    }
    problems
}
