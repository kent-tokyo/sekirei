//! Pair records, as written to `pairs.jsonl` by `scripts/run_parallel_sprt.py`.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::Error;

/// Result of one colour-reversed pair for the engine under test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The engine under test scored more than one point out of two.
    Win,
    /// Exactly one point.
    Draw,
    /// Less than one point.
    Loss,
}

/// Win/draw/loss counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Wdl {
    /// Wins.
    pub wins: u64,
    /// Draws.
    pub draws: u64,
    /// Losses.
    pub losses: u64,
}

impl Wdl {
    /// Number of results counted.
    pub fn total(&self) -> u64 {
        self.wins + self.draws + self.losses
    }

    pub(crate) fn add(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::Win => self.wins += 1,
            Outcome::Draw => self.draws += 1,
            Outcome::Loss => self.losses += 1,
        }
    }
}

/// One finished pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairRecord {
    /// Pair number within the run.
    pub pair: u64,
    /// Line of the opening file the pair started from (zero based).
    pub position_index: u64,
    /// Outcome of the pair.
    pub outcome: Outcome,
    /// Outcomes of the individual games.
    pub games: Wdl,
}

/// The finished pairs of a run, in file order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PairRecords {
    /// Finished pairs.
    pub pairs: Vec<PairRecord>,
    /// Lines that recorded a failed pair; they carry no result.
    pub failed: u64,
}

impl PairRecords {
    /// Parses `pairs.jsonl` content. A pair number with two results is rejected.
    pub fn parse(text: &str) -> Result<Self, Error> {
        let mut records = Self::default();
        let mut seen = BTreeSet::new();
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let fail = |what: &str| Error::new(format!("line {}: {what}", index + 1));
            let value: Value = serde_json::from_str(line).map_err(|_| fail("invalid JSON"))?;
            if value.get("error").is_some() {
                records.failed += 1;
                continue;
            }
            let number = |key: &str| {
                value
                    .get(key)
                    .and_then(Value::as_u64)
                    .ok_or_else(|| fail(&format!("missing integer `{key}`")))
            };
            let outcome = match value.get("outcome").and_then(Value::as_str) {
                Some("win") => Outcome::Win,
                Some("draw") => Outcome::Draw,
                Some("loss") => Outcome::Loss,
                _ => return Err(fail("`outcome` must be win, draw or loss")),
            };
            let record = PairRecord {
                pair: number("pair")?,
                position_index: number("position_index")?,
                outcome,
                games: Wdl {
                    wins: number("engine1_wins")?,
                    draws: number("draws")?,
                    losses: number("engine2_wins")?,
                },
            };
            if !seen.insert(record.pair) {
                return Err(fail("pair recorded twice"));
            }
            records.pairs.push(record);
        }
        Ok(records)
    }

    /// Pair numbers whose games are not two, or do not add up to the recorded
    /// outcome.
    pub fn inconsistent_pairs(&self) -> Vec<u64> {
        let agrees = |record: &PairRecord| {
            // Half points: a win is 2, a draw 1.
            let points = 2 * record.games.wins + record.games.draws;
            let outcome = match points {
                0 | 1 => Outcome::Loss,
                2 => Outcome::Draw,
                _ => Outcome::Win,
            };
            record.games.total() == 2 && outcome == record.outcome
        };
        self.pairs
            .iter()
            .filter(|record| !agrees(record))
            .map(|record| record.pair)
            .collect()
    }

    /// Counts of pair outcomes, the input of the SPRT.
    pub fn pair_counts(&self) -> Wdl {
        let mut counts = Wdl::default();
        for record in &self.pairs {
            counts.add(record.outcome);
        }
        counts
    }

    /// Counts of individual games.
    pub fn game_counts(&self) -> Wdl {
        self.pairs.iter().fold(Wdl::default(), |mut sum, record| {
            sum.wins += record.games.wins;
            sum.draws += record.games.draws;
            sum.losses += record.games.losses;
            sum
        })
    }

    /// Game results grouped by opening position, to find openings the engine
    /// under test handles badly.
    pub fn by_position(&self) -> BTreeMap<u64, Wdl> {
        let mut positions: BTreeMap<u64, Wdl> = BTreeMap::new();
        for record in &self.pairs {
            let entry = positions.entry(record.position_index).or_default();
            entry.wins += record.games.wins;
            entry.draws += record.games.draws;
            entry.losses += record.games.losses;
        }
        positions
    }
}
