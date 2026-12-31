//! Counting outcomes by depth, slack and `improving`.

use std::collections::BTreeMap;
use std::fmt::Write;

use crate::input::Record;
use crate::outcome::{EndReason, Outcome};

/// Extra depth of the main comparison: a cutoff at depth `d` is searched to
/// `d + 2`. Searches to `d` itself are reported apart.
pub const MAIN_EXTRA_DEPTH: u32 = 2;

/// Rows with fewer decided samples than this are marked: too few to conclude.
pub const FEW: u64 = 20;

/// Outcome counts of one group.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    /// Deeper score below beta.
    pub overturned: u64,
    /// Deeper score at least beta.
    pub held: u64,
    /// Undecided.
    pub unknown: u64,
    /// Mate, repetition or declaration.
    pub terminal: u64,
}

impl Counts {
    /// Count one outcome.
    pub fn add(&mut self, outcome: Outcome) {
        *match outcome {
            Outcome::Overturned => &mut self.overturned,
            Outcome::Held => &mut self.held,
            Outcome::Unknown => &mut self.unknown,
            Outcome::Terminal => &mut self.terminal,
        } += 1;
    }

    /// Samples that fell on one side of beta.
    pub fn decided(self) -> u64 {
        self.overturned + self.held
    }

    /// Share of decided samples that were overturned; `None` without any.
    pub fn overturn_rate(self) -> Option<f64> {
        ratio(self.overturned, self.decided())
    }

    /// Share of non-terminal samples that stayed undecided.
    pub fn unknown_rate(self) -> Option<f64> {
        ratio(self.unknown, self.decided() + self.unknown)
    }
}

fn ratio(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then_some(part as f64 / whole as f64)
}

/// Every table for one extra depth.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    /// All samples.
    pub total: Counts,
    /// By depth at the cutoff.
    pub by_depth: BTreeMap<u32, Counts>,
    /// By slack bucket (index into [`SLACK_LABELS`]).
    pub by_slack: BTreeMap<usize, Counts>,
    /// By `improving`; `None` when not recorded.
    pub by_improving: BTreeMap<Option<bool>, Counts>,
    /// By whether the raw evaluation reached beta; `None` when not recorded.
    pub by_raw: BTreeMap<Option<bool>, Counts>,
    /// Proven mates for and against the side to move.
    pub mates: [u64; 2],
    /// By root position.
    pub by_root: BTreeMap<String, Counts>,
    /// RFP cutoffs seen by the search at each depth, over the sampled roots.
    /// Empty when any record lacks the count.
    pub events_by_depth: BTreeMap<u32, u64>,
    /// Score minus beta of the overturned samples, ascending.
    pub shortfalls: Vec<i64>,
}

/// Names of the slack buckets, in centipawns; the last is "not recorded".
pub const SLACK_LABELS: [&str; 6] = ["0-49", "50-99", "100-199", "200-399", "400+", "n/a"];

fn slack_bucket(slack: Option<i64>) -> usize {
    match slack {
        None => 5,
        Some(s) if s < 50 => 0,
        Some(s) if s < 100 => 1,
        Some(s) if s < 200 => 2,
        Some(s) if s < 400 => 3,
        Some(_) => 4,
    }
}

impl Table {
    /// Count the records whose search went `extra` plies deeper than the cut.
    pub fn new(records: &[Record], extra: u32) -> Self {
        let mut table = Self::default();
        let mut events = BTreeMap::new();
        let mut events_known = true;
        for r in records.iter().filter(|r| r.target_depth - r.depth == extra) {
            let outcome = r.outcome();
            table.total.add(outcome);
            table.by_depth.entry(r.depth).or_default().add(outcome);
            table
                .by_slack
                .entry(slack_bucket(r.slack()))
                .or_default()
                .add(outcome);
            table
                .by_improving
                .entry(r.improving)
                .or_default()
                .add(outcome);
            table
                .by_raw
                .entry(r.raw_reaches_beta())
                .or_default()
                .add(outcome);
            if let (EndReason::Mate, Some((_, score))) = (r.end, r.result) {
                table.mates[usize::from(score < 0)] += 1;
            }
            table
                .by_root
                .entry(r.root_id.clone())
                .or_default()
                .add(outcome);
            match r.stratum_events {
                Some(n) => {
                    events.insert((r.run_id.as_str(), r.root_id.as_str(), r.depth), n);
                }
                None => events_known = false,
            }
            if outcome == Outcome::Overturned {
                table.shortfalls.extend(r.score_over_beta());
            }
        }
        if events_known {
            for ((_, _, depth), n) in events {
                *table.events_by_depth.entry(depth).or_default() += n;
            }
        }
        table.shortfalls.sort_unstable();
        table
    }

    /// Mean of the per-root rates: every root counts the same, however many
    /// samples it gave.
    pub fn root_mean_rate(&self) -> Option<f64> {
        let rates: Vec<f64> = self
            .by_root
            .values()
            .filter_map(|c| c.overturn_rate())
            .collect();
        (!rates.is_empty()).then(|| rates.iter().sum::<f64>() / rates.len() as f64)
    }

    /// The per-depth rates weighted by how often RFP cut at each depth: a
    /// rough rate per cutoff in the sampled depths. Depths without a decided
    /// sample are left out.
    pub fn event_weighted_rate(&self) -> Option<f64> {
        let mut weighted = 0.0;
        let mut weight = 0.0;
        for (depth, &events) in &self.events_by_depth {
            if let Some(rate) = self.by_depth[depth].overturn_rate() {
                weighted += events as f64 * rate;
                weight += events as f64;
            }
        }
        (weight > 0.0).then_some(weighted / weight)
    }

    fn write(&self, out: &mut String, title: &str) {
        let _ = writeln!(out, "## {title}\n");
        let _ = writeln!(
            out,
            "| group | overturned | held | decided | rate | unknown | terminal |"
        );
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|");
        row(out, "all", self.total);
        for (depth, &counts) in &self.by_depth {
            row(out, &format!("depth {depth}"), counts);
        }
        for (&bucket, &counts) in &self.by_slack {
            row(out, &format!("slack {}", SLACK_LABELS[bucket]), counts);
        }
        for (&improving, &counts) in &self.by_improving {
            let name = improving.map_or("n/a", |yes| if yes { "yes" } else { "no" });
            row(out, &format!("improving {name}"), counts);
        }
        for (&raw, &counts) in &self.by_raw {
            let name = raw.map_or("n/a", |yes| if yes { ">= beta" } else { "< beta" });
            row(out, &format!("raw eval {name}"), counts);
        }
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- unknown rate: {}",
            percent(self.total.unknown_rate())
        );
        let _ = writeln!(
            out,
            "- mates: {} for the side to move, {} against",
            self.mates[0], self.mates[1]
        );
        let _ = writeln!(
            out,
            "- mean of per-root rates: {} ({} roots)",
            percent(self.root_mean_rate()),
            self.by_root.len()
        );
        let _ = writeln!(
            out,
            "- rate weighted by RFP cutoffs per depth: {}",
            percent(self.event_weighted_rate())
        );
        if let Some(&median) = self.shortfalls.get(self.shortfalls.len() / 2) {
            let _ = writeln!(
                out,
                "- overturned, score minus beta: median {median}, lowest {}",
                self.shortfalls[0]
            );
        }
        let _ = writeln!(out);
    }
}

fn percent(rate: Option<f64>) -> String {
    rate.map_or("n/a".into(), |r| format!("{:.1}%", 100.0 * r))
}

fn row(out: &mut String, name: &str, c: Counts) {
    let mark = if c.decided() < FEW { " (few)" } else { "" };
    let _ = writeln!(
        out,
        "| {name} | {} | {} | {} | {}{mark} | {} | {} |",
        c.overturned,
        c.held,
        c.decided(),
        percent(c.overturn_rate()),
        c.unknown,
        c.terminal
    );
}

/// The report the `analyze_rfp` example prints: the main table, the same-depth
/// control, then a table for each other target depth.
pub fn report(records: &[Record]) -> String {
    let mut extras = vec![MAIN_EXTRA_DEPTH, 0];
    for extra in records.iter().map(|r| r.target_depth - r.depth) {
        if !extras.contains(&extra) {
            extras.push(extra);
        }
    }
    extras[2..].sort_unstable();
    let mut out = String::new();
    for extra in extras {
        let title = match extra {
            MAIN_EXTRA_DEPTH => "Searched two plies deeper (main)".into(),
            0 => "Searched to the same depth (control)".into(),
            _ => format!("Searched {extra} plies deeper"),
        };
        Table::new(records, extra).write(&mut out, &title);
    }
    let _ = writeln!(
        out,
        "The rate is disagreement with the repeated search, not a proven error rate.\n\
         (few): fewer than {FEW} decided samples."
    );
    out
}
