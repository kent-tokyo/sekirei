//! Predicting which RFP cutoffs a deeper search overturns.
//!
//! Each model sees only what the search knows at the cutoff. They are compared
//! out of fold: every sample is predicted by a model fitted without any sample
//! of the same root position.

use std::collections::BTreeMap;
use std::fmt::Write;

use crate::input::Record;
use crate::outcome::Outcome;

/// One decided cutoff.
#[derive(Clone, Debug, PartialEq)]
pub struct Example {
    /// Root position (one game each in the development set).
    pub root: String,
    /// Depth at the cutoff.
    pub depth: u32,
    /// Evaluation above what RFP needed, in centipawns.
    pub slack: i64,
    /// Whether the search called the node improving.
    pub improving: bool,
    /// Raw evaluation minus beta.
    pub raw_over_beta: i64,
    /// How many RFP cutoffs this sample stands for.
    pub weight: f64,
    /// A deeper search fell below beta.
    pub overturned: bool,
}

/// The decided records at one extra depth that carry every feature. The weight
/// is the number of cutoffs in the sample's root and depth over the samples
/// taken there.
pub fn examples(records: &[Record], extra: u32) -> Vec<Example> {
    let at_extra = || {
        records
            .iter()
            .filter(move |r| r.target_depth - r.depth == extra)
    };
    let mut taken: BTreeMap<(&str, &str, u32), f64> = BTreeMap::new();
    for r in at_extra() {
        *taken.entry((&r.run_id, &r.root_id, r.depth)).or_default() += 1.0;
    }
    at_extra()
        .filter_map(|r| {
            let overturned = match r.outcome() {
                Outcome::Overturned => true,
                Outcome::Held => false,
                Outcome::Unknown | Outcome::Terminal => return None,
            };
            Some(Example {
                root: r.root_id.clone(),
                depth: r.depth,
                slack: r.slack()?,
                improving: r.improving?,
                raw_over_beta: i64::from(r.raw_eval?) - i64::from(r.beta),
                weight: r.stratum_events? as f64
                    / taken[&(r.run_id.as_str(), r.root_id.as_str(), r.depth)],
                overturned,
            })
        })
        .collect()
}

/// A model family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Model {
    /// Mean rate per depth.
    Depth,
    /// Rate per depth group and slack bucket.
    SlackTable,
    /// Rate per depth group and whether the raw evaluation reached beta.
    RawTable,
    /// Logistic regression on depth, slack and `improving`.
    Logistic,
    /// The same with the raw evaluation's distance from beta.
    LogisticRaw,
}

impl Model {
    /// Every family, simplest first.
    pub const ALL: [Self; 5] = [
        Self::Depth,
        Self::SlackTable,
        Self::RawTable,
        Self::Logistic,
        Self::LogisticRaw,
    ];

    /// Name in the report.
    pub fn name(self) -> &'static str {
        match self {
            Self::Depth => "depth",
            Self::SlackTable => "depth x slack table",
            Self::RawTable => "depth x raw<beta table",
            Self::Logistic => "logistic: depth, slack, improving",
            Self::LogisticRaw => "logistic: + raw - beta",
        }
    }

    fn cell(self, e: &Example) -> (u32, usize) {
        let group = u32::from(e.depth > 3);
        match self {
            Self::SlackTable => (
                group,
                [50, 100, 200, 400].partition_point(|&s| s <= e.slack),
            ),
            Self::RawTable => (group, usize::from(e.raw_over_beta < 0)),
            _ => (e.depth, 0),
        }
    }

    fn features(self, e: &Example) -> Vec<f64> {
        let mut x = vec![
            1.0,
            f64::from(e.depth.min(8)) / 4.0,
            e.slack.clamp(0, 800) as f64 / 200.0,
            f64::from(u8::from(e.improving)),
        ];
        if self == Self::LogisticRaw {
            x.push(e.raw_over_beta.clamp(-400, 800) as f64 / 200.0);
            x.push(f64::from(u8::from(e.raw_over_beta < 0)));
        }
        x
    }

    /// Fit on `data`.
    pub fn fit(self, data: &[&Example]) -> Fitted {
        match self {
            Self::Logistic | Self::LogisticRaw => {
                let rows: Vec<_> = data
                    .iter()
                    .map(|e| (self.features(e), e.overturned))
                    .collect();
                Fitted::Logistic(self, fit_logistic(&rows))
            }
            _ => {
                let hits = data.iter().filter(|e| e.overturned).count() as f64;
                let base = hits / data.len().max(1) as f64;
                let mut cells: BTreeMap<_, (f64, f64)> = BTreeMap::new();
                for e in data {
                    let cell = cells.entry(self.cell(e)).or_default();
                    cell.0 += f64::from(u8::from(e.overturned));
                    cell.1 += 1.0;
                }
                // Shrink small cells toward the overall rate.
                let rates = cells
                    .into_iter()
                    .map(|(k, (hit, n))| (k, (hit + 10.0 * base) / (n + 10.0)))
                    .collect();
                Fitted::Table(self, rates, base)
            }
        }
    }
}

/// A fitted model.
#[derive(Clone, Debug)]
pub enum Fitted {
    /// Rates per cell, and the overall rate for cells never seen.
    Table(Model, BTreeMap<(u32, usize), f64>, f64),
    /// Coefficients of a logistic regression.
    Logistic(Model, Vec<f64>),
}

impl Fitted {
    /// Predicted probability that the cutoff is overturned.
    pub fn predict(&self, e: &Example) -> f64 {
        match self {
            Self::Table(model, rates, base) => *rates.get(&model.cell(e)).unwrap_or(base),
            Self::Logistic(model, w) => logistic(dot(w, &model.features(e))),
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn logistic(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Ridge-penalised logistic regression by Newton's method; the intercept is
/// not penalised.
fn fit_logistic(rows: &[(Vec<f64>, bool)]) -> Vec<f64> {
    let n = rows.first().map_or(0, |(x, _)| x.len());
    let mut w = vec![0.0; n];
    for _ in 0..25 {
        // Augmented matrix [H | g].
        let mut m = vec![vec![0.0; n + 1]; n];
        for (x, y) in rows {
            let p = logistic(dot(&w, x));
            let error = f64::from(u8::from(*y)) - p;
            let curve = (p * (1.0 - p)).max(1e-9);
            for i in 0..n {
                m[i][n] += error * x[i];
                for j in 0..n {
                    m[i][j] += curve * x[i] * x[j];
                }
            }
        }
        for i in 1..n {
            m[i][i] += 1.0;
            m[i][n] -= w[i];
        }
        let step = solve(m);
        for (weight, s) in w.iter_mut().zip(&step) {
            *weight += s.clamp(-2.0, 2.0);
        }
        if step.iter().all(|s| s.abs() < 1e-9) {
            break;
        }
    }
    w
}

/// Solve a symmetric positive definite system given as `[A | b]`.
fn solve(mut m: Vec<Vec<f64>>) -> Vec<f64> {
    let n = m.len();
    for i in 0..n {
        let pivot = m[i].clone();
        for (k, row) in m.iter_mut().enumerate() {
            if k != i {
                let factor = row[i] / pivot[i];
                for (value, p) in row.iter_mut().zip(&pivot) {
                    *value -= factor * p;
                }
            }
        }
    }
    (0..n).map(|i| m[i][n] / m[i][i]).collect()
}

/// Deterministic SplitMix64 generator for fold assignment and resampling.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// Folds of the cross-validation.
pub const FOLDS: usize = 5;

/// The fold of each example. A root is never split between folds.
pub fn folds(data: &[Example], seed: u64) -> Vec<usize> {
    let mut roots: Vec<&str> = data.iter().map(|e| e.root.as_str()).collect();
    roots.sort_unstable();
    roots.dedup();
    let mut rng = Rng(seed);
    for i in (1..roots.len()).rev() {
        roots.swap(i, rng.below(i + 1));
    }
    let fold: BTreeMap<&str, usize> = roots
        .iter()
        .enumerate()
        .map(|(i, &root)| (root, i % FOLDS))
        .collect();
    data.iter().map(|e| fold[e.root.as_str()]).collect()
}

/// Out-of-fold predictions of one model.
pub fn cross_validate(model: Model, data: &[Example], seed: u64) -> Vec<f64> {
    let folds = folds(data, seed);
    let mut out = vec![0.0; data.len()];
    for fold in 0..FOLDS {
        let train: Vec<&Example> = data
            .iter()
            .zip(&folds)
            .filter_map(|(e, &f)| (f != fold).then_some(e))
            .collect();
        let fitted = model.fit(&train);
        for (i, e) in data.iter().enumerate().filter(|(i, _)| folds[*i] == fold) {
            out[i] = fitted.predict(e);
        }
    }
    out
}

/// Weighted mean squared error of the predictions.
pub fn brier(data: &[Example], predictions: &[f64], weighted: bool) -> f64 {
    let (mut sum, mut total) = (0.0, 0.0);
    for (e, p) in data.iter().zip(predictions) {
        let w = if weighted { e.weight } else { 1.0 };
        sum += w * (p - f64::from(u8::from(e.overturned))).powi(2);
        total += w;
    }
    sum / total
}

/// Overturned cutoffs found by spending extra search on the `budget` share of
/// cutoffs with the highest predictions, as (share of all overturned, found
/// per 1,000 extra searches). Ties at the edge are taken in proportion.
pub fn found(data: &[Example], predictions: &[f64], budget: f64, weighted: bool) -> (f64, f64) {
    let w = |e: &Example| if weighted { e.weight } else { 1.0 };
    let mut order: Vec<usize> = (0..data.len()).collect();
    order.sort_by(|&a, &b| predictions[b].total_cmp(&predictions[a]));
    let total: f64 = data.iter().map(w).sum();
    let all: f64 = data.iter().filter(|e| e.overturned).map(w).sum();
    let mut left = budget * total;
    let mut hits = 0.0;
    for tied in order.chunk_by(|&a, &b| predictions[a] == predictions[b]) {
        let size: f64 = tied.iter().map(|&i| w(&data[i])).sum();
        let here: f64 = tied
            .iter()
            .filter(|&&i| data[i].overturned)
            .map(|&i| w(&data[i]))
            .sum();
        let share = (left / size).min(1.0);
        hits += share * here;
        left -= share * size;
        if left <= 0.0 {
            break;
        }
    }
    (hits / all, 1000.0 * hits / (budget * total))
}

/// 95% interval of `brier(b) - brier(a)` when whole roots are resampled.
pub fn brier_gain_interval(data: &[Example], a: &[f64], b: &[f64], seed: u64) -> (f64, f64) {
    let mut roots: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    for ((e, pa), pb) in data.iter().zip(a).zip(b) {
        let y = f64::from(u8::from(e.overturned));
        let root = roots.entry(&e.root).or_default();
        root.0 += (pb - y).powi(2) - (pa - y).powi(2);
        root.1 += 1.0;
    }
    let roots: Vec<(f64, f64)> = roots.into_values().collect();
    let mut rng = Rng(seed);
    let mut gains: Vec<f64> = (0..2000)
        .map(|_| {
            let (sum, n) = (0..roots.len())
                .map(|_| roots[rng.below(roots.len())])
                .fold((0.0, 0.0), |s, r| (s.0 + r.0, s.1 + r.1));
            sum / n
        })
        .collect();
    gains.sort_unstable_by(f64::total_cmp);
    (gains[50], gains[1949])
}

/// Compare every model on the records at one extra depth.
pub fn report(records: &[Record], extra: u32) -> Result<String, String> {
    let data = examples(records, extra);
    let hits = data.iter().filter(|e| e.overturned).count();
    let roots = data
        .iter()
        .map(|e| e.root.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    if hits == 0 || hits == data.len() || roots < FOLDS {
        return Err(format!(
            "nothing to predict: {hits} of {} overturned, {roots} roots",
            data.len()
        ));
    }
    let seed = 1;
    let predictions = Model::ALL.map(|m| cross_validate(m, &data, seed));
    let mut out = String::new();
    let _ = writeln!(
        out,
        "## Predicting overturns {extra} plies deeper\n\n\
         {} cutoffs, {hits} overturned, {roots} roots, {FOLDS}-fold by root\n",
        data.len()
    );
    let _ = writeln!(
        out,
        "| model | Brier | change vs depth (95%) | found at 10% | per 1,000 | Brier, by cutoffs | found at 10%, by cutoffs |\n\
         |---|---:|---:|---:|---:|---:|---:|"
    );
    for (model, p) in Model::ALL.iter().zip(&predictions) {
        let (low, high) = brier_gain_interval(&data, &predictions[0], p, seed);
        let (share, per_thousand) = found(&data, p, 0.1, false);
        let _ = writeln!(
            out,
            "| {} | {:.5} | {:+.5} ({low:+.5} to {high:+.5}) | {:.1}% | {per_thousand:.0} | {:.5} | {:.1}% |",
            model.name(),
            brier(&data, p, false),
            brier(&data, p, false) - brier(&data, &predictions[0], false),
            100.0 * share,
            brier(&data, p, true),
            100.0 * found(&data, p, 0.1, true).0,
        );
    }
    let last = &predictions[Model::ALL.len() - 1];
    let _ = writeln!(
        out,
        "\nCalibration of the last model:\n\n| predicted | cutoffs | mean predicted | overturned |\n|---|---:|---:|---:|"
    );
    for (low, high) in [
        (0.0, 0.02),
        (0.02, 0.05),
        (0.05, 0.1),
        (0.1, 0.2),
        (0.2, 1.01),
    ] {
        let bin: Vec<(f64, bool)> = last
            .iter()
            .zip(&data)
            .filter(|(p, _)| (low..high).contains(*p))
            .map(|(&p, e)| (p, e.overturned))
            .collect();
        if bin.is_empty() {
            continue;
        }
        let n = bin.len() as f64;
        let _ = writeln!(
            out,
            "| {low:.2}-{:.2} | {} | {:.1}% | {:.1}% |",
            high.min(1.0),
            bin.len(),
            100.0 * bin.iter().map(|b| b.0).sum::<f64>() / n,
            100.0 * bin.iter().filter(|b| b.1).count() as f64 / n
        );
    }
    let everything: Vec<&Example> = data.iter().collect();
    if let Fitted::Logistic(_, w) = Model::LogisticRaw.fit(&everything) {
        let _ = writeln!(
            out,
            "\nCoefficients on all data (1, depth/4, slack/200, improving, (raw-beta)/200, raw<beta): {w:.3?}\n"
        );
    }
    Ok(out)
}
