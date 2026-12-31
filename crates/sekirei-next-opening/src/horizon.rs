//! What a position turns out to be worth 10, 20 and 40 plies later, and
//! whether its pieces say more about that than its present scores do.
//!
//! Every value is for the side to move, which is the same side again after an
//! even number of plies.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::features::{Board, PLACES};
use crate::metrics::{quantile, resampled_interval};
use crate::split::{self, Split, order};
use crate::strategy::{Opening, opening};

/// Schema of [`Row`] lines.
pub const ROW_SCHEMA: &str = "next-opening-horizon-v1";
/// Plies ahead of the three values.
pub const HORIZONS: [u32; 3] = [10, 20, 40];
/// Outputs of a prediction: the three values, then the expected points.
pub const OUTPUTS: usize = 4;
const POINTS: usize = 3;
/// Larger scores count as this.
pub const CLIP: i32 = 1_500;
/// Centipawns of one unit inside the models.
const UNIT: f64 = 600.0;
/// What a hidden unit lets through below 0, so that it can come back.
const LEAK: f64 = 0.1;

/// One position of a game and what followed.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Row {
    /// Always [`ROW_SCHEMA`].
    pub schema: String,
    /// The game.
    pub game: String,
    /// Moves played before the position.
    pub ply: u32,
    /// The position.
    pub sfen: String,
    /// The move that was played, the only one whose future is known.
    #[serde(rename = "move")]
    pub mv: String,
    /// Static evaluation.
    #[serde(rename = "static")]
    pub still: i32,
    /// Score of the search that chose the move.
    pub short: i32,
    /// Scores of the searches [`HORIZONS`] plies later; `None` if the game had
    /// ended or the score was a mate.
    pub later: [Option<i32>; 3],
    /// 1, 0 or -1 for the side to move.
    pub outcome: i32,
    /// Plies until the game ended.
    pub plies_left: u32,
}

/// Contradictions in the rows, one line each.
pub fn check(rows: &[Row]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut problems = Vec::new();
    for row in rows {
        let mut wrong = |what: &str| problems.push(format!("{} ply {}: {what}", row.game, row.ply));
        if row.schema != ROW_SCHEMA {
            wrong("another schema");
        }
        if !seen.insert((&row.game, row.ply)) {
            wrong("twice");
        }
        if !(-1..=1).contains(&row.outcome) {
            wrong("no outcome");
        }
        if HORIZONS
            .iter()
            .zip(row.later)
            .any(|(&h, later)| later.is_some() && h > row.plies_left)
        {
            wrong("a value after the end of the game");
        }
        if Board::new(&row.sfen, None, row.ply).is_none() {
            wrong("an unreadable position");
        }
    }
    problems
}

/// The split of every row. Games that share a position stay together.
pub fn splits(rows: &[Row], seed: u64) -> Vec<Split> {
    let mut games: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for row in rows {
        let key = row.sfen.rsplit_once(' ').map_or("", |(key, _)| key);
        games.entry(&row.game).or_default().push(key.to_string());
    }
    let list: Vec<split::Game> = games
        .iter()
        .map(|(id, keys)| split::Game {
            id: id.to_string(),
            class: String::new(),
            keys: keys.clone(),
            candidates: Vec::new(),
        })
        .collect();
    let groups = split::groups(&list, usize::MAX);
    let by_game: BTreeMap<&str, Split> = list
        .iter()
        .zip(groups)
        .map(|(game, group)| {
            let percent = order(seed, &list[group].id) % 100;
            let split = match percent {
                0..70 => Split::Train,
                70..85 => Split::Tune,
                _ => Split::Sealed,
            };
            (game.id.as_str(), split)
        })
        .collect();
    rows.iter().map(|row| by_game[row.game.as_str()]).collect()
}

/// What the models are asked to say about a row, in units; `None` is unknown.
fn targets(row: &Row) -> [Option<f64>; OUTPUTS] {
    let value = |later: Option<i32>| later.map(|cp| f64::from(cp.clamp(-CLIP, CLIP)) / UNIT);
    let [a, b, c] = row.later.map(value);
    [a, b, c, Some(f64::from(row.outcome + 1) / 2.0)]
}

/// Which present facts a simple prediction uses.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Base {
    /// The band of the move number.
    Mean,
    /// The static evaluation and the move number.
    Static,
    /// Those and the score of the search.
    Search,
}

impl Base {
    fn inputs(self, row: &Row) -> Vec<f64> {
        let ply = f64::from(row.ply) / 40.0;
        let score = |cp: i32| f64::from(cp.clamp(-CLIP, CLIP)) / UNIT;
        let mut inputs = vec![1.0];
        if self == Self::Mean {
            inputs.push(f64::from(u8::from(row.ply >= 20)));
            inputs.push(f64::from(u8::from(row.ply >= 30)));
            return inputs;
        }
        let still = score(row.still);
        inputs.extend([ply, still, still.tanh(), still * ply]);
        if self == Self::Search {
            let short = score(row.short);
            inputs.extend([short, short.tanh(), short * ply]);
        }
        inputs
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Solve `a x = b` for a symmetric positive matrix.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        for j in i + 1..n {
            let factor = a[j][i] / a[i][i];
            let (above, below) = a.split_at_mut(j);
            for (x, y) in below[0].iter_mut().zip(&above[i]).skip(i) {
                *x -= factor * y;
            }
            b[j] -= factor * b[i];
        }
    }
    for i in (0..n).rev() {
        let known: f64 = (i + 1..n).map(|j| a[i][j] * b[j]).sum();
        b[i] = (b[i] - known) / a[i][i];
    }
    b
}

/// A least-squares fit for the values and a logistic one for the points.
#[derive(Clone, Debug, PartialEq)]
pub struct Simple {
    base: Base,
    weights: [Vec<f64>; OUTPUTS],
}

impl Simple {
    /// Fit every output on the rows that have it.
    pub fn fit(base: Base, rows: &[&Row]) -> Self {
        let inputs: Vec<Vec<f64>> = rows.iter().map(|row| base.inputs(row)).collect();
        let targets: Vec<_> = rows.iter().map(|row| targets(row)).collect();
        let size = base.inputs(&Row::default()).len();
        let weights = std::array::from_fn(|k| {
            let mut weights = vec![0.0; size];
            // One Newton step is exact for least squares.
            for _ in 0..if k == POINTS { 12 } else { 1 } {
                let mut a = vec![vec![0.0; size]; size];
                let mut b = vec![0.0; size];
                for (i, row) in a.iter_mut().enumerate() {
                    row[i] = 1e-3;
                }
                for (x, target) in inputs.iter().zip(&targets) {
                    let Some(target) = target[k] else { continue };
                    let z: f64 = x.iter().zip(&weights).map(|(x, w)| x * w).sum();
                    let (now, slope) = if k == POINTS {
                        (sigmoid(z), sigmoid(z) * (1.0 - sigmoid(z)))
                    } else {
                        (z, 1.0)
                    };
                    for (i, &xi) in x.iter().enumerate() {
                        b[i] += xi * (target - now);
                        for (j, &xj) in x.iter().enumerate() {
                            a[i][j] += slope * xi * xj;
                        }
                    }
                }
                for (w, d) in weights.iter_mut().zip(solve(a, b)) {
                    *w += d;
                }
            }
            weights
        });
        Self { base, weights }
    }

    /// Outputs before the points become a probability.
    fn raw(&self, row: &Row) -> [f64; OUTPUTS] {
        let inputs = self.base.inputs(row);
        std::array::from_fn(|k| {
            inputs
                .iter()
                .zip(&self.weights[k])
                .map(|(x, w)| x * w)
                .sum()
        })
    }
}

impl Default for Row {
    fn default() -> Self {
        Self {
            schema: ROW_SCHEMA.into(),
            game: String::new(),
            ply: 0,
            sfen: String::new(),
            mv: String::new(),
            still: 0,
            short: 0,
            later: [None; 3],
            outcome: 0,
            plies_left: 0,
        }
    }
}

/// How [`Placed`] is trained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Shared hidden units; 0 gives every output its own linear correction.
    pub hidden: usize,
    /// Passes over the rows.
    pub epochs: usize,
    /// AdaGrad step.
    pub rate: f64,
    /// Pull of every weight toward 0.
    pub decay: f64,
    /// Order of the rows and first weights.
    pub seed: u64,
}

/// A [`Simple`] prediction corrected by where the pieces are.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    simple: Simple,
    hidden: usize,
    /// By place: its weight on every output, or on every hidden unit.
    weights: Vec<f64>,
    /// By hidden unit: its weight on every output.
    out: Vec<f64>,
}

fn places(row: &Row) -> Vec<u32> {
    let mut places = Vec::new();
    if let Some(board) = Board::new(&row.sfen, None, row.ply) {
        board.placement(&mut places);
    }
    places
}

impl Placed {
    fn correction(&self, places: &[u32]) -> (Vec<f64>, [f64; OUTPUTS]) {
        let width = if self.hidden == 0 {
            OUTPUTS
        } else {
            self.hidden
        };
        let mut sums = vec![0.0; width];
        for &place in places {
            let row = &self.weights[place as usize * width..][..width];
            for (sum, w) in sums.iter_mut().zip(row) {
                *sum += w;
            }
        }
        if self.hidden == 0 {
            let out = std::array::from_fn(|k| sums[k]);
            return (sums, out);
        }
        sums.iter_mut().for_each(|sum| *sum = sum.max(LEAK * *sum));
        let out = std::array::from_fn(|k| {
            let units = sums.iter().enumerate();
            units.map(|(h, u)| u * self.out[h * OUTPUTS + k]).sum()
        });
        (sums, out)
    }

    /// Train on `rows` and call `after` with the model of every pass.
    pub fn train(
        simple: &Simple,
        rows: &[&Row],
        settings: &Settings,
        mut after: impl FnMut(usize, &Self),
    ) {
        let width = if settings.hidden == 0 {
            OUTPUTS
        } else {
            settings.hidden
        };
        let small = |i: usize, name: &str| {
            let random = order(settings.seed, &format!("{name}{i}")) as f64 / u64::MAX as f64;
            (random - 0.5) * 0.1
        };
        let start = |n: usize, name: &str| -> Vec<f64> {
            let random = settings.hidden > 0;
            (0..n)
                .map(|i| if random { small(i, name) } else { 0.0 })
                .collect()
        };
        let mut model = Self {
            simple: simple.clone(),
            hidden: settings.hidden,
            weights: start(PLACES * width, "in"),
            out: start(settings.hidden * OUTPUTS, "out"),
        };
        let mut sums = [vec![1.0; model.weights.len()], vec![1.0; model.out.len()]];
        let step = |weight: &mut f64, sum: &mut f64, gradient: f64| {
            let gradient = gradient + settings.decay * *weight;
            *sum += gradient * gradient;
            *weight -= settings.rate * gradient / sum.sqrt();
        };
        let known: Vec<_> = rows
            .iter()
            .map(|row| (places(row), simple.raw(row), targets(row)))
            .collect();
        let mut turns: Vec<usize> = (0..rows.len()).collect();
        for epoch in 1..=settings.epochs {
            turns.sort_by_key(|i| order(settings.seed + epoch as u64, &i.to_string()));
            for &i in &turns {
                let (places, raw, targets) = &known[i];
                let (units, correction) = model.correction(places);
                let errors: [f64; OUTPUTS] = std::array::from_fn(|k| {
                    let z = raw[k] + correction[k];
                    targets[k].map_or(0.0, |t| if k == POINTS { sigmoid(z) - t } else { z - t })
                });
                let mut inner = vec![0.0; width];
                if settings.hidden == 0 {
                    inner.copy_from_slice(&errors);
                } else {
                    for (h, unit) in units.iter().enumerate() {
                        for (k, error) in errors.iter().enumerate() {
                            let at = h * OUTPUTS + k;
                            inner[h] += error * model.out[at];
                            step(&mut model.out[at], &mut sums[1][at], error * unit);
                        }
                        if *unit < 0.0 {
                            inner[h] *= LEAK;
                        }
                    }
                }
                for &place in places {
                    for (j, gradient) in inner.iter().enumerate().filter(|(_, g)| **g != 0.0) {
                        let at = place as usize * width + j;
                        step(&mut model.weights[at], &mut sums[0][at], *gradient);
                    }
                }
            }
            after(epoch, &model);
        }
    }
}

/// Anything that predicts the values in centipawns and the expected points.
pub trait Predict {
    /// The four outputs.
    fn predict(&self, row: &Row) -> [f64; OUTPUTS];
}

fn finish(raw: [f64; OUTPUTS]) -> [f64; OUTPUTS] {
    let limit = f64::from(CLIP);
    let value = |k: usize| (raw[k] * UNIT).clamp(-limit, limit);
    [value(0), value(1), value(2), sigmoid(raw[POINTS])]
}

impl Predict for Simple {
    fn predict(&self, row: &Row) -> [f64; OUTPUTS] {
        finish(self.raw(row))
    }
}

impl Predict for Placed {
    fn predict(&self, row: &Row) -> [f64; OUTPUTS] {
        let correction = self.correction(&places(row)).1;
        let raw = self.simple.raw(row);
        finish(std::array::from_fn(|k| raw[k] + correction[k]))
    }
}

/// Absolute error in centipawns, or squared error of the points, of every row
/// that has the output.
pub fn errors<'a>(model: &dyn Predict, rows: &[&'a Row], output: usize) -> Vec<(&'a str, f64)> {
    rows.iter()
        .filter_map(|row| {
            let target = targets(row)[output]?;
            let now = model.predict(row)[output];
            let error = if output == POINTS {
                (now - target).powi(2)
            } else {
                (now - target * UNIT).abs()
            };
            Some((row.game.as_str(), error))
        })
        .collect()
}

/// Mean of the second fields.
pub fn mean(errors: &[(&str, f64)]) -> f64 {
    errors.iter().map(|e| e.1).sum::<f64>() / errors.len().max(1) as f64
}

/// How much smaller the errors of `model` are than those of `base`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gain {
    /// Rows compared.
    pub rows: usize,
    /// Mean error of the base.
    pub base: f64,
    /// Mean error of the model.
    pub model: f64,
    /// 95% interval of base minus model, redrawing whole games.
    pub interval: (f64, f64),
}

impl Gain {
    /// Compare two predictions on the same rows.
    pub fn of(
        base: &dyn Predict,
        model: &dyn Predict,
        rows: &[&Row],
        output: usize,
    ) -> Option<Self> {
        let (old, new) = (errors(base, rows, output), errors(model, rows, output));
        let saved = old
            .iter()
            .zip(&new)
            .map(|(old, new)| (old.0, old.1 - new.1));
        Some(Self {
            rows: old.len(),
            base: mean(&old),
            model: mean(&new),
            interval: resampled_interval(saved)?,
        })
    }

    /// The error left out, as a share of the base's.
    pub fn share(&self) -> f64 {
        (self.base - self.model) / self.base
    }

    /// The preregistered test: at least 2% less, and an interval above 0.
    pub fn passes(&self) -> bool {
        self.share() >= 0.02 && self.interval.0 > 0.0
    }
}

/// Half the width that holds `share` of the errors.
pub fn half_width(model: &dyn Predict, rows: &[&Row], output: usize, share: f64) -> Option<f64> {
    let mut errors: Vec<f64> = errors(model, rows, output).iter().map(|e| e.1).collect();
    errors.sort_by(f64::total_cmp);
    quantile(&errors, share)
}

/// Share of the rows whose value lies within `half` of the prediction.
pub fn coverage(model: &dyn Predict, rows: &[&Row], output: usize, half: f64) -> f64 {
    let errors = errors(model, rows, output);
    errors.iter().filter(|e| e.1 <= half).count() as f64 / errors.len().max(1) as f64
}

/// Predicted and real mean points, and the number of rows, in ten equal steps
/// of the prediction.
pub fn calibration(model: &dyn Predict, rows: &[&Row]) -> [(f64, f64, usize); 10] {
    let mut steps = [(0.0, 0.0, 0); 10];
    for row in rows {
        let now = model.predict(row)[POINTS];
        let step = &mut steps[((now * 10.0) as usize).min(9)];
        step.0 += now;
        step.1 += f64::from(row.outcome + 1) / 2.0;
        step.2 += 1;
    }
    steps.map(|(now, real, n)| (now / n.max(1) as f64, real / n.max(1) as f64, n))
}

/// The type of opening the position shows.
pub fn kind(row: &Row) -> Opening {
    opening([row.sfen.as_str()])
}

/// A prediction handed to another crate.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Exchange {
    /// Position without the move number.
    pub position_id: String,
    /// Game and ply, which also identify the history.
    pub history_id: String,
    /// The move played.
    #[serde(rename = "move")]
    pub mv: String,
    /// `b` or `w`: whose value it is.
    pub root_side: String,
    /// Weights behind the present scores.
    pub eval_version: String,
    /// Plies ahead; `None` for the end of the game.
    pub horizon: Option<u32>,
    /// `cp` or `points`.
    pub value_kind: String,
    /// The prediction.
    pub prediction: f64,
    /// Half width of its 80% interval.
    pub uncertainty: f64,
    /// Whether the outcome to compare with exists.
    pub valid: bool,
}

/// The predictions of one row. `halves` are the widths of its intervals.
pub fn exchange(
    model: &dyn Predict,
    row: &Row,
    eval_version: &str,
    halves: &[f64; OUTPUTS],
) -> Vec<Exchange> {
    let found = model.predict(row);
    let known = targets(row);
    let side = row.sfen.split(' ').nth(1).unwrap_or_default();
    (0..OUTPUTS)
        .map(|k| Exchange {
            position_id: row.sfen.rsplit_once(' ').map_or("", |(key, _)| key).into(),
            history_id: format!("{}+{}", row.game, row.ply),
            mv: row.mv.clone(),
            root_side: side.into(),
            eval_version: eval_version.into(),
            horizon: HORIZONS.get(k).copied(),
            value_kind: if k == POINTS { "points" } else { "cp" }.into(),
            prediction: found[k],
            uncertainty: halves[k],
            valid: known[k].is_some(),
        })
        .collect()
}

/// Match predictions with the histories another crate asks for. Fails if one is
/// missing or was made with other weights.
pub fn join<'a>(
    predictions: &'a [Exchange],
    wanted: &[&str],
    eval_version: &str,
) -> Result<Vec<&'a Exchange>, String> {
    let other = predictions
        .iter()
        .filter(|p| p.eval_version != eval_version);
    let other = other.count();
    if other > 0 {
        return Err(format!("{other} predictions of another evaluation"));
    }
    let known: BTreeSet<&str> = predictions.iter().map(|p| p.history_id.as_str()).collect();
    let missing = wanted.iter().filter(|w| !known.contains(**w)).count();
    if missing > 0 {
        return Err(format!("{missing} histories without a prediction"));
    }
    let wanted: BTreeSet<&str> = wanted.iter().copied().collect();
    let found = predictions
        .iter()
        .filter(|p| wanted.contains(p.history_id.as_str()));
    Ok(found.collect())
}
