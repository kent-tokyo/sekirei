//! The `HalfKP` network in float form, its quantization-aware forward and
//! backward passes, and Adam.
//!
//! Every weight and activation is rounded to the grid the engine uses and the
//! gradient passes through the rounding, as in `scripts/train_halfkp.py`. The
//! rounded values are integers small enough for `i16` and `f32` to hold
//! exactly, so the forward pass has no rounding error of its own and the
//! result does not depend on the number of threads.

use crate::data::{KINGS, PAD, PIECES, SLOTS, Sample};
use crate::rng::Rng;
use rayon::prelude::*;

pub const HIDDEN: usize = 32;
/// King-and-piece rows of the feature transformer, stored piece by piece so
/// one task can update a piece's 81 rows and its shared row.
pub const ROWS: usize = PIECES * KINGS;
/// Largest transformer weight: `6 * 127 * 38` stays inside `i16`.
pub const FT_MAX: f32 = 6.0;
const HIDDEN_MAX: f32 = 127.0 / 64.0;
/// Scale of the hidden layers' sums and biases.
const SUM_SCALE: f32 = 64.0 * 127.0;
/// Samples per task. Fixed, so sums are added in the same order on any machine.
const CHUNK: usize = 256;
/// After this many steps without its feature, a row's momentum (0.9^160) no
/// longer changes its weights, and the row is left alone until the feature
/// returns. Its moments then catch up in one multiplication.
const IDLE: u32 = 160;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;

/// One parameter tensor with its Adam moments.
#[derive(Clone)]
pub struct Tensor {
    pub value: Vec<f32>,
    pub mean: Vec<f32>,
    pub square: Vec<f32>,
}

impl Tensor {
    fn new(value: Vec<f32>) -> Self {
        Self {
            mean: vec![0.0; value.len()],
            square: vec![0.0; value.len()],
            value,
        }
    }

    fn step(&mut self, adam: &Adam, gradient: &[f32], bound: f32) {
        adam.update(
            &mut self.value,
            &mut self.mean,
            &mut self.square,
            gradient,
            bound,
        );
    }
}

/// Adam as in `PyTorch` (betas 0.9 and 0.999, eps 1e-8, no weight decay).
pub struct Adam {
    rate: f32,
    root: f32,
}

impl Adam {
    /// `step` counts from 1.
    pub fn new(rate: f64, step: u32) -> Self {
        let step = f64::from(step);
        Self {
            rate: (rate / (1.0 - 0.9f64.powf(step))) as f32,
            root: (1.0 - 0.999f64.powf(step)).sqrt() as f32,
        }
    }

    #[inline]
    fn update(&self, p: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32], bound: f32) {
        for (((p, m), v), &g) in p.iter_mut().zip(m).zip(v).zip(g) {
            *m += (g - *m) * (1.0 - BETA1);
            *v = *v * BETA2 + g * g * (1.0 - BETA2);
            *p = (*p - self.rate * *m / (v.sqrt() / self.root + 1e-8)).clamp(-bound, bound);
        }
    }
}

/// Settings of the loss.
#[derive(Clone, Copy)]
pub struct Loss {
    pub lambda: f32,
    pub scale: f32,
}

impl Loss {
    fn target(self, sample: &Sample) -> f32 {
        self.lambda * sigmoid(sample.score / self.scale)
            + (1.0 - self.lambda) * (sample.result + 1.0) / 2.0
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The float network; `H` is the transformer width.
pub struct Net<const H: usize> {
    pub fv_scale: f32,
    /// `[PIECES][KINGS][H]`.
    pub transformer: Tensor,
    /// Step that last used each row; 0 for never.
    pub last_used: Vec<u32>,
    /// King-independent rows `[PIECES][H]`, added to every king's row.
    pub shared: Option<Tensor>,
    pub bias: Tensor,
    /// Hidden weights are `[output][input]`.
    pub hidden1: Tensor,
    pub hidden1_bias: Tensor,
    pub hidden2: Tensor,
    pub hidden2_bias: Tensor,
    pub output: Tensor,
    pub output_bias: Tensor,
}

/// Gradients of everything except the transformer rows.
struct Gradient<const H: usize> {
    bias: [f32; H],
    hidden1: Vec<f32>,
    hidden1_bias: [f32; HIDDEN],
    hidden2: [[f32; HIDDEN]; HIDDEN],
    hidden2_bias: [f32; HIDDEN],
    output: [f32; HIDDEN],
    output_bias: f32,
}

impl<const H: usize> Gradient<H> {
    fn new() -> Self {
        Self {
            bias: [0.0; H],
            hidden1: vec![0.0; HIDDEN * 2 * H],
            hidden1_bias: [0.0; HIDDEN],
            hidden2: [[0.0; HIDDEN]; HIDDEN],
            hidden2_bias: [0.0; HIDDEN],
            output: [0.0; HIDDEN],
            output_bias: 0.0,
        }
    }

    fn add(&mut self, other: &Self) {
        add(&mut self.bias, &other.bias);
        add(&mut self.hidden1, &other.hidden1);
        add(&mut self.hidden1_bias, &other.hidden1_bias);
        add(
            self.hidden2.as_flattened_mut(),
            other.hidden2.as_flattened(),
        );
        add(&mut self.hidden2_bias, &other.hidden2_bias);
        add(&mut self.output, &other.output);
        self.output_bias += other.output_bias;
    }
}

#[inline]
fn add(sum: &mut [f32], values: &[f32]) {
    for (sum, value) in sum.iter_mut().zip(values) {
        *sum += value;
    }
}

/// `sum += factor * values`.
#[inline]
fn add_scaled(sum: &mut [f32], values: &[f32], factor: f32) {
    for (sum, value) in sum.iter_mut().zip(values) {
        *sum += factor * value;
    }
}

/// The dense layers as integers stored in `f32`.
struct Quantized {
    bias: Vec<f32>,
    hidden1: Vec<f32>,
    /// `hidden1` by input, for the forward pass.
    hidden1_columns: Vec<[f32; HIDDEN]>,
    hidden1_bias: [f32; HIDDEN],
    hidden2: [[f32; HIDDEN]; HIDDEN],
    hidden2_columns: [[f32; HIDDEN]; HIDDEN],
    hidden2_bias: [f32; HIDDEN],
    output: [f32; HIDDEN],
    output_bias: f32,
}

/// Which rows a batch uses, and where.
struct Usage {
    /// Used rows in increasing order.
    rows: Vec<u32>,
    /// Position of each row in `rows`.
    slots: Vec<u32>,
    /// Range of each row's uses in `uses`.
    starts: Vec<u32>,
    /// `2 * sample + side`, row by row.
    uses: Vec<u32>,
}

impl Usage {
    fn new(samples: &[Sample]) -> Self {
        let sides = || samples.iter().flat_map(|sample| &sample.rows);
        let mut starts = vec![0u32; ROWS + 1];
        for &row in sides().flatten().filter(|&&row| row != PAD) {
            starts[row as usize + 1] += 1;
        }
        let mut rows = Vec::new();
        let mut slots = vec![0; ROWS];
        for row in 0..ROWS {
            if starts[row + 1] > 0 {
                slots[row] = rows.len() as u32;
                rows.push(row as u32);
            }
            starts[row + 1] += starts[row];
        }
        let mut next = starts.clone();
        let mut uses = vec![0; starts[ROWS] as usize];
        for (side, list) in sides().enumerate() {
            for &row in list.iter().filter(|&&row| row != PAD) {
                let at = &mut next[row as usize];
                uses[*at as usize] = side as u32;
                *at += 1;
            }
        }
        Self {
            rows,
            slots,
            starts,
            uses,
        }
    }

    fn of(&self, row: usize) -> &[u32] {
        &self.uses[self.starts[row] as usize..self.starts[row + 1] as usize]
    }
}

/// Values of one sample that the backward pass needs.
struct Activations<const H: usize> {
    /// Clipped transformer outputs, `0..=127`.
    input: [[f32; H]; 2],
    /// 1 where the clipping passes the gradient (strictly inside the range, as
    /// `PyTorch` 2.16 does), otherwise 0.
    open: [[f32; H]; 2],
    sum1: [f32; HIDDEN],
    hidden1: [f32; HIDDEN],
    sum2: [f32; HIDDEN],
    hidden2: [f32; HIDDEN],
}

/// A hidden layer's sums to its `0..=127` outputs.
fn activate(sums: &[f32; HIDDEN]) -> [f32; HIDDEN] {
    sums.map(|sum| (sum.clamp(0.0, SUM_SCALE) / 64.0).round_ties_even())
}

impl<const H: usize> Net<H> {
    /// Random initial weights, from the distributions of the Python trainer.
    pub fn random(fv_scale: u32, factorized: bool, seed: u64) -> Self {
        // A stream of its own: the data order uses `[seed]`.
        let mut rng = Rng::new(&[seed, 0x6e65_7477]);
        let mut uniform = |count: usize, bound: f64| -> Tensor {
            Tensor::new(
                (0..count)
                    .map(|_| ((rng.random() * 2.0 - 1.0) * bound) as f32)
                    .collect(),
            )
        };
        let input_bound = 1.0 / (2.0 * H as f64).sqrt();
        let hidden_bound = 1.0 / (HIDDEN as f64).sqrt();
        Self {
            fv_scale: fv_scale as f32,
            transformer: uniform(ROWS * H, 0.05),
            last_used: vec![0; ROWS],
            shared: factorized.then(|| Tensor::new(vec![0.0; PIECES * H])),
            bias: Tensor::new(vec![0.25; H]),
            hidden1: uniform(HIDDEN * 2 * H, input_bound),
            hidden1_bias: uniform(HIDDEN, input_bound),
            hidden2: uniform(HIDDEN * HIDDEN, hidden_bound),
            hidden2_bias: uniform(HIDDEN, hidden_bound),
            output: uniform(HIDDEN, hidden_bound * 600.0),
            output_bias: uniform(1, hidden_bound),
        }
    }

    /// Every tensor in a fixed order, with its name.
    pub fn tensors(&self) -> Vec<(&'static str, &Tensor)> {
        let mut list = vec![("transformer", &self.transformer)];
        list.extend(self.shared.as_ref().map(|shared| ("shared", shared)));
        list.extend([
            ("bias", &self.bias),
            ("hidden1", &self.hidden1),
            ("hidden1_bias", &self.hidden1_bias),
            ("hidden2", &self.hidden2),
            ("hidden2_bias", &self.hidden2_bias),
            ("output", &self.output),
            ("output_bias", &self.output_bias),
        ]);
        list
    }

    /// As [`Self::tensors`], for loading.
    pub fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        let mut list = vec![&mut self.transformer];
        list.extend(self.shared.as_mut());
        list.extend([
            &mut self.bias,
            &mut self.hidden1,
            &mut self.hidden1_bias,
            &mut self.hidden2,
            &mut self.hidden2_bias,
            &mut self.output,
            &mut self.output_bias,
        ]);
        list
    }

    /// Row `row` in units of 1/127, as the engine will read it.
    fn write_row(&self, row: usize, target: &mut [i16]) {
        let values = &self.transformer.value[row * H..][..H];
        let quantize = |value: f32| (value.clamp(-FT_MAX, FT_MAX) * 127.0).round_ties_even() as i16;
        if let Some(shared) = &self.shared {
            let shared = &shared.value[row / KINGS * H..][..H];
            for ((target, value), shared) in target.iter_mut().zip(values).zip(shared) {
                *target = quantize(value + shared);
            }
        } else {
            for (target, &value) in target.iter_mut().zip(values) {
                *target = quantize(value);
            }
        }
    }

    fn quantize(&self) -> Quantized {
        let scaled = |tensor: &Tensor, scale: f32| -> Vec<f32> {
            tensor
                .value
                .iter()
                .map(|value| (value * scale).round_ties_even())
                .collect()
        };
        let array = |values: Vec<f32>| -> [f32; HIDDEN] { std::array::from_fn(|i| values[i]) };
        let hidden1 = scaled(&self.hidden1, 64.0);
        let hidden2 = scaled(&self.hidden2, 64.0);
        Quantized {
            bias: scaled(&self.bias, 127.0),
            hidden1_columns: (0..2 * H)
                .map(|input| std::array::from_fn(|output| hidden1[output * 2 * H + input]))
                .collect(),
            hidden1,
            hidden1_bias: array(scaled(&self.hidden1_bias, SUM_SCALE)),
            hidden2_columns: std::array::from_fn(|input| {
                std::array::from_fn(|output| hidden2[output * HIDDEN + input])
            }),
            hidden2: std::array::from_fn(|output| {
                std::array::from_fn(|input| hidden2[output * HIDDEN + input])
            }),
            hidden2_bias: array(scaled(&self.hidden2_bias, SUM_SCALE)),
            output: array(scaled(&self.output, self.fv_scale / 127.0)),
            output_bias: self.output_bias.value[0],
        }
    }

    /// The used rows in units of 1/127, in the order of `usage.rows`.
    fn table(&self, usage: &Usage) -> Vec<i16> {
        let mut table = vec![0i16; usage.rows.len() * H];
        table
            .par_chunks_mut(H)
            .zip(&usage.rows)
            .with_min_len(64)
            .for_each(|(target, &row)| self.write_row(row as usize, target));
        table
    }

    /// Predicted centipawns for one sample.
    fn forward(
        &self,
        net: &Quantized,
        usage: &Usage,
        table: &[i16],
        sample: &Sample,
    ) -> (f32, Activations<H>) {
        let mut acts = Activations {
            input: [[0.0; H]; 2],
            open: [[0.0; H]; 2],
            sum1: net.hidden1_bias,
            hidden1: [0.0; HIDDEN],
            sum2: net.hidden2_bias,
            hidden2: [0.0; HIDDEN],
        };
        for side in 0..2 {
            let mut sum = [0i16; H];
            for &row in sample.rows[side].iter().filter(|&&row| row != PAD) {
                let slot = usage.slots[row as usize] as usize;
                for (sum, value) in sum.iter_mut().zip(&table[slot * H..][..H]) {
                    *sum += value;
                }
            }
            let outputs = acts.input[side].iter_mut().zip(&mut acts.open[side]);
            for (((input, open), &sum), bias) in outputs.zip(&sum).zip(&net.bias) {
                let sum = f32::from(sum) + bias;
                *input = sum.clamp(0.0, 127.0);
                *open = f32::from(u8::from(sum > 0.0 && sum < 127.0));
            }
        }
        for (&input, column) in acts
            .input
            .as_flattened()
            .iter()
            .zip(&net.hidden1_columns)
            .filter(|(input, _)| **input != 0.0)
        {
            add_scaled(&mut acts.sum1, column, input);
        }
        acts.hidden1 = activate(&acts.sum1);
        for (&input, column) in acts.hidden1.iter().zip(&net.hidden2_columns) {
            add_scaled(&mut acts.sum2, column, input);
        }
        acts.hidden2 = activate(&acts.sum2);
        let output: f32 = acts
            .hidden2
            .iter()
            .zip(&net.output)
            .map(|(input, weight)| input * weight)
            .sum();
        (output / self.fv_scale + net.output_bias, acts)
    }

    /// Adds one sample's gradients; `slope` is the loss's derivative by the
    /// prediction. Writes the transformer outputs' gradients to `inputs`.
    fn backward(
        &self,
        net: &Quantized,
        acts: &Activations<H>,
        slope: f32,
        gradient: &mut Gradient<H>,
        inputs: &mut [f32],
    ) {
        let open = |sum: f32| sum > 0.0 && sum < SUM_SCALE;
        gradient.output_bias += slope;
        add_scaled(&mut gradient.output, &acts.hidden2, slope);
        let mut back1 = [0.0; HIDDEN];
        for i in 0..HIDDEN {
            if !open(acts.sum2[i]) {
                continue;
            }
            let slope = slope * net.output[i] * (127.0 / self.fv_scale);
            gradient.hidden2_bias[i] += slope;
            add_scaled(&mut gradient.hidden2[i], &acts.hidden1, slope);
            add_scaled(&mut back1, &net.hidden2[i], slope / 64.0);
        }
        inputs.fill(0.0);
        for (i, &slope) in back1.iter().enumerate() {
            if !open(acts.sum1[i]) {
                continue;
            }
            gradient.hidden1_bias[i] += slope;
            let row = i * 2 * H..(i + 1) * 2 * H;
            add_scaled(
                &mut gradient.hidden1[row.clone()],
                acts.input.as_flattened(),
                slope,
            );
            add_scaled(inputs, &net.hidden1[row], slope / 64.0);
        }
        for (input, open) in inputs.iter_mut().zip(acts.open.as_flattened()) {
            *input *= open;
        }
        for side in inputs.as_chunks::<H>().0 {
            add(&mut gradient.bias, side);
        }
    }

    /// Predicted centipawns from the side to move's view.
    pub fn predict(&self, samples: &[Sample]) -> Vec<f32> {
        let usage = Usage::new(samples);
        let table = self.table(&usage);
        let net = self.quantize();
        samples
            .par_iter()
            .with_min_len(CHUNK)
            .map(|sample| self.forward(&net, &usage, &table, sample).0)
            .collect()
    }

    /// Sum of the squared errors of `samples`.
    pub fn evaluate(&self, samples: &[Sample], loss: Loss) -> f64 {
        self.predict(samples)
            .iter()
            .zip(samples)
            .map(|(prediction, sample)| {
                f64::from(sigmoid(prediction / loss.scale) - loss.target(sample)).powi(2)
            })
            .sum()
    }

    /// One Adam step on the batch's mean squared error. Returns the sum of the
    /// squared errors before the step.
    pub fn train(&mut self, samples: &[Sample], loss: Loss, rate: f64, step: u32) -> f64 {
        let usage = Usage::new(samples);
        let (total, gradient, inputs) = self.gradients(&usage, samples, loss);
        let adam = Adam::new(rate, step);
        self.update_transformer(&usage, &inputs, &adam, step);

        let free = f32::INFINITY;
        self.bias.step(&adam, &gradient.bias, free);
        self.hidden1.step(&adam, &gradient.hidden1, HIDDEN_MAX);
        self.hidden1_bias.step(&adam, &gradient.hidden1_bias, free);
        self.hidden2
            .step(&adam, gradient.hidden2.as_flattened(), HIDDEN_MAX);
        self.hidden2_bias.step(&adam, &gradient.hidden2_bias, free);
        let output_max = 127.0 * 127.0 / self.fv_scale;
        self.output.step(&adam, &gradient.output, output_max);
        self.output_bias.step(&adam, &[gradient.output_bias], free);
        total
    }

    /// The summed squared error, the dense layers' gradients, and the gradient
    /// of each sample's transformer outputs.
    fn gradients(
        &self,
        usage: &Usage,
        samples: &[Sample],
        loss: Loss,
    ) -> (f64, Gradient<H>, Vec<f32>) {
        let table = self.table(usage);
        let net = self.quantize();
        let mut inputs = vec![0.0f32; samples.len() * 2 * H];
        let parts: Vec<(f64, Gradient<H>)> = inputs
            .par_chunks_mut(CHUNK * 2 * H)
            .zip(samples.par_chunks(CHUNK))
            .map(|(inputs, chunk)| {
                let mut total = 0.0;
                let mut gradient = Gradient::new();
                for (sample, inputs) in chunk.iter().zip(inputs.chunks_exact_mut(2 * H)) {
                    let (prediction, acts) = self.forward(&net, usage, &table, sample);
                    let p = sigmoid(prediction / loss.scale);
                    let error = p - loss.target(sample);
                    total += f64::from(error).powi(2);
                    let slope = 2.0 * error * p * (1.0 - p) / loss.scale / samples.len() as f32;
                    self.backward(&net, &acts, slope, &mut gradient, inputs);
                }
                (total, gradient)
            })
            .collect();
        let mut total = 0.0;
        let mut gradient = Gradient::new();
        for (part_total, part) in &parts {
            total += part_total;
            gradient.add(part);
        }
        // Activations were kept in units of 1/127.
        for values in [
            &mut gradient.hidden1[..],
            gradient.hidden2.as_flattened_mut(),
            &mut gradient.output,
        ] {
            values.iter_mut().for_each(|value| *value /= 127.0);
        }
        (total, gradient, inputs)
    }

    fn update_transformer(&mut self, usage: &Usage, inputs: &[f32], adam: &Adam, step: u32) {
        let piece_rows = KINGS * H;
        let update = |piece: usize, rows: PieceRows, shared: Option<PieceRows>| {
            let mut sum = [0.0f32; H];
            for king in 0..KINGS {
                let uses = usage.of(piece * KINGS + king);
                let last = &mut rows.last_used[king];
                let idle = step - *last;
                if uses.is_empty() && (*last == 0 || idle > IDLE) {
                    continue;
                }
                let range = king * H..(king + 1) * H;
                let (mean, square) = (
                    &mut rows.mean[range.clone()],
                    &mut rows.square[range.clone()],
                );
                let mut gradient = [0.0f32; H];
                if !uses.is_empty() {
                    if *last != 0 && idle > IDLE + 1 {
                        let missed = f64::from(idle - 1 - IDLE);
                        let (decay1, decay2) =
                            (0.9f64.powf(missed) as f32, 0.999f64.powf(missed) as f32);
                        mean.iter_mut().for_each(|value| *value *= decay1);
                        square.iter_mut().for_each(|value| *value *= decay2);
                    }
                    *last = step;
                    for &at in uses {
                        add(&mut gradient, &inputs[at as usize * H..][..H]);
                    }
                    add(&mut sum, &gradient);
                }
                adam.update(&mut rows.value[range], mean, square, &gradient, FT_MAX);
            }
            if let Some(shared) = shared {
                adam.update(shared.value, shared.mean, shared.square, &sum, FT_MAX);
            }
        };
        let ft = &mut self.transformer;
        let rows = ft
            .value
            .par_chunks_mut(piece_rows)
            .zip(ft.mean.par_chunks_mut(piece_rows))
            .zip(ft.square.par_chunks_mut(piece_rows))
            .zip(self.last_used.par_chunks_mut(KINGS))
            .map(|(((value, mean), square), last_used)| PieceRows {
                value,
                mean,
                square,
                last_used,
            });
        if let Some(shared) = &mut self.shared {
            rows.zip(shared.value.par_chunks_mut(H))
                .zip(shared.mean.par_chunks_mut(H))
                .zip(shared.square.par_chunks_mut(H))
                .enumerate()
                .for_each(|(piece, (((rows, value), mean), square))| {
                    let shared = PieceRows {
                        value,
                        mean,
                        square,
                        last_used: &mut [],
                    };
                    update(piece, rows, Some(shared));
                });
        } else {
            rows.enumerate()
                .for_each(|(piece, rows)| update(piece, rows, None));
        }
    }
}

/// One piece's part of a transformer tensor.
struct PieceRows<'a> {
    value: &'a mut [f32],
    mean: &'a mut [f32],
    square: &'a mut [f32],
    last_used: &'a mut [u32],
}

const _: () = assert!(6 * 127 * SLOTS <= i16::MAX as usize);

#[cfg(test)]
mod tests {
    use super::*;

    const LOSS: Loss = Loss {
        lambda: 0.8,
        scale: 400.0,
    };

    fn samples(count: usize, seed: u64) -> Vec<Sample> {
        let mut rng = Rng::new(&[seed]);
        (0..count)
            .map(|_| Sample {
                rows: std::array::from_fn(|_| {
                    std::array::from_fn(|slot| {
                        if slot < 36 {
                            rng.integers(0, ROWS as u64) as u32
                        } else {
                            PAD
                        }
                    })
                }),
                score: rng.integers(0, 2000) as f32 - 1000.0,
                result: rng.integers(0, 3) as f32 - 1.0,
            })
            .collect()
    }

    #[test]
    fn output_gradient_matches_finite_differences() {
        let samples = samples(300, 1);
        let mut net = Net::<256>::random(24, true, 1);
        let (_, gradient, _) = net.gradients(&Usage::new(&samples), &samples, LOSS);
        let step = 4.0;
        let mut loss_at = |change: f32| {
            net.output_bias.value[0] += change;
            let loss = net.evaluate(&samples, LOSS) / samples.len() as f64;
            net.output_bias.value[0] -= change;
            loss
        };
        let slope = (loss_at(step) - loss_at(-step)) / f64::from(2.0 * step);
        let error = (slope / f64::from(gradient.output_bias) - 1.0).abs();
        assert!(error < 1e-2, "{slope} {}", gradient.output_bias);
    }

    /// The transformer gradient reaches its rows, the shared row gets the sum
    /// over the kings, and the bias the sum over all outputs.
    #[test]
    fn first_step_moves_used_rows_against_their_gradient() {
        let mut samples = samples(2, 2);
        for (i, sample) in samples.iter_mut().enumerate() {
            sample.rows = [[PAD; SLOTS]; 2];
            sample.rows[0][0] = (7 * KINGS + 3 + i) as u32;
        }
        let mut net = Net::<256>::random(24, true, 1);
        let old = net.transformer.value.clone();
        let usage = Usage::new(&samples);
        let (_, gradient, inputs) = net.gradients(&usage, &samples, LOSS);
        net.train(&samples, LOSS, 1e-3, 1);
        let shared = net.shared.as_ref().unwrap();
        let mut moved = 0;
        for i in 0..256 {
            let rows = [0, 1].map(|sample| (7 * KINGS + 3 + sample) * 256 + i);
            let slopes = [0, 1].map(|sample| inputs[sample * 512 + i]);
            for (row, slope) in rows.into_iter().zip(slopes) {
                assert!((net.transformer.mean[row] - 0.1 * slope).abs() <= 1e-9);
                let change = net.transformer.value[row] - old[row];
                assert!(change * slope <= 0.0);
                moved += usize::from(change != 0.0);
            }
            let sum = slopes[0] + slopes[1];
            assert!((shared.mean[7 * 256 + i] - 0.1 * sum).abs() <= 1e-9);
            let both: f32 = inputs.chunks(256).map(|side| side[i]).sum();
            assert!((gradient.bias[i] - both).abs() <= 1e-9);
        }
        assert!(moved > 50, "{moved}");
        assert_eq!(net.last_used.iter().filter(|&&step| step == 1).count(), 2);
    }

    #[test]
    fn training_lowers_the_loss_the_same_way_on_any_thread_count() {
        let samples = samples(600, 3);
        let train = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut net = Net::<256>::random(24, true, 1);
                let losses: Vec<f64> = (1..=8)
                    .map(|step| net.train(&samples, LOSS, 2e-3, step))
                    .collect();
                (losses, net.transformer.value, net.hidden1.value)
            })
        };
        let one = train(1);
        assert!(one.0[7] < 0.8 * one.0[0], "{:?}", one.0);
        assert!(one == train(3));
    }

    /// Leaving an unused row alone gives what updating it every step gives.
    #[test]
    fn idle_rows_catch_up_with_plain_adam() {
        let used = samples(1, 4);
        let mut unused = used.clone();
        unused[0].rows = [[PAD; SLOTS]; 2];
        let row = used[0].rows[0][0] as usize;
        let mut net = Net::<256>::random(24, false, 1);
        net.train(&used, LOSS, 1e-3, 1);
        let range = row * 256..(row + 1) * 256;
        let copy = |tensor: &Tensor| {
            [&tensor.value, &tensor.mean, &tensor.square].map(|v| v[range.clone()].to_vec())
        };
        let [mut p, mut m, mut v] = copy(&net.transformer);
        for step in 2..=190 {
            net.train(&unused, LOSS, 1e-3, step);
            Adam::new(1e-3, step).update(&mut p, &mut m, &mut v, &[0.0; 256], FT_MAX);
        }
        let usage = Usage::new(&used);
        let (_, _, inputs) = net.gradients(&usage, &used, LOSS);
        net.train(&used, LOSS, 1e-3, 191);
        Adam::new(1e-3, 191).update(&mut p, &mut m, &mut v, &inputs[..256], FT_MAX);
        let [value, mean, square] = copy(&net.transformer);
        for i in 0..256 {
            assert!((value[i] - p[i]).abs() < 1e-6);
            assert!((mean[i] - m[i]).abs() <= 1e-5 * m[i].abs() + 1e-12);
            assert!((square[i] - v[i]).abs() <= 1e-4 * v[i] + 1e-20);
        }
    }
}
