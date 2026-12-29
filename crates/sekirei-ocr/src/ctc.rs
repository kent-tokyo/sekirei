//! Reading the network output: greedy text for finding the moves, and the
//! probability of a given text for choosing among the legal ones.

use crate::model::{LogProbs, Model};

/// A character of the greedy reading and the frames it was seen on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Glyph {
    pub ch: char,
    pub start: usize,
    pub end: usize,
}

pub(crate) fn greedy(model: &Model, probs: &LogProbs) -> Vec<Glyph> {
    let mut out: Vec<Glyph> = Vec::new();
    let mut previous = 0;
    for t in 0..probs.frames {
        let row = probs.row(t);
        let best = (0..row.len()).fold(0, |b, c| if row[c] > row[b] { c } else { b });
        if best != 0 {
            if best == previous {
                if let Some(last) = out.last_mut() {
                    last.end = t + 1;
                }
            } else {
                out.push(Glyph {
                    ch: model.charset[best - 1],
                    start: t,
                    end: t + 1,
                });
            }
        }
        previous = best;
    }
    out
}

fn add(a: f32, b: f32) -> f32 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    if lo == f32::NEG_INFINITY {
        hi
    } else {
        hi + (lo - hi).exp().ln_1p()
    }
}

/// `log P(labels | frames[start..end])` under CTC.
pub(crate) fn score(probs: &LogProbs, start: usize, end: usize, labels: &[usize]) -> f32 {
    // Blank-interleaved states: _ a _ b _
    let states = 2 * labels.len() + 1;
    let label = |s: usize| {
        if s.is_multiple_of(2) {
            0
        } else {
            labels[s / 2]
        }
    };
    let mut alpha = vec![f32::NEG_INFINITY; states];
    let mut next = alpha.clone();
    let first = probs.row(start);
    alpha[0] = first[0];
    if states > 1 {
        alpha[1] = first[label(1)];
    }
    for t in start + 1..end {
        let row = probs.row(t);
        for s in 0..states {
            let mut a = alpha[s];
            if s >= 1 {
                a = add(a, alpha[s - 1]);
            }
            // A blank may be skipped between two different characters.
            if s >= 3 && s % 2 == 1 && label(s) != label(s - 2) {
                a = add(a, alpha[s - 2]);
            }
            next[s] = a + row[label(s)];
        }
        std::mem::swap(&mut alpha, &mut next);
    }
    if states > 1 {
        add(alpha[states - 1], alpha[states - 2])
    } else {
        alpha[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probs(rows: &[[f32; 3]]) -> LogProbs {
        LogProbs {
            frames: rows.len(),
            classes: 3,
            data: rows.iter().flatten().map(|p| p.ln()).collect(),
        }
    }

    #[test]
    fn score_sums_every_alignment() {
        // Two frames, one label: "_a", "a_" and "aa".
        let p = probs(&[[0.4, 0.6, 0.0], [0.3, 0.7, 0.0]]);
        let expected: f32 = 0.4 * 0.7 + 0.6 * 0.3 + 0.6 * 0.7;
        assert!((score(&p, 0, 2, &[1]) - expected.ln()).abs() < 1e-5);
    }

    #[test]
    fn a_repeated_label_needs_a_blank() {
        let p = probs(&[[0.1, 0.9, 0.0], [0.1, 0.9, 0.0], [0.1, 0.9, 0.0]]);
        // Only "a_a" reads as two a's.
        assert!((score(&p, 0, 3, &[1, 1]) - (0.9f32 * 0.1 * 0.9).ln()).abs() < 1e-5);
    }
}
