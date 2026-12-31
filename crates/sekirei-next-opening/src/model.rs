//! A small move-ranking model: linear, or with one hidden layer on top.

use crate::features::{Board, Context, Mv, SIZE, group};

const MAGIC: &[u8; 8] = b"SNOPOL01";

/// Weights of a ranking model.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    /// Feature groups it reads.
    pub groups: u8,
    /// One weight per feature.
    pub linear: Vec<f32>,
    /// Hidden units; empty tables below when 0.
    pub hidden: usize,
    /// `hidden` weights per feature.
    pub embed: Vec<f32>,
    /// One weight per hidden unit.
    pub out: Vec<f32>,
}

/// FNV-1a.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

impl Model {
    /// A model that scores every move 0. The hidden layer starts from small
    /// pseudo-random weights, because equal units would stay equal.
    pub fn new(groups: u8, hidden: usize, seed: u64) -> Self {
        let mut state = seed | 1;
        let mut noise = |scale: f32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        };
        Self {
            groups: groups & group::ALL,
            linear: vec![0.0; SIZE],
            hidden,
            embed: (0..SIZE * hidden).map(|_| noise(0.05)).collect(),
            out: (0..hidden).map(|_| noise(0.3)).collect(),
        }
    }

    /// Inputs of the hidden units for one move.
    pub(crate) fn units(&self, features: &[u32], units: &mut Vec<f32>) {
        units.clear();
        units.resize(self.hidden, 0.0);
        for &f in features {
            let row = f as usize * self.hidden;
            for (unit, weight) in units.iter_mut().zip(&self.embed[row..row + self.hidden]) {
                *unit += weight;
            }
        }
    }

    /// Score of a move from its features and hidden inputs.
    pub(crate) fn output(&self, features: &[u32], units: &[f32]) -> f32 {
        let linear: f32 = features.iter().map(|&f| self.linear[f as usize]).sum();
        let hidden: f32 = units
            .iter()
            .zip(&self.out)
            .map(|(u, w)| u.max(0.0) * w)
            .sum();
        linear + hidden
    }

    /// Score of each move, higher first to be read.
    pub fn scores(&self, board: &Board, moves: &[Mv]) -> Vec<f32> {
        let context = Context::new(board, self.groups);
        let mut features = Vec::with_capacity(64);
        let mut units = Vec::with_capacity(self.hidden);
        moves
            .iter()
            .enumerate()
            .map(|(place, &mv)| {
                features.clear();
                context.extract(mv, place, &mut features);
                self.units(&features, &mut units);
                self.output(&features, &units)
            })
            .collect()
    }

    /// The model as bytes: magic, feature count, groups, hidden units,
    /// weights (little-endian `f32`) and a checksum.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        for n in [SIZE as u32, u32::from(self.groups), self.hidden as u32] {
            bytes.extend(n.to_le_bytes());
        }
        for w in self.linear.iter().chain(&self.embed).chain(&self.out) {
            bytes.extend(w.to_le_bytes());
        }
        let sum = checksum(&bytes);
        bytes.extend(sum.to_le_bytes());
        bytes
    }

    /// Read what [`Self::to_bytes`] wrote. Anything else is an error: another
    /// version, a damaged file, or a weight that is not finite.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let (body, sum) = bytes.split_last_chunk::<8>().ok_or("too short")?;
        let rest = body.strip_prefix(MAGIC).ok_or("not this kind of model")?;
        if checksum(body) != u64::from_le_bytes(*sum) {
            return Err("damaged");
        }
        let (head, weights) = rest.split_at_checked(12).ok_or("too short")?;
        let number =
            |i: usize| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
        let hidden = number(8) as usize;
        if number(0) as usize != SIZE || number(4) > u32::from(group::ALL) || hidden > 256 {
            return Err("made for other features");
        }
        let (weights, []) = weights.as_chunks::<4>() else {
            return Err("wrong size");
        };
        let mut weights: Vec<f32> = weights.iter().map(|w| f32::from_le_bytes(*w)).collect();
        if weights.len() != SIZE * (1 + hidden) + hidden {
            return Err("wrong size");
        }
        if !weights.iter().all(|w| w.is_finite()) {
            return Err("a weight is not finite");
        }
        let out = weights.split_off(SIZE * (1 + hidden));
        let embed = weights.split_off(SIZE);
        Ok(Self {
            groups: number(4) as u8,
            linear: weights,
            hidden,
            embed,
            out,
        })
    }
}
