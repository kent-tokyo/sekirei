//! Reader and quantized inference for the widely used `HalfKP(Friend)
//! 256x2-32-32` shogi NNUE file format (`nn.bin`).
//!
//! This is an independent Pure Rust implementation written from the public
//! description of the format: little-endian integer parameters, a 125,388
//! feature `HalfKP` input (own-king square x 1,548 piece-square/hand
//! features), a 256-unit feature transformer per perspective, and two 32-unit
//! hidden layers. No third-party source code is included. Evaluation files
//! are *not* distributed with Sekirei; users supply them through `EvalFile`
//! and must follow each file's own license.
//!
//! # File layout
//!
//! ```text
//! u32 version (0x7AF32F16) | u32 file hash | u32 n | n bytes architecture
//! u32 transformer hash | i16 bias[256] | i16 weight[125388][256]
//! u32 network hash
//! i32 bias[32] | i8 weight[32][512]      (512 -> 32, ClippedReLU)
//! i32 bias[32] | i8 weight[32][32]       (32 -> 32, ClippedReLU)
//! i32 bias[1]  | i8 weight[1][32]        (32 -> 1)
//! ```
//!
//! # Arithmetic
//!
//! Accumulators are `i16` with wrapping addition, so every incremental update
//! is exactly invertible. Transformer outputs are clamped to `0..=127`,
//! hidden outputs are `clamp(sum >> 6, 0, 127)`, and the final `i32` output
//! is divided (truncating) by `FV_SCALE` to obtain the static score from the
//! side to move's perspective.

use crate::color::Color;
use crate::piece::{Piece, PieceKind};
use crate::square::Square;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

// ---- Dimensions ----

/// Version word at the start of every supported file.
pub const FILE_VERSION: u32 = 0x7AF3_2F16;
/// Piece-square and hand features per own-king square.
pub const PIECE_FEATURES: usize = 1_548;
/// Total `HalfKP` input features (81 king squares x 1,548).
pub const INPUT_FEATURES: usize = 81 * PIECE_FEATURES;
/// Feature-transformer outputs per perspective.
///
/// The experimental `halfkp_l1_512` build reads `HalfKP 512x2-32-32` files
/// instead; the structural hashes below follow the width, so each build
/// rejects the other width's files.
#[cfg(not(feature = "halfkp_l1_512"))]
pub const HALF_DIMS: usize = 256;
/// Feature-transformer outputs per perspective (`halfkp_l1_512` build).
#[cfg(feature = "halfkp_l1_512")]
pub const HALF_DIMS: usize = 512;
/// Hidden layer width.
pub const HIDDEN: usize = 32;
/// Default divisor applied to the final network output: 24, the scale of
/// every HalfKP network Sekirei distributes (YaneuraOu-style networks often
/// use 16 and must set it).
pub const DEFAULT_FV_SCALE: i32 = 24;
/// Static scores are clamped to this magnitude so that no network output can
/// be confused with a mate score.
pub const MAX_EVAL: i32 = 30_000;
/// Largest accepted architecture descriptor.
const MAX_ARCHITECTURE_BYTES: usize = 4_096;
/// Largest complete HalfKP file accepted by this parser.
pub const MAX_FILE_BYTES: usize = file_len(MAX_ARCHITECTURE_BYTES);
/// Right shift applied to hidden-layer sums before clipping.
const WEIGHT_SCALE_BITS: u32 = 6;
/// Largest accepted magnitude of a dense-layer bias. A layer sums at most
/// `2 * HALF_DIMS` products of an `i8` weight and an input in `0..=127`, so
/// within this bound no sum overflows `i32` (`formal/lean/Sekirei/Nnue.lean`).
pub const MAX_BIAS: i32 = i32::MAX - 128 * 127 * 2 * HALF_DIMS as i32;

// ---- Structural hashes ----
//
// Each file records hashes derived from its layer structure. They are
// recomputed here so a file with a different architecture is rejected
// before any parameter is interpreted.

/// Hash of the feature-transformer section.
pub const TRANSFORMER_HASH: u32 = (0x5D69_D5B9u32 ^ 1) ^ (2 * HALF_DIMS as u32);
/// Hash of the dense-network section.
pub const NETWORK_HASH: u32 = {
    let input_slice = 0xEC42_E90Du32 ^ (2 * HALF_DIMS as u32);
    let hidden1_affine =
        0xCC03_DAE4u32.wrapping_add(HIDDEN as u32) ^ (input_slice >> 1) ^ (input_slice << 31);
    let hidden1 = 0x538D_24C7u32.wrapping_add(hidden1_affine);
    let hidden2_affine =
        0xCC03_DAE4u32.wrapping_add(HIDDEN as u32) ^ (hidden1 >> 1) ^ (hidden1 << 31);
    let hidden2 = 0x538D_24C7u32.wrapping_add(hidden2_affine);
    0xCC03_DAE4u32.wrapping_add(1) ^ (hidden2 >> 1) ^ (hidden2 << 31)
};
/// Hash stored in the file header.
pub const FILE_HASH: u32 = TRANSFORMER_HASH ^ NETWORK_HASH;

// ---- Feature indexing ----

/// First hand feature for (`friend`, `enemy`) holders, by hand kind order
/// Fu, Kyou, Kei, Gin, Kin, Kaku, Hisha.
const HAND_BASE: [(u16, u16); 7] = [
    (1, 20),
    (39, 44),
    (49, 54),
    (59, 64),
    (69, 74),
    (79, 82),
    (85, 88),
];
/// First board feature after the hand block.
const BOARD_BASE: u16 = 90;

/// Board feature group for each [`PieceKind`] (all gold movers share one).
/// `u8::MAX` marks the king, which is never an input feature.
const BOARD_GROUP: [u8; PieceKind::COUNT] = [
    0,       // Fu
    1,       // Kyou
    2,       // Kei
    3,       // Gin
    4,       // Kin
    5,       // Kaku
    7,       // Hisha
    u8::MAX, // Ou
    4,       // Tokin
    4,       // Narikyo
    4,       // Narikei
    4,       // Narigin
    6,       // Uma
    8,       // Ryu
];

/// Square index used by the file format: `(file - 1) * 9 + (rank - 1)`,
/// seen from `perspective` (White's view is rotated by 180 degrees).
#[inline(always)]
fn format_square(sq: Square, perspective: Color) -> usize {
    let black_view = (8 - sq.file_0() as usize) * 9 + sq.rank_0() as usize;
    match perspective {
        Color::Black => black_view,
        Color::White => 80 - black_view,
    }
}

/// Feature index of a non-king piece on the board, or `None` for a king.
#[inline(always)]
pub fn board_feature(
    king: Square,
    sq: Square,
    kind: PieceKind,
    color: Color,
    perspective: Color,
) -> Option<usize> {
    let group = BOARD_GROUP[kind.index()];
    if group == u8::MAX {
        return None;
    }
    let enemy = usize::from(color != perspective);
    let bona =
        BOARD_BASE as usize + (group as usize * 2 + enemy) * 81 + format_square(sq, perspective);
    Some(format_square(king, perspective) * PIECE_FEATURES + bona)
}

/// Feature index for the `count`-th (1-based) hand piece of `kind` owned by
/// `color`. Returns `None` for kinds that cannot be held or for `count == 0`.
#[inline(always)]
pub fn hand_feature(
    king: Square,
    kind: PieceKind,
    count: u8,
    color: Color,
    perspective: Color,
) -> Option<usize> {
    if count == 0 || !kind.is_hand_piece() {
        return None;
    }
    let (friend, enemy) = HAND_BASE[kind.index()];
    let base = if color == perspective { friend } else { enemy };
    // Extra pieces share the last slot, as in `nnue::hand_feature_index`.
    let bona = base as usize + count.min(crate::nnue::HAND_MAX[kind.index()]) as usize - 1;
    Some(format_square(king, perspective) * PIECE_FEATURES + bona)
}

// ---- Network ----

/// Parameters of one `HalfKP 256x2-32-32` network.
#[derive(Clone, PartialEq, Eq)]
pub struct HalfKpNetwork {
    /// Architecture descriptor copied from the file header.
    pub architecture: String,
    ft_bias: Box<[i16; HALF_DIMS]>,
    ft_weights: Box<[i16]>,
    l1_bias: [i32; HIDDEN],
    l1_weights: Box<[i8]>,
    /// `l1_weights` regrouped by input pair for evaluation.
    l1_pairs: Box<[PairColumn; HALF_DIMS]>,
    l2_bias: [i32; HIDDEN],
    l2_weights: Box<[i8]>,
    /// `l2_weights` regrouped by input pair.
    l2_pairs: Box<[PairColumn; HIDDEN / 2]>,
    /// `l1_weights` as rows of 8-bit weights, for the dense evaluation.
    l1_rows: Box<[[i8; 2 * HALF_DIMS]; HIDDEN]>,
    /// `l2_weights` as rows.
    l2_rows: Box<[[i8; HIDDEN]; HIDDEN]>,
    out_bias: i32,
    out_weights: [i8; HIDDEN],
}

impl std::fmt::Debug for HalfKpNetwork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HalfKpNetwork")
            .field("architecture", &self.architecture)
            .finish_non_exhaustive()
    }
}

/// Exact byte length of a file with an `architecture_len`-byte descriptor.
pub const fn file_len(architecture_len: usize) -> usize {
    12 + architecture_len
        + 4
        + HALF_DIMS * 2
        + INPUT_FEATURES * HALF_DIMS * 2
        + 4
        + HIDDEN * 4
        + HIDDEN * 2 * HALF_DIMS
        + HIDDEN * 4
        + HIDDEN * HIDDEN
        + 4
        + HIDDEN
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| invalid("truncated HalfKP file"))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn i32s<const N: usize>(&mut self) -> io::Result<[i32; N]> {
        let raw = self.take(N * 4)?;
        let mut out = [0i32; N];
        let (chunks, remainder) = raw.as_chunks::<4>();
        debug_assert!(remainder.is_empty());
        for (value, chunk) in out.iter_mut().zip(chunks) {
            *value = i32::from_le_bytes(*chunk);
        }
        Ok(out)
    }

    fn i16s(&mut self, n: usize) -> io::Result<Vec<i16>> {
        let raw = self.take(n * 2)?;
        let (chunks, remainder) = raw.as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        Ok(chunks
            .iter()
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
            .collect())
    }

    fn i8s(&mut self, n: usize) -> io::Result<Vec<i8>> {
        Ok(self.take(n)?.iter().map(|&b| b as i8).collect())
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.to_owned())
}

fn expect_hash(found: u32, expected: u32, section: &str) -> io::Result<()> {
    if found == expected {
        Ok(())
    } else {
        Err(invalid(&format!(
            "unsupported HalfKP {section} hash {found:#010x} (expected {expected:#010x} for HalfKP {HALF_DIMS}x2-32-32)"
        )))
    }
}

impl HalfKpNetwork {
    /// Parse a complete `nn.bin` image, rejecting any other architecture,
    /// truncated data, or trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut r = Reader { bytes, pos: 0 };
        let version = r.u32()?;
        if version != FILE_VERSION {
            return Err(invalid(&format!(
                "not a HalfKP NNUE file (version {version:#010x})"
            )));
        }
        expect_hash(r.u32()?, FILE_HASH, "file")?;
        let architecture_len = r.u32()? as usize;
        if architecture_len > MAX_ARCHITECTURE_BYTES {
            return Err(invalid("HalfKP architecture descriptor is too long"));
        }
        if bytes.len() != file_len(architecture_len) {
            return Err(invalid(&format!(
                "HalfKP file has {} bytes; expected {}",
                bytes.len(),
                file_len(architecture_len)
            )));
        }
        let architecture = String::from_utf8(r.take(architecture_len)?.to_vec())
            .map_err(|_| invalid("HalfKP architecture descriptor is not UTF-8"))?;

        expect_hash(r.u32()?, TRANSFORMER_HASH, "feature-transformer")?;
        let ft_bias: [i16; HALF_DIMS] = r.i16s(HALF_DIMS)?.try_into().unwrap();
        let ft_weights = r.i16s(INPUT_FEATURES * HALF_DIMS)?.into_boxed_slice();

        expect_hash(r.u32()?, NETWORK_HASH, "network")?;
        let l1_bias = r.i32s::<HIDDEN>()?;
        let l1_weights = r.i8s(HIDDEN * 2 * HALF_DIMS)?.into_boxed_slice();
        let l2_bias = r.i32s::<HIDDEN>()?;
        let l2_weights = r.i8s(HIDDEN * HIDDEN)?.into_boxed_slice();
        let [out_bias] = r.i32s::<1>()?;
        let out_weights: [i8; HIDDEN] = r.i8s(HIDDEN)?.try_into().unwrap();
        debug_assert_eq!(r.pos, bytes.len());
        if l1_bias
            .iter()
            .chain(&l2_bias)
            .chain([&out_bias])
            .any(|bias| bias.unsigned_abs() > MAX_BIAS as u32)
        {
            return Err(invalid("HalfKP bias could overflow the i32 layer sum"));
        }

        Ok(Self {
            architecture,
            ft_bias: Box::new(ft_bias),
            ft_weights,
            l1_bias,
            l1_pairs: pair_columns(&l1_weights),
            l1_rows: weight_rows(&l1_weights),
            l1_weights,
            l2_bias,
            l2_pairs: pair_columns(&l2_weights),
            l2_rows: weight_rows(&l2_weights),
            l2_weights,
            out_bias,
            out_weights,
        })
    }

    /// Serialize to the `nn.bin` layout accepted by [`Self::from_bytes`].
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(file_len(self.architecture.len()));
        out.extend_from_slice(&FILE_VERSION.to_le_bytes());
        out.extend_from_slice(&FILE_HASH.to_le_bytes());
        out.extend_from_slice(&(self.architecture.len() as u32).to_le_bytes());
        out.extend_from_slice(self.architecture.as_bytes());
        out.extend_from_slice(&TRANSFORMER_HASH.to_le_bytes());
        for v in self.ft_bias.iter().chain(self.ft_weights.iter()) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&NETWORK_HASH.to_le_bytes());
        for (bias, weights) in [
            (&self.l1_bias[..], &self.l1_weights[..]),
            (&self.l2_bias[..], &self.l2_weights[..]),
            (std::slice::from_ref(&self.out_bias), &self.out_weights[..]),
        ] {
            for b in bias {
                out.extend_from_slice(&b.to_le_bytes());
            }
            out.extend(weights.iter().map(|&w| w as u8));
        }
        out
    }

    /// Deterministic pseudo-random network for tests and interoperability
    /// fixtures. It carries no playing strength; its value is that anyone can
    /// regenerate the exact same file from `seed` without redistributing a
    /// third-party evaluation file.
    pub fn random(seed: u64) -> Self {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        let mut ranged = |lo: i32, hi: i32| lo + (next() % (hi - lo + 1) as u32) as i32;
        let ft_bias: [i16; HALF_DIMS] = std::array::from_fn(|_| ranged(-64, 192) as i16);
        let ft_weights = (0..INPUT_FEATURES * HALF_DIMS)
            .map(|_| ranged(-24, 24) as i16)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let l1_bias = std::array::from_fn(|_| ranged(-4_096, 4_096));
        let l1_weights = (0..HIDDEN * 2 * HALF_DIMS)
            .map(|_| ranged(-12, 12) as i8)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let l2_bias = std::array::from_fn(|_| ranged(-2_048, 4_096));
        let l2_weights = (0..HIDDEN * HIDDEN)
            .map(|_| ranged(-64, 64) as i8)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let out_bias = ranged(-2_000, 2_000);
        let out_weights = std::array::from_fn(|_| ranged(-127, 127) as i8);
        Self {
            architecture: format!(
                "Features=HalfKP(Friend)[{INPUT_FEATURES}->{HALF_DIMS}x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-{l1_in}](InputSlice[{l1_in}(0:{l1_in})])))))",
                l1_in = 2 * HALF_DIMS
            ),
            ft_bias: Box::new(ft_bias),
            ft_weights,
            l1_bias,
            l1_pairs: pair_columns(&l1_weights),
            l1_rows: weight_rows(&l1_weights),
            l1_weights,
            l2_bias,
            l2_pairs: pair_columns(&l2_weights),
            l2_rows: weight_rows(&l2_weights),
            l2_weights,
            out_bias,
            out_weights,
        }
    }

    #[inline(always)]
    fn column(&self, feature: usize) -> &[i16] {
        &self.ft_weights[feature * HALF_DIMS..(feature + 1) * HALF_DIMS]
    }

    /// Raw integer network output for already-transformed accumulators.
    /// `us` is the side to move's accumulator.
    pub fn forward(&self, us: &[i16; HALF_DIMS], them: &[i16; HALF_DIMS]) -> i32 {
        // Both forms give the same integer. The dense rows compile to 8-bit
        // dot-product instructions on AArch64 (the dense loops are cheaper
        // there than the sparse pairs); elsewhere the pair form, whose
        // 16-bit multiply-adds and skipped zero inputs are cheaper.
        if cfg!(target_arch = "aarch64") {
            self.forward_dense(us, them)
        } else {
            self.forward_pairs(us, them)
        }
    }

    /// [`Self::forward`] by dense rows of 8-bit weights and inputs.
    #[inline(always)]
    pub fn forward_dense(&self, us: &[i16; HALF_DIMS], them: &[i16; HALF_DIMS]) -> i32 {
        let mut input = [0i8; 2 * HALF_DIMS];
        for i in 0..HALF_DIMS {
            input[i] = us[i].clamp(0, 127) as i8;
            input[HALF_DIMS + i] = them[i].clamp(0, 127) as i8;
        }
        let hidden1 = affine_dense(&self.l1_bias, &self.l1_rows, &input);
        let hidden2 = affine_dense(&self.l2_bias, &self.l2_rows, &hidden1);
        let mut sum = self.out_bias;
        for (&w, &x) in self.out_weights.iter().zip(&hidden2) {
            sum += i32::from(w) * i32::from(x);
        }
        sum
    }

    /// [`Self::forward`] by input pairs, skipping zero pairs in the first layer.
    #[inline(always)]
    pub fn forward_pairs(&self, us: &[i16; HALF_DIMS], them: &[i16; HALF_DIMS]) -> i32 {
        // Transformer output, grouped as input pairs: us[0..256] then them.
        let mut input = [[0u8; 2]; HALF_DIMS];
        for p in 0..HALF_DIMS / 2 {
            input[p] = [
                us[2 * p].clamp(0, 127) as u8,
                us[2 * p + 1].clamp(0, 127) as u8,
            ];
            input[HALF_DIMS / 2 + p] = [
                them[2 * p].clamp(0, 127) as u8,
                them[2 * p + 1].clamp(0, 127) as u8,
            ];
        }
        let hidden1 = affine_clipped_sparse(&self.l1_bias, &self.l1_pairs, &input);
        let hidden2 = affine_clipped(&self.l2_bias, &self.l2_pairs, &hidden1);
        dot(self.out_bias, &self.out_weights, hidden2.as_flattened())
    }
}

#[inline(always)]
fn dot(bias: i32, weights: &[i8], input: &[u8]) -> i32 {
    let mut sum = bias;
    for (&w, &x) in weights.iter().zip(input) {
        sum += i32::from(w) * i32::from(x);
    }
    sum
}

/// Row-major `[output][input]` weights as fixed rows.
fn weight_rows<const IN: usize>(weights: &[i8]) -> Box<[[i8; IN]; HIDDEN]> {
    debug_assert_eq!(weights.len(), HIDDEN * IN);
    let (rows, remainder) = weights.as_chunks::<IN>();
    debug_assert!(remainder.is_empty());
    rows.to_vec().into_boxed_slice().try_into().unwrap()
}

/// Dense layer followed by `ClippedReLU`, over 8-bit inputs (0..=127).
///
/// Four outputs share each pass over the input, each a plain sum of 8-bit
/// products: the loop shape that vectorizes to dot-product instructions
/// (four independent accumulators per pass). The sums are exact integers,
/// so the result equals the pair form.
#[inline(always)]
fn affine_dense<const IN: usize>(
    bias: &[i32; HIDDEN],
    rows: &[[i8; IN]; HIDDEN],
    input: &[i8; IN],
) -> [i8; HIDDEN] {
    let mut out = [0i8; HIDDEN];
    for g in 0..HIDDEN / 4 {
        let (r0, r1, r2, r3) = (
            &rows[4 * g],
            &rows[4 * g + 1],
            &rows[4 * g + 2],
            &rows[4 * g + 3],
        );
        let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
        for i in 0..IN {
            let x = i32::from(input[i]);
            a0 += i32::from(r0[i]) * x;
            a1 += i32::from(r1[i]) * x;
            a2 += i32::from(r2[i]) * x;
            a3 += i32::from(r3[i]) * x;
        }
        for (k, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            out[4 * g + k] = ((bias[4 * g + k] + a) >> WEIGHT_SCALE_BITS).clamp(0, 127) as i8;
        }
    }
    out
}

/// Weights of one input pair for all outputs, interleaved as
/// `[w(o, 2p), w(o, 2p + 1)]` for `o` in `0..HIDDEN`.
type PairColumn = [i16; 2 * HIDDEN];

/// Regroup row-major `[output][input]` weights by input pair.
fn pair_columns<const PAIRS: usize>(weights: &[i8]) -> Box<[PairColumn; PAIRS]> {
    let inputs = 2 * PAIRS;
    debug_assert_eq!(weights.len(), HIDDEN * inputs);
    let mut out = vec![[0i16; 2 * HIDDEN]; PAIRS];
    for (p, column) in out.iter_mut().enumerate() {
        for o in 0..HIDDEN {
            column[2 * o] = i16::from(weights[o * inputs + 2 * p]);
            column[2 * o + 1] = i16::from(weights[o * inputs + 2 * p + 1]);
        }
    }
    out.into_boxed_slice().try_into().unwrap()
}

/// `affine_clipped` for a mostly-zero input (the clipped feature transformer
/// output): input pairs that are both zero add nothing, so only the nonzero
/// pairs are gathered and accumulated (Stockfish's `find_nnz` idea). The sum
/// is the same integer sum, so the output is identical.
#[inline(always)]
fn affine_clipped_sparse<const PAIRS: usize>(
    bias: &[i32; HIDDEN],
    columns: &[PairColumn; PAIRS],
    input: &[[u8; 2]; PAIRS],
) -> [[u8; 2]; HIDDEN / 2] {
    const LANES: usize = 4;
    let mut nonzero = [0u16; PAIRS];
    let mut count = 0;
    for (p, pair) in input.iter().enumerate() {
        nonzero[count] = p as u16;
        count += usize::from(pair[0] | pair[1] != 0);
    }
    let nonzero = &nonzero[..count];
    let mut partial = [[0i32; HIDDEN]; LANES];
    let (groups, remainder) = nonzero.as_chunks::<LANES>();
    for group in groups {
        for (sums, &p) in partial.iter_mut().zip(group) {
            let p = usize::from(p);
            let x0 = i32::from(input[p][0]);
            let x1 = i32::from(input[p][1]);
            let w = &columns[p];
            for o in 0..HIDDEN {
                sums[o] += i32::from(w[2 * o]) * x0 + i32::from(w[2 * o + 1]) * x1;
            }
        }
    }
    for (sums, &p) in partial.iter_mut().zip(remainder) {
        let p = usize::from(p);
        let x0 = i32::from(input[p][0]);
        let x1 = i32::from(input[p][1]);
        let w = &columns[p];
        for o in 0..HIDDEN {
            sums[o] += i32::from(w[2 * o]) * x0 + i32::from(w[2 * o + 1]) * x1;
        }
    }
    let mut out = [[0u8; 2]; HIDDEN / 2];
    for o in 0..HIDDEN {
        let sum = bias[o] + partial[0][o] + partial[1][o] + partial[2][o] + partial[3][o];
        out[o / 2][o % 2] = (sum >> WEIGHT_SCALE_BITS).clamp(0, 127) as u8;
    }
    out
}

/// Dense layer followed by `ClippedReLU`, written for safe autovectorization.
///
/// Each step multiplies one input pair by its interleaved weight column and
/// adds the two products per output (the shape of a 16-bit pairwise
/// multiply-add instruction). Four independent partial sums hide instruction
/// latency. Integer addition is order independent, so the result is exactly
/// the row-wise definition `bias + sum(w * x)`.
#[inline(always)]
fn affine_clipped<const PAIRS: usize>(
    bias: &[i32; HIDDEN],
    columns: &[PairColumn; PAIRS],
    input: &[[u8; 2]; PAIRS],
) -> [[u8; 2]; HIDDEN / 2] {
    const LANES: usize = 4;
    debug_assert_eq!(PAIRS % LANES, 0);
    let mut partial = [[0i32; HIDDEN]; LANES];
    for group in 0..PAIRS / LANES {
        for (lane, sums) in partial.iter_mut().enumerate() {
            let p = group * LANES + lane;
            let x0 = i32::from(input[p][0]);
            let x1 = i32::from(input[p][1]);
            let w = &columns[p];
            for o in 0..HIDDEN {
                sums[o] += i32::from(w[2 * o]) * x0 + i32::from(w[2 * o + 1]) * x1;
            }
        }
    }
    let mut out = [[0u8; 2]; HIDDEN / 2];
    for o in 0..HIDDEN {
        let sum = bias[o] + partial[0][o] + partial[1][o] + partial[2][o] + partial[3][o];
        out[o / 2][o % 2] = (sum >> WEIGHT_SCALE_BITS).clamp(0, 127) as u8;
    }
    out
}

// ---- Process-wide state ----

static NETWORK: OnceLock<HalfKpNetwork> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static FV_SCALE: AtomicI32 = AtomicI32::new(DEFAULT_FV_SCALE);

/// True when `path` starts with the HalfKP file version word.
pub fn is_halfkp_file(path: &Path) -> io::Result<bool> {
    use std::io::Read;
    let mut head = [0u8; 4];
    let mut file = fs::File::open(path)?;
    match file.read_exact(&mut head) {
        Ok(()) => Ok(u32::from_le_bytes(head) == FILE_VERSION),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

/// True when an in-memory image starts with the supported HalfKP version.
pub fn is_halfkp_bytes(bytes: &[u8]) -> bool {
    bytes
        .get(..4)
        .is_some_and(|head| u32::from_le_bytes(head.try_into().unwrap()) == FILE_VERSION)
}

/// Read and validate a network file without activating it.
pub fn read_network(path: &Path) -> io::Result<HalfKpNetwork> {
    HalfKpNetwork::from_bytes(&fs::read(path)?)
}

/// Load a network file and make it the process-wide evaluator.
pub fn load_network(path: &Path) -> io::Result<()> {
    install_network(read_network(path)?)
}

/// Make an in-memory network the process-wide evaluator. Like SEKIRW01
/// weights, this can succeed only once per process.
pub fn install_network(network: HalfKpNetwork) -> io::Result<()> {
    if crate::nnue::weights_active() {
        return Err(io::Error::new(
            ErrorKind::AlreadyExists,
            "SEKIRW01 NNUE weights are already loaded for this process",
        ));
    }
    NETWORK.set(network).map_err(|_| {
        io::Error::new(
            ErrorKind::AlreadyExists,
            "a HalfKP network is already loaded for this process",
        )
    })?;
    ACTIVE.store(true, Ordering::Release);
    Ok(())
}

/// Toggle the process-wide HalfKP flag for an installed network.
///
/// Used only by [`crate::nnue::suspend_loaded_evaluator`]; it never installs
/// or removes the network itself.
#[cfg(feature = "evaluator_suspend")]
#[doc(hidden)]
pub fn set_active_flag(active: bool) {
    ACTIVE.store(active && NETWORK.get().is_some(), Ordering::Release);
}

/// The active process-wide network, if one has been loaded.
#[inline(always)]
pub fn active_network() -> Option<&'static HalfKpNetwork> {
    if ACTIVE.load(Ordering::Relaxed) {
        NETWORK.get()
    } else {
        None
    }
}

/// True once a HalfKP network has been loaded.
#[inline(always)]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Divisor applied to the raw output (USI option `FV_SCALE`).
#[inline(always)]
pub fn fv_scale() -> i32 {
    FV_SCALE.load(Ordering::Relaxed)
}

/// Set the output divisor. Valid range is `1..=128`.
pub fn set_fv_scale(scale: i32) -> Result<(), &'static str> {
    if !(1..=128).contains(&scale) {
        return Err("FV_SCALE must be in 1..=128");
    }
    FV_SCALE.store(scale, Ordering::Relaxed);
    Ok(())
}

// ---- Accumulator ----

/// Occupied squares as bit sets, by `[color][kind]`.
pub type Planes = [[u128; PieceKind::COUNT]; 2];

fn planes_of(mailbox: &[Option<Piece>; 81]) -> Planes {
    let mut planes = [[0; PieceKind::COUNT]; 2];
    for (i, cell) in mailbox.iter().enumerate() {
        if let Some(piece) = cell {
            planes[piece.color.index()][piece.kind.index()] |= 1 << i;
        }
    }
    planes
}

/// Per-perspective feature-transformer sums, updated incrementally.
///
/// A king move changes every feature of its own perspective, so that
/// perspective is only marked dirty during the move and rebuilt afterwards by
/// the board (see `Board::finish_halfkp_update`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HalfKpAcc {
    /// Accumulator values indexed by perspective (`Color::index`).
    pub values: [[i16; HALF_DIMS]; 2],
    /// Own king square per perspective.
    pub king: [Square; 2],
    /// Perspectives that must be rebuilt before evaluation.
    pub dirty: [bool; 2],
}

impl Default for HalfKpAcc {
    fn default() -> Self {
        Self::new()
    }
}

const PERSPECTIVES: [Color; 2] = [Color::Black, Color::White];

/// One feature a move switches on or off. Kings are never features.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub enum HalfKpFeature {
    /// A piece standing on a square.
    Board(Square, PieceKind, Color),
    /// The `count`-th piece of a kind in `color`'s hand.
    Hand(PieceKind, u8, Color),
}

impl HalfKpFeature {
    #[inline(always)]
    fn column(self, net: &HalfKpNetwork, king: Square, perspective: Color) -> &[i16] {
        let feature = match self {
            Self::Board(sq, kind, color) => board_feature(king, sq, kind, color, perspective),
            Self::Hand(kind, count, color) => hand_feature(king, kind, count, color, perspective),
        };
        net.column(feature.expect("move delta names a feature"))
    }
}

/// Accumulator change of one move that leaves both kings in place.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub enum HalfKpDelta {
    /// Quiet move or drop: one feature off, one on.
    One {
        sub: HalfKpFeature,
        add: HalfKpFeature,
    },
    /// Capture: two features off, two on.
    Two {
        sub: [HalfKpFeature; 2],
        add: [HalfKpFeature; 2],
    },
}

impl HalfKpAcc {
    /// Overwrite `self` with `parent` plus `delta`, in one traversal per
    /// perspective. `parent` must be clean.
    #[inline]
    #[doc(hidden)]
    pub fn set_from(&mut self, net: &HalfKpNetwork, parent: &Self, delta: &HalfKpDelta) {
        debug_assert!(!parent.needs_refresh(), "HalfKP delta from a dirty parent");
        for p in PERSPECTIVES {
            let pi = p.index();
            let king = parent.king[pi];
            let column = |f: HalfKpFeature| f.column(net, king, p);
            let out = self.values[pi].iter_mut().zip(&parent.values[pi]);
            match *delta {
                HalfKpDelta::One { sub, add } => {
                    for ((o, &a), (&s, &n)) in out.zip(column(sub).iter().zip(column(add))) {
                        *o = a.wrapping_sub(s).wrapping_add(n);
                    }
                }
                HalfKpDelta::Two { sub, add } => {
                    let subs = column(sub[0]).iter().zip(column(sub[1]));
                    let adds = column(add[0]).iter().zip(column(add[1]));
                    for ((o, &a), ((&s0, &s1), (&n0, &n1))) in out.zip(subs.zip(adds)) {
                        *o = a
                            .wrapping_sub(s0)
                            .wrapping_sub(s1)
                            .wrapping_add(n0)
                            .wrapping_add(n1);
                    }
                }
            }
        }
        self.king = parent.king;
        self.dirty = [false; 2];
    }

    /// An accumulator that must be refreshed before use.
    pub const fn new() -> Self {
        Self {
            values: [[0; HALF_DIMS]; 2],
            king: [Square(0); 2],
            dirty: [true; 2],
        }
    }

    /// True when any perspective needs a rebuild.
    #[inline(always)]
    pub fn needs_refresh(&self) -> bool {
        self.dirty[0] | self.dirty[1]
    }

    /// Rebuild the given perspective from a board mailbox and hand counts
    /// (`hand[color][kind]` in `Fu..Hisha` order).
    pub fn refresh_perspective(
        &mut self,
        net: &HalfKpNetwork,
        perspective: Color,
        mailbox: &[Option<Piece>; 81],
        hand: &[[u8; 7]; 2],
    ) {
        self.refresh_perspective_planes(net, perspective, mailbox, &planes_of(mailbox), hand);
    }

    /// [`Self::refresh_perspective`] for a caller that already holds the
    /// occupancy of each colour and kind. `planes` must describe `mailbox`;
    /// comparing them finds the changed squares without walking the board.
    pub fn refresh_perspective_planes(
        &mut self,
        net: &HalfKpNetwork,
        perspective: Color,
        mailbox: &[Option<Piece>; 81],
        planes: &Planes,
        hand: &[[u8; 7]; 2],
    ) {
        debug_assert!(*planes == planes_of(mailbox), "planes differ from mailbox");
        let p = perspective.index();
        let own_king = planes[p][PieceKind::Ou.index()];
        if own_king != 0 {
            self.king[p] = Square((127 - own_king.leading_zeros()) as u8);
        }
        let king = self.king[p];
        let acc = &mut self.values[p];
        if crate::tunables::NNUE_FINNY() != 0 {
            refresh_from_cache(net, perspective, king, acc, mailbox, planes, hand);
        } else {
            refresh_full(net, perspective, king, acc, mailbox, hand);
        }
        self.dirty[p] = false;
    }

    /// Rebuild both perspectives.
    pub fn refresh(
        &mut self,
        net: &HalfKpNetwork,
        mailbox: &[Option<Piece>; 81],
        hand: &[[u8; 7]; 2],
    ) {
        for p in PERSPECTIVES {
            self.refresh_perspective(net, p, mailbox, hand);
        }
    }

    #[inline(always)]
    fn board_delta<const ADD: bool>(
        &mut self,
        net: &HalfKpNetwork,
        sq: Square,
        kind: PieceKind,
        color: Color,
    ) {
        if kind == PieceKind::Ou {
            self.dirty[color.index()] = true;
            if ADD {
                self.king[color.index()] = sq;
            }
            return;
        }
        for p in PERSPECTIVES {
            let pi = p.index();
            if self.dirty[pi] {
                continue;
            }
            if let Some(f) = board_feature(self.king[pi], sq, kind, color, p) {
                if ADD {
                    add_assign(&mut self.values[pi], net.column(f));
                } else {
                    sub_assign(&mut self.values[pi], net.column(f));
                }
            }
        }
    }

    #[inline(always)]
    fn hand_delta<const ADD: bool>(
        &mut self,
        net: &HalfKpNetwork,
        kind: PieceKind,
        count: u8,
        color: Color,
    ) {
        for p in PERSPECTIVES {
            let pi = p.index();
            if self.dirty[pi] {
                continue;
            }
            if let Some(f) = hand_feature(self.king[pi], kind, count, color, p) {
                if ADD {
                    add_assign(&mut self.values[pi], net.column(f));
                } else {
                    sub_assign(&mut self.values[pi], net.column(f));
                }
            }
        }
    }

    /// A piece appeared on `sq`.
    #[inline(always)]
    pub fn add_piece(&mut self, net: &HalfKpNetwork, sq: Square, kind: PieceKind, color: Color) {
        self.board_delta::<true>(net, sq, kind, color);
    }

    /// A piece left `sq`.
    #[inline(always)]
    pub fn remove_piece(&mut self, net: &HalfKpNetwork, sq: Square, kind: PieceKind, color: Color) {
        self.board_delta::<false>(net, sq, kind, color);
    }

    /// A piece moved without capture or promotion.
    #[inline(always)]
    pub fn move_piece(
        &mut self,
        net: &HalfKpNetwork,
        from: Square,
        to: Square,
        kind: PieceKind,
        color: Color,
    ) {
        if kind == PieceKind::Ou {
            self.board_delta::<false>(net, from, kind, color);
            self.board_delta::<true>(net, to, kind, color);
            return;
        }
        for p in PERSPECTIVES {
            let pi = p.index();
            if self.dirty[pi] {
                continue;
            }
            let old = net.column(board_feature(self.king[pi], from, kind, color, p).unwrap());
            let new = net.column(board_feature(self.king[pi], to, kind, color, p).unwrap());
            for ((a, &old), &new) in self.values[pi].iter_mut().zip(old).zip(new) {
                *a = a.wrapping_sub(old).wrapping_add(new);
            }
        }
    }

    /// Apply all four capture deltas in one accumulator traversal. Kings and
    /// absent hand features retain the separate-update behavior.
    #[inline(always)]
    #[doc(hidden)]
    pub fn capture_piece(
        &mut self,
        net: &HalfKpNetwork,
        moved: (Square, Square, PieceKind, Color),
        captured: (Square, PieceKind, Color),
        hand: (PieceKind, u8, Color),
    ) {
        let (from, to, kind, color) = moved;
        if kind == PieceKind::Ou
            || captured.1 == PieceKind::Ou
            || !hand.0.is_hand_piece()
            || hand.1 == 0
        {
            self.remove_piece(net, from, kind, color);
            self.remove_piece(net, captured.0, captured.1, captured.2);
            self.add_hand(net, hand.0, hand.1, hand.2);
            self.add_piece(net, to, kind, color);
            return;
        }
        for p in PERSPECTIVES {
            let pi = p.index();
            if self.dirty[pi] {
                continue;
            }
            let king = self.king[pi];
            let old = net.column(board_feature(king, from, kind, color, p).unwrap());
            let new = net.column(board_feature(king, to, kind, color, p).unwrap());
            let cap =
                net.column(board_feature(king, captured.0, captured.1, captured.2, p).unwrap());
            let held = net.column(hand_feature(king, hand.0, hand.1, hand.2, p).unwrap());
            for ((((a, &old), &cap), &held), &new) in self.values[pi]
                .iter_mut()
                .zip(old)
                .zip(cap)
                .zip(held)
                .zip(new)
            {
                *a = a
                    .wrapping_sub(old)
                    .wrapping_sub(cap)
                    .wrapping_add(held)
                    .wrapping_add(new);
            }
        }
    }

    /// Reverse a capture, including a promoted mover, in one traversal.
    #[inline(always)]
    #[doc(hidden)]
    pub fn undo_capture_piece(
        &mut self,
        net: &HalfKpNetwork,
        moved: (Square, Square, PieceKind, PieceKind, Color),
        captured: (Square, PieceKind, Color),
        hand: (PieceKind, u8, Color),
    ) {
        let (from, to, original, current, color) = moved;
        if original == PieceKind::Ou
            || current == PieceKind::Ou
            || captured.1 == PieceKind::Ou
            || !hand.0.is_hand_piece()
            || hand.1 == 0
        {
            self.remove_piece(net, to, current, color);
            self.add_piece(net, from, original, color);
            self.add_piece(net, captured.0, captured.1, captured.2);
            self.remove_hand(net, hand.0, hand.1, hand.2);
            return;
        }
        for p in PERSPECTIVES {
            let pi = p.index();
            if self.dirty[pi] {
                continue;
            }
            let king = self.king[pi];
            let old = net.column(board_feature(king, to, current, color, p).unwrap());
            let new = net.column(board_feature(king, from, original, color, p).unwrap());
            let cap =
                net.column(board_feature(king, captured.0, captured.1, captured.2, p).unwrap());
            let held = net.column(hand_feature(king, hand.0, hand.1, hand.2, p).unwrap());
            for ((((a, &old), &new), &cap), &held) in self.values[pi]
                .iter_mut()
                .zip(old)
                .zip(new)
                .zip(cap)
                .zip(held)
            {
                *a = a
                    .wrapping_sub(old)
                    .wrapping_add(new)
                    .wrapping_add(cap)
                    .wrapping_sub(held);
            }
        }
    }

    /// `color`'s hand gained its `count`-th piece of `kind`.
    #[inline(always)]
    pub fn add_hand(&mut self, net: &HalfKpNetwork, kind: PieceKind, count: u8, color: Color) {
        self.hand_delta::<true>(net, kind, count, color);
    }

    /// `color`'s hand lost its `count`-th piece of `kind`.
    #[inline(always)]
    pub fn remove_hand(&mut self, net: &HalfKpNetwork, kind: PieceKind, count: u8, color: Color) {
        self.hand_delta::<false>(net, kind, count, color);
    }

    /// Evaluate from `stm`'s perspective with the given output divisor.
    /// Every perspective must be clean.
    #[inline]
    pub fn evaluate(&self, net: &HalfKpNetwork, stm: Color, fv_scale: i32) -> i32 {
        debug_assert!(!self.needs_refresh(), "HalfKP accumulator used while dirty");
        let us = stm.index();
        net.forward(&self.values[us], &self.values[1 - us]) / fv_scale
    }
}

/// Build one perspective's accumulator from scratch.
fn refresh_full(
    net: &HalfKpNetwork,
    perspective: Color,
    king: Square,
    acc: &mut [i16; HALF_DIMS],
    mailbox: &[Option<Piece>; 81],
    hand: &[[u8; 7]; 2],
) {
    if crate::tunables::NNUE_REFRESH_TILE() != 0 {
        refresh_full_impl::<true>(net, perspective, king, acc, mailbox, hand);
    } else {
        refresh_full_impl::<false>(net, perspective, king, acc, mailbox, hand);
    }
}

fn refresh_full_impl<const TILE: bool>(
    net: &HalfKpNetwork,
    perspective: Color,
    king: Square,
    acc: &mut [i16; HALF_DIMS],
    mailbox: &[Option<Piece>; 81],
    hand: &[[u8; 7]; 2],
) {
    *acc = *net.ft_bias;
    let mut columns = RefreshColumns::new();
    for (i, cell) in mailbox.iter().enumerate() {
        if let Some(piece) = cell
            && let Some(f) =
                board_feature(king, Square(i as u8), piece.kind, piece.color, perspective)
        {
            refresh_column::<TILE, false>(&mut columns, acc, net.column(f));
        }
    }
    for color in PERSPECTIVES {
        for (k, &count) in hand[color.index()].iter().enumerate() {
            let kind = PieceKind::from_u8(k as u8).unwrap();
            for n in 1..=count {
                if let Some(f) = hand_feature(king, kind, n, color, perspective) {
                    refresh_column::<TILE, false>(&mut columns, acc, net.column(f));
                }
            }
        }
    }
    if TILE {
        columns.flush(acc);
    }
}

/// One perspective's accumulator for one own-king square, with the board it
/// was built for.
#[derive(Clone)]
struct RefreshEntry {
    values: [i16; HALF_DIMS],
    planes: Planes,
    mailbox: [Option<Piece>; 81],
    hand: [[u8; 7]; 2],
    valid: bool,
}

/// Accumulators by perspective and own-king square (NNUE_FINNY): a refresh
/// after a king move starts from the entry of the new king square and applies
/// only the pieces that differ from the board the entry was built for. The
/// sums wrap, so the result equals a full rebuild exactly.
struct RefreshCache {
    /// The network the entries were built with.
    net: usize,
    entries: Vec<RefreshEntry>,
}

thread_local! {
    static REFRESH_CACHE: std::cell::RefCell<Option<Box<RefreshCache>>> =
        const { std::cell::RefCell::new(None) };
}

fn refresh_from_cache(
    net: &HalfKpNetwork,
    perspective: Color,
    king: Square,
    acc: &mut [i16; HALF_DIMS],
    mailbox: &[Option<Piece>; 81],
    planes: &Planes,
    hand: &[[u8; 7]; 2],
) {
    if crate::tunables::NNUE_REFRESH_TILE() != 0 {
        refresh_from_cache_impl::<true>(net, perspective, king, acc, mailbox, planes, hand);
    } else {
        refresh_from_cache_impl::<false>(net, perspective, king, acc, mailbox, planes, hand);
    }
}

#[inline]
fn refresh_from_cache_impl<const TILE: bool>(
    net: &HalfKpNetwork,
    perspective: Color,
    king: Square,
    acc: &mut [i16; HALF_DIMS],
    mailbox: &[Option<Piece>; 81],
    planes: &Planes,
    hand: &[[u8; 7]; 2],
) {
    if cfg!(feature = "nnue_finny_inplace") || crate::tunables::NNUE_FINNY_INPLACE() != 0 {
        refresh_from_cache_mode::<TILE, true>(net, perspective, king, acc, mailbox, planes, hand);
    } else {
        refresh_from_cache_mode::<TILE, false>(net, perspective, king, acc, mailbox, planes, hand);
    }
}

fn refresh_from_cache_mode<const TILE: bool, const INPLACE: bool>(
    net: &HalfKpNetwork,
    perspective: Color,
    king: Square,
    acc: &mut [i16; HALF_DIMS],
    mailbox: &[Option<Piece>; 81],
    planes: &Planes,
    hand: &[[u8; 7]; 2],
) {
    REFRESH_CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let cache = slot.get_or_insert_with(|| {
            Box::new(RefreshCache {
                net: 0,
                entries: vec![
                    RefreshEntry {
                        values: [0; HALF_DIMS],
                        mailbox: [None; 81],
                        planes: [[0; PieceKind::COUNT]; 2],
                        hand: [[0; 7]; 2],
                        valid: false,
                    };
                    2 * 81
                ],
            })
        });
        let id = net as *const HalfKpNetwork as usize;
        if cache.net != id {
            cache.net = id;
            for e in cache.entries.iter_mut() {
                e.valid = false;
            }
        }
        let e = &mut cache.entries[perspective.index() * 81 + king.0 as usize];
        let was_valid = e.valid;
        if INPLACE {
            // A panicking column lookup or tile flush must not leave a
            // partially updated entry eligible for the next refresh.
            e.valid = false;
        } else if was_valid {
            // Default specialization retains the original warm copy-in.
            *acc = e.values;
        }
        let target = if INPLACE { &mut e.values } else { &mut *acc };
        if !was_valid {
            refresh_full_impl::<TILE>(net, perspective, king, target, mailbox, hand);
        } else {
            let mut columns = RefreshColumns::new();
            let mut changed = 0u128;
            for (before, now) in e.planes.as_flattened().iter().zip(planes.as_flattened()) {
                changed |= before ^ now;
            }
            while changed != 0 {
                let i = changed.trailing_zeros() as usize;
                changed &= changed - 1;
                let (old, new) = (&e.mailbox[i], &mailbox[i]);
                let sq = Square(i as u8);
                if let Some(piece) = old
                    && let Some(f) = board_feature(king, sq, piece.kind, piece.color, perspective)
                {
                    refresh_column::<TILE, true>(&mut columns, target, net.column(f));
                }
                if let Some(piece) = new
                    && let Some(f) = board_feature(king, sq, piece.kind, piece.color, perspective)
                {
                    refresh_column::<TILE, false>(&mut columns, target, net.column(f));
                }
            }
            for color in PERSPECTIVES {
                let c = color.index();
                for (k, (&was, &now)) in e.hand[c].iter().zip(hand[c].iter()).enumerate() {
                    if was == now {
                        continue;
                    }
                    let kind = PieceKind::from_u8(k as u8).unwrap();
                    for n in now.min(was) + 1..=now.max(was) {
                        if let Some(f) = hand_feature(king, kind, n, color, perspective) {
                            if now > was {
                                refresh_column::<TILE, false>(&mut columns, target, net.column(f));
                            } else {
                                refresh_column::<TILE, true>(&mut columns, target, net.column(f));
                            }
                        }
                    }
                }
            }
            if TILE {
                columns.flush(target);
            }
        }
        if INPLACE {
            // The cache was the destination of every delta, so only the
            // final 512-byte copy to the caller remains (cold or warm).
            *acc = e.values;
        } else {
            e.values = *acc;
        }
        e.mailbox = *mailbox;
        e.planes = *planes;
        e.hand = *hand;
        e.valid = true;
    });
}

// At most four immutable feature columns; no feature list or accumulator copy.
// The subtraction mask is dispatched once per batch, outside the SIMD loop.
struct RefreshColumns<'a> {
    columns: [&'a [i16]; 4],
    subtract: u8,
    len: usize,
}

impl<'a> RefreshColumns<'a> {
    const fn new() -> Self {
        Self {
            columns: [&[]; 4],
            subtract: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn push<const SUB: bool>(&mut self, acc: &mut [i16; HALF_DIMS], column: &'a [i16]) {
        debug_assert_eq!(column.len(), HALF_DIMS);
        self.columns[self.len] = column;
        self.subtract |= u8::from(SUB) << self.len;
        self.len += 1;
        if self.len == 4 {
            self.flush(acc);
        }
    }

    #[inline(always)]
    fn flush(&mut self, acc: &mut [i16; HALF_DIMS]) {
        if self.len == 4 {
            // Const masks eliminate per-element sign branches. Preserve the
            // original feature order, including subtraction of i16::MIN.
            macro_rules! dispatch {
                ($($mask:literal),*) => {
                    match self.subtract {
                        $($mask => refresh_four::<$mask>(acc, self.columns),)*
                        _ => unreachable!("four columns have four sign bits"),
                    }
                };
            }
            dispatch!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        } else if self.len == 3 {
            macro_rules! dispatch {
                ($($mask:literal),*) => {
                    match self.subtract {
                        $($mask => refresh_three::<$mask>(acc, self.columns),)*
                        _ => unreachable!("three columns have three sign bits"),
                    }
                };
            }
            dispatch!(0, 1, 2, 3, 4, 5, 6, 7);
        } else if self.len == 2 {
            macro_rules! dispatch {
                ($($mask:literal),*) => {
                    match self.subtract {
                        $($mask => refresh_two::<$mask>(acc, self.columns),)*
                        _ => unreachable!("two columns have two sign bits"),
                    }
                };
            }
            dispatch!(0, 1, 2, 3);
        } else {
            // A one-column tail keeps the authoritative operation; zero is inert.
            for i in 0..self.len {
                if self.subtract & (1 << i) != 0 {
                    sub_assign(acc, self.columns[i]);
                } else {
                    add_assign(acc, self.columns[i]);
                }
            }
        }
        self.len = 0;
        self.subtract = 0;
    }
}

#[inline(always)]
fn refresh_column<'a, const TILE: bool, const SUB: bool>(
    columns: &mut RefreshColumns<'a>,
    acc: &mut [i16; HALF_DIMS],
    column: &'a [i16],
) {
    if TILE {
        columns.push::<SUB>(acc, column);
    } else if SUB {
        sub_assign(acc, column);
    } else {
        add_assign(acc, column);
    }
}

#[inline(always)]
fn refresh_two<const MASK: u8>(acc: &mut [i16; HALF_DIMS], columns: [&[i16]; 4]) {
    for ((a, &w0), &w1) in acc.iter_mut().zip(columns[0]).zip(columns[1]) {
        let a0 = if MASK & 1 != 0 {
            a.wrapping_sub(w0)
        } else {
            a.wrapping_add(w0)
        };
        *a = if MASK & 2 != 0 {
            a0.wrapping_sub(w1)
        } else {
            a0.wrapping_add(w1)
        };
    }
}

#[inline(always)]
fn refresh_three<const MASK: u8>(acc: &mut [i16; HALF_DIMS], columns: [&[i16]; 4]) {
    for (((a, &w0), &w1), &w2) in acc
        .iter_mut()
        .zip(columns[0])
        .zip(columns[1])
        .zip(columns[2])
    {
        let a0 = if MASK & 1 != 0 {
            a.wrapping_sub(w0)
        } else {
            a.wrapping_add(w0)
        };
        let a1 = if MASK & 2 != 0 {
            a0.wrapping_sub(w1)
        } else {
            a0.wrapping_add(w1)
        };
        *a = if MASK & 4 != 0 {
            a1.wrapping_sub(w2)
        } else {
            a1.wrapping_add(w2)
        };
    }
}

#[inline(always)]
fn refresh_four<const MASK: u8>(acc: &mut [i16; HALF_DIMS], columns: [&[i16]; 4]) {
    for ((((a, &w0), &w1), &w2), &w3) in acc
        .iter_mut()
        .zip(columns[0])
        .zip(columns[1])
        .zip(columns[2])
        .zip(columns[3])
    {
        let a0 = if MASK & 1 != 0 {
            a.wrapping_sub(w0)
        } else {
            a.wrapping_add(w0)
        };
        let a1 = if MASK & 2 != 0 {
            a0.wrapping_sub(w1)
        } else {
            a0.wrapping_add(w1)
        };
        let a2 = if MASK & 4 != 0 {
            a1.wrapping_sub(w2)
        } else {
            a1.wrapping_add(w2)
        };
        *a = if MASK & 8 != 0 {
            a2.wrapping_sub(w3)
        } else {
            a2.wrapping_add(w3)
        };
    }
}

#[inline(always)]
fn add_assign(acc: &mut [i16; HALF_DIMS], column: &[i16]) {
    for (a, &w) in acc.iter_mut().zip(column) {
        *a = a.wrapping_add(w);
    }
}

#[inline(always)]
fn sub_assign(acc: &mut [i16; HALF_DIMS], column: &[i16]) {
    for (a, &w) in acc.iter_mut().zip(column) {
        *a = a.wrapping_sub(w);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::LazyLock;

    static NET: LazyLock<HalfKpNetwork> = LazyLock::new(|| HalfKpNetwork::random(7));

    fn boundary_acc(dirty: [bool; 2]) -> HalfKpAcc {
        HalfKpAcc {
            values: std::array::from_fn(|p| {
                std::array::from_fn(|i| [i16::MIN, i16::MAX, -1, 0, 1][(i + p) % 5])
            }),
            // Square zero also covers the existing missing-king fallback.
            king: [Square(0), Square(80)],
            dirty,
        }
    }

    fn separate_capture(
        acc: &mut HalfKpAcc,
        net: &HalfKpNetwork,
        moved: (Square, Square, PieceKind, Color),
        captured: (Square, PieceKind, Color),
        hand: (PieceKind, u8, Color),
    ) {
        acc.remove_piece(net, moved.0, moved.2, moved.3);
        acc.remove_piece(net, captured.0, captured.1, captured.2);
        acc.add_hand(net, hand.0, hand.1, hand.2);
        acc.add_piece(net, moved.1, moved.2, moved.3);
    }

    fn separate_capture_undo(
        acc: &mut HalfKpAcc,
        net: &HalfKpNetwork,
        moved: (Square, Square, PieceKind, PieceKind, Color),
        captured: (Square, PieceKind, Color),
        hand: (PieceKind, u8, Color),
    ) {
        acc.remove_piece(net, moved.1, moved.3, moved.4);
        acc.add_piece(net, moved.0, moved.2, moved.4);
        acc.add_piece(net, captured.0, captured.1, captured.2);
        acc.remove_hand(net, hand.0, hand.1, hand.2);
    }

    #[test]
    fn fused_moves_preserve_wrapping_and_dirty_perspectives() {
        for color in PERSPECTIVES {
            for kind in 0..PieceKind::COUNT as u8 {
                let kind = PieceKind::from_u8(kind).unwrap();
                for mask in 0..4 {
                    let mut fused = boundary_acc([mask & 1 != 0, mask & 2 != 0]);
                    let mut separate = fused.clone();
                    fused.move_piece(&NET, Square(10), Square(20), kind, color);
                    separate.remove_piece(&NET, Square(10), kind, color);
                    separate.add_piece(&NET, Square(20), kind, color);
                    assert_eq!(fused, separate, "{kind:?}, {color:?}, dirty {mask}");
                }
            }
        }
    }

    #[test]
    fn fused_captures_and_promoted_undos_preserve_boundary_values() {
        for color in PERSPECTIVES {
            for kind in [PieceKind::Fu, PieceKind::Kaku, PieceKind::Ou] {
                for captured_kind in [PieceKind::Fu, PieceKind::Uma, PieceKind::Ou] {
                    for (hand_kind, count) in [
                        (PieceKind::Fu, 1),
                        (PieceKind::Fu, 18),
                        (PieceKind::Kaku, 2),
                        (PieceKind::Fu, 0),
                        (PieceKind::Ou, 1),
                    ] {
                        for mask in 0..4 {
                            let start = boundary_acc([mask & 1 != 0, mask & 2 != 0]);
                            let mut fused = start.clone();
                            let mut separate = start;
                            let moved = (Square(10), Square(20), kind, color);
                            let captured = (Square(20), captured_kind, color.flip());
                            let hand = (hand_kind, count, color);
                            fused.capture_piece(&NET, moved, captured, hand);
                            separate_capture(&mut separate, &NET, moved, captured, hand);
                            assert_eq!(fused, separate);

                            for current in [kind, kind.promoted()] {
                                let moved = (Square(10), Square(20), kind, current, color);
                                let mut fused = boundary_acc([mask & 1 != 0, mask & 2 != 0]);
                                let mut separate = fused.clone();
                                fused.undo_capture_piece(&NET, moved, captured, hand);
                                separate_capture_undo(&mut separate, &NET, moved, captured, hand);
                                assert_eq!(fused, separate);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fused_deltas_match_refresh_through_legal_sequences_and_undo() {
        use sekirei_core::{board::Board, movegen::MoveBuffer};

        let mut seed = 0x4bd9_32e1_f029_c675u64;
        let mut covered = [false; 4]; // capture, promotion, drop, king
        for sfen in [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "4k4/9/4p4/4P4/9/9/9/9/4K4 b P 1",
            "4k4/9/9/9/9/9/4p4/4P4/4K4 w p 1",
        ] {
            let mut board = Board::from_sfen(sfen).unwrap();
            let mut acc = HalfKpAcc::new();
            acc.refresh(
                &NET,
                board.mailbox_for_eval(),
                &board.hand_counts_for_eval(),
            );
            let mut tokens = Vec::new();
            for ply in 0..80 {
                let moves = MoveBuffer::legal(&mut board).as_slice().to_vec();
                if moves.is_empty() {
                    break;
                }
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let category = ply % covered.len();
                let m = moves
                    .iter()
                    .copied()
                    .find(|m| match category {
                        0 => board.piece_at(m.to).is_some(),
                        1 => m.promote,
                        2 => m.from.is_none(),
                        _ => m.piece_kind == PieceKind::Ou,
                    })
                    .unwrap_or(moves[(seed >> 32) as usize % moves.len()]);
                let color = board.side_to_move;
                let captured = board.piece_at(m.to);
                covered[0] |= captured.is_some();
                covered[1] |= m.promote;
                covered[2] |= m.from.is_none();
                covered[3] |= m.piece_kind == PieceKind::Ou;
                let mut separate = acc.clone();
                match (m.from, captured) {
                    (Some(from), Some(cap)) if !m.promote => {
                        let hand_kind = cap.kind.unpromoted();
                        let count = board.hand(color).get(hand_kind) + 1;
                        let moved = (from, m.to, m.piece_kind, color);
                        let captured = (m.to, cap.kind, cap.color);
                        let hand = (hand_kind, count, color);
                        acc.capture_piece(&NET, moved, captured, hand);
                        separate_capture(&mut separate, &NET, moved, captured, hand);
                    }
                    (Some(from), None) if !m.promote => {
                        acc.move_piece(&NET, from, m.to, m.piece_kind, color);
                        separate.remove_piece(&NET, from, m.piece_kind, color);
                        separate.add_piece(&NET, m.to, m.piece_kind, color);
                    }
                    _ => {
                        // The generic make path is intentionally unchanged.
                        if let Some(from) = m.from {
                            acc.remove_piece(&NET, from, m.piece_kind, color);
                            if let Some(cap) = captured {
                                acc.remove_piece(&NET, m.to, cap.kind, cap.color);
                                let kind = cap.kind.unpromoted();
                                acc.add_hand(&NET, kind, board.hand(color).get(kind) + 1, color);
                            }
                        } else {
                            acc.remove_hand(
                                &NET,
                                m.piece_kind,
                                board.hand(color).get(m.piece_kind),
                                color,
                            );
                        }
                        let kind = if m.promote {
                            m.piece_kind.promoted()
                        } else {
                            m.piece_kind
                        };
                        acc.add_piece(&NET, m.to, kind, color);
                        separate = acc.clone();
                    }
                }
                assert_eq!(acc, separate);
                tokens.push(board.do_move_for_search(m));
                for p in PERSPECTIVES {
                    if acc.dirty[p.index()] {
                        acc.refresh_perspective(
                            &NET,
                            p,
                            board.mailbox_for_eval(),
                            &board.hand_counts_for_eval(),
                        );
                    }
                }
                let mut refreshed = HalfKpAcc::new();
                refreshed.refresh(
                    &NET,
                    board.mailbox_for_eval(),
                    &board.hand_counts_for_eval(),
                );
                assert_eq!(acc, refreshed);
            }
            while let Some(token) = tokens.pop() {
                let (from, to, piece, taken, promoted) = token.parts();
                let color = piece.color;
                if let Some(from) = from {
                    let current = if promoted {
                        piece.kind.promoted()
                    } else {
                        piece.kind
                    };
                    if let Some(cap) = taken {
                        let kind = cap.kind.unpromoted();
                        let moved = (from, to, piece.kind, current, color);
                        let captured = (to, cap.kind, cap.color);
                        let hand = (kind, board.hand(color).get(kind), color);
                        let mut separate = acc.clone();
                        acc.undo_capture_piece(&NET, moved, captured, hand);
                        separate_capture_undo(&mut separate, &NET, moved, captured, hand);
                        assert_eq!(acc, separate);
                    } else if !promoted {
                        acc.move_piece(&NET, to, from, current, color);
                    } else {
                        acc.remove_piece(&NET, to, current, color);
                        acc.add_piece(&NET, from, piece.kind, color);
                    }
                } else {
                    acc.remove_piece(&NET, to, piece.kind, color);
                    acc.add_hand(
                        &NET,
                        piece.kind,
                        board.hand(color).get(piece.kind) + 1,
                        color,
                    );
                }
                board.undo_move_for_search(token);
                for p in PERSPECTIVES {
                    if acc.dirty[p.index()] {
                        acc.refresh_perspective(
                            &NET,
                            p,
                            board.mailbox_for_eval(),
                            &board.hand_counts_for_eval(),
                        );
                    }
                }
                let mut refreshed = HalfKpAcc::new();
                refreshed.refresh(
                    &NET,
                    board.mailbox_for_eval(),
                    &board.hand_counts_for_eval(),
                );
                assert_eq!(acc, refreshed);
            }
        }
        assert!(covered.into_iter().all(|seen| seen));
    }

    #[test]
    fn cached_refresh_matches_full_refresh() {
        // Pseudo-random games: every position's accumulator rebuilt from the
        // per-king-square cache equals a rebuild from scratch.
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for _game in 0..8 {
            let mut b = sekirei_core::board::Board::startpos();
            for _ply in 0..150 {
                let moves: Vec<sekirei_core::mv::Move> =
                    sekirei_core::movegen::MoveBuffer::legal(&mut b)
                        .as_slice()
                        .to_vec();
                if moves.is_empty() {
                    break;
                }
                let mailbox = *b.mailbox_for_eval();
                let hand = b.hand_counts_for_eval();
                for perspective in PERSPECTIVES {
                    let king = mailbox
                        .iter()
                        .position(|c| {
                            *c == Some(Piece {
                                kind: PieceKind::Ou,
                                color: perspective,
                            })
                        })
                        .map(|i| Square(i as u8))
                        .unwrap();
                    let mut full = [0i16; HALF_DIMS];
                    let mut cached = [0i16; HALF_DIMS];
                    refresh_full(&NET, perspective, king, &mut full, &mailbox, &hand);
                    refresh_from_cache(
                        &NET,
                        perspective,
                        king,
                        &mut cached,
                        &mailbox,
                        &planes_of(&mailbox),
                        &hand,
                    );
                    assert_eq!(full, cached);
                }
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                b.do_move(moves[(seed >> 33) as usize % moves.len()]);
            }
        }
    }

    #[test]
    fn refresh_tiles_preserve_wrapping_signs_and_short_tails() {
        #[cfg(not(feature = "tune"))]
        assert_eq!(crate::tunables::NNUE_REFRESH_TILE(), 0);
        let extremes = [i16::MIN, i16::MAX, -1, 0, 1];
        let columns: [[i16; HALF_DIMS]; 9] =
            std::array::from_fn(|c| std::array::from_fn(|i| extremes[(i + c) % extremes.len()]));
        for count in 0..=columns.len() {
            for mask in 0..16 {
                let initial = std::array::from_fn(|i| extremes[i % extremes.len()]);
                let mut expected = initial;
                let mut actual = initial;
                let mut tile = RefreshColumns::new();
                for (c, column) in columns.iter().take(count).enumerate() {
                    if mask & (1 << (c % 4)) != 0 {
                        sub_assign(&mut expected, column);
                        tile.push::<true>(&mut actual, column);
                    } else {
                        add_assign(&mut expected, column);
                        tile.push::<false>(&mut actual, column);
                    }
                }
                tile.flush(&mut actual);
                assert_eq!(actual, expected, "count={count} mask={mask}");
                // A completed tile can be reused; flushing an empty one is inert.
                assert_eq!(tile.len, 0);
                tile.flush(&mut actual);
                assert_eq!(actual, expected);
            }
        }
    }

    #[derive(Clone)]
    struct RefreshFixture {
        mailbox: [Option<Piece>; 81],
        hand: [[u8; 7]; 2],
        kings: [Square; 2],
    }

    fn export_refresh_fixture(state: &RefreshFixture) {
        if std::env::var_os("SEKIREI_REFRESH_TILE_EXPORT_FIXTURES").is_some() {
            let cells: [u8; 81] = state.mailbox.map(|piece| {
                piece.map_or(0, |piece| {
                    1 + piece.kind as u8 + 16 * piece.color.index() as u8
                })
            });
            eprintln!(
                "halfkp refresh tile fixture cells={cells:?} hand={:?}",
                state.hand
            );
        }
    }

    fn refresh_fixtures() -> Vec<RefreshFixture> {
        use sekirei_core::{board::Board, movegen::MoveBuffer, sfen::move_from_usi};
        let mut states = Vec::new();
        let mut record = |board: &Board| {
            let state = RefreshFixture {
                mailbox: *board.mailbox_for_eval(),
                hand: board.hand_counts_for_eval(),
                kings: std::array::from_fn(|p| board.king_square(PERSPECTIVES[p]).unwrap()),
            };
            export_refresh_fixture(&state);
            states.push(state);
        };
        for (sfen, moves) in [
            (
                "4k4/9/4p4/9/9/9/4P4/9/4K4 b - 1",
                &[
                    "5i6i", "5a6a", "6i5i", "6a5a", "5g5f", "5c5d", "5i6i", "5a6a", "6i5i", "6a5a",
                ][..],
            ),
            (
                "k8/4P4/9/9/9/9/9/9/4K4 b P 1",
                &["5b5a+", "9a8a", "P*5e", "8a9a", "5e5d"][..],
            ),
            (
                "k8/9/4p4/4P4/9/9/9/9/4K4 b - 1",
                &["5d5c+", "9a8a", "P*5e"][..],
            ),
            (
                "4k4/9/9/9/9/9/4p4/4P4/K8 w p 1",
                &["5g5h+", "9i8i", "P*5e"][..],
            ),
        ] {
            let mut board = Board::from_sfen(sfen).unwrap();
            record(&board);
            let mut tokens = Vec::new();
            for usi in moves {
                let mv = move_from_usi(usi, &board).unwrap();
                assert!(
                    MoveBuffer::legal(&mut board).as_slice().contains(&mv),
                    "{usi}"
                );
                tokens.push(board.do_move_for_search(mv));
                record(&board);
            }
            while let Some(token) = tokens.pop() {
                board.undo_move_for_search(token);
                record(&board);
            }
        }
        let mut board = Board::startpos();
        let mut seed = 0x2026_1016_0000_0001u64;
        for _ in 0..96 {
            record(&board);
            let moves = MoveBuffer::legal(&mut board);
            if moves.as_slice().is_empty() {
                break;
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mv = moves.as_slice()[seed as usize % moves.as_slice().len()];
            board.do_move_for_search(mv);
        }
        states
    }

    fn check_refresh_sequence<const TILE: bool>(
        net: &HalfKpNetwork,
        states: &[RefreshFixture],
    ) -> Vec<[[i16; HALF_DIMS]; 2]> {
        check_refresh_sequence_mode::<TILE, false>(net, states)
    }

    fn check_refresh_sequence_mode<const TILE: bool, const INPLACE: bool>(
        net: &HalfKpNetwork,
        states: &[RefreshFixture],
    ) -> Vec<[[i16; HALF_DIMS]; 2]> {
        // Each arm starts cold and replays the same cache history. Running the
        // arms interleaved would silently turn the second arm into zero deltas.
        REFRESH_CACHE.with(|cell| *cell.borrow_mut() = None);
        let (mut cold, mut changed_warm) = (0, 0);
        let mut outputs = Vec::new();
        for state in states {
            let mut both = [[0; HALF_DIMS]; 2];
            for perspective in PERSPECTIVES {
                let p = perspective.index();
                let king = state.kings[p];
                REFRESH_CACHE.with(|cell| {
                    let cache = cell.borrow();
                    let entry = cache
                        .as_ref()
                        .map(|cache| &cache.entries[p * 81 + king.0 as usize]);
                    if let Some(e) = entry.filter(|e| e.valid) {
                        changed_warm +=
                            usize::from(e.mailbox != state.mailbox || e.hand != state.hand);
                    } else {
                        cold += 1;
                    }
                });
                let mut expected = [0; HALF_DIMS];
                refresh_full_impl::<false>(
                    net,
                    perspective,
                    king,
                    &mut expected,
                    &state.mailbox,
                    &state.hand,
                );
                refresh_full_impl::<TILE>(
                    net,
                    perspective,
                    king,
                    &mut both[p],
                    &state.mailbox,
                    &state.hand,
                );
                assert_eq!(both[p], expected, "full TILE={TILE}");
                refresh_from_cache_mode::<TILE, INPLACE>(
                    net,
                    perspective,
                    king,
                    &mut both[p],
                    &state.mailbox,
                    &planes_of(&state.mailbox),
                    &state.hand,
                );
                assert_eq!(both[p], expected, "cache TILE={TILE}");
                REFRESH_CACHE.with(|cell| {
                    let cache = cell.borrow();
                    let e = &cache.as_ref().unwrap().entries[p * 81 + king.0 as usize];
                    assert!(e.valid);
                    assert_eq!(e.values, expected);
                    assert_eq!(e.mailbox, state.mailbox);
                    assert_eq!(e.hand, state.hand);
                });
            }
            outputs.push(both);
        }
        assert!(cold > 0 && changed_warm > 0);
        outputs
    }

    #[test]
    fn refresh_tiles_match_full_and_finny_across_legal_moves_and_undo() {
        let net = HalfKpNetwork::random(11);
        let states = refresh_fixtures();
        let old = check_refresh_sequence::<false>(&net, &states);
        let new = check_refresh_sequence::<true>(&net, &states);
        assert_eq!(old, new);
        for (old, new) in old.iter().zip(&new) {
            assert_eq!(net.forward(&old[0], &old[1]), net.forward(&new[0], &new[1]));
        }
    }

    fn malformed_refresh_fixtures() -> Vec<RefreshFixture> {
        // Explicit king arguments also cover refresh_perspective's retained
        // previous king when the mailbox has no king. Duplicate feature
        // contributions from malformed hands retain their old multiplicity.
        let empty = RefreshFixture {
            mailbox: [None; 81],
            hand: [[0; 7]; 2],
            kings: [Square(0), Square(80)],
        };
        let mut states = vec![empty.clone()];
        let mut crowded = empty.clone();
        for i in 0..5 {
            crowded.mailbox[10 + i] = Some(Piece::new(PERSPECTIVES[i % 2], PieceKind::Fu));
            states.push(crowded.clone());
        }
        crowded.hand = [[19, 5, 4, 4, 4, 2, 2], [18, 4, 5, 4, 4, 2, 2]];
        states.push(crowded.clone());
        crowded.mailbox[0] = Some(Piece::new(Color::Black, PieceKind::Ou));
        crowded.mailbox[1] = Some(Piece::new(Color::Black, PieceKind::Ou));
        states.push(crowded.clone());
        crowded.hand = [[0; 7]; 2];
        states.push(crowded);
        states.push(empty.clone());
        states.push(empty);
        states
    }

    #[test]
    fn refresh_tiles_keep_missing_kings_duplicate_features_and_hand_semantics() {
        let net = HalfKpNetwork::random(11);
        let states = malformed_refresh_fixtures();
        assert_eq!(
            check_refresh_sequence::<false>(&net, &states),
            check_refresh_sequence::<true>(&net, &states)
        );
        // Public refresh still retains the previous square for a missing king
        // and chooses the last matching king for duplicate-king mailboxes.
        for state in &states {
            let mut acc = boundary_acc([true, true]);
            for perspective in PERSPECTIVES {
                let p = perspective.index();
                acc.refresh_perspective(&net, perspective, &state.mailbox, &state.hand);
                let mut tiled = [0; HALF_DIMS];
                refresh_full_impl::<true>(
                    &net,
                    perspective,
                    acc.king[p],
                    &mut tiled,
                    &state.mailbox,
                    &state.hand,
                );
                assert_eq!(acc.values[p], tiled);
                assert!(!acc.dirty[p]);
                if state
                    .mailbox
                    .iter()
                    .all(|piece| *piece != Some(Piece::new(perspective, PieceKind::Ou)))
                {
                    assert_eq!(acc.king[p], [Square(0), Square(80)][p]);
                }
            }
        }
        // A different immutable network must invalidate warmed entries; then
        // switching back must rebuild rather than reuse the other network.
        let alternate = HalfKpNetwork::random(12);
        for active in [&net, &alternate, &net] {
            for perspective in PERSPECTIVES {
                let state = &states[5];
                let king = state.kings[perspective.index()];
                let mut full = [0; HALF_DIMS];
                let mut cached = [0; HALF_DIMS];
                refresh_full_impl::<false>(
                    active,
                    perspective,
                    king,
                    &mut full,
                    &state.mailbox,
                    &state.hand,
                );
                refresh_from_cache_impl::<true>(
                    active,
                    perspective,
                    king,
                    &mut cached,
                    &state.mailbox,
                    &planes_of(&state.mailbox),
                    &state.hand,
                );
                assert_eq!(full, cached);
                REFRESH_CACHE.with(|cell| {
                    assert_eq!(
                        cell.borrow().as_ref().unwrap().net,
                        active as *const HalfKpNetwork as usize
                    )
                });
            }
        }
    }

    #[test]
    fn finny_inplace_matches_full_and_tiled_through_legal_moves_and_undo() {
        #[cfg(not(feature = "tune"))]
        assert_eq!(crate::tunables::NNUE_FINNY_INPLACE(), 0);
        let net = HalfKpNetwork::random(11);
        let states = refresh_fixtures();
        let reference = check_refresh_sequence_mode::<false, false>(&net, &states);
        for actual in [
            check_refresh_sequence_mode::<false, true>(&net, &states),
            check_refresh_sequence_mode::<true, false>(&net, &states),
            check_refresh_sequence_mode::<true, true>(&net, &states),
        ] {
            assert_eq!(actual, reference);
            for (actual, expected) in actual.iter().zip(&reference) {
                assert_eq!(
                    net.forward(&actual[0], &actual[1]),
                    net.forward(&expected[0], &expected[1])
                );
            }
        }
    }

    #[test]
    fn finny_inplace_preserves_wrapping_malformed_hands_and_network_switches() {
        let mut net = HalfKpNetwork::random(11);
        let states = malformed_refresh_fixtures();
        let extremes = [i16::MIN, i16::MAX, -1, 1];
        *net.ft_bias = std::array::from_fn(|i| extremes[i % extremes.len()]);
        // Force real wrapping in the full-rebuild oracle and cached deltas,
        // including the existing duplicate hand-feature contributions.
        for state in &states {
            for perspective in PERSPECTIVES {
                let king = state.kings[perspective.index()];
                for (i, piece) in state.mailbox.iter().enumerate() {
                    if let Some(piece) = piece
                        && let Some(f) = board_feature(
                            king,
                            Square(i as u8),
                            piece.kind,
                            piece.color,
                            perspective,
                        )
                    {
                        net.ft_weights[f * HALF_DIMS..(f + 1) * HALF_DIMS]
                            .fill(extremes[f % extremes.len()]);
                    }
                }
                for color in PERSPECTIVES {
                    for (k, &count) in state.hand[color.index()].iter().enumerate() {
                        let kind = PieceKind::from_u8(k as u8).unwrap();
                        for n in 1..=count {
                            if let Some(f) = hand_feature(king, kind, n, color, perspective) {
                                net.ft_weights[f * HALF_DIMS..(f + 1) * HALF_DIMS]
                                    .fill(extremes[f % extremes.len()]);
                            }
                        }
                    }
                }
            }
        }
        let reference = check_refresh_sequence_mode::<false, false>(&net, &states);
        assert_eq!(
            check_refresh_sequence_mode::<false, true>(&net, &states),
            reference
        );
        assert_eq!(
            check_refresh_sequence_mode::<true, false>(&net, &states),
            reference
        );
        assert_eq!(
            check_refresh_sequence_mode::<true, true>(&net, &states),
            reference
        );

        fn check_switch<const TILE: bool, const INPLACE: bool>(
            net: &HalfKpNetwork,
            alternate: &HalfKpNetwork,
            state: &RefreshFixture,
        ) {
            REFRESH_CACHE.with(|cell| *cell.borrow_mut() = None);
            for active in [net, alternate, net] {
                for perspective in PERSPECTIVES {
                    let king = state.kings[perspective.index()];
                    let mut expected = [0; HALF_DIMS];
                    let mut cached = [0; HALF_DIMS];
                    refresh_full_impl::<false>(
                        active,
                        perspective,
                        king,
                        &mut expected,
                        &state.mailbox,
                        &state.hand,
                    );
                    refresh_from_cache_mode::<TILE, INPLACE>(
                        active,
                        perspective,
                        king,
                        &mut cached,
                        &state.mailbox,
                        &planes_of(&state.mailbox),
                        &state.hand,
                    );
                    assert_eq!(cached, expected);
                    REFRESH_CACHE.with(|cell| {
                        let slot = cell.borrow();
                        let cache = slot.as_ref().unwrap();
                        assert_eq!(cache.net, active as *const HalfKpNetwork as usize);
                        assert!(cache.entries[perspective.index() * 81 + king.0 as usize].valid);
                    });
                }
            }
        }
        let alternate = HalfKpNetwork::random(12);
        check_switch::<false, false>(&net, &alternate, &states[6]);
        check_switch::<false, true>(&net, &alternate, &states[6]);
        check_switch::<true, false>(&net, &alternate, &states[6]);
        check_switch::<true, true>(&net, &alternate, &states[6]);
    }

    #[test]
    fn finny_inplace_partial_delta_panic_invalidates_entry_and_rebuilds() {
        fn refresh<const TILE: bool, const PUBLIC: bool>(
            net: &HalfKpNetwork,
            king: Square,
            cached: &mut [i16; HALF_DIMS],
            mailbox: &[Option<Piece>; 81],
            hand: &[[u8; 7]; 2],
        ) {
            if PUBLIC {
                let mut public = HalfKpAcc::new();
                public.king[Color::Black.index()] = king;
                public.values[Color::Black.index()] = *cached;
                public.refresh_perspective(net, Color::Black, mailbox, hand);
                *cached = public.values[Color::Black.index()];
            } else {
                refresh_from_cache_mode::<TILE, true>(
                    net,
                    Color::Black,
                    king,
                    cached,
                    mailbox,
                    &planes_of(mailbox),
                    hand,
                );
            }
        }
        fn check<const TILE: bool, const PUBLIC: bool>() {
            // Only this owned synthetic network is corrupted temporarily;
            // no process-global or file-loaded evaluator is modified.
            let mut net = HalfKpNetwork::random(11);
            net.ft_bias.fill(i16::MAX);
            let king = Square::from_fr(8, 0);
            let empty = [None; 81];
            let hand = [[0; 7]; 2];
            let mut changed = empty;
            let features: [usize; 5] = std::array::from_fn(|i| {
                changed[i] = Some(Piece::new(Color::Black, PieceKind::Fu));
                board_feature(
                    king,
                    Square(i as u8),
                    PieceKind::Fu,
                    Color::Black,
                    Color::Black,
                )
                .unwrap()
            });
            assert!(features.windows(2).all(|pair| pair[0] < pair[1]));
            for &f in &features {
                net.ft_weights[f * HALF_DIMS..(f + 1) * HALF_DIMS].fill(1);
            }
            REFRESH_CACHE.with(|cell| *cell.borrow_mut() = None);
            let mut cached = [0; HALF_DIMS];
            refresh::<TILE, PUBLIC>(&net, king, &mut cached, &empty, &hand);
            let original = std::mem::replace(&mut net.ft_weights, Vec::new().into_boxed_slice());
            // Four valid columns mutate the cache (one full tile); the
            // fifth lookup panics after that mutation in either TILE mode.
            net.ft_weights = original[..features[4] * HALF_DIMS]
                .to_vec()
                .into_boxed_slice();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                refresh::<TILE, PUBLIC>(&net, king, &mut cached, &changed, &hand);
            }));
            net.ft_weights = original;
            assert!(result.is_err());
            REFRESH_CACHE.with(|cell| {
                let slot = cell.borrow();
                let entry = &slot.as_ref().unwrap().entries[king.0 as usize];
                assert!(!entry.valid, "partial cache must not be reusable");
                assert_eq!(entry.values, [i16::MAX.wrapping_add(4); HALF_DIMS]);
                assert_eq!(entry.mailbox, empty);
                assert_eq!(entry.hand, hand);
            });
            let mut expected = [0; HALF_DIMS];
            refresh_full_impl::<false>(&net, Color::Black, king, &mut expected, &changed, &hand);
            refresh::<TILE, PUBLIC>(&net, king, &mut cached, &changed, &hand);
            assert_eq!(cached, expected);
            REFRESH_CACHE.with(|cell| {
                let slot = cell.borrow();
                let entry = &slot.as_ref().unwrap().entries[king.0 as usize];
                assert!(entry.valid);
                assert_eq!(entry.values, expected);
                assert_eq!(entry.mailbox, changed);
                assert_eq!(entry.hand, hand);
            });
        }
        check::<false, false>();
        check::<true, false>();
        #[cfg(feature = "nnue_finny_inplace")]
        check::<false, true>();
    }

    #[cfg(feature = "nnue_finny_inplace")]
    #[test]
    fn finny_inplace_feature_public_refresh_matches_full_rebuild() {
        // No tune feature or installed global evaluator is needed: this
        // calls the public HalfKpAcc route used by a normal native build.
        assert_eq!(crate::tunables::NNUE_FINNY(), 1);
        assert_eq!(crate::tunables::NNUE_FINNY_INPLACE(), 0);
        let net = HalfKpNetwork::random(11);
        let states = refresh_fixtures();
        REFRESH_CACHE.with(|cell| *cell.borrow_mut() = None);
        let mut acc = HalfKpAcc::new();
        let mut changed_warm = 0;
        for state in &states {
            REFRESH_CACHE.with(|cell| {
                if let Some(cache) = cell.borrow().as_ref() {
                    for perspective in PERSPECTIVES {
                        let p = perspective.index();
                        let e = &cache.entries[p * 81 + state.kings[p].0 as usize];
                        changed_warm += usize::from(
                            e.valid && (e.mailbox != state.mailbox || e.hand != state.hand),
                        );
                    }
                }
            });
            acc.dirty = [true; 2];
            acc.refresh(&net, &state.mailbox, &state.hand);
            assert!(!acc.needs_refresh());
            for perspective in PERSPECTIVES {
                let p = perspective.index();
                let mut expected = [0; HALF_DIMS];
                refresh_full_impl::<false>(
                    &net,
                    perspective,
                    state.kings[p],
                    &mut expected,
                    &state.mailbox,
                    &state.hand,
                );
                assert_eq!(acc.king[p], state.kings[p]);
                assert_eq!(acc.values[p], expected);
            }
        }
        assert!(changed_warm > 0, "exercise populated Finny entries");
        eprintln!(
            "finny inplace native feature public own random11: states={} perspectives={} changed_warm={} exact=true",
            states.len(),
            2 * states.len(),
            changed_warm
        );
    }

    #[cfg(all(feature = "tune", not(feature = "nnue_finny_inplace")))]
    #[test]
    #[ignore = "isolated process: changes NNUE refresh tuning parameters"]
    fn finny_inplace_runtime_flag_keeps_cached_refresh_exact() {
        use crate::tunables as params;
        struct Restore(i32, i32, i32);
        impl Drop for Restore {
            fn drop(&mut self) {
                assert!(params::set("NNUE_FINNY_INPLACE", self.0));
                assert!(params::set("NNUE_REFRESH_TILE", self.1));
                assert!(params::set("NNUE_FINNY", self.2));
            }
        }
        let _restore = Restore(
            params::NNUE_FINNY_INPLACE(),
            params::NNUE_REFRESH_TILE(),
            params::NNUE_FINNY(),
        );
        assert!(params::set("NNUE_FINNY", 1));
        assert_eq!(params::NNUE_FINNY_INPLACE(), 0);
        let net = HalfKpNetwork::random(11);
        let states = refresh_fixtures();
        let mut reference = Vec::new();
        for tile in [0, 1] {
            for inplace in [0, 1] {
                assert!(params::set("NNUE_REFRESH_TILE", tile));
                assert!(params::set("NNUE_FINNY_INPLACE", inplace));
                REFRESH_CACHE.with(|cell| *cell.borrow_mut() = None);
                let mut acc = HalfKpAcc::new();
                for (i, state) in states.iter().enumerate() {
                    acc.dirty = [true, true];
                    acc.refresh(&net, &state.mailbox, &state.hand);
                    if tile == 0 && inplace == 0 {
                        reference.push(acc.clone());
                    } else {
                        assert_eq!(acc, reference[i], "tile={tile} inplace={inplace} state={i}");
                        assert_eq!(
                            acc.evaluate(&net, Color::Black, 24),
                            reference[i].evaluate(&net, Color::Black, 24)
                        );
                    }
                }
            }
        }
        eprintln!(
            "finny inplace runtime own random11: tile_modes=2 arms=2 states={} completed_refreshes={} exact=true",
            states.len(),
            4 * states.len()
        );
    }

    #[cfg(feature = "tune")]
    #[test]
    #[ignore = "isolated process: changes NNUE refresh tuning parameters"]
    fn refresh_tile_runtime_flag_keeps_full_and_finny_exact() {
        use crate::tunables as params;
        struct Restore(i32, i32);
        impl Drop for Restore {
            fn drop(&mut self) {
                assert!(params::set("NNUE_REFRESH_TILE", self.0));
                assert!(params::set("NNUE_FINNY", self.1));
            }
        }
        let _restore = Restore(params::NNUE_REFRESH_TILE(), params::NNUE_FINNY());
        assert_eq!(params::NNUE_REFRESH_TILE(), 0);
        let net = HalfKpNetwork::random(11);
        let states = refresh_fixtures();
        for finny in [0, 1] {
            let mut reference = Vec::new();
            for tiled in [0, 1] {
                assert!(params::set("NNUE_REFRESH_TILE", tiled));
                assert!(params::set("NNUE_FINNY", finny));
                assert_eq!(params::NNUE_REFRESH_TILE(), tiled);
                REFRESH_CACHE.with(|cell| *cell.borrow_mut() = None);
                let mut acc = HalfKpAcc::new();
                for (i, state) in states.iter().enumerate() {
                    acc.dirty = [true, true];
                    acc.refresh(&net, &state.mailbox, &state.hand);
                    assert!(!acc.needs_refresh());
                    if tiled == 0 {
                        reference.push(acc.clone());
                    } else {
                        assert_eq!(acc, reference[i], "finny={finny} state={i}");
                        assert_eq!(
                            acc.evaluate(&net, Color::Black, 16),
                            reference[i].evaluate(&net, Color::Black, 16)
                        );
                    }
                }
            }
        }
        eprintln!(
            "halfkp refresh tile runtime own random11: modes=2 arms=2 states={} completed_refreshes={} exact=true",
            states.len(),
            4 * states.len()
        );
    }

    #[test]
    #[ignore = "development microbench only: run optimized, one arm per process; not an adoption gate"]
    fn refresh_tile_development_microbench() {
        let arm = std::env::var("SEKIREI_REFRESH_TILE_BENCH_ARM").expect("set legacy or tiled");
        let iterations: usize = std::env::var("SEKIREI_REFRESH_TILE_BENCH_ITERATIONS")
            .unwrap_or_else(|_| "1000".into())
            .parse()
            .unwrap();
        assert!((1..=1_000_000).contains(&iterations));
        let net = HalfKpNetwork::random(11);
        let states = refresh_fixtures();
        // The legal king-return fixture changes both pawns but retains kings.
        let (a, small, b) = (&states[0], &states[5], &states[6]);
        assert_eq!(a.kings, b.kings);
        assert_eq!(a.kings, small.kings);
        assert_ne!(a.mailbox, b.mailbox);
        assert_ne!(a.mailbox, small.mailbox);
        let board = sekirei_core::board::Board::startpos();
        let full = RefreshFixture {
            mailbox: *board.mailbox_for_eval(),
            hand: board.hand_counts_for_eval(),
            kings: std::array::from_fn(|p| board.king_square(PERSPECTIVES[p]).unwrap()),
        };
        assert_eq!(
            full.mailbox
                .iter()
                .flatten()
                .filter(|piece| piece.kind != PieceKind::Ou)
                .count(),
            38
        );
        export_refresh_fixture(&full);
        // One cold batch has eighteen distinct (perspective, king) entries.
        // Relocate only kings to empty middle ranks, keeping all 38 features.
        let cold: Vec<_> = (0..9)
            .map(|file| {
                let mut state = full.clone();
                for king in state.kings {
                    state.mailbox[king.0 as usize] = None;
                }
                state.kings = [Square::from_fr(file, 3), Square::from_fr(file, 5)];
                for (p, &perspective) in PERSPECTIVES.iter().enumerate() {
                    assert!(state.mailbox[state.kings[p].0 as usize].is_none());
                    state.mailbox[state.kings[p].0 as usize] =
                        Some(Piece::new(perspective, PieceKind::Ou));
                }
                export_refresh_fixture(&state);
                state
            })
            .collect();
        assert_eq!(
            check_refresh_sequence::<false>(&net, &states),
            check_refresh_sequence::<true>(&net, &states)
        );
        let keys: std::collections::HashSet<_> = cold
            .iter()
            .flat_map(|state| (0..2).map(move |p| (p, state.kings[p])))
            .collect();
        assert_eq!(keys.len(), 18);
        match arm.as_str() {
            "legacy" => {
                run_refresh_development::<false>(&net, iterations, &full, a, small, b, &cold)
            }
            "tiled" => run_refresh_development::<true>(&net, iterations, &full, a, small, b, &cold),
            _ => panic!("unknown arm"),
        }
    }

    fn run_refresh_development<const TILE: bool>(
        net: &HalfKpNetwork,
        iterations: usize,
        full: &RefreshFixture,
        a: &RefreshFixture,
        small: &RefreshFixture,
        b: &RefreshFixture,
        cold: &[RefreshFixture],
    ) {
        use std::{
            hint::black_box,
            time::{Duration, Instant},
        };
        fn operation<const TILE: bool>(
            net: &HalfKpNetwork,
            state: &RefreshFixture,
            full: bool,
        ) -> i32 {
            let mut acc = [[0; HALF_DIMS]; 2];
            for perspective in PERSPECTIVES {
                let p = perspective.index();
                let (mailbox, hand) = (black_box(&state.mailbox), black_box(&state.hand));
                if full {
                    refresh_full_impl::<TILE>(
                        net,
                        perspective,
                        state.kings[p],
                        &mut acc[p],
                        mailbox,
                        hand,
                    );
                } else {
                    refresh_from_cache_impl::<TILE>(
                        net,
                        perspective,
                        state.kings[p],
                        &mut acc[p],
                        mailbox,
                        &planes_of(mailbox),
                        hand,
                    );
                }
            }
            let score = net.forward(black_box(&acc[0]), black_box(&acc[1]));
            black_box(&acc);
            black_box(score)
        }
        for mode in ["full", "cold", "warm2", "warm4"] {
            REFRESH_CACHE.with(|cell| *cell.borrow_mut() = None);
            // Each independent arm uses exactly the same prewarm A. This also
            // allocates the Finny cache outside all measured regions.
            black_box(operation::<TILE>(net, a, false));
            let mut checksum = 0i64;
            let (elapsed, operations) = if mode == "cold" {
                let mut elapsed = Duration::ZERO;
                for _ in 0..iterations {
                    REFRESH_CACHE.with(|cell| {
                        for entry in &mut cell.borrow_mut().as_mut().unwrap().entries {
                            entry.valid = false;
                        }
                    });
                    let start = Instant::now();
                    for state in cold {
                        checksum =
                            checksum.wrapping_add(i64::from(operation::<TILE>(net, state, false)));
                    }
                    elapsed += start.elapsed();
                }
                (elapsed, iterations * cold.len())
            } else {
                let start = Instant::now();
                for i in 0..iterations {
                    let changed = if mode == "warm2" { small } else { b };
                    let state = if mode == "full" {
                        full
                    } else if i % 2 == 0 {
                        changed
                    } else {
                        a
                    };
                    checksum = checksum.wrapping_add(i64::from(operation::<TILE>(
                        net,
                        state,
                        mode == "full",
                    )));
                }
                (start.elapsed(), iterations)
            };
            eprintln!(
                "refresh tile development tiled={TILE} mode={mode} seed=11 half_dims={HALF_DIMS} iterations={iterations} refresh_calls={} forward_calls={operations} elapsed_ns={} checksum={checksum} includes_forward=true",
                2 * operations,
                elapsed.as_nanos()
            );
        }
    }

    #[test]
    fn dense_and_pair_forms_give_the_same_output() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for seed in [1u64, 7, 42] {
            let net = HalfKpNetwork::random(seed);
            for round in 0..200 {
                // Accumulators beyond the clipping range on both sides, and
                // sparse ones (mostly clipped to zero).
                let spread = if round % 2 == 0 { 400 } else { 60 };
                let mut acc = || -> [i16; HALF_DIMS] {
                    std::array::from_fn(|_| (next() % (2 * spread + 1)) as i16 - spread as i16 + 20)
                };
                let (us, them) = (acc(), acc());
                assert_eq!(net.forward_dense(&us, &them), net.forward_pairs(&us, &them));
            }
            let zero = [0i16; HALF_DIMS];
            let full = [i16::MAX; HALF_DIMS];
            assert_eq!(
                net.forward_dense(&zero, &full),
                net.forward_pairs(&zero, &full)
            );
            assert_eq!(
                net.forward_dense(&full, &full),
                net.forward_pairs(&full, &full)
            );
        }
    }

    #[cfg(not(feature = "halfkp_l1_512"))]
    #[test]
    fn structural_hash_matches_published_halfkp_256x2_32_32_value() {
        assert_eq!(TRANSFORMER_HASH, 0x5D69_D7B8);
        assert_eq!(FILE_HASH, 0x3E5A_A6EE);
    }

    #[cfg(feature = "halfkp_l1_512")]
    #[test]
    fn structural_hash_follows_the_512_wide_feature_transformer() {
        assert_eq!(TRANSFORMER_HASH, (0x5D69_D5B9 ^ 1) ^ 1_024);
        assert_ne!(FILE_HASH, 0x3E5A_A6EE, "a 512 build must reject 256 files");
    }

    #[test]
    fn feature_indices_cover_the_declared_input_without_collision() {
        let mut seen = vec![false; INPUT_FEATURES];
        for king in 0..81u8 {
            for perspective in PERSPECTIVES {
                let mut hand_seen = std::collections::HashSet::new();
                for sq in 0..81u8 {
                    for kind in 0..PieceKind::COUNT as u8 {
                        let kind = PieceKind::from_u8(kind).unwrap();
                        for color in PERSPECTIVES {
                            if let Some(f) =
                                board_feature(Square(king), Square(sq), kind, color, perspective)
                            {
                                assert!(f < INPUT_FEATURES);
                                assert_eq!(
                                    f / PIECE_FEATURES,
                                    format_square(Square(king), perspective)
                                );
                                assert!(f % PIECE_FEATURES >= BOARD_BASE as usize);
                                seen[f] = true;
                            }
                        }
                    }
                }
                let limits = [18u8, 4, 4, 4, 4, 2, 2];
                for (k, &limit) in limits.iter().enumerate() {
                    for color in PERSPECTIVES {
                        for n in 1..=limit {
                            let kind = PieceKind::from_u8(k as u8).unwrap();
                            let f =
                                hand_feature(Square(king), kind, n, color, perspective).unwrap();
                            assert!(f % PIECE_FEATURES < BOARD_BASE as usize);
                            assert!(hand_seen.insert(f), "hand feature collision");
                            seen[f] = true;
                        }
                    }
                }
            }
        }
        // Everything except slot 0 and the 13 spare hand slots (each hand
        // block has one more slot than pieces, except the last enemy-rook one).
        let used = seen.iter().filter(|&&s| s).count();
        assert_eq!(used, 81 * (PIECE_FEATURES - 1 - 13));
    }

    #[test]
    fn bytes_round_trip_and_reject_malformed_files() {
        let bytes = NET.to_bytes();
        assert_eq!(bytes.len(), file_len(NET.architecture.len()));
        let parsed = HalfKpNetwork::from_bytes(&bytes).unwrap();
        assert!(parsed == *NET);

        let mut wrong_version = bytes.clone();
        wrong_version[0] ^= 1;
        assert!(HalfKpNetwork::from_bytes(&wrong_version).is_err());

        let mut wrong_hash = bytes.clone();
        wrong_hash[4] ^= 1;
        assert!(HalfKpNetwork::from_bytes(&wrong_hash).is_err());

        let arch_end = 12 + NET.architecture.len();
        let mut wrong_section = bytes.clone();
        wrong_section[arch_end] ^= 1;
        assert!(HalfKpNetwork::from_bytes(&wrong_section).is_err());

        assert!(HalfKpNetwork::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(HalfKpNetwork::from_bytes(&trailing).is_err());
    }

    #[test]
    fn biases_at_the_limit_load_and_cannot_overflow_a_layer_sum() {
        let bytes = NET.to_bytes();
        // The dense network is the file's tail.
        let out_bias = bytes.len() - HIDDEN - 4;
        let l2_bias = out_bias - HIDDEN * HIDDEN - 4 * HIDDEN;
        let l1_bias = l2_bias - HIDDEN * 2 * HALF_DIMS - 4 * HIDDEN;
        let patched = |at: usize, bias: i32, weight: i8| {
            let mut bytes = bytes.clone();
            bytes[at..at + 4].copy_from_slice(&bias.to_le_bytes());
            // Every weight of every dense layer, biases left as they are.
            let fill = weight as u8;
            bytes[l1_bias + 4 * HIDDEN..l2_bias].fill(fill);
            bytes[l2_bias + 4 * HIDDEN..out_bias].fill(fill);
            bytes[out_bias + 4..].fill(fill);
            HalfKpNetwork::from_bytes(&bytes)
        };
        let saturated = [i16::MAX; HALF_DIMS];
        for at in [l1_bias, l2_bias, out_bias] {
            for (bias, weight) in [(MAX_BIAS, i8::MAX), (-MAX_BIAS, i8::MIN)] {
                let net = patched(at, bias, weight).unwrap();
                // Test builds panic on integer overflow.
                assert_eq!(
                    net.forward_dense(&saturated, &saturated),
                    net.forward_pairs(&saturated, &saturated)
                );
            }
            for bias in [MAX_BIAS + 1, -MAX_BIAS - 1, i32::MIN, i32::MAX] {
                assert!(patched(at, bias, 0).is_err(), "bias {bias} at {at}");
            }
        }
    }

    #[test]
    fn small_contract_boundaries_cover_debug_features_headers_and_file_probe() {
        assert!(format!("{:?}", *NET).contains("HalfKpNetwork"));
        assert!(
            hand_feature(
                Square::from_shogi(5, 9),
                PieceKind::Fu,
                0,
                Color::Black,
                Color::Black,
            )
            .is_none()
        );
        assert!(
            hand_feature(
                Square::from_shogi(5, 9),
                PieceKind::Ou,
                1,
                Color::Black,
                Color::Black,
            )
            .is_none()
        );

        let mut oversized_header = Vec::new();
        oversized_header.extend_from_slice(&FILE_VERSION.to_le_bytes());
        oversized_header.extend_from_slice(&FILE_HASH.to_le_bytes());
        oversized_header.extend_from_slice(&((MAX_ARCHITECTURE_BYTES + 1) as u32).to_le_bytes());
        let error = HalfKpNetwork::from_bytes(&oversized_header).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert!(error.to_string().contains("too long"));

        let root = std::env::temp_dir().join(format!(
            "sekirei_halfkp_boundaries_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let short = root.join("short.bin");
        fs::write(&short, [0u8; 3]).unwrap();
        assert!(!is_halfkp_file(&short).unwrap());
        assert!(is_halfkp_file(&root).is_err());

        let mut default_acc = HalfKpAcc::default();
        assert!(default_acc.dirty.iter().all(|dirty| *dirty));
        default_acc.add_hand(&NET, PieceKind::Ou, 1, Color::Black);
        default_acc.remove_hand(&NET, PieceKind::Ou, 1, Color::Black);
        assert!(default_acc.dirty.iter().all(|dirty| *dirty));
        fs::remove_dir_all(root).unwrap();
    }

    fn acc_for(board: &sekirei_core::board::Board) -> HalfKpAcc {
        let mut acc = HalfKpAcc::new();
        acc.refresh(
            &NET,
            board.mailbox_for_eval(),
            &board.hand_counts_for_eval(),
        );
        acc
    }

    /// Rotating the board by 180 degrees and swapping colours (including the
    /// side to move) describes the same game from the other player's seat, so
    /// a shared-weight evaluator must return the identical score.
    #[test]
    fn colour_flipped_position_evaluates_identically() {
        let sfens = [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "ln1g3nl/1r2k1sb1/p1ppgpppp/1s2p4/1p7/2PP5/PPBSPPPPP/2G4R1/LN2KGSNL w Pp 1",
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
        ];
        for sfen in sfens {
            let board = sekirei_core::board::Board::from_sfen(sfen).unwrap();
            let flipped = sekirei_core::board::Board::from_sfen(&flip_sfen(sfen)).unwrap();
            let a = acc_for(&board).evaluate(&NET, board.side_to_move, 16);
            let b = acc_for(&flipped).evaluate(&NET, flipped.side_to_move, 16);
            assert_eq!(a, b, "{sfen}");
        }
    }

    fn flip_sfen(sfen: &str) -> String {
        let mut parts = sfen.split_whitespace();
        let board = parts.next().unwrap();
        let stm = parts.next().unwrap();
        let hand = parts.next().unwrap();
        let swap = |c: char| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c.to_ascii_uppercase()
            }
        };
        let rows: Vec<String> = board
            .split('/')
            .rev()
            .map(|row| {
                let mut tokens: Vec<String> = Vec::new();
                let mut promoted = false;
                for c in row.chars() {
                    if c == '+' {
                        promoted = true;
                    } else if c.is_ascii_digit() {
                        tokens.push(c.to_string());
                    } else {
                        let t = if promoted {
                            format!("+{}", swap(c))
                        } else {
                            swap(c).to_string()
                        };
                        tokens.push(t);
                        promoted = false;
                    }
                }
                tokens.reverse();
                tokens.concat()
            })
            .collect();
        let hand = if hand == "-" {
            hand.to_owned()
        } else {
            hand.chars()
                .map(|c| if c.is_ascii_digit() { c } else { swap(c) })
                .collect()
        };
        let stm = if stm == "b" { "w" } else { "b" };
        format!("{} {stm} {hand} 1", rows.join("/"))
    }
}
