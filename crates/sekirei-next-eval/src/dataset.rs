//! Teacher records for a Transformer: tokens with the search's score, the game
//! result and the chosen move, in a fixed-size binary form (`s95-v1`, record
//! version 1).
//!
//! A file is [`MAGIC`] followed by records of [`RECORD_BYTES`] bytes, little
//! endian:
//!
//! | offset | type | content |
//! |---|---|---|
//! | 0 | `u8` x 95 | tokens, seen by the side to move |
//! | 95 | `u8` | original side to move (0 Black, 1 White) |
//! | 96 | `i8` | game result for the side to move (1, 0, -1) |
//! | 97 | `u8` | flags, see [`SHARED`] |
//! | 98 | `i16` | search score for the side to move, centipawns |
//! | 100 | `u16` | plies played before the position |
//! | 102 | `u16` | the searched best move, see [`move_code`] |
//! | 104 | `u32` | number of the game in the report's list |
//! | 108 | `u64` | position key, the same for the mirror image, see [`position_key`] |

use sekirei_types::color::Color;
use sekirei_types::mv::Move;

use crate::tokenizer::{HAND_KINDS, LEN, SCHEMA, TokenError, Tokens, square_index};

/// First bytes of a record file.
pub const MAGIC: &[u8; 8] = b"SKS95R1\n";

/// Size of one record.
pub const RECORD_BYTES: usize = 116;

/// Flag of a validation record whose position, or its mirror image, also
/// occurs in the training records.
pub const SHARED: u8 = 1;

/// One teacher record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    /// The position.
    pub tokens: Tokens,
    /// The side to move before the position was normalised.
    pub side: Color,
    /// Game result for the side to move: 1 win, 0 draw, -1 loss.
    pub result: i8,
    /// [`SHARED`] or 0.
    pub flags: u8,
    /// Search score for the side to move.
    pub score: i16,
    /// Plies played before the position.
    pub ply: u16,
    /// [`move_code`] of the searched best move.
    pub best: u16,
    /// Number of the game.
    pub game: u32,
}

/// Why bytes are not a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordError {
    /// The tokens were refused.
    Tokens(TokenError),
    /// The named field holds a value that is never written.
    Field(&'static str),
}

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tokens(e) => write!(f, "{e}"),
            Self::Field(name) => write!(f, "bad {name}"),
        }
    }
}

impl std::error::Error for RecordError {}

/// A move seen by `side`, the mover: `(from * 81 + to) * 2 + promotes`. `from`
/// and `to` are token indices; a drop has its own hand's token (81-87) as
/// `from`.
pub fn move_code(m: Move, side: Color) -> u16 {
    let from = match m.from {
        Some(from) => square_index(from, side),
        None => {
            81 + HAND_KINDS
                .iter()
                .take_while(|&&k| k != m.piece_kind)
                .count()
        }
    };
    ((from * 81 + square_index(m.to, side)) * 2 + usize::from(m.promote)) as u16
}

/// A 64-bit key of the position, equal for its mirror image and for the
/// colour-reversed twin (whose tokens are the same). Not the engine's hash.
pub fn position_key(tokens: &Tokens) -> u64 {
    let mirrored = tokens.mirrored();
    let smaller = tokens.as_array().min(mirrored.as_array());
    // FNV-1a with a final mix.
    let hash = smaller.iter().fold(0xcbf2_9ce4_8422_2325, |h: u64, &t| {
        (h ^ u64::from(t)).wrapping_mul(0x0100_0000_01b3)
    });
    let mixed = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed ^ (mixed >> 31)
}

impl Record {
    /// The bytes written to a record file.
    pub fn to_bytes(&self) -> [u8; RECORD_BYTES] {
        let mut out = [0; RECORD_BYTES];
        out[..LEN].copy_from_slice(self.tokens.as_array());
        out[95] = self.side.index() as u8;
        out[96] = self.result as u8;
        out[97] = self.flags;
        out[98..100].copy_from_slice(&self.score.to_le_bytes());
        out[100..102].copy_from_slice(&self.ply.to_le_bytes());
        out[102..104].copy_from_slice(&self.best.to_le_bytes());
        out[104..108].copy_from_slice(&self.game.to_le_bytes());
        out[108..].copy_from_slice(&position_key(&self.tokens).to_le_bytes());
        out
    }

    /// Reads one record and checks every field that has a limited range.
    pub fn from_bytes(bytes: &[u8; RECORD_BYTES]) -> Result<Self, RecordError> {
        let two = |at: usize| [bytes[at], bytes[at + 1]];
        let tokens = Tokens::from_slice(SCHEMA, &bytes[..LEN]).map_err(RecordError::Tokens)?;
        let side = match bytes[95] {
            0 => Color::Black,
            1 => Color::White,
            _ => return Err(RecordError::Field("side")),
        };
        let record = Self {
            tokens,
            side,
            result: bytes[96] as i8,
            flags: bytes[97],
            score: i16::from_le_bytes(two(98)),
            ply: u16::from_le_bytes(two(100)),
            best: u16::from_le_bytes(two(102)),
            game: u32::from_le_bytes([bytes[104], bytes[105], bytes[106], bytes[107]]),
        };
        if !(-1..=1).contains(&record.result) {
            return Err(RecordError::Field("result"));
        }
        if record.flags > SHARED {
            return Err(RecordError::Field("flags"));
        }
        if record.best >= 88 * 81 * 2 {
            return Err(RecordError::Field("move"));
        }
        // Covers the key, too.
        if record.to_bytes() != *bytes {
            return Err(RecordError::Field("key"));
        }
        Ok(record)
    }
}
