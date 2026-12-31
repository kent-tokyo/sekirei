//! A position as 95 tokens, schema `s95-v1`: 81 squares, then 14 hand counts.
//!
//! The side to move is always "own" and plays up the board. When White is to
//! move, the board is rotated by 180 degrees and the owners are swapped, so a
//! position and its colour-reversed twin have the same tokens. The original
//! side is not part of the tokens; [`Tokens::decode`] takes it back.
//!
//! | index | content | values |
//! |---|---|---|
//! | 0-80 | squares 1a, 1b, ..., 1i, 2a, ..., 9i: `(file - 1) * 9 + (rank - 1)` | 0 empty, 1-14 own piece, 15-28 opponent's |
//! | 81-87 | own hand: pawn, lance, knight, silver, gold, bishop, rook | the count |
//! | 88-94 | the opponent's hand, same order | the count |
//!
//! Pieces are numbered pawn, lance, knight, silver, gold, bishop, rook, king,
//! then promoted pawn, lance, knight, silver, bishop, rook.
//!
//! The tokens do not say how many moves were played or which positions were
//! repeated. A judgement that needs the history has to ask the engine.

use std::fmt;

use sekirei_types::color::Color;
use sekirei_types::piece::{Piece, PieceKind};
use sekirei_types::square::Square;

/// Name of the token layout. A change to the layout needs a new name.
pub const SCHEMA: &str = "s95-v1";

/// Number of tokens of a position.
pub const LEN: usize = 95;

const SQUARES: usize = 81;
const KINDS: usize = 14;

/// The kinds held in hand, in token order.
pub const HAND_KINDS: [PieceKind; 7] = [
    PieceKind::Fu,
    PieceKind::Kyou,
    PieceKind::Kei,
    PieceKind::Gin,
    PieceKind::Kin,
    PieceKind::Kaku,
    PieceKind::Hisha,
];

/// Most pieces of each hand kind that one side can hold.
pub const HAND_LIMITS: [u8; 7] = [18, 4, 4, 4, 4, 2, 2];

/// Piece kinds in token order: the kind of own token `i + 1`. Written out so
/// that the tokens do not depend on the values of the enum.
const TOKEN_KINDS: [PieceKind; KINDS] = [
    PieceKind::Fu,
    PieceKind::Kyou,
    PieceKind::Kei,
    PieceKind::Gin,
    PieceKind::Kin,
    PieceKind::Kaku,
    PieceKind::Hisha,
    PieceKind::Ou,
    PieceKind::Tokin,
    PieceKind::Narikyo,
    PieceKind::Narikei,
    PieceKind::Narigin,
    PieceKind::Uma,
    PieceKind::Ryu,
];

const fn kind_token(kind: PieceKind) -> u8 {
    match kind {
        PieceKind::Fu => 1,
        PieceKind::Kyou => 2,
        PieceKind::Kei => 3,
        PieceKind::Gin => 4,
        PieceKind::Kin => 5,
        PieceKind::Kaku => 6,
        PieceKind::Hisha => 7,
        PieceKind::Ou => 8,
        PieceKind::Tokin => 9,
        PieceKind::Narikyo => 10,
        PieceKind::Narikei => 11,
        PieceKind::Narigin => 12,
        PieceKind::Uma => 13,
        PieceKind::Ryu => 14,
    }
}

/// What the tokens are made from. The caller fills it from its own board.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Position {
    /// The side to move.
    pub side: Color,
    /// Pieces by [`Square::index`].
    pub board: [Option<Piece>; SQUARES],
    /// Hand counts by [`Color::index`], in the order of [`HAND_KINDS`].
    pub hands: [[u8; 7]; 2],
}

/// Why tokens were refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenError {
    /// The schema is not [`SCHEMA`].
    Schema(String),
    /// The number of tokens is not [`LEN`].
    Length(usize),
    /// A board token is above 28.
    Piece {
        /// Token index.
        index: usize,
        /// The refused token.
        token: u8,
    },
    /// More pieces in hand than [`HAND_LIMITS`] allows.
    Hand {
        /// Token index.
        index: usize,
        /// The refused count.
        count: u8,
    },
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schema(name) => write!(f, "unknown token schema {name:?}, expected {SCHEMA:?}"),
            Self::Length(n) => write!(f, "{n} tokens, expected {LEN}"),
            Self::Piece { index, token } => write!(f, "token {index}: no piece has ID {token}"),
            Self::Hand { index, count } => write!(f, "token {index}: {count} pieces in hand"),
        }
    }
}

impl std::error::Error for TokenError {}

/// Checked tokens of one position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tokens([u8; LEN]);

/// Token index of a square seen by `side`.
pub fn square_index(square: Square, side: Color) -> usize {
    let index = usize::from(square.file() - 1) * 9 + usize::from(square.rank() - 1);
    match side {
        Color::Black => index,
        Color::White => SQUARES - 1 - index,
    }
}

impl Tokens {
    /// The tokens of `position`. Fails only when a hand holds too many pieces.
    pub fn encode(position: &Position) -> Result<Self, TokenError> {
        let mut tokens = [0; LEN];
        for (i, piece) in (0..).zip(&position.board) {
            if let Some(piece) = piece {
                let owner = if piece.color == position.side {
                    0
                } else {
                    KINDS as u8
                };
                tokens[square_index(Square::from_index(i), position.side)] =
                    kind_token(piece.kind) + owner;
            }
        }
        let own = position.side.index();
        let theirs = position.side.flip().index();
        tokens[SQUARES..SQUARES + 7].copy_from_slice(&position.hands[own]);
        tokens[SQUARES + 7..].copy_from_slice(&position.hands[theirs]);
        Self::checked(tokens)
    }

    /// Tokens from outside, for example a data file, after checking the schema
    /// name, the length and every value. Nothing is rounded or clipped.
    pub fn from_slice(schema: &str, tokens: &[u8]) -> Result<Self, TokenError> {
        if schema != SCHEMA {
            return Err(TokenError::Schema(schema.to_owned()));
        }
        let tokens = tokens
            .try_into()
            .map_err(|_| TokenError::Length(tokens.len()))?;
        Self::checked(tokens)
    }

    fn checked(tokens: [u8; LEN]) -> Result<Self, TokenError> {
        for (index, &token) in tokens.iter().enumerate() {
            if index < SQUARES {
                if usize::from(token) > 2 * KINDS {
                    return Err(TokenError::Piece { index, token });
                }
            } else if token > HAND_LIMITS[(index - SQUARES) % 7] {
                return Err(TokenError::Hand {
                    index,
                    count: token,
                });
            }
        }
        Ok(Self(tokens))
    }

    /// The raw tokens.
    pub const fn as_array(&self) -> &[u8; LEN] {
        &self.0
    }

    /// The position these tokens came from, if `side` was to move.
    pub fn decode(&self, side: Color) -> Position {
        let mut board = [None; SQUARES];
        for (i, piece) in (0..).zip(&mut board) {
            let token = usize::from(self.0[square_index(Square::from_index(i), side)]);
            if token > 0 {
                let color = if token <= KINDS { side } else { side.flip() };
                *piece = Some(Piece::new(color, TOKEN_KINDS[(token - 1) % KINDS]));
            }
        }
        let mut hands = [[0; 7]; 2];
        hands[side.index()].copy_from_slice(&self.0[SQUARES..SQUARES + 7]);
        hands[side.flip().index()].copy_from_slice(&self.0[SQUARES + 7..]);
        Position { side, board, hands }
    }

    /// The left-right mirror image, for data augmentation. Applying it twice
    /// gives the original tokens back.
    pub fn mirrored(&self) -> Self {
        let mut tokens = self.0;
        for (index, token) in tokens[..SQUARES].iter_mut().enumerate() {
            *token = self.0[(8 - index / 9) * 9 + index % 9];
        }
        Self(tokens)
    }
}
