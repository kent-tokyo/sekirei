//! Coarse opening types, read from positions alone.
//!
//! The rules only look at where each rook lives. Whatever they do not settle
//! stays [`Style::Unknown`].

use serde::{Deserialize, Serialize};

/// How one side uses its rook.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Style {
    /// Static rook (居飛車).
    Static,
    /// Ranging rook (振り飛車).
    Ranging,
    /// Not settled.
    Unknown,
}

/// The pairing of both styles.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Opening {
    /// Both sides play static rook (相居飛車).
    BothStatic,
    /// One static, one ranging (対抗形).
    Opposed,
    /// Both sides play ranging rook (相振り飛車).
    BothRanging,
    /// At least one side is not settled.
    Unknown,
}

/// What can be read off one position.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Shape {
    /// Style of Black and of White.
    pub styles: [Style; 2],
    /// Both sides hold a bishop.
    pub bishops_traded: bool,
    /// Pieces in both hands together.
    pub in_hand: u32,
}

/// Squares of an SFEN board, `[rank][file from the right]`, with the `+` of
/// promoted pieces kept.
fn squares(board: &str) -> Option<Vec<Vec<String>>> {
    let ranks: Vec<Vec<String>> = board
        .split('/')
        .map(|rank| {
            let mut row = Vec::new();
            let mut promoted = false;
            for c in rank.chars() {
                if let Some(empty) = c.to_digit(10) {
                    row.extend((0..empty).map(|_| String::new()));
                } else if c == '+' {
                    promoted = true;
                } else {
                    row.push(format!("{}{c}", if promoted { "+" } else { "" }));
                    promoted = false;
                }
            }
            row.reverse();
            row
        })
        .collect();
    (ranks.len() == 9 && ranks.iter().all(|row| row.len() == 9)).then_some(ranks)
}

/// `board` seen by the side to classify: rank 8 is its back rank and file
/// index 1 the file its rook starts on.
fn style(board: &[Vec<String>], rook: &str, pawn: &str) -> Style {
    let mut at = None;
    for (rank, row) in board.iter().enumerate() {
        for (file, piece) in row.iter().enumerate() {
            if piece == rook && at.replace((rank, file)).is_some() {
                return Style::Unknown;
            }
        }
    }
    let Some((rank, file)) = at else {
        return Style::Unknown;
    };
    if file >= 4 {
        // A rook that swings across an open rank is no longer an opening.
        return if rank >= 6 {
            Style::Ranging
        } else {
            Style::Unknown
        };
    }
    let pawn_at_home = (5..=6).any(|rank| board[rank][1] == pawn);
    if file != 1 || !pawn_at_home {
        Style::Static
    } else {
        Style::Unknown
    }
}

/// Read an SFEN, with or without its move number.
pub fn shape(sfen: &str) -> Option<Shape> {
    let mut fields = sfen.split_whitespace();
    let board = squares(fields.next()?)?;
    let hands = fields.nth(1)?;
    let turned: Vec<Vec<String>> = board
        .iter()
        .rev()
        .map(|row| row.iter().rev().cloned().collect())
        .collect();
    let mut in_hand = 0;
    let mut count = 0;
    for c in hands.chars() {
        if let Some(digit) = c.to_digit(10) {
            count = 10 * count + digit;
        } else if c != '-' {
            in_hand += count.max(1);
            count = 0;
        }
    }
    Some(Shape {
        styles: [style(&board, "R", "P"), style(&turned, "r", "p")],
        bishops_traded: hands.contains('B') && hands.contains('b'),
        in_hand,
    })
}

/// The type of an opening from its consecutive positions: each side counts
/// with the last style that was settled.
pub fn opening<'a>(sfens: impl IntoIterator<Item = &'a str>) -> Opening {
    let mut last = [Style::Unknown; 2];
    for shape in sfens.into_iter().filter_map(shape) {
        for (last, now) in last.iter_mut().zip(shape.styles) {
            if now != Style::Unknown {
                *last = now;
            }
        }
    }
    match last {
        [Style::Static, Style::Static] => Opening::BothStatic,
        [Style::Ranging, Style::Ranging] => Opening::BothRanging,
        [Style::Static, Style::Ranging] | [Style::Ranging, Style::Static] => Opening::Opposed,
        _ => Opening::Unknown,
    }
}
