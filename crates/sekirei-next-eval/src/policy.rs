//! Numbers for moves, as outputs of a move predictor.
//!
//! A move is a destination (81 squares seen by the mover) and one of 27 ways
//! to get there: ten directions of travel, the same ten with promotion, and
//! seven drops. How far a slider travels is not part of the label, because the
//! first piece found backwards along the direction is the only one that can
//! make the move. [`MOVES`] of the 2,187 labels can occur; they are numbered
//! without gaps, by destination and then by way.

use std::sync::LazyLock;

/// Number of labels that some legal move can have.
pub const MOVES: usize = 1496;

const WAYS: usize = 27;
const LABELS: usize = 81 * WAYS;

/// File and rank steps in token coordinates; the mover plays towards rank 0.
/// The last two are the knight's jumps.
const DIRECTIONS: [(i32, i32); 10] = [
    (0, -1),
    (1, -1),
    (-1, -1),
    (1, 0),
    (-1, 0),
    (0, 1),
    (1, 1),
    (-1, 1),
    (1, -2),
    (-1, -2),
];

fn way(from: usize, to: usize, promotes: bool) -> Option<usize> {
    if from >= 81 {
        return (from < 88 && !promotes).then_some(20 + from - 81);
    }
    let file = (to / 9) as i32 - (from / 9) as i32;
    let rank = (to % 9) as i32 - (from % 9) as i32;
    let direction = if file.abs() == 1 && rank == -2 {
        (file, rank)
    } else if (file == 0) != (rank == 0) || (file != 0 && file.abs() == rank.abs()) {
        (file.signum(), rank.signum())
    } else {
        return None;
    };
    let way = DIRECTIONS.iter().position(|&d| d == direction)?;
    Some(way + if promotes { 10 } else { 0 })
}

/// Whether some piece could make the move by its shape: it does not leave a
/// pawn, lance or knight without moves, and a promotion touches the zone.
fn possible(from: usize, to: usize, promotes: bool) -> bool {
    let rank = to % 9;
    if from >= 81 {
        return rank >= [1, 1, 2, 0, 0, 0, 0][from - 81];
    }
    if promotes {
        return rank < 3 || from % 9 < 3;
    }
    !(rank < 2 && way(from, to, false).is_some_and(|w| w >= 8))
}

static NUMBERS: LazyLock<Vec<Option<u16>>> = LazyLock::new(|| {
    let mut used = vec![false; LABELS];
    for code in 0..88 * 81 * 2 {
        let (from, to, promotes) = (code / 162, code / 2 % 81, code % 2 == 1);
        if let Some(way) = way(from, to, promotes)
            && possible(from, to, promotes)
        {
            used[to * WAYS + way] = true;
        }
    }
    let mut next = 0..;
    used.into_iter()
        .map(|u| if u { next.next() } else { None })
        .collect()
});

/// The number, below [`MOVES`], of a move given as
/// [`move_code`](crate::dataset::move_code). `None` if no piece moves so.
pub fn move_number(code: u16) -> Option<u16> {
    let code = usize::from(code);
    let (from, to, promotes) = (code / 162, code / 2 % 81, code % 2 == 1);
    let way = way(from, to, promotes)?;
    if !possible(from, to, promotes) {
        return None;
    }
    NUMBERS[to * WAYS + way]
}
