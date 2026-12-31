//! Sparse features of a legal move, seen by the side to move.
//!
//! Every board is turned so that the side to move plays up the board; a
//! position and its colour-swapped twin have the same features.

/// Unpromoted kinds, then the promoted ones, as in the tables below.
const LETTERS: &str = "PLNSGBRK";
const BISHOP: u8 = 5;
const ROOK: u8 = 6;
const KING: u8 = 7;
/// Added to the kind of an enemy piece.
const ENEMY: u8 = 14;
const EMPTY: u8 = 28;
const WALL: u8 = 29;

/// One more than the largest number of [`Board::placement`].
pub const PLACES: usize = EMPTY as usize * 81 + 2 * 7 * 4;

/// What an SFEN piece letter becomes when it promotes.
fn promoted(kind: u8) -> Option<u8> {
    Some(match kind {
        0..=3 => kind + 8,
        BISHOP => 12,
        ROOK => 13,
        _ => return None,
    })
}

/// What the numbers of [`Board::stand`] are. Files count from the right, ranks
/// from the own edge, and steps of a pawn from where it started.
pub const STAND: [&str; 16] = [
    "king file",
    "king rank",
    "guards beside the king",
    "pawn steps, right",
    "pawn steps, centre",
    "pawn steps, left",
    "rook file",
    "rook rank",
    "bishop reach",
    "bishops in hand",
    "pawns in hand",
    "other pieces in hand",
    "ranks of golds and silvers",
    "ranks of knights and lances",
    "attacks",
    "pawn steps, edges",
];

/// A move in turned coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Mv {
    /// `None` for a drop.
    from: Option<u8>,
    to: u8,
    /// Kind before the move.
    kind: u8,
    promote: bool,
}

/// A position, turned to the side to move.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Board {
    /// Rank times nine plus file, both from 0; file 0 is on the right.
    squares: [u8; 81],
    /// Own and enemy pieces in hand by kind.
    hands: [[u8; 7]; 2],
    /// Whether the board was turned around, so that moves must be too.
    turned: bool,
    /// Destination of the move that led here.
    last: Option<u8>,
    ply: u32,
}

fn square(file: u8, rank: u8) -> Option<u8> {
    let (file, rank) = (file.checked_sub(b'1')?, rank.checked_sub(b'a')?);
    (file < 9 && rank < 9).then_some(rank * 9 + file)
}

impl Board {
    /// Read an SFEN (with or without move number), the move that led to it if
    /// it is known, and the number of moves played.
    pub fn new(sfen: &str, last_move: Option<&str>, ply: u32) -> Option<Self> {
        let mut fields = sfen.split_whitespace();
        let mut squares = [EMPTY; 81];
        let mut rows = 0;
        let turned = {
            let mut rest = sfen.split_whitespace().skip(1);
            match rest.next()? {
                "b" => false,
                "w" => true,
                _ => return None,
            }
        };
        let own = |c: char| c.is_ascii_uppercase() != turned;
        let kind = |c: char| LETTERS.find(c.to_ascii_uppercase()).map(|i| i as u8);
        for (rank, row) in fields.next()?.split('/').enumerate() {
            let mut file = 9usize;
            let mut plus = false;
            for c in row.chars() {
                if let Some(n) = c.to_digit(10) {
                    file = file.checked_sub(n as usize)?;
                } else if c == '+' {
                    plus = true;
                } else {
                    file = file.checked_sub(1)?;
                    let mut piece = kind(c)?;
                    if std::mem::take(&mut plus) {
                        piece = promoted(piece)?;
                    }
                    let at = rank * 9 + file;
                    let at = if turned { 80usize.checked_sub(at)? } else { at };
                    *squares.get_mut(at)? = piece + if own(c) { 0 } else { ENEMY };
                }
            }
            if file != 0 {
                return None;
            }
            rows += 1;
        }
        if rows != 9 {
            return None;
        }
        let mut hands = [[0; 7]; 2];
        let mut count = 0u8;
        for c in fields.nth(1)?.chars().filter(|&c| c != '-') {
            if let Some(n) = c.to_digit(10) {
                count = count.checked_mul(10)?.checked_add(n as u8)?;
            } else {
                let kind = kind(c).filter(|&k| k < KING)?;
                hands[usize::from(!own(c))][usize::from(kind)] = count.max(1);
                count = 0;
            }
        }
        let mut board = Self {
            squares,
            hands,
            turned,
            last: None,
            ply,
        };
        if let Some(usi) = last_move {
            let b = usi.as_bytes();
            board.last = Some(board.turn(square(*b.get(2)?, *b.get(3)?)?));
        }
        Some(board)
    }

    /// Append where every piece stands and what is in hand, as numbers below
    /// [`PLACES`].
    pub fn placement(&self, out: &mut Vec<u32>) {
        for (at, &piece) in self.squares.iter().enumerate() {
            if piece < EMPTY {
                out.push(u32::from(piece) * 81 + at as u32);
            }
        }
        for (side, hand) in self.hands.iter().enumerate() {
            for (kind, &count) in hand.iter().enumerate() {
                let first = u32::from(EMPTY) * 81 + (side * 7 + kind) as u32 * 4;
                out.extend((0..u32::from(count.min(4))).map(|n| first + n));
            }
        }
    }

    /// The setup of the side to move in plain numbers; see [`STAND`].
    pub fn stand(&self) -> [f64; STAND.len()] {
        let mut stand = [0.0; STAND.len()];
        let king = self.king(0);
        for at in 0..81u8 {
            let piece = self.squares[usize::from(at)];
            if piece >= ENEMY {
                continue;
            }
            let (file, up) = (at % 9, f64::from(8 - at / 9));
            self.attacks(at, |_| stand[14] += 1.0);
            match piece {
                0 => {
                    let wing = if file < 3 {
                        3
                    } else {
                        4 + usize::from(file > 5)
                    };
                    stand[wing] += up - 2.0;
                    if file == 0 || file == 8 {
                        stand[15] += up - 2.0;
                    }
                }
                1 | 2 => stand[13] += up,
                KING => (stand[0], stand[1]) = (f64::from(file), up),
                ROOK | 13 => (stand[6], stand[7]) = (f64::from(file), up),
                BISHOP | 12 => self.attacks(at, |_| stand[8] += 1.0),
                _ => {
                    stand[12] += up;
                    if king.is_some_and(|king| distance(at, king) <= 2) {
                        stand[2] += 1.0;
                    }
                }
            }
        }
        let hand = self.hands[0].map(f64::from);
        stand[9] = hand[5];
        stand[10] = hand[0];
        stand[11] = hand[1..5].iter().sum();
        stand
    }

    /// [`Board::stand`] after an own move, before the enemy replies.
    pub fn stand_after(&self, mv: Mv) -> [f64; STAND.len()] {
        let mut next = self.after(mv);
        if mv.from.is_none() {
            let count = &mut next.hands[0][usize::from(mv.kind)];
            *count = count.saturating_sub(1);
        }
        let captured = self.squares[usize::from(mv.to)];
        if (ENEMY..EMPTY).contains(&captured) {
            // A promoted piece comes to hand as what it was.
            let kind = match captured - ENEMY {
                kind @ 8..=11 => kind - 8,
                12 => BISHOP,
                13 => ROOK,
                kind => kind,
            };
            if kind < KING {
                next.hands[0][usize::from(kind)] += 1;
            }
        }
        next.stand()
    }

    fn turn(&self, square: u8) -> u8 {
        if self.turned { 80 - square } else { square }
    }

    /// Read a USI move of the side to move. Its legality is not checked.
    pub fn parse(&self, usi: &str) -> Option<Mv> {
        let b = usi.as_bytes();
        let to = self.turn(square(*b.get(2)?, *b.get(3)?)?);
        if b[1] == b'*' {
            let kind = LETTERS.find(char::from(b[0])).filter(|&k| k < 7)? as u8;
            return (b.len() == 4).then_some(Mv {
                from: None,
                to,
                kind,
                promote: false,
            });
        }
        let from = self.turn(square(b[0], b[1])?);
        let kind = self.squares[usize::from(from)];
        let promote = match &b[4..] {
            [] => false,
            b"+" => true,
            _ => return None,
        };
        (kind < ENEMY && (!promote || promoted(kind).is_some())).then_some(Mv {
            from: Some(from),
            to,
            kind,
            promote,
        })
    }

    fn at(&self, rank: i8, file: i8) -> u8 {
        if (0..9).contains(&rank) && (0..9).contains(&file) {
            self.squares[(rank * 9 + file) as usize]
        } else {
            WALL
        }
    }

    fn king(&self, side: u8) -> Option<u8> {
        let at = self.squares.iter().position(|&p| p == KING + side)?;
        Some(at as u8)
    }

    /// Call `visit` with every square the piece on `from` attacks.
    fn attacks(&self, from: u8, mut visit: impl FnMut(u8)) {
        let piece = self.squares[usize::from(from)];
        if piece >= EMPTY {
            return;
        }
        let (kind, forward) = if piece < ENEMY {
            (piece, 1)
        } else {
            (piece - ENEMY, -1)
        };
        let (steps, slides) = REACH[usize::from(kind)];
        let (rank, file) = ((from / 9) as i8, (from % 9) as i8);
        for &(dr, df) in steps {
            let (r, f) = (rank + dr * forward, file + df * forward);
            if self.at(r, f) != WALL {
                visit((r * 9 + f) as u8);
            }
        }
        for &(dr, df) in slides {
            let (mut r, mut f) = (rank + dr * forward, file + df * forward);
            while self.at(r, f) != WALL {
                visit((r * 9 + f) as u8);
                if self.at(r, f) != EMPTY {
                    break;
                }
                (r, f) = (r + dr * forward, f + df * forward);
            }
        }
    }

    fn after(&self, mv: Mv) -> Self {
        let mut next = self.clone();
        if let Some(from) = mv.from {
            next.squares[usize::from(from)] = EMPTY;
        }
        next.squares[usize::from(mv.to)] = mv.arrives();
        next
    }

    /// Squares the own bishop (or horse) and rook (or dragon) reach.
    fn range(&self) -> [i32; 2] {
        let mut range = [0; 2];
        for at in 0..81u8 {
            let slot = match self.squares[usize::from(at)] {
                BISHOP | 12 => 0,
                ROOK | 13 => 1,
                _ => continue,
            };
            self.attacks(at, |_| range[slot] += 1);
        }
        range
    }
}

impl Mv {
    fn arrives(self) -> u8 {
        if self.promote {
            promoted(self.kind).unwrap_or(self.kind)
        } else {
            self.kind
        }
    }

    /// Kind of the piece, whether it is dropped, and the ninth of the board it
    /// goes to, as a number below [`CLASSES`].
    pub fn class(self) -> usize {
        let ninth = self.to / 27 * 3 + self.to % 9 / 3;
        self.mover() as usize * 9 + usize::from(ninth)
    }

    /// Kind of a moved piece, or 14 plus the kind of a dropped one.
    fn mover(self) -> u32 {
        u32::from(self.kind) + if self.from.is_none() { 14 } else { 0 }
    }
}

type Reach = (&'static [(i8, i8)], &'static [(i8, i8)]);
const GOLD: Reach = (&[(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0)], &[]);
const DIAGONAL: [(i8, i8); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
const STRAIGHT: [(i8, i8); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];
const AROUND: [(i8, i8); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];
/// Single steps and slides of each kind, up being a lower rank.
const REACH: [Reach; 14] = [
    (&[(-1, 0)], &[]),
    (&[], &[(-1, 0)]),
    (&[(-2, -1), (-2, 1)], &[]),
    (&[(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 1)], &[]),
    GOLD,
    (&[], &DIAGONAL),
    (&[], &STRAIGHT),
    (&AROUND, &[]),
    GOLD,
    GOLD,
    GOLD,
    GOLD,
    (&STRAIGHT, &DIAGONAL),
    (&DIAGONAL, &STRAIGHT),
];

/// Groups of features, cheapest first. A model names the ones it uses.
pub mod group {
    /// The move itself: kind, squares, promotion, capture.
    pub const MOVE: u8 = 1;
    /// Where it goes relative to both kings.
    pub const KINGS: u8 = 2;
    /// Pieces around both squares.
    pub const LOCAL: u8 = 4;
    /// Attacks, checks, range of the big pieces, guards of the king.
    pub const TACTICS: u8 = 8;
    /// Move number, both rooks' files, bishops in hand.
    pub const PLAN: u8 = 16;
    /// The enemy's last move.
    pub const REPLY: u8 = 32;
    /// Place of the move in the order given to the model.
    pub const ORDER: u8 = 64;
    /// All of them.
    pub const ALL: u8 = 127;
}

const MOVERS: u32 = 21;
const DELTA: u32 = 17 * 17;
/// One more than the largest number of [`Mv::class`].
pub const CLASSES: usize = MOVERS as usize * 9;
/// First index of each table, in the order they are used in `extract`.
const TABLES: [u32; 20] = [
    MOVERS * 81,      // mover, to
    14 * 81,          // kind, from
    2 * 14,           // promotes, or could and does not
    14 * 14,          // captured, kind
    MOVERS * DELTA,   // to - own king
    MOVERS * DELTA,   // to - enemy king
    MOVERS * 8 * 30,  // around to
    14 * 8 * 30,      // around from
    MOVERS * 9,       // attackers and defenders of to
    14 * 9,           // attackers and defenders of from
    MOVERS,           // check
    2 * 7,            // change of range
    MOVERS * 5 * 3,   // guards of the king, distance to it
    4 * MOVERS * 81,  // move number, mover, to
    10 * MOVERS * 81, // own rook's file, mover, to
    10 * MOVERS * 81, // enemy rook's file, mover, to
    4 * MOVERS * 81,  // bishops in hand, mover, to
    MOVERS * DELTA,   // to - last destination
    14 * MOVERS * 81, // kind that moved last, mover, to
    24,               // place in the order
];

/// Number of features.
pub const SIZE: usize = {
    let mut sum = 0;
    let mut i = 0;
    while i < TABLES.len() {
        sum += TABLES[i];
        i += 1;
    }
    sum as usize
};

/// Writes the features of one move, table by table.
struct Tables<'a> {
    out: &'a mut Vec<u32>,
    base: u32,
    next: usize,
}

impl Tables<'_> {
    fn add(&mut self, index: u32) {
        debug_assert!(index < TABLES[self.next]);
        self.out.push(self.base + index);
    }

    fn close(&mut self) {
        self.base += TABLES[self.next];
        self.next += 1;
    }

    /// The whole table: one feature or none.
    fn put(&mut self, index: Option<u32>) {
        if let Some(index) = index {
            self.add(index);
        }
        self.close();
    }
}

/// What all moves of a position share.
pub struct Context<'a> {
    board: &'a Board,
    groups: u8,
    kings: [Option<u8>; 2],
    /// Own and enemy attackers of each square.
    attackers: [[u8; 81]; 2],
    range: [i32; 2],
    guards: u32,
    /// File of the own and of the enemy rook, 9 when there is none.
    rooks: [u32; 2],
}

fn delta(to: u8, from: u8) -> u32 {
    let rank = to / 9 + 8 - from / 9;
    let file = to % 9 + 8 - from % 9;
    u32::from(rank) * 17 + u32::from(file)
}

fn distance(a: u8, b: u8) -> u8 {
    (a / 9).abs_diff(b / 9).max((a % 9).abs_diff(b % 9))
}

impl<'a> Context<'a> {
    /// Prepare the given groups for the moves of `board`.
    pub fn new(board: &'a Board, groups: u8) -> Self {
        let kings = [board.king(0), board.king(ENEMY)];
        let mut attackers = [[0; 81]; 2];
        let mut guards = 0;
        let mut rooks = [9; 2];
        for at in 0..81u8 {
            let piece = board.squares[usize::from(at)];
            if piece == EMPTY {
                continue;
            }
            let side = usize::from(piece >= ENEMY);
            let kind = piece % ENEMY;
            if kind == ROOK || kind == 13 {
                rooks[side] = u32::from(at % 9);
            }
            if groups & group::TACTICS != 0 {
                board.attacks(at, |to| attackers[side][usize::from(to)] += 1);
                // Silvers and golds beside the king.
                if side == 0
                    && matches!(kind, 3 | 4)
                    && kings[0].is_some_and(|king| distance(at, king) <= 2)
                {
                    guards += 1;
                }
            }
        }
        let range = if groups & group::TACTICS != 0 {
            board.range()
        } else {
            [0; 2]
        };
        Self {
            board,
            groups,
            kings,
            attackers,
            range,
            guards,
            rooks,
        }
    }

    /// Append the features of `mv`, which stands at `place` in the order given
    /// to the model.
    pub fn extract(&self, mv: Mv, place: usize, out: &mut Vec<u32>) {
        let board = self.board;
        let mover = mv.mover();
        let kind = u32::from(mv.kind);
        let to = u32::from(mv.to);
        let mover_to = mover * 81 + to;
        let mut tables = Tables {
            out,
            base: 0,
            next: 0,
        };
        let on = |g: u8| self.groups & g != 0;

        let captured = board.squares[usize::from(mv.to)];
        let near_end = mv.to < 27 || mv.from.is_some_and(|from| from < 27);
        let could = mv.from.is_some() && near_end && promoted(mv.kind).is_some();
        let m = on(group::MOVE);
        tables.put(m.then_some(mover_to));
        tables.put(mv.from.filter(|_| m).map(|f| kind * 81 + u32::from(f)));
        tables.put((m && could).then_some(kind + if mv.promote { 0 } else { 14 }));
        tables.put(
            (m && (ENEMY..EMPTY).contains(&captured))
                .then(|| u32::from(captured - ENEMY) * 14 + kind),
        );

        for king in self.kings {
            tables.put(
                king.filter(|_| on(group::KINGS))
                    .map(|king| mover * DELTA + delta(mv.to, king)),
            );
        }

        for (square, row) in [(Some(mv.to), mover), (mv.from, kind)] {
            if let Some(square) = square.filter(|_| on(group::LOCAL)) {
                let (rank, file) = ((square / 9) as i8, (square % 9) as i8);
                for (i, (dr, df)) in AROUND.iter().enumerate() {
                    let near = u32::from(board.at(rank + dr, file + df));
                    tables.add((row * 8 + i as u32) * 30 + near);
                }
            }
            tables.close();
        }

        let t = on(group::TACTICS);
        let balance = |square: u8, minus: u8| {
            let own = self.attackers[0][usize::from(square)].saturating_sub(minus);
            let enemy = self.attackers[1][usize::from(square)];
            u32::from(enemy.min(2)) * 3 + u32::from(own.min(2))
        };
        // The moved piece itself does not defend its destination.
        tables.put(t.then(|| mover * 9 + balance(mv.to, u8::from(mv.from.is_some()))));
        tables.put(mv.from.filter(|_| t).map(|f| kind * 9 + balance(f, 0)));
        let next = t.then(|| board.after(mv));
        let check = next.as_ref().is_some_and(|next| {
            let mut check = false;
            next.attacks(mv.to, |at| check |= Some(at) == self.kings[1]);
            check
        });
        tables.put(check.then_some(mover));
        let change = next.map(|next| {
            let after = next.range();
            [0, 1].map(|i| (after[i] - self.range[i]).clamp(-3, 3) + 3)
        });
        // Only the larger change of the two pieces.
        tables.put(change.map(|[bishop, rook]| {
            if (bishop - 3).abs() > (rook - 3).abs() {
                bishop as u32
            } else {
                7 + rook as u32
            }
        }));
        tables.put(self.kings[0].filter(|_| t).map(|king| {
            let far = u32::from(distance(mv.to, king).div_ceil(2).clamp(1, 3)) - 1;
            (mover * 5 + self.guards.min(4)) * 3 + far
        }));

        let p = on(group::PLAN);
        tables.put(p.then(|| (board.ply / 10).min(3) * MOVERS * 81 + mover_to));
        for rook in self.rooks {
            tables.put(p.then(|| rook * MOVERS * 81 + mover_to));
        }
        let bishop = |side: usize| u32::from(board.hands[side][usize::from(BISHOP)] > 0);
        tables.put(p.then(|| (bishop(0) * 2 + bishop(1)) * MOVERS * 81 + mover_to));

        let last = board.last.filter(|_| on(group::REPLY));
        tables.put(last.map(|last| mover * DELTA + delta(mv.to, last)));
        tables.put(last.and_then(|last| {
            let piece = board.squares[usize::from(last)];
            let moved = (ENEMY..EMPTY).contains(&piece).then(|| piece - ENEMY)?;
            Some(u32::from(moved) * MOVERS * 81 + mover_to)
        }));

        tables.put(on(group::ORDER).then(|| place.min(23) as u32));
    }
}
