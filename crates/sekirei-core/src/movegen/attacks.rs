//! Attack detection and check tests.

use super::*;

// ---- Attack detection ----

/// Returns true if `sq` is attacked by any piece belonging to `by`
pub fn is_attacked(board: &Board, sq: Square, by: Color) -> bool {
    is_attacked_with_occupancy(board, sq, by, board.occ())
}

#[inline]
pub(super) fn is_attacked_with_occupancy(
    board: &Board,
    sq: Square,
    by: Color,
    occupied: Bitboard,
) -> bool {
    let square_index = sq.index() as usize;
    let reverse_color = by.flip().index();

    let step_attackers = (PAWN_ATTACKS[reverse_color][square_index]
        & board.pieces(by, PieceKind::Fu))
        | (KNIGHT_ATTACKS[reverse_color][square_index] & board.pieces(by, PieceKind::Kei))
        | (SILVER_ATTACKS[reverse_color][square_index] & board.pieces(by, PieceKind::Gin))
        | (GOLD_ATTACKS[reverse_color][square_index] & board.gold_like(by))
        | (ORTHOGONAL_STEP_ATTACKS[square_index] & board.pieces(by, PieceKind::Uma))
        | (DIAGONAL_STEP_ATTACKS[square_index] & board.pieces(by, PieceKind::Ryu))
        | (KING_ATTACKS[square_index] & board.pieces(by, PieceKind::Ou));
    if !step_attackers.is_empty() {
        return true;
    }

    // Once the opponent has no sliding piece, the step-piece result is
    // complete. This is especially common in the endgame and avoids probing
    // all eight ray tables for every king destination.
    let lances = board.pieces(by, PieceKind::Kyou);
    let bishop_sliders = board.bishop_sliders(by);
    let rook_sliders = board.rook_sliders(by);
    if lances.is_empty() && bishop_sliders.is_empty() && rook_sliders.is_empty() {
        return false;
    }

    // A king destination only needs the first occupied square on each ray.
    // Inspecting that square avoids materializing a full sliding-attack mask
    // for every candidate destination.
    let lance_direction = match by {
        Color::Black => 1,
        Color::White => 0,
    };
    if !(RAY_ATTACKS[lance_direction][square_index] & lances).is_empty()
        && first_slider_attacker(board, sq, by, occupied, lance_direction, true)
    {
        return true;
    }

    // Bishop / Uma: diagonal sliding
    for (direction_index, _) in RAY_ATTACKS.iter().enumerate().skip(4) {
        if !(RAY_ATTACKS[direction_index][square_index] & bishop_sliders).is_empty()
            && first_slider_attacker(board, sq, by, occupied, direction_index, false)
        {
            return true;
        }
    }
    // Rook / Ryu: orthogonal sliding
    for (direction_index, _) in RAY_ATTACKS.iter().enumerate().take(4) {
        if !(RAY_ATTACKS[direction_index][square_index] & rook_sliders).is_empty()
            && first_slider_attacker(board, sq, by, occupied, direction_index, false)
        {
            return true;
        }
    }
    false
}

#[inline(always)]
pub(super) fn first_slider_attacker(
    board: &Board,
    sq: Square,
    by: Color,
    occupied: Bitboard,
    direction_index: usize,
    lance_only: bool,
) -> bool {
    let Some(first) = first_blocker_on_ray_index(sq, occupied, direction_index) else {
        return false;
    };
    let blocker = Bitboard::from_square(first);
    if lance_only {
        return !(blocker & board.pieces(by, PieceKind::Kyou)).is_empty();
    }
    if direction_index >= 4 {
        !(blocker & board.bishop_sliders(by)).is_empty()
    } else {
        !(blocker & board.rook_sliders(by)).is_empty()
    }
}

/// Whether `m` (not yet played, `board.side_to_move` moving) attacks the
/// enemy king directly from its destination. Discovered checks are not
/// detected. Cheap enough to call on every pruning candidate.
pub fn move_gives_direct_check(board: &Board, m: Move) -> bool {
    let us = board.side_to_move;
    let them = us.flip();
    let Some(ksq) = board.king_square(them) else {
        return false;
    };
    let kind = if m.promote {
        m.piece_kind.promoted()
    } else {
        m.piece_kind
    };
    let ki = ksq.index() as usize;
    let rc = them.index();
    let to = Bitboard::from_square(m.to);
    let step = match kind {
        PieceKind::Fu => PAWN_ATTACKS[rc][ki],
        PieceKind::Kei => KNIGHT_ATTACKS[rc][ki],
        PieceKind::Gin => SILVER_ATTACKS[rc][ki],
        PieceKind::Kin
        | PieceKind::Tokin
        | PieceKind::Narikyo
        | PieceKind::Narikei
        | PieceKind::Narigin => GOLD_ATTACKS[rc][ki],
        PieceKind::Uma => ORTHOGONAL_STEP_ATTACKS[ki],
        PieceKind::Ryu => DIAGONAL_STEP_ATTACKS[ki],
        PieceKind::Ou | PieceKind::Kyou | PieceKind::Kaku | PieceKind::Hisha => Bitboard::EMPTY,
    };
    if !(step & to).is_empty() {
        return true;
    }
    let dirs: &[usize] = match kind {
        PieceKind::Kyou => {
            if us == Color::Black {
                &[0]
            } else {
                &[1]
            }
        }
        PieceKind::Kaku | PieceKind::Uma => &[4, 5, 6, 7],
        PieceKind::Hisha | PieceKind::Ryu => &[0, 1, 2, 3],
        _ => return false,
    };
    let mut occupied = board.occ();
    if let Some(from) = m.from {
        occupied &= !Bitboard::from_square(from);
    }
    dirs.iter().any(|&d| {
        !(RAY_ATTACKS[d][m.to.index() as usize] & Bitboard::from_square(ksq)).is_empty()
            && first_blocker_on_ray_index(m.to, occupied, d) == Some(ksq)
    })
}

/// For each piece kind (the kind a moving piece has on arrival), the squares
/// from which a piece of the side to move gives direct check to the enemy
/// king. Built once per position; [`CheckSquares::gives_direct_check`] then
/// answers [`move_gives_direct_check`] with one lookup.
pub struct CheckSquares(pub(super) [Bitboard; PieceKind::COUNT]);

impl CheckSquares {
    /// Check squares of the side to move in `board`.
    pub fn new(board: &Board) -> Self {
        let mut s = [Bitboard::EMPTY; PieceKind::COUNT];
        let us = board.side_to_move;
        let them = us.flip();
        let Some(ksq) = board.king_square(them) else {
            return CheckSquares(s);
        };
        let ki = ksq.index() as usize;
        let rc = them.index();
        let occ = board.occ();
        let diagonal = sliding_attacks(ksq, occ, Direction::NE)
            | sliding_attacks(ksq, occ, Direction::NW)
            | sliding_attacks(ksq, occ, Direction::SE)
            | sliding_attacks(ksq, occ, Direction::SW);
        let orthogonal = sliding_attacks(ksq, occ, Direction::N)
            | sliding_attacks(ksq, occ, Direction::S)
            | sliding_attacks(ksq, occ, Direction::E)
            | sliding_attacks(ksq, occ, Direction::W);
        // Seen from the enemy king, our lances stand toward our side.
        let lance = sliding_attacks(
            ksq,
            occ,
            match us {
                Color::Black => Direction::S,
                Color::White => Direction::N,
            },
        );
        let gold = GOLD_ATTACKS[rc][ki];
        s[PieceKind::Fu.index()] = PAWN_ATTACKS[rc][ki];
        s[PieceKind::Kyou.index()] = lance;
        s[PieceKind::Kei.index()] = KNIGHT_ATTACKS[rc][ki];
        s[PieceKind::Gin.index()] = SILVER_ATTACKS[rc][ki];
        s[PieceKind::Kin.index()] = gold;
        s[PieceKind::Tokin.index()] = gold;
        s[PieceKind::Narikyo.index()] = gold;
        s[PieceKind::Narikei.index()] = gold;
        s[PieceKind::Narigin.index()] = gold;
        s[PieceKind::Kaku.index()] = diagonal;
        s[PieceKind::Hisha.index()] = orthogonal;
        s[PieceKind::Uma.index()] = diagonal | ORTHOGONAL_STEP_ATTACKS[ki];
        s[PieceKind::Ryu.index()] = orthogonal | DIAGONAL_STEP_ATTACKS[ki];
        CheckSquares(s)
    }

    /// Squares where some hand piece kind would give direct check when
    /// dropped (before excluding occupied squares).
    #[inline]
    pub fn drop_squares(&self) -> Bitboard {
        [
            PieceKind::Fu,
            PieceKind::Kyou,
            PieceKind::Kei,
            PieceKind::Gin,
            PieceKind::Kin,
            PieceKind::Kaku,
            PieceKind::Hisha,
        ]
        .iter()
        .fold(Bitboard::EMPTY, |acc, kind| acc | self.0[kind.index()])
    }

    /// Empty squares adjacent to the enemy king that can give a drop check.
    pub(crate) fn contact_drop_targets(&self, board: &Board) -> Bitboard {
        board
            .king_square(board.side_to_move.flip())
            .map_or(Bitboard::EMPTY, |king| {
                let hand_checks = board
                    .hand(board.side_to_move)
                    .iter()
                    .fold(Bitboard::EMPTY, |acc, kind| acc | self.0[kind.index()]);
                (KING_ATTACKS[king.index() as usize] & hand_checks).and_not(board.occ())
            })
    }

    /// Whether `m` gives direct check (as [`move_gives_direct_check`]).
    #[inline]
    pub fn gives_direct_check(&self, m: Move) -> bool {
        let kind = if m.promote {
            m.piece_kind.promoted()
        } else {
            m.piece_kind
        };
        self.0[kind.index()].contains(m.to)
    }
}

/// Squares of the side to move's pieces that are the only blocker between
/// one of its sliders and the enemy king. Moving such a piece off the line
/// gives a discovered check.
pub fn discovered_check_candidates(board: &Board) -> Bitboard {
    let us = board.side_to_move;
    let Some(ksq) = board.king_square(us.flip()) else {
        return Bitboard::EMPTY;
    };
    let occupied = board.occ();
    let ours = board.occ_for(us);
    // Seen from the enemy king, our lances attack from direction 1 (Black)
    // or 0 (White), matching `is_attacked_with_occupancy`.
    let lance_direction = match us {
        Color::Black => 1,
        Color::White => 0,
    };
    let mut candidates = Bitboard::EMPTY;
    for direction in 0..8 {
        let Some(blocker) = first_blocker_on_ray_index(ksq, occupied, direction) else {
            continue;
        };
        let blocker_bb = Bitboard::from_square(blocker);
        if (blocker_bb & ours).is_empty() {
            continue;
        }
        let Some(behind) = first_blocker_on_ray_index(blocker, occupied, direction) else {
            continue;
        };
        let mut sliders = if direction >= 4 {
            board.bishop_sliders(us)
        } else {
            board.rook_sliders(us)
        };
        if direction == lance_direction {
            sliders |= board.pieces(us, PieceKind::Kyou);
        }
        if !(Bitboard::from_square(behind) & sliders).is_empty() {
            candidates |= blocker_bb;
        }
    }
    candidates
}

/// Returns true if `color`'s king is in check
pub fn is_in_check(board: &Board, color: Color) -> bool {
    match board.king_square(color) {
        Some(king_sq) => is_attacked(board, king_sq, color.flip()),
        None => false, // no king on board (shouldn't happen in a valid position)
    }
}

/// Return the pieces of `by` that attack `sq` under the supplied occupancy.
/// This is used by the pawn-drop mate probe, where a non-king attacker can
/// answer the adjacent check by capturing the dropped pawn.
#[inline]
pub(super) fn attackers_to_square(
    board: &Board,
    sq: Square,
    by: Color,
    occupied: Bitboard,
) -> Bitboard {
    let square_index = sq.index() as usize;
    let reverse_color = by.flip().index();
    let mut attackers = (PAWN_ATTACKS[reverse_color][square_index]
        & board.pieces(by, PieceKind::Fu))
        | (KNIGHT_ATTACKS[reverse_color][square_index] & board.pieces(by, PieceKind::Kei))
        | (SILVER_ATTACKS[reverse_color][square_index] & board.pieces(by, PieceKind::Gin))
        | (GOLD_ATTACKS[reverse_color][square_index] & board.gold_like(by))
        | (ORTHOGONAL_STEP_ATTACKS[square_index] & board.pieces(by, PieceKind::Uma))
        | (DIAGONAL_STEP_ATTACKS[square_index] & board.pieces(by, PieceKind::Ryu))
        | (KING_ATTACKS[square_index] & board.pieces(by, PieceKind::Ou));

    let lance_direction = match by {
        Color::Black => Direction::S,
        Color::White => Direction::N,
    };
    // A ray is scanned only when a slider of `by` stands on it at all.
    let lances = board.pieces(by, PieceKind::Kyou);
    let lance_index = direction_index(lance_direction);
    if !(RAY_ATTACKS[lance_index][square_index] & lances).is_empty() {
        attackers |= sliding_attacks_index(sq, occupied, lance_index) & lances;
    }
    let bishops = board.bishop_sliders(by);
    for direction in [Direction::NE, Direction::NW, Direction::SE, Direction::SW] {
        let d = direction_index(direction);
        if !(RAY_ATTACKS[d][square_index] & bishops).is_empty() {
            attackers |= sliding_attacks_index(sq, occupied, d) & bishops;
        }
    }
    let rooks = board.rook_sliders(by);
    for direction in [Direction::N, Direction::S, Direction::E, Direction::W] {
        let d = direction_index(direction);
        if !(RAY_ATTACKS[d][square_index] & rooks).is_empty() {
            attackers |= sliding_attacks_index(sq, occupied, d) & rooks;
        }
    }
    attackers
}
