//! Pseudo-legal move and capture generators.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct MoveRestrictions {
    pub(super) allowed: Bitboard,
    pub(super) pinned: Bitboard,
    pub(super) king: Option<Square>,
    pub(super) unrestricted: bool,
}

#[derive(Clone, Copy)]
pub(super) struct MoveGenContext {
    pub(super) own: Bitboard,
    pub(super) enemy: Bitboard,
    pub(super) occ: Bitboard,
}

impl MoveRestrictions {
    pub(super) const PSEUDO: Self = Self {
        allowed: Bitboard::FULL,
        pinned: Bitboard::EMPTY,
        king: None,
        unrestricted: true,
    };

    #[inline(always)]
    pub(super) fn targets<const RESTRICTED: bool>(
        self,
        from: Square,
        mut targets: Bitboard,
    ) -> Bitboard {
        if self.unrestricted {
            return targets;
        }
        targets &= self.allowed;
        if !RESTRICTED || self.pinned.is_empty() {
            return targets;
        }
        if !self.pinned.contains(from) {
            return targets;
        }
        let Some(king) = self.king else {
            return Bitboard::EMPTY;
        };
        targets & pin_ray(king, from)
    }
}

#[inline]
pub(super) fn pin_ray(king: Square, pinned: Square) -> Bitboard {
    PIN_RAYS[king.index() as usize][pinned.index() as usize]
}

#[inline]
pub(super) fn king_destination_is_safe(board: &Board, mover: Color, m: Move) -> bool {
    let Some(from) = m.from else {
        return false;
    };

    // If the opponent has no non-king pieces, only the opposing king can
    // attack the destination. Avoid the general attack query's step/sliding
    // piece-family checks in king-only endgames and drop-heavy diagnostics.
    let opponent = mover.flip();
    if board
        .occ_for(opponent)
        .and_not(board.pieces(opponent, PieceKind::Ou))
        .is_empty()
    {
        return board
            .king_square(opponent)
            .map(|king| !KING_ATTACKS[king.index() as usize].contains(m.to))
            .unwrap_or(true);
    }

    let mut occupied = board.occ();
    occupied.unset(from);
    occupied.set(m.to);
    !is_attacked_with_occupancy(board, m.to, mover.flip(), occupied)
}

/// Promotions that capture nothing, before any legality check of the
/// mover's own king: pawn pushes into or within the promotion zone (`pawns`)
/// and bishop and rook moves into, within or out of it (`sliders`). Used by
/// quiescence (`QS_PROMO`).
pub(crate) fn quiet_promotions(board: &Board, pawns: bool, sliders: bool, mut f: impl FnMut(Move)) {
    let color = board.side_to_move;
    let zone = match color {
        Color::Black => Bitboard::PROMOTE_BLACK,
        Color::White => Bitboard::PROMOTE_WHITE,
    };
    let occ = board.occ();
    if pawns {
        let mut pawns = board.pieces(color, PieceKind::Fu);
        while let Some(from) = pawns.pop_lsb() {
            let target = PAWN_ATTACKS[color.index()][from.index() as usize];
            if (target & zone).is_empty() || !(target & occ).is_empty() {
                continue;
            }
            if let Some(to) = target.lsb() {
                f(Move::normal(from, to, PieceKind::Fu, true));
            }
        }
    }
    if sliders {
        for kind in [PieceKind::Hisha, PieceKind::Kaku] {
            let mut pieces = board.pieces(color, kind);
            while let Some(from) = pieces.pop_lsb() {
                let mut targets = dropped_attacks(kind, color, from, occ).and_not(occ);
                if !zone.contains(from) {
                    targets &= zone;
                }
                while let Some(to) = targets.pop_lsb() {
                    f(Move::normal(from, to, kind, true));
                }
            }
        }
    }
}

#[inline]
pub(super) fn promotion_masks(kind: PieceKind, color: Color) -> (Bitboard, Bitboard) {
    let zone = match color {
        Color::Black => Bitboard::PROMOTE_BLACK,
        Color::White => Bitboard::PROMOTE_WHITE,
    };
    let stuck = match (kind, color) {
        (PieceKind::Fu | PieceKind::Kyou, Color::Black) => Bitboard::STUCK_FU_KYOU_BLACK,
        (PieceKind::Fu | PieceKind::Kyou, Color::White) => Bitboard::STUCK_FU_KYOU_WHITE,
        (PieceKind::Kei, Color::Black) => Bitboard::STUCK_KEI_BLACK,
        (PieceKind::Kei, Color::White) => Bitboard::STUCK_KEI_WHITE,
        _ => Bitboard::EMPTY,
    };
    (zone, stuck)
}

pub(crate) trait MoveSink {
    fn clear(&mut self);
    fn push(&mut self, m: Move);

    #[inline(always)]
    fn push_normal(&mut self, from: Square, to: Square, kind: PieceKind, promote: bool)
    where
        Self: Sized,
    {
        self.push(Move::normal(from, to, kind, promote));
    }

    #[inline(always)]
    fn push_drop(&mut self, to: Square, kind: PieceKind)
    where
        Self: Sized,
    {
        self.push(Move::drop(to, kind));
    }

    #[inline(always)]
    fn push_drop_targets(&mut self, kind: PieceKind, mut targets: Bitboard)
    where
        Self: Sized,
    {
        while let Some(to) = targets.pop_lsb() {
            self.push_drop(to, kind);
        }
    }

    #[inline(always)]
    fn push_plain_targets(&mut self, from: Square, kind: PieceKind, mut targets: Bitboard)
    where
        Self: Sized,
    {
        while let Some(to) = targets.pop_lsb() {
            self.push_normal(from, to, kind, false);
        }
    }

    #[inline(always)]
    fn push_promotable_targets_with_masks(
        &mut self,
        from: Square,
        kind: PieceKind,
        zone: Bitboard,
        stuck: Bitboard,
        targets: &mut Bitboard,
    ) where
        Self: Sized,
    {
        let from_in_zone = zone.contains(from);
        while let Some(to) = targets.pop_lsb() {
            let in_zone = from_in_zone || zone.contains(to);
            let must_promote = stuck.contains(to);
            if in_zone {
                self.push_normal(from, to, kind, true);
                if !must_promote {
                    self.push_normal(from, to, kind, false);
                }
            } else {
                self.push_normal(from, to, kind, false);
            }
        }
    }
}

impl MoveSink for Vec<Move> {
    #[inline]
    fn clear(&mut self) {
        Vec::clear(self);
    }

    #[inline(always)]
    fn push(&mut self, m: Move) {
        Vec::push(self, m);
    }

    #[inline(always)]
    fn push_plain_targets(&mut self, from: Square, kind: PieceKind, mut targets: Bitboard) {
        while let Some(to) = targets.pop_lsb() {
            self.push_normal(from, to, kind, false);
        }
    }

    #[inline]
    fn push_drop_targets(&mut self, kind: PieceKind, mut targets: Bitboard) {
        while let Some(to) = targets.pop_lsb() {
            self.push_drop(to, kind);
        }
    }

    #[inline(always)]
    fn push_promotable_targets_with_masks(
        &mut self,
        from: Square,
        kind: PieceKind,
        zone: Bitboard,
        stuck: Bitboard,
        targets: &mut Bitboard,
    ) {
        let from_in_zone = zone.contains(from);
        while let Some(to) = targets.pop_lsb() {
            let in_zone = from_in_zone || zone.contains(to);
            let must_promote = stuck.contains(to);
            if in_zone {
                self.push_normal(from, to, kind, true);
                if !must_promote {
                    self.push_normal(from, to, kind, false);
                }
            } else {
                self.push_normal(from, to, kind, false);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct MoveCounter {
    pub(super) count: u64,
}

impl MoveSink for MoveCounter {
    #[inline]
    fn clear(&mut self) {
        self.count = 0;
    }

    #[inline]
    fn push(&mut self, _m: Move) {
        self.count += 1;
    }

    #[inline]
    fn push_plain_targets(&mut self, _from: Square, _kind: PieceKind, targets: Bitboard) {
        self.count += u64::from(targets.popcount());
    }

    #[inline(always)]
    fn push_promotable_targets_with_masks(
        &mut self,
        _from: Square,
        _kind: PieceKind,
        zone: Bitboard,
        stuck: Bitboard,
        targets: &mut Bitboard,
    ) {
        let optional_promotions = if zone.contains(_from) {
            targets.and_not(stuck)
        } else {
            (*targets & zone).and_not(stuck)
        };
        self.count += u64::from(targets.popcount() + optional_promotions.popcount());
    }
}

#[inline]
pub(super) fn push_promotable_targets_fast(
    from: Square,
    kind: PieceKind,
    zone: Bitboard,
    stuck: Bitboard,
    targets: &mut Bitboard,
    moves: &mut impl MoveSink,
) {
    if targets.is_empty() {
        return;
    }
    // In the overwhelmingly common quiet case, neither the origin nor any
    // destination enters the promotion zone. Avoid checking both masks and
    // the forced-promotion mask once per destination. Keeping this as a
    // separate fast path also preserves the original bit-scan order.
    if !zone.contains(from) && (*targets & zone).is_empty() {
        moves.push_plain_targets(from, kind, *targets);
        *targets = Bitboard::EMPTY;
        return;
    }

    moves.push_promotable_targets_with_masks(from, kind, zone, stuck, targets);
}

#[inline]
pub(super) fn gen_step_attacks<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    attacks: &[Bitboard; Square::NUM],
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    let (zone, stuck) = promotion_masks(kind, color);
    while let Some(from) = pieces.pop_lsb() {
        let mut targets = restrictions
            .targets::<RESTRICTED>(from, attacks[from.index() as usize].and_not(context.own));
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
    }
}

#[inline]
pub(super) fn gen_pawn_attacks<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, PieceKind::Fu);
    if pieces.is_empty() {
        return;
    }
    let zone = match color {
        Color::Black => Bitboard::PROMOTE_BLACK,
        Color::White => Bitboard::PROMOTE_WHITE,
    };
    let stuck = match color {
        Color::Black => Bitboard::STUCK_FU_KYOU_BLACK,
        Color::White => Bitboard::STUCK_FU_KYOU_WHITE,
    };
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            PAWN_ATTACKS[color.index()][from.index() as usize].and_not(context.own),
        );
        // An unpromoted pawn has at most one destination.
        let Some(to) = targets.lsb() else {
            continue;
        };
        if zone.contains(from) || zone.contains(to) {
            moves.push_normal(from, to, PieceKind::Fu, true);
            if stuck.contains(to) {
                continue;
            }
        }
        moves.push_normal(from, to, PieceKind::Fu, false);
    }
}

#[inline]
pub(super) fn gen_pawn_v2_tacticals<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, PieceKind::Fu);
    let (zone, stuck) = promotion_masks(PieceKind::Fu, color);
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            PAWN_ATTACKS[color.index()][from.index() as usize].and_not(context.own),
        );
        let Some(to) = targets.lsb() else {
            continue;
        };
        let capture = context.enemy.contains(to);
        let can_promote = zone.contains(from) || zone.contains(to);
        if can_promote {
            moves.push_normal(from, to, PieceKind::Fu, true);
            if capture && !stuck.contains(to) {
                moves.push_normal(from, to, PieceKind::Fu, false);
            }
        } else if capture {
            moves.push_normal(from, to, PieceKind::Fu, false);
        }
    }
}

#[inline]
pub(super) fn gen_plain_step_attacks<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    attacks: &[Bitboard; Square::NUM],
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions
            .targets::<RESTRICTED>(from, attacks[from.index() as usize].and_not(context.own));
        moves.push_plain_targets(from, kind, targets);
    }
}

#[inline]
pub(super) fn gen_sliding_one<const RESTRICTED: bool, const DIRECTION: usize>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    let (zone, stuck) = promotion_masks(kind, color);
    while let Some(from) = pieces.pop_lsb() {
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<DIRECTION>(from, context.occ).and_not(context.own),
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
    }
}

#[inline]
pub(super) fn gen_sliding_four<
    const RESTRICTED: bool,
    const D0: usize,
    const D1: usize,
    const D2: usize,
    const D3: usize,
>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    let (zone, stuck) = promotion_masks(kind, color);
    while let Some(from) = pieces.pop_lsb() {
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D0>(from, context.occ).and_not(context.own),
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D1>(from, context.occ).and_not(context.own),
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D2>(from, context.occ).and_not(context.own),
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D3>(from, context.occ).and_not(context.own),
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
    }
}

#[inline]
pub(super) fn gen_sliding_four_plain<
    const RESTRICTED: bool,
    const D0: usize,
    const D1: usize,
    const D2: usize,
    const D3: usize,
>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D0>(from, context.occ).and_not(context.own),
        );
        moves.push_plain_targets(from, kind, targets);
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D1>(from, context.occ).and_not(context.own),
        );
        moves.push_plain_targets(from, kind, targets);
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D2>(from, context.occ).and_not(context.own),
        );
        moves.push_plain_targets(from, kind, targets);
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D3>(from, context.occ).and_not(context.own),
        );
        moves.push_plain_targets(from, kind, targets);
    }
}

/// Uma (promoted bishop): diagonal sliding + 1-step orthogonal
#[inline]
pub(super) fn gen_uma<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    if board.pieces(color, PieceKind::Uma).is_empty() {
        return;
    }
    gen_sliding_four_plain::<RESTRICTED, 4, 5, 6, 7>(
        board,
        color,
        PieceKind::Uma,
        context,
        restrictions,
        moves,
    );
    let mut pieces = board.pieces(color, PieceKind::Uma);
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            ORTHOGONAL_STEP_ATTACKS[from.index() as usize].and_not(context.own),
        );
        moves.push_plain_targets(from, PieceKind::Uma, targets);
    }
}

/// Ryu (promoted rook): orthogonal sliding + 1-step diagonal
#[inline]
pub(super) fn gen_ryu<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    if board.pieces(color, PieceKind::Ryu).is_empty() {
        return;
    }
    gen_sliding_four_plain::<RESTRICTED, 0, 1, 2, 3>(
        board,
        color,
        PieceKind::Ryu,
        context,
        restrictions,
        moves,
    );
    let mut pieces = board.pieces(color, PieceKind::Ryu);
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            DIAGONAL_STEP_ATTACKS[from.index() as usize].and_not(context.own),
        );
        moves.push_plain_targets(from, PieceKind::Ryu, targets);
    }
}

/// Generate drop moves, excluding nifu and piece-stuck positions
#[inline(always)]
pub(super) fn drop_targets(
    board: &Board,
    color: Color,
    kind: PieceKind,
    base_targets: Bitboard,
) -> Bitboard {
    let mut targets = base_targets & DROP_ALLOWED_MASKS[color.index()][kind.index()];
    if kind == PieceKind::Fu {
        // Nifu: can't drop a pawn on a file that already contains an own pawn.
        targets = targets.and_not(board.pawn_files(color));
    }
    targets
}

#[inline(always)]
pub(super) fn gen_drop_kind(
    board: &Board,
    color: Color,
    kind: PieceKind,
    base_targets: Bitboard,
    present: u8,
    moves: &mut impl MoveSink,
) {
    if (present & (1 << kind.index())) == 0 {
        return;
    }
    let targets = drop_targets(board, color, kind, base_targets);
    moves.push_drop_targets(kind, targets);
}

#[inline]
pub(super) fn gen_drops(board: &Board, color: Color, allowed: Bitboard, moves: &mut impl MoveSink) {
    let present = board.hand(color).present_mask();
    let occupied = board.occ();
    let base_targets = allowed.and_not(occupied);
    // Keep the hand order stable while exposing each piece kind as a constant
    // to the optimizer. This removes the iterator/trailing-zero loop from the
    // hot drop path and folds the kind-specific stuck-square match.
    gen_drop_kind(board, color, PieceKind::Fu, base_targets, present, moves);
    gen_drop_kind(board, color, PieceKind::Kyou, base_targets, present, moves);
    gen_drop_kind(board, color, PieceKind::Kei, base_targets, present, moves);
    gen_drop_kind(board, color, PieceKind::Gin, base_targets, present, moves);
    gen_drop_kind(board, color, PieceKind::Kin, base_targets, present, moves);
    gen_drop_kind(board, color, PieceKind::Kaku, base_targets, present, moves);
    gen_drop_kind(board, color, PieceKind::Hisha, base_targets, present, moves);
}

pub(super) fn gen_step_captures<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    attacks: &[Bitboard; Square::NUM],
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    let (zone, stuck) = promotion_masks(kind, color);
    while let Some(from) = pieces.pop_lsb() {
        let mut targets = restrictions
            .targets::<RESTRICTED>(from, attacks[from.index() as usize] & context.enemy);
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
    }
}

pub(super) fn gen_plain_step_captures<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    attacks: &[Bitboard; Square::NUM],
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions
            .targets::<RESTRICTED>(from, attacks[from.index() as usize] & context.enemy);
        moves.push_plain_targets(from, kind, targets);
    }
}

#[inline]
pub(super) fn gen_sliding_one_captures<const RESTRICTED: bool, const DIRECTION: usize>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    let (zone, stuck) = promotion_masks(kind, color);
    while let Some(from) = pieces.pop_lsb() {
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<DIRECTION>(from, context.occ) & context.enemy,
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
    }
}

#[inline]
pub(super) fn gen_sliding_four_captures<
    const RESTRICTED: bool,
    const D0: usize,
    const D1: usize,
    const D2: usize,
    const D3: usize,
>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    let mut pieces = board.pieces(color, kind);
    if pieces.is_empty() {
        return;
    }
    let (zone, stuck) = promotion_masks(kind, color);
    while let Some(from) = pieces.pop_lsb() {
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D0>(from, context.occ) & context.enemy,
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D1>(from, context.occ) & context.enemy,
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D2>(from, context.occ) & context.enemy,
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
        let mut targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D3>(from, context.occ) & context.enemy,
        );
        push_promotable_targets_fast(from, kind, zone, stuck, &mut targets, moves);
    }
}

#[inline]
pub(super) fn gen_sliding_four_plain_captures<
    const RESTRICTED: bool,
    const D0: usize,
    const D1: usize,
    const D2: usize,
    const D3: usize,
>(
    board: &Board,
    color: Color,
    kind: PieceKind,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    if board.pieces(color, kind).is_empty() {
        return;
    }
    let mut pieces = board.pieces(color, kind);
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D0>(from, context.occ) & context.enemy,
        );
        moves.push_plain_targets(from, kind, targets);
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D1>(from, context.occ) & context.enemy,
        );
        moves.push_plain_targets(from, kind, targets);
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D2>(from, context.occ) & context.enemy,
        );
        moves.push_plain_targets(from, kind, targets);
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            sliding_attacks_const::<D3>(from, context.occ) & context.enemy,
        );
        moves.push_plain_targets(from, kind, targets);
    }
}

#[inline]
pub(super) fn gen_uma_captures<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    if board.pieces(color, PieceKind::Uma).is_empty() {
        return;
    }
    gen_sliding_four_plain_captures::<RESTRICTED, 4, 5, 6, 7>(
        board,
        color,
        PieceKind::Uma,
        context,
        restrictions,
        moves,
    );
    let mut pieces = board.pieces(color, PieceKind::Uma);
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            ORTHOGONAL_STEP_ATTACKS[from.index() as usize] & context.enemy,
        );
        moves.push_plain_targets(from, PieceKind::Uma, targets);
    }
}

#[inline]
pub(super) fn gen_ryu_captures<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    context: MoveGenContext,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    if board.pieces(color, PieceKind::Ryu).is_empty() {
        return;
    }
    gen_sliding_four_plain_captures::<RESTRICTED, 0, 1, 2, 3>(
        board,
        color,
        PieceKind::Ryu,
        context,
        restrictions,
        moves,
    );
    let mut pieces = board.pieces(color, PieceKind::Ryu);
    while let Some(from) = pieces.pop_lsb() {
        let targets = restrictions.targets::<RESTRICTED>(
            from,
            DIAGONAL_STEP_ATTACKS[from.index() as usize] & context.enemy,
        );
        moves.push_plain_targets(from, PieceKind::Ryu, targets);
    }
}

#[inline(always)]
pub(super) fn generate_non_king_moves_into<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    restrictions: MoveRestrictions,
    excluded_targets: Bitboard,
    moves: &mut impl MoveSink,
) {
    if board
        .occ_for(color)
        .and_not(board.pieces(color, PieceKind::Ou))
        .is_empty()
    {
        return;
    }
    // In the unrestricted legal path the opposing king is the only target
    // that must be excluded from otherwise pseudo-legal moves. Treating it as
    // occupied by `own` removes that target before the per-move restriction
    // helper runs, while leaving the actual ray occupancy unchanged.
    let own = board.occ_for(color) | excluded_targets;
    let enemy = board.occ_for(color.flip());
    let context = MoveGenContext {
        own,
        enemy,
        occ: own | enemy,
    };
    gen_pawn_attacks::<RESTRICTED>(board, color, context, restrictions, moves);

    match color {
        Color::Black => gen_sliding_one::<RESTRICTED, 0>(
            board,
            color,
            PieceKind::Kyou,
            context,
            restrictions,
            moves,
        ),
        Color::White => gen_sliding_one::<RESTRICTED, 1>(
            board,
            color,
            PieceKind::Kyou,
            context,
            restrictions,
            moves,
        ),
    }
    gen_step_attacks::<RESTRICTED>(
        board,
        color,
        PieceKind::Kei,
        &KNIGHT_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_step_attacks::<RESTRICTED>(
        board,
        color,
        PieceKind::Gin,
        &SILVER_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_attacks::<RESTRICTED>(
        board,
        color,
        PieceKind::Kin,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_attacks::<RESTRICTED>(
        board,
        color,
        PieceKind::Tokin,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_attacks::<RESTRICTED>(
        board,
        color,
        PieceKind::Narikyo,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_attacks::<RESTRICTED>(
        board,
        color,
        PieceKind::Narikei,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_attacks::<RESTRICTED>(
        board,
        color,
        PieceKind::Narigin,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_sliding_four::<RESTRICTED, 4, 5, 6, 7>(
        board,
        color,
        PieceKind::Kaku,
        context,
        restrictions,
        moves,
    );
    gen_sliding_four::<RESTRICTED, 0, 1, 2, 3>(
        board,
        color,
        PieceKind::Hisha,
        context,
        restrictions,
        moves,
    );
    gen_uma::<RESTRICTED>(board, color, context, restrictions, moves);
    gen_ryu::<RESTRICTED>(board, color, context, restrictions, moves);
}

#[inline]
pub(super) fn generate_non_king_captures_into<const RESTRICTED: bool>(
    board: &Board,
    color: Color,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    generate_non_king_v2_tacticals_into::<RESTRICTED, false>(board, color, restrictions, moves);
}

#[inline]
pub(super) fn generate_non_king_v2_tacticals_into<
    const RESTRICTED: bool,
    const QUIET_PAWN_PROMOTIONS: bool,
>(
    board: &Board,
    color: Color,
    restrictions: MoveRestrictions,
    moves: &mut impl MoveSink,
) {
    if board
        .occ_for(color)
        .and_not(board.pieces(color, PieceKind::Ou))
        .is_empty()
    {
        return;
    }
    let enemy = board.occ_for(color.flip());
    let own = board.occ_for(color);
    let context = MoveGenContext {
        own,
        enemy,
        occ: own | enemy,
    };
    if QUIET_PAWN_PROMOTIONS {
        gen_pawn_v2_tacticals::<RESTRICTED>(board, color, context, restrictions, moves);
    } else {
        gen_step_captures::<RESTRICTED>(
            board,
            color,
            PieceKind::Fu,
            &PAWN_ATTACKS[color.index()],
            context,
            restrictions,
            moves,
        );
    }

    match color {
        Color::Black => gen_sliding_one_captures::<RESTRICTED, 0>(
            board,
            color,
            PieceKind::Kyou,
            context,
            restrictions,
            moves,
        ),
        Color::White => gen_sliding_one_captures::<RESTRICTED, 1>(
            board,
            color,
            PieceKind::Kyou,
            context,
            restrictions,
            moves,
        ),
    }
    gen_step_captures::<RESTRICTED>(
        board,
        color,
        PieceKind::Kei,
        &KNIGHT_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_step_captures::<RESTRICTED>(
        board,
        color,
        PieceKind::Gin,
        &SILVER_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_captures::<RESTRICTED>(
        board,
        color,
        PieceKind::Kin,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_captures::<RESTRICTED>(
        board,
        color,
        PieceKind::Tokin,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_captures::<RESTRICTED>(
        board,
        color,
        PieceKind::Narikyo,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_captures::<RESTRICTED>(
        board,
        color,
        PieceKind::Narikei,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_plain_step_captures::<RESTRICTED>(
        board,
        color,
        PieceKind::Narigin,
        &GOLD_ATTACKS[color.index()],
        context,
        restrictions,
        moves,
    );
    gen_sliding_four_captures::<RESTRICTED, 4, 5, 6, 7>(
        board,
        color,
        PieceKind::Kaku,
        context,
        restrictions,
        moves,
    );
    gen_sliding_four_captures::<RESTRICTED, 0, 1, 2, 3>(
        board,
        color,
        PieceKind::Hisha,
        context,
        restrictions,
        moves,
    );
    gen_uma_captures::<RESTRICTED>(board, color, context, restrictions, moves);
    gen_ryu_captures::<RESTRICTED>(board, color, context, restrictions, moves);
}
