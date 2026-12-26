//! Fixed-capacity and packed move lists.

use super::*;

/// Compact move representation used by allocation-free diagnostic and search
/// paths. The encoding uses 19 bits: 7 for the destination, 7 for the source
/// (`81` means a drop), one for promotion, and four for the piece kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PackedMove(pub(super) u32);

impl PackedMove {
    #[inline(always)]
    pub(super) const fn normal(from: Square, to: Square, kind: PieceKind, promote: bool) -> Self {
        Self(
            to.index() as u32
                | ((from.index() as u32) << 7)
                | ((promote as u32) << 14)
                | ((kind.index() as u32) << 15),
        )
    }

    #[inline(always)]
    pub(super) const fn drop(to: Square, kind: PieceKind) -> Self {
        Self(to.index() as u32 | (81 << 7) | ((kind.index() as u32) << 15))
    }

    /// Return the compact integer encoding.
    #[must_use]
    #[inline(always)]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Expand this compact move into the public move representation.
    #[must_use]
    pub fn to_move(self) -> Option<Move> {
        let from = ((self.0 >> 7) & 0x7f) as u8;
        let kind = PieceKind::from_u8(((self.0 >> 15) & 0xf) as u8)?;
        Some(Move {
            from: if from == 81 {
                None
            } else {
                Some(Square::from_index(from))
            },
            to: Square::from_index((self.0 & 0x7f) as u8),
            piece_kind: kind,
            promote: ((self.0 >> 14) & 1) != 0,
        })
    }
}

/// Reusable compact output buffer for legal move generation.
pub struct PackedMoveList {
    pub(super) moves: Box<[PackedMove; 600]>,
    pub(super) len: usize,
}

impl Default for PackedMoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl PackedMoveList {
    /// Create an empty compact move list.
    #[must_use]
    pub fn new() -> Self {
        let placeholder = PackedMove::drop(Square::from_index(0), PieceKind::Fu);
        Self {
            moves: Box::new([placeholder; 600]),
            len: 0,
        }
    }

    /// Return the active compact moves.
    #[must_use]
    pub fn as_slice(&self) -> &[PackedMove] {
        &self.moves[..self.len]
    }

    /// Return the active compact moves for in-place ordering.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [PackedMove] {
        &mut self.moves[..self.len]
    }

    /// Return the number of active compact moves.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return whether the list is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl MoveSink for PackedMoveList {
    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    fn push(&mut self, m: Move) {
        let packed = match m.from {
            Some(from) => PackedMove::normal(from, m.to, m.piece_kind, m.promote),
            None => PackedMove::drop(m.to, m.piece_kind),
        };
        self.moves[self.len] = packed;
        self.len += 1;
    }

    #[inline(always)]
    fn push_normal(&mut self, from: Square, to: Square, kind: PieceKind, promote: bool) {
        self.moves[self.len] = PackedMove::normal(from, to, kind, promote);
        self.len += 1;
    }

    #[inline(always)]
    fn push_drop(&mut self, to: Square, kind: PieceKind) {
        self.moves[self.len] = PackedMove::drop(to, kind);
        self.len += 1;
    }

    #[inline(always)]
    fn push_plain_targets(&mut self, from: Square, kind: PieceKind, mut targets: Bitboard) {
        let count = targets.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(
            end <= self.moves.len(),
            "packed move list capacity exceeded"
        );
        let slots = &mut self.moves[start..end];
        for slot in slots.iter_mut() {
            let Some(to) = targets.pop_lsb() else {
                unreachable!("target count changed while writing packed moves");
            };
            *slot = PackedMove::normal(from, to, kind, false);
        }
        self.len = end;
    }

    #[inline(always)]
    fn push_drop_targets(&mut self, kind: PieceKind, mut targets: Bitboard) {
        let count = targets.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(
            end <= self.moves.len(),
            "packed move list capacity exceeded"
        );
        let slots = &mut self.moves[start..end];
        let encoded_kind = (81 << 7) | ((kind.index() as u32) << 15);
        for slot in slots.iter_mut() {
            let Some(to) = targets.pop_lsb() else {
                unreachable!("target count changed while writing packed drops");
            };
            *slot = PackedMove(encoded_kind | u32::from(to.index()));
        }
        self.len = end;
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
        let optional = if from_in_zone {
            (*targets).and_not(stuck)
        } else {
            (*targets & zone).and_not(stuck)
        };
        let count = targets.popcount() as usize + optional.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(
            end <= self.moves.len(),
            "packed move list capacity exceeded"
        );
        let mut slots = self.moves[start..end].iter_mut();
        while let Some(to) = targets.pop_lsb() {
            if from_in_zone || zone.contains(to) {
                *slots.next().expect("promotion slot count must match") =
                    PackedMove::normal(from, to, kind, true);
                if !stuck.contains(to) {
                    *slots.next().expect("promotion slot count must match") =
                        PackedMove::normal(from, to, kind, false);
                }
            } else {
                *slots.next().expect("promotion slot count must match") =
                    PackedMove::normal(from, to, kind, false);
            }
        }
        debug_assert!(slots.next().is_none());
        self.len = end;
    }
}

/// Generate legal moves directly into a compact reusable buffer.
#[inline(always)]
pub fn generate_legal_moves_into_packed(board: &mut Board, legals: &mut PackedMoveList) {
    generate_legal_moves_into_sink(board, legals, None);
}

/// Compact 16-bit move representation for internal search paths.
///
/// Normal moves store the source and destination squares plus promotion. The
/// moving piece kind is recovered from the board at the source square. Drop
/// moves store the hand-piece kind in the source field, so every legal move
/// fits in two bytes without changing the public [`Move`] representation.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct NarrowMove(pub(super) u16);

impl NarrowMove {
    pub(super) const DROP_BIT: u16 = 1 << 15;
    pub(super) const PROMOTE_BIT: u16 = 1 << 14;
    pub(super) const INDEX_MASK: u16 = 0x7f;
    pub(super) const DROP_FROM_BASE: u8 = 81;

    #[inline(always)]
    pub(super) const fn normal(from: Square, to: Square, promote: bool) -> Self {
        Self(to.index() as u16 | ((from.index() as u16) << 7) | ((promote as u16) << 14))
    }

    #[inline(always)]
    pub(super) const fn drop(to: Square, kind: PieceKind) -> Self {
        Self(
            to.index() as u16
                | (((Self::DROP_FROM_BASE + kind.index() as u8) as u16) << 7)
                | Self::DROP_BIT,
        )
    }

    /// Return the compact integer encoding.
    #[must_use]
    #[inline(always)]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Decode this move using the source board to recover a normal move's kind.
    #[must_use]
    pub fn to_move(self, board: &Board) -> Option<Move> {
        let to = Square::from_index((self.0 & Self::INDEX_MASK) as u8);
        let from = ((self.0 >> 7) & Self::INDEX_MASK) as u8;
        if self.0 & Self::DROP_BIT != 0 {
            let kind = PieceKind::from_u8(from.checked_sub(Self::DROP_FROM_BASE)?)?;
            return Some(Move::drop(to, kind));
        }
        let from = Square::from_index(from);
        let kind = board.piece_at(from)?.kind;
        Some(Move::normal(
            from,
            to,
            kind,
            self.0 & Self::PROMOTE_BIT != 0,
        ))
    }
}

/// Reusable 16-bit output buffer for legal move generation.
pub struct NarrowMoveList {
    pub(super) moves: Box<[NarrowMove; 600]>,
    pub(super) len: usize,
}

impl Default for NarrowMoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl NarrowMoveList {
    /// Create an empty narrow move list.
    #[must_use]
    pub fn new() -> Self {
        Self {
            moves: Box::new([NarrowMove::default(); 600]),
            len: 0,
        }
    }

    /// Return the active compact moves.
    #[must_use]
    pub fn as_slice(&self) -> &[NarrowMove] {
        &self.moves[..self.len]
    }

    /// Return the active compact moves for ordering.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [NarrowMove] {
        &mut self.moves[..self.len]
    }

    /// Return the number of active compact moves.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return whether the list is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl MoveSink for NarrowMoveList {
    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    fn push(&mut self, m: Move) {
        debug_assert!(
            self.len < self.moves.len(),
            "narrow move list capacity exceeded"
        );
        self.moves[self.len] = match m.from {
            Some(from) => NarrowMove::normal(from, m.to, m.promote),
            None => NarrowMove::drop(m.to, m.piece_kind),
        };
        self.len += 1;
    }

    #[inline(always)]
    fn push_normal(&mut self, from: Square, to: Square, _kind: PieceKind, promote: bool) {
        debug_assert!(
            self.len < self.moves.len(),
            "narrow move list capacity exceeded"
        );
        self.moves[self.len] = NarrowMove::normal(from, to, promote);
        self.len += 1;
    }

    #[inline(always)]
    fn push_drop(&mut self, to: Square, kind: PieceKind) {
        debug_assert!(
            self.len < self.moves.len(),
            "narrow move list capacity exceeded"
        );
        self.moves[self.len] = NarrowMove::drop(to, kind);
        self.len += 1;
    }

    #[inline(always)]
    fn push_plain_targets(&mut self, from: Square, _kind: PieceKind, mut targets: Bitboard) {
        let count = targets.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(
            end <= self.moves.len(),
            "narrow move list capacity exceeded"
        );
        let slots = &mut self.moves[start..end];
        for slot in slots.iter_mut() {
            let Some(to) = targets.pop_lsb() else {
                unreachable!("target count changed while writing narrow moves");
            };
            *slot = NarrowMove::normal(from, to, false);
        }
        self.len = end;
    }

    #[inline(always)]
    fn push_drop_targets(&mut self, kind: PieceKind, mut targets: Bitboard) {
        let count = targets.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(
            end <= self.moves.len(),
            "narrow move list capacity exceeded"
        );
        let slots = &mut self.moves[start..end];
        for slot in slots.iter_mut() {
            let Some(to) = targets.pop_lsb() else {
                unreachable!("target count changed while writing narrow drops");
            };
            *slot = NarrowMove::drop(to, kind);
        }
        self.len = end;
    }

    #[inline(always)]
    fn push_promotable_targets_with_masks(
        &mut self,
        from: Square,
        _kind: PieceKind,
        zone: Bitboard,
        stuck: Bitboard,
        targets: &mut Bitboard,
    ) {
        let from_in_zone = zone.contains(from);
        let optional = if from_in_zone {
            (*targets).and_not(stuck)
        } else {
            (*targets & zone).and_not(stuck)
        };
        let count = targets.popcount() as usize + optional.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(
            end <= self.moves.len(),
            "narrow move list capacity exceeded"
        );
        let mut slots = self.moves[start..end].iter_mut();
        while let Some(to) = targets.pop_lsb() {
            if from_in_zone || zone.contains(to) {
                *slots.next().expect("promotion slot count must match") =
                    NarrowMove::normal(from, to, true);
                if !stuck.contains(to) {
                    *slots.next().expect("promotion slot count must match") =
                        NarrowMove::normal(from, to, false);
                }
            } else {
                *slots.next().expect("promotion slot count must match") =
                    NarrowMove::normal(from, to, false);
            }
        }
        debug_assert!(slots.next().is_none());
        self.len = end;
    }
}

/// Generate legal moves directly into a reusable 16-bit compact buffer.
#[inline(always)]
pub fn generate_legal_moves_into_narrow(board: &mut Board, legals: &mut NarrowMoveList) {
    generate_legal_moves_into_sink(board, legals, None);
}

/// Fixed-capacity legal move list for allocation-free hot paths.
///
/// The capacity is above the maximum legal move count in a standard shogi
/// position.  It is backed by an initialized array so callers can use it
/// without `unsafe` or per-generation heap growth.
pub struct FixedMoveList {
    pub(super) moves: Box<[Move; 600]>,
    pub(super) len: usize,
}

impl Default for FixedMoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl FixedMoveList {
    /// Create an empty fixed-capacity move list.
    #[must_use]
    pub fn new() -> Self {
        let placeholder = Move::drop(Square::from_index(0), PieceKind::Fu);
        Self {
            moves: Box::new([placeholder; 600]),
            len: 0,
        }
    }

    /// Return the active moves.
    #[must_use]
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    /// Return the active moves for in-place ordering.
    #[must_use]
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }

    /// Remove moves that do not satisfy `predicate`, preserving order.
    pub fn retain<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&Move) -> bool,
    {
        let mut write = 0;
        for read in 0..self.len {
            let mv = self.moves[read];
            if predicate(&mv) {
                self.moves[write] = mv;
                write += 1;
            }
        }
        self.len = write;
    }

    /// Sort the active moves by a key computed once per move.
    pub fn sort_by_cached_key<K, F>(&mut self, key: F)
    where
        K: Ord,
        F: FnMut(&Move) -> K,
    {
        self.as_mut_slice().sort_by_cached_key(key);
    }

    /// Return the number of active moves.
    #[must_use]
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return whether the list is empty.
    #[must_use]
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl MoveSink for FixedMoveList {
    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    fn push_normal(&mut self, from: Square, to: Square, kind: PieceKind, promote: bool) {
        self.moves[self.len] = Move::normal(from, to, kind, promote);
        self.len += 1;
    }

    #[inline(always)]
    fn push_drop(&mut self, to: Square, kind: PieceKind) {
        self.moves[self.len] = Move::drop(to, kind);
        self.len += 1;
    }

    #[inline(always)]
    fn push(&mut self, m: Move) {
        // The indexed write retains Rust's bounds check. Batch writers such
        // as drops validate their full count once, so repeating the same
        // assertion for every generated move only adds hot-path work.
        self.moves[self.len] = m;
        self.len += 1;
    }

    #[inline(always)]
    fn push_plain_targets(&mut self, from: Square, kind: PieceKind, mut targets: Bitboard) {
        let count = targets.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(end <= 600, "fixed move list capacity exceeded");
        let slots = &mut self.moves[start..end];
        for slot in slots.iter_mut() {
            let Some(to) = targets.pop_lsb() else {
                unreachable!("target count changed while writing moves");
            };
            *slot = Move::normal(from, to, kind, false);
        }
        self.len = end;
    }

    #[inline(always)]
    fn push_drop_targets(&mut self, kind: PieceKind, mut targets: Bitboard) {
        let count = targets.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(end <= self.moves.len(), "fixed move list capacity exceeded");
        let slots = &mut self.moves[start..end];
        for slot in slots.iter_mut() {
            let Some(to) = targets.pop_lsb() else {
                unreachable!("target count changed while writing drops");
            };
            *slot = Move::drop(to, kind);
        }
        self.len = end;
    }

    #[inline]
    fn push_promotable_targets_with_masks(
        &mut self,
        from: Square,
        kind: PieceKind,
        zone: Bitboard,
        stuck: Bitboard,
        targets: &mut Bitboard,
    ) {
        let from_in_zone = zone.contains(from);
        let optional = if from_in_zone {
            (*targets).and_not(stuck)
        } else {
            (*targets & zone).and_not(stuck)
        };
        let count = targets.popcount() as usize + optional.popcount() as usize;
        let start = self.len;
        let end = start + count;
        debug_assert!(end <= self.moves.len(), "fixed move list capacity exceeded");
        let mut slots = self.moves[start..end].iter_mut();
        while let Some(to) = targets.pop_lsb() {
            if from_in_zone || zone.contains(to) {
                *slots.next().expect("promotion slot count must match") =
                    Move::normal(from, to, kind, true);
                if !stuck.contains(to) {
                    *slots.next().expect("promotion slot count must match") =
                        Move::normal(from, to, kind, false);
                }
            } else {
                *slots.next().expect("promotion slot count must match") =
                    Move::normal(from, to, kind, false);
            }
        }
        debug_assert!(slots.next().is_none());
        self.len = end;
    }
}

/// Generate legal moves into a reusable fixed-capacity list.
#[inline(always)]
pub fn generate_legal_moves_into_fixed(board: &mut Board, legals: &mut FixedMoveList) {
    generate_legal_moves_into_sink(board, legals, None);
}
