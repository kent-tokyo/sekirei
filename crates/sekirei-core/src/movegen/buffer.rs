//! Reusable per-thread move buffers.

use super::*;

thread_local! {
    static MOVE_BUFFER_POOL: RefCell<Vec<Vec<Move>>> = const { RefCell::new(Vec::new()) };
    static FIXED_MOVE_BUFFER_POOL: RefCell<Vec<FixedMoveList>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn take_move_buffer() -> Vec<Move> {
    MOVE_BUFFER_POOL.with(|pool| {
        let mut moves = pool
            .borrow_mut()
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(128));
        if moves.capacity() < 128 {
            moves.reserve(128 - moves.capacity());
        }
        moves
    })
}

pub(crate) fn take_fixed_move_buffer() -> FixedMoveList {
    FIXED_MOVE_BUFFER_POOL.with(|pool| pool.borrow_mut().pop().unwrap_or_default())
}

pub(crate) fn recycle_fixed_move_buffer(mut moves: FixedMoveList) {
    moves.clear();
    FIXED_MOVE_BUFFER_POOL.with(|pool| pool.borrow_mut().push(moves));
}

/// Borrow a pooled fixed move list for an operation that does not need to
/// retain ownership of it. This avoids a pool pop/push pair on the public
/// `Vec<Move>` generation path while keeping the buffer reusable.
#[inline(always)]
pub(super) fn with_fixed_move_buffer<R>(f: impl FnOnce(&mut FixedMoveList) -> R) -> R {
    FIXED_MOVE_BUFFER_POOL.with(|pool| {
        let mut pool = pool.borrow_mut();
        if pool.is_empty() {
            pool.push(FixedMoveList::default());
        }
        let moves = pool
            .last_mut()
            .expect("fixed move pool was just initialized");
        f(moves)
    })
}

/// A thread-local reusable move list for hot search paths.
pub struct MoveBuffer {
    pub(super) moves: Option<FixedMoveList>,
}

impl MoveBuffer {
    /// Generates legal moves using a reusable per-thread allocation.
    #[inline]
    pub fn legal(board: &mut Board) -> Self {
        let mut moves = take_fixed_move_buffer();
        generate_legal_moves_into_fixed(board, &mut moves);
        Self { moves: Some(moves) }
    }

    /// Generate legal moves when the caller has already computed check state.
    /// A false value lets move generation skip duplicate checker discovery
    /// while retaining pin and king-destination validation.
    #[inline]
    pub(crate) fn legal_with_in_check(board: &mut Board, in_check: bool) -> Self {
        let mut moves = take_fixed_move_buffer();
        generate_legal_moves_into_sink(board, &mut moves, (!in_check).then_some(Bitboard::EMPTY));
        Self { moves: Some(moves) }
    }

    /// Generates legal captures using a reusable per-thread allocation.
    pub fn captures(board: &mut Board) -> Self {
        let mut moves = take_fixed_move_buffer();
        generate_legal_captures_into_sink(board, &mut moves, false);
        Self { moves: Some(moves) }
    }

    /// Generate legal captures when the caller has already computed check
    /// state, avoiding duplicate checker discovery for quiet nodes.
    #[inline]
    pub(crate) fn captures_with_in_check(board: &mut Board, in_check: bool) -> Self {
        let mut moves = take_fixed_move_buffer();
        generate_legal_captures_into_sink(board, &mut moves, !in_check);
        Self { moves: Some(moves) }
    }

    /// Generate legal SEARCH_V2 tactical moves when the caller has already
    /// established that the side to move is not in check.
    #[inline]
    pub(crate) fn v2_tacticals_outside_check(board: &mut Board) -> Self {
        let mut moves = take_fixed_move_buffer();
        generate_legal_v2_tacticals_into_sink::<false>(board, &mut moves);
        Self { moves: Some(moves) }
    }

    /// Reuse constraints from quiet TT validation when available; otherwise
    /// keep the established outside-check scan. The ordinary path is unchanged.
    #[inline]
    pub(crate) fn v2_tacticals_after_validated_quiet_tt(board: &mut Board) -> Self {
        let mut moves = take_fixed_move_buffer();
        generate_legal_v2_tacticals_into_sink::<true>(board, &mut moves);
        Self { moves: Some(moves) }
    }

    /// Generate legal SEARCH_V2 quiet moves when the caller has already
    /// established that the side to move is not in check.
    #[inline]
    pub(crate) fn v2_quiets_outside_check(board: &mut Board, keep: impl Fn(Move) -> bool) -> Self {
        let mut moves = take_fixed_move_buffer();
        generate_legal_v2_quiets_into_sink(board, &mut moves, keep);
        Self { moves: Some(moves) }
    }

    /// Pseudo-legal on-board moves followed by drops that can give check.
    /// The caller still confirms king safety and pawn-drop mate legality.
    pub(crate) fn pseudo_check_candidates(board: &Board, checks: &CheckSquares) -> Self {
        let mut moves = take_fixed_move_buffer();
        generate_pseudo_board_moves_into_sink(board, &mut moves);
        let color = board.side_to_move;
        let empty = !board.occ();
        for kind in board.hand(color).iter() {
            let checking = checks.0[kind.index()] & empty;
            moves.push_drop_targets(kind, drop_targets(board, color, kind, checking));
        }
        Self { moves: Some(moves) }
    }

    /// Generates non-capturing promotions used by quiescence search.
    ///
    /// These moves still need the caller's king-safety check. Keeping them in
    /// the shared fixed-capacity buffer avoids both a heap allocation and an
    /// arbitrary tactical-move limit at promotion-heavy positions.
    pub(crate) fn quiet_promotions(board: &Board, pawns: bool, sliders: bool) -> Self {
        let mut moves = take_fixed_move_buffer();
        quiet_promotions(board, pawns, sliders, |m| moves.push(m));
        Self { moves: Some(moves) }
    }

    /// Returns the generated moves as a read-only slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        self.moves
            .as_ref()
            .map(FixedMoveList::as_slice)
            .unwrap_or(&[])
    }

    /// Returns the generated moves for in-place ordering or filtering.
    #[inline(always)]
    pub fn as_mut_list(&mut self) -> &mut FixedMoveList {
        self.moves.as_mut().expect("move buffer is always present")
    }

    /// Returns whether the generated move list is empty.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Returns the number of generated moves.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

impl Drop for MoveBuffer {
    fn drop(&mut self) {
        if let Some(moves) = self.moves.take() {
            recycle_fixed_move_buffer(moves);
        }
    }
}
