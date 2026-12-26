//! Entry points that expose generator internals to benchmarks and tests.

use super::*;

/// Compute king constraints without consulting or updating the legality cache.
///
/// This exists only to split benchmark stages. It is deliberately not used by
/// the normal move-generation path, so a diagnostic run cannot change engine
/// behavior or make the cache look faster than it is.
#[doc(hidden)]
#[inline(never)]
pub fn diagnostic_king_constraints(board: &Board) -> LegalityConstraintSnapshot {
    let computed = board
        .king_square(board.side_to_move)
        .map(|king| king_constraints(board, king, board.side_to_move, None))
        .unwrap_or(KingConstraints {
            checkers: Bitboard::EMPTY,
            evasion_mask: Bitboard::EMPTY,
            pinned: Bitboard::EMPTY,
        });
    LegalityConstraintSnapshot {
        checkers: computed.checkers,
        evasion_mask: computed.evasion_mask,
        pinned: computed.pinned,
    }
}

/// Scan king destinations with the same safety predicate used by legal move
/// generation, without emitting moves or changing board state.
#[doc(hidden)]
#[inline(never)]
pub fn diagnostic_king_safety_scan(board: &Board) -> u32 {
    let mover = board.side_to_move;
    let opponent_king = board.pieces(mover.flip(), PieceKind::Ou);
    let Some(king) = board.king_square(mover) else {
        return 0;
    };
    let mut targets = KING_ATTACKS[king.index() as usize]
        .and_not(board.occ_for(mover))
        .and_not(opponent_king);
    let mut safe = 0;
    while let Some(to) = targets.pop_lsb() {
        safe += u32::from(king_destination_is_safe(
            board,
            mover,
            Move::normal(king, to, PieceKind::Ou, false),
        ));
    }
    safe
}

/// Compute the four sliding rays from one square without emitting moves.
///
/// `orthogonal` selects rook-like rays; `false` selects bishop-like rays.
/// This probe is used to measure ray work independently from legality masks
/// and output representation.
#[doc(hidden)]
#[inline(never)]
pub fn diagnostic_sliding_rays(board: &Board, from: Square, orthogonal: bool) -> Bitboard {
    let occupied = board.occ();
    if orthogonal {
        sliding_attacks_const::<0>(from, occupied)
            | sliding_attacks_const::<1>(from, occupied)
            | sliding_attacks_const::<2>(from, occupied)
            | sliding_attacks_const::<3>(from, occupied)
    } else {
        sliding_attacks_const::<4>(from, occupied)
            | sliding_attacks_const::<5>(from, occupied)
            | sliding_attacks_const::<6>(from, occupied)
            | sliding_attacks_const::<7>(from, occupied)
    }
}

/// Count pseudo-legal moves emitted by one on-board piece family.
///
/// This is a diagnostics-only split of the normal generator. It deliberately
/// does not consult legality constraints or emit a buffer, so callers can
/// measure piece iteration and target calculation independently from king
/// safety and output conversion.
#[doc(hidden)]
#[inline(never)]
pub fn diagnostic_piece_generation(board: &Board, kind: PieceKind) -> u32 {
    let color = board.side_to_move;
    let context = MoveGenContext {
        own: board.occ_for(color),
        enemy: board.occ_for(color.flip()),
        occ: board.occ(),
    };
    let restrictions = MoveRestrictions::PSEUDO;
    let mut moves = MoveCounter::default();
    match kind {
        PieceKind::Fu => gen_step_attacks::<false>(
            board,
            color,
            kind,
            &PAWN_ATTACKS[color.index()],
            context,
            restrictions,
            &mut moves,
        ),
        PieceKind::Kyou => match color {
            Color::Black => {
                gen_sliding_one::<false, 0>(board, color, kind, context, restrictions, &mut moves)
            }
            Color::White => {
                gen_sliding_one::<false, 1>(board, color, kind, context, restrictions, &mut moves)
            }
        },
        PieceKind::Kei => gen_step_attacks::<false>(
            board,
            color,
            kind,
            &KNIGHT_ATTACKS[color.index()],
            context,
            restrictions,
            &mut moves,
        ),
        PieceKind::Gin => gen_step_attacks::<false>(
            board,
            color,
            kind,
            &SILVER_ATTACKS[color.index()],
            context,
            restrictions,
            &mut moves,
        ),
        PieceKind::Kin
        | PieceKind::Tokin
        | PieceKind::Narikyo
        | PieceKind::Narikei
        | PieceKind::Narigin => gen_plain_step_attacks::<false>(
            board,
            color,
            kind,
            &GOLD_ATTACKS[color.index()],
            context,
            restrictions,
            &mut moves,
        ),
        PieceKind::Kaku => gen_sliding_four::<false, 4, 5, 6, 7>(
            board,
            color,
            kind,
            context,
            restrictions,
            &mut moves,
        ),
        PieceKind::Hisha => gen_sliding_four::<false, 0, 1, 2, 3>(
            board,
            color,
            kind,
            context,
            restrictions,
            &mut moves,
        ),
        PieceKind::Ou => {}
        PieceKind::Uma => gen_uma::<false>(board, color, context, restrictions, &mut moves),
        PieceKind::Ryu => gen_ryu::<false>(board, color, context, restrictions, &mut moves),
    }
    moves.count as u32
}

/// Generate legal moves into the same fixed sink as the hot search path while
/// supplying the caller's already-known check state. Diagnostics only.
#[doc(hidden)]
#[inline(never)]
pub fn diagnostic_legal_with_check_hint_into(
    board: &mut Board,
    in_check: bool,
    moves: &mut FixedMoveList,
) {
    generate_legal_moves_into_sink(board, moves, (!in_check).then_some(Bitboard::EMPTY));
}
