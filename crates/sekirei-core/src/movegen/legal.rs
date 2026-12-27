//! Legal move generation.

use super::*;

// ---- Public move generation ----

/// Generate all pseudo-legal moves (king-left-in-check not filtered; nifu / stuck already excluded)
pub fn generate_moves(board: &Board) -> Vec<Move> {
    let mut moves = Vec::with_capacity(128);
    generate_moves_into(board, &mut moves);
    moves
}

/// Generate pseudo-legal moves into a caller-owned reusable buffer.
pub fn generate_moves_into(board: &Board, moves: &mut Vec<Move>) {
    generate_moves_into_sink(board, moves);
}

/// Generate pseudo-legal moves into a reusable fixed-capacity list.
#[inline(always)]
pub(crate) fn generate_moves_into_fixed(board: &Board, moves: &mut FixedMoveList) {
    generate_moves_into_sink(board, moves);
}

#[inline(always)]
pub(super) fn generate_moves_into_sink(board: &Board, moves: &mut impl MoveSink) {
    generate_moves_with_drop_mask_into_sink(board, Bitboard::FULL, moves);
}

/// Pseudo-legal moves like [`generate_moves_into_sink`], with drops limited
/// to `drop_mask`. Board moves are not restricted.
#[inline(always)]
pub(super) fn generate_moves_with_drop_mask_into_sink(
    board: &Board,
    drop_mask: Bitboard,
    moves: &mut impl MoveSink,
) {
    let color = board.side_to_move;
    let own = board.occ_for(color);
    let enemy = board.occ_for(color.flip());
    let context = MoveGenContext {
        own,
        enemy,
        occ: own | enemy,
    };
    moves.clear();
    generate_non_king_moves_into::<false>(
        board,
        color,
        MoveRestrictions::PSEUDO,
        Bitboard::EMPTY,
        moves,
    );

    gen_plain_step_attacks::<false>(
        board,
        color,
        PieceKind::Ou,
        &KING_ATTACKS,
        context,
        MoveRestrictions::PSEUDO,
        moves,
    );

    if board.hand(color).is_empty() || drop_mask.is_empty() {
        return;
    }
    gen_drops(board, color, drop_mask, moves);
}

/// Check whether the current position is uchifuzume (drop-pawn checkmate).
/// The caller must have just dropped a pawn on `pawn`, and must have already
/// established that it checks `opponent`; this avoids repeating that attack
/// query in the only exceptional drop path.
pub(super) fn is_uchifuzume(board: &mut Board, opponent: Color, pawn: Square) -> bool {
    debug_assert!(is_in_check(board, opponent));

    // A pawn gives an adjacent check, so no interposition can answer it. If
    // the king has an escape square, the position is immediately known to be
    // non-mate; avoid generating every opposing drop just to discover that.
    if let Some(king) = board.king_square(opponent) {
        let mut targets = KING_ATTACKS[king.index() as usize]
            .and_not(board.occ_for(opponent))
            .and_not(board.pieces(opponent.flip(), PieceKind::Ou));
        while let Some(to) = targets.pop_lsb() {
            let m = Move::normal(king, to, PieceKind::Ou, false);
            if king_destination_is_safe(board, opponent, m) {
                return false;
            }
        }
    }

    // With no king escape, the only response to an adjacent pawn check is to
    // capture that pawn. A non-king attacker that is not pinned can do so;
    // pieces pinned along the pawn's file remain valid capturers because they
    // continue to block the pin line after moving onto the pawn.
    let non_king = board
        .occ_for(opponent)
        .and_not(board.pieces(opponent, PieceKind::Ou));
    if non_king.is_empty() {
        return true;
    }
    let constraints = king_constraints(
        board,
        board.king_square(opponent).expect("king checked"),
        opponent,
        None,
    );
    let attackers = attackers_to_square(board, pawn, opponent, board.occ()) & non_king;
    let file = Bitboard::file_bb(pawn.file_0());
    // A pinned piece may capture on the pin file.  Rephrase
    // `attackers & (!pinned | file)` using valid-bitboard subtraction so the
    // hot probe does not materialize and mask a full-width complement.
    attackers
        .and_not(constraints.pinned.and_not(file))
        .is_empty()
}

/// Check king escapes for a pawn-drop check using virtual occupancy only.
/// The dropped pawn attacks the king's current square, not any other escape
/// square, so it does not need to be inserted into the attacker's bitboards.
#[inline]
pub(super) fn pawn_drop_has_king_escape(board: &Board, opponent: Color, pawn: Square) -> bool {
    let Some(king) = board.king_square(opponent) else {
        return false;
    };
    let mut targets = KING_ATTACKS[king.index() as usize]
        .and_not(board.occ_for(opponent))
        .and_not(board.pieces(opponent.flip(), PieceKind::Ou));
    while let Some(to) = targets.pop_lsb() {
        let mut occupied = board.occ();
        occupied.unset(king);
        occupied.set(pawn);
        occupied.set(to);
        if !is_attacked_with_occupancy(board, to, opponent.flip(), occupied) {
            return true;
        }
    }
    false
}

/// Count legal drops without materializing every candidate. Only a pawn drop
/// that gives check needs the comparatively expensive uchifuzume probe.
#[inline]
pub(super) fn count_legal_drops(
    board: &mut Board,
    mover: Color,
    opponent: Color,
    opponent_king: Bitboard,
    allowed: Bitboard,
) -> u64 {
    let hand = *board.hand(mover);
    let occupied = board.occ();
    let base_targets = allowed.and_not(occupied);
    let checking_pawn_origins = opponent_king
        .lsb()
        .map(|king| PAWN_ATTACKS[opponent.index()][king.index() as usize])
        .unwrap_or(Bitboard::EMPTY);
    let mut count = 0u64;

    for kind in hand.iter() {
        let targets = drop_targets(board, mover, kind, base_targets);
        count += u64::from(targets.popcount());
        if kind != PieceKind::Fu {
            continue;
        }

        let mut checking_targets = targets & checking_pawn_origins;
        while let Some(to) = checking_targets.pop_lsb() {
            if pawn_drop_has_king_escape(board, opponent, to) {
                continue;
            }
            let tok = board.do_pawn_drop_for_probe(mover, to);
            if is_uchifuzume(board, opponent, to) {
                count -= 1;
            }
            board.undo_pawn_drop_for_probe(tok);
        }
    }
    count
}

/// Generate legal drops directly into the caller's output. Non-pawn drops and
/// non-checking pawn drops are legal after the shared rank/nifu/evasion masks;
/// only the single possible checking pawn square needs an uchifuzume probe.
#[inline]
pub(super) fn generate_legal_drops(
    board: &mut Board,
    mover: Color,
    opponent: Color,
    opponent_king: Bitboard,
    allowed: Bitboard,
    moves: &mut impl MoveSink,
) {
    let hand = *board.hand(mover);
    let present = hand.present_mask();
    let occupied = board.occ();
    let base_targets = allowed.and_not(occupied);
    let checking_pawn_origins = opponent_king
        .lsb()
        .map(|king| PAWN_ATTACKS[opponent.index()][king.index() as usize])
        .unwrap_or(Bitboard::EMPTY);

    if (present & 1) != 0 {
        let mut targets = drop_targets(board, mover, PieceKind::Fu, base_targets);
        // There is at most one pawn-drop square that gives check. Probe that
        // square, then remove it from the bulk set only when it is mate. A
        // single bulk write preserves bit-scan order without splitting the
        // ordinary destinations around the exceptional square.
        if let Some(checking_to) = (targets & checking_pawn_origins).lsb()
            && !pawn_drop_has_king_escape(board, opponent, checking_to)
        {
            let tok = board.do_pawn_drop_for_probe(mover, checking_to);
            if is_uchifuzume(board, opponent, checking_to) {
                targets.unset(checking_to);
            }
            board.undo_pawn_drop_for_probe(tok);
        }
        moves.push_drop_targets(PieceKind::Fu, targets);
    }
    gen_drop_kind(board, mover, PieceKind::Kyou, base_targets, present, moves);
    gen_drop_kind(board, mover, PieceKind::Kei, base_targets, present, moves);
    gen_drop_kind(board, mover, PieceKind::Gin, base_targets, present, moves);
    gen_drop_kind(board, mover, PieceKind::Kin, base_targets, present, moves);
    gen_drop_kind(board, mover, PieceKind::Kaku, base_targets, present, moves);
    gen_drop_kind(board, mover, PieceKind::Hisha, base_targets, present, moves);
}

/// A legal adjacent checking drop that forces exactly one reply.
pub(crate) fn has_single_reply_contact_check_drop(board: &mut Board) -> bool {
    let mover = board.side_to_move;
    let defender = mover.flip();
    let Some(king) = board.king_square(defender) else {
        return false;
    };
    if is_in_check(board, mover) {
        return false;
    }
    let checks = CheckSquares::new(board);
    let contact = KING_ATTACKS[king.index() as usize] & checks.drop_squares();
    let defender_king = board.pieces(defender, PieceKind::Ou);
    let mut drops = FixedMoveList::default();
    generate_legal_drops(board, mover, defender, defender_king, contact, &mut drops);
    for &mv in drops.as_slice() {
        if !checks.gives_direct_check(mv) {
            continue;
        }
        let undo = board.do_move_without_eval(mv);
        let forced = count_legal_moves(board) == 1;
        board.undo_move_without_eval(undo);
        if forced {
            return true;
        }
    }
    false
}

/// A legal adjacent checking capture whose two evasions both move the king.
pub(crate) fn has_king_only_contact_check_capture(board: &mut Board) -> bool {
    let Some(king) = board.king_square(board.side_to_move.flip()) else {
        return false;
    };
    let contact = KING_ATTACKS[king.index() as usize];
    for &mv in MoveBuffer::captures(board).as_slice() {
        if !contact.contains(mv.to) || !move_gives_direct_check(board, mv) {
            continue;
        }
        let undo = board.do_move_without_eval(mv);
        let replies = MoveBuffer::legal(board);
        let moves = replies.as_slice();
        let forces_king =
            moves.len() == 2 && moves.iter().all(|reply| reply.piece_kind == PieceKind::Ou);
        board.undo_move_without_eval(undo);
        if forces_king {
            return true;
        }
    }
    false
}

/// Count how many safe neighboring destinations a king has, stopping as
/// soon as it exceeds the cap. The defender need not be the side to move.
pub(crate) fn king_mobility_at_most(board: &Board, defender: Color, cap: u32) -> bool {
    let Some(king) = board.king_square(defender) else {
        return false;
    };
    let mut targets = KING_ATTACKS[king.index() as usize]
        .and_not(board.occ_for(defender))
        .and_not(board.pieces(defender.flip(), PieceKind::Ou));
    let mut escapes = 0;
    while let Some(to) = targets.pop_lsb() {
        if king_destination_is_safe(
            board,
            defender,
            Move::normal(king, to, PieceKind::Ou, false),
        ) {
            escapes += 1;
            if escapes > cap {
                return false;
            }
        }
    }
    true
}

/// Squares attacked by one piece, with `occupied` as the ray blockers.
pub(super) fn piece_attacks(
    kind: PieceKind,
    color: Color,
    sq: Square,
    occupied: Bitboard,
) -> Bitboard {
    let i = sq.index() as usize;
    let c = color.index();
    match kind {
        PieceKind::Fu => PAWN_ATTACKS[c][i],
        PieceKind::Kei => KNIGHT_ATTACKS[c][i],
        PieceKind::Gin => SILVER_ATTACKS[c][i],
        PieceKind::Kin
        | PieceKind::Tokin
        | PieceKind::Narikyo
        | PieceKind::Narikei
        | PieceKind::Narigin => GOLD_ATTACKS[c][i],
        PieceKind::Kyou => sliding_attacks_index(
            sq,
            occupied,
            match color {
                Color::Black => 0,
                Color::White => 1,
            },
        ),
        PieceKind::Kaku => (4..8).fold(Bitboard::EMPTY, |acc, d| {
            acc | sliding_attacks_index(sq, occupied, d)
        }),
        PieceKind::Hisha => (0..4).fold(Bitboard::EMPTY, |acc, d| {
            acc | sliding_attacks_index(sq, occupied, d)
        }),
        PieceKind::Ou => KING_ATTACKS[i],
        PieceKind::Uma => {
            piece_attacks(PieceKind::Kaku, color, sq, occupied) | ORTHOGONAL_STEP_ATTACKS[i]
        }
        PieceKind::Ryu => {
            piece_attacks(PieceKind::Hisha, color, sq, occupied) | DIAGONAL_STEP_ATTACKS[i]
        }
    }
}

/// Validate one TT candidate without generating any sibling moves.
/// Movement, promotion, pin/evasion and pawn-drop rules share the full
/// generator's predicates. No evaluator updates or move-list allocation.
pub(crate) fn is_legal_move(board: &mut Board, m: Move) -> bool {
    if m.to.index() >= 81 || m.from.is_some_and(|from| from.index() >= 81) {
        return false;
    }
    let mover = board.side_to_move;
    let opponent = mover.flip();
    if board
        .piece_at(m.to)
        .is_some_and(|p| p.color == mover || p.kind == PieceKind::Ou)
    {
        return false;
    }
    if let Some(from) = m.from {
        if !board
            .piece_at(from)
            .is_some_and(|p| p.color == mover && p.kind == m.piece_kind)
        {
            return false;
        }
        let (zone, stuck) = promotion_masks(m.piece_kind, mover);
        if m.promote {
            if !m.piece_kind.is_promotable() || !(zone.contains(from) || zone.contains(m.to)) {
                return false;
            }
        } else if stuck.contains(m.to) {
            return false;
        }
        if !piece_attacks(m.piece_kind, mover, from, board.occ()).contains(m.to) {
            return false;
        }
        if m.piece_kind == PieceKind::Ou {
            return board.king_square(mover) == Some(from)
                && king_destination_is_safe(board, mover, m);
        }
        let constraints = current_king_constraints(board, None);
        if checker_count(constraints.checkers) >= 2 {
            return false;
        }
        let restrictions = MoveRestrictions {
            allowed: if constraints.checkers.is_empty() {
                Bitboard::FULL
            } else {
                constraints.evasion_mask
            },
            pinned: constraints.pinned,
            king: board.king_square(mover),
            unrestricted: false,
        };
        return restrictions
            .targets::<true>(from, Bitboard::from_square(m.to))
            .contains(m.to);
    }
    if m.promote
        || !m.piece_kind.is_hand_piece()
        || board.hand(mover).get(m.piece_kind) == 0
        || board.piece_at(m.to).is_some()
        || !drop_targets(board, mover, m.piece_kind, Bitboard::from_square(m.to)).contains(m.to)
    {
        return false;
    }
    let constraints = current_king_constraints(board, None);
    if checker_count(constraints.checkers) >= 2
        || (!constraints.checkers.is_empty() && !constraints.evasion_mask.contains(m.to))
    {
        return false;
    }
    if m.piece_kind == PieceKind::Fu
        && board.king_square(opponent).is_some_and(|king| {
            PAWN_ATTACKS[opponent.index()][king.index() as usize].contains(m.to)
        })
        && !pawn_drop_has_king_escape(board, opponent, m.to)
    {
        let tok = board.do_pawn_drop_for_probe(mover, m.to);
        let mate = is_uchifuzume(board, opponent, m.to);
        board.undo_pawn_drop_for_probe(tok);
        return !mate;
    }
    true
}

/// Generate fully legal moves, including king-safety and uchifuzume checks.
pub fn generate_legal_moves(board: &mut Board) -> Vec<Move> {
    let mut legals = take_move_buffer();
    generate_legal_moves_into(board, &mut legals);
    legals
}

/// Generate fully legal moves into a caller-owned reusable buffer.
#[inline(always)]
pub fn generate_legal_moves_into(board: &mut Board, legals: &mut Vec<Move>) {
    // A fresh public Vec otherwise grows through several allocator rounds on
    // ordinary positions. Reusable callers already retain their capacity, so
    // keep this branch limited to the genuinely cold path.
    if legals.capacity() == 0 {
        legals.reserve(128);
    }
    // The dynamic Vec sink pays one length/capacity update per generated move.
    // Once several drop families are present, generate into the batch-writing
    // fixed sink and copy the completed slice in one operation. Keep the
    // direct path for ordinary positions, where the temporary fixed list and
    // copy would cost more than they save.
    if board.hand(board.side_to_move).present_mask().count_ones() >= 1 {
        with_fixed_move_buffer(|fixed| {
            generate_legal_moves_into_sink(board, fixed, None);
            legals.clear();
            legals.extend_from_slice(fixed.as_slice());
        });
        return;
    }
    generate_legal_moves_into_sink(board, legals, None);
}

/// Generate legal moves directly into a reusable sink without an intermediate
/// pseudo-move list.
#[inline(always)]
pub(super) fn generate_legal_moves_into_sink(
    board: &mut Board,
    legals: &mut impl MoveSink,
    known_checkers: Option<Bitboard>,
) {
    legals.clear();
    let mover = board.side_to_move;
    let opponent = mover.flip();
    let opponent_king = board.pieces(opponent, PieceKind::Ou);
    let king = board.king_square(mover);

    let constraints = current_king_constraints(board, known_checkers);
    let checker_count = checker_count(constraints.checkers);
    let allowed = (if checker_count == 0 {
        Bitboard::FULL
    } else {
        constraints.evasion_mask
    })
    .and_not(opponent_king);
    let restrictions = MoveRestrictions {
        allowed,
        pinned: constraints.pinned,
        king,
        unrestricted: false,
    };

    // A double check can only be answered by moving the king. Otherwise,
    // apply check and pin masks while generating so that legal moves do not
    // need a second full-list filtering pass.
    if checker_count == 0 && constraints.pinned.is_empty() {
        generate_non_king_moves_into::<false>(
            board,
            mover,
            MoveRestrictions::PSEUDO,
            opponent_king,
            legals,
        );
    } else if checker_count < 2 {
        if constraints.pinned.is_empty() {
            // A single check still needs `allowed`, but without pinned pieces
            // it does not need the per-target pin-ray test.
            generate_non_king_moves_into::<false>(
                board,
                mover,
                restrictions,
                Bitboard::EMPTY,
                legals,
            );
        } else {
            generate_non_king_moves_into::<true>(
                board,
                mover,
                restrictions,
                Bitboard::EMPTY,
                legals,
            );
        }
    }

    if let Some(king) = king {
        let mut targets = KING_ATTACKS[king.index() as usize]
            .and_not(board.occ_for(mover))
            .and_not(opponent_king);
        while let Some(to) = targets.pop_lsb() {
            if king_destination_is_safe(board, mover, Move::normal(king, to, PieceKind::Ou, false))
            {
                legals.push_normal(king, to, PieceKind::Ou, false);
            }
        }
    }

    if checker_count >= 2 || board.hand(mover).is_empty() {
        return;
    }
    generate_legal_drops(board, mover, opponent, opponent_king, allowed, legals);
}

/// Count legal moves without materializing the output list. King destinations
/// and the sole possible checking pawn-drop square still receive full legality
/// checks.
pub(crate) fn count_legal_moves(board: &mut Board) -> u64 {
    let mover = board.side_to_move;
    let opponent = mover.flip();
    let opponent_king = board.pieces(opponent, PieceKind::Ou);
    let king = board.king_square(mover);
    let constraints = current_king_constraints(board, None);
    let checker_count = checker_count(constraints.checkers);
    let allowed = (if checker_count == 0 {
        Bitboard::FULL
    } else {
        constraints.evasion_mask
    })
    .and_not(opponent_king);
    let mut counter = MoveCounter::default();

    if checker_count == 0 && constraints.pinned.is_empty() {
        generate_non_king_moves_into::<false>(
            board,
            mover,
            MoveRestrictions {
                allowed,
                pinned: Bitboard::EMPTY,
                king,
                unrestricted: false,
            },
            Bitboard::EMPTY,
            &mut counter,
        );
    } else if checker_count < 2 {
        let restrictions = MoveRestrictions {
            allowed,
            pinned: constraints.pinned,
            king,
            unrestricted: false,
        };
        if constraints.pinned.is_empty() {
            generate_non_king_moves_into::<false>(
                board,
                mover,
                restrictions,
                Bitboard::EMPTY,
                &mut counter,
            );
        } else {
            generate_non_king_moves_into::<true>(
                board,
                mover,
                restrictions,
                Bitboard::EMPTY,
                &mut counter,
            );
        }
    }

    if let Some(king) = king {
        let mut targets = KING_ATTACKS[king.index() as usize]
            .and_not(board.occ_for(mover))
            .and_not(opponent_king);
        while let Some(to) = targets.pop_lsb() {
            if king_destination_is_safe(board, mover, Move::normal(king, to, PieceKind::Ou, false))
            {
                counter.count += 1;
            }
        }
    }

    if checker_count >= 2 || board.hand(mover).is_empty() {
        return counter.count;
    }
    counter.count + count_legal_drops(board, mover, opponent, opponent_king, allowed)
}

/// Generate legal capture moves only (no drops, no quiet moves).
/// Used by quiescence search to resolve tactical sequences at the horizon.
pub fn generate_legal_captures(board: &mut Board) -> Vec<Move> {
    let mut legals = take_move_buffer();
    generate_legal_captures_into(board, &mut legals);
    legals
}

/// Generate legal captures into a caller-owned reusable buffer.
pub fn generate_legal_captures_into(board: &mut Board, legals: &mut Vec<Move>) {
    generate_legal_captures_into_sink(board, legals, false);
}

#[inline]
pub(super) fn generate_legal_captures_into_sink(
    board: &mut Board,
    legals: &mut impl MoveSink,
    known_not_in_check: bool,
) {
    legals.clear();
    let mover = board.side_to_move;
    let king = board.king_square(mover);
    let constraints =
        current_king_constraints(board, known_not_in_check.then_some(Bitboard::EMPTY));
    let checker_count = checker_count(constraints.checkers);
    let opponent_king = board.pieces(mover.flip(), PieceKind::Ou);
    let allowed = (if checker_count == 0 {
        Bitboard::FULL
    } else {
        constraints.evasion_mask
    })
    .and_not(opponent_king);
    if checker_count == 0 && constraints.pinned.is_empty() {
        generate_non_king_captures_into::<false>(
            board,
            mover,
            MoveRestrictions {
                allowed,
                pinned: Bitboard::EMPTY,
                king,
                unrestricted: false,
            },
            legals,
        );
    } else if checker_count < 2 {
        let restrictions = MoveRestrictions {
            allowed,
            pinned: constraints.pinned,
            king,
            unrestricted: false,
        };
        if constraints.pinned.is_empty() {
            generate_non_king_captures_into::<false>(board, mover, restrictions, legals);
        } else {
            generate_non_king_captures_into::<true>(board, mover, restrictions, legals);
        }
    }

    if let Some(king) = king {
        let mut targets = (KING_ATTACKS[king.index() as usize] & board.occ_for(mover.flip()))
            .and_not(opponent_king);
        while let Some(to) = targets.pop_lsb() {
            let m = Move::normal(king, to, PieceKind::Ou, false);
            if king_destination_is_safe(board, mover, m) {
                legals.push(m);
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static VALIDATED_TACTICAL_CACHE_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Generate the tactical subset used by SEARCH_V2 outside check: legal
/// captures and legal non-capturing pawn promotions. Drops and other quiet
/// moves are deliberately deferred until the search reaches its quiet stage.
#[inline]
pub(super) fn generate_legal_v2_tacticals_into_sink<const REUSE_VALIDATED: bool>(
    board: &mut Board,
    legals: &mut impl MoveSink,
) {
    legals.clear();
    let mover = board.side_to_move;
    let opponent = mover.flip();
    let opponent_king = board.pieces(opponent, PieceKind::Ou);
    let king = board.king_square(mover);
    let constraints = if REUSE_VALIDATED {
        match board.legality_cache() {
            Some((checkers, pinned, evasion_mask)) if checkers.is_empty() => {
                #[cfg(test)]
                VALIDATED_TACTICAL_CACHE_HITS.with(|hits| hits.set(hits.get() + 1));
                KingConstraints {
                    checkers,
                    pinned,
                    evasion_mask,
                }
            }
            _ => current_king_constraints(board, Some(Bitboard::EMPTY)),
        }
    } else {
        current_king_constraints(board, Some(Bitboard::EMPTY))
    };
    debug_assert!(constraints.checkers.is_empty());
    let restrictions = MoveRestrictions {
        allowed: Bitboard::FULL.and_not(opponent_king),
        pinned: constraints.pinned,
        king,
        unrestricted: false,
    };
    if constraints.pinned.is_empty() {
        generate_non_king_v2_tacticals_into::<false, true>(board, mover, restrictions, legals);
    } else {
        generate_non_king_v2_tacticals_into::<true, true>(board, mover, restrictions, legals);
    }

    if let Some(king) = king {
        let mut targets =
            (KING_ATTACKS[king.index() as usize] & board.occ_for(opponent)).and_not(opponent_king);
        while let Some(to) = targets.pop_lsb() {
            let m = Move::normal(king, to, PieceKind::Ou, false);
            if king_destination_is_safe(board, mover, m) {
                legals.push(m);
            }
        }
    }
}

/// Generate the complementary quiet subset used by SEARCH_V2 outside check.
///
/// Opposing pieces are treated as excluded destinations while retaining their
/// ray occupancy, so capture targets are never materialized. Non-capturing
/// pawn promotions are removed because the tactical stage already emitted
/// them. The remaining order matches the full legal list after filtering.
#[inline]
pub(super) fn generate_legal_v2_quiets_into_sink(
    board: &mut Board,
    legals: &mut FixedMoveList,
    keep: impl Fn(Move) -> bool,
) {
    legals.clear();
    let mover = board.side_to_move;
    let opponent = mover.flip();
    let opponent_occ = board.occ_for(opponent);
    let opponent_king = board.pieces(opponent, PieceKind::Ou);
    let king = board.king_square(mover);
    let constraints = current_king_constraints(board, Some(Bitboard::EMPTY));
    debug_assert!(constraints.checkers.is_empty());
    let restrictions = MoveRestrictions {
        allowed: Bitboard::FULL.and_not(opponent_king),
        pinned: constraints.pinned,
        king,
        unrestricted: false,
    };
    if constraints.pinned.is_empty() {
        generate_non_king_moves_into::<false>(
            board,
            mover,
            MoveRestrictions::PSEUDO,
            opponent_occ,
            legals,
        );
    } else {
        generate_non_king_moves_into::<true>(board, mover, restrictions, opponent_occ, legals);
    }

    if let Some(king) = king {
        let mut targets = KING_ATTACKS[king.index() as usize]
            .and_not(board.occ_for(mover))
            .and_not(opponent_occ);
        while let Some(to) = targets.pop_lsb() {
            let m = Move::normal(king, to, PieceKind::Ou, false);
            if king_destination_is_safe(board, mover, m) {
                legals.push(m);
            }
        }
    }

    if !board.hand(mover).is_empty() {
        generate_legal_drops(
            board,
            mover,
            opponent,
            opponent_king,
            Bitboard::FULL.and_not(opponent_king),
            legals,
        );
    }
    // One pass over the list for both filters.
    legals.retain(|m| !(m.promote && m.piece_kind == PieceKind::Fu) && keep(*m));
}
