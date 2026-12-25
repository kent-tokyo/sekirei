//! Checkers, pins and evasion targets for the side to move.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct KingConstraints {
    pub(super) checkers: Bitboard,
    pub(super) evasion_mask: Bitboard,
    pub(super) pinned: Bitboard,
}

/// Read-only result of the legality-constraint diagnostic probe.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegalityConstraintSnapshot {
    pub checkers: Bitboard,
    pub evasion_mask: Bitboard,
    pub pinned: Bitboard,
}

/// Return the checker count capped at two. Legal move generation only needs
/// to distinguish no check, single check, and double check; a full popcount is
/// unnecessary on the cached ordinary-position path.
#[inline(always)]
pub(super) fn checker_count(checkers: Bitboard) -> u32 {
    if checkers.is_empty() {
        0
    } else if (checkers.0 & (checkers.0 - 1)) == 0 {
        1
    } else {
        2
    }
}

/// Compute checkers, the exact single-check evasion mask, and pinned pieces in
/// one pass around the king. The previous implementation walked the same rays
/// once for check detection and again for pin detection, then scanned every
/// opposing piece to build an evasion mask.
pub(super) fn king_constraints(
    board: &Board,
    king: Square,
    defender: Color,
    known_checkers: Option<Bitboard>,
) -> KingConstraints {
    let attacker = defender.flip();
    let occupied = board.occ();
    let attacker_horses = board.pieces(attacker, PieceKind::Uma);
    let attacker_dragons = board.pieces(attacker, PieceKind::Ryu);
    let mut checkers = known_checkers.unwrap_or(Bitboard::EMPTY);
    let mut pinned = Bitboard::EMPTY;

    let king_index = king.index() as usize;
    if known_checkers.is_none() {
        let reverse_color = defender.index();
        let attacker_golds = board.gold_like(attacker);
        checkers |= PAWN_ATTACKS[reverse_color][king_index] & board.pieces(attacker, PieceKind::Fu);
        checkers |=
            KNIGHT_ATTACKS[reverse_color][king_index] & board.pieces(attacker, PieceKind::Kei);
        checkers |=
            SILVER_ATTACKS[reverse_color][king_index] & board.pieces(attacker, PieceKind::Gin);
        checkers |= GOLD_ATTACKS[reverse_color][king_index] & attacker_golds;
        checkers |= ORTHOGONAL_STEP_ATTACKS[king_index] & attacker_horses;
        checkers |= DIAGONAL_STEP_ATTACKS[king_index] & attacker_dragons;
        checkers |= KING_ATTACKS[king_index] & board.pieces(attacker, PieceKind::Ou);
    }

    let orthogonal_sliders = board.rook_sliders(attacker);
    let diagonal_sliders = board.bishop_sliders(attacker);
    let attacker_lances = board.pieces(attacker, PieceKind::Kyou);
    let north_sliders = orthogonal_sliders
        | if attacker == Color::White {
            attacker_lances
        } else {
            Bitboard::EMPTY
        };
    let south_sliders = orthogonal_sliders
        | if attacker == Color::Black {
            attacker_lances
        } else {
            Bitboard::EMPTY
        };
    let aligned_sliders = (ORTHOGONAL_RAYS[king_index] & orthogonal_sliders)
        | (DIAGONAL_RAYS[king_index] & diagonal_sliders)
        | (RAY_ATTACKS[0][king_index] & north_sliders)
        | (RAY_ATTACKS[1][king_index] & south_sliders);

    if !aligned_sliders.is_empty() {
        for (direction, diagonal, candidates) in [
            (Direction::N, false, north_sliders),
            (Direction::S, false, south_sliders),
            (Direction::E, false, orthogonal_sliders),
            (Direction::W, false, orthogonal_sliders),
            (Direction::NE, true, diagonal_sliders),
            (Direction::NW, true, diagonal_sliders),
            (Direction::SE, true, diagonal_sliders),
            (Direction::SW, true, diagonal_sliders),
        ] {
            if (RAY_ATTACKS[direction_index(direction)][king_index] & candidates).is_empty() {
                continue;
            }
            let direction_index = direction_index(direction);
            let Some(first) = first_blocker_on_ray_index(king, occupied, direction_index) else {
                continue;
            };
            let Some(first_piece) = board.piece_at(first) else {
                continue;
            };
            if first_piece.color == attacker {
                if known_checkers.is_none() {
                    let slider = if diagonal {
                        matches!(first_piece.kind, PieceKind::Kaku | PieceKind::Uma)
                    } else {
                        matches!(first_piece.kind, PieceKind::Hisha | PieceKind::Ryu)
                            || (first_piece.kind == PieceKind::Kyou
                                && ((attacker == Color::Black && direction == Direction::S)
                                    || (attacker == Color::White && direction == Direction::N)))
                    };
                    if slider {
                        checkers |= Bitboard::from_square(first);
                    }
                }
                continue;
            }
            if first_piece.color != defender {
                continue;
            }

            if let Some(beyond) = first_blocker_on_ray_index(first, occupied, direction_index) {
                let Some(piece) = board.piece_at(beyond) else {
                    continue;
                };
                let slider = if diagonal {
                    piece.color == attacker
                        && matches!(piece.kind, PieceKind::Kaku | PieceKind::Uma)
                } else {
                    piece.color == attacker
                        && (matches!(piece.kind, PieceKind::Hisha | PieceKind::Ryu)
                            || (matches!(piece.kind, PieceKind::Kyou)
                                && ((attacker == Color::Black && direction == Direction::S)
                                    || (attacker == Color::White && direction == Direction::N))))
                };
                if slider {
                    pinned |= Bitboard::from_square(first);
                }
            }
        }
    }

    let mut evasion_mask = Bitboard::EMPTY;
    if checker_count(checkers) == 1 {
        let checker = checkers.lsb().expect("single checker");
        evasion_mask |= Bitboard::from_square(checker);
        if aligned_sliders.contains(checker) {
            for (direction, opposite) in [
                (0, 1),
                (1, 0),
                (2, 3),
                (3, 2),
                (4, 7),
                (5, 6),
                (6, 5),
                (7, 4),
            ] {
                let king_ray = RAY_ATTACKS[direction][king.index() as usize];
                if king_ray.contains(checker) {
                    evasion_mask |= king_ray & RAY_ATTACKS[opposite][checker.index() as usize];
                    break;
                }
            }
        }
    }

    KingConstraints {
        checkers,
        evasion_mask,
        pinned,
    }
}

#[inline]
pub(super) fn current_king_constraints(
    board: &mut Board,
    known_checkers: Option<Bitboard>,
) -> KingConstraints {
    if known_checkers.is_none()
        && let Some((checkers, pinned, evasion_mask)) = board.legality_cache()
    {
        return KingConstraints {
            checkers,
            evasion_mask,
            pinned,
        };
    }

    let mover = board.side_to_move;
    let computed = board
        .king_square(mover)
        .map(|king| king_constraints(board, king, mover, known_checkers))
        .unwrap_or(KingConstraints {
            checkers: Bitboard::EMPTY,
            evasion_mask: Bitboard::EMPTY,
            pinned: Bitboard::EMPTY,
        });
    if known_checkers.is_none() {
        board.set_legality_cache(computed.checkers, computed.pinned, computed.evasion_mask);
    }
    computed
}
