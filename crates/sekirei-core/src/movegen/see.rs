//! Static exchange evaluation.

use super::*;

/// Static exchange evaluation on bitboards: the material result of the capture
/// `m` followed by the best sequence of recaptures on its square, each side
/// free to stop. The board is not changed, so this is much cheaper than
/// playing the exchange out. Pins and promotions after the first move are
/// ignored; a king recaptures only when no attacker would remain.
pub(crate) fn see_swap(board: &Board, m: Move) -> i32 {
    if m.from.is_none() || board.piece_at(m.to).is_none() {
        return 0;
    }
    see_exchange(board, m)
}

// The attack-shape union `gold_like` is deliberately not a value group:
// tokin/promoted lance/promoted knight cost 600, promoted silver 640, gold 680.
// One list drives both the unrolled probes and the compile-time value checks.
#[cfg(any(feature = "see_lva_groups", test))]
macro_rules! see_lva_group_list {
    ($visit:ident) => {
        $visit!(
            [Ou],
            [Fu],
            [Kyou],
            [Kei],
            [Tokin, Narikyo, Narikei],
            [Gin, Narigin],
            [Kin],
            [Kaku],
            [Hisha],
            [Uma],
            [Ryu]
        )
    };
}

#[cfg(any(feature = "see_lva_groups", test))]
const _: () = {
    macro_rules! kind_groups {
        ($( [$($kind:ident),+] ),+) => {
            [$( &[$(PieceKind::$kind),+] as &[PieceKind] ),+]
        };
    }
    let groups: [&[PieceKind]; 11] = see_lva_group_list!(kind_groups);
    let mut seen = 0u32;
    let mut group = 0;
    while group < groups.len() {
        let value = crate::eval::PIECE_VALUE[groups[group][0].index()];
        if group > 0 {
            assert!(crate::eval::PIECE_VALUE[groups[group - 1][0].index()] < value);
        }
        let mut member = 0;
        while member < groups[group].len() {
            let kind = groups[group][member];
            let bit = 1u32 << kind.index();
            assert!(seen & bit == 0);
            assert!(crate::eval::PIECE_VALUE[kind.index()] == value);
            seen |= bit;
            member += 1;
        }
        group += 1;
    }
    assert!(seen == (1u32 << PieceKind::COUNT) - 1);
};

/// Pick exactly the scalar scan's minimum `(piece value, square index)`.
/// Only multi-attacker sets inspect value groups; empty/single sets retain
/// a direct mailbox path. The exchange loop owns king legality and occupancy.
#[cfg(any(feature = "see_lva_groups", test))]
#[inline]
pub(super) fn least_attacker_grouped(
    board: &Board,
    side: Color,
    attackers: Bitboard,
) -> Option<(Square, i32, PieceKind)> {
    let mut remaining = attackers;
    let first = remaining.pop_lsb()?;
    if remaining.is_empty() {
        return board.piece_at(first).map(|piece| {
            (
                first,
                crate::eval::PIECE_VALUE[piece.kind.index()],
                piece.kind,
            )
        });
    }
    macro_rules! probe_groups {
        ($( [$($kind:ident),+] ),+) => {
            $(
                {
                    let mut candidates = attackers
                        & (Bitboard::EMPTY $(| board.pieces(side, PieceKind::$kind))+);
                    if let Some(square) = candidates.pop_lsb() {
                        return board.piece_at(square).map(|piece| {
                            (square, crate::eval::PIECE_VALUE[piece.kind.index()], piece.kind)
                        });
                    }
                }
            )+
        };
    }
    see_lva_group_list!(probe_groups);
    None
}

/// Static exchange evaluation of any move, including quiet moves and drops:
/// the moved or dropped piece stands on `m.to` and the opponent may start
/// capturing it. A quiet move that cannot be won scores 0 (or its promotion
/// gain); one that hangs material scores negative.
pub(crate) fn see_exchange(board: &Board, m: Move) -> i32 {
    use crate::eval::PIECE_VALUE;
    let value = |kind: PieceKind| PIECE_VALUE[kind.index()];
    let to = m.to;
    let mut gain = [0i32; 40];
    let mut on_square = value(m.piece_kind);
    gain[0] = board.piece_at(to).map_or(0, |victim| value(victim.kind));
    if m.promote {
        let promoted = value(m.piece_kind.promoted());
        gain[0] += promoted - on_square;
        on_square = promoted;
    }
    let mut occupied = match m.from {
        Some(from) => board.occ().and_not(Bitboard::from_square(from)),
        None => board.occ(),
    };
    let mut side = board.side_to_move.flip();
    let mut depth = 0;
    loop {
        let attackers = attackers_to_square(board, to, side, occupied) & occupied;
        #[cfg(feature = "see_lva_groups")]
        let least = least_attacker_grouped(board, side, attackers);
        #[cfg(not(feature = "see_lva_groups"))]
        let least = {
            let mut remaining = attackers;
            let mut least: Option<(Square, i32, PieceKind)> = None;
            while let Some(sq) = remaining.pop_lsb() {
                let Some(piece) = board.piece_at(sq) else {
                    continue;
                };
                let v = value(piece.kind);
                if least.is_none_or(|(_, best, _)| v < best) {
                    least = Some((sq, v, piece.kind));
                }
            }
            least
        };
        let Some((sq, v, kind)) = least else { break };
        let after = occupied.and_not(Bitboard::from_square(sq));
        if kind == PieceKind::Ou
            && !(attackers_to_square(board, to, side.flip(), after) & after).is_empty()
        {
            break;
        }
        depth += 1;
        if depth == gain.len() {
            break;
        }
        gain[depth] = on_square - gain[depth - 1];
        on_square = v;
        occupied = after;
        side = side.flip();
    }
    while depth > 0 {
        gain[depth - 1] = -(-gain[depth - 1]).max(gain[depth]);
        depth -= 1;
    }
    gain[0]
}

// ---- Move generation helpers ----
