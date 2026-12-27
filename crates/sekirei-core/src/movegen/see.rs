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
        let least = least_attacker(board, to, side, occupied);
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

/// `see_exchange(board, m) >= threshold`, stopping as soon as the answer is
/// known instead of playing the exchange out.
pub(crate) fn see_at_least(board: &Board, m: Move, threshold: i32) -> bool {
    use crate::eval::PIECE_VALUE;
    let value = |kind: PieceKind| PIECE_VALUE[kind.index()];
    let to = m.to;
    let mut on_square = value(m.piece_kind);
    let mut gain = board.piece_at(to).map_or(0, |victim| value(victim.kind));
    if m.promote {
        let promoted = value(m.piece_kind.promoted());
        gain += promoted - on_square;
        on_square = promoted;
    }
    // How far the side that just captured is above what it needs.
    let mut swap = gain - threshold;
    if swap < 0 {
        return false;
    }
    swap = on_square - swap;
    if swap <= 0 {
        return true;
    }
    let mut occupied = match m.from {
        Some(from) => board.occ().and_not(Bitboard::from_square(from)),
        None => board.occ(),
    };
    let mut side = board.side_to_move.flip();
    let mut holds = true;
    while let Some((sq, v, kind)) = least_attacker(board, to, side, occupied) {
        let after = occupied.and_not(Bitboard::from_square(sq));
        if kind == PieceKind::Ou
            && !(attackers_to_square(board, to, side.flip(), after) & after).is_empty()
        {
            break;
        }
        holds = !holds;
        if kind == PieceKind::Ou {
            break;
        }
        swap = v - swap;
        if swap < i32::from(holds) {
            break;
        }
        occupied = after;
        side = side.flip();
    }
    holds
}

// A pawn can bypass the full attack scan only if the king is the
// sole cheaper exchange attacker.
const _: () = {
    use crate::eval::PIECE_VALUE;
    let pawn = PieceKind::Fu.index();
    let king = PieceKind::Ou.index();
    assert!(PIECE_VALUE[king] < PIECE_VALUE[pawn]);
    let mut kind = 0;
    while kind < PieceKind::COUNT {
        if kind != pawn && kind != king {
            assert!(PIECE_VALUE[pawn] < PIECE_VALUE[kind]);
        }
        kind += 1;
    }
};

/// The cheapest piece of `side` attacking `to`, first square in board order.
#[inline]
fn least_attacker(
    board: &Board,
    to: Square,
    side: Color,
    occupied: Bitboard,
) -> Option<(Square, i32, PieceKind)> {
    use crate::eval::PIECE_VALUE;
    let target = to.index() as usize;
    let pawns =
        PAWN_ATTACKS[side.flip().index()][target] & board.pieces(side, PieceKind::Fu) & occupied;
    if let Some(pawn) = pawns.lsb() {
        let kings = KING_ATTACKS[target] & board.pieces(side, PieceKind::Ou) & occupied;
        let (square, kind) = kings
            .lsb()
            .map_or((pawn, PieceKind::Fu), |king| (king, PieceKind::Ou));
        return Some((square, PIECE_VALUE[kind.index()], kind));
    }

    let mut remaining = attackers_to_square(board, to, side, occupied) & occupied;
    let mut least: Option<(Square, i32, PieceKind)> = None;
    while let Some(sq) = remaining.pop_lsb() {
        let Some(piece) = board.piece_at(sq) else {
            continue;
        };
        let v = PIECE_VALUE[piece.kind.index()];
        if least.is_none_or(|(_, best, _)| v < best) {
            least = Some((sq, v, piece.kind));
        }
    }
    least
}

// ---- Move generation helpers ----
