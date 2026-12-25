//! Principal-variation extraction and the game history seen by the search.

use super::*;

/// Reconstruct a conservative PV without treating non-exact TT bounds as a line.
pub(super) fn extract_pv(tt: &Tt, board: &mut Board, first: Option<Move>, depth: u32) -> Vec<Move> {
    let mut line = Vec::new();
    let mut tokens = Vec::new();
    let mut next = first;
    let max_len = depth as usize;
    while line.len() < max_len {
        let mv = match next {
            Some(mv) => mv,
            None => break,
        };
        let legal = MoveBuffer::legal(board);
        if !legal.as_slice().contains(&mv) {
            break;
        }
        tokens.push(board.do_move(mv));
        line.push(mv);
        next = tt
            .probe(board.hash())
            .filter(|entry| entry.bound == Bound::Exact)
            .and_then(|entry| entry.mv);
    }
    for token in tokens.into_iter().rev() {
        board.undo_move(token);
    }
    line
}

// ============================================================
// Root search with Aspiration Window
// ============================================================

// Test-only mechanism observations; absent from every benchmark executable.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RepetitionFilterStats {
    pub(super) queries: u64,
    pub(super) fast_misses: u64,
    pub(super) exact_scans: u64,
    pub(super) visited_frames: u64,
}

#[cfg(test)]
thread_local! {
    pub(super) static REPETITION_FILTER_STATS: std::cell::Cell<RepetitionFilterStats> =
        const { std::cell::Cell::new(RepetitionFilterStats {
            queries: 0, fast_misses: 0, exact_scans: 0, visited_frames: 0,
        }) };
}

#[cfg(test)]
pub(super) fn record_repetition_filter(update: impl FnOnce(&mut RepetitionFilterStats)) {
    REPETITION_FILTER_STATS.with(|cell| {
        let mut stats = cell.get();
        update(&mut stats);
        cell.set(stats);
    });
}

/// Repetition history as seen from one search node: the game history
/// supplied with the position, followed by the moves of the current line.
///
/// Each frame lives on the stack of the node that made the move and points to
/// its parent, so a move neither allocates nor copies the game history (the
/// owned `PositionHistory::after_move` did both at every node, and its cost
/// grew with the game length). The entry sequence, and so every repetition
/// verdict, is the same as with the owned history.
#[derive(Clone, Copy)]
pub(super) struct SearchHistory<'a> {
    pub(super) game: &'a PositionHistory,
    pub(super) parent: Option<&'a SearchHistory<'a>>,
    /// Bloom filter of hashes in the search line before this frame. A miss is
    /// exact and avoids walking the parent chain; a collision falls back to
    /// the full comparison below.
    pub(super) prior_hashes: u64,
    /// The move that produced this node; `None` for the root, whose position
    /// is the last game entry.
    pub(super) entry: Option<PositionHistoryEntry>,
}

impl<'a> SearchHistory<'a> {
    pub(super) fn root(game: &'a PositionHistory) -> Self {
        SearchHistory {
            game,
            parent: None,
            prior_hashes: 0,
            entry: None,
        }
    }

    #[inline(always)]
    pub(super) fn hash_bits(hash: u64) -> u64 {
        let first = 1u64 << (hash >> 58);
        // Both indices are fixed for the executable. A runtime switch could
        // require a bit that an already-created ancestor never inserted.
        #[cfg(feature = "repetition_filter2")]
        {
            first | (1u64 << ((hash >> 52) & 63))
        }
        #[cfg(not(feature = "repetition_filter2"))]
        {
            first
        }
    }

    #[inline]
    pub(super) fn after_move(
        &'a self,
        hash: u64,
        mover: Color,
        gave_check: bool,
    ) -> SearchHistory<'a> {
        SearchHistory {
            game: self.game,
            parent: Some(self),
            prior_hashes: self.prior_hashes
                | self.entry.map_or(0, |entry| Self::hash_bits(entry.hash)),
            entry: Some(PositionHistoryEntry {
                hash,
                mover: Some(mover),
                gave_check,
            }),
        }
    }

    /// Same verdict as `PositionHistory::outcome_at_current_position` on the
    /// game history extended by the line.
    pub(super) fn outcome_at_current_position(&self) -> Option<RepetitionOutcome> {
        let Some(current) = self.entry else {
            return self.game.outcome_at_current_position();
        };
        let mut count = self.game.count_hash(current.hash);
        // The current frame contributes one occurrence. With fewer than
        // three occurrences in game history and no possible prior line match,
        // fourfold repetition is impossible.
        #[cfg(test)]
        record_repetition_filter(|stats| stats.queries += 1);
        let bits = Self::hash_bits(current.hash);
        if count < 3 && self.prior_hashes & bits != bits {
            #[cfg(test)]
            record_repetition_filter(|stats| stats.fast_misses += 1);
            return None;
        }
        #[cfg(test)]
        record_repetition_filter(|stats| stats.exact_scans += 1);
        let mut frame = Some(self);
        while let Some(f) = frame {
            #[cfg(test)]
            record_repetition_filter(|stats| stats.visited_frames += 1);
            if f.entry.is_some_and(|e| e.hash == current.hash) {
                count += 1;
            }
            frame = f.parent;
        }
        if count < 4 {
            return None;
        }
        let mut line = Vec::new();
        let mut frame = Some(self);
        while let Some(f) = frame {
            line.extend(f.entry);
            frame = f.parent;
        }
        let mut full = self.game.clone();
        for e in line.into_iter().rev() {
            full.push_after_move(
                e.hash,
                e.mover.expect("search moves record their mover"),
                e.gave_check,
            );
        }
        full.outcome_at_current_position()
    }
}

/// Play `m` for the search: the undo token, whether the child is in check,
/// and the child's history frame.
#[inline(always)]
pub(super) fn play<'a>(
    board: &mut Board,
    m: Move,
    history: &'a SearchHistory<'a>,
) -> (MoveToken, bool, SearchHistory<'a>) {
    let mover = board.side_to_move;
    let tok = board.do_move_for_search(m);
    let in_check = is_in_check(board, board.side_to_move);
    let child = history.after_move(board.hash(), mover, in_check);
    (tok, in_check, child)
}
