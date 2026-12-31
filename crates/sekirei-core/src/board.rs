//! `Board`: full shogi position representation (mailbox + bitboards + hands),
//! with `do_move`/`undo_move` for search and `from_sfen`/SFEN round-tripping.
#![allow(clippy::needless_range_loop)] // mailbox/snapshot init loops are clearer with explicit indices
use crate::bitboard::Bitboard;
use crate::color::Color;
use crate::halfkp::{self, HalfKpAcc, HalfKpDelta, HalfKpFeature, HalfKpNetwork};
use crate::hand::Hand;
use crate::mv::{Move, MoveToken};
use crate::nnue;
use crate::nnue::{NnueAcc, NnueWeights};
use crate::piece::{Piece, PieceKind};
use crate::square::Square;
use crate::zobrist;

mod quiet_halfkp;
#[cfg(test)]
mod restore_unit;
pub(crate) use quiet_halfkp::QuietHalfKpToken;
#[cfg(all(test, feature = "tune"))]
pub(crate) use quiet_halfkp::{quiet_halfkp_counts, reset_quiet_halfkp_counts};

/// How many pieces of an unpromoted kind (other than the king) a shogi set has.
fn piece_set_size(kind: PieceKind) -> u8 {
    match kind {
        PieceKind::Fu => 18,
        PieceKind::Kaku | PieceKind::Hisha => 2,
        _ => 4,
    }
}

/// Extract hand piece counts as [[u8; 7]; 2] for NNUE refresh.
/// hand_counts[color_idx][kind_idx] = count (kind_idx: Fu=0..Hisha=6)
fn hand_counts_array(hand: &[Hand; 2]) -> [[u8; 7]; 2] {
    let hand_kinds = [
        PieceKind::Fu,
        PieceKind::Kyou,
        PieceKind::Kei,
        PieceKind::Gin,
        PieceKind::Kin,
        PieceKind::Kaku,
        PieceKind::Hisha,
    ];
    let mut out = [[0u8; 7]; 2];
    for ci in 0..2 {
        for (ki, &kind) in hand_kinds.iter().enumerate() {
            out[ci][ki] = hand[ci].get(kind);
        }
    }
    out
}

/// Map an SFEN piece character to its base (unpromoted) PieceKind.
fn sfen_char_to_base_kind(c: char) -> Option<PieceKind> {
    match c.to_ascii_lowercase() {
        'p' => Some(PieceKind::Fu),
        'l' => Some(PieceKind::Kyou),
        'n' => Some(PieceKind::Kei),
        's' => Some(PieceKind::Gin),
        'g' => Some(PieceKind::Kin),
        'b' => Some(PieceKind::Kaku),
        'r' => Some(PieceKind::Hisha),
        'k' => Some(PieceKind::Ou),
        _ => None,
    }
}

/// Shogi board position — includes an incrementally-updated NNUE accumulator.
#[derive(Clone)]
pub struct Board {
    /// `piece_bb[color][kind]` = bitboard of that piece type for that color
    piece_bb: [[Bitboard; PieceKind::COUNT]; 2],
    /// `occ[color]` = occupancy bitboard for all pieces of that color
    occ: [Bitboard; 2],
    /// Cached occupancy for both colors, avoiding a repeated OR in attack and
    /// move-generation hot paths.
    occupied: Bitboard,
    /// Cached unions used by attack and legality queries.
    gold_like: [Bitboard; 2],
    bishop_sliders: [Bitboard; 2],
    rook_sliders: [Bitboard; 2],
    /// Mailbox for O(1) piece lookup by square
    mailbox: [Option<Piece>; Square::NUM],
    /// Cached king squares, maintained by `put` and `take`.
    king_square: [Option<Square>; 2],
    /// Cached files containing an unpromoted pawn for each side.
    pawn_files: [Bitboard; 2],
    /// Cached legality constraints for the current side to move.
    legality_cache_valid: bool,
    legality_cache_side: Color,
    legality_cache_checkers: Bitboard,
    legality_cache_pinned: Bitboard,
    legality_cache_evasion: Bitboard,
    hand: [Hand; 2],
    /// Side to move.
    pub side_to_move: Color,
    /// Half-move count since the start of the game.
    pub ply: u32,
    hash: u64,
    /// NNUE accumulator — kept in sync with the board position via inverse deltas
    pub acc: NnueAcc,
    /// `HalfKP` accumulator, maintained instead of `acc` while an external
    /// `HalfKP` network is the active evaluator. After
    /// [`Board::do_move_for_search`] it may be marked dirty until
    /// [`Board::materialize_hkp`] computes it.
    pub hkp: Box<HalfKpAcc>,
    /// Mover's `HalfKP` perspective saved before each king move, restored by
    /// the matching undo instead of a full rebuild. `None` if it was stale.
    hkp_saved: Vec<Option<HalfKpPerspective>>,
    /// One frame per open [`Board::do_move_for_search`], holding the parent's
    /// accumulator so the matching undo swaps it back.
    hkp_stack: Vec<HkpFrame>,
    /// Accumulator buffers released by undone frames.
    // Boxed so that a buffer moves in and out without copying it.
    #[allow(clippy::vec_box)]
    hkp_spare: Vec<Box<HalfKpAcc>>,
    #[cfg(feature = "king-zone")]
    king_zone: Option<crate::king_zone::KingZone>,
}

/// What one search move left behind for the `HalfKP` accumulator.
#[derive(Clone)]
struct HkpFrame {
    /// Position hash before the move.
    hash: u64,
    /// How to compute the child from the parent; `None` if it was computed
    /// when the move was made.
    delta: Option<HalfKpDelta>,
    /// The parent's accumulator, possibly not yet computed.
    parent: Box<HalfKpAcc>,
}

/// One saved `HalfKP` perspective: accumulator values and own-king square.
type HalfKpPerspective = ([i16; halfkp::HALF_DIMS], Square);

impl Board {
    pub(crate) fn empty() -> Self {
        Board {
            piece_bb: [[Bitboard::EMPTY; PieceKind::COUNT]; 2],
            occ: [Bitboard::EMPTY; 2],
            occupied: Bitboard::EMPTY,
            gold_like: [Bitboard::EMPTY; 2],
            bishop_sliders: [Bitboard::EMPTY; 2],
            rook_sliders: [Bitboard::EMPTY; 2],
            mailbox: [None; Square::NUM],
            king_square: [None; 2],
            pawn_files: [Bitboard::EMPTY; 2],
            legality_cache_valid: false,
            legality_cache_side: Color::Black,
            legality_cache_checkers: Bitboard::EMPTY,
            legality_cache_pinned: Bitboard::EMPTY,
            legality_cache_evasion: Bitboard::EMPTY,
            hand: [Hand::new(); 2],
            side_to_move: Color::Black,
            ply: 0,
            hash: 0,
            acc: NnueAcc::new(),
            hkp: Box::new(HalfKpAcc::new()),
            hkp_saved: Vec::new(),
            hkp_stack: Vec::new(),
            hkp_spare: Vec::new(),
            #[cfg(feature = "king-zone")]
            king_zone: None,
        }
    }

    // Internal helpers — do NOT touch `hash` or `acc` (managed by do_move / startpos)
    #[inline(always)]
    fn put(&mut self, sq: Square, piece: Piece) {
        let color = piece.color.index();
        self.piece_bb[color][piece.kind.index()].set(sq);
        self.occ[color].set(sq);
        self.occupied.set(sq);
        if piece.kind == PieceKind::Fu {
            self.pawn_files[color] |= Bitboard::file_bb(sq.file_0());
        }
        match piece.kind {
            PieceKind::Kin
            | PieceKind::Tokin
            | PieceKind::Narikyo
            | PieceKind::Narikei
            | PieceKind::Narigin => self.gold_like[color].set(sq),
            PieceKind::Kaku | PieceKind::Uma => self.bishop_sliders[color].set(sq),
            PieceKind::Hisha | PieceKind::Ryu => self.rook_sliders[color].set(sq),
            _ => {}
        }
        self.mailbox[sq.index() as usize] = Some(piece);
        if piece.kind == PieceKind::Ou {
            self.king_square[color] = Some(sq);
        }
    }

    #[inline(always)]
    fn take(&mut self, sq: Square) -> Option<Piece> {
        let piece = self.mailbox[sq.index() as usize].take()?;
        let color = piece.color.index();
        self.piece_bb[color][piece.kind.index()].unset(sq);
        self.occ[color].unset(sq);
        self.occupied.unset(sq);
        if piece.kind == PieceKind::Fu {
            let file = Bitboard::file_bb(sq.file_0());
            if (self.piece_bb[color][PieceKind::Fu.index()] & file).is_empty() {
                self.pawn_files[color] &= !file;
            }
        }
        match piece.kind {
            PieceKind::Kin
            | PieceKind::Tokin
            | PieceKind::Narikyo
            | PieceKind::Narikei
            | PieceKind::Narigin => self.gold_like[color].unset(sq),
            PieceKind::Kaku | PieceKind::Uma => self.bishop_sliders[color].unset(sq),
            PieceKind::Hisha | PieceKind::Ryu => self.rook_sliders[color].unset(sq),
            _ => {}
        }
        if piece.kind == PieceKind::Ou {
            self.king_square[color] = None;
        }
        Some(piece)
    }

    /// Return the current square of `color`'s king, if the board contains it.
    #[inline]
    pub fn king_square(&self, color: Color) -> Option<Square> {
        self.king_square[color.index()]
    }

    // ---- Public read API ----

    /// Piece occupying `sq`, if any.
    #[inline(always)]
    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq.index() as usize]
    }

    /// Bitboard of all pieces of the given color and kind.
    #[inline(always)]
    pub fn pieces(&self, color: Color, kind: PieceKind) -> Bitboard {
        self.piece_bb[color.index()][kind.index()]
    }

    /// Occupancy bitboard for all of `color`'s pieces.
    #[inline(always)]
    pub fn occ_for(&self, color: Color) -> Bitboard {
        self.occ[color.index()]
    }

    /// Occupancy bitboard for all pieces on the board.
    #[inline(always)]
    pub fn occ(&self) -> Bitboard {
        self.occupied
    }

    #[inline(always)]
    pub(crate) fn gold_like(&self, color: Color) -> Bitboard {
        self.gold_like[color.index()]
    }

    #[inline(always)]
    pub(crate) fn bishop_sliders(&self, color: Color) -> Bitboard {
        self.bishop_sliders[color.index()]
    }

    #[inline(always)]
    pub(crate) fn rook_sliders(&self, color: Color) -> Bitboard {
        self.rook_sliders[color.index()]
    }

    #[inline(always)]
    pub(crate) fn pawn_files(&self, color: Color) -> Bitboard {
        self.pawn_files[color.index()]
    }

    #[inline(always)]
    pub(crate) fn legality_cache(&self) -> Option<(Bitboard, Bitboard, Bitboard)> {
        if self.legality_cache_valid && self.legality_cache_side == self.side_to_move {
            Some((
                self.legality_cache_checkers,
                self.legality_cache_pinned,
                self.legality_cache_evasion,
            ))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn set_legality_cache(
        &mut self,
        checkers: Bitboard,
        pinned: Bitboard,
        evasion: Bitboard,
    ) {
        self.legality_cache_valid = true;
        self.legality_cache_side = self.side_to_move;
        self.legality_cache_checkers = checkers;
        self.legality_cache_pinned = pinned;
        self.legality_cache_evasion = evasion;
    }

    #[inline]
    fn invalidate_legality_cache(&mut self) {
        self.legality_cache_valid = false;
    }

    /// `color`'s captured pieces held in hand.
    #[inline(always)]
    pub fn hand(&self, color: Color) -> &Hand {
        &self.hand[color.index()]
    }

    /// Current Zobrist hash of the position
    #[inline(always)]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    /// Add one piece of `kind` to `color`'s hand (used by SFEN parser).
    pub(crate) fn add_hand_piece(&mut self, color: Color, kind: PieceKind) {
        self.invalidate_legality_cache();
        self.hand[color.index()].restore(kind);
    }

    /// Place a piece during position setup (used by SFEN parser).
    pub(crate) fn setup_piece(&mut self, sq: Square, piece: Piece) {
        self.invalidate_legality_cache();
        self.put(sq, piece);
    }

    /// Recompute Zobrist hash and NNUE accumulator from current mailbox + hand.
    /// Must be called after building a position via `setup_piece` / `add_hand_piece`.
    pub fn recompute_derived(&mut self) {
        use crate::zobrist;
        use PieceKind::*;

        // NNUE: full refresh (board + hand). Read the typed mailbox directly;
        // no detached tuple snapshot is needed on this internal path.
        let mut h = 0u64;
        for i in 0..81 {
            if let Some(p) = self.mailbox[i] {
                h ^= zobrist::piece_key(Square::from_index(i as u8), p.color, p.kind);
            }
        }
        let hand_counts = hand_counts_array(&self.hand);
        if let Some(net) = halfkp::active_network() {
            self.hkp.refresh(net, &self.mailbox, &hand_counts);
        } else {
            self.acc
                .refresh_from_board_with(nnue::weights(), &self.mailbox, &hand_counts);
        }

        // Zobrist: recompute hand contributions from scratch to avoid any
        // hand-count bugs. The mailbox contribution was collected above.
        let hand_kinds = [Fu, Kyou, Kei, Gin, Kin, Kaku, Hisha];
        for c in 0..2 {
            let color = if c == 0 { Color::Black } else { Color::White };
            for &kind in &hand_kinds {
                for n in 1..=self.hand[c].get(kind) {
                    h ^= zobrist::hand_delta(color, kind, n);
                }
            }
        }
        if self.side_to_move == Color::Black {
            h ^= zobrist::side_key();
        }
        self.hash = h;
    }

    /// Recompute only the Zobrist hash, leaving the NNUE accumulator untouched.
    #[inline]
    fn recompute_hash_only(&mut self) {
        use crate::zobrist;
        use PieceKind::*;

        let mut h = 0u64;
        for i in 0..Square::NUM {
            if let Some(p) = self.mailbox[i] {
                h ^= zobrist::piece_key(Square::from_index(i as u8), p.color, p.kind);
            }
        }
        let hand_kinds = [Fu, Kyou, Kei, Gin, Kin, Kaku, Hisha];
        for c in 0..2 {
            let color = if c == 0 { Color::Black } else { Color::White };
            for &kind in &hand_kinds {
                for n in 1..=self.hand[c].get(kind) {
                    h ^= zobrist::hand_delta(color, kind, n);
                }
            }
        }
        if self.side_to_move == Color::Black {
            h ^= zobrist::side_key();
        }
        self.hash = h;
    }

    /// Parse a SFEN position string into an NNUE-ready Board.
    pub fn from_sfen(sfen: &str) -> Result<Self, String> {
        Self::from_sfen_with_accumulator(sfen, true)
    }

    /// Parse a SFEN position for rules-only workloads such as move generation
    /// and Perft. The returned accumulator is intentionally not initialized;
    /// call [`Board::refresh_acc`] before any NNUE evaluation or incremental
    /// NNUE move update.
    pub fn from_sfen_rules_only(sfen: &str) -> Result<Self, String> {
        Self::from_sfen_with_accumulator(sfen, false)
    }

    fn from_sfen_with_accumulator(sfen: &str, refresh_accumulator: bool) -> Result<Self, String> {
        // Borrow fields directly: constructing a position should not allocate
        // temporary vectors for either its fields or its nine ranks.
        let mut parts = sfen.split_whitespace();
        let (Some(board_field), Some(side_field), Some(hand_field)) =
            (parts.next(), parts.next(), parts.next())
        else {
            return Err(format!("SFEN needs 3 or 4 fields, got: '{sfen}'"));
        };
        let ply_field = parts.next();
        if parts.next().is_some() {
            return Err(format!("SFEN needs 3 or 4 fields, got: '{sfen}'"));
        }

        let mut board = Self::empty();

        // --- Board ---
        let mut rank_count = 0usize;
        for (rank_idx, rank_str) in board_field.split('/').enumerate() {
            rank_count += 1;
            if rank_count > 9 {
                return Err(format!("SFEN board must have 9 ranks, got {rank_count}"));
            }
            let rank = (rank_idx + 1) as u8; // 1-9
            let mut file = 9u8; // starts at file 9, steps down to 1
            let mut chars = rank_str.chars();

            while let Some(c) = chars.next() {
                if c == '+' {
                    // Next character is the promoted piece
                    let next = chars
                        .next()
                        .ok_or_else(|| format!("SFEN: '+' at end of rank {rank}"))?;
                    let color = if next.is_uppercase() {
                        Color::Black
                    } else {
                        Color::White
                    };
                    let base = sfen_char_to_base_kind(next)
                        .ok_or_else(|| format!("SFEN: unknown piece '{next}'"))?;
                    if !base.is_promotable() {
                        return Err(format!("SFEN: piece '{next}' cannot promote"));
                    }
                    let kind = base.promoted();
                    let next_file = file
                        .checked_sub(1)
                        .ok_or_else(|| format!("SFEN: too many pieces in rank {rank}"))?;
                    board.setup_piece(Square::from_shogi(file, rank), Piece::new(color, kind));
                    file = next_file;
                } else if let Some(n) = c.to_digit(10) {
                    if n == 0 {
                        return Err(format!("SFEN: zero-length rank field at rank {rank}"));
                    }
                    file = file
                        .checked_sub(n as u8)
                        .ok_or_else(|| format!("SFEN: digit overflow in rank {rank}"))?;
                } else {
                    let color = if c.is_uppercase() {
                        Color::Black
                    } else {
                        Color::White
                    };
                    let kind = sfen_char_to_base_kind(c)
                        .ok_or_else(|| format!("SFEN: unknown piece '{c}'"))?;
                    let next_file = file
                        .checked_sub(1)
                        .ok_or_else(|| format!("SFEN: too many pieces in rank {rank}"))?;
                    board.setup_piece(Square::from_shogi(file, rank), Piece::new(color, kind));
                    file = next_file;
                }
            }
            if file != 0 {
                return Err(format!("SFEN: rank {rank} has {} unfilled squares", file));
            }
        }
        if rank_count != 9 {
            return Err(format!("SFEN board must have 9 ranks, got {rank_count}"));
        }

        // --- Side to move ---
        board.side_to_move = match side_field {
            "b" => Color::Black,
            "w" => Color::White,
            s => return Err(format!("SFEN: unknown side '{s}'")),
        };

        // --- Hand ---
        if hand_field != "-" {
            let mut count: u8 = 0;
            for c in hand_field.chars() {
                if let Some(n) = c.to_digit(10) {
                    if n == 0 && count == 0 {
                        return Err("SFEN: invalid hand count".into());
                    }
                    count = count
                        .checked_mul(10)
                        .and_then(|value| value.checked_add(n as u8))
                        .ok_or_else(|| "SFEN: hand count is too large".to_owned())?;
                } else {
                    let color = if c.is_uppercase() {
                        Color::Black
                    } else {
                        Color::White
                    };
                    let kind = sfen_char_to_base_kind(c)
                        .ok_or_else(|| format!("SFEN: unknown hand piece '{c}'"))?;
                    if kind == PieceKind::Ou {
                        return Err("SFEN: king cannot be in hand".into());
                    }
                    let n = if count == 0 { 1 } else { count };
                    // Checked before adding: `Hand` packs each count into a few bits.
                    if u32::from(board.hand(color).get(kind)) + u32::from(n)
                        > u32::from(piece_set_size(kind))
                    {
                        return Err(format!("SFEN: too many '{c}' pieces in hand"));
                    }
                    for _ in 0..n {
                        board.add_hand_piece(color, kind);
                    }
                    count = 0;
                }
            }
            if count != 0 {
                return Err("SFEN: hand count must be followed by a piece".into());
            }
        }

        // Rules-only workloads may build synthetic positions; the parser that
        // feeds search refuses the ones that could overflow a hand.
        if refresh_accumulator {
            board.check_piece_counts()?;
        }

        // --- Ply (optional 4th field) ---
        if let Some(ply_str) = ply_field {
            let ply = ply_str
                .parse::<u32>()
                .map_err(|_| format!("SFEN: invalid move number '{ply_str}'"))?;
            if ply == 0 {
                return Err("SFEN: move number must be at least 1".into());
            }
            board.ply = ply - 1; // USI counts from 1
        }

        // Always rebuild the hash; NNUE refresh is optional for rules-only
        // callers and is deliberately kept behind an explicit API boundary.
        if refresh_accumulator {
            board.recompute_derived();
        } else {
            board.recompute_hash_only();
        }

        Ok(board)
    }

    /// Reject positions whose pieces could not all be counted in one hand.
    /// Positions with a few pieces more than a shogi set stay accepted; past
    /// these limits, captures would overflow the packed hand counts.
    fn check_piece_counts(&self) -> Result<(), String> {
        let mut used = [0u32; 8];
        for piece in self.mailbox.iter().flatten() {
            used[piece.kind.unpromoted().index()] += 1;
        }
        use PieceKind::*;
        // The capacity of each `Hand` bit field.
        for (kind, limit) in [
            (Fu, 31),
            (Kyou, 7),
            (Kei, 7),
            (Gin, 7),
            (Kin, 7),
            (Kaku, 3),
            (Hisha, 3),
        ] {
            let total = used[kind.index()]
                + u32::from(self.hand(Color::Black).get(kind))
                + u32::from(self.hand(Color::White).get(kind));
            if total > limit {
                return Err(format!("SFEN: too many {kind:?} pieces"));
            }
        }
        Ok(())
    }

    /// Rebuild the NNUE accumulator from scratch (call after loading a position).
    pub fn refresh_acc(&mut self) {
        let hand_counts = hand_counts_array(&self.hand);
        if let Some(net) = halfkp::active_network() {
            self.hkp.refresh(net, &self.mailbox, &hand_counts);
            return;
        }
        self.acc
            .refresh_from_board_with(nnue::weights(), &self.mailbox, &hand_counts);
    }

    /// Board mailbox, for evaluators that rebuild features from scratch.
    #[doc(hidden)]
    pub fn mailbox_for_eval(&self) -> &[Option<Piece>; 81] {
        &self.mailbox
    }

    /// Hand counts as `[color][Fu..Hisha]`.
    #[doc(hidden)]
    pub fn hand_counts_for_eval(&self) -> [[u8; 7]; 2] {
        hand_counts_array(&self.hand)
    }

    /// Save the mover's `HalfKP` perspective before a king move so that the
    /// matching undo can restore it instead of rebuilding it.
    #[inline(always)]
    fn save_halfkp_before_king_move(&mut self, m: Move) {
        if m.piece_kind == PieceKind::Ou && halfkp::is_active() {
            let c = self.side_to_move.index();
            let saved = (!self.hkp.dirty[c]).then(|| (self.hkp.values[c], self.hkp.king[c]));
            self.hkp_saved.push(saved);
        }
    }

    /// Counterpart of [`Self::save_halfkp_before_king_move`], called after the
    /// board itself has been restored (the mover is back to move).
    #[inline(always)]
    fn restore_halfkp_after_king_undo(&mut self, token: &MoveToken) {
        if token.moved.kind == PieceKind::Ou
            && halfkp::is_active()
            && let Some(Some((values, king))) = self.hkp_saved.pop()
        {
            let c = self.side_to_move.index();
            self.hkp.values[c] = values;
            self.hkp.king[c] = king;
            self.hkp.dirty[c] = false;
        }
    }

    /// Rebuild `HalfKP` perspectives invalidated by a king move. Called at
    /// the end of every NNUE-updating move and undo.
    #[inline(always)]
    fn finish_halfkp_update(&mut self) {
        if self.hkp.needs_refresh()
            && let Some(net) = halfkp::active_network()
        {
            let hand_counts = hand_counts_array(&self.hand);
            for p in [Color::Black, Color::White] {
                if self.hkp.dirty[p.index()] {
                    self.hkp.refresh_perspective_planes(
                        net,
                        p,
                        &self.mailbox,
                        &self.piece_bb.map(|kinds| kinds.map(|bb| bb.0)),
                        &hand_counts,
                    );
                }
            }
        }
    }

    /// Static `HalfKP` score from the side to move's perspective.
    ///
    /// Uses the incremental accumulator when it is current; otherwise it
    /// rebuilds a private copy, so the result is always exact.
    pub fn evaluate_halfkp(&self, net: &HalfKpNetwork, fv_scale: i32) -> i32 {
        if self.hkp.needs_refresh() {
            let mut acc = HalfKpAcc::new();
            acc.refresh(net, &self.mailbox, &hand_counts_array(&self.hand));
            acc.evaluate(net, self.side_to_move, fv_scale)
        } else {
            self.hkp.evaluate(net, self.side_to_move, fv_scale)
        }
        .clamp(-halfkp::MAX_EVAL, halfkp::MAX_EVAL)
    }

    // ---- Evaluator dispatch for incremental updates ----

    #[inline(always)]
    fn nn_add_piece(&mut self, sq: Square, kind: PieceKind, color: Color) {
        if let Some(net) = halfkp::active_network() {
            self.hkp.add_piece(net, sq, kind, color);
        } else {
            self.acc.add_piece(sq, kind, color);
        }
    }

    #[inline(always)]
    fn nn_remove_piece(&mut self, sq: Square, kind: PieceKind, color: Color) {
        if let Some(net) = halfkp::active_network() {
            self.hkp.remove_piece(net, sq, kind, color);
        } else {
            self.acc.remove_piece(sq, kind, color);
        }
    }

    #[inline(always)]
    fn nn_move_piece(&mut self, from: Square, to: Square, kind: PieceKind, color: Color) {
        if let Some(net) = halfkp::active_network() {
            self.hkp.move_piece(net, from, to, kind, color);
        } else {
            self.acc.move_piece(from, to, kind, color);
        }
    }

    #[inline(always)]
    fn nn_add_hand(&mut self, kind: PieceKind, count: u8, color: Color) {
        if let Some(net) = halfkp::active_network() {
            self.hkp.add_hand(net, kind, count, color);
        } else {
            self.acc.add_hand(kind, count, color);
        }
    }

    #[inline(always)]
    fn nn_remove_hand(&mut self, kind: PieceKind, count: u8, color: Color) {
        if let Some(net) = halfkp::active_network() {
            self.hkp.remove_hand(net, kind, count, color);
        } else {
            self.acc.remove_hand(kind, count, color);
        }
    }

    #[inline(always)]
    fn nn_capture_piece(
        &mut self,
        moved: (Square, Square, PieceKind, Color),
        captured: (Square, PieceKind, Color),
        hand: (PieceKind, u8, Color),
    ) {
        if let Some(net) = halfkp::active_network() {
            self.hkp.capture_piece(net, moved, captured, hand);
        } else {
            self.acc.capture_piece(moved, captured, hand);
        }
    }

    #[inline(always)]
    fn nn_undo_capture_piece(
        &mut self,
        moved: (Square, Square, PieceKind, PieceKind, Color),
        captured: (Square, PieceKind, Color),
        hand: (PieceKind, u8, Color),
    ) {
        if let Some(net) = halfkp::active_network() {
            self.hkp.undo_capture_piece(net, moved, captured, hand);
        } else {
            self.acc.undo_capture_piece(moved, captured, hand);
        }
    }

    fn accumulator_with_weights(&self, weights: &NnueWeights) -> NnueAcc {
        let mut snapshot = [None; 81];
        for (i, cell) in snapshot.iter_mut().enumerate() {
            *cell = self.mailbox[i].map(|p| (p.kind, p.color));
        }
        let hand_kinds = [
            PieceKind::Fu,
            PieceKind::Kyou,
            PieceKind::Kei,
            PieceKind::Gin,
            PieceKind::Kin,
            PieceKind::Kaku,
            PieceKind::Hisha,
        ];
        let mut hand_counts = [[0u8; 7]; 2];
        for color in [Color::Black, Color::White] {
            for (index, &kind) in hand_kinds.iter().enumerate() {
                hand_counts[color.index()][index] = self.hand[color.index()].get(kind);
            }
        }
        let mut acc = NnueAcc::new_with(weights);
        acc.refresh_with(weights, &snapshot, &hand_counts);
        acc
    }

    /// Evaluate this position with an explicitly supplied NNUE checkpoint.
    ///
    /// The board's normal incremental accumulator is intentionally left
    /// untouched.  This gives diagnostics and candidate comparisons an
    /// isolated, one-shot path that does not depend on the process-global
    /// `nnue::load_weights()` singleton or on load order.
    pub fn evaluate_with_weights(&self, weights: &NnueWeights) -> i32 {
        let acc = self.accumulator_with_weights(weights);
        acc.evaluate_with(weights, self.side_to_move)
    }

    /// Return hidden-layer activation counts for an explicit NNUE checkpoint.
    /// This diagnostic path rebuilds an isolated accumulator like
    /// [`Self::evaluate_with_weights`] and leaves the board untouched.
    pub fn nnue_activation_summary_with(
        &self,
        weights: &NnueWeights,
    ) -> crate::nnue::NnueActivationSummary {
        self.accumulator_with_weights(weights)
            .activation_summary_with(weights, self.side_to_move)
    }

    // ---- Starting position ----

    /// Standard flat (平手) starting position
    pub fn startpos() -> Self {
        let mut b = Self::empty();

        macro_rules! place {
            ($file:expr, $rank:expr, $color:expr, $kind:expr) => {
                b.put(Square::from_shogi($file, $rank), Piece::new($color, $kind));
            };
        }

        use Color::*;
        use PieceKind::*;

        // White (Gote) pieces — ranks 1-3
        place!(9, 1, White, Kyou);
        place!(8, 1, White, Kei);
        place!(7, 1, White, Gin);
        place!(6, 1, White, Kin);
        place!(5, 1, White, Ou);
        place!(4, 1, White, Kin);
        place!(3, 1, White, Gin);
        place!(2, 1, White, Kei);
        place!(1, 1, White, Kyou);
        place!(8, 2, White, Hisha);
        place!(2, 2, White, Kaku);
        for file in 1u8..=9 {
            place!(file, 3, White, Fu);
        }

        // Black (Sente) pieces — ranks 7-9
        for file in 1u8..=9 {
            place!(file, 7, Black, Fu);
        }
        place!(8, 8, Black, Kaku);
        place!(2, 8, Black, Hisha);
        place!(9, 9, Black, Kyou);
        place!(8, 9, Black, Kei);
        place!(7, 9, Black, Gin);
        place!(6, 9, Black, Kin);
        place!(5, 9, Black, Ou);
        place!(4, 9, Black, Kin);
        place!(3, 9, Black, Gin);
        place!(2, 9, Black, Kei);
        place!(1, 9, Black, Kyou);

        // Compute Zobrist hash from scratch
        let mut h = 0u64;
        for i in 0..Square::NUM {
            if let Some(p) = b.mailbox[i] {
                h ^= zobrist::piece_key(Square::from_index(i as u8), p.color, p.kind);
            }
        }
        h ^= zobrist::side_key(); // Black to move
        b.hash = h;
        // A full pass locates both kings before placing board features. This
        // is required by king-relative NNUE and remains equivalent for flat.
        b.refresh_acc();

        // NNUE accumulator from scratch. Deliberately not a piece-by-piece
        // `add_piece` loop like the Zobrist hash above: `refresh_acc()`
        // locates both kings before placing any piece (see `NnueAcc::refresh`),
        // which piece-by-piece `add_piece` calls in mailbox order cannot do —
        // any piece indexed before a king would be added against a
        // not-yet-established king square under `king_relative_b_small`.
        b.refresh_acc();

        b
    }

    #[cfg(feature = "king-zone")]
    pub(crate) fn evaluate_king_zone(&self, weights: &crate::king_zone::KingZoneWeights) -> i32 {
        let zone = self
            .king_zone
            .filter(|zone| zone.hash == self.hash)
            .unwrap_or_else(|| crate::king_zone::KingZone::from_board(self));
        zone.score(self.side_to_move, weights)
    }

    #[cfg(feature = "king-zone")]
    fn advance_king_zone(&mut self, parent_hash: u64, from: Option<Square>, to: Square) {
        if crate::king_zone::active().is_none() {
            return;
        }
        let zone = match self.king_zone.filter(|zone| zone.hash == parent_hash) {
            Some(mut previous) => {
                previous.after_move(self, from, to);
                previous
            }
            None => crate::king_zone::KingZone::from_board(self),
        };
        self.king_zone = Some(zone);
    }

    // ---- Make / unmake ----

    /// Apply `m` and return a token needed to undo it.
    /// Updates Zobrist hash and NNUE accumulator incrementally.
    #[inline(always)]
    pub fn do_move(&mut self, m: Move) -> MoveToken {
        self.save_halfkp_before_king_move(m);
        let token = self.do_move_impl::<true, true, true>(m);
        self.finish_halfkp_update();
        #[cfg(feature = "king_relative_b_small")]
        self.refresh_acc();
        #[cfg(feature = "king-zone")]
        self.advance_king_zone(token.prev_hash, token.from, token.to);
        token
    }

    /// Apply a move for search, omitting NNUE traffic when material evaluation
    /// is active. NNUE-enabled searches retain the normal incremental updates.
    #[inline(always)]
    pub fn do_move_for_search(&mut self, m: Move) -> MoveToken {
        let token = if crate::nnue::weights_active() {
            self.do_move_impl::<true, true, true>(m)
        } else if halfkp::is_active() {
            self.do_halfkp_move_for_search(m)
        } else {
            self.do_move_impl::<false, true, true>(m)
        };
        #[cfg(feature = "king_relative_b_small")]
        if crate::nnue::weights_active() {
            self.refresh_acc();
        }
        #[cfg(feature = "king-zone")]
        self.advance_king_zone(token.prev_hash, token.from, token.to);
        token
    }

    /// `HalfKP` side of [`Board::do_move_for_search`]. The child accumulator
    /// is only described here and computed by [`Board::materialize_hkp`] if
    /// the node is ever evaluated. King moves need the board for their
    /// refresh, so they are computed at once.
    #[inline(always)]
    fn do_halfkp_move_for_search(&mut self, m: Move) -> MoveToken {
        let delta = self.halfkp_delta(m);
        if delta.is_none() {
            self.materialize_hkp();
        }
        let hash = self.hash;
        let mut child = self
            .hkp_spare
            .pop()
            .unwrap_or_else(|| Box::new(HalfKpAcc::new()));
        if delta.is_some() {
            child.dirty = [true; 2];
        } else {
            child.clone_from(&self.hkp);
        }
        let parent = std::mem::replace(&mut self.hkp, child);
        self.hkp_stack.push(HkpFrame {
            hash,
            delta,
            parent,
        });
        if delta.is_some() {
            self.do_move_impl::<false, true, true>(m)
        } else {
            let token = self.do_move_impl::<true, true, true>(m);
            self.finish_halfkp_update();
            token
        }
    }

    /// The accumulator change of `m` from the current position, or `None`
    /// when it moves or captures a king.
    #[inline(always)]
    fn halfkp_delta(&self, m: Move) -> Option<HalfKpDelta> {
        use HalfKpFeature::{Board, Hand};
        if m.piece_kind == PieceKind::Ou {
            return None;
        }
        let color = self.side_to_move;
        let kind = m.piece_kind;
        let Some(from) = m.from else {
            let count = self.hand[color.index()].get(kind);
            return Some(HalfKpDelta::One {
                sub: Hand(kind, count, color),
                add: Board(m.to, kind, color),
            });
        };
        let arrived = if m.promote { kind.promoted() } else { kind };
        let (sub, add) = (Board(from, kind, color), Board(m.to, arrived, color));
        match self.mailbox[m.to.index() as usize] {
            None => Some(HalfKpDelta::One { sub, add }),
            Some(cap) if cap.kind == PieceKind::Ou => None,
            Some(cap) => {
                let base = cap.kind.unpromoted();
                let count = self.hand[color.index()].get(base) + 1;
                Some(HalfKpDelta::Two {
                    sub: [sub, Board(m.to, cap.kind, cap.color)],
                    add: [add, Hand(base, count, color)],
                })
            }
        }
    }

    /// Compute the accumulator that [`Board::do_move_for_search`] left dirty,
    /// from the nearest computed ancestor. Cheap when it is already current.
    #[doc(hidden)]
    #[inline]
    pub fn materialize_hkp(&mut self) {
        if !self.hkp.needs_refresh() {
            return;
        }
        let Some(net) = halfkp::active_network() else {
            return;
        };
        let depth = self.hkp_stack.len();
        let mut first = depth;
        while first > 0 {
            first -= 1;
            if !self.hkp_stack[first].parent.needs_refresh() {
                break;
            }
        }
        for level in first..depth {
            let (done, rest) = self.hkp_stack.split_at_mut(level + 1);
            let frame = &done[level];
            let child = match rest.first_mut() {
                Some(next) => &mut next.parent,
                None => &mut self.hkp,
            };
            match &frame.delta {
                Some(delta) if !frame.parent.needs_refresh() => {
                    child.set_from(net, &frame.parent, delta);
                }
                _ => break,
            }
        }
        // No computed ancestor to build on: rebuild from the board.
        if self.hkp.needs_refresh() {
            self.refresh_acc();
        }
    }

    /// Apply a move updating the hash and ply but not any evaluator state.
    /// For move-tree searches that never evaluate (the mate solver); pair it
    /// with [`Board::undo_move_without_eval`]. Evaluator accumulators are left
    /// as they were, so they stay valid once every such move is undone.
    #[inline(always)]
    pub(crate) fn do_move_without_eval(&mut self, m: Move) -> MoveToken {
        self.do_move_impl::<false, true, true>(m)
    }

    /// Undo a move made by [`Board::do_move_without_eval`].
    #[inline(always)]
    pub(crate) fn undo_move_without_eval(&mut self, token: MoveToken) {
        self.undo_move_impl::<false, true, true>(token);
    }

    /// Apply a pawn drop for a short-lived uchifuzume probe. Only the board
    /// occupancy and hand are changed; metadata and side-to-move remain
    /// untouched because the probe already knows both values.
    pub(crate) fn do_pawn_drop_for_probe(
        &mut self,
        color: Color,
        to: Square,
    ) -> PawnDropProbeToken {
        // The uchifuzume probe calls only direct attack helpers while this
        // temporary state is installed. Preserve the parent's legality cache
        // so a generate-then-probe cycle does not force it to be rebuilt.
        self.hand[color.index()].remove(PieceKind::Fu);
        self.put(to, Piece::new(color, PieceKind::Fu));
        PawnDropProbeToken { color, to }
    }

    /// Apply a move for Perft without updating hash or NNUE state.
    pub(crate) fn do_move_for_perft(&mut self, m: Move) -> LegalityMoveToken {
        LegalityMoveToken(self.do_move_impl::<false, false, false>(m))
    }

    #[inline(always)]
    fn do_move_impl<const UPDATE_NNUE: bool, const UPDATE_HASH: bool, const UPDATE_PLY: bool>(
        &mut self,
        m: Move,
    ) -> MoveToken {
        self.invalidate_legality_cache();
        let color = self.side_to_move;
        let prev_hash = self.hash;

        // Quiet non-promoting moves to an empty square are the commonest state
        // transition in the search tree. Keep captures, drops, and promotions
        // on the authoritative generic path.
        if let Some(from) = m.from
            && !m.promote
        {
            if self.mailbox[m.to.index() as usize].is_none() {
                return self.do_quiet_move::<UPDATE_NNUE, UPDATE_HASH, UPDATE_PLY>(
                    from,
                    m.to,
                    m.piece_kind,
                    prev_hash,
                    color,
                );
            }
            return self.do_capture_move::<UPDATE_NNUE, UPDATE_HASH, UPDATE_PLY>(
                from,
                m.to,
                m.piece_kind,
                prev_hash,
                color,
            );
        }

        if UPDATE_HASH {
            self.hash ^= zobrist::side_key();
        }

        let token = match m.from {
            None => {
                // Drop: remove from hand, place on board
                let piece = Piece::new(color, m.piece_kind);
                let old_count = self.hand[color.index()].get(m.piece_kind);

                if UPDATE_HASH {
                    self.hash ^= zobrist::hand_delta(color, m.piece_kind, old_count);
                }
                self.hand[color.index()].remove(m.piece_kind);
                self.put(m.to, piece);
                if UPDATE_HASH {
                    self.hash ^= zobrist::piece_key(m.to, color, m.piece_kind);
                }

                // NNUE: threshold feature for old_count turns off (drop: N → N-1)
                if UPDATE_NNUE {
                    self.nn_remove_hand(m.piece_kind, old_count, color);
                    // NNUE: piece appears on board
                    self.nn_add_piece(m.to, m.piece_kind, color);
                }

                MoveToken {
                    from: None,
                    to: m.to,
                    moved: piece,
                    captured: None,
                    promoted: false,
                    prev_hash,
                }
            }
            Some(from) => {
                let mut moved = self.take(from).expect("no piece at from");
                debug_assert_eq!(moved.color, color);
                debug_assert_eq!(moved.kind, m.piece_kind);
                if UPDATE_HASH {
                    self.hash ^= zobrist::piece_key(from, color, moved.kind);
                }

                // NNUE: remove piece from its old square
                if UPDATE_NNUE {
                    self.nn_remove_piece(from, moved.kind, color);
                }

                let captured = self.take(m.to);
                if let Some(cap) = captured {
                    if UPDATE_HASH {
                        self.hash ^= zobrist::piece_key(m.to, cap.color, cap.kind);
                    }
                    let base = cap.kind.unpromoted();
                    let new_count = self.hand[color.index()].get(base) + 1;
                    if UPDATE_HASH {
                        self.hash ^= zobrist::hand_delta(color, base, new_count);
                    }
                    self.hand[color.index()].add_captured(cap.kind);

                    // NNUE: captured piece leaves the board; threshold feature for new_count turns on
                    if UPDATE_NNUE {
                        self.nn_remove_piece(m.to, cap.kind, cap.color);
                        self.nn_add_hand(base, new_count, color);
                    }
                }

                let pre_kind = moved.kind;
                if m.promote {
                    moved.kind = moved.kind.promoted();
                }
                self.put(m.to, moved);
                if UPDATE_HASH {
                    self.hash ^= zobrist::piece_key(m.to, color, moved.kind);
                }

                // NNUE: piece arrives at its new square (possibly promoted)
                if UPDATE_NNUE {
                    self.nn_add_piece(m.to, moved.kind, color);
                }

                // NNUE: a king move changes this perspective's own-king zone,
                // which every one of its board features depends on under
                // king_relative_b_small -- a full refresh supersedes whatever
                // the incremental calls above just computed (wasted work on a
                // king move, not unsound, since this always has the last word;
                // see NnueAcc::add_piece's doc comment).
                #[cfg(feature = "king_relative_b_small")]
                if UPDATE_NNUE && pre_kind == PieceKind::Ou {
                    self.refresh_acc();
                }

                MoveToken {
                    from: Some(from),
                    to: m.to,
                    moved: Piece::new(color, pre_kind),
                    captured,
                    promoted: m.promote,
                    prev_hash,
                }
            }
        };

        self.side_to_move = color.flip();
        if UPDATE_PLY {
            self.ply += 1;
        }
        token
    }

    #[inline(always)]
    fn do_quiet_move<const UPDATE_NNUE: bool, const UPDATE_HASH: bool, const UPDATE_PLY: bool>(
        &mut self,
        from: Square,
        to: Square,
        kind: PieceKind,
        prev_hash: u64,
        color: Color,
    ) -> MoveToken {
        let color_index = color.index();
        let moved = Piece::new(color, kind);

        debug_assert_eq!(self.mailbox[from.index() as usize], Some(moved));
        debug_assert!(self.mailbox[to.index() as usize].is_none());

        let from_mask = Bitboard::from_square(from);
        let to_mask = Bitboard::from_square(to);
        let move_mask = from_mask | to_mask;
        self.piece_bb[color_index][kind.index()] ^= move_mask;
        self.occ[color_index] ^= move_mask;
        self.occupied ^= move_mask;
        self.mailbox[from.index() as usize] = None;
        self.mailbox[to.index() as usize] = Some(moved);

        match kind {
            PieceKind::Fu => {
                // A legal quiet pawn move stays on the same file, so the
                // cached nifu mask is unchanged. Keep the fallback for
                // callers that use this low-level transition with a
                // non-standard diagonal pawn move.
                if from.file_0() != to.file_0() {
                    let from_file = Bitboard::file_bb(from.file_0());
                    let to_file = Bitboard::file_bb(to.file_0());
                    if (self.piece_bb[color_index][kind.index()] & from_file).is_empty() {
                        self.pawn_files[color_index] &= !from_file;
                    }
                    self.pawn_files[color_index] |= to_file;
                }
            }
            PieceKind::Kin
            | PieceKind::Tokin
            | PieceKind::Narikyo
            | PieceKind::Narikei
            | PieceKind::Narigin => {
                self.gold_like[color_index] ^= move_mask;
            }
            PieceKind::Kaku | PieceKind::Uma => {
                self.bishop_sliders[color_index] ^= move_mask;
            }
            PieceKind::Hisha | PieceKind::Ryu => {
                self.rook_sliders[color_index] ^= move_mask;
            }
            PieceKind::Ou => {
                self.king_square[color_index] = Some(to);
            }
            PieceKind::Kyou | PieceKind::Kei | PieceKind::Gin => {}
        }

        if UPDATE_HASH {
            self.hash = prev_hash
                ^ zobrist::side_key()
                ^ zobrist::piece_key(from, color, kind)
                ^ zobrist::piece_key(to, color, kind);
        }
        if UPDATE_NNUE {
            self.nn_move_piece(from, to, kind, color);
        }

        self.side_to_move = color.flip();
        if UPDATE_PLY {
            self.ply += 1;
        }
        MoveToken {
            from: Some(from),
            to,
            moved,
            captured: None,
            promoted: false,
            prev_hash,
        }
    }

    #[inline(always)]
    fn do_capture_move<const UPDATE_NNUE: bool, const UPDATE_HASH: bool, const UPDATE_PLY: bool>(
        &mut self,
        from: Square,
        to: Square,
        kind: PieceKind,
        prev_hash: u64,
        color: Color,
    ) -> MoveToken {
        let color_index = color.index();
        let captured = self.mailbox[to.index() as usize].expect("capture target must exist");
        let moved = Piece::new(color, kind);
        let captured_index = captured.color.index();
        let captured_kind = captured.kind;

        debug_assert_eq!(self.mailbox[from.index() as usize], Some(moved));
        debug_assert_ne!(captured.color, color);

        let from_mask = Bitboard::from_square(from);
        let to_mask = Bitboard::from_square(to);
        let move_mask = from_mask | to_mask;
        self.piece_bb[color_index][kind.index()] ^= move_mask;
        let captured_bb = &mut self.piece_bb[captured_index][captured_kind.index()];
        *captured_bb = captured_bb.and_not(to_mask);
        self.occ[color_index] ^= move_mask;
        self.occ[captured_index] = self.occ[captured_index].and_not(to_mask);
        // The destination stays occupied by the capturing piece.
        self.occupied = self.occupied.and_not(from_mask);
        self.mailbox[from.index() as usize] = None;
        self.mailbox[to.index() as usize] = Some(moved);

        match kind {
            PieceKind::Fu => {
                let from_file = Bitboard::file_bb(from.file_0());
                let to_file = Bitboard::file_bb(to.file_0());
                if (self.piece_bb[color_index][kind.index()] & from_file).is_empty() {
                    self.pawn_files[color_index] &= !from_file;
                }
                self.pawn_files[color_index] |= to_file;
            }
            PieceKind::Kin
            | PieceKind::Tokin
            | PieceKind::Narikyo
            | PieceKind::Narikei
            | PieceKind::Narigin => {
                self.gold_like[color_index] ^= move_mask;
            }
            PieceKind::Kaku | PieceKind::Uma => {
                self.bishop_sliders[color_index] ^= move_mask;
            }
            PieceKind::Hisha | PieceKind::Ryu => {
                self.rook_sliders[color_index] ^= move_mask;
            }
            PieceKind::Ou => self.king_square[color_index] = Some(to),
            PieceKind::Kyou | PieceKind::Kei | PieceKind::Gin => {}
        }

        match captured_kind {
            PieceKind::Fu => {
                let file = Bitboard::file_bb(to.file_0());
                if (self.piece_bb[captured_index][PieceKind::Fu.index()] & file).is_empty() {
                    self.pawn_files[captured_index] &= !file;
                }
            }
            PieceKind::Kin
            | PieceKind::Tokin
            | PieceKind::Narikyo
            | PieceKind::Narikei
            | PieceKind::Narigin => {
                let gold_like = &mut self.gold_like[captured_index];
                *gold_like = gold_like.and_not(to_mask);
            }
            PieceKind::Kaku | PieceKind::Uma => {
                let sliders = &mut self.bishop_sliders[captured_index];
                *sliders = sliders.and_not(to_mask);
            }
            PieceKind::Hisha | PieceKind::Ryu => {
                let sliders = &mut self.rook_sliders[captured_index];
                *sliders = sliders.and_not(to_mask);
            }
            PieceKind::Ou => self.king_square[captured_index] = None,
            PieceKind::Kyou | PieceKind::Kei | PieceKind::Gin => {}
        }

        let base = captured_kind.unpromoted();
        let new_count = self.hand[color_index].get(base) + 1;
        self.hand[color_index].add_captured(captured_kind);

        if UPDATE_HASH {
            self.hash = prev_hash
                ^ zobrist::side_key()
                ^ zobrist::piece_key(from, color, kind)
                ^ zobrist::piece_key(to, captured.color, captured_kind)
                ^ zobrist::piece_key(to, color, kind)
                ^ zobrist::hand_delta(color, base, new_count);
        }
        if UPDATE_NNUE {
            self.nn_capture_piece(
                (from, to, kind, color),
                (to, captured_kind, captured.color),
                (base, new_count, color),
            );
        }

        self.side_to_move = color.flip();
        if UPDATE_PLY {
            self.ply += 1;
        }
        MoveToken {
            from: Some(from),
            to,
            moved,
            captured: Some(captured),
            promoted: false,
            prev_hash,
        }
    }

    /// Restore position to before `do_move` using inverse NNUE deltas.
    /// No accumulator stack needed — the deltas are symmetric.
    #[inline(always)]
    pub fn undo_move(&mut self, token: MoveToken) {
        #[cfg(feature = "king-zone")]
        let child_hash = self.hash;
        self.undo_move_impl::<true, true, true>(token);
        self.restore_halfkp_after_king_undo(&token);
        self.finish_halfkp_update();
        #[cfg(feature = "king_relative_b_small")]
        self.refresh_acc();
        #[cfg(feature = "king-zone")]
        self.advance_king_zone(child_hash, token.from, token.to);
    }

    /// Undo a move made by [`Board::do_move_for_search`].
    #[inline(always)]
    pub fn undo_move_for_search(&mut self, token: MoveToken) {
        #[cfg(feature = "king-zone")]
        let child_hash = self.hash;
        if crate::nnue::weights_active() {
            self.undo_move_impl::<true, true, true>(token);
            #[cfg(feature = "king_relative_b_small")]
            self.refresh_acc();
        } else if halfkp::is_active() {
            let parent = token.prev_hash;
            self.undo_move_impl::<false, true, true>(token);
            self.restore_halfkp_after_search_undo(parent);
        } else {
            self.undo_move_impl::<false, true, true>(token);
        }
        #[cfg(feature = "king-zone")]
        self.advance_king_zone(child_hash, token.from, token.to);
    }

    /// Restore the accumulator saved by the matching
    /// [`Board::do_move_for_search`]. If there is none (the move was made some
    /// other way), rebuild it from the restored board.
    #[inline(always)]
    fn restore_halfkp_after_search_undo(&mut self, parent: u64) {
        match self.hkp_stack.pop() {
            Some(frame) if frame.hash == parent => {
                let child = std::mem::replace(&mut self.hkp, frame.parent);
                self.hkp_spare.push(child);
            }
            _ => {
                self.hkp_stack.clear();
                self.refresh_acc();
            }
        }
    }

    /// Restore a temporary pawn-drop probe position.
    pub(crate) fn undo_pawn_drop_for_probe(&mut self, token: PawnDropProbeToken) {
        self.take(token.to);
        self.hand[token.color.index()].restore(PieceKind::Fu);
    }

    pub(crate) fn undo_move_for_perft(&mut self, token: LegalityMoveToken) {
        self.undo_move_impl::<false, false, false>(token.0);
    }

    #[inline(always)]
    fn undo_move_impl<const UPDATE_NNUE: bool, const UPDATE_HASH: bool, const UPDATE_PLY: bool>(
        &mut self,
        token: MoveToken,
    ) {
        // A cache created in a grandchild has the same side-to-move as this
        // restored parent.  Checking only `legality_cache_side` would then
        // accept that grandchild's check/pin/evasion mask for a different
        // board, which can leak pseudo-legal moves through a search root.
        // Invalidate on every undo; the hot-path cost is one boolean store,
        // while retaining it is not sound across multi-ply recursion.
        self.invalidate_legality_cache();
        if UPDATE_HASH {
            self.hash = token.prev_hash;
        }
        self.side_to_move = self.side_to_move.flip();
        if UPDATE_PLY {
            self.ply -= 1;
        }
        let color = self.side_to_move;

        if let Some(from) = token.from
            && !token.promoted
            && token.captured.is_none()
        {
            self.undo_quiet_move::<UPDATE_NNUE>(from, token.to, token.moved.kind, color);
            return;
        }

        match token.from {
            None => {
                // Undo drop: remove from board, restore to hand
                self.take(token.to);
                self.hand[color.index()].restore(token.moved.kind);

                // NNUE inverse: piece leaves the board; threshold feature for restored count turns on
                if UPDATE_NNUE {
                    self.nn_remove_piece(token.to, token.moved.kind, color);
                    let restored = self.hand[color.index()].get(token.moved.kind);
                    self.nn_add_hand(token.moved.kind, restored, color);
                }
            }
            Some(from) => {
                // The piece currently at `to` may be the promoted form
                let kind_at_to = if token.promoted {
                    token.moved.kind.promoted()
                } else {
                    token.moved.kind
                };

                self.take(token.to);

                // NNUE inverse: remove the piece that was at `to`
                if UPDATE_NNUE && token.captured.is_none() {
                    self.nn_remove_piece(token.to, kind_at_to, color);
                }

                self.put(from, token.moved); // restore pre-promotion piece

                // NNUE inverse: put back the original piece at `from`
                if UPDATE_NNUE && token.captured.is_none() {
                    self.nn_add_piece(from, token.moved.kind, color);
                }

                if let Some(cap) = token.captured {
                    self.put(token.to, cap);
                    let before_remove = self.hand[color.index()].get(cap.kind.unpromoted());
                    self.hand[color.index()].remove(cap.kind.unpromoted());

                    // NNUE inverse: captured piece reappears on board; threshold feature for before_remove turns off
                    if UPDATE_NNUE {
                        self.nn_undo_capture_piece(
                            (from, token.to, token.moved.kind, kind_at_to, color),
                            (token.to, cap.kind, cap.color),
                            (cap.kind.unpromoted(), before_remove, color),
                        );
                    }
                }

                // NNUE: undo of a king move, same rationale as do_move's own
                // refresh above. Deliberately placed *after* the captured-piece
                // block: a king-capture undo restores `self.hand` in that
                // block, and `refresh_acc()` reads `self.hand` -- refreshing
                // any earlier would read stale hand state.
                #[cfg(feature = "king_relative_b_small")]
                if UPDATE_NNUE && token.moved.kind == PieceKind::Ou {
                    self.refresh_acc();
                }
            }
        }
    }

    #[inline(always)]
    fn undo_quiet_move<const UPDATE_NNUE: bool>(
        &mut self,
        from: Square,
        to: Square,
        kind: PieceKind,
        color: Color,
    ) {
        let color_index = color.index();
        let moved = Piece::new(color, kind);

        debug_assert_eq!(self.mailbox[to.index() as usize], Some(moved));
        debug_assert!(self.mailbox[from.index() as usize].is_none());

        let from_mask = Bitboard::from_square(from);
        let to_mask = Bitboard::from_square(to);
        let move_mask = from_mask | to_mask;
        self.piece_bb[color_index][kind.index()] ^= move_mask;
        self.occ[color_index] ^= move_mask;
        self.occupied ^= move_mask;
        self.mailbox[to.index() as usize] = None;
        self.mailbox[from.index() as usize] = Some(moved);

        match kind {
            PieceKind::Fu => {
                if from.file_0() != to.file_0() {
                    let from_file = Bitboard::file_bb(from.file_0());
                    let to_file = Bitboard::file_bb(to.file_0());
                    if (self.piece_bb[color_index][kind.index()] & to_file).is_empty() {
                        self.pawn_files[color_index] &= !to_file;
                    }
                    self.pawn_files[color_index] |= from_file;
                }
            }
            PieceKind::Kin
            | PieceKind::Tokin
            | PieceKind::Narikyo
            | PieceKind::Narikei
            | PieceKind::Narigin => {
                self.gold_like[color_index] ^= move_mask;
            }
            PieceKind::Kaku | PieceKind::Uma => {
                self.bishop_sliders[color_index] ^= move_mask;
            }
            PieceKind::Hisha | PieceKind::Ryu => {
                self.rook_sliders[color_index] ^= move_mask;
            }
            PieceKind::Ou => {
                self.king_square[color_index] = Some(from);
            }
            PieceKind::Kyou | PieceKind::Kei | PieceKind::Gin => {}
        }

        if UPDATE_NNUE {
            self.nn_move_piece(to, from, kind, color);
        }
    }

    // ---- Null Move (for Null Move Pruning) ----

    /// Apply a null move: pass the turn without moving any piece.
    /// Toggles side_to_move and flips the side-to-move Zobrist key.
    /// Does NOT update ply, acc, or piece bitboards.
    pub fn do_null_move(&mut self) -> NullToken {
        self.invalidate_legality_cache();
        let prev_hash = self.hash;
        self.hash ^= zobrist::side_key();
        self.side_to_move = self.side_to_move.flip();
        NullToken { prev_hash }
    }

    /// Undo a null move, restoring side_to_move and hash.
    pub fn undo_null_move(&mut self, tok: NullToken) {
        self.invalidate_legality_cache();
        self.hash = tok.prev_hash;
        self.side_to_move = self.side_to_move.flip();
    }
}

/// Opaque token for the accumulator-skipping legality probe path.
pub(crate) struct LegalityMoveToken(MoveToken);

/// Opaque token for the metadata-free pawn-drop probe path.
pub(crate) struct PawnDropProbeToken {
    color: Color,
    to: Square,
}

/// Opaque token returned by `Board::do_null_move`; passed to `Board::undo_null_move`.
#[derive(Clone, Copy, Debug)]
pub struct NullToken {
    pub(crate) prev_hash: u64,
}
