//! Lock-free Transposition Table backed by AtomicU64 pairs.
//!
//! Each slot uses two 64-bit atomics and the XOR-trick for wait-free reads:
//!
//!   key_stored  = hash ^ data
//!   data_stored = packed score + depth + bound + move
//!
//! A reader XORs the two loaded words; if the result matches `hash` the entry
//! is consistent. A torn write (concurrent overwrite) produces a key mismatch
//! and is discarded as a cache miss — safe, never incorrect.
//!
//! Data word bit layout (64 bits):
//!
//! ```text
//! [63]     PV flag (the node was on a principal variation, `store_pv`)
//! [62:32]  score (31-bit signed)
//! [31:25]  depth (7 bits, 0-127)
//! [24:23]  bound (2 bits: 0=Exact, 1=Lower, 2=Upper)
//! [22:16]  to    (7 bits, square index 0-80)
//! [15:9]   from  (7 bits, 0-80 = square, 81 = drop)
//! [8]      promote (1 bit)
//! [7:4]    piece_kind (4 bits, 0-13)
//! [3:0]    (spare)
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::mv::Move;
use crate::piece::PieceKind;
use crate::square::Square;

// Test-process-only observations of the existing same-position replacement
// decision. The observer and its call site disappear from native builds.
#[cfg(test)]
mod tt_keep_depth_test_observer {
    use super::{Bound, GEN_MASK_U64, TtEntry};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    pub(super) static ACTIVE: AtomicBool = AtomicBool::new(false);
    static COUNTERS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

    #[cfg(feature = "tune")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct Snapshot {
        pub attempts: u64,
        pub replaced: u64,
        pub rejected: u64,
        pub lower: u64,
        pub upper: u64,
        pub lower_replaced: u64,
        pub lower_rejected: u64,
        pub upper_replaced: u64,
        pub upper_rejected: u64,
    }

    #[cfg(feature = "tune")]
    pub(super) fn reset() {
        for counter in &COUNTERS {
            counter.store(0, Ordering::Relaxed);
        }
    }

    #[cfg(feature = "tune")]
    pub(super) fn snapshot() -> Snapshot {
        let v = COUNTERS
            .each_ref()
            .map(|counter| counter.load(Ordering::Relaxed));
        Snapshot {
            attempts: v[0],
            replaced: v[1],
            rejected: v[2],
            lower: v[3],
            upper: v[4],
            lower_replaced: v[5],
            lower_rejected: v[6],
            upper_replaced: v[7],
            upper_rejected: v[8],
        }
    }

    #[cfg(feature = "tune")]
    pub(super) fn restore(snapshot: Snapshot) {
        let values = [
            snapshot.attempts,
            snapshot.replaced,
            snapshot.rejected,
            snapshot.lower,
            snapshot.upper,
            snapshot.lower_replaced,
            snapshot.lower_rejected,
            snapshot.upper_replaced,
            snapshot.upper_rejected,
        ];
        for (counter, value) in COUNTERS.iter().zip(values) {
            counter.store(value, Ordering::Relaxed);
        }
    }

    pub(super) fn observe(
        existing: u64,
        existing_depth: u8,
        entry: &TtEntry,
        mode: i32,
        generation: u64,
        replace: bool,
    ) {
        if !ACTIVE.load(Ordering::Relaxed)
            || mode & 2 == 0
            || existing & GEN_MASK_U64 != generation
            || entry.bound == Bound::Exact
            || existing_depth.checked_sub(entry.depth) != Some(2)
        {
            return;
        }
        let keep = crate::search::params::TT_KEEP_DEPTH();
        assert!(
            matches!(keep, 1 | 2),
            "isolated observer expects only the declared one-factor arms"
        );
        assert_eq!(
            replace,
            keep == 2,
            "actual same-generation non-Exact gap2 replacement differs"
        );
        COUNTERS[0].fetch_add(1, Ordering::Relaxed);
        COUNTERS[if replace { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        match entry.bound {
            Bound::Lower => {
                COUNTERS[3].fetch_add(1, Ordering::Relaxed);
                COUNTERS[if replace { 5 } else { 6 }].fetch_add(1, Ordering::Relaxed);
            }
            Bound::Upper => {
                COUNTERS[4].fetch_add(1, Ordering::Relaxed);
                COUNTERS[if replace { 7 } else { 8 }].fetch_add(1, Ordering::Relaxed);
            }
            Bound::Exact => unreachable!("Exact is excluded from the observed domain"),
        }
    }
}

/// How the stored score should be interpreted relative to alpha/beta
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    /// The stored score is the true score.
    Exact = 0,
    /// Fail-high: the true score is >= the stored score (beta cutoff node).
    Lower = 1,
    /// Fail-low: the true score is <= the stored score (all moves failed low).
    Upper = 2,
}

/// A decoded TT entry
#[derive(Clone, Copy, Debug)]
pub struct TtEntry {
    /// Search score for the stored position.
    pub score: i32,
    /// Depth the score was searched to; stores saturate at 127 (the packed limit).
    pub depth: u8,
    /// How `score` should be interpreted relative to alpha/beta.
    pub bound: Bound,
    /// Best move found for the position, if any.
    pub mv: Option<Move>,
}

/// Optional write-topology counters for a bounded, read-only TT diagnostic.
///
/// The normal table has no observer attached, so the search hot path retains
/// its existing behavior. When attached, these counters distinguish exact-key
/// equal-depth rewrites from shallower-write rejections and slot collisions;
/// they are evidence about write topology, not a correctness or strength
/// verdict.
#[derive(Default)]
pub struct TtWriteStats {
    attempted: AtomicU64,
    committed: AtomicU64,
    same_hash: AtomicU64,
    equal_depth_overwrites: AtomicU64,
    shallower_rejections: AtomicU64,
    weaker_bound_rejections: AtomicU64,
    collision_overwrites: AtomicU64,
}

/// A stable snapshot of [`TtWriteStats`] suitable for a diagnostic record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtWriteSnapshot {
    /// Number of attempted stores.
    pub attempted: u64,
    /// Number of stores that replaced the slot contents.
    pub committed: u64,
    /// Number of attempts whose exact hash matched the slot contents.
    pub same_hash: u64,
    /// Number of exact-key rewrites at the same search depth.
    pub equal_depth_overwrites: u64,
    /// Number of exact-key writes rejected for being shallower.
    pub shallower_rejections: u64,
    /// Exact PV entries retained over compatible one-sided bounds.
    pub weaker_bound_rejections: u64,
    /// Number of writes that replaced a different hash in the same slot.
    pub collision_overwrites: u64,
}

impl TtWriteStats {
    /// Capture one relaxed, internally consistent-enough diagnostic snapshot.
    pub fn snapshot(&self) -> TtWriteSnapshot {
        TtWriteSnapshot {
            attempted: self.attempted.load(Ordering::Relaxed),
            committed: self.committed.load(Ordering::Relaxed),
            same_hash: self.same_hash.load(Ordering::Relaxed),
            equal_depth_overwrites: self.equal_depth_overwrites.load(Ordering::Relaxed),
            shallower_rejections: self.shallower_rejections.load(Ordering::Relaxed),
            weaker_bound_rejections: self.weaker_bound_rejections.load(Ordering::Relaxed),
            collision_overwrites: self.collision_overwrites.load(Ordering::Relaxed),
        }
    }
}

// ---- Packing / unpacking ----

const FROM_DROP: u64 = 81;
/// Slots per bucket in the `TT_BUCKET` layout (four 16-byte slots, one cache line).
const BUCKET: usize = 4;
/// Generation bits [3:0] of the data word.
const GEN_MASK: u8 = 0xF;
const GEN_MASK_U64: u64 = 0xF;
/// Move bits [22:4] of the data word.
const MOVE_BITS: u64 = 0x7F_FFF0;
const BOUND_MASK: u64 = 0x3;
const BOUND_SHIFT: u32 = 23;
/// PV flag bit of the data word.
const PV_BIT: u64 = 1 << 63;
/// Maximum conservative depth representable by the packed seven-bit field.
const MAX_STORED_DEPTH: u8 = 127;

/// Convert a search depth before narrowing to the public entry field.
#[inline]
pub(crate) fn depth_to_tt(depth: u32) -> u8 {
    depth.min(u32::from(MAX_STORED_DEPTH)) as u8
}

fn pack(entry: &TtEntry) -> u64 {
    let score = u64::from(entry.score as u32 & 0x7FFF_FFFF) << 32;
    let depth = u64::from(entry.depth.min(MAX_STORED_DEPTH)) << 25;
    let bound = (entry.bound as u64) << BOUND_SHIFT;

    let (to, from, promote, kind) = match entry.mv {
        None => (0u64, FROM_DROP, 0u64, 0u64),
        Some(m) => {
            let from_v = match m.from {
                None => FROM_DROP,
                Some(sq) => sq.index() as u64,
            };
            (
                m.to.index() as u64,
                from_v,
                m.promote as u64,
                m.piece_kind.index() as u64,
            )
        }
    };

    score | depth | bound | (to << 16) | (from << 9) | (promote << 8) | (kind << 4)
}

fn unpack_score(data: u64) -> i32 {
    // 31-bit signed score in [62:32]: shift the PV flag out, sign-extend.
    (((data >> 32) as u32) << 1) as i32 >> 1
}

fn unpack(data: u64) -> TtEntry {
    let score = unpack_score(data);
    let depth = ((data >> 25) & 0x7F) as u8;
    let bound = match (data >> BOUND_SHIFT) & BOUND_MASK {
        0 => Bound::Exact,
        1 => Bound::Lower,
        _ => Bound::Upper,
    };
    let to_idx = ((data >> 16) & 0x7F) as u8;
    let from_val = ((data >> 9) & 0x7F) as u8;
    let promote = ((data >> 8) & 0x1) != 0;
    let kind_idx = ((data >> 4) & 0xF) as u8;

    let mv = if from_val as u64 == FROM_DROP && to_idx == 0 && kind_idx == 0 {
        None
    } else {
        let from = if from_val as u64 == FROM_DROP {
            None
        } else {
            Some(Square::from_index(from_val))
        };
        PieceKind::from_u8(kind_idx).map(|kind| Move {
            from,
            to: Square::from_index(to_idx),
            piece_kind: kind,
            promote,
        })
    };

    TtEntry {
        score,
        depth,
        bound,
        mv,
    }
}

// ---- Slot ----

struct TtSlot {
    key: AtomicU64, // hash XOR data (consistency check)
    data: AtomicU64,
}

/// Four slots on one 64-byte cache line: the `TT_BUCKET` bucket, and four
/// independent slots of the direct-mapped layout.
#[repr(align(64))]
struct Bucket([TtSlot; BUCKET]);

// ---- Public API ----

/// Shared, lock-free transposition table.
/// Wrap in `Arc` to share across search threads.
pub struct Tt {
    table: Box<[Bucket]>,
    mask: usize, // len - 1, for fast power-of-2 indexing
    write_stats: Option<Arc<TtWriteStats>>,
    domain: u64,
    /// Search counter (low four bits are stored in each entry when
    /// `TT_BUCKET` is non-zero), advanced by [`Tt::new_search`].
    generation: AtomicU8,
    /// Fixed `TT_BUCKET` layout for this table (tests and diagnostics), or
    /// `None` to follow the search parameter.
    layout: Option<i32>,
}

impl Tt {
    /// Create a TT with capacity rounded down to the nearest power of two.
    /// `size_mb` is in mebibytes; each slot is 16 bytes.
    pub fn new(size_mb: usize) -> Arc<Self> {
        Self::new_with_stats(size_mb, None)
    }

    /// Create a table with an optional write-topology observer.
    pub fn new_with_stats(size_mb: usize, stats: Option<Arc<TtWriteStats>>) -> Arc<Self> {
        Self::new_with_stats_and_domain(size_mb, stats, 0)
    }

    /// Create a table with a fixed `TT_BUCKET` layout instead of the search
    /// parameter's (0: direct-mapped; see `TT_BUCKET`).
    pub fn new_with_layout(
        size_mb: usize,
        stats: Option<Arc<TtWriteStats>>,
        layout: i32,
    ) -> Arc<Self> {
        let mut tt = Self::new_with_stats_and_domain(size_mb, stats, 0);
        Arc::get_mut(&mut tt)
            .expect("a new table has a single owner")
            .layout = Some(layout);
        tt
    }

    #[inline]
    fn layout(&self) -> i32 {
        self.layout.unwrap_or_else(crate::search::params::TT_BUCKET)
    }

    /// Create a table whose key space is isolated for one evaluator domain.
    ///
    /// A caller that can reuse one process-owned TT for both material and NNUE
    /// searches must choose the corresponding domain. The board hash remains
    /// unchanged; the domain is mixed only inside the TT key consistency check.
    pub fn new_for_evaluation(size_mb: usize, nnue: bool) -> Arc<Self> {
        let domain = if nnue {
            0x5345_4b49_5257_4e4e
        } else {
            0x5345_4b49_5257_4d41
        };
        Self::new_with_stats_and_domain(size_mb, None, domain)
    }

    fn new_with_stats_and_domain(
        size_mb: usize,
        stats: Option<Arc<TtWriteStats>>,
        domain: u64,
    ) -> Arc<Self> {
        let bytes = size_mb.max(1) * 1024 * 1024;
        let count = floor_pow2((bytes / 16).max(1));
        let count = count.max(BUCKET);
        let table: Box<[Bucket]> = (0..count / BUCKET)
            .map(|_| {
                Bucket(std::array::from_fn(|_| TtSlot {
                    key: AtomicU64::new(0),
                    data: AtomicU64::new(0),
                }))
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Arc::new(Tt {
            table,
            mask: count - 1,
            write_stats: stats,
            domain,
            generation: AtomicU8::new(0),
            layout: None,
        })
    }

    #[inline]
    fn slot(&self, hash: u64) -> &TtSlot {
        let i = self.key_hash(hash) as usize & self.mask;
        &self.table[i / BUCKET].0[i % BUCKET]
    }

    #[inline]
    fn key_hash(&self, hash: u64) -> u64 {
        hash ^ self.domain
    }

    /// Start a new search: entries written before it age by one step. Only
    /// the four-slot bucket layout (`TT_BUCKET`) reads the age.
    pub fn new_search(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    /// Number of `new_search` calls so far.
    pub fn search_count(&self) -> u64 {
        u64::from(self.generation.load(Ordering::Relaxed))
    }

    #[inline]
    fn generation_bits(&self) -> u64 {
        u64::from(self.generation.load(Ordering::Relaxed) & GEN_MASK)
    }

    /// Probe the table. Returns `Some(entry)` on a hit, `None` on a miss or torn read.
    pub fn probe(&self, hash: u64) -> Option<TtEntry> {
        self.probe_data(hash).map(unpack)
    }

    /// Probe the table, with the PV flag of the entry (see [`Tt::store_pv`]).
    pub fn probe_pv(&self, hash: u64) -> Option<(TtEntry, bool)> {
        self.probe_data(hash)
            .map(|data| (unpack(data), data & PV_BIT != 0))
    }

    #[inline]
    fn probe_data(&self, hash: u64) -> Option<u64> {
        let key_hash = self.key_hash(hash);
        if self.layout() & 1 != 0 {
            let bucket = &self.table[(key_hash as usize & self.mask) / BUCKET];
            for slot in &bucket.0 {
                let data = slot.data.load(Ordering::Relaxed);
                let key = slot.key.load(Ordering::Relaxed);
                if key ^ data == key_hash {
                    return Some(data);
                }
            }
            return None;
        }
        let slot = self.slot(hash);
        // Load data first, then key. With the XOR trick, a torn write makes key ^ data != hash.
        let data = slot.data.load(Ordering::Relaxed);
        let key = slot.key.load(Ordering::Relaxed);
        (key ^ data == key_hash).then_some(data)
    }

    /// Store into the four-slot bucket of `hash` (`TT_BUCKET` bit 0).
    fn store_bucket(&self, key_hash: u64, entry: &TtEntry, mode: i32, flags: u64) -> bool {
        let generation = self.generation_bits();
        let slots = &self.table[(key_hash as usize & self.mask) / BUCKET].0;
        let mut victim = 0;
        let mut victim_value = i32::MAX;
        for (i, slot) in slots.iter().enumerate() {
            let data = slot.data.load(Ordering::Relaxed);
            let key = slot.key.load(Ordering::Relaxed);
            if key ^ data == key_hash {
                if let Some(data) = self.same_position_data(data, entry, mode, generation, flags) {
                    self.write(slot, key_hash, data);
                    return true;
                }
                return false;
            }
            let value = if data == 0 {
                i32::MIN
            } else {
                let age = (generation.wrapping_sub(data & GEN_MASK_U64) & GEN_MASK_U64) as i32;
                ((data >> 25) & 0x7F) as i32 - crate::search::params::TT_AGE_WEIGHT() * age
            };
            if value < victim_value {
                victim_value = value;
                victim = i;
            }
        }
        if let Some(stats) = &self.write_stats
            && slots[victim].data.load(Ordering::Relaxed) != 0
        {
            stats.collision_overwrites.fetch_add(1, Ordering::Relaxed);
        }
        self.write(&slots[victim], key_hash, pack(entry) | flags | generation);
        true
    }

    /// Data to write over an entry of the same position, or `None` to keep it.
    fn same_position_data(
        &self,
        existing: u64,
        entry: &TtEntry,
        mode: i32,
        generation: u64,
        flags: u64,
    ) -> Option<u64> {
        if let Some(stats) = &self.write_stats {
            stats.same_hash.fetch_add(1, Ordering::Relaxed);
        }
        let existing_depth = ((existing >> 25) & 0x7F) as u8;
        let replace = if mode & 2 != 0 {
            entry.bound == Bound::Exact
                || i32::from(entry.depth) + crate::search::params::TT_KEEP_DEPTH()
                    >= i32::from(existing_depth)
                || existing & GEN_MASK_U64 != generation
        } else {
            entry.depth >= existing_depth
        };
        #[cfg(test)]
        tt_keep_depth_test_observer::observe(
            existing,
            existing_depth,
            entry,
            mode,
            generation,
            replace,
        );
        if !replace {
            if let Some(stats) = &self.write_stats {
                stats.shallower_rejections.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        // A current-generation exact PV at the same depth already gives
        // a tighter bound if the new cutoff agrees with its score.
        if mode & 2 != 0
            && entry.depth != 0
            && entry.depth == existing_depth
            && existing & GEN_MASK_U64 == generation
            && existing & PV_BIT != 0
            && (existing >> BOUND_SHIFT) & BOUND_MASK == Bound::Exact as u64
            && match entry.bound {
                Bound::Lower => entry.score <= unpack_score(existing),
                Bound::Upper => entry.score >= unpack_score(existing),
                Bound::Exact => false,
            }
        {
            if let Some(stats) = &self.write_stats {
                stats
                    .weaker_bound_rejections
                    .fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        let mut data = pack(entry) | flags;
        if mode & 2 != 0 && entry.mv.is_none() {
            data = (data & !MOVE_BITS) | (existing & MOVE_BITS);
        }
        data |= if mode == 0 { 0 } else { generation };
        // A matching key and identical payload need no new publication.
        (data != existing).then_some(data)
    }

    #[inline]
    fn write(&self, slot: &TtSlot, key_hash: u64, data: u64) {
        slot.data.store(data, Ordering::Relaxed);
        slot.key.store(key_hash ^ data, Ordering::Relaxed);
        if let Some(stats) = &self.write_stats {
            stats.committed.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Store an entry (depth-preferred: keep deeper results).
    pub fn store(&self, hash: u64, entry: TtEntry) {
        let _ = self.store_flags(hash, entry, 0);
    }

    /// Store an entry with its PV flag: whether the node was on a principal
    /// variation (or its entry already said so). [`Tt::store`] clears it.
    pub fn store_pv(&self, hash: u64, entry: TtEntry, pv: bool) {
        let _ = self.store_flags(hash, entry, if pv { PV_BIT } else { 0 });
    }

    /// Store an entry and report whether this call committed it.
    ///
    /// This is crate-private because only opt-in parallel diagnostics need to
    /// associate a committed entry with the worker that produced it. The
    /// ordinary public API deliberately keeps its historical unit return.
    pub(crate) fn store_pv_with_result(&self, hash: u64, entry: TtEntry, pv: bool) -> bool {
        self.store_flags(hash, entry, if pv { PV_BIT } else { 0 })
    }

    fn store_flags(&self, hash: u64, mut entry: TtEntry, flags: u64) -> bool {
        // Normalize before both replacement and packing: bit 7 would overlap
        // the score, and diagnostics must compare the same depth we store.
        entry.depth = entry.depth.min(MAX_STORED_DEPTH);
        if let Some(stats) = &self.write_stats {
            stats.attempted.fetch_add(1, Ordering::Relaxed);
        }
        let key_hash = self.key_hash(hash);
        let mode = self.layout();
        if mode & 1 != 0 {
            return self.store_bucket(key_hash, &entry, mode, flags);
        }
        let slot = self.slot(hash);
        if mode & 2 != 0 {
            let existing_data = slot.data.load(Ordering::Relaxed);
            let existing_key = slot.key.load(Ordering::Relaxed);
            let data = if existing_key ^ existing_data == key_hash {
                match self.same_position_data(
                    existing_data,
                    &entry,
                    mode,
                    self.generation_bits(),
                    flags,
                ) {
                    Some(data) => data,
                    None => return false,
                }
            } else {
                pack(&entry) | flags | self.generation_bits()
            };
            self.write(slot, key_hash, data);
            return true;
        }
        let existing_data = slot.data.load(Ordering::Relaxed);
        let existing_key = slot.key.load(Ordering::Relaxed);
        let occupied = existing_data != 0;
        let same_hash = existing_key ^ existing_data == key_hash;
        if let Some(stats) = &self.write_stats {
            if same_hash {
                stats.same_hash.fetch_add(1, Ordering::Relaxed);
            } else if occupied {
                stats.collision_overwrites.fetch_add(1, Ordering::Relaxed);
            }
        }
        let existing_depth = ((existing_data >> 25) & 0x7F) as u8;
        if same_hash && entry.depth < existing_depth {
            if let Some(stats) = &self.write_stats {
                stats.shallower_rejections.fetch_add(1, Ordering::Relaxed);
            }
            return false;
        }
        let data = pack(&entry) | flags;
        if same_hash {
            if data == existing_data {
                return false;
            }
            if entry.depth == existing_depth
                && let Some(stats) = &self.write_stats
            {
                stats.equal_depth_overwrites.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.write(slot, key_hash, data);
        true
    }

    /// Number of slots in the table.
    pub fn len(&self) -> usize {
        self.table.len() * BUCKET
    }

    /// True if the table has zero slots.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Approximate fill rate in permille (0-1000). Samples first 1000 slots.
    pub fn hashfull(&self) -> u32 {
        let sample = self.len().min(1000);
        let used = self
            .table
            .iter()
            .flat_map(|bucket| bucket.0.iter())
            .take(sample)
            .filter(|s| s.data.load(Ordering::Relaxed) != 0)
            .count();
        (used * 1000 / sample) as u32
    }

    /// Reset every slot in place (no reallocation). Call on `usinewgame` --
    /// without this, a long multi-game match reuses one process's TT across
    /// every game, so a later game's search can hit depth-preferred entries
    /// written by an earlier, unrelated game instead of searching fresh. That
    /// breaks reproducibility between match runs and lets one game's search
    /// state leak into another's result.
    pub fn clear(&self) {
        for slot in self.table.iter().flat_map(|bucket| bucket.0.iter()) {
            slot.data.store(0, Ordering::Relaxed);
            slot.key.store(0, Ordering::Relaxed);
        }
    }
}

/// Largest power of two ≤ n (returns 1 for n == 0).
fn floor_pow2(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        1usize << (usize::BITS - 1 - n.leading_zeros())
    }
}

#[cfg(test)]
#[path = "tt/unit.rs"]
mod tests;
