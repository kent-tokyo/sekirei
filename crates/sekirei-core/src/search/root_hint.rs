//! Sharing of root move order between threads.

use super::*;

/// One lock-free, invocation-scoped root-order hint shared by Lazy SMP
/// workers. The slot is reset before every `go`, so a persistent worker can
/// never consume a move from an earlier position.
pub(crate) struct RootHintChannel {
    pub(super) generation: AtomicU64,
    pub(super) packed: AtomicU64,
    pub(super) publications: GenerationCounter,
    pub(super) eligible_reads: GenerationCounter,
    pub(super) applied: GenerationCounter,
    pub(super) generation_gap_max: GenerationCounter,
    pub(super) generation_gap_sum: GenerationCounter,
    pub(super) depth_gap_max: GenerationCounter,
    pub(super) depth_gap_sum: GenerationCounter,
    pub(super) stale_reads: GenerationCounter,
    pub(super) stale_research_nodes: GenerationCounter,
    pub(super) research_nodes: GenerationCounter,
    pub(super) researches: GenerationCounter,
    pub(super) first_move_beta_cuts: GenerationCounter,
}

#[derive(Clone)]
pub(super) struct RootHintEndpoint {
    pub(super) channel: Arc<RootHintChannel>,
    pub(super) worker: usize,
}

#[derive(Clone)]
pub(super) struct RootHintOrder {
    pub(super) mv: Move,
    pub(super) generation: u64,
    pub(super) channel: Arc<RootHintChannel>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RootHintSnapshot {
    pub publications: u64,
    pub eligible_reads: u64,
    pub applied: u64,
    pub generation_gap_max: u64,
    pub generation_gap_sum: u64,
    pub depth_gap_max: u64,
    pub depth_gap_sum: u64,
    pub stale_reads: u64,
    pub stale_research_nodes: u64,
    pub research_nodes: u64,
    pub researches: u64,
    pub first_move_beta_cuts: u64,
}

pub(super) struct GenerationCounter {
    pub(super) packed: AtomicU64,
}

impl GenerationCounter {
    pub(super) const COUNT_BITS: u32 = RootHintChannel::GENERATION_SHIFT;
    pub(super) const COUNT_MASK: u64 = (1 << Self::COUNT_BITS) - 1;

    pub(super) const fn new() -> Self {
        Self {
            packed: AtomicU64::new(0),
        }
    }

    pub(super) fn reset(&self, generation: u64) {
        self.packed
            .store(generation << Self::COUNT_BITS, Ordering::Relaxed);
    }

    pub(super) fn increment(&self, generation: u64) {
        self.add(generation, 1);
    }

    pub(super) fn add(&self, generation: u64, amount: u64) {
        self.update(generation, amount, false);
    }

    pub(super) fn maximum(&self, generation: u64, value: u64) {
        self.update(generation, value, true);
    }

    pub(super) fn update(&self, generation: u64, amount: u64, maximum: bool) {
        let mut current = self.packed.load(Ordering::Relaxed);
        loop {
            if current >> Self::COUNT_BITS != generation {
                return;
            }
            let count = current & Self::COUNT_MASK;
            if count == Self::COUNT_MASK {
                return;
            }
            let next_count = if maximum {
                count.max(amount).min(Self::COUNT_MASK)
            } else {
                count.saturating_add(amount).min(Self::COUNT_MASK)
            };
            let next = (generation << Self::COUNT_BITS) | next_count;
            match self.packed.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(observed) => current = observed,
            }
        }
    }

    pub(super) fn get(&self, generation: u64) -> u64 {
        let value = self.packed.load(Ordering::Relaxed);
        if value >> Self::COUNT_BITS == generation {
            value & Self::COUNT_MASK
        } else {
            0
        }
    }
}

impl RootHintChannel {
    pub(super) const MOVE_BITS: u32 = 19;
    pub(super) const DEPTH_BITS: u32 = 8;
    pub(super) const WORKER_BITS: u32 = 9;
    pub(super) const MOVE_MASK: u64 = (1 << Self::MOVE_BITS) - 1;
    pub(super) const DEPTH_MASK: u64 = (1 << Self::DEPTH_BITS) - 1;
    pub(super) const WORKER_MASK: u64 = (1 << Self::WORKER_BITS) - 1;
    pub(super) const DEPTH_SHIFT: u32 = Self::MOVE_BITS;
    pub(super) const WORKER_SHIFT: u32 = Self::DEPTH_SHIFT + Self::DEPTH_BITS;
    pub(super) const GENERATION_SHIFT: u32 = Self::WORKER_SHIFT + Self::WORKER_BITS;
    pub(super) const GENERATION_MASK: u64 = (1 << (64 - Self::GENERATION_SHIFT)) - 1;

    pub(crate) fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            packed: AtomicU64::new(0),
            publications: GenerationCounter::new(),
            eligible_reads: GenerationCounter::new(),
            applied: GenerationCounter::new(),
            generation_gap_max: GenerationCounter::new(),
            generation_gap_sum: GenerationCounter::new(),
            depth_gap_max: GenerationCounter::new(),
            depth_gap_sum: GenerationCounter::new(),
            stale_reads: GenerationCounter::new(),
            stale_research_nodes: GenerationCounter::new(),
            research_nodes: GenerationCounter::new(),
            researches: GenerationCounter::new(),
            first_move_beta_cuts: GenerationCounter::new(),
        }
    }

    /// Start a new invocation and return the token every worker must retain.
    /// The generation is embedded in the same atomic word as the hint, so a
    /// delayed compare-exchange from an earlier invocation cannot repopulate
    /// the slot after this reset.
    pub(crate) fn begin_go(&self) -> u64 {
        // The packed representation retains 28 generation bits. LazySmpSearcher
        // serializes invocations and joins every helper before the next call,
        // so wrapping cannot make a live hint look current.
        let sequence = self.generation.fetch_add(1, Ordering::AcqRel);
        let generation = sequence % Self::GENERATION_MASK + 1;
        self.publications.reset(generation);
        self.eligible_reads.reset(generation);
        self.applied.reset(generation);
        self.generation_gap_max.reset(generation);
        self.generation_gap_sum.reset(generation);
        self.depth_gap_max.reset(generation);
        self.depth_gap_sum.reset(generation);
        self.stale_reads.reset(generation);
        self.stale_research_nodes.reset(generation);
        self.research_nodes.reset(generation);
        self.researches.reset(generation);
        self.first_move_beta_cuts.reset(generation);
        self.packed
            .store(generation << Self::GENERATION_SHIFT, Ordering::Release);
        generation
    }

    pub(super) fn current_generation(&self) -> u64 {
        (self.packed.load(Ordering::Acquire) >> Self::GENERATION_SHIFT) & Self::GENERATION_MASK
    }

    pub(super) fn encode(generation: u64, depth: u32, worker: usize, mv: Move) -> u64 {
        (u64::from(pack_killer(mv)) & Self::MOVE_MASK)
            | (u64::from(depth.min(Self::DEPTH_MASK as u32)) << Self::DEPTH_SHIFT)
            | ((worker.min(Self::WORKER_MASK as usize) as u64) << Self::WORKER_SHIFT)
            | ((generation & Self::GENERATION_MASK) << Self::GENERATION_SHIFT)
    }

    pub(super) fn decode(value: u64) -> Option<(u64, u32, usize, Move)> {
        let raw_move = (value & Self::MOVE_MASK) as u32;
        if raw_move == 0 {
            return None;
        }
        let mv = unpack_killer(raw_move)?;
        let depth = ((value >> Self::DEPTH_SHIFT) & Self::DEPTH_MASK) as u32;
        let worker = ((value >> Self::WORKER_SHIFT) & Self::WORKER_MASK) as usize;
        let generation = (value >> Self::GENERATION_SHIFT) & Self::GENERATION_MASK;
        Some((generation, depth, worker, mv))
    }

    /// Publish a completed helper iteration. Deeper hints win; equal-depth
    /// races are resolved by worker index and compact move encoding so the
    /// retained value does not depend on scheduling order.
    pub(super) fn publish(&self, generation: u64, depth: u32, worker: usize, mv: Move) {
        debug_assert!(worker > 0, "worker 0 consumes root hints");
        let candidate = Self::encode(generation, depth, worker, mv);
        let (_, stored_depth, stored_worker, stored_move) =
            Self::decode(candidate).expect("encoded root hint must contain a move");
        let candidate_key = (
            stored_depth,
            std::cmp::Reverse(stored_worker),
            std::cmp::Reverse(stored_move.raw()),
        );
        let mut current = self.packed.load(Ordering::Acquire);
        loop {
            let current_generation = (current >> Self::GENERATION_SHIFT) & Self::GENERATION_MASK;
            if current_generation != generation {
                return;
            }
            if let Some((_, old_depth, old_worker, old_move)) = Self::decode(current) {
                let old_key = (
                    old_depth,
                    std::cmp::Reverse(old_worker),
                    std::cmp::Reverse(old_move.raw()),
                );
                if old_key >= candidate_key {
                    return;
                }
            }
            match self.packed.compare_exchange_weak(
                current,
                candidate,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.publications.increment(generation);
                    return;
                }
                Err(observed) => current = observed,
            }
        }
    }

    pub(super) fn move_at_least(&self, generation: u64, depth: u32) -> Option<Move> {
        let (hint_generation, hint_depth, _, mv) =
            Self::decode(self.packed.load(Ordering::Acquire))?;
        if hint_generation != generation || hint_depth < depth {
            self.stale_reads.increment(generation);
            return None;
        }
        let gap = u64::from(hint_depth - depth);
        self.depth_gap_sum.add(generation, gap);
        self.depth_gap_max.maximum(generation, gap);
        self.eligible_reads.increment(generation);
        Some(mv)
    }

    pub(super) fn mark_applied(&self, generation: u64) {
        self.applied.increment(generation);
    }

    pub(crate) fn snapshot(&self, generation: u64) -> RootHintSnapshot {
        RootHintSnapshot {
            publications: self.publications.get(generation),
            eligible_reads: self.eligible_reads.get(generation),
            applied: self.applied.get(generation),
            generation_gap_max: self.generation_gap_max.get(generation),
            generation_gap_sum: self.generation_gap_sum.get(generation),
            depth_gap_max: self.depth_gap_max.get(generation),
            depth_gap_sum: self.depth_gap_sum.get(generation),
            stale_reads: self.stale_reads.get(generation),
            stale_research_nodes: self.stale_research_nodes.get(generation),
            research_nodes: self.research_nodes.get(generation),
            researches: self.researches.get(generation),
            first_move_beta_cuts: self.first_move_beta_cuts.get(generation),
        }
    }
}
