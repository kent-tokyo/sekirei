//! `NumPy`'s `default_rng` streams (`SeedSequence` and `PCG64`) and the data
//! order of `scripts/train_halfkp.py`, so both trainers read the same records
//! in the same batches for the same seed.

const MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

pub struct Rng {
    state: u128,
    increment: u128,
    /// Upper half of a 64-bit draw that a 32-bit draw left over.
    half: Option<u32>,
}

impl Rng {
    /// `np.random.default_rng(seed)`; a tuple of seeds is a longer slice.
    pub fn new(seed: &[u64]) -> Self {
        let mut entropy = Vec::new();
        for &value in seed {
            entropy.push(value as u32);
            if value >> 32 != 0 {
                entropy.push((value >> 32) as u32);
            }
        }
        let words = seed_sequence(&entropy);
        let pair = |i: usize| u128::from(words[i]) << 64 | u128::from(words[i + 1]);
        let mut rng = Self {
            state: 0,
            increment: pair(2) << 1 | 1,
            half: None,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(pair(0));
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(self.increment);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if let Some(half) = self.half.take() {
            return half;
        }
        let value = self.next_u64();
        self.half = Some((value >> 32) as u32);
        value as u32
    }

    /// `Generator.random()`: uniform in `[0, 1)`.
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `Generator.integers(low, high)`, `high` excluded (Lemire's method).
    pub fn integers(&mut self, low: u64, high: u64) -> u64 {
        let range = high - low;
        if range == 1 {
            return low;
        }
        if range <= u64::from(u32::MAX) {
            let threshold = (1u64 << 32) % range;
            loop {
                let product = u64::from(self.next_u32()) * range;
                if u64::from(product as u32) >= threshold {
                    return low + (product >> 32);
                }
            }
        }
        // NumPy takes a full 32-bit range directly.
        if range == 1 << 32 {
            return low + u64::from(self.next_u32());
        }
        let threshold = (1u128 << 64) % u128::from(range);
        loop {
            let product = u128::from(self.next_u64()) * u128::from(range);
            if u128::from(product as u64) >= threshold {
                return low + (product >> 64) as u64;
            }
        }
    }
}

fn seed_sequence(entropy: &[u32]) -> [u64; 4] {
    let mut constant = 0x43b0_d7e5u32;
    let mut hash = |mut value: u32| {
        value ^= constant;
        constant = constant.wrapping_mul(0x931e_8875);
        value = value.wrapping_mul(constant);
        value ^ value >> 16
    };
    let mix = |x: u32, y: u32| {
        let value = x
            .wrapping_mul(0xca01_f9dd)
            .wrapping_sub(y.wrapping_mul(0x4973_f715));
        value ^ value >> 16
    };
    let mut pool = [0u32; 4];
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hash(entropy.get(i).copied().unwrap_or(0));
    }
    for source in 0..4 {
        for target in 0..4 {
            if source != target {
                pool[target] = mix(pool[target], hash(pool[source]));
            }
        }
    }
    for &word in entropy.iter().skip(4) {
        for slot in &mut pool {
            *slot = mix(*slot, hash(word));
        }
    }
    let mut constant = 0x8b51_f9ddu32;
    let mut output = [0u32; 8];
    for (i, word) in output.iter_mut().enumerate() {
        let mut value = pool[i % 4] ^ constant;
        constant = constant.wrapping_mul(0x58f3_8ded);
        value = value.wrapping_mul(constant);
        *word = value ^ value >> 16;
    }
    std::array::from_fn(|i| u64::from(output[2 * i]) | u64::from(output[2 * i + 1]) << 32)
}

/// Deterministic permutation of `0..size` in constant memory.
pub struct AffinePermutation {
    size: u64,
    multiplier: u64,
    shift: u64,
}

impl AffinePermutation {
    pub fn new(size: u64, seed: u64) -> Self {
        assert!(size > 0, "permutation size must be positive");
        if size == 1 {
            return Self {
                size,
                multiplier: 0,
                shift: 0,
            };
        }
        let mut rng = Rng::new(&[seed]);
        let mut multiplier = rng.integers(1, size);
        while gcd(multiplier, size) != 1 {
            multiplier = ((multiplier + 1) % size).max(1);
        }
        Self {
            size,
            multiplier,
            shift: rng.integers(0, size),
        }
    }

    pub fn get(&self, rank: u64) -> u64 {
        debug_assert!(rank < self.size);
        ((u128::from(rank) * u128::from(self.multiplier) + u128::from(self.shift))
            % u128::from(self.size)) as u64
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    // The expected values were printed by NumPy 2's default_rng.
    #[test]
    fn matches_numpy_streams() {
        include!("numpy_vectors.in");
    }

    #[test]
    fn permutation_visits_every_index_once() {
        for size in [1, 2, 3, 997, 1000] {
            let order = AffinePermutation::new(size, 17);
            let mut seen: Vec<u64> = (0..size).map(|rank| order.get(rank)).collect();
            seen.sort_unstable();
            assert!(seen.into_iter().eq(0..size));
        }
    }
}
