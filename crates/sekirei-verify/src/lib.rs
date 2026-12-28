//! Simple reference models of the Sekirei board primitives.
//!
//! The tests in `tests/` compare the engine code with these models over every
//! valid input where that is possible. The models favour being obviously right
//! over being fast. Proofs about the matching AnTT models live in
//! `verification/rattle`.

use sekirei_core::piece::PieceKind;

/// The seven kinds that can be held in hand, in the order of the model arrays.
pub const HAND_KINDS: [PieceKind; 7] = [
    PieceKind::Fu,
    PieceKind::Kyou,
    PieceKind::Kei,
    PieceKind::Gin,
    PieceKind::Kin,
    PieceKind::Kaku,
    PieceKind::Hisha,
];

/// Number of pieces of each hand kind in a whole game.
pub const HAND_LIMITS: [u8; 7] = [18, 4, 4, 4, 4, 2, 2];

/// Every hand one side can hold: one count per entry of [`HAND_KINDS`].
pub fn all_hands() -> impl Iterator<Item = [u8; 7]> {
    let total: u32 = HAND_LIMITS.iter().map(|&n| u32::from(n) + 1).product();
    (0..total).map(|mut index| {
        HAND_LIMITS.map(|limit| {
            let base = u32::from(limit) + 1;
            let count = index % base;
            index /= base;
            count as u8
        })
    })
}

/// SplitMix64: a small fixed-seed generator for reproducible inputs.
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    /// Next pseudo-random word.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}
