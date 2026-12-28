//! Compares `Hand` with the states of the AnTT model in `verification/rattle`
//! (regenerate with `scripts/check_antt_proofs.sh --write`).

use sekirei_core::hand::Hand;
use sekirei_verify::{HAND_KINDS, HAND_LIMITS};

/// `Hand::packed * 128` plus one bit per kind the hand lists.
fn state(hand: &Hand) -> u64 {
    let present: u64 = hand
        .iter()
        .map(|kind| {
            1 << HAND_KINDS
                .iter()
                .position(|&k| k == kind)
                .expect("a hand kind")
        })
        .sum();
    u64::from(hand.packed()) * 128 + present
}

#[test]
fn hand_matches_the_antt_model() {
    let mut hand = Hand::new();
    let mut states = Vec::new();
    for adding in [true, false] {
        for (kind, limit) in HAND_KINDS.into_iter().zip(HAND_LIMITS) {
            for _ in 0..limit {
                if adding {
                    hand.add_captured(kind);
                } else {
                    hand.remove(kind);
                }
                states.push(state(&hand));
            }
        }
    }
    let expected: Vec<u64> = include_str!("../../../verification/rattle/vectors/hand.txt")
        .lines()
        .map(|line| line.parse().expect("a number"))
        .collect();
    assert_eq!(states, expected);
}
