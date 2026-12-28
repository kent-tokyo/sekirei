//! Compares `Hand` with a plain array of counts in every reachable state.

use std::collections::HashSet;

use sekirei_core::hand::Hand;
use sekirei_core::piece::PieceKind;
use sekirei_verify::{HAND_KINDS, HAND_LIMITS, all_hands};

fn build(counts: [u8; 7]) -> Hand {
    let mut hand = Hand::new();
    for (kind, count) in HAND_KINDS.into_iter().zip(counts) {
        for _ in 0..count {
            hand.add_captured(kind);
        }
    }
    hand
}

fn check(hand: &Hand, counts: [u8; 7]) {
    for (kind, count) in HAND_KINDS.into_iter().zip(counts) {
        assert_eq!(hand.get(kind), count, "{kind:?} in {counts:?}");
    }
    let held: Vec<PieceKind> = HAND_KINDS
        .into_iter()
        .zip(counts)
        .filter(|&(_, count)| count > 0)
        .map(|(kind, _)| kind)
        .collect();
    assert_eq!(hand.iter().collect::<Vec<_>>(), held, "{counts:?}");
    assert_eq!(hand.is_empty(), held.is_empty(), "{counts:?}");
}

#[test]
fn empty_hand() {
    check(&Hand::new(), [0; 7]);
    assert_eq!(Hand::new(), Hand::default());
    assert_eq!(Hand::new().packed(), 0);
}

#[test]
fn every_state_and_every_valid_operation_matches_the_model() {
    let mut words = HashSet::new();
    for counts in all_hands() {
        let hand = build(counts);
        check(&hand, counts);
        assert!(
            words.insert(hand.packed()),
            "packed word reused: {counts:?}"
        );

        for (index, kind) in HAND_KINDS.into_iter().enumerate() {
            if counts[index] < HAND_LIMITS[index] {
                let mut more = counts;
                more[index] += 1;

                let mut added = hand;
                added.add_captured(kind);
                check(&added, more);

                // A captured promoted piece enters the hand as its base kind.
                let mut promoted = hand;
                promoted.add_captured(kind.promoted());
                assert_eq!(promoted, added, "{kind:?} in {counts:?}");

                let mut restored = hand;
                restored.restore(kind);
                assert_eq!(restored, added, "{kind:?} in {counts:?}");
            }
            if counts[index] > 0 {
                let mut less = counts;
                less[index] -= 1;

                let mut removed = hand;
                removed.remove(kind);
                check(&removed, less);

                removed.restore(kind);
                assert_eq!(removed, hand, "{kind:?} in {counts:?}");
            }
        }
    }
    assert_eq!(words.len(), 106_875);
}
