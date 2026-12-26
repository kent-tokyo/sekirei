//! Compares the public code with the outputs of the Lean models in
//! `formal/lean` (regenerate with `scripts/check_lean_proofs.sh --write`).

use std::time::Duration;

use sekirei_core::hand::Hand;
use sekirei_core::piece::PieceKind;
use sekirei_core::time_budget::{
    clock_limits, csa_fischer_bank_reserve_budget_ms, csa_legacy_budget_ms,
};

const KINDS: [PieceKind; 7] = [
    PieceKind::Fu,
    PieceKind::Kyou,
    PieceKind::Kei,
    PieceKind::Gin,
    PieceKind::Kin,
    PieceKind::Kaku,
    PieceKind::Hisha,
];

fn numbers(fields: &str) -> Vec<u64> {
    fields
        .split_whitespace()
        .map(|field| field.parse().expect("a number"))
        .collect()
}

#[test]
fn hand_counts_match_the_lean_model() {
    let mut hand = Hand::new();
    let mut checked = 0;
    for line in include_str!("lean_vectors/hand.txt").lines() {
        let [op, kind, word] = numbers(line)[..] else {
            panic!("bad line: {line}");
        };
        match op {
            0 => hand.add_captured(KINDS[kind as usize]),
            1 => hand.remove(KINDS[kind as usize]),
            _ => hand = Hand::new(),
        }
        assert_eq!(u64::from(hand.packed()), word, "{line}");
        checked += 1;
    }
    assert!(checked > 500);
}

#[test]
fn nnue_bias_limit_matches_the_lean_model() {
    // One line per supported transformer width: 256, then 512.
    let limits = numbers(&include_str!("lean_vectors/nnue.txt").replace('\n', " "));
    let limit = limits[usize::from(sekirei_core::halfkp::HALF_DIMS == 512)];
    assert_eq!(sekirei_core::halfkp::MAX_BIAS as u64, limit);
}

#[test]
fn time_budgets_match_the_lean_model() {
    let mut checked = 0;
    for line in include_str!("lean_vectors/time.txt").lines() {
        let (name, fields) = line.split_once(' ').expect("a name and fields");
        match (name, &numbers(fields)[..]) {
            ("clock", &[time, inc, byo, mtg, overhead, percent, hard, soft]) => {
                let limits =
                    clock_limits(time, inc, byo, (mtg != 0).then_some(mtg), overhead, percent);
                assert_eq!(limits.0, Duration::from_millis(hard), "{line}");
                assert_eq!(
                    limits.1,
                    (soft != 0).then(|| Duration::from_millis(soft)),
                    "{line}"
                );
            }
            ("legacy", &[main, period, fischer, budget]) => {
                assert_eq!(
                    csa_legacy_budget_ms(main, period, fischer == 1),
                    budget,
                    "{line}"
                );
            }
            ("reserve", &[main, inc, budget]) => {
                assert_eq!(
                    csa_fischer_bank_reserve_budget_ms(main, inc),
                    budget,
                    "{line}"
                );
            }
            _ => panic!("bad line: {line}"),
        }
        checked += 1;
    }
    assert!(checked > 800);
}
