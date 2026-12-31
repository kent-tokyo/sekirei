//! Guesses with one hidden layer, and plans that correct a policy.

use sekirei_next_opening::guess::{Choice, Input, Mixture, Network, loss, score};

/// Feature 0 is always there. Features 1 and 2 both or neither: class 0; one alone: class 1.
const PAIRS: [(&[Input], usize); 4] = [
    (&[(0, 1.0)], 0),
    (&[(0, 1.0), (1, 1.0)], 1),
    (&[(0, 1.0), (2, 1.0)], 1),
    (&[(0, 1.0), (1, 1.0), (2, 1.0)], 0),
];

fn taught(hidden: usize) -> f64 {
    let mut network = Network::new(3, hidden, 2, 1);
    for (inputs, class) in PAIRS.iter().cycle().take(8_000) {
        network.learn(inputs, *class, 0.1);
    }
    let guesses = PAIRS.map(|(inputs, class)| (network.chances(inputs), class));
    score(guesses.iter().map(|(p, class)| (p.as_slice(), *class))).loss
}

#[test]
fn only_a_hidden_layer_learns_what_two_features_mean_together() {
    assert!(taught(0) > 0.6, "{}", taught(0));
    assert!(taught(8) < 0.1, "{}", taught(8));
}

#[test]
fn an_untrained_guess_is_even() {
    let chances = Network::new(3, 4, 4, 1).chances(&[(2, 0.5)]);
    assert_eq!(chances, vec![0.25; 4]);
}

#[test]
fn the_score_counts_places() {
    let chances = [0.4, 0.3, 0.2, 0.1];
    let guesses = [0, 2, 3].map(|class| (chances.as_slice(), class));
    let score = score(guesses);
    assert!((score.first - 1.0 / 3.0).abs() < 1e-9);
    assert!((score.three - 2.0 / 3.0).abs() < 1e-9);
    let mean = (loss(&chances, 0) + loss(&chances, 2) + loss(&chances, 3)) / 3.0;
    assert!((score.loss - mean).abs() < 1e-9);
}

#[test]
fn equal_chances_do_not_count_as_right_twice() {
    let even = [0.5, 0.5];
    let score = score([(even.as_slice(), 0), (even.as_slice(), 1)]);
    assert_eq!(score.first, 0.5);
    assert_eq!(of_nothing(), 0.0);
}

fn of_nothing() -> f64 {
    score(std::iter::empty()).loss
}

fn choice(played: usize, hint: f64) -> Choice {
    Choice {
        moves: vec![(0.0, 0, hint), (0.0, 1, 0.0)],
        played,
    }
}

#[test]
fn plans_tell_moves_apart_that_look_alike_without_them() {
    let mut mixture = Mixture::new(2, 2);
    assert_eq!(mixture.chance(&choice(0, 1.0), &[0.5, 0.5]), 0.5);
    for _ in 0..500 {
        for plan in 0..2 {
            let known = [1.0 - plan as f64, plan as f64];
            mixture.learn(&choice(plan, 0.0), &known, false, 0.1);
        }
    }
    assert!(mixture.chance(&choice(0, 0.0), &[1.0, 0.0]) > 0.9);
    assert!(mixture.chance(&choice(0, 0.0), &[0.0, 1.0]) < 0.1);
    // Without a guess the plans cancel out.
    let mixed = mixture.chance(&choice(0, 0.0), &[0.5, 0.5]);
    assert!((mixed - 0.5).abs() < 0.05, "{mixed}");
    // An unlikely plan is left out, and the rest still sums to one.
    let sum: f64 = [0, 1]
        .map(|m| mixture.chance(&choice(m, 0.0), &[0.995, 0.005]))
        .iter()
        .sum();
    assert!((sum - 1.0).abs() < 1e-9);
}

#[test]
fn a_look_ahead_counts_only_when_asked_for() {
    let learned = |hints| {
        let mut mixture = Mixture::new(2, 1);
        for _ in 0..2_000 {
            mixture.learn(&choice(0, 1.0), &[1.0], hints, 0.1);
            mixture.learn(&choice(1, 0.0), &[1.0], hints, 0.1);
        }
        mixture.chance(&choice(0, 1.0), &[1.0])
    };
    assert!(learned(true) > 0.8, "{}", learned(true));
    assert!(learned(false) < 0.6, "{}", learned(false));
}
