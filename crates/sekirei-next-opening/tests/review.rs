//! The book review: verdicts, the candidate book and the joined results.

use std::collections::BTreeMap;

use sekirei_book::{BuildConfig, Builder, Outcome, load, save};
use sekirei_next_opening::book::{BookState, Decision};
use sekirei_next_opening::review::{
    Challenge, Finished, REVIEW_SCHEMA, Review, Tally, Verdict, join, prune,
};

const START: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b -";
const AFTER: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w -";

fn challenge(first: Option<i32>, deeper: Option<i32>, replies: Option<i32>) -> Challenge {
    Challenge {
        book_move: "7g7f".into(),
        alternative: Some("2g2f".into()),
        first,
        deeper,
        replies,
        ..Challenge::default()
    }
}

#[test]
fn a_move_is_refuted_only_when_every_check_agrees() {
    let verdict = |a, b, c| challenge(a, b, c).verdict(30);
    assert_eq!(verdict(Some(30), Some(31), Some(90)), Verdict::Refuted);
    assert_eq!(verdict(Some(29), None, None), Verdict::Kept);
    assert_eq!(verdict(Some(80), Some(10), None), Verdict::Overturned);
    assert_eq!(verdict(Some(80), Some(80), Some(-5)), Verdict::Overturned);
    assert_eq!(verdict(None, None, None), Verdict::Unsettled);
    assert_eq!(verdict(Some(80), None, None), Verdict::Unsettled);
    assert_eq!(verdict(Some(80), Some(80), None), Verdict::Unsettled);
    assert_eq!(Challenge::default().verdict(30), Verdict::Kept);

    let review = Review {
        schema: REVIEW_SCHEMA.into(),
        key: START.into(),
        moves_usi: String::new(),
        used: true,
        challenges: vec![
            challenge(Some(40), Some(40), Some(40)),
            challenge(Some(0), None, None),
        ],
    };
    assert_eq!(review.removed(30).collect::<Vec<_>>(), ["7g7f"]);
    assert_eq!(review.removed(41).count(), 0);
    let text = serde_json::to_string(&review).unwrap();
    assert_eq!(serde_json::from_str::<Review>(&text).unwrap(), review);
}

fn book() -> String {
    let mut builder = Builder::default();
    for (state, mv, times) in [(START, "7g7f", 9), (START, "2g2f", 7), (AFTER, "3c3d", 8)] {
        for i in 0..times {
            let outcome = [Outcome::Success, Outcome::Failure][i % 2];
            builder.add(&format!("{state} 1"), mv, outcome, None);
        }
    }
    let config = BuildConfig {
        min_count: 2,
        max_actions_per_state: 6,
        smoothing_alpha: 5.0,
    };
    let mut out = Vec::new();
    save(&builder.finish(&config), &config, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

fn removal(key: &str, moves: &[&str]) -> BTreeMap<String, Vec<String>> {
    let moves = moves.iter().map(|m| m.to_string()).collect();
    BTreeMap::from([(key.to_string(), moves)])
}

#[test]
fn the_candidate_differs_from_the_book_only_in_the_removed_moves() {
    let old = book();
    assert_eq!(prune(&old, &BTreeMap::new()), Ok((old.clone(), 0)));

    let (new, count) = prune(&old, &removal(START, &["7g7f"])).unwrap();
    assert_eq!(count, 1);
    let (before, after) = (load(old.as_bytes()).unwrap(), load(new.as_bytes()).unwrap());
    assert_eq!(after.header(), before.header());
    let kept = |a: &&sekirei_book::Action| a.action != "7g7f";
    let expected: Vec<_> = before.actions(START).iter().filter(kept).cloned().collect();
    assert_eq!(after.actions(START), expected);
    assert_eq!(expected.len(), 1);
    assert_eq!(after.actions(AFTER), before.actions(AFTER));

    let (new, count) = prune(&old, &removal(START, &["7g7f", "2g2f"])).unwrap();
    assert_eq!(count, 2);
    let after = load(new.as_bytes()).unwrap();
    assert!(after.actions(START).is_empty());
    assert_eq!(after.len(), 1);
}

#[test]
fn a_removal_the_book_does_not_have_is_an_error() {
    let old = book();
    assert!(prune(&old, &removal(START, &["9g9f"])).is_err());
    assert!(prune(&old, &removal("another position", &["7g7f"])).is_err());
    // Another side to move or other hands are another position.
    let other = START.replace(" b -", " w -");
    assert!(prune(&old, &removal(&other, &["7g7f"])).is_err());
    let broken = format!("{old}broken\n");
    assert!(prune(&broken, &BTreeMap::new()).is_err());
}

fn decision(game: &str, ply: u32, selected: Option<&str>) -> Decision {
    Decision {
        game_id: game.into(),
        ply,
        state_sha256: format!("s{ply}"),
        selected: selected.map(Into::into),
        state: BookState::Hit,
    }
}

fn game(name: &str, black: Option<i32>, moves: &str) -> Finished {
    Finished {
        game_id: name.into(),
        black,
        moves: moves.split_whitespace().map(Into::into).collect(),
    }
}

#[test]
fn results_are_joined_once_and_for_the_side_that_moved() {
    let decisions = [
        decision("a", 0, Some("7g7f")),
        decision("a", 1, Some("3c3d")),
        decision("a", 2, None),
        decision("b", 0, Some("7g7f")),
        decision("c", 0, Some("7g7f")),
        decision("f", 0, Some("7g7f")),
    ];
    let games = [
        game("a", Some(1), "7g7f 3c3d 2g2f"),
        game("b", Some(0), "2g2f 3c3d"),
        game("c", Some(0), "7g7f 8c8d"),
        game("a", Some(1), "7g7f 9c9d"),
        game("copy", Some(1), "7g7f 3c3d 2g2f"),
        game("d", None, "7g7f 5c5d"),
        game("e", Some(-1), "5g5f"),
    ];
    let joined = join(&decisions, &games);
    let tally = |won, drawn, lost| Tally { won, drawn, lost };
    let key = |state: &str, mv: &str| (state.to_string(), mv.to_string());
    let expected = BTreeMap::from([
        (key("s0", "7g7f"), tally(1, 1, 0)),
        (key("s1", "3c3d"), tally(0, 0, 1)),
    ]);
    assert_eq!(joined.plays, expected);
    assert_eq!(joined.not_followed, 1);
    assert_eq!(joined.repeated, ["a", "copy"]);
    assert_eq!(joined.unfinished, ["d"]);
    assert_eq!(joined.unmatched, ["e", "f"]);
}
