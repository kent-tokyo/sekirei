//! Book states from the engine's decision log, and paths through the book.

use sekirei_next_opening::book::{BookPath, BookState, parse_decision};

const LOG: &str = include_str!("fixtures/decisions.jsonl");

fn states(history_known: bool) -> Vec<BookState> {
    LOG.lines()
        .map(|line| parse_decision(line, history_known).unwrap().state)
        .collect()
}

#[test]
fn every_reason_of_the_log_has_its_own_state() {
    use BookState::*;
    assert_eq!(
        states(true),
        [
            Hit,
            Unseen,
            LowConfidence,
            Illegal,
            PerpetualCheck,
            Mixed,
            Off,
            NoFile,
            LoadFailure,
            PastMaxPly,
            TerminalRepetition,
            Unknown,
            Unknown,
            Unknown,
        ]
    );
    let first = parse_decision(LOG.lines().next().unwrap(), true).unwrap();
    assert_eq!((first.ply, first.selected.as_deref()), (0, Some("7g7f")));
    assert_eq!(first.game_id, "phase0-g000001");
    assert_eq!(first.state_sha256, "a0");
}

#[test]
fn states_that_need_the_history_stay_unknown_without_it() {
    for (known, unknown) in states(true).into_iter().zip(states(false)) {
        let needs_history = matches!(
            known,
            BookState::Hit
                | BookState::PerpetualCheck
                | BookState::Mixed
                | BookState::TerminalRepetition
        );
        let expected = if needs_history {
            BookState::Unknown
        } else {
            known
        };
        assert_eq!(unknown, expected);
    }
}

#[test]
fn a_foreign_or_broken_log_line_is_an_error() {
    assert!(parse_decision("{", true).is_err());
    let other = LOG
        .lines()
        .next()
        .unwrap()
        .replace("decision-v1", "decision-v9");
    assert!(parse_decision(&other, true).unwrap_err().contains("v9"));
}

#[test]
fn paths_tell_leaving_from_never_entering_and_find_the_way_back() {
    use BookState::{Hit, Unseen};
    let left = BookPath::new(&[Hit, Hit, Unseen, Unseen, Hit, Unseen]);
    assert_eq!((left.exit, left.rejoined), (Some(2), Some(4)));
    assert!(!left.never_in_book());
    assert!(BookPath::new(&[Unseen, Hit]).never_in_book());
    let inside = BookPath::new(&[Hit, Hit]);
    assert_eq!((inside.exit, inside.rejoined), (None, None));
    assert_eq!(BookPath::new(&[]).exit, None);
}
