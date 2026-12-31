//! Plans: named by what changed, guessed only from what is known.

use sekirei_next_opening::features::{Board, CLASSES, STAND};
use sekirei_next_opening::plan::{
    CLUES, Change, Groups, SIZE, Seen, Softmax, State, Stop, StrategySpec, agreement, change,
    clues, explained, handmade,
};

const START: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 13";
/// The king went to 7h by way of 6h, and the pawn on 2g went up twice.
const LATER: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/7P1/9/PPPPPPP1P/1BK4R1/LNSG1GSNL b - 21";

fn board(sfen: &str) -> Board {
    Board::new(sfen, None, 12).unwrap()
}

fn number(name: &str) -> usize {
    STAND.iter().position(|s| *s == name).unwrap()
}

/// Two kinds of changes with a little noise.
fn changes() -> Vec<Change> {
    let mut changes = Vec::new();
    for i in 0..60 {
        let mut change = [0.0; SIZE];
        change[usize::from(i % 2 == 0)] = 3.0;
        change[2] = f64::from(i % 5) * 0.1;
        changes.push(change);
    }
    changes
}

#[test]
fn a_change_is_the_same_for_both_colours_and_any_order() {
    let found = change(&board(START), &board(LATER));
    assert_eq!(found[number("king file")], 2.0);
    assert_eq!(found[number("king rank")], 1.0);
    assert_eq!(found[number("pawn steps, right")], 2.0);
    assert_eq!(found[number("pawns in hand")], 0.0);
    let white = |sfen: &str| {
        let mut fields = sfen.split(' ');
        let turned: String = fields.next().unwrap().chars().rev().collect();
        let swap = |c: char| match c {
            c if c.is_ascii_uppercase() => c.to_ascii_lowercase(),
            c => c.to_ascii_uppercase(),
        };
        board(&format!(
            "{} w - 13",
            turned.chars().map(swap).collect::<String>()
        ))
    };
    assert_eq!(change(&white(START), &white(LATER)), found);
    // A promoted rook, an edge pawn and pieces in hand.
    let stand = board("4k4/9/9/P8/9/9/9/+R8/4K4 b BG2P 1").stand();
    assert_eq!(stand[number("rook file")], 8.0);
    assert_eq!(stand[number("pawn steps, edges")], 3.0);
    assert_eq!(stand[number("bishops in hand")], 1.0);
    assert_eq!(stand[number("other pieces in hand")], 1.0);
    assert_eq!(stand[number("pawns in hand")], 2.0);
}

#[test]
fn what_may_be_known_does_not_depend_on_the_future() {
    let (start, later) = (board(START), board(LATER));
    let past = change(&start, &later);
    let clue = clues(&later, Some(&past), 20);
    assert_eq!(clue, clues(&later, Some(&past), 20));
    assert_eq!(clue.len(), 40 + SIZE + 1);
    assert!(clue.iter().all(|&c| (c as usize) < CLUES));
    assert_eq!(clues(&later, None, 200).len(), 41);
    assert!(start.parse("7g7f").unwrap().class() < CLASSES);
}

#[test]
fn similar_changes_share_a_group_whatever_the_seed() {
    let changes = changes();
    let groups = Groups::fit(&changes, 2, 1);
    let ids: Vec<usize> = changes.iter().map(|c| groups.of(c)).collect();
    assert!(
        ids.chunks(2)
            .all(|pair| pair[0] == ids[0] && pair[1] == ids[1])
    );
    assert_ne!(ids[0], ids[1]);
    let other = Groups::fit(&changes, 2, 9);
    let again: Vec<usize> = changes.iter().map(|c| other.of(c)).collect();
    assert!((agreement(&ids, &again) - 1.0).abs() < 1e-9);
    assert!(groups.oddness(&changes[0]) < groups.oddness(&[9.0; SIZE]));
    assert_eq!(groups.spread()[5], 1.0);
    assert_eq!(Groups::fit(&changes[..1], 4, 1).goals(), [changes[0]]);

    let turned: Vec<usize> = ids.iter().map(|id| 1 - id).collect();
    assert_eq!(agreement(&ids, &turned), 1.0);
    let halves: Vec<usize> = (0..60).map(|i| i / 30).collect();
    assert!(agreement(&ids, &halves).abs() < 0.05);
    assert_eq!(agreement(&[0, 0], &[0, 0]), 1.0);
    assert!((explained(&ids, &turned) - 1.0).abs() < 1e-9);
    assert!(explained(&halves, &ids).abs() < 1e-9);
    assert_eq!(explained(&ids, &[0; 60]), 0.0);
}

#[test]
fn a_guess_learns_which_clue_matters() {
    let mut guess = Softmax::new(3, 4);
    assert!((guess.chances(&[0, 3])[1] - 1.0 / 3.0).abs() < 1e-9);
    for _ in 0..50 {
        guess.learn(&[0, 3], 0, 0.2);
        guess.learn(&[1, 3], 1, 0.2);
    }
    assert!(guess.chances(&[0, 3])[0] > 0.8);
    assert!(guess.chances(&[1, 3])[1] > 0.8);
}

#[test]
fn a_plan_ends_when_it_is_done_or_no_longer_fits() {
    let groups = Groups::fit(&changes(), 2, 1);
    let mut goal = [0.0; SIZE];
    goal[0] = 3.0;
    let plan = |id, chance| StrategySpec {
        id,
        chance,
        goal,
        plies: 8,
        loss: 200,
    };
    let plans = [plan(0, 0.5), plan(1, 0.5), plan(7, 0.0)];
    assert_eq!(StrategySpec::choose(&plans, &[0.3, 0.7]).unwrap().id, 1);
    assert_eq!(StrategySpec::choose(&plans[..2], &[0.4, 0.3]), None);
    assert_eq!(StrategySpec::choose(&[], &[1.0]), None);

    let at = |done: f64, plies, check, gain| {
        let mut change = [0.0; SIZE];
        change[0] = 3.0 * done;
        plans[0].follow(
            &Seen {
                change,
                plies,
                check,
                gain,
            },
            &groups,
        )
    };
    assert!(matches!(at(0.5, 4, false, 0), State::Going(p) if (p - 0.5).abs() < 1e-9));
    assert_eq!(at(0.9, 4, false, 0), State::Reached);
    assert_eq!(at(0.9, 4, true, 0), State::Stopped(Stop::Check));
    assert_eq!(at(0.5, 4, false, -200), State::Stopped(Stop::Loss));
    assert_eq!(at(-0.5, 4, false, 0), State::Stopped(Stop::Away));
    assert_eq!(at(0.5, 8, false, 0), State::Stopped(Stop::Late));
}

#[test]
fn plans_written_by_hand_start_where_they_fit() {
    let plans = handmade();
    let now = board(START);
    let names: Vec<&str> = plans
        .iter()
        .filter(|p| p.fits(&now))
        .map(|p| p.name)
        .collect();
    // The bishop has no open diagonal yet.
    assert!(names.contains(&"castle left") && names.contains(&"ranging rook"));
    assert!(!names.contains(&"castle right") && !names.contains(&"bishop exchange"));

    let toward = |name: &str, now: &Board, usi: &[&str]| {
        let moves: Vec<_> = usi.iter().map(|m| now.parse(m).unwrap()).collect();
        let plan = plans.iter().find(|p| p.name == name).unwrap();
        plan.moves(now, &moves)
    };
    assert_eq!(toward("rook pawn", &now, &["7g7f", "2g2f", "5i6h"]), [1]);
    assert_eq!(toward("castle left", &now, &["7g7f", "2g2f", "5i6h"]), [2]);
    assert_eq!(toward("ranging rook", &now, &["2h6h", "2h1h"]), [0]);
    let open = board("lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 3");
    assert_eq!(toward("bishop exchange", &open, &["8h2b+", "2g2f"]), [0]);
}

#[test]
fn a_move_changes_the_hand_too() {
    let hand = |sfen: &str, usi: &str, name: &str| {
        let now = board(sfen);
        now.stand_after(now.parse(usi).unwrap())[number(name)]
    };
    let place = "4k4/9/+p1+b1+r4/P1B1R4/9/9/9/9/4K4 b G2P 1";
    assert_eq!(hand(place, "P*5h", "pawns in hand"), 1.0);
    assert_eq!(hand(place, "9d9c", "pawns in hand"), 3.0);
    assert_eq!(hand(place, "G*5h", "other pieces in hand"), 0.0);
    assert_eq!(
        hand(
            "4k4/9/2+b6/2R6/9/9/9/9/4K4 b - 1",
            "7d7c",
            "bishops in hand"
        ),
        1.0
    );
    assert_eq!(
        hand(
            "4k4/9/2+r6/2R6/9/9/9/9/4K4 b - 1",
            "7d7c",
            "bishops in hand"
        ),
        0.0
    );
    assert_eq!(
        hand(
            "4k4/9/2g6/2R6/9/9/9/9/4K4 b - 1",
            "7d7c",
            "other pieces in hand"
        ),
        1.0
    );
}
