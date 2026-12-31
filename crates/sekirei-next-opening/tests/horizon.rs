//! The predictions of later values.

use std::path::PathBuf;
use std::process::Command;

use sekirei_next_opening::features::{Board, PLACES};
use sekirei_next_opening::horizon::{
    Base, Exchange, Gain, Placed, Predict, ROW_SCHEMA, Row, Settings, Simple, calibration, check,
    coverage, errors, exchange, half_width, join, kind, mean, splits,
};
use sekirei_next_opening::strategy::Opening;

const START: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL";
/// Both rooks on their fifth files.
const RANGING: &str = "lnsgkgsnl/4r2b1/ppppppppp/9/9/9/PPPPPPPPP/1B2R4/LNSGKGSNL";

fn row(game: usize, ply: u32) -> Row {
    // The gold on 4i is what decides the games, and nothing else tells.
    let good = game.is_multiple_of(2);
    let board = match (good, game.is_multiple_of(5)) {
        (true, true) => RANGING.replace("LNSGKGSNL", "LNSGK1SNL"),
        (true, false) => START.replace("LNSGKGSNL", "LNSGK1SNL"),
        (false, true) => RANGING.into(),
        (false, false) => START.into(),
    };
    let score = (game % 7) as i32 * 20;
    let value = score + if good { 400 } else { -400 };
    Row {
        schema: ROW_SCHEMA.into(),
        game: format!("g{game}"),
        ply,
        // A hand of its own keeps the games apart.
        sfen: format!("{board} b {}P{}p {}", game % 16 + 2, game / 16 + 2, ply + 1),
        mv: "7g7f".into(),
        still: score,
        short: score,
        later: [
            Some(value),
            Some(value),
            (!game.is_multiple_of(3)).then_some(value),
        ],
        outcome: if good { 1 } else { -1 },
        plies_left: 50,
    }
}

fn rows() -> Vec<Row> {
    (0..300)
        .flat_map(|game| [row(game, 12), row(game, 24)])
        .collect()
}

#[test]
fn places_are_seen_from_the_side_to_move() {
    let places = |sfen: &str| {
        let mut places = Vec::new();
        Board::new(sfen, None, 12).unwrap().placement(&mut places);
        places.sort_unstable();
        assert!(places.iter().all(|&p| (p as usize) < PLACES));
        places
    };
    let black = places("lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b 2Pp 13");
    let white = places("lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w P2p 13");
    assert_eq!(black.len(), 43);
    assert_eq!(black, white);
}

#[test]
fn broken_rows_are_named() {
    assert!(check(&rows()).is_empty());
    let good = row(1, 12);
    let mut late = row(2, 12);
    late.plies_left = 15;
    let broken = [
        Row {
            schema: "old".into(),
            ..row(3, 12)
        },
        good.clone(),
        good,
        Row {
            outcome: 2,
            ..row(4, 12)
        },
        late,
        Row {
            sfen: "x".into(),
            ..row(5, 12)
        },
    ];
    let problems = check(&broken);
    let expected = ["schema", "twice", "outcome", "after the end", "unreadable"];
    assert_eq!(problems.len(), expected.len());
    for (problem, part) in problems.iter().zip(expected) {
        assert!(problem.contains(part), "{problem}");
    }
}

#[test]
fn a_game_and_its_positions_stay_in_one_split() {
    let mut rows = rows();
    // Two games meet in one position, whatever its move number.
    rows[1].sfen = rows[2].sfen.replace(" 13", " 25");
    let splits = splits(&rows, 1);
    assert!(splits.chunks(2).all(|pair| pair[0] == pair[1]));
    assert_eq!(splits[0], splits[2]);
}

#[test]
fn pieces_correct_the_present_scores_only_where_they_tell_more() {
    let rows = rows();
    let (train, test): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|r| r.ply == 12);
    let base = Simple::fit(Base::Search, &train);
    for hidden in [0, 8] {
        let settings = Settings {
            hidden,
            epochs: 6,
            rate: 0.05,
            decay: 1e-4,
            seed: 1,
        };
        let mut last = None;
        Placed::train(&base, &train, &settings, |_, m| last = Some(m.clone()));
        let model = last.unwrap();
        for output in 0..4 {
            let gain = Gain::of(&base, &model, &test, output).unwrap();
            assert!(gain.passes(), "{hidden} {output} {gain:?}");
        }
        assert_eq!(errors(&model, &test, 2).len(), 200);
        let half = half_width(&model, &train, 1, 0.8).unwrap();
        assert!(coverage(&model, &train, 1, half) >= 0.79);
        let steps = calibration(&model, &test);
        assert_eq!(steps.iter().map(|s| s.2).sum::<usize>(), test.len());
        let used: Vec<_> = steps.iter().filter(|s| s.2 > 0).collect();
        assert!(used[0].1 < 0.1 && used[used.len() - 1].1 > 0.9, "{steps:?}");
    }
    let same = Gain::of(&base, &base, &test, 1).unwrap();
    assert!(!same.passes());
    assert_eq!(mean(&[]), 0.0);
    let ply = Simple::fit(Base::Mean, &train);
    assert!((ply.predict(train[0])[3] - 0.5).abs() < 1e-6);
    assert_eq!(kind(&row(5, 12)), Opening::BothRanging);
}

#[test]
fn predictions_of_other_weights_or_histories_do_not_join() {
    let rows = rows();
    let all: Vec<&Row> = rows.iter().collect();
    let model = Simple::fit(Base::Static, &all);
    let made = exchange(&model, &rows[0], "r6", &[1.0, 2.0, 3.0, 0.4]);
    assert_eq!(made.len(), 4);
    assert_eq!((made[0].horizon, made[3].horizon), (Some(10), None));
    assert_eq!((made[1].valid, made[2].valid), (true, false));
    assert_eq!(
        (made[0].root_side.as_str(), made[3].value_kind.as_str()),
        ("b", "points")
    );
    let line = serde_json::to_string(&made[0]).unwrap();
    assert_eq!(serde_json::from_str::<Exchange>(&line).unwrap(), made[0]);

    assert_eq!(join(&made, &["g0+12"], "r6").unwrap().len(), 4);
    assert!(
        join(&made, &["g0+12"], "r7")
            .unwrap_err()
            .contains("4 predictions")
    );
    assert!(
        join(&made, &["g0+12", "g1+12"], "r6")
            .unwrap_err()
            .contains("1 histories")
    );
}

#[test]
fn the_report_runs_from_the_shell() {
    let run = |args: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_opening-horizon"));
        let output = command.args(args).output().unwrap();
        let text = String::from_utf8(output.stdout).unwrap();
        (
            output.status.success(),
            text + &String::from_utf8(output.stderr).unwrap(),
        )
    };
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let write = |name: &str, rows: &[Row]| {
        let lines: Vec<_> = rows
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect();
        std::fs::write(path(name), lines.join("\n")).unwrap();
        path(name)
    };
    let good = write("horizon-rows.jsonl", &rows());
    let twice = write("horizon-twice.jsonl", &[row(1, 12), row(1, 12)]);
    let out = path("horizon-out.jsonl");

    let (ok, text) = run(&["tune", &good, "--epochs", "2"]);
    assert!(ok && text.contains("| 16 0.02 0.1 "), "{text}");
    assert!(run(&["tune", &good]).0);
    let (ok, text) = run(&["test", &good, "0", "0.02", "0.001", "6", "r6", &out]);
    assert!(ok && text.contains("test passed: true"), "{text}");
    assert!(
        std::fs::read_to_string(&out)
            .unwrap()
            .contains("position_id")
    );
    for (args, part) in [
        (vec![], "usage"),
        (vec!["tune", &twice], "twice"),
        (vec!["tune", "/nowhere"], "/nowhere"),
        (vec!["tune", &good, "--epochs", "x"], "no number"),
        (
            vec!["test", &good, "0", "0.02", "0.001", "1", "r6", "/nowhere/x"],
            "/nowhere",
        ),
    ] {
        let (ok, text) = run(&args);
        assert!(!ok && text.contains(part), "{text}");
    }
}
