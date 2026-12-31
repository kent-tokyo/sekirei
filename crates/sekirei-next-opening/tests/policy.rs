//! Features, model file, ranking and training of the move policy.

use std::collections::BTreeMap;
use std::process::Command;

use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::sfen::{board_to_sfen, move_to_usi, parse_position_cmd_with_history};
use sekirei_next_opening::bench::{
    Answer, LESSON_SCHEMA, Lesson, Line, MEASUREMENT_SCHEMA, Measurement, Order, POSITION_SCHEMA,
    Position, compare_orders, read,
};
use sekirei_next_opening::features::{Board, Context, Mv, SIZE, group};
use sekirei_next_opening::model::Model;
use sekirei_next_opening::rank::{Unchanged, order, reorder};
use sekirei_next_opening::split::Split;
use sekirei_next_opening::trace::{Score, ScoreBound, ScoreKind};
use sekirei_next_opening::train::{Goal, Settings, sample, train};

const DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../bench/next-opening/fixture"
);
/// Promoted pieces, pieces in hand on both sides, a check to give.
const BUSY: &str =
    "l2gk2nl/1r1s2+P2/p1npppg1p/2p3p2/1p5P1/2P1P1P2/PPSP1P2P/1+bG4R1/LN2KGSNL b BS2p";

struct Case {
    sfen: String,
    last: Option<String>,
    ply: u32,
    moves: Vec<String>,
}

fn case(body: &str, last: Option<&str>, ply: u32) -> Case {
    let (mut board, _) = parse_position_cmd_with_history(body).unwrap();
    let mut moves: Vec<String> = generate_legal_moves(&mut board)
        .into_iter()
        .map(move_to_usi)
        .collect();
    moves.sort();
    Case {
        sfen: board_to_sfen(&board),
        last: last.map(str::to_string),
        ply,
        moves,
    }
}

fn cases() -> Vec<Case> {
    let text = std::fs::read_to_string(format!("{DIR}/positions.jsonl")).unwrap();
    let positions: Vec<Position> = read(&text, POSITION_SCHEMA).unwrap();
    let mut cases: Vec<Case> = positions
        .iter()
        .map(|p| {
            let body = format!("startpos moves {}", p.moves_usi);
            case(&body, p.moves_usi.split(' ').next_back(), p.ply)
        })
        .collect();
    cases.push(case(&format!("sfen {BUSY} 1"), None, 60));
    cases
}

fn features(case: &Case, groups: u8) -> Vec<Vec<u32>> {
    let board = Board::new(&case.sfen, case.last.as_deref(), case.ply).unwrap();
    let context = Context::new(&board, groups);
    case.moves
        .iter()
        .enumerate()
        .map(|(place, usi)| {
            let mut out = Vec::new();
            context.extract(board.parse(usi).unwrap(), place, &mut out);
            out
        })
        .collect()
}

/// The same position with the colours swapped and the board turned.
fn twin(case: &Case) -> Case {
    let swap = |text: &str| -> String {
        let flip = |c: char| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c.to_ascii_uppercase()
            }
        };
        text.chars().map(flip).collect()
    };
    let turn = |usi: &str| -> String {
        let turned = |c: char| match c {
            '1'..='9' => char::from(b'1' + b'9' - c as u8),
            'a'..='i' => char::from(b'a' + b'i' - c as u8),
            other => other,
        };
        usi.chars().map(turned).collect()
    };
    let fields: Vec<&str> = case.sfen.split(' ').collect();
    // Reverse the squares, keeping each `+` in front of its piece.
    let mut squares: Vec<String> = Vec::new();
    for c in fields[0].chars() {
        match squares.last_mut() {
            Some(last) if last == "+" => last.push(c),
            _ => squares.push(c.to_string()),
        }
    }
    squares.reverse();
    let side = if fields[1] == "b" { "w" } else { "b" };
    Case {
        sfen: format!("{} {side} {}", swap(&squares.concat()), swap(fields[2])),
        last: case.last.as_deref().map(turn),
        ply: case.ply,
        moves: case.moves.iter().map(|m| turn(m)).collect(),
    }
}

#[test]
fn both_colours_have_the_same_features() {
    for case in cases() {
        let own = features(&case, group::ALL);
        assert_eq!(own, features(&twin(&case), group::ALL));
        assert_eq!(own, features(&twin(&twin(&case)), group::ALL));
        for row in &own {
            assert!(row.iter().all(|&f| (f as usize) < SIZE));
            let mut unique = row.clone();
            unique.dedup();
            assert_eq!(unique.len(), row.len());
        }
    }
}

#[test]
fn groups_add_up_and_depend_only_on_what_they_name() {
    for mut case in cases() {
        let all: usize = features(&case, group::ALL).iter().map(Vec::len).sum();
        let sum: usize = (0..7)
            .map(|bit| {
                features(&case, 1 << bit)
                    .iter()
                    .map(Vec::len)
                    .sum::<usize>()
            })
            .sum();
        assert_eq!(all, sum);
        assert!(features(&case, 0).iter().all(Vec::is_empty));
        let quiet = group::ALL & !(group::REPLY | group::PLAN);
        let before = features(&case, quiet);
        case.last = None;
        case.ply = 0;
        assert_eq!(before, features(&case, quiet));
        assert!(features(&case, group::REPLY).iter().all(Vec::is_empty));
    }
}

#[test]
fn moves_that_differ_have_different_features() {
    let busy = case(&format!("sfen {BUSY} 1"), None, 60);
    let rows = features(&busy, group::MOVE | group::TACTICS);
    let mut unique = rows.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), rows.len());
}

#[test]
fn unreadable_input_is_refused() {
    let start = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL";
    let board = Board::new(&format!("{start} b - 1"), None, 0).unwrap();
    assert!(board.parse("7g7f").is_some() && board.parse("8h2b+").is_some());
    // An empty square, an enemy piece, a gold that promotes, wrong text.
    for bad in [
        "5e5d", "3c3d", "4i4h+", "7g7f*", "7g", "", "K*5e", "P*5ex", "0g7f",
    ] {
        assert_eq!(board.parse(bad), None, "{bad}");
    }
    let bad = [
        "".to_string(),
        start.to_string(),
        format!("{start} x -"),
        format!("{start}/9 b -"),
        "9/9/9/9/9/9/9/9 b -".into(),
        "9/9/9/9/9/9/9/9/8 b -".into(),
        "9/9/9/9/9/9/9/9/55 b -".into(),
        "9/9/9/9/9/9/9/9/8X b -".into(),
        "9/9/9/9/9/9/9/9/8+G b -".into(),
        "9/9/9/9/9/9/9/9/9 b K".into(),
        "9/9/9/9/9/9/9/9/9 b 999P".into(),
    ];
    for sfen in bad {
        assert_eq!(Board::new(&sfen, None, 0), None, "{sfen}");
    }
    assert_eq!(Board::new(&format!("{start} b -"), Some("7"), 0), None);
}

#[test]
fn ranking_only_permutes_and_falls_back_to_the_given_order() {
    let random = |hidden| {
        let mut model = Model::new(group::ALL, hidden, 3);
        for (i, w) in model.linear.iter_mut().enumerate() {
            *w = ((i * 7919) % 101) as f32 / 101.0;
        }
        model
    };
    for model in [random(0), random(4)] {
        for case in cases() {
            let mut moves = case.moves.clone();
            let last = case.last.as_deref();
            reorder(&model, &case.sfen, last, case.ply, &mut moves).unwrap();
            assert_ne!(moves, case.moves);
            moves.sort();
            assert_eq!(moves, case.moves);
        }
    }
    let start = &cases()[0];
    let run = |model: &Model, moves: &[&str]| {
        let mut moves: Vec<String> = moves.iter().map(ToString::to_string).collect();
        let result = reorder(model, &start.sfen, None, 0, &mut moves);
        (result, moves)
    };
    let two: Vec<&str> = start.moves.iter().take(2).map(String::as_str).collect();
    let same = |moves: &[&str]| moves.iter().map(ToString::to_string).collect::<Vec<_>>();
    // Equal scores keep their order.
    let flat = Model::new(group::ALL, 0, 1);
    assert_eq!(run(&flat, &two), (Ok(()), same(&two)));
    for few in [&two[..0], &two[..1]] {
        assert_eq!(run(&flat, few), (Err(Unchanged::NothingToOrder), same(few)));
    }
    let broken = [two[0], "5e5e"];
    assert_eq!(
        run(&flat, &broken),
        (Err(Unchanged::Unreadable), same(&broken))
    );
    for value in [f32::NAN, f32::INFINITY] {
        let mut model = flat.clone();
        model.linear.fill(value);
        assert_eq!(run(&model, &two), (Err(Unchanged::NotFinite), same(&two)));
    }
}

#[test]
fn a_model_file_is_read_back_or_refused() {
    let mut model = Model::new(group::MOVE | group::KINGS, 2, 5);
    model.linear[3] = 1.5;
    let bytes = model.to_bytes();
    assert_eq!(Model::from_bytes(&bytes).unwrap(), model);
    let sealed = |mut body: Vec<u8>| {
        body.truncate(body.len() - 8);
        let sum = body.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        body.extend(sum.to_le_bytes());
        body
    };
    let changed = |at: usize, byte: u8| {
        let mut bytes = bytes.clone();
        bytes[at] = byte;
        bytes
    };
    let error = |bytes: &[u8]| Model::from_bytes(bytes).unwrap_err();
    assert_eq!(error(&bytes[..5]), "too short");
    assert_eq!(error(&sealed(bytes[..20].to_vec())), "too short");
    assert_eq!(error(&changed(7, b'9')), "not this kind of model");
    assert_eq!(error(&changed(100, 1)), "damaged");
    assert_eq!(
        error(&sealed(changed(8, bytes[8] ^ 1))),
        "made for other features"
    );
    assert_eq!(error(&sealed(changed(16, 3))), "wrong size");
    let mut odd = bytes.clone();
    odd.insert(40, 0);
    assert_eq!(error(&sealed(odd)), "wrong size");
    let mut nan = model.clone();
    nan.out[1] = f32::NAN;
    assert_eq!(error(&nan.to_bytes()), "a weight is not finite");
}

fn cp(value: i32) -> Option<Score> {
    Some(Score {
        kind: ScoreKind::Cp,
        bound: ScoreBound::Exact,
        value,
    })
}

/// Lessons that prefer the alphabetically last moves of each fixture position.
fn lessons() -> Vec<Lesson> {
    cases()
        .into_iter()
        .enumerate()
        .map(|(i, case)| Lesson {
            schema: LESSON_SCHEMA.into(),
            position_id: format!("l{i}"),
            key: case.sfen.rsplit_once(' ').unwrap().0.into(),
            last_move: case.last,
            ply: case.ply,
            lines: case
                .moves
                .iter()
                .rev()
                .take(3)
                .enumerate()
                .map(|(i, mv)| Line {
                    mv: mv.clone(),
                    score: cp(100 - 40 * i as i32),
                })
                .collect(),
            order: case.moves,
        })
        .collect()
}

#[test]
fn training_learns_the_wanted_moves_and_repeats() {
    let settings = Settings {
        epochs: 30,
        rate: 0.1,
        decay: 1e-6,
        seed: 1,
    };
    for (hidden, goal) in [(0, Goal::Best), (0, Goal::Soft(40.0)), (4, Goal::Best)] {
        let samples: Vec<_> = lessons()
            .iter()
            .map(|lesson| sample(lesson, group::ALL, goal).unwrap())
            .collect();
        let fit = || {
            let mut model = Model::new(group::ALL, hidden, 1);
            let mut losses = Vec::new();
            train(&mut model, &samples, &settings, |_, epoch, loss| {
                losses.push(loss);
                epoch < 20
            });
            (model, losses)
        };
        let (model, losses) = fit();
        assert_eq!(losses.len(), 20);
        assert!(losses[19] < losses[0] / 1.5, "{losses:?}");
        assert_eq!((model.clone(), losses), fit());
        for lesson in lessons() {
            let board = Board::new(&lesson.key, lesson.last_move.as_deref(), lesson.ply).unwrap();
            let moves: Vec<Mv> = lesson
                .order
                .iter()
                .map(|m| board.parse(m).unwrap())
                .collect();
            let first = order(&model, &board, &moves).unwrap()[0];
            assert_eq!(lesson.order[first], lesson.lines[0].mv);
        }
    }
}

#[test]
fn lessons_without_a_usable_target_are_skipped() {
    let good = &lessons()[0];
    let usable = |change: &dyn Fn(&mut Lesson)| {
        let mut lesson = good.clone();
        change(&mut lesson);
        sample(&lesson, group::MOVE, Goal::Best).is_some()
    };
    assert!(usable(&|_| {}));
    assert!(!usable(&|l| l.key = "x".into()));
    assert!(!usable(&|l| l.order[0] = "5e5e".into()));
    assert!(!usable(&|l| l.order.truncate(1)));
    assert!(!usable(&|l| l.lines.clear()));
    assert!(!usable(&|l| l
        .lines
        .iter_mut()
        .for_each(|line| line.score = None)));
    assert!(!usable(&|l| l
        .lines
        .iter_mut()
        .for_each(|line| line.mv = "9a9a".into())));
}

fn measurement(id: &str, order: &[&str], best: &str) -> Measurement {
    let answer = |mv: &str| Answer {
        initial_order: order.iter().map(ToString::to_string).collect(),
        bestmove: Some(mv.into()),
        depth: 1,
        nodes: 1,
        elapsed_us: 1,
    };
    Measurement {
        schema: MEASUREMENT_SCHEMA.into(),
        run_id: "r".into(),
        position_id: id.into(),
        static_order: order.iter().rev().map(ToString::to_string).collect(),
        cold: answer(best),
        warm: answer(best),
        reference: answer(best),
        lines: vec![Line {
            mv: best.into(),
            score: cp(10),
        }],
        losses: BTreeMap::new(),
    }
}

/// Fixture positions in the two open splits, with every legal move in order
/// and the last one as the reference.
fn benchmark() -> (Vec<Position>, Vec<Measurement>) {
    let text = std::fs::read_to_string(format!("{DIR}/positions.jsonl")).unwrap();
    let mut positions: Vec<Position> = read(&text, POSITION_SCHEMA).unwrap();
    let measured = positions
        .iter_mut()
        .zip(cases())
        .enumerate()
        .map(|(i, (p, case))| {
            p.split = if i % 2 == 0 {
                Split::Train
            } else {
                Split::Tune
            };
            let order: Vec<&str> = case.moves.iter().map(String::as_str).collect();
            measurement(&p.position_id, &order, order[order.len() - 1])
        })
        .collect();
    (positions, measured)
}

#[test]
fn orders_are_compared_with_the_first_one() {
    let (positions, measured) = benchmark();
    let orders = [
        Order {
            name: "given",
            of: &|_, m| m.warm.initial_order.clone(),
        },
        Order {
            name: "reversed",
            of: &|_, m| m.static_order.clone(),
        },
    ];
    let text = compare_orders(&positions, &measured, Split::Tune, &orders);
    assert!(text.contains("| given | 0.0% | 0.0% | 0.0% |"), "{text}");
    let gain = "| reversed | 100.0% | 100.0% | 100.0% | 1 | 100.0% | +100.0（+100.0〜+100.0） |";
    assert!(text.contains(gain), "{text}");
    assert!(text.contains("| 相居飛車 |"));
    let sealed = compare_orders(&positions, &measured, Split::Sealed, &orders);
    assert!(sealed.contains("0局面"));
}

#[test]
fn the_command_trains_reports_and_times() {
    let dir = std::env::temp_dir().join(format!("next-opening-policy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).display().to_string();
    fn lines<T: serde::Serialize>(rows: &[T]) -> String {
        let line = |row| serde_json::to_string(row).unwrap() + "\n";
        rows.iter().map(line).collect()
    }
    let (positions, measured) = benchmark();
    std::fs::write(path("lessons"), lines(&lessons())).unwrap();
    std::fs::write(path("positions"), lines(&positions)).unwrap();
    std::fs::write(path("measured"), lines(&measured)).unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_opening-policy"))
            .args(args)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        (out.status.success(), text)
    };
    let [l, p, m, model] = ["lessons", "positions", "measured", "model"].map(path);
    let (ok, text) = run(&["train", &l, &p, &m, &model, "--epochs", "8", "--soft", "0"]);
    assert!(ok && text.contains("kept pass"), "{text}");
    let named = format!("C={model}");
    let (ok, text) = run(&["report", &p, &m, "tune", &named]);
    assert!(ok && text.contains("| C | "), "{text}");
    let (ok, text) = run(&["time", &p, &m, &model]);
    assert!(ok && text.contains("ranking: p50"), "{text}");
    for bad in [
        vec![],
        vec!["train", &l, &p, &m, &model, "--epochs"],
        vec!["report", &p, &m, "sealed", &named],
        vec!["report", &p, &m, "tune", "C"],
        vec!["report", &p, &m, "tune", "C=missing"],
        vec!["time", &p, &m, &p],
        vec!["time", &m, &m, &model],
    ] {
        assert!(!run(&bad).0, "{bad:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
