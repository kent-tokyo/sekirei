//! Classification, splitting and summary of the opening benchmark.

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

use sekirei_core::sfen::{board_to_sfen, parse_position_cmd_with_history};
use sekirei_next_opening::bench::{
    Answer, Line, MEASUREMENT_SCHEMA, Measurement, POSITION_SCHEMA, Phase, Position, Trust, check,
    read, report,
};
use sekirei_next_opening::split::{Candidate, Game, Rules, Split, choose, groups};
use sekirei_next_opening::strategy::{Opening, Style, opening, shape};
use sekirei_next_opening::trace::{Score, ScoreBound, ScoreKind};

const DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../bench/next-opening/fixture"
);

fn fixture_positions() -> Vec<Position> {
    let text = std::fs::read_to_string(format!("{DIR}/positions.jsonl")).unwrap();
    read(&text, POSITION_SCHEMA).unwrap()
}

/// Board, side and hands after each move of the fixture games.
fn fixture_keys() -> BTreeMap<String, Vec<String>> {
    let text = std::fs::read_to_string(format!("{DIR}/games.tsv")).unwrap();
    text.lines()
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            let moves: Vec<&str> = fields[3].split(' ').collect();
            let keys = (0..=moves.len())
                .map(|n| {
                    let body = format!("startpos moves {}", moves[..n].join(" "));
                    let (board, _) = parse_position_cmd_with_history(&body).unwrap();
                    let sfen = board_to_sfen(&board);
                    sfen.rsplit_once(' ').unwrap().0.to_string()
                })
                .collect();
            (fields[0].to_string(), keys)
        })
        .collect()
}

fn games(keys: &BTreeMap<String, Vec<String>>) -> Vec<Game> {
    keys.iter()
        .map(|(id, keys)| Game {
            id: id.clone(),
            class: "all".into(),
            keys: keys.clone(),
            candidates: (1..keys.len())
                .map(|ply| Candidate {
                    ply,
                    stratum: (ply / 5).to_string(),
                })
                .collect(),
        })
        .collect()
}

const RULES: Rules = Rules {
    count: 1000,
    common: 4,
    per_game: 3,
    spacing: 2,
    seed: 1,
};

#[test]
fn openings_are_named_only_with_evidence() {
    let keys = fixture_keys();
    let name = |id: &str| opening(keys[id].iter().map(String::as_str));
    assert_eq!(name("early-attack"), Opening::BothStatic);
    assert_eq!(name("opposed"), Opening::Opposed);
    assert_eq!(name("both-ranging"), Opening::BothRanging);
    assert_eq!(name("edge-pawns"), Opening::Unknown);
    let traded = shape(&keys["bishop-trade"][5]).unwrap();
    assert!(traded.bishops_traded && traded.in_hand == 2);
    assert!(!shape(&keys["quiet"][4]).unwrap().bishops_traded);
}

#[test]
fn unusual_rooks_stay_unknown() {
    let styles = |board: &str, hands: &str| shape(&format!("{board} b {hands}")).unwrap().styles;
    let unknown = [Style::Unknown; 2];
    // No rook at all, two rooks, a rook in the middle of the board.
    assert_eq!(styles("9/9/9/9/9/9/9/9/9", "R12P"), unknown);
    assert_eq!(styles("9/9/9/9/9/9/9/RR7/9", "-"), unknown);
    assert_eq!(styles("9/9/9/9/4R4/9/9/9/9", "-"), unknown);
    assert_eq!(shape("9/9/9/9/9/9/9/9/9 b 12P3l").unwrap().in_hand, 15);
    assert_eq!(shape("+R8/9/9/9/9/9/9/9/9 b -").unwrap().styles, unknown);
    for broken in [
        "",
        "9/9 b -",
        "9/9/9/9/9/9/9/9/8 b -",
        "9/9/9/9/9/9/9/9/9 b",
    ] {
        assert_eq!(shape(broken), None);
    }
}

#[test]
fn transpositions_link_games_but_hands_and_side_do_not() {
    let keys = fixture_keys();
    // Different orders, one position.
    assert_eq!(keys["order-a"][4], keys["order-b"][4]);
    assert_ne!(keys["order-a"][3], keys["order-b"][3]);

    let game = |id: &str, keys: &[&str]| Game {
        id: id.into(),
        class: "all".into(),
        keys: keys.iter().map(ToString::to_string).collect(),
        candidates: Vec::new(),
    };
    let set = [
        game("a", &["start", "x b -"]),
        game("b", &["start", "y w P", "x b -"]),
        game("other hand", &["start", "x b P"]),
        game("other side", &["start", "x w -"]),
    ];
    assert_eq!(groups(&set, 4), [0, 0, 2, 3]);
    // Without the limit the shared start ties everything together.
    assert_eq!(groups(&set, 5), [0, 0, 0, 0]);
}

#[test]
fn the_split_repeats_and_never_leaks() {
    // Copies of the fixture under other names must follow their originals.
    let mut set = games(&fixture_keys());
    let copies: Vec<Game> = set
        .iter()
        .map(|g| Game {
            id: format!("copy-{}", g.id),
            ..g.clone()
        })
        .collect();
    set.extend(copies);
    let rules = Rules { common: 6, ..RULES };
    let picks = choose(&set, rules);
    assert_eq!(picks, choose(&set, rules));
    assert_ne!(picks, choose(&set, Rules { seed: 2, ..rules }));

    let mut split_of: BTreeMap<usize, Split> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut plies: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let all = groups(&set, rules.common);
    for p in &picks {
        assert_eq!(p.group, all[p.game]);
        assert_eq!(*split_of.entry(p.group).or_insert(p.split), p.split);
        assert!(seen.insert(&set[p.game].keys[p.ply]), "a repeated position");
        plies.entry(p.game).or_default().push(p.ply);
    }
    for plies in plies.values() {
        assert!(plies.len() <= rules.per_game);
        assert!(plies.iter().enumerate().all(|(i, a)| {
            let mut others = plies[..i].iter();
            others.all(|b| a.abs_diff(*b) >= rules.spacing)
        }));
    }
    assert_eq!(choose(&set, Rules { count: 5, ..rules }).len(), 5);
}

#[test]
fn independent_games_reach_the_wanted_shares() {
    let set: Vec<Game> = (0..200usize)
        .map(|i| Game {
            id: format!("g{i}"),
            class: if i.is_multiple_of(4) { "rare" } else { "usual" }.into(),
            keys: vec!["start".into(), format!("p{i}")],
            candidates: vec![Candidate {
                ply: 1,
                stratum: "one".into(),
            }],
        })
        .collect();
    let picks = choose(&set, RULES);
    let count = |split, rare: bool| {
        let of = |p: &&_| {
            let p: &sekirei_next_opening::split::Pick = p;
            p.split == split && p.game.is_multiple_of(4) == rare
        };
        picks.iter().filter(of).count()
    };
    assert!(count(Split::Train, true).abs_diff(35) <= 1);
    assert!(count(Split::Train, false).abs_diff(105) <= 1);
    assert!(count(Split::Sealed, true).abs_diff(7) <= 1);
}

#[test]
fn the_fixture_is_clean_and_faults_are_found() {
    let positions = fixture_positions();
    assert_eq!(check(&positions), Vec::<String>::new());
    let keys = fixture_keys();
    for p in &positions {
        let game = p.game_id.strip_prefix("fixture-").unwrap();
        assert_eq!(p.key, keys[game][p.ply as usize]);
        assert_eq!(p.phase == Phase::InBook, p.exit_offset.is_none());
    }
    assert!(positions.iter().any(|p| p.phase == Phase::Rejoined));

    let fault = |change: &dyn Fn(&mut Position)| {
        let mut set = positions.clone();
        change(&mut set[0]);
        check(&set).join("\n")
    };
    let other = positions
        .iter()
        .find(|p| p.split != positions[0].split)
        .unwrap();
    assert!(fault(&|p| p.key = other.key.clone()).contains("already in the set"));
    assert!(fault(&|p| p.key = other.key.clone()).contains("position is also in another split"));
    assert!(fault(&|p| p.game_id = other.game_id.clone()).contains("game is also"));
    assert!(fault(&|p| p.group_id = other.group_id.clone()).contains("group is also"));
    assert!(fault(&|p| p.position_id = other.position_id.clone()).contains("repeated"));
    assert!(fault(&|p| p.ply += 1).contains("ply"));
    assert!(fault(&|p| p.key = "x".into()).contains("unreadable"));
}

fn cp(value: i32) -> Option<Score> {
    Some(Score {
        kind: ScoreKind::Cp,
        bound: ScoreBound::Exact,
        value,
    })
}

fn measurement(id: &str, chosen: &str, lines: &[(&str, Option<Score>)]) -> Measurement {
    let answer = |mv: &str| Answer {
        initial_order: ["a", "b", "c", "d", "e", "f"].map(String::from).to_vec(),
        bestmove: Some(mv.into()),
        depth: 5,
        nodes: 100,
        elapsed_us: 10,
    };
    Measurement {
        schema: MEASUREMENT_SCHEMA.into(),
        run_id: "r".into(),
        position_id: id.into(),
        static_order: vec!["b".into()],
        cold: answer(chosen),
        warm: answer(chosen),
        reference: answer("b"),
        lines: lines
            .iter()
            .map(|&(mv, score)| Line {
                mv: mv.into(),
                score,
            })
            .collect(),
        losses: BTreeMap::from([("c".into(), Some(60)), ("d".into(), None)]),
    }
}

#[test]
fn near_ties_and_unstable_references_are_told_apart() {
    let target = |lines: &[(&str, Option<Score>)]| {
        let m = measurement("p", "b", lines);
        let (trust, good) = m.target().unwrap();
        (
            trust,
            good.into_iter().map(String::from).collect::<Vec<_>>(),
        )
    };
    let clear = target(&[("b", cp(50)), ("c", cp(29))]);
    assert_eq!(clear, (Trust::Clear, vec!["b".into()]));
    let tie = target(&[("c", cp(50)), ("b", cp(30)), ("d", cp(29))]);
    assert_eq!(tie, (Trust::NearTie, vec!["b".into(), "c".into()]));
    let unstable = target(&[("c", cp(50)), ("b", cp(10))]);
    assert_eq!(unstable, (Trust::Unstable, vec!["b".into()]));
    // The second line may turn out better than the first.
    let swapped = target(&[("c", cp(0)), ("b", cp(80))]);
    assert_eq!(swapped, (Trust::Clear, vec!["b".into()]));
    assert_eq!(target(&[]).0, Trust::Unknown);
    assert_eq!(target(&[("b", None)]).0, Trust::Unknown);
    let mut none = measurement("p", "b", &[]);
    none.reference.bestmove = None;
    assert_eq!(none.target(), None);
}

#[test]
fn the_report_counts_ranks_losses_and_gaps() {
    let mut positions = fixture_positions();
    positions.truncate(6);
    let splits = [Split::Train, Split::Train, Split::Train, Split::Train];
    for (i, p) in positions.iter_mut().enumerate() {
        p.position_id = format!("p{i}");
        p.split = *splits.get(i).unwrap_or(&Split::Sealed);
        p.phase = Phase::Left;
        p.in_check = i == 0;
    }
    positions[2].phase = Phase::InBook;
    positions[2].book_move = Some("c".into());
    let lines = [("b", cp(50)), ("c", cp(10))];
    let measured = [
        measurement("p0", "b", &lines),
        measurement("p1", "c", &lines),
        measurement("p2", "d", &lines),
        measurement("p5", "b", &lines),
    ];
    let text = report(&positions, &measured, Split::Train);
    assert!(text.contains("測定済み 3、未測定 1"), "{text}");
    assert!(text.contains("明確 3、僅差（20 cp以内に複数） 0"));
    // One of three agrees; one loss is 60 cp and one is missing.
    let all = "| 全体（履歴を引き継ぐ） | 3 | 33.3% | 33.3% | 60 | 60 | 33.3% | 50.0% |";
    assert!(text.contains(all), "{text}");
    assert!(text.contains("| 定跡手の直接採用 | 1 | 0.0% | 0.0% | 60 | 60 | 100.0% | 0.0% |"));
    assert!(text.contains("| 王手 | 1 |"));
    assert!(text.contains("| c | b | 60 |") && !text.contains("| d | b |"));
    // The reference move is second in the engine's order, first in the other.
    assert!(text.contains("| 参照手 | 0.0%（0.0〜0.0） | 100.0%（100.0〜100.0） |"));
    assert!(text.contains("| B 静的policy | 参照手 | 100.0%（100.0〜100.0） |"));

    let sealed = report(&positions, &measured, Split::Sealed);
    assert!(sealed.contains("封印集合") && !sealed.contains("参照手"));
    assert!(report(&positions, &[], Split::Tune).contains("局面 0"));
}

#[test]
fn lines_with_other_schemas_are_rejected() {
    let line = serde_json::to_string(&fixture_positions()[0]).unwrap();
    let error = |text: &str| read::<Position>(text, POSITION_SCHEMA).unwrap_err();
    assert!(error(&line.replace("position-v1", "position-v9")).contains("unknown schema"));
    assert!(error(&format!("\n{}", line.replace("\"ply\"", "\"plies\""))).contains("line 2"));
    assert!(error("{").contains("line 1"));
}

#[test]
fn the_command_checks_and_reports() {
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_opening-bench"))
            .args(args)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        (out.status.code(), text)
    };
    let positions = format!("{DIR}/positions.jsonl");
    assert_eq!(run(&["check", &positions]).0, Some(0));
    let dir = std::env::temp_dir().join(format!("next-opening-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).display().to_string();
    let line = serde_json::to_string(&fixture_positions()[0]).unwrap();
    std::fs::write(path("twice"), format!("{line}\n{line}\n")).unwrap();
    std::fs::write(path("none"), "").unwrap();
    let twice = run(&["check", &path("twice")]).0;
    let (code, text) = run(&["report", &positions, &path("none")]);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(twice, Some(1));
    assert_eq!(code, Some(0));
    assert!(text.contains("## Train") && text.contains("## Sealed"));
    assert_eq!(run(&["check", "missing"]).0, Some(1));
    assert_eq!(run(&[]).0, Some(1));
}
