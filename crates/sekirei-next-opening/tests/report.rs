//! Reading traces, comparing searches and the report.

use std::process::Command;

use sekirei_next_opening::book::BookState;
use sekirei_next_opening::metrics::{Comparison, Miss, Stability, compare, quantile, report};
use sekirei_next_opening::trace::{
    Case, Iteration, Position, Record, Replay, Role, SCHEMA, Score, ScoreBound, ScoreKind, Search,
    Side, StopReason, Trace, read,
};

fn position(id: &str, offset: u32) -> Position {
    Position {
        schema: SCHEMA.into(),
        run_id: "r".into(),
        game_id: "g1".into(),
        position_id: id.into(),
        start_sfen: "startpos".into(),
        moves_usi: "7g7f".into(),
        ply: 1,
        side: Side::White,
        history_known: true,
        book_state: BookState::Unseen,
        exit_offset: offset,
    }
}

fn cp(value: i32) -> Option<Score> {
    Some(Score {
        kind: ScoreKind::Cp,
        bound: ScoreBound::Exact,
        value,
    })
}

/// A search whose iterations 1, 2, ... completed with `heads`, then was cut
/// in the next iteration with `cut` as its best move so far.
fn search(role: Role, heads: &[&str], cut: Option<&str>, interrupted: &[&str]) -> Search {
    let mut iterations: Vec<Iteration> = heads
        .iter()
        .enumerate()
        .map(|(i, mv)| Iteration {
            depth: i as u32 + 1,
            completed: true,
            bestmove: Some(mv.to_string()),
            score: cp(i as i32),
            nodes: 100 * (i as u64 + 1),
            elapsed_us: 1,
        })
        .collect();
    iterations.push(Iteration {
        depth: heads.len() as u32 + 1,
        completed: false,
        bestmove: cut.map(str::to_string),
        score: None,
        nodes: 10_000,
        elapsed_us: 2,
    });
    Search {
        schema: SCHEMA.into(),
        run_id: "r".into(),
        position_id: "p".into(),
        role,
        node_limit: 10_000,
        root_move: None,
        initial_order: ["a", "b", "c", "d"].map(str::to_string).to_vec(),
        iterations,
        interrupted_moves: interrupted.iter().map(|m| m.to_string()).collect(),
        bestmove: cut.or(heads.last().copied()).map(str::to_string),
        score: cp(heads.len() as i32 - 1).filter(|_| !heads.is_empty()),
        depth: heads.len() as u32,
        nodes: 10_000,
        elapsed_us: 2,
        stop_reason: StopReason::NodeLimit,
    }
}

fn forced(role: Role, mv: &str, depth: u32, score: Option<Score>) -> Search {
    Search {
        root_move: Some(mv.into()),
        initial_order: Vec::new(),
        iterations: vec![Iteration {
            depth,
            completed: true,
            bestmove: Some(mv.into()),
            score,
            nodes: 5,
            elapsed_us: 1,
        }],
        interrupted_moves: Vec::new(),
        bestmove: Some(mv.into()),
        score,
        depth,
        stop_reason: StopReason::MaxDepth,
        ..search(role, &[], None, &[])
    }
}

fn case(searches: Vec<Search>) -> Case {
    Case {
        position: position("p", 0),
        searches,
    }
}

fn compared(short: Search, reference: Search) -> Comparison {
    compare(&case(vec![short, reference])).unwrap()
}

#[test]
fn agreement_and_the_initial_rank_are_counted() {
    let result = compared(
        search(Role::Short, &["a", "b"], None, &[]),
        search(Role::Reference, &["a", "b", "b"], None, &[]),
    );
    assert_eq!(result.miss, None);
    assert_eq!(result.initial_rank, Some(2));
    assert_eq!(result.stability, None);
}

#[test]
fn each_way_to_miss_the_reference_move_is_told_apart() {
    let short = |cut, interrupted: &[&str]| search(Role::Short, &["a", "b"], cut, interrupted);
    let long = |heads: &[&str]| search(Role::Reference, heads, None, &[]);
    let miss = |a, b| compared(a, b).miss.unwrap();

    assert_eq!(
        miss(short(None, &["b"]), long(&["a", "b", "c"])),
        Miss::CutBeforeReached
    );
    assert_eq!(
        miss(short(None, &["b", "c"]), long(&["a", "b", "c"])),
        Miss::CutWhileResolving
    );
    assert_eq!(
        miss(short(None, &[]), long(&["a", "b", "b", "c"])),
        Miss::RejectedThenReversed
    );
    assert_eq!(
        miss(short(Some("a"), &["a"]), long(&["a", "b", "b"])),
        Miss::SwitchedInCutIteration
    );
    assert_eq!(
        miss(short(None, &[]), long(&["a", "b", "z"])),
        Miss::NotOrdered
    );
    // Led early, lost the lead and regained it: only the last lead counts.
    assert_eq!(
        miss(
            search(Role::Short, &["c", "b"], None, &[]),
            long(&["c", "b", "b", "c"])
        ),
        Miss::RejectedThenReversed
    );
}

#[test]
fn records_that_do_not_settle_the_cause_are_unknown() {
    let short = search(Role::Short, &["a", "b"], None, &[]);
    // The long search is not a continuation of the short one.
    let other = search(Role::Reference, &["b", "a", "c"], None, &[]);
    assert_eq!(compared(short.clone(), other).miss, Some(Miss::Unknown));
    // No move order was recorded.
    let mut bare = short.clone();
    bare.initial_order.clear();
    let mut long = search(Role::Reference, &["a", "b", "c"], None, &[]);
    long.initial_order.clear();
    let result = compared(bare, long.clone());
    assert_eq!(
        (result.miss, result.initial_rank),
        (Some(Miss::Unknown), None)
    );
    // The returned move never led an iteration.
    long.initial_order = short.initial_order.clone();
    long.bestmove = Some("d".into());
    assert_eq!(compared(short, long).miss, Some(Miss::Unknown));
}

#[test]
fn searches_without_a_completed_iteration_are_not_compared() {
    let long = search(Role::Reference, &["a"], None, &[]);
    assert!(compare(&case(vec![long.clone()])).is_none());
    assert!(compare(&case(vec![search(Role::Short, &["a"], None, &[])])).is_none());
    let cut = search(Role::Short, &[], Some("a"), &[]);
    assert!(compare(&case(vec![cut, long])).is_none());
}

fn with_forced(
    role: Role,
    reference: (u32, Option<Score>),
    short: (u32, Option<Score>),
) -> Comparison {
    compare(&case(vec![
        search(Role::Short, &["a"], None, &[]),
        search(Role::Reference, &["a", "b"], None, &[]),
        forced(role, "b", reference.0, reference.1),
        forced(role, "a", short.0, short.1),
    ]))
    .unwrap()
}

#[test]
fn a_loss_is_a_signed_cp_difference_at_one_depth() {
    assert_eq!(
        with_forced(Role::Loss, (9, cp(-20)), (9, cp(-150))).loss,
        Some(130)
    );
    assert_eq!(
        with_forced(Role::Loss, (9, cp(-150)), (9, cp(-20))).loss,
        Some(-130)
    );
    let same = with_forced(Role::SameDepth, (1, cp(5)), (1, cp(7)));
    assert_eq!((same.same_depth, same.loss), (Some(-2), None));
    // Different depths, bounds and missing scores are no measurement.
    assert_eq!(with_forced(Role::Loss, (9, cp(10)), (8, cp(0))).loss, None);
    assert_eq!(with_forced(Role::Loss, (9, None), (9, cp(0))).loss, None);
    let mut lower = cp(10);
    lower.as_mut().unwrap().bound = ScoreBound::Lower;
    assert_eq!(with_forced(Role::Loss, (9, lower), (9, cp(0))).loss, None);
}

#[test]
fn scores_belong_to_the_side_to_move_whichever_side_it_is() {
    let loss = |side| {
        let mut case = case(vec![
            search(Role::Short, &["a"], None, &[]),
            search(Role::Reference, &["a", "b"], None, &[]),
            forced(Role::Loss, "b", 9, cp(-20)),
            forced(Role::Loss, "a", 9, cp(-150)),
        ]);
        case.position.side = side;
        compare(&case).unwrap().loss
    };
    assert_eq!(
        (loss(Side::Black), loss(Side::White)),
        (Some(130), Some(130))
    );
}

#[test]
fn mates_are_kept_apart_from_cp() {
    let mate = Some(Score {
        kind: ScoreKind::Mate,
        bound: ScoreBound::Exact,
        value: 5,
    });
    let result = with_forced(Role::Loss, (3, mate), (9, cp(0)));
    assert_eq!((result.loss, result.loss_is_mate), (None, true));
}

#[test]
fn the_confirming_search_classifies_the_reference() {
    for (best, expected) in [
        ("b", Stability::Holds),
        ("a", Stability::Reverted),
        ("c", Stability::Moved),
    ] {
        let result = compare(&case(vec![
            search(Role::Short, &["a"], None, &[]),
            search(Role::Reference, &["a", "b"], None, &[]),
            search(Role::Confirm, &["a", "b", best], None, &[]),
        ]));
        assert_eq!(result.unwrap().stability, Some(expected));
    }
}

#[test]
fn quantiles_use_the_nearest_rank() {
    let values: Vec<i32> = (1..=10).collect();
    assert_eq!(quantile(&values, 0.5), Some(5));
    assert_eq!(quantile(&values, 0.9), Some(9));
    assert_eq!(quantile(&values, 0.0), Some(1));
    assert_eq!(quantile::<i32>(&[], 0.5), None);
}

fn lines(records: &[Record]) -> String {
    records
        .iter()
        .map(|r| serde_json::to_string(r).unwrap() + "\n")
        .collect()
}

fn sample() -> Vec<Record> {
    let replay = |id: &str, states: &[BookState]| {
        Record::Replay(Replay {
            schema: SCHEMA.into(),
            run_id: "r".into(),
            game_id: id.into(),
            states: states.to_vec(),
        })
    };
    let named = |mut s: Search, id: &str| {
        s.position_id = id.into();
        Record::Search(s)
    };
    use BookState::{Hit, LowConfidence, Unseen};
    vec![
        replay("g1", &[Hit, Unseen, Hit]),
        replay("g2", &[LowConfidence]),
        replay("g3", &[Hit]),
        Record::Position(position("p", 0)),
        named(search(Role::Short, &["a"], None, &[]), "p"),
        named(search(Role::Reference, &["a", "a", "b"], None, &[]), "p"),
        named(search(Role::Confirm, &["a", "a", "b", "b"], None, &[]), "p"),
        named(forced(Role::Loss, "b", 4, cp(60)), "p"),
        named(forced(Role::Loss, "a", 4, cp(-40)), "p"),
        named(forced(Role::SameDepth, "b", 1, cp(3)), "p"),
        named(forced(Role::SameDepth, "a", 1, cp(8)), "p"),
        Record::Position(position("q", 8)),
        named(search(Role::Short, &["a"], None, &[]), "q"),
        named(search(Role::Reference, &["a", "a"], None, &[]), "q"),
        // Never searched, so it counts as missing.
        Record::Position(position("s", 8)),
    ]
}

#[test]
fn a_trace_survives_writing_and_reading_and_fills_the_tables() {
    let trace = read(&(lines(&sample()) + "\n")).unwrap();
    assert_eq!((trace.replays.len(), trace.cases.len()), (3, 3));
    assert_eq!(trace.cases[0].searches.len(), 7);
    let text = report(&trace, 3);
    for expected in [
        "棋譜 3、初手から未登録 1、途中離脱 1、離脱なし 1、再合流 1",
        "| 全体 | 3 | 2 | 1（50.0%） | 50.0% | 100.0% | 100.0% | 1 |",
        "| 離脱+8 | 2 | 1 | 1（100.0%） |",
        "| 完了した反復で読んだ後に逆転 | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 1 |",
        "不一致 1、測定できた 1、詰みで除外 0、欠測 0",
        "一致率の95%区間（棋譜単位の再標本化）: 50.0〜50.0%",
        "## 明確な見落としの例\n\n- `p`（Unseen）: 短い探索 a、参照 b（初期2位）、損失 100、同じ深さ -5、完了した反復で読んだ後に逆転、長い探索では参照手のまま",
        "中央値 100、p90 100、最大 100、0以下 0",
        "`position startpos moves 7g7f`",
    ] {
        assert!(text.contains(expected), "missing {expected} in\n{text}");
    }
}

#[test]
fn an_empty_trace_reports_no_result_instead_of_zero_percent() {
    let trace = read("").unwrap();
    assert_eq!(trace, Trace::default());
    let text = report(&trace, 3);
    assert!(text.contains("| 全体 | 0 | 0 | 0（—） | — | — | — | — |"));
}

#[test]
fn broken_lines_are_reported_with_their_number() {
    let good = lines(&sample());
    let reason = |text: &str| read(text).unwrap_err();
    let error = reason(&(good.clone() + "{\"record\":"));
    assert_eq!(error.line, 16);
    assert!(error.to_string().starts_with("line 16: "));
    assert!(
        reason(&good.replace("trace-v1", "trace-v9"))
            .reason
            .contains("v9")
    );
    assert!(
        reason(&(good.clone() + &lines(&sample()[3..4])))
            .reason
            .contains("repeated position")
    );
    assert!(
        reason(&(good + &lines(&sample()[4..5])))
            .reason
            .contains("repeated search")
    );
    assert!(reason(&lines(&sample()[4..5])).reason.contains("unknown p"));
}

#[test]
fn contradictory_searches_are_rejected() {
    let broken = |change: &dyn Fn(&mut Search)| {
        let mut bad = search(Role::Short, &["a", "b"], None, &[]);
        change(&mut bad);
        read(&lines(&[
            Record::Position(position("p", 0)),
            Record::Search(bad),
        ]))
        .unwrap_err()
        .reason
    };
    assert!(broken(&|s| s.root_move = Some("a".into())).contains("root_move"));
    assert!(broken(&|s| s.iterations[1].depth = 1).contains("deepen"));
    assert!(broken(&|s| s.iterations[0].completed = false).contains("incomplete"));
    assert!(broken(&|s| s.depth = 5).contains("last completed"));
}

#[test]
fn the_command_prints_tables_and_fails_on_bad_input() {
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_opening-report"))
            .args(args)
            .output()
            .unwrap()
    };
    let path = std::env::temp_dir().join(format!("next-opening-{}.jsonl", std::process::id()));
    std::fs::write(&path, lines(&sample())).unwrap();
    let good = run(&[path.to_str().unwrap()]);
    std::fs::write(&path, "{").unwrap();
    let bad = run(&[path.to_str().unwrap()]);
    std::fs::remove_file(&path).unwrap();
    assert!(good.status.success());
    assert!(String::from_utf8_lossy(&good.stdout).contains("## 見落としの原因"));
    assert_eq!(bad.status.code(), Some(1));
    assert_eq!(run(&[path.to_str().unwrap()]).status.code(), Some(1));
    assert_eq!(run(&[]).status.code(), Some(2));
}
