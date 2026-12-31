//! Every candidate stays in the ledger with the reason it was rejected.

use sekirei_next_opening::ledger::{
    Candidate, Check, Kind, Known, Played, Status, check, limit, tally,
};

fn known() -> Known {
    let mut known = Known::new("v1");
    assert!(known.is_empty());
    known.add("start", Some("7g7f"));
    known.add("end", None);
    known
}

fn candidate(mv: &str, gap: Option<i32>) -> Candidate {
    let mut candidate = Candidate::new(&known(), "start", "", mv);
    candidate.check(Check {
        stage: "screen".into(),
        evaluator: "r8".into(),
        nodes: 40_000,
        against: Some("2g2f".into()),
        gap,
    });
    candidate
}

fn games(seed: u64, points: f64, other: f64) -> Played {
    Played {
        stage: "games".into(),
        evaluator: "r6".into(),
        seed,
        games: 64,
        points,
        other,
    }
}

#[test]
fn only_what_no_game_played_is_new() {
    let known = known();
    assert_eq!(known.len(), 2);
    assert!(known.has_move("start", "7g7f") && !known.has_move("start", "2g2f"));
    assert!(!known.has_move("end", "7g7f"));
    assert!(known.has_position("end") && !known.has_position("middle"));
    let one = Candidate::new(&known, "start", "", "2g2f");
    assert_eq!(
        one.candidate_id,
        Candidate::new(&known, "start", "x", "2g2f").candidate_id
    );
    assert_ne!(
        one.candidate_id,
        Candidate::new(&known, "end", "", "2g2f").candidate_id
    );
}

#[test]
fn the_first_failure_is_the_reason() {
    assert!(candidate("1g1f", Some(0)).open());
    assert!(!candidate("1g1f", None).open());
    let mut found = candidate("1g1f", Some(-1));
    assert_eq!(found.status, Status::Rejected("screen".into()));
    found.play(games(1, 10.0, 20.0));
    assert_eq!(found.status, Status::Rejected("screen".into()));
    assert_eq!(found.played.len(), 1);

    let mut found = candidate("1g1f", Some(5));
    found.play(games(1, 32.0, 32.0));
    assert!(found.open());
    found.play(games(2, 31.5, 32.0));
    assert_eq!(found.status, Status::Rejected("games".into()));
}

#[test]
fn the_budget_keeps_the_largest_gaps() {
    let mut all = [Some(5), Some(50), Some(-5), Some(20)];
    let mut all: Vec<Candidate> = all
        .iter_mut()
        .enumerate()
        .map(|(i, gap)| candidate(&format!("{}g{}f", i + 1, i + 1), *gap))
        .collect();
    all[1].kind = Kind::KnownPlan;
    limit(&mut all, 2, "budget");
    let open: Vec<bool> = all.iter().map(Candidate::open).collect();
    assert_eq!(open, [false, true, false, true]);
    let counts = tally(&all);
    assert_eq!(counts[&(Kind::Unsorted, "budget".to_string())], 1);
    assert_eq!(counts[&(Kind::KnownPlan, "open".to_string())], 1);
    assert_eq!(counts.values().sum::<usize>(), 4);
}

#[test]
fn a_ledger_line_reads_back_and_contradictions_are_named() {
    let mut one = candidate("1g1f", Some(5));
    let line = serde_json::to_string(&one).unwrap();
    assert_eq!(serde_json::from_str::<Candidate>(&line).unwrap(), one);
    assert!(check(&[one.clone()]).is_empty());
    one.play(games(1, 1.0, 0.0));
    one.play(games(1, 1.0, 0.0));
    let mut other = one.clone();
    other.schema = "old".into();
    let problems = check(&[one, other]).join("\n");
    for part in ["another schema", "twice", "a seed played twice"] {
        assert!(problems.contains(part), "{problems}");
    }
}
