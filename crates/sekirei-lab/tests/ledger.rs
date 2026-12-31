//! The ledger from the command line, on small synthetic records.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use sekirei_lab::cli::{Env, run};
use sekirei_lab::run::{Judgement, State, hex_sha256, read};
use sekirei_lab::store::{Saved, Store};
use serde_json::{Value, json};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "sekirei-lab-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn pair(index: u64, a: u64, draws: u64) -> String {
    let b = 2 - a - draws;
    let points = 2 * a + draws;
    let outcome = ["loss", "loss", "draw", "win", "win"][points as usize];
    json!({"pair": index, "position_index": index, "outcome": outcome,
           "engine1_wins": a, "draws": draws, "engine2_wins": b})
    .to_string()
        + "\n"
}

/// A run directory whose summary agrees with `wins` won and `losses` lost pairs.
fn write_run(dir: &Path, verdict: &str, wins: u64, losses: u64, with_sprt: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let mut pairs = String::new();
    for i in 0..wins + losses {
        pairs += &pair(i, if i < wins { 2 } else { 0 }, 0);
    }
    let counts = sekirei_stats::Wdl {
        wins,
        draws: 0,
        losses,
    };
    let games = sekirei_stats::Wdl {
        wins: 2 * wins,
        draws: 0,
        losses: 2 * losses,
    };
    let pair_elo = sekirei_stats::estimate(counts);
    let game_elo = sekirei_stats::estimate(games);
    let number = |x: f64| {
        if x.is_finite() {
            json!((x * 100.0).round() / 100.0)
        } else {
            Value::Null
        }
    };
    let sprt = if with_sprt {
        let test = sekirei_stats::Sprt {
            elo0: 0.0,
            elo1: 10.0,
            alpha: 0.05,
            beta: 0.05,
        };
        let llr = test.judge(counts).unwrap().llr;
        json!({"elo0": 0.0, "elo1": 10.0, "alpha": 0.05, "beta": 0.05,
               "llr": (llr * 1e4).round() / 1e4})
    } else {
        Value::Null
    };
    let summary = json!({
        "schema": "sekirei.parallel-sprt.v1",
        "verdict": verdict,
        "started_at": "2027-01-01T00:00:00+00:00",
        "updated_at": "2027-01-01T01:00:00+00:00",
        "resumed_at": ["2027-01-01T00:30:00+00:00"],
        "conditions": {"options1": ["EvalFile=sha256:aa"], "tag": verdict.len()},
        "pairs_limit": wins + losses,
        "pair_counts": {"win": wins, "draw": 0, "loss": losses},
        "game_counts": {"engine1_wins": 2 * wins, "draws": 0, "engine2_wins": 2 * losses},
        "pair_elo": number(pair_elo.elo), "pair_elo_ci95": number(pair_elo.margin),
        "game_elo": number(game_elo.elo), "game_elo_ci95": number(game_elo.margin),
        "sprt": sprt,
    });
    std::fs::write(dir.join("summary.json"), summary.to_string()).unwrap();
    std::fs::write(dir.join("pairs.jsonl"), pairs).unwrap();
}

fn env(scratch: &Scratch) -> Env {
    Env {
        root: None,
        settings: Some(scratch.path("config/root")),
        cwd: scratch.0.clone(),
        heavy_lock: scratch.path("heavy.lock"),
        processes: Some("/bin/zsh -c ps\nvim run_parallel_sprt.md\n".into()),
        free_kib: Some(100 * 1024 * 1024),
    }
}

fn call(env: &Env, words: &[&str]) -> (u8, String) {
    let args: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
    let mut out = Vec::new();
    let code = run(&args, env, &mut out);
    (code, String::from_utf8(out).unwrap())
}

fn snapshot(dir: &Path) -> Vec<String> {
    ["summary.json", "pairs.jsonl"]
        .iter()
        .map(|f| hex_sha256(&std::fs::read(dir.join(f)).unwrap()))
        .collect()
}

fn id_of(output: &str) -> String {
    output.split_whitespace().nth(1).unwrap().to_owned()
}

#[test]
fn import_list_show_and_report_leave_the_records_alone() {
    let scratch = Scratch::new();
    let env = env(&scratch);
    write_run(&scratch.path("h1"), "H1_accepted", 400, 0, true);
    write_run(&scratch.path("gauge"), "complete", 3, 2, false);
    let before = snapshot(&scratch.path("h1"));
    assert_eq!(call(&env, &["--root", "ledger", "init"]).0, 0);
    let (code, added) = call(&env, &["import-match", "h1", "--topic", "search"]);
    assert_eq!(code, 0, "{added}");
    assert!(added.starts_with("added "), "{added}");
    assert!(added.contains("judgement H1"), "{added}");
    let id = id_of(&added);
    assert!(
        call(&env, &["import-match", "h1"])
            .1
            .starts_with("unchanged ")
    );
    let (_, gauge) = call(&env, &["import-match", "gauge"]);
    assert!(gauge.contains("judgement diagnostic"), "{gauge}");
    assert_eq!(snapshot(&scratch.path("h1")), before);

    let (_, all) = call(&env, &["list"]);
    assert_eq!(all.lines().count(), 3, "{all}");
    let (_, filtered) = call(&env, &["list", "--topic", "search", "--state", "completed"]);
    assert_eq!(filtered.lines().count(), 2, "{filtered}");
    let (_, listed) = call(&env, &["list", "--json"]);
    assert_eq!(
        serde_json::from_str::<Value>(&listed)
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        2
    );

    let (_, shown) = call(&env, &["show", &id]);
    assert!(shown.contains("判定: H1"), "{shown}");
    assert!(shown.contains("全勝または全敗"), "{shown}");
    assert!(!shown.contains("暫定値"), "{shown}");
    let (_, raw) = call(&env, &["show", &id, "--json"]);
    assert_eq!(
        serde_json::from_str::<Value>(&raw).unwrap()["id"],
        id.as_str()
    );
    let (code, path) = call(&env, &["report", &id]);
    assert_eq!(code, 0, "{path}");
    assert!(Path::new(path.trim()).is_file());
    let store = Store::open(&scratch.path("ledger")).unwrap();
    assert_eq!(store.events(&id).unwrap().len(), 1);
}

#[test]
fn verdicts_follow_the_records() {
    let scratch = Scratch::new();
    let case = |name: &str, verdict: &str, wins, losses| {
        let dir = scratch.path(name);
        write_run(&dir, verdict, wins, losses, true);
        read(&dir, "t", &scratch.0).unwrap()
    };
    assert_eq!(case("h0", "H0_accepted", 0, 400).judgement, Judgement::H0);
    assert_eq!(
        case("cap", "pairs_limit_reached", 2, 2).judgement,
        Judgement::Cap
    );
    // Claimed H1 on records that do not reach the bound.
    let false_h1 = case("false", "H1_accepted", 2, 2);
    assert_eq!(false_h1.judgement, Judgement::Invalid);
    assert!(false_h1.notes.iter().any(|n| n.contains("不一致")));
    for (verdict, state) in [
        ("running", State::Running),
        ("interrupted", State::Interrupted),
        ("aborted_errors", State::Failed),
    ] {
        let run = case(verdict, verdict, 2, 2);
        assert_eq!((run.state, run.judgement), (state, Judgement::Pending));
        assert!(sekirei_lab::report::markdown(&run).contains("暫定値"));
    }
}

#[test]
fn damaged_and_unknown_records() {
    let scratch = Scratch::new();
    let dir = scratch.path("run");
    write_run(&dir, "running", 1, 1, true);
    let pairs = std::fs::read_to_string(dir.join("pairs.jsonl")).unwrap();
    std::fs::write(dir.join("pairs.jsonl"), format!("{pairs}{{\"pair\":")).unwrap();
    let run = read(&dir, "t", &scratch.0).unwrap();
    assert_eq!(run.pairs, 2);
    assert!(run.notes[0].contains("書きかけ"));

    // Damage in the middle is not a cut-off line.
    std::fs::write(dir.join("pairs.jsonl"), format!("nonsense\n{pairs}")).unwrap();
    let run = read(&dir, "t", &scratch.0).unwrap();
    assert_eq!(run.judgement, Judgement::Invalid);
    assert_eq!(run.elo, None);

    // The runner writes Infinity when nothing has finished.
    write_run(&dir, "interrupted", 0, 0, false);
    let summary = std::fs::read_to_string(dir.join("summary.json")).unwrap();
    let extra = "{\"game_elo_ci95\": Infinity, \"a\": -Infinity, \"b\": NaN, ";
    let summary = summary.replacen('{', extra, 1);
    std::fs::write(dir.join("summary.json"), summary).unwrap();
    assert_eq!(
        read(&dir, "t", &scratch.0).unwrap().state,
        State::Interrupted
    );

    // No pairs yet.
    write_run(&dir, "running", 0, 0, false);
    std::fs::remove_file(dir.join("pairs.jsonl")).unwrap();
    let run = read(&dir, "t", &scratch.0).unwrap();
    assert_eq!((run.pairs, run.elo), (0, None));

    // A finished run at the cap that did not play that many pairs.
    write_run(&dir, "pairs_limit_reached", 2, 2, true);
    let mut summary: Value =
        serde_json::from_slice(&std::fs::read(dir.join("summary.json")).unwrap()).unwrap();
    summary["pairs_limit"] = json!(100);
    std::fs::write(dir.join("summary.json"), summary.to_string()).unwrap();
    assert_eq!(
        read(&dir, "t", &scratch.0).unwrap().judgement,
        Judgement::Invalid
    );

    for (contents, message) in [
        ("{", "not valid JSON"),
        (r#"{"schema":"v9"}"#, "unknown schema"),
        (
            r#"{"schema":"sekirei.parallel-sprt.v1","verdict":"odd"}"#,
            "unknown verdict",
        ),
    ] {
        std::fs::write(dir.join("summary.json"), contents).unwrap();
        let error = read(&dir, "t", &scratch.0).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    std::fs::remove_file(dir.join("summary.json")).unwrap();
    assert!(read(&dir, "t", &scratch.0).is_err());
    std::fs::write(
        dir.join("summary.json"),
        r#"{"schema":"sekirei.parallel-sprt.v1","verdict":"running"}"#,
    )
    .unwrap();
    std::fs::remove_file(dir.join("pairs.jsonl")).ok();
    std::fs::create_dir(dir.join("pairs.jsonl")).unwrap();
    assert!(read(&dir, "t", &scratch.0).is_err());
}

#[test]
fn artifacts_are_compared_with_the_recorded_hashes() {
    let scratch = Scratch::new();
    let dir = scratch.path("run");
    write_run(&dir, "running", 1, 1, false);
    std::fs::write(scratch.path("engine"), b"binary").unwrap();
    std::fs::write(scratch.path("weights"), b"new weights").unwrap();
    let mut summary: Value =
        serde_json::from_slice(&std::fs::read(dir.join("summary.json")).unwrap()).unwrap();
    summary["engine1"] = json!({"path": "engine", "sha256": hex_sha256(b"binary"),
                                "options": ["EvalFile=weights"]});
    summary["conditions"]["options1"] = json!([format!("EvalFile=sha256:{}", hex_sha256(b"old"))]);
    summary["positions"] = json!({"path": "gone", "sha256": "00"});
    std::fs::write(dir.join("summary.json"), summary.to_string()).unwrap();
    let run = read(&dir, "t", &scratch.0).unwrap();
    let status: Vec<_> = run
        .artifacts
        .iter()
        .map(|a| (a.role.as_str(), a.status.as_str()))
        .collect();
    assert_eq!(
        status,
        [
            ("engine1", "matches"),
            ("weights1", "changed"),
            ("positions", "missing")
        ]
    );
    let report = sekirei_lab::report::markdown(&run);
    for word in ["一致", "変更あり", "見つからない"] {
        assert!(report.contains(word), "{report}");
    }
}

#[test]
fn an_unfinished_run_updates_and_a_finished_one_does_not() {
    let scratch = Scratch::new();
    let env = env(&scratch);
    let dir = scratch.path("run");
    write_run(&dir, "running", 1, 1, true);
    call(&env, &["--root", "ledger", "init"]);
    let (_, added) = call(&env, &["import-match", "run"]);
    let id = id_of(&added);
    let more = std::fs::read_to_string(dir.join("pairs.jsonl")).unwrap() + &pair(2, 1, 1);
    std::fs::write(dir.join("pairs.jsonl"), more).unwrap();
    assert!(
        call(&env, &["import-match", "run"])
            .1
            .starts_with("updated ")
    );
    let store = Store::open(&scratch.path("ledger")).unwrap();
    assert_eq!(store.events(&id).unwrap()[1].seq, 2);

    write_run(&scratch.path("done"), "H0_accepted", 0, 400, true);
    call(&env, &["import-match", "done"]);
    let pairs =
        std::fs::read_to_string(scratch.path("done/pairs.jsonl")).unwrap() + &pair(400, 2, 0);
    std::fs::write(scratch.path("done/pairs.jsonl"), pairs).unwrap();
    let (code, refused) = call(&env, &["import-match", "done"]);
    assert_eq!(code, 1, "{refused}");
    assert!(refused.contains("refused"), "{refused}");
    // The invalid records of a new run are kept, and said so by the exit code.
    write_run(&scratch.path("bad"), "H1_accepted", 1, 1, true);
    assert_eq!(call(&env, &["import-match", "bad"]).0, 1);
}

#[test]
fn the_ledger_protects_itself() {
    let scratch = Scratch::new();
    let dir = scratch.path("run");
    write_run(&dir, "running", 1, 1, true);
    let run = read(&dir, "t", &scratch.0).unwrap();
    let store = Store::init(&scratch.path("ledger")).unwrap();
    assert_eq!(store.save(&run).unwrap(), Saved::Added);
    for id in ["../x", "0123", "0123456789abcdeg"] {
        assert!(store.load(id).is_err());
        assert!(store.events(id).is_err());
    }
    let run_dir = store.run_dir(&run.id).unwrap();

    // Another writer holds the lock.
    let lock = std::fs::File::open(scratch.path("ledger/lock")).unwrap();
    lock.try_lock().unwrap();
    assert!(
        store
            .save(&run)
            .unwrap_err()
            .to_string()
            .contains("another")
    );
    assert!(store.rewrite(&run.id).is_err());
    drop(lock);

    // A damaged history is reported, not appended to.
    let events = run_dir.join("events.jsonl");
    let good = std::fs::read_to_string(&events).unwrap();
    for damaged in [format!("{good}{{"), format!("{good}nonsense\n")] {
        std::fs::write(&events, &damaged).unwrap();
        let mut newer = run.clone();
        newer.pairs_sha256 = "other".into();
        assert!(
            store
                .save(&newer)
                .unwrap_err()
                .to_string()
                .contains("damaged")
        );
        assert_eq!(std::fs::read_to_string(&events).unwrap(), damaged);
    }
    std::fs::remove_file(&events).unwrap();
    assert!(store.events(&run.id).unwrap().is_empty());
    std::fs::create_dir(&events).unwrap();
    assert!(store.events(&run.id).is_err());

    // A failed write leaves no temporary file behind.
    std::fs::remove_file(run_dir.join("report.md")).unwrap();
    std::fs::create_dir(run_dir.join("report.md")).unwrap();
    assert!(store.rewrite(&run.id).is_err());
    let left = std::fs::read_dir(&run_dir).unwrap().filter(|e| {
        e.as_ref()
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".tmp")
    });
    assert_eq!(left.count(), 0);

    // A newer format is left as it is.
    let record = run_dir.join("run.json");
    for contents in [r#"{"schema_version":2}"#, r#"{"schema_version":1}"#, "{"] {
        std::fs::write(&record, contents).unwrap();
        assert!(store.save(&run).is_err());
        assert!(store.list().is_err());
        assert_eq!(std::fs::read_to_string(&record).unwrap(), contents);
    }
    // Stray entries are not runs.
    std::fs::remove_file(&record).unwrap();
    std::fs::create_dir(scratch.path("ledger/runs/notes")).unwrap();
    assert!(store.list().unwrap().is_empty());
}

#[test]
fn roots_and_usage() {
    let scratch = Scratch::new();
    let mut env = env(&scratch);
    let (code, text) = call(&env, &["list"]);
    assert_eq!(code, 2);
    assert!(text.contains("init"), "{text}");
    assert_eq!(call(&env, &["--root", "none", "list"]).0, 2);
    std::fs::create_dir_all(scratch.path("repo/.git")).unwrap();
    let (code, text) = call(&env, &["--root", "repo/ledger", "init"]);
    assert_eq!(code, 2);
    assert!(text.contains("Git"), "{text}");
    for words in [&["--root"][..], &["--bogus"], &["nothing"], &[]] {
        assert_eq!(call(&env, words).0, 2);
    }
    env.root = Some(scratch.path("by-env"));
    assert_eq!(call(&env, &["init"]).0, 0);
    env.root = None;
    // The settings file remembers the last init.
    assert_eq!(call(&env, &["list"]).0, 0);
    env.settings = None;
    assert_eq!(call(&env, &["--root", "no-settings", "init"]).0, 0);
    let process = Env::from_process();
    assert!(!process.cwd.as_os_str().is_empty());
}

#[test]
fn the_engine_does_not_depend_on_the_ledger() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    for entry in std::fs::read_dir(crates).unwrap() {
        let path = entry.unwrap().path();
        if path.file_name().unwrap() == "sekirei-lab" {
            continue;
        }
        let manifest = std::fs::read_to_string(path.join("Cargo.toml")).unwrap();
        assert!(!manifest.contains("sekirei-lab"), "{}", path.display());
    }
}

#[test]
fn the_binary_reports_usage() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_sekirei-lab"))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stdout).contains("usage"));
}
