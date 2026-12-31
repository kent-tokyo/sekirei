//! `plan-match`, `run-match` and `resume`, with a stand-in for the runner.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use sekirei_lab::cli::{Env, run};
use sekirei_lab::guard;
use sekirei_lab::plan::shell_line;
use sekirei_lab::run::hex_sha256;
use serde_json::{Value, json};

/// Writes records like the real runner's. `mode` (a file beside the script)
/// picks the ending, and every call's arguments are kept in `calls`.
const RUNNER: &str = r#"
import json, os, sys, hashlib
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
with open(os.path.join(here, "calls"), "a") as f: f.write(json.dumps(args) + "\n")
mode, code = open(os.path.join(here, "mode")).read().split()
def value(flag):
    return args[args.index(flag) + 1]
def values(flag):
    return [args[i + 1] for i, a in enumerate(args) if a == flag]
if mode == "nothing": sys.exit(int(code))
out = value("--out-dir")
os.makedirs(out, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if "--resume" in args:
    old = json.load(open(os.path.join(out, "summary.json")))
    wins = old["pair_counts"]["win"]
else:
    wins = 0
wins += {"H1_accepted": 400, "H0_accepted": 0, "interrupted": 2, "running": 1}[mode]
losses = 400 if mode == "H0_accepted" else 0
both = values("--option-both") or []
opts = lambda side: ["Threads=1", "Hash=64"] + (values("--option" + side) or both)
engines = {s: value("--engine" + s) for s in "12"}
evals = lambda side: next(o for o in opts(side) if o.startswith("EvalFile="))[9:]
conditions = {
    "match_binary_sha256": sha(value("--match-binary")) if "--match-binary" in args else sha(os.path.join(here, "..", "target/release/sekirei-match")),
    "pairs_limit": 10000, "max_moves": 320, "max_errors": 3, "concurrency": 1,
    "byoyomi": 200, "time": None, "inc": None, "sprt": [0.0, 10.0], "alpha": 0.05, "beta": 0.05,
    "only": None,
    "options1": ["EvalFile=sha256:" + sha(evals("1"))], "options2": ["EvalFile=sha256:" + sha(evals("2"))],
}
with open(os.path.join(out, "pairs.jsonl"), "w") as f:
    for i in range(wins + losses):
        a = 2 if i < wins else 0
        f.write(json.dumps({"pair": i, "position_index": 0, "outcome": "win" if a else "loss",
                            "engine1_wins": a, "draws": 0, "engine2_wins": 2 - a}) + "\n")
import math
n = wins + losses
def elo(w, l):
    s = w / (w + l)
    return None if s in (0, 1) else round(-400 * math.log10(1 / s - 1), 2)
summary = {
    "schema": "sekirei.parallel-sprt.v1", "verdict": mode, "started_at": out,
    "updated_at": "2027-01-01T01:00:00+00:00", "conditions": conditions, "pairs_limit": 10000,
    "engine1": {"path": engines["1"], "sha256": sha(engines["1"]), "options": opts("1")},
    "engine2": {"path": engines["2"], "sha256": sha(engines["2"]), "options": opts("2")},
    "positions": {"path": value("--positions"), "sha256": sha(value("--positions"))},
    "pair_counts": {"win": wins, "draw": 0, "loss": losses},
    "game_counts": {"engine1_wins": 2 * wins, "draws": 0, "engine2_wins": 2 * losses},
    "sprt": {"elo0": 0.0, "elo1": 10.0, "alpha": 0.05, "beta": 0.05},
}
json.dump(summary, open(os.path.join(out, "summary.json"), "w"))
sys.exit(int(code))
"#;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "sekirei-lab-match-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        for dir in ["repo/scripts", "repo/docs/yardstick", "repo/target/release"] {
            std::fs::create_dir_all(path.join(dir)).unwrap();
        }
        let scratch = Self(path);
        for (name, contents) in [
            ("repo/scripts/run_parallel_sprt.py", RUNNER),
            ("repo/docs/yardstick/sprt.sfen", "startpos\n"),
            ("repo/target/release/sekirei-match", "match"),
            ("cand", "candidate engine"),
            ("base", "baseline engine"),
            ("r6", "weights"),
            ("r7", "other weights"),
        ] {
            std::fs::write(scratch.path(name), contents).unwrap();
        }
        scratch
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn mode(&self, mode: &str) {
        std::fs::write(self.path("repo/scripts/mode"), mode).unwrap();
    }

    fn calls(&self) -> Vec<Vec<String>> {
        std::fs::read_to_string(self.path("repo/scripts/calls"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    fn env(&self) -> Env {
        Env {
            root: Some(self.path("ledger")),
            settings: None,
            cwd: self.0.clone(),
            heavy_lock: self.path("heavy.lock"),
            processes: Some("bash -c ls\n".into()),
            free_kib: Some(100 * 1024 * 1024),
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn call(env: &Env, words: &[&str]) -> (u8, String) {
    let args: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
    let mut out = Vec::new();
    let code = run(&args, env, &mut out);
    (code, String::from_utf8(out).unwrap())
}

const PLAN: [&str; 11] = [
    "--kind",
    "strength",
    "--candidate",
    "cand",
    "--baseline",
    "base",
    "--eval",
    "r6",
    "--repo",
    "repo",
    "--out",
];

fn with<'a>(command: &'a str, out: &'a str) -> Vec<&'a str> {
    let mut words = vec![command];
    words.extend(PLAN);
    words.push(out);
    words
}

fn run_id(output: &str) -> String {
    let line = output.lines().find(|l| l.contains(" state ")).unwrap();
    line.split_whitespace().next().unwrap().to_owned()
}

#[test]
fn plan_match_shows_the_standard_settings_and_runs_nothing() {
    let scratch = Scratch::new();
    let env = scratch.env();
    let (code, line) = call(&env, &with("plan-match", "m1"));
    assert_eq!(code, 0, "{line}");
    for part in [
        "python3 ",
        "--sprt=0,10",
        "--pairs 10000",
        "--byoyomi 200",
        "FV_SCALE=24",
        "--option-both EvalFile=",
        "sprt.sfen",
        "--engine1 ",
    ] {
        assert!(line.contains(part), "{part}: {line}");
    }
    assert!(scratch.calls().is_empty() && !scratch.path("m1").exists());

    let non_regression = call(
        &env,
        &[
            "plan-match",
            "--kind",
            "non-regression",
            "--candidate",
            "cand",
            "--baseline",
            "base",
            "--eval",
            "r6",
            "--repo",
            "repo",
            "--out",
            "m2",
        ],
    );
    assert!(
        non_regression.1.contains("--sprt=-10,0"),
        "{}",
        non_regression.1
    );
    let weights = call(
        &env,
        &[
            "plan-match",
            "--kind",
            "weights",
            "--candidate",
            "cand",
            "--baseline",
            "cand",
            "--eval",
            "r7",
            "--eval-baseline",
            "r6",
            "--repo",
            "repo",
            "--out",
            "m3",
        ],
    );
    assert!(
        weights.1.contains("--option1 EvalFile=") && weights.1.contains("--option2 EvalFile="),
        "{}",
        weights.1
    );

    std::fs::create_dir_all(scratch.path("used/x")).unwrap();
    let base = [
        "plan-match",
        "--candidate",
        "cand",
        "--baseline",
        "base",
        "--eval",
        "r6",
        "--repo",
        "repo",
    ];
    for extra in [
        &["--kind", "strength", "--out", "used"][..],
        &["--kind", "strength", "--out", "r6"],
        &["--kind", "weights", "--out", "m4"],
        &["--kind", "weights", "--eval-baseline", "r7", "--out", "m4"],
        &["--kind", "strength", "--eval-baseline", "r7", "--out", "m4"],
        &["--kind", "faster", "--out", "m4"],
        &["--kind", "strength", "--out"],
        &["--out", "m4"],
    ] {
        let mut words = base.to_vec();
        words.extend(extra);
        assert_eq!(call(&env, &words).0, 2, "{words:?}");
    }
    std::fs::remove_file(scratch.path("cand")).unwrap();
    assert_eq!(call(&env, &with("plan-match", "m5")).0, 2);
}

#[test]
fn run_match_records_the_result() {
    let scratch = Scratch::new();
    let env = scratch.env();
    call(&env, &["init"]);
    for (mode, code, expected, judgement) in [
        ("H1_accepted 0", "H1", 0, "judgement H1"),
        ("H0_accepted 0", "H0", 0, "judgement H0"),
        ("interrupted 1", "int", 1, "judgement pending"),
        // Exit codes that contradict the records.
        ("H1_accepted 1", "bad1", 1, "does not fit"),
        ("interrupted 0", "bad2", 1, "does not fit"),
        ("running 0", "bad3", 1, "does not fit"),
    ] {
        scratch.mode(mode);
        let (got, text) = call(&env, &with("run-match", code));
        assert_eq!(got, expected, "{mode}: {text}");
        assert!(text.contains(judgement), "{mode}: {text}");
    }
    scratch.mode("nothing 2");
    let (code, text) = call(&env, &with("run-match", "none"));
    assert_eq!(code, 2, "{text}");
    assert!(text.contains("no summary.json"), "{text}");
    // The plan given to the runner is the plan printed.
    let first = &scratch.calls()[0];
    assert!(first.contains(&"--sprt=0,10".to_owned()));
}

#[test]
fn heavy_jobs_wait_their_turn() {
    let scratch = Scratch::new();
    let mut env = scratch.env();
    call(&env, &["init"]);
    scratch.mode("H1_accepted 0");
    env.processes = Some("/usr/bin/python3 /x/scripts/run_parallel_sprt.py --pairs 1\n".into());
    let (code, text) = call(&env, &with("run-match", "m"));
    assert_eq!(code, 2);
    assert!(text.contains("busy"), "{text}");
    env.processes = Some(String::new());
    env.free_kib = Some(1024);
    assert!(call(&env, &with("run-match", "m")).1.contains("MiB free"));
    env.free_kib = Some(u64::MAX);
    let lock = guard::lock(&env.heavy_lock).unwrap();
    assert!(
        call(&env, &with("run-match", "m"))
            .1
            .contains("another heavy")
    );
    drop(lock);
    assert!(scratch.calls().is_empty());

    // The real process list and disk can be read.
    env.processes = None;
    env.free_kib = None;
    assert!(!guard::processes().unwrap().is_empty());
    assert!(guard::disk_free(&scratch.path("absent/dir")).unwrap() > 0);
    assert_eq!(guard::free_kib("x"), None);
    assert_eq!(guard::free_kib("h\n/dev 10 5 5 50% /\n"), Some(5));
    assert!(guard::busy("sh -c gensfen\nless /tmp/gensfen.log\n").is_none());
    assert!(guard::busy("./target/release/gensfen --out x\n").is_some());
}

#[test]
fn resume_shows_then_runs_the_continuation() {
    let scratch = Scratch::new();
    let env = scratch.env();
    call(&env, &["init"]);
    scratch.mode("interrupted 1");
    let (_, text) = call(&env, &with("run-match", "m"));
    let id = run_id(&text);
    let resume = ["resume", &id, "--repo", "repo"];

    let (code, line) = call(&env, &resume);
    assert_eq!(code, 0, "{line}");
    assert!(
        line.contains("--resume") && line.contains("--sprt=0,10"),
        "{line}"
    );
    assert_eq!(scratch.calls().len(), 1, "showing the command runs nothing");

    // A replaced binary or runner is refused before anything runs.
    std::fs::write(scratch.path("repo/target/release/sekirei-match"), "rebuilt").unwrap();
    let (code, text) = call(&env, &resume);
    assert_eq!(code, 1);
    assert!(text.contains("match runner"), "{text}");
    std::fs::write(scratch.path("repo/target/release/sekirei-match"), "match").unwrap();
    std::fs::write(scratch.path("cand"), "rebuilt").unwrap();
    let (code, text) = call(&env, &resume);
    assert_eq!(code, 1);
    assert!(
        text.contains("engine1") && text.contains("changed"),
        "{text}"
    );
    std::fs::write(scratch.path("cand"), "candidate engine").unwrap();
    let binary = call(
        &env,
        &["resume", &id, "--repo", "repo", "--match-binary", "gone"],
    );
    assert_eq!(binary.0, 1, "{}", binary.1);

    scratch.mode("H1_accepted 0");
    let (code, text) = call(&env, &["resume", &id, "--repo", "repo", "--run"]);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("judgement H1") && text.contains("pairs 402"),
        "{text}"
    );
    let call_args = scratch.calls().pop().unwrap();
    assert!(call_args.ends_with(&["--resume".to_owned()]));
    // The command repeats the recorded options.
    assert!(
        call_args
            .windows(2)
            .any(|w| w[0] == "--option1" && w[1] == "Hash=64")
    );
    let (code, text) = call(&env, &resume);
    assert_eq!(code, 1);
    assert!(text.contains("cannot be resumed"), "{text}");

    // Verify re-reads the records.
    let (code, text) = call(&env, &["verify", &id]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("records unchanged"), "{text}");
    let pairs = std::fs::read_to_string(scratch.path("m/pairs.jsonl")).unwrap();
    std::fs::write(
        scratch.path("m/pairs.jsonl"),
        pairs.replacen("win", "loss", 1),
    )
    .unwrap();
    let (code, text) = call(&env, &["verify", &id]);
    assert_eq!(code, 1);
    assert!(
        text.contains("changed since import") && text.contains("invalid"),
        "{text}"
    );
}

#[test]
fn resume_refuses_what_it_cannot_rebuild() {
    let scratch = Scratch::new();
    let env = scratch.env();
    call(&env, &["init"]);
    scratch.mode("interrupted 1");
    let (_, text) = call(&env, &with("run-match", "m"));
    let id = run_id(&text);
    let path = scratch.path("m/summary.json");
    let original: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let edit = |change: &dyn Fn(&mut Value)| {
        let mut summary = original.clone();
        change(&mut summary);
        std::fs::write(&path, summary.to_string()).unwrap();
        call(&env, &["resume", &id, "--repo", "repo"])
    };
    // A different start time is a different test.
    let (code, text) = edit(&|s| s["started_at"] = json!("2027-02-01T00:00:00+00:00"));
    assert!(code == 2 && text.contains("different test"), "{text}");
    std::fs::write(&path, original.to_string()).unwrap();
    // These fields are outside the ID.
    for change in [
        &(|s: &mut Value| {
            s["engine2"].as_object_mut().unwrap().remove("options");
        }) as &dyn Fn(&mut Value),
        &|s| s["positions"] = json!(null),
    ] {
        let (code, text) = edit(change);
        assert_eq!(code, 1, "{text}");
        assert!(text.contains("missing"), "{text}");
    }
    assert_eq!(
        shell_line(&["a b".into(), "it's".into(), String::new()]),
        r"python3 'a b' 'it'\''s' ''"
    );
    let _ = hex_sha256(b"");
}

#[test]
fn optional_settings_are_carried_over() {
    let run = sekirei_lab::run::Run {
        schema_version: 1,
        id: "0".repeat(16),
        topic: "t".into(),
        source: "/runs/x".into(),
        state: sekirei_lab::run::State::Running,
        judgement: sekirei_lab::run::Judgement::Pending,
        runner_verdict: "running".into(),
        started_at: None,
        updated_at: None,
        resumes: 0,
        pairs: 0,
        pair_wdl: [0; 3],
        failed_pairs: 0,
        pairs_limit: None,
        llr: None,
        elo: None,
        elo_note: None,
        notes: Vec::new(),
        summary_sha256: String::new(),
        pairs_sha256: String::new(),
        artifacts: Vec::new(),
        conditions: json!(null),
    };
    let scratch = Scratch::new();
    let binary = scratch.path("repo/target/release/sekirei-match");
    let error = sekirei_lab::plan::resume(&run, &json!({}), &scratch.0, &binary).unwrap_err();
    assert!(error.to_string().contains("predates"), "{error}");
    let mut run = run;
    run.conditions = json!({
        "match_binary_sha256": hex_sha256(b"match"), "pairs_limit": 5, "max_moves": 320,
        "max_errors": 3, "concurrency": 2, "byoyomi": null, "time": 9000, "inc": 50,
        "sprt": null, "only": [0, 10, 2], "pair_artifacts": "zip-records-v1",
    });
    let summary = json!({
        "engine1": {"path": "a", "options": []}, "engine2": {"path": "b", "options": []},
        "positions": {"path": "p"},
    });
    let args = sekirei_lab::plan::resume(&run, &summary, &scratch.0, &binary).unwrap();
    let line = shell_line(&args);
    for part in [
        "--time 9000 --inc 50",
        "--only 0:10:2",
        "--archive-pairs",
        "--out-dir /runs/x --resume",
    ] {
        assert!(line.contains(part), "{part}: {line}");
    }
    assert!(
        !line.contains("--sprt") && !line.contains("--byoyomi"),
        "{line}"
    );
}

#[test]
fn defaults_come_from_the_surroundings() {
    let scratch = Scratch::new();
    let mut env = scratch.env();
    env.cwd = scratch.path("repo");
    env.free_kib = None;
    call(&env, &["init"]);
    scratch.mode("H1_accepted 0");
    // Without --repo the current directory is the repository.
    let (code, text) = call(
        &env,
        &[
            "run-match",
            "--kind",
            "strength",
            "--candidate",
            "../cand",
            "--baseline",
            "../base",
            "--eval",
            "../r6",
            "--out",
            "../m",
            "--topic",
            "search",
        ],
    );
    assert_eq!(code, 0, "{text}");
    // An import that cannot take the lock is an error, not a refusal.
    let lock = std::fs::File::open(scratch.path("ledger/lock")).unwrap();
    lock.try_lock().unwrap();
    std::fs::write(scratch.path("m/pairs.jsonl"), "").unwrap();
    let (code, text) = call(&env, &["import-match", "../m"]);
    assert_eq!(code, 2, "{text}");
}
