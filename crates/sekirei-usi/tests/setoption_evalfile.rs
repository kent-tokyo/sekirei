//! Regression test: `setoption name EvalFile` + `isready` must actually activate
//! NNUE, with no CLI-arg weight file involved.
//!
//! Root cause this guards: `nnue::weights()` used `WEIGHTS.get_or_init(default_lcg)`
//! on the *same* `OnceLock` that `load_weights()` writes to. `Board::startpos()` at
//! USI startup (before any command is read) calls `weights()` and — via
//! `get_or_init` — permanently pins that `OnceLock` to LCG garbage. `OnceLock::set`
//! only ever succeeds once, so the later `load_weights()` triggered by `isready`
//! silently no-ops forever, and the engine stays on material-fallback eval even
//! though it prints nothing indicating failure. This never affected the Elo gates
//! (they pass the weight file as a CLI arg, loaded before `Board::startpos()`), but
//! it means switching weights via `setoption EvalFile` from a GUI never worked.
//!
//! Verified by loading a synthetic weight file with every layer zeroed except
//! `out_bias`: with `ft`/`l2`/`out` all zero, `NnueAcc::evaluate()` reduces to
//! exactly `out_bias / 64`, a constant regardless of position — a value that
//! can only appear if this exact file was loaded (material fallback gives 0 on
//! the balanced startpos).

mod common;
use common::{Engine, recv_until, send, spawn_engine};
use std::process::{Child, ChildStdin};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Duration;

use sekirei_core::nnue::{INPUT, L1, L2, NnueWeights, save_weights};

const MARKER_OUT_BIAS: f32 = 640.0; // -> static score 10 (640 / 64), constant at every node
// `go depth 1` scores the position one ply after the root move via negamax, then
// negates for the root's perspective. Since the marker weights make the static
// score exactly 10 regardless of position/side (ft/l2/out are all zero — no
// signal, just the bias), that one negation flips it to -10 at the root,
// deterministically.
const EXPECTED_SCORE_CP: i32 = -10;
static TEST_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn write_marker_weights() -> std::path::PathBuf {
    let w = NnueWeights {
        ft: vec![[0i16; L1]; INPUT],
        ft_bias: [0i16; L1],
        l2: vec![[0.0f32; L2]; 2 * L1],
        l2_bias: [0.0f32; L2],
        out: [0.0f32; L2],
        out_bias: MARKER_OUT_BIAS,
    };
    let path = std::env::temp_dir().join(format!(
        "sekirei_test_evalfile_marker_{}-{}.bin",
        std::process::id(),
        TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    save_weights(&w, &path).expect("failed to write synthetic weight file");
    path
}

fn spawn_engine_with_args(args: &[&std::path::Path]) -> Engine {
    let mut command = common::engine_command();
    command.args(args);
    common::spawn(command)
}

#[test]
fn threads_zero_matches_the_advertised_usi_range() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));

    // Threads=0 is the advertised automatic/default worker setting.  It must
    // remain a valid value rather than being rejected by the command parser.
    send(&mut stdin, "setoption name Threads value 0");
    send(&mut stdin, "isready");
    let ready = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        ready.iter().all(|line| !line.contains("invalid Threads")),
        "advertised Threads=0 was rejected: {ready:?}"
    );

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let search = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(5),
    );
    assert!(search.iter().any(|line| line.starts_with("bestmove ")));

    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[test]
fn lazy_diagnostics_is_advertised_and_emits_tt_counters_only_when_enabled() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let handshake = recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    assert!(
        handshake
            .iter()
            .any(|line| line == "option name LazyDiagnostics type check default false")
    );

    send(&mut stdin, "setoption name LazyDiagnostics value yes");
    send(&mut stdin, "isready");
    let invalid = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        invalid
            .iter()
            .any(|line| line.starts_with("info string invalid LazyDiagnostics value")),
        "missing invalid-value diagnostic: {invalid:?}"
    );

    for command in [
        "setoption name Hash value 1",
        "setoption name Threads value 2",
        "setoption name SearchMode value LazySMP",
        "setoption name LazyDiagnostics value true",
    ] {
        send(&mut stdin, command);
    }
    send(&mut stdin, "isready");
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(10));
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go nodes 1000 depth 5");
    let disabled = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(10),
    );
    assert!(
        disabled
            .iter()
            .all(|line| !line.starts_with("info string lazy_smp_root_hint ")),
        "disabled helper-root-hint diagnostics leaked: {disabled:?}"
    );

    send(&mut stdin, "setoption name LazyFlags value 2063");
    send(&mut stdin, "isready");
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(10));
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go nodes 2000 depth 6");
    let search = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(10),
    );
    assert!(
        search
            .iter()
            .any(|line| line.starts_with("info string lazy_smp_tt probes ")),
        "missing aggregate TT diagnostics: {search:?}"
    );
    assert!(
        search.iter().any(|line| {
            line.starts_with("info string lazy_smp_overlap ")
                && line.contains(" tt_foreign_hits ")
                && line.contains(" tt_dropped_stores ")
        }),
        "missing cross-worker TT reuse diagnostics: {search:?}"
    );
    assert!(
        search.iter().any(|line| {
            line.starts_with("info string lazy_smp selected ")
                && line.contains(" discarded_root_nodes ")
                && line.contains(" divergent_discarded_nodes ")
                && line.contains(":p")
                && line.contains(":h")
                && line.contains(":r")
        }),
        "missing worker TT diagnostics: {search:?}"
    );
    let root_hint = search
        .iter()
        .find(|line| line.starts_with("info string lazy_smp_root_hint publications "))
        .unwrap_or_else(|| panic!("missing helper-root-hint diagnostics: {search:?}"));
    let fields = root_hint.split_whitespace().collect::<Vec<_>>();
    assert_eq!(fields.len(), 27, "unexpected root-hint fields: {fields:?}");
    let eligible_reads = fields[6]
        .parse::<u64>()
        .expect("eligible root-hint reads must be numeric");
    let applied = fields[8]
        .parse::<u64>()
        .expect("applied root hints must be numeric");
    assert!(applied <= eligible_reads);
    let counters: std::collections::HashMap<_, _> = fields[3..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            (
                pair[0],
                pair[1].parse::<u64>().expect("numeric hint diagnostic"),
            )
        })
        .collect();
    assert!(counters["first_move_beta_cuts"] <= applied);
    assert!(counters["stale_research_nodes"] <= counters["research_nodes"]);
    assert_eq!(counters["generation_gap_sum"], 0);
    assert_eq!(counters["generation_gap_max"], 0);

    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[test]
fn experimental_search_options_emit_bounded_evidence_and_restore_followup_search() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let handshake = recv_until(&rx, |line| line == "usiok", Duration::from_secs(30));
    assert!(
        handshake
            .iter()
            .any(|line| line == "option name NmpDiagnostics type check default false")
    );
    assert!(handshake.iter().any(|line| line.contains("option name LazyFlags type spin default 15 min 0 max 32767")));
    for (threads, flags, expected) in [
        (1, 15, "info string v2_nmp worker 0 "),
        (4, 8207, "info string lazy_smp_retirement worker 0 "),
        (2, 16399, "info string cooperative_root generations "),
    ] {
        for command in [
            format!("setoption name Threads value {threads}"),
            "setoption name Hash value 1".into(),
            "setoption name NmpDiagnostics value true".into(),
            format!("setoption name LazyFlags value {flags}"),
            "isready".into(),
        ] {
            send(&mut stdin, &command);
        }
        recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
        send(&mut stdin, "position startpos");
        send(&mut stdin, "go depth 2");
        let lines = recv_until(
            &rx,
            |line| line.starts_with("bestmove"),
            Duration::from_secs(30),
        );
        assert!(
            lines.iter().any(|line| line.starts_with(expected)),
            "missing {expected}: {lines:?}"
        );
        assert!(!lines.iter().any(|line| line == "bestmove resign"));
        if threads == 2 {
            let line = lines
                .iter()
                .find(|line| line.starts_with(expected))
                .unwrap();
            let fields: Vec<_> = line.split_whitespace().skip(3).collect();
            assert_eq!(fields.len(), 44);
            let stats: std::collections::HashMap<_, _> = fields
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| (pair[0], pair[1].parse::<u64>().unwrap()))
                .collect();
            assert_eq!(
                stats["helpers_started"] + stats["spawn_failures"],
                stats["generations"]
            );
            assert_eq!(
                stats["helper_completed_nodes"] + stats["helper_aborted_nodes"],
                stats["helper_nodes"]
            );
            assert!(stats["confirmation_nodes"] <= stats["main_nodes"]);
            assert!(stats["alpha_gap_max"] <= stats["alpha_gap_sum"]);
        }
        if threads == 4 {
            assert_eq!(
                lines
                    .iter()
                    .filter(|line| line.starts_with("info string lazy_smp_retirement "))
                    .count(),
                4
            );
            assert!(
                lines
                    .iter()
                    .filter(|line| line.starts_with("info string lazy_smp_retirement "))
                    .all(|line| line.contains(" retired 0 "))
            );
        }
    }
    send(&mut stdin, "quit");
    assert!(child.wait().unwrap().success());
}

#[cfg(feature = "tune")]
#[test]
fn persistent_root_executor_reuses_worker_through_usi_and_resets_next_go() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let handshake = recv_until(&rx, |line| line == "usiok", Duration::from_secs(30));
    assert!(
        handshake
            .iter()
            .any(|line| line == "option name T_COOP_PERSISTENT type spin default 0 min 0 max 1")
    );
    for command in [
        "setoption name Threads value 2",
        "setoption name Hash value 2",
        "setoption name LazyFlags value 16399",
        "setoption name T_COOP_PERSISTENT value 1",
        "isready",
    ] {
        send(&mut stdin, command);
    }
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
    for depth in [4, 3] {
        send(&mut stdin, "position startpos");
        send(&mut stdin, &format!("go depth {depth}"));
        let lines = recv_until(
            &rx,
            |line| line.starts_with("bestmove"),
            Duration::from_secs(30),
        );
        let line = lines
            .iter()
            .find(|line| line.starts_with("info string cooperative_root "))
            .unwrap();
        let fields: Vec<_> = line.split_whitespace().skip(3).collect();
        let stats: std::collections::HashMap<_, _> = fields
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0], pair[1].parse::<u64>().unwrap()))
            .collect();
        assert!(stats["generations"] >= depth);
        assert_eq!(stats["physical_helper_threads_started"], 1);
        assert_eq!(stats["physical_helper_threads_joined"], 1);
        assert_eq!(stats["helpers_started"], stats["generations"]);
        assert_eq!(stats["spawn_failures"], 0);
        assert!(!lines.iter().any(|line| line == "bestmove resign"));
    }
    send(&mut stdin, "quit");
    assert!(child.wait().unwrap().success());
}

#[cfg(feature = "tune")]
#[test]
fn cooperative_wait_evidence_is_opt_in_and_scoped_to_each_go() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let handshake = recv_until(&rx, |line| line == "usiok", Duration::from_secs(30));
    assert!(
        handshake
            .iter()
            .any(|line| { line == "option name T_COOP_DRAIN type spin default 0 min 0 max 1" })
    );
    for (threads, drain, expected) in [
        (2, 0, false),
        (2, 1, true),
        (2, 1, true),
        (1, 1, false),
        (2, 0, false),
    ] {
        for command in [
            format!("setoption name Threads value {threads}"),
            "setoption name Hash value 2".into(),
            "setoption name LazyFlags value 16399".into(),
            format!("setoption name T_COOP_DRAIN value {drain}"),
            "isready".into(),
        ] {
            send(&mut stdin, &command);
        }
        recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
        send(&mut stdin, "position startpos");
        send(&mut stdin, "go depth 3");
        let lines = recv_until(
            &rx,
            |line| line.starts_with("bestmove"),
            Duration::from_secs(30),
        );
        let waiting: Vec<_> = lines
            .iter()
            .filter(|line| line.starts_with("info string cooperative_root_wait "))
            .collect();
        assert_eq!(waiting.len(), usize::from(expected), "{lines:?}");
        if expected {
            let parse = |line: &str| -> std::collections::HashMap<String, u64> {
                let fields: Vec<_> = line.split_whitespace().skip(3).collect();
                fields
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| (pair[0].to_owned(), pair[1].parse().unwrap()))
                    .collect()
            };
            let wait = parse(waiting[0]);
            assert_eq!(wait.len(), 5);
            assert_eq!(wait["enabled"], 1);
            let root = parse(
                lines
                    .iter()
                    .find(|line| line.starts_with("info string cooperative_root "))
                    .unwrap(),
            );
            assert!(wait["waiting_confirmations"] <= root["main_confirmations"]);
            assert!(wait["waiting_confirmation_nodes"] <= root["confirmation_nodes"]);
            assert!(wait["waiting_alpha_raises"] <= wait["waiting_confirmations"]);
            assert!(wait["waiting_alpha_raises"] <= root["confirmed_alpha_raises"]);
        }
        assert!(!lines.iter().any(|line| line == "bestmove resign"));
    }
    send(&mut stdin, "quit");
    assert!(child.wait().unwrap().success());
}

#[cfg(feature = "tune")]
#[test]
fn cooperative_latency_evidence_is_independent_of_drain_and_scoped_to_each_go() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let handshake = recv_until(&rx, |line| line == "usiok", Duration::from_secs(30));
    assert!(
        handshake
            .iter()
            .any(|line| { line == "option name T_COOP_LATENCY type spin default 0 min 0 max 1" })
    );
    for (threads, latency, expected) in [
        (2, 0, false),
        (2, 1, true),
        (2, 1, true),
        (1, 1, false),
        (2, 0, false),
    ] {
        for command in [
            format!("setoption name Threads value {threads}"),
            "setoption name Hash value 2".into(),
            "setoption name LazyFlags value 16399".into(),
            "setoption name T_COOP_DRAIN value 0".into(),
            format!("setoption name T_COOP_LATENCY value {latency}"),
            "isready".into(),
        ] {
            send(&mut stdin, &command);
        }
        recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
        send(&mut stdin, "position startpos");
        send(&mut stdin, "go depth 3");
        let lines = recv_until(
            &rx,
            |line| line.starts_with("bestmove"),
            Duration::from_secs(30),
        );
        let latency_lines: Vec<_> = lines
            .iter()
            .filter(|line| line.starts_with("info string cooperative_root_latency "))
            .collect();
        assert_eq!(latency_lines.len(), usize::from(expected), "{lines:?}");
        assert!(
            !lines
                .iter()
                .any(|line| line.starts_with("info string cooperative_root_wait "))
        );
        if expected {
            let parse = |line: &str| -> std::collections::HashMap<String, u64> {
                let fields: Vec<_> = line.split_whitespace().skip(3).collect();
                fields
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| (pair[0].to_owned(), pair[1].parse().unwrap()))
                    .collect()
            };
            let stats = parse(latency_lines[0]);
            assert_eq!(stats.len(), 20);
            assert_eq!(stats["enabled"], 1);
            let root = parse(
                lines
                    .iter()
                    .find(|line| line.starts_with("info string cooperative_root "))
                    .unwrap(),
            );
            let phase_sum: u64 = [
                "scout_publications",
                "research_publications",
                "confirmation_publications",
                "idle_publications",
                "phase_transition_publications",
            ]
            .into_iter()
            .map(|key| stats[key])
            .sum();
            assert_eq!(phase_sum, stats["publications"]);
            assert_eq!(
                stats["publications"] + stats["rejected_publications"],
                root["helper_fail_highs"]
            );
            assert_eq!(stats["confirmations"], root["main_confirmations"]);
            assert!(stats["confirmations"] <= stats["publications"]);
            assert_eq!(
                stats["unconfirmed_publications"],
                stats["publications"] - stats["confirmations"]
            );
            assert!(stats["confirmation_latency_us_max"] <= stats["confirmation_latency_us_sum"]);
            assert!(stats["confirmation_main_nodes_max"] <= stats["confirmation_main_nodes_sum"]);
            assert!(stats["beta_scout_confirmed_cuts"] <= root["confirmed_alpha_raises"]);
        }
        assert!(!lines.iter().any(|line| line == "bestmove resign"));
    }
    send(&mut stdin, "quit");
    assert!(child.wait().unwrap().success());
}

#[cfg(feature = "tune")]
#[test]
fn cooperative_priority_identity_is_counter_free_and_outcomes_are_optional() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let handshake = recv_until(&rx, |line| line == "usiok", Duration::from_secs(30));
    assert!(
        handshake
            .iter()
            .any(|line| { line == "option name T_COOP_PRIORITY type spin default 0 min 0 max 1" })
    );
    let parse = |line: &str| -> std::collections::HashMap<String, u64> {
        let fields: Vec<_> = line.split_whitespace().skip(3).collect();
        fields
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0].to_owned(), pair[1].parse().unwrap()))
            .collect()
    };
    for (threads, priority, latency) in [
        (2, 0, 0),
        (2, 1, 0),
        (2, 0, 1),
        (2, 1, 1),
        (1, 1, 1),
        (4, 1, 1),
        (2, 0, 0),
    ] {
        for command in [
            format!("setoption name Threads value {threads}"),
            "setoption name Hash value 2".into(),
            "setoption name LazyFlags value 16399".into(),
            "setoption name T_COOP_DRAIN value 0".into(),
            format!("setoption name T_COOP_PRIORITY value {priority}"),
            format!("setoption name T_COOP_LATENCY value {latency}"),
            "isready".into(),
        ] {
            send(&mut stdin, &command);
        }
        recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
        send(&mut stdin, "position startpos");
        send(&mut stdin, "go depth 3");
        let lines = recv_until(
            &rx,
            |line| line.starts_with("bestmove"),
            Duration::from_secs(30),
        );
        let policies: Vec<_> = lines
            .iter()
            .filter(|line| line.starts_with("info string cooperative_root_policy "))
            .collect();
        assert_eq!(
            policies.len(),
            usize::from(threads == 2 && priority == 1),
            "{lines:?}"
        );
        if let Some(line) = policies.first() {
            assert_eq!(
                line.as_str(),
                "info string cooperative_root_policy priority 1"
            );
        }
        let outcomes: Vec<_> = lines
            .iter()
            .filter(|line| line.starts_with("info string cooperative_root_outcomes "))
            .collect();
        let latencies: Vec<_> = lines
            .iter()
            .filter(|line| line.starts_with("info string cooperative_root_latency "))
            .collect();
        let instrumented = threads == 2 && latency == 1;
        assert_eq!(outcomes.len(), usize::from(instrumented), "{lines:?}");
        assert_eq!(latencies.len(), usize::from(instrumented), "{lines:?}");
        if instrumented {
            let outcomes = parse(outcomes[0]);
            let latency = parse(latencies[0]);
            assert_eq!(outcomes.len(), 16);
            assert_eq!(outcomes["enabled"], 1);
            // The original 19-counter latency protocol remains unchanged.
            assert_eq!(latency.len(), 20);
            let root = parse(
                lines
                    .iter()
                    .find(|line| line.starts_with("info string cooperative_root "))
                    .unwrap(),
            );
            let phases = [
                "scout",
                "research",
                "confirmation",
                "idle",
                "phase_transition",
            ];
            let confirmations: u64 = phases
                .iter()
                .map(|phase| outcomes[&format!("{phase}_confirmations")])
                .sum();
            let cuts: u64 = phases
                .iter()
                .map(|phase| outcomes[&format!("{phase}_beta_cuts")])
                .sum();
            assert_eq!(confirmations, latency["confirmations"]);
            assert_eq!(
                outcomes["scout_confirmations"],
                latency["scout_confirmations"]
            );
            assert!(latency["beta_scout_confirmed_cuts"] <= outcomes["scout_beta_cuts"]);
            for phase in phases {
                assert!(
                    outcomes[&format!("{phase}_beta_cuts")]
                        <= outcomes[&format!("{phase}_confirmations")]
                );
            }
            assert!(cuts <= root["confirmed_alpha_raises"]);
            assert!(outcomes["priority_reorders"] <= outcomes["priority_choices"]);
            assert!(outcomes["reordered_alpha_raises"] <= outcomes["priority_reorders"]);
            assert!(outcomes["reordered_beta_cuts"] <= outcomes["reordered_alpha_raises"]);
            assert!(outcomes["reordered_confirmation_nodes"] <= root["confirmation_nodes"]);
            if priority == 1 {
                assert_eq!(outcomes["priority_choices"], latency["confirmations"]);
            } else {
                for key in [
                    "priority_choices",
                    "priority_reorders",
                    "reordered_alpha_raises",
                    "reordered_beta_cuts",
                    "reordered_confirmation_nodes",
                ] {
                    assert_eq!(outcomes[key], 0);
                }
            }
        }
        assert!(!lines.iter().any(|line| line == "bestmove resign"));
    }
    send(&mut stdin, "quit");
    assert!(child.wait().unwrap().success());
}

#[cfg(feature = "tune")]
#[test]
fn cooperative_helper_lmr_identity_is_counter_free_and_observers_are_opt_in() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let handshake = recv_until(&rx, |line| line == "usiok", Duration::from_secs(30));
    assert!(
        handshake.iter().any(|line| {
            line == "option name T_COOP_HELPER_LMR type spin default 0 min 0 max 1"
        })
    );
    for (threads, lmr, latency) in [
        (2, 0, 0),
        (2, 1, 0),
        (2, 0, 1),
        (2, 1, 1),
        (1, 1, 1),
        (2, 0, 0),
    ] {
        for command in [
            format!("setoption name Threads value {threads}"),
            "setoption name Hash value 2".into(),
            "setoption name LazyFlags value 16399".into(),
            "setoption name T_COOP_DRAIN value 0".into(),
            format!("setoption name T_COOP_HELPER_LMR value {lmr}"),
            format!("setoption name T_COOP_LATENCY value {latency}"),
            "isready".into(),
        ] {
            send(&mut stdin, &command);
        }
        recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
        send(&mut stdin, "position startpos");
        send(&mut stdin, "go depth 3");
        let lines = recv_until(
            &rx,
            |line| line.starts_with("bestmove"),
            Duration::from_secs(30),
        );
        let policies: Vec<_> = lines
            .iter()
            .filter(|line| line.starts_with("info string cooperative_root_helper_lmr_policy "))
            .collect();
        let active = threads == 2 && lmr == 1;
        assert_eq!(policies.len(), usize::from(active), "{lines:?}");
        if let Some(line) = policies.first() {
            assert_eq!(
                line.as_str(),
                "info string cooperative_root_helper_lmr_policy enabled 1"
            );
        }
        let details: Vec<_> = lines
            .iter()
            .filter(|line| line.starts_with("info string cooperative_root_helper_lmr "))
            .collect();
        assert_eq!(
            details.len(),
            usize::from(active && latency == 1),
            "{lines:?}"
        );
        if let Some(line) = details.first() {
            assert!(
                lines
                    .iter()
                    .any(|line| line.starts_with("info string cooperative_root "))
            );
            assert!(
                lines
                    .iter()
                    .any(|line| line.starts_with("info string cooperative_root_latency "))
            );
            let fields: Vec<_> = line.split_whitespace().skip(3).collect();
            assert_eq!(fields.len(), 10);
            let stats: std::collections::HashMap<_, _> = fields
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| (pair[0], pair[1].parse::<u64>().unwrap()))
                .collect();
            assert_eq!(stats["full_depth_rechecks"], stats["reduced_fail_highs"]);
            assert!(
                stats["reduced_fail_highs"] + stats["completed_reduced_fail_lows"]
                    <= stats["reduced_probes"]
            );
            assert!(stats["full_depth_fail_highs"] <= stats["full_depth_rechecks"]);
        }
        assert!(!lines.iter().any(|line| line == "bestmove resign"));
    }
    send(&mut stdin, "quit");
    assert!(child.wait().unwrap().success());
}

#[cfg(feature = "tune")]
#[test]
fn aspiration_diagnostics_are_opt_in_and_scoped_to_each_go() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let handshake = recv_until(&rx, |line| line == "usiok", Duration::from_secs(30));
    assert!(
        handshake
            .iter()
            .any(|line| line == "option name AspirationDiagnostics type check default false")
    );
    assert!(
        handshake
            .iter()
            .any(|line| line == "option name T_ASP_VOLATILITY type spin default 0 min 0 max 1")
    );
    for command in [
        "setoption name Threads value 1",
        "setoption name Hash value 2",
        "isready",
    ] {
        send(&mut stdin, command);
    }
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 2");
    let ordinary = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(30),
    );
    assert!(
        !ordinary
            .iter()
            .any(|line| line.starts_with("info string root_aspiration"))
    );
    for command in [
        "setoption name AspirationDiagnostics value true",
        "setoption name T_ASP_VOLATILITY value 1",
        "isready",
    ] {
        send(&mut stdin, command);
    }
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
    let position =
        "position sfen 1n2k4/l2Pgs1bl/1s4p1n/ppp6/g2pp2pp/2P3PP1/PPN1Pp2N/RBGK2GR1/L1S3S1L b 2p 65";
    let mut first_totals = None;
    for _ in 0..2 {
        send(&mut stdin, "usinewgame");
        send(&mut stdin, position);
        send(&mut stdin, "go depth 8");
        let lines = recv_until(
            &rx,
            |line| line.starts_with("bestmove"),
            Duration::from_secs(30),
        );
        let summary = lines
            .iter()
            .find(|line| line.starts_with("info string root_aspiration worker 0 counts "))
            .unwrap();
        let totals: Vec<u64> = summary
            .split_whitespace()
            .last()
            .unwrap()
            .split(',')
            .map(|n| n.parse().unwrap())
            .collect();
        assert_eq!(totals.len(), 10);
        assert!(totals[2] > 0);
        assert_eq!(totals[7], totals[4] - totals[0]);
        let mut hist = [0u64; 10];
        for line in lines
            .iter()
            .filter(|line| line.starts_with("info string root_aspiration_depth worker 0 "))
        {
            for (column, count) in line
                .split_whitespace()
                .last()
                .unwrap()
                .split(',')
                .enumerate()
            {
                hist[column] += count.parse::<u64>().unwrap();
            }
        }
        assert_eq!(hist.as_slice(), totals.as_slice());
        if let Some(first) = &first_totals {
            assert_eq!(&totals, first);
        }
        first_totals = Some(totals);
    }
    send(
        &mut stdin,
        "setoption name AspirationDiagnostics value false",
    );
    send(&mut stdin, "isready");
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(30));
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 2");
    let final_go = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(30),
    );
    assert!(
        !final_go
            .iter()
            .any(|line| line.starts_with("info string root_aspiration"))
    );
    send(&mut stdin, "quit");
    assert!(child.wait().unwrap().success());
}

#[test]
fn spin_options_reject_values_outside_the_advertised_ranges() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));

    for command in [
        "setoption name Hash value 0",
        "setoption name Threads value 513",
        "setoption name SpecTopN value 513",
        "setoption name LazyFlags value 32768",
        "setoption name MoveOverhead value 5001",
        "setoption name IncrementUsePercent value 101",
        "setoption name MultiPV value 257",
    ] {
        send(&mut stdin, command);
    }
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    for name in [
        "Hash",
        "Threads",
        "SpecTopN",
        "LazyFlags",
        "MoveOverhead",
        "IncrementUsePercent",
        "MultiPV",
    ] {
        assert!(
            lines
                .iter()
                .any(|line| line.starts_with(&format!("info string invalid {name} value"))),
            "missing range error for {name}: {lines:?}"
        );
    }

    // Invalid options must not poison the process or prevent a normal search.
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let search = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(5),
    );
    assert!(search.iter().any(|line| line.starts_with("bestmove ")));

    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[test]
fn command_loop_accepts_valid_runtime_options_and_recovers_from_bad_input() {
    // This test deliberately rebuilds several search backends in one process.
    // LLVM coverage instrumentation can make those allocations take longer
    // than the ordinary five-second protocol timeout on hosted runners.
    const OPTION_REBUILD_TIMEOUT: Duration = Duration::from_secs(30);

    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));

    // Exercise the successful setoption paths together in one real USI
    // process.  These options rebuild or mutate different runtime components;
    // the final search proves that none of the transitions poisoned the
    // command loop.
    for command in [
        "setoption name Hash value 1",
        "setoption name LazyFlags value 7",
        "setoption name SpecTopN value 1",
        "setoption name Threads value 2",
        "setoption name SearchMode value LazySMP",
        "setoption name SearchMode value Speculative",
        "setoption name SearchMode value SharedMcts",
        "setoption name SearchMode value Dfpn",
        "setoption name SearchMode value Auto",
        "setoption name IncrementUsePercent value 0",
        "setoption name MoveOverhead value 17",
        "setoption name MultiPV value 2",
        "setoption name MultiPV value 1",
        "setoption name FV_SCALE value 17",
        "setoption name NnueOutput value absolute",
    ] {
        send(&mut stdin, command);
    }

    // Malformed or unsupported input is fail-closed and must leave the
    // process responsive.  The tuning option is deliberately attempted in a
    // normal build, where it must be rejected rather than silently accepted.
    send(&mut stdin, "setoption name T_DOES_NOT_EXIST value 1");
    send(&mut stdin, "setoption name NnueOutput value unsupported");
    send(&mut stdin, "setoption name NnueOutput");
    send(&mut stdin, "setoption name FV_SCALE value nope");
    send(&mut stdin, "setoption name FV_SCALE value 129");
    send(&mut stdin, "setoption name SearchMode value unsupported");
    send(&mut stdin, "ponderhit");
    send(&mut stdin, "position malformed");
    send(&mut stdin, "gameover draw");
    send(&mut stdin, "unknown-command");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", OPTION_REBUILD_TIMEOUT);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("cannot set T_DOES_NOT_EXIST"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("invalid NnueOutput unsupported"))
    );
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.contains("invalid FV_SCALE"))
            .count(),
        2
    );

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let search = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        OPTION_REBUILD_TIMEOUT,
    );
    assert!(search.iter().any(|line| line.starts_with("bestmove ")));

    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[cfg(not(feature = "opening-book"))]
#[test]
fn default_binary_has_no_opening_book_surface_or_path_probe() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let lines = recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    assert!(lines.iter().all(|line| !line.contains("UseBook")));
    assert!(lines.iter().all(|line| !line.contains("BookFile")));

    send(&mut stdin, "isready");
    let ready = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(ready.iter().all(|line| !line.contains("opening book")));
    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[cfg(feature = "opening-book")]
#[test]
fn opening_book_feature_is_opt_in_and_missing_file_falls_back_to_search() {
    let missing = std::env::temp_dir().join(format!(
        "sekirei_missing_book_{}-{}.jsonl",
        std::process::id(),
        TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_file(&missing);

    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let lines = recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    assert!(
        lines
            .iter()
            .any(|line| line == "option name UseBook type check default false")
    );
    send(
        &mut stdin,
        &format!("setoption name BookFile value {}", missing.display()),
    );

    // Merely configuring a path must not probe it. UseBook is still false.
    send(&mut stdin, "isready");
    let ready = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(ready.iter().all(|line| !line.contains("opening book")));

    // Explicit activation reports the missing artifact, then normal search remains usable.
    send(&mut stdin, "setoption name UseBook value true");
    send(&mut stdin, "isready");
    let failed = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        failed
            .iter()
            .any(|line| line.contains("opening book load failed"))
    );
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let searched = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(5),
    );
    assert!(searched.iter().any(|line| line.starts_with("bestmove ")));

    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[cfg(feature = "opening-book")]
#[test]
fn opening_book_decision_log_records_fallback_selection_and_terminal_linkage() {
    let suffix = TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let book = std::env::temp_dir().join(format!("sekirei_book_log_book_{suffix}.jsonl"));
    let log = std::env::temp_dir().join(format!("sekirei_book_log_{suffix}.jsonl"));
    let start = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    let contents = format!(
        "{{\"state\":{start:?},\"actions\":[{{\"action\":\"7g7f\",\"count\":10,\"weighted_count\":10.0,\"success_rate\":0.5,\"mean_score\":0.5,\"prior\":0.5,\"confidence\":0.5}}]}}\n"
    );
    std::fs::write(&book, &contents).unwrap();

    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        &format!("setoption name BookDecisionLog value {}", log.display()),
    );
    send(
        &mut stdin,
        "setoption name BookExperimentId value heldout-a",
    );
    send(&mut stdin, "usinewgame");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(5),
    );
    send(&mut stdin, "gameover draw");
    send(&mut stdin, "usinewgame");
    send(&mut stdin, "setoption name UseBook value true");
    let missing = std::env::temp_dir().join(format!("sekirei_missing_book_{suffix}.jsonl"));
    send(
        &mut stdin,
        &format!("setoption name BookFile value {}", missing.display()),
    );
    send(&mut stdin, "isready");
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(5),
    );
    send(
        &mut stdin,
        &format!("setoption name BookFile value {}", book.display()),
    );
    send(&mut stdin, "isready");
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(5),
    );
    send(&mut stdin, "quit");
    child.wait().unwrap();

    let records: Vec<serde_json::Value> = std::fs::read_to_string(&log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 4);
    assert_eq!(records[0]["fallback_reason"], "use_book_false");
    assert_eq!(records[0]["game_id"], records[1]["game_id"]);
    assert_ne!(records[1]["game_id"], records[2]["game_id"]);
    assert_eq!(records[2]["fallback_reason"], "load_failure");
    assert_eq!(records[3]["selected_action"], "7g7f");
    assert_eq!(records[3]["action_source"], "book");
    assert_eq!(records[3]["book_sha256"].as_str().unwrap().len(), 64);
    std::fs::remove_file(book).ok();
    std::fs::remove_file(log).ok();
}

#[cfg(feature = "opening-book")]
#[test]
fn versioned_book_options_and_terminal_log_failure_are_reported() {
    let suffix = TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let book = std::env::temp_dir().join(format!("sekirei_versioned_book_{suffix}.jsonl"));
    let log_directory = std::env::temp_dir().join(format!("sekirei_book_log_dir_{suffix}"));
    let _ = std::fs::remove_file(&book);
    let _ = std::fs::remove_dir_all(&log_directory);
    std::fs::create_dir(&log_directory).unwrap();
    let start = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    let contents = format!(
        concat!(
            r#"{{"prior_book_schema_version":1,"producer_version":"coverage-test","build_config":{{"source":"local"}},"build_config_fingerprint":7}}"#,
            "\n",
            r#"{{"state":{:?},"actions":[{{"action":"7g7f","count":10,"weighted_count":10.0,"success_rate":0.5,"mean_score":0.5,"prior":0.9,"confidence":0.75}}]}}"#,
            "\n"
        ),
        start
    );
    std::fs::write(&book, contents).unwrap();

    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        &format!("setoption name BookFile value {}", book.display()),
    );
    send(&mut stdin, "setoption name BookMaxPly value 2");
    send(&mut stdin, "setoption name BookMinConfidence value 0.8");
    send(&mut stdin, "setoption name UseBook value true");
    send(&mut stdin, "isready");
    let loaded = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(loaded.iter().any(|line| {
        line.contains("schema=1")
            && line.contains("producer=coverage-test")
            && line.contains("build_config_fingerprint=7")
    }));

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let rejected = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(5),
    );
    assert!(rejected.iter().all(|line| line != "info string book move"));

    send(&mut stdin, "setoption name BookMinConfidence value 0.7");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let selected = recv_until(
        &rx,
        |line| line.starts_with("bestmove"),
        Duration::from_secs(5),
    );
    assert!(selected.iter().any(|line| line == "info string book move"));
    assert!(selected.iter().any(|line| line == "bestmove 7g7f"));

    send(
        &mut stdin,
        &format!(
            "setoption name BookDecisionLog value {}",
            log_directory.display()
        ),
    );
    send(&mut stdin, "setoption name BookExperimentId value coverage");
    send(&mut stdin, "gameover draw");
    let failed = recv_until(
        &rx,
        |line| line.contains("book decision log failed"),
        Duration::from_secs(5),
    );
    assert!(failed.iter().any(|line| line.contains("cannot open")));

    send(&mut stdin, "quit");
    let status = child.wait().unwrap();
    assert!(status.success());
    let _ = std::fs::remove_file(book);
    let _ = std::fs::remove_dir_all(log_directory);
}

fn terminate(mut child: Child, stdin: &mut ChildStdin) {
    send(stdin, "quit");
    let _ = child.wait();
}

fn parse_score_and_bestmove(lines: &[String]) -> (i32, String) {
    let score_line = lines
        .iter()
        .rev()
        .find(|line| line.contains("score cp"))
        .unwrap_or_else(|| panic!("no score cp line in: {lines:?}"));
    let score = score_line
        .split_whitespace()
        .skip_while(|&token| token != "cp")
        .nth(1)
        .and_then(|token| token.parse().ok())
        .unwrap_or_else(|| panic!("could not parse score cp from: {score_line}"));
    let bestmove_line = lines
        .iter()
        .find(|line| line.starts_with("bestmove "))
        .unwrap_or_else(|| panic!("no bestmove line in: {lines:?}"));
    let bestmove = bestmove_line
        .split_whitespace()
        .nth(1)
        .map(str::to_owned)
        .unwrap_or_else(|| panic!("missing primary move in: {bestmove_line}"));
    (score, bestmove)
}

fn search_startpos_depth_one(rx: &Receiver<String>, stdin: &mut ChildStdin) -> (i32, String) {
    send(stdin, "position startpos");
    send(stdin, "go depth 1");
    let lines = recv_until(
        rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    parse_score_and_bestmove(&lines)
}

fn configure_marker_residual_engine(
    weights_path: &std::path::Path,
) -> (Child, Receiver<String>, ChildStdin) {
    let (child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(
        &mut stdin,
        &format!("setoption name EvalFile value {}", weights_path.display()),
    );
    send(&mut stdin, "isready");
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    send(
        &mut stdin,
        "setoption name NnueOutput value residual-material",
    );
    recv_until(
        &rx,
        |line| line == "info string NNUE output mode residual-material",
        Duration::from_secs(5),
    );
    (child, rx, stdin)
}

#[test]
fn ponderhit_restarts_a_ponder_search_even_if_sent_immediately() {
    let (child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "isready");
    recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));
    send(&mut stdin, "position startpos");

    // Keep the two commands adjacent: this is the race where the worker can
    // enter search() after ponderhit has already set the abort flag.
    send(&mut stdin, "go ponder movetime 50");
    send(&mut stdin, "ponderhit");
    recv_until(&rx, |l| l.starts_with("bestmove"), Duration::from_secs(5));

    terminate(child, &mut stdin);
}

#[test]
fn setoption_evalfile_then_isready_activates_nnue() {
    let weights_path = write_marker_weights();

    // No CLI arg: the only way weights can load is via setoption + isready.
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));

    send(
        &mut stdin,
        &format!("setoption name EvalFile value {}", weights_path.display()),
    );

    send(&mut stdin, "isready");
    let isready_lines = recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));
    assert!(
        isready_lines
            .iter()
            .any(|l| l.starts_with("info string NNUE weights loaded")),
        "expected a load-confirmation line before readyok; saw: {isready_lines:?}"
    );

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let go_lines = recv_until(&rx, |l| l.starts_with("bestmove"), Duration::from_secs(5));
    let score_line = go_lines
        .iter()
        .rev()
        .find(|l| l.contains("score cp"))
        .unwrap_or_else(|| panic!("no score cp line in: {go_lines:?}"));
    let cp: i32 = score_line
        .split_whitespace()
        .skip_while(|&t| t != "cp")
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("could not parse score cp from: {score_line}"));
    assert_eq!(
        cp, EXPECTED_SCORE_CP,
        "score cp {cp} != {EXPECTED_SCORE_CP} — setoption EvalFile weights were not \
         actually activated by isready (still on material fallback, or a stale \
         pre-load accumulator)"
    );

    send(&mut stdin, "quit");
    let _ = child.wait();
    let _ = std::fs::remove_file(&weights_path);
}

#[test]
fn evalfile_load_joins_normal_search_before_acknowledgement() {
    let weights_path = write_marker_weights();
    let (child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go btime 600000 wtime 600000");
    std::thread::sleep(Duration::from_millis(50));
    send(
        &mut stdin,
        &format!("setoption name EvalFile value {}", weights_path.display()),
    );
    send(&mut stdin, "isready");

    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(10));
    let bestmove = lines
        .iter()
        .position(|line| line.starts_with("bestmove "))
        .unwrap_or_else(|| panic!("EvalFile acknowledgement skipped old bestmove: {lines:?}"));
    let loaded = lines
        .iter()
        .position(|line| line.starts_with("info string NNUE weights loaded"))
        .unwrap_or_else(|| panic!("EvalFile was not acknowledged: {lines:?}"));
    assert!(
        bestmove < loaded,
        "EvalFile load mutated evaluator before the old search completed: {lines:?}"
    );

    let (score, _) = search_startpos_depth_one(&rx, &mut stdin);
    assert_eq!(score, EXPECTED_SCORE_CP);
    terminate(child, &mut stdin);
    let _ = std::fs::remove_file(weights_path);
}

#[test]
fn residual_scale_option_is_advertised_and_acknowledged() {
    let (child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    let usi_lines = recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    assert!(
        usi_lines.iter().any(|line| {
            line == "option name NnueResidualScalePermille type spin default 1000 min 0 max 2000"
        }),
        "residual-scale option was not advertised: {usi_lines:?}"
    );

    send(
        &mut stdin,
        "setoption name NnueResidualScalePermille value 500",
    );
    let acknowledgement = recv_until(
        &rx,
        |line| line == "info string NNUE residual scale 500 permille",
        Duration::from_secs(5),
    );
    assert!(acknowledgement.contains(&"info string NNUE residual scale 500 permille".to_string()));

    terminate(child, &mut stdin);
}

#[test]
fn residual_scale_boundaries_invalid_values_and_fresh_process_are_consistent() {
    let weights_path = write_marker_weights();
    let (child, rx, mut stdin) = configure_marker_residual_engine(&weights_path);

    for (scale, expected_score) in [(0, 0), (500, -5), (1_000, -10), (2_000, -20)] {
        send(
            &mut stdin,
            &format!("setoption name NnueResidualScalePermille value {scale}"),
        );
        recv_until(
            &rx,
            |line| line == format!("info string NNUE residual scale {scale} permille"),
            Duration::from_secs(5),
        );
        let (score, _) = search_startpos_depth_one(&rx, &mut stdin);
        assert_eq!(score, expected_score, "unexpected score at scale {scale}");
    }

    // Repeating a valid value is allowed. It also establishes the value that
    // every invalid request below must leave unchanged.
    for _ in 0..2 {
        send(
            &mut stdin,
            "setoption name NnueResidualScalePermille value 500",
        );
        recv_until(
            &rx,
            |line| line == "info string NNUE residual scale 500 permille",
            Duration::from_secs(5),
        );
    }
    let changed_process_result = search_startpos_depth_one(&rx, &mut stdin);
    assert_eq!(changed_process_result.0, -5);

    for invalid in ["2001", "-1", "not-a-number"] {
        send(
            &mut stdin,
            &format!("setoption name NnueResidualScalePermille value {invalid}"),
        );
        recv_until(
            &rx,
            |line| line.starts_with("info string invalid NnueResidualScalePermille"),
            Duration::from_secs(5),
        );
        let (score, _) = search_startpos_depth_one(&rx, &mut stdin);
        assert_eq!(
            score, -5,
            "invalid value {invalid} changed the active residual scale"
        );
    }
    terminate(child, &mut stdin);

    // A process that changed scale after populating its TT must agree with a
    // fresh process configured directly to that scale. Matching bestmove and
    // score guard both evaluator application and stale-TT reuse.
    let (fresh_child, fresh_rx, mut fresh_stdin) = configure_marker_residual_engine(&weights_path);
    send(
        &mut fresh_stdin,
        "setoption name NnueResidualScalePermille value 500",
    );
    recv_until(
        &fresh_rx,
        |line| line == "info string NNUE residual scale 500 permille",
        Duration::from_secs(5),
    );
    let fresh_result = search_startpos_depth_one(&fresh_rx, &mut fresh_stdin);
    assert_eq!(changed_process_result, fresh_result);
    terminate(fresh_child, &mut fresh_stdin);

    let _ = std::fs::remove_file(weights_path);
}

#[test]
fn residual_scale_change_joins_normal_search_before_acknowledgement() {
    let (child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go btime 600000 wtime 600000");
    std::thread::sleep(Duration::from_millis(50));
    send(
        &mut stdin,
        "setoption name NnueResidualScalePermille value 500",
    );

    let lines = recv_until(
        &rx,
        |line| line == "info string NNUE residual scale 500 permille",
        Duration::from_secs(10),
    );
    assert!(
        lines.iter().any(|line| line.starts_with("bestmove ")),
        "scale acknowledgement preceded the old search's bestmove: {lines:?}"
    );

    let (_, _) = search_startpos_depth_one(&rx, &mut stdin);
    terminate(child, &mut stdin);
}

#[test]
fn invalid_residual_scale_does_not_stop_inflight_search() {
    let (child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go btime 600000 wtime 600000");
    std::thread::sleep(Duration::from_millis(50));

    send(
        &mut stdin,
        "setoption name NnueResidualScalePermille value 2001",
    );
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("info string invalid NnueResidualScalePermille")),
        "invalid scale was not rejected: {lines:?}"
    );
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "invalid scale stopped the in-flight search before readyok: {lines:?}"
    );

    send(&mut stdin, "stop");
    recv_until(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    terminate(child, &mut stdin);
}

#[test]
fn residual_scale_change_during_ponder_has_one_response_per_transition() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "position startpos");

    send(&mut stdin, "go ponder movetime 50");
    std::thread::sleep(Duration::from_millis(50));
    send(
        &mut stdin,
        "setoption name NnueResidualScalePermille value 500",
    );
    recv_until(
        &rx,
        |line| line == "info string NNUE residual scale 500 permille",
        Duration::from_secs(10),
    );
    send(&mut stdin, "stop");
    let stop_lines = recv_until(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    assert_eq!(
        stop_lines
            .iter()
            .filter(|line| line.starts_with("bestmove "))
            .count(),
        1
    );
    send(&mut stdin, "isready");
    let after_stop = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        after_stop.iter().all(|line| !line.starts_with("bestmove ")),
        "stale ponder bestmove escaped after stop: {after_stop:?}"
    );

    send(&mut stdin, "go ponder movetime 50");
    std::thread::sleep(Duration::from_millis(50));
    send(
        &mut stdin,
        "setoption name NnueResidualScalePermille value 1000",
    );
    recv_until(
        &rx,
        |line| line == "info string NNUE residual scale 1000 permille",
        Duration::from_secs(10),
    );
    send(&mut stdin, "ponderhit");
    let ponderhit_lines = recv_until(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    assert_eq!(
        ponderhit_lines
            .iter()
            .filter(|line| line.starts_with("bestmove "))
            .count(),
        1
    );

    send(&mut stdin, "go ponder movetime 50");
    std::thread::sleep(Duration::from_millis(50));
    send(
        &mut stdin,
        "setoption name NnueResidualScalePermille value 2000",
    );
    recv_until(
        &rx,
        |line| line == "info string NNUE residual scale 2000 permille",
        Duration::from_secs(10),
    );
    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for ponder quit test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn repeated_isready_does_not_reload_the_same_evalfile() {
    let weights_path = write_marker_weights();
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        &format!("setoption name EvalFile value {}", weights_path.display()),
    );
    send(&mut stdin, "isready");
    recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));

    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));
    assert!(
        !lines.iter().any(|line| line.contains("NNUE weights loaded")
            || line.contains("weight load failed")),
        "same EvalFile must stay quiet at a later isready; saw: {lines:?}"
    );

    send(&mut stdin, "quit");
    let _ = child.wait();
    let _ = std::fs::remove_file(&weights_path);
}

#[test]
fn nnue_output_option_is_advertised_and_acknowledges_explicit_mode() {
    let (child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    let lines = recv_until(&rx, |line| line == "usiok", Duration::from_secs(5));
    assert!(
        lines.iter().any(|line| {
            line == "option name NnueOutput type combo default absolute var absolute var residual-material"
        }),
        "USI capability negotiation omitted NnueOutput: {lines:?}"
    );

    send(
        &mut stdin,
        "setoption name NnueOutput value residual-material",
    );
    recv_until(
        &rx,
        |line| line == "info string NNUE output mode residual-material",
        Duration::from_secs(5),
    );
    terminate(child, &mut stdin);
}

#[test]
fn duplicate_evalfile_load_is_reported_as_failure() {
    let first_path = write_marker_weights();
    let second_path = first_path.with_file_name(format!(
        "sekirei_test_evalfile_duplicate_{}-{}.bin",
        std::process::id(),
        TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::copy(&first_path, &second_path).expect("failed to copy synthetic weight file");

    // CLI loading activates the process-wide weight store before the USI
    // handshake. A later EvalFile request cannot replace that OnceLock, so
    // isready must report the duplicate as a failure instead of claiming that
    // the second path was activated.
    let (mut child, rx, mut stdin) = spawn_engine_with_args(&[first_path.as_path()]);
    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        &format!("setoption name EvalFile value {}", second_path.display()),
    );
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("info string weight load failed")),
        "duplicate EvalFile must be reported as a load failure; saw: {lines:?}"
    );
    assert!(
        !lines
            .iter()
            .any(|l| l.starts_with("info string NNUE weights loaded")),
        "duplicate EvalFile must not be reported as loaded; saw: {lines:?}"
    );

    send(&mut stdin, "quit");
    let _ = child.wait();
    let _ = std::fs::remove_file(&first_path);
    let _ = std::fs::remove_file(&second_path);
}

#[test]
fn missing_evalfile_is_reported_as_failure() {
    let path = std::env::temp_dir().join(format!(
        "sekirei_test_evalfile_missing_{}-{}.bin",
        std::process::id(),
        TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    assert!(!path.exists(), "test path unexpectedly exists: {path:?}");

    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        &format!("setoption name EvalFile value {}", path.display()),
    );
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("info string weight load failed")),
        "missing EvalFile must be reported as a load failure; saw: {lines:?}"
    );
    assert!(
        !lines
            .iter()
            .any(|l| l.starts_with("info string NNUE weights loaded")),
        "missing EvalFile must not be reported as loaded; saw: {lines:?}"
    );
    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[test]
fn position_and_usinewgame_allow_a_followup_search() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "isready");
    recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position startpos moves 7g7f");
    send(&mut stdin, "go depth 1");
    recv_until(&rx, |l| l.starts_with("bestmove"), Duration::from_secs(5));

    send(&mut stdin, "usinewgame");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let lines = recv_until(&rx, |l| l.starts_with("bestmove"), Duration::from_secs(5));
    assert!(
        lines.iter().any(|l| l.starts_with("bestmove ")),
        "follow-up search after usinewgame must return a move; saw: {lines:?}"
    );

    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[test]
fn multipv_emits_numbered_info_lines() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "setoption name MultiPV value 2");
    send(&mut stdin, "isready");
    recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let lines = recv_until(&rx, |l| l.starts_with("bestmove"), Duration::from_secs(5));
    assert!(
        lines.iter().any(|l| l.starts_with("info multipv 1 ")),
        "MultiPV=2 must emit a numbered first variation; saw: {lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.starts_with("info multipv 2 ")),
        "MultiPV=2 must emit a numbered second variation; saw: {lines:?}"
    );
    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[cfg(feature = "opening-book")]
#[test]
fn usinewgame_resets_book_ply_tracking() {
    let book_path = std::env::temp_dir().join(format!(
        "sekirei_test_book_reset_{}-{}.jsonl",
        std::process::id(),
        TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let book = r#"{"state":"lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1","actions":[{"action":"7g7f","count":10,"weighted_count":10.0,"success_rate":0.5,"mean_score":0.5,"prior":0.9,"confidence":0.9}]}"#;
    std::fs::write(&book_path, book).expect("failed to write test book");

    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        &format!("setoption name BookFile value {}", book_path.display()),
    );
    send(&mut stdin, "setoption name BookMaxPly value 1");
    send(&mut stdin, "setoption name BookMinConfidence value 0.25");
    send(&mut stdin, "setoption name UseBook value true");
    send(&mut stdin, "isready");
    recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));

    // At ply 1 the strict BookMaxPly=1 boundary excludes the book.
    send(&mut stdin, "position startpos moves 7g7f");
    send(&mut stdin, "go depth 1");
    let first = recv_until(&rx, |l| l.starts_with("bestmove"), Duration::from_secs(5));
    assert!(!first.iter().any(|l| l == "info string book move"));

    // A new game must restore ply 0 so the same book can be used again.
    send(&mut stdin, "usinewgame");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let second = recv_until(&rx, |l| l.starts_with("bestmove"), Duration::from_secs(5));
    assert!(second.iter().any(|l| l == "info string book move"));
    assert!(second.iter().any(|l| l == "bestmove 7g7f"));

    send(&mut stdin, "quit");
    let _ = child.wait();
    let _ = std::fs::remove_file(book_path);
}

#[cfg(feature = "opening-book")]
#[test]
fn bookfile_path_with_spaces_is_loaded_after_setoption() {
    let book_path = std::env::temp_dir().join(format!(
        "sekirei test book spaces {}-{}.jsonl",
        std::process::id(),
        TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let book = r#"{"state":"lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1","actions":[{"action":"7g7f","count":10,"weighted_count":10.0,"success_rate":0.5,"mean_score":0.5,"prior":0.9,"confidence":0.9}]}"#;
    std::fs::write(&book_path, book).expect("failed to write test book");

    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_until(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        &format!("setoption name BookFile value {}", book_path.display()),
    );
    send(&mut stdin, "setoption name UseBook value true");
    send(&mut stdin, "isready");
    let ready = recv_until(&rx, |l| l == "readyok", Duration::from_secs(5));
    assert!(
        ready.iter().any(|l| l.contains("opening book loaded")),
        "BookFile paths with spaces must be loaded as one value; saw: {ready:?}"
    );
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 1");
    let lines = recv_until(&rx, |l| l.starts_with("bestmove"), Duration::from_secs(5));
    assert!(lines.iter().any(|l| l == "bestmove 7g7f"));

    send(&mut stdin, "quit");
    let _ = child.wait();
    let _ = std::fs::remove_file(book_path);
}

#[cfg(feature = "opening-book")]
#[test]
fn book_respects_perpetual_check_losses_and_completed_repetition() {
    use sekirei_core::sfen::{board_to_sfen, parse_position_cmd};

    let directory = tempfile::tempdir().unwrap();
    let book_file = directory.path().join("book.jsonl");
    let log_file = directory.path().join("book-log.jsonl");
    let initial = "4k4/4R4/9/9/9/9/9/9/K8 w - 1";
    let prefix = "5a4a 5b4b 4a5a 4b5b 5a4a 5b4b 4a5a 4b5b 5a4a 5b4b 4a5a";
    let before = format!("sfen {initial} moves {prefix}");
    let terminal = format!("{before} 4b5b");
    let row = |position: &str, actions: &[(&str, f64)]| {
        let board = parse_position_cmd(position).unwrap();
        serde_json::json!({
            "state": board_to_sfen(&board),
            "actions": actions.iter().map(|(action, prior)| serde_json::json!({
                "action": action,
                "count": 40,
                "weighted_count": 40.0,
                "success_rate": 0.5,
                "mean_score": 0.5,
                "prior": prior,
                "confidence": 0.8
            })).collect::<Vec<_>>()
        })
    };
    let contents = format!(
        "{}\n{}\n",
        row(&before, &[("4b5b", 0.8), ("4b4c", 0.2)]),
        row(&terminal, &[("5a4a", 1.0)])
    );
    std::fs::write(&book_file, contents).unwrap();

    let (mut child, rx, mut stdin) = spawn_engine();
    for command in [
        format!("setoption name BookFile value {}", book_file.display()),
        "setoption name UseBook value true".into(),
        "isready".into(),
    ] {
        send(&mut stdin, &command);
    }
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(10));

    for record in [false, true] {
        if record {
            send(
                &mut stdin,
                &format!(
                    "setoption name BookDecisionLog value {}",
                    log_file.display()
                ),
            );
        }
        send(&mut stdin, &format!("position {before}"));
        send(&mut stdin, "go depth 1");
        let result = recv_until(
            &rx,
            |line| line.starts_with("bestmove "),
            Duration::from_secs(10),
        );
        assert!(result.iter().any(|line| line == "info string book move"));
        assert_eq!(result.last().map(String::as_str), Some("bestmove 4b4c"));
    }

    send(&mut stdin, &format!("position {terminal}"));
    send(&mut stdin, "go depth 1");
    let result = recv_until(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(10),
    );
    assert!(result.iter().all(|line| line != "info string book move"));
    assert!(
        result
            .iter()
            .any(|line| line.starts_with("info depth 0 score mate 1 ")),
        "{result:?}"
    );
    send(&mut stdin, "quit");
    assert!(child.wait().unwrap().success());

    let records: Vec<serde_json::Value> = std::fs::read_to_string(log_file)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["selected_action"], "4b4c");
    assert_eq!(records[0]["candidates"][0]["perpetual_check_loss"], true);
    assert_eq!(records[1]["action_source"], "search");
    assert_eq!(records[1]["fallback_reason"], "terminal_repetition");
}
