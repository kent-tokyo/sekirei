//! Drives the `sekirei-mcp` binary over stdio with a scripted USI engine.
#![cfg(unix)]

use std::io::Write;
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_sekirei-mcp");
const ENGINE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fake_usi.sh");
/// Black mates by dropping the gold on 5b.
const MATE: &str = "4k4/9/4P4/9/9/9/9/9/4K4 b G 1";
/// Black to move and already mated.
const MATED: &str = "4k4/9/9/9/9/9/4p4/4g4/4K4 b - 1";

fn run(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(BIN)
        .args(args)
        .env("SEKIREI_ENGINE", ENGINE)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // A run that stops at the arguments may close its input first.
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    child.wait_with_output().unwrap()
}

fn replies(args: &[&str], requests: &[Value]) -> Vec<Value> {
    let input: String = requests.iter().map(|r| format!("{r}\n")).collect();
    let output = run(args, &input);
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn call(id: u64, tool: &str, arguments: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments}})
}

/// The tool results of `calls`, in order.
fn results(args: &[&str], calls: &[(&str, Value)]) -> Vec<Value> {
    let requests: Vec<Value> = calls
        .iter()
        .zip(1..)
        .map(|((tool, arguments), id)| call(id, tool, arguments.clone()))
        .collect();
    replies(args, &requests)
        .into_iter()
        .map(|reply| reply["result"].clone())
        .collect()
}

#[test]
fn answers_the_protocol_methods() {
    let out = replies(
        &[],
        &[
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"}}),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
            json!({"jsonrpc": "2.0", "id": 4, "method": "nothing"}),
            json!({"jsonrpc": "2.0", "id": 5}),
            json!({"jsonrpc": "2.0", "id": 6, "result": {}}),
            json!([]),
            call(7, "nothing", json!({})),
            call(8, "legal_moves", json!(1)),
            json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call"}),
        ],
    );
    let codes: Vec<i64> = out
        .iter()
        .map(|r| r["error"]["code"].as_i64().unwrap_or(0))
        .collect();
    assert_eq!(
        codes,
        [0, 0, 0, -32601, -32600, -32600, -32602, -32602, -32602]
    );
    assert_eq!(out[0]["result"]["protocolVersion"], "2025-06-18");

    let output = run(&[], "not json\n\n");
    assert!(String::from_utf8_lossy(&output.stdout).contains("-32700"));
}

#[test]
fn runs_the_tools() {
    let out = results(
        &["--max-time-ms", "200", "--option", "MultiPV=1"],
        &[
            ("legal_moves", json!({})),
            ("analyze_position", json!({"multipv": 2})),
            ("analyze_position", json!({"depth": 2, "nodes": 100})),
            ("analyze_position", json!({"position": MATED})),
            ("analyze_position", json!({"multipv": 0})),
            ("analyze_position", json!({"depth": 0})),
            ("analyze_position", json!({"movetime_ms": "1"})),
            ("solve_mate", json!({"position": MATE, "time_ms": 100})),
            ("engine_info", json!({})),
        ],
    );
    assert_eq!(out[0]["structuredContent"]["legal_move_count"], 30);
    let analysis = &out[1]["structuredContent"];
    assert_eq!(analysis["bestmove"], "7g7f");
    assert_eq!(analysis["ponder"], "3c3d");
    assert_eq!(analysis["lines"][0]["score"]["cp"], 7);
    assert_eq!(analysis["lines"][1]["multipv"], 2);
    assert_eq!(out[2]["structuredContent"]["go"], "depth 2 nodes 100");
    assert_eq!(out[3]["structuredContent"]["terminal"], "checkmated");
    for bad in &out[4..7] {
        assert_eq!(bad["isError"], true, "{bad}");
    }
    assert_eq!(out[7]["structuredContent"]["result"], "mate");
    assert_eq!(out[8]["structuredContent"]["id"]["name"], "Fake 1");
    assert_eq!(
        out[8]["structuredContent"]["startup_messages"],
        json!(["loading"])
    );
    assert_eq!(out[8]["structuredContent"]["evaluator"]["kind"], "unknown");
}

#[test]
fn starts_a_new_game_for_an_unrelated_position() {
    let analyze = |moves: &[&str]| ("analyze_position", json!({ "moves": moves }));
    let out = results(
        &[],
        &[
            analyze(&["7g7f"]),
            analyze(&["7g7f", "3c3d"]),
            analyze(&["2g2f"]),
        ],
    );
    // The fake engine reports how many `usinewgame` it has seen as nodes.
    let games: Vec<_> = out
        .iter()
        .map(|r| r["structuredContent"]["lines"][0]["nodes"].as_u64())
        .collect();
    assert_eq!(games, [Some(0), Some(0), Some(1)]);
}

#[test]
fn reports_other_mate_outcomes() {
    for (mode, expected) in [
        ("Mode=nomate", "no_mate"),
        ("Mode=timeout", "unknown"),
        ("Mode=unsupported", "not_implemented"),
    ] {
        let out = results(
            &["--option", mode],
            &[("solve_mate", json!({"position": MATE}))],
        );
        assert_eq!(out[0]["structuredContent"]["result"], expected);
    }
}

#[test]
fn stops_a_slow_engine_and_survives_a_crash() {
    let slow = results(
        &["--option", "Mode=silent", "--max-time-ms", "50"],
        &[("analyze_position", json!({"depth": 3}))],
    );
    assert_eq!(slow[0]["structuredContent"]["stopped_at_time_limit"], true);

    // Each call after the crash starts a new engine.
    let crashed = results(
        &["--option", "Mode=crash"],
        &[
            ("analyze_position", json!({})),
            ("solve_mate", json!({"position": MATE})),
        ],
    );
    assert!(crashed.iter().all(|r| r["isError"] == true), "{crashed:?}");

    let missing = results(
        &["--engine", "/no/such/engine"],
        &[("engine_info", json!({}))],
    );
    assert_eq!(missing[0]["isError"], true);
}

#[test]
fn checks_the_arguments() {
    for flag in ["--help", "--version"] {
        assert!(run(&[flag], "").status.success(), "{flag}");
    }
    for bad in [
        &["--engine"][..],
        &["--option", "x"],
        &["--option", "=x"],
        &["--max-time-ms", "0"],
        &["--unknown"],
    ] {
        assert_eq!(run(bad, "").status.code(), Some(2), "{bad:?}");
    }
}

/// Takes about 20 seconds: the server waits out its grace periods.
#[test]
fn stops_a_mate_search_and_kills_a_deaf_engine() {
    let stopped = results(
        &["--option", "Mode=silent"],
        &[("solve_mate", json!({"position": MATE, "time_ms": 1}))],
    );
    assert_eq!(stopped[0]["structuredContent"]["result"], "unknown");

    let killed = results(
        &["--option", "Mode=deaf", "--max-time-ms", "1"],
        &[
            ("analyze_position", json!({"depth": 3})),
            ("solve_mate", json!({"position": MATE})),
        ],
    );
    for reply in &killed {
        assert_eq!(reply["isError"], true, "{reply}");
        assert!(reply.to_string().contains("terminated"), "{reply}");
    }
}

#[test]
fn rejects_bad_positions() {
    let out = results(
        &[],
        &[
            ("legal_moves", json!({"position": 1})),
            ("legal_moves", json!({"position": "startpos\nquit"})),
            ("legal_moves", json!({"moves": ["7g7f 3c3d"]})),
            ("legal_moves", json!({"moves": 1})),
        ],
    );
    for reply in &out {
        assert_eq!(reply["isError"], true, "{reply}");
    }
    let played = results(
        &[],
        &[(
            "legal_moves",
            json!({"position": "startpos moves 7g7f", "moves": "3c3d"}),
        )],
    );
    assert_eq!(played[0]["structuredContent"]["side_to_move"], "sente");
}

#[test]
fn finds_the_engine_without_the_environment_variable() {
    // Next to the server binary if it has been built, else on PATH.
    let output = Command::new(BIN)
        .env_remove("SEKIREI_ENGINE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(output.status.success());
}
