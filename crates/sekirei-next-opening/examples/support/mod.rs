//! Shared by the study programs: inputs, games and the run manifest.

use std::path::Path;
use std::process::Command;

use sekirei_core::board::Board;
use sekirei_core::halfkp;
use sekirei_core::nnue::load_evaluator;
use sekirei_core::sfen::{PositionHistory, parse_position_cmd_with_history};

/// Recursive searches need more than the default stack.
pub const STACK: usize = 32 << 20;

pub fn position(moves: &[String]) -> (Board, PositionHistory) {
    let mut body = String::from("startpos");
    if !moves.is_empty() {
        body.push_str(" moves ");
        body.push_str(&moves.join(" "));
    }
    parse_position_cmd_with_history(&body).expect("legal game")
}

pub fn load_weights(path: &str) {
    load_evaluator(Path::new(path)).expect("load weights");
    assert!(halfkp::is_active(), "a HalfKP network is needed");
    halfkp::set_fv_scale(24).expect("FV_SCALE");
}

/// `--name value` after the positional arguments.
pub fn option(args: &[String], name: &str, default: u64) -> u64 {
    args.iter().position(|a| a == name).map_or(default, |i| {
        args.get(i + 1)
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("{name} needs a number"))
    })
}

pub fn command(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    output.status.success().then_some(text)
}

pub fn sha256(path: &str) -> Option<String> {
    command("shasum", &["-a", "256", path])
        .or_else(|| command("sha256sum", &[path]))
        .and_then(|line| line.split_whitespace().next().map(str::to_string))
}

/// What is needed to repeat a run, plus its own fields.
pub fn manifest(extra: serde_json::Value) -> serde_json::Value {
    let cpu = command("sysctl", &["-n", "machdep.cpu.brand_string"]).or_else(|| {
        let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let line = info.lines().find(|l| l.starts_with("model name"))?;
        Some(line.split_once(':')?.1.trim().to_string())
    });
    let mut manifest = serde_json::json!({
        "command": std::env::args().collect::<Vec<_>>(),
        "commit": command("git", &["rev-parse", "HEAD"]),
        "uncommitted": command("git", &["status", "--short"]),
        "rustc": command("rustc", &["--version"]),
        "os": std::env::consts::OS,
        "cpu": cpu,
        "build": if cfg!(debug_assertions) { "debug" } else { "release" },
        "features": "study (sekirei-core/tune)",
        "engine_threads": 1,
        "fv_scale": 24,
    });
    let fields = extra.as_object().expect("an object").clone();
    manifest.as_object_mut().unwrap().extend(fields);
    manifest
}

/// Run `work` for every index on `jobs` threads and return the results in order.
pub fn parallel<T: Send>(count: usize, jobs: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..jobs.max(1) {
            std::thread::Builder::new()
                .stack_size(STACK)
                .spawn_scoped(scope, || {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        let result = work(i);
                        results.lock().unwrap().push((i, result));
                    }
                })
                .expect("spawn worker");
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|&(i, _)| i);
    results.into_iter().map(|(_, result)| result).collect()
}
