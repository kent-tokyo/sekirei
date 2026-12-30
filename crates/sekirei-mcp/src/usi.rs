//! A USI engine run as a child process.
//!
//! The MCP server drives the regular `sekirei` binary over USI rather than
//! linking the search itself, so it gets exactly the engine, options and
//! evaluation file that tournaments and matches use.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

/// How long `usi` may take to answer `usiok`.
const USI_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
/// How long `isready` may take (loading a network can be slow).
const READY_TIMEOUT: Duration = Duration::from_secs(180);
/// Time allowed after a `movetime` or mate budget before `stop` is sent.
pub const SEARCH_GRACE: Duration = Duration::from_secs(5);
/// Time allowed after `stop` before the engine is killed.
const STOP_GRACE: Duration = Duration::from_secs(10);

/// How to start the engine.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Path of the USI engine binary.
    pub path: PathBuf,
    /// `setoption` pairs sent once after the handshake.
    pub options: Vec<(String, String)>,
}

/// A running engine.
pub struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    /// `id` lines from the handshake (`name`, `author`, `version`).
    pub id: Map<String, Value>,
    /// `option` lines from the handshake, verbatim.
    pub options: Vec<String>,
    /// `info string` lines printed while the engine got ready the first
    /// time; they say which evaluation file was loaded.
    pub startup_messages: Vec<String>,
    multipv: u32,
    /// The position of the last search, whose results the engine remembers.
    previous: Option<String>,
}

/// Whether `position` is `previous` or the same game some moves later.
fn continues(position: &str, previous: &str) -> bool {
    position.strip_prefix(previous).is_some_and(|rest| {
        rest.is_empty()
            || (previous.contains(" moves ") && rest.starts_with(' '))
            || rest.starts_with(" moves ")
    })
}

/// One `info` line with a principal variation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InfoLine {
    pub multipv: u32,
    pub depth: Option<u32>,
    pub seldepth: Option<u32>,
    /// `("cp", n)` or `("mate", n)`; mate without a number is `+1`/`-1`.
    pub score: Option<(&'static str, i64)>,
    pub bound: Option<&'static str>,
    pub nodes: Option<u64>,
    pub nps: Option<u64>,
    pub time_ms: Option<u64>,
    pub pv: Vec<String>,
}

impl InfoLine {
    pub fn to_json(&self) -> Value {
        let score = self.score.map(|(kind, value)| match kind {
            "cp" => json!({"cp": value}),
            _ => json!({"mate": value}),
        });
        json!({
            "multipv": self.multipv,
            "depth": self.depth,
            "seldepth": self.seldepth,
            "score": score,
            "bound": self.bound,
            "nodes": self.nodes,
            "nps": self.nps,
            "time_ms": self.time_ms,
            "pv": self.pv,
        })
    }
}

/// Parse a USI `info` line. Lines without `pv` (and `info string`) give `None`.
pub fn parse_info(line: &str) -> Option<InfoLine> {
    let mut tokens = line.split_whitespace();
    if tokens.next() != Some("info") {
        return None;
    }
    let tokens: Vec<&str> = tokens.collect();
    let mut info = InfoLine {
        multipv: 1,
        ..InfoLine::default()
    };
    let mut i = 0;
    let num = |i: usize| tokens.get(i).and_then(|t| t.parse::<u64>().ok());
    while i < tokens.len() {
        match tokens[i] {
            "string" => return None,
            "depth" => {
                info.depth = num(i + 1).map(|v| v as u32);
                i += 1;
            }
            "seldepth" => {
                info.seldepth = num(i + 1).map(|v| v as u32);
                i += 1;
            }
            "multipv" => {
                info.multipv = num(i + 1).map_or(1, |v| v as u32);
                i += 1;
            }
            "nodes" => {
                info.nodes = num(i + 1);
                i += 1;
            }
            "nps" => {
                info.nps = num(i + 1);
                i += 1;
            }
            "time" => {
                info.time_ms = num(i + 1);
                i += 1;
            }
            "score" => {
                let kind = tokens.get(i + 1).copied();
                let raw = tokens.get(i + 2).copied().unwrap_or("");
                info.score = match kind {
                    Some("cp") => raw.parse().ok().map(|v| ("cp", v)),
                    Some("mate") => match raw {
                        "+" => Some(("mate", 1)),
                        "-" => Some(("mate", -1)),
                        _ => raw
                            .trim_start_matches('+')
                            .parse()
                            .ok()
                            .map(|v| ("mate", v)),
                    },
                    _ => None,
                };
                i += 2;
            }
            "lowerbound" => info.bound = Some("lower"),
            "upperbound" => info.bound = Some("upper"),
            "pv" => {
                info.pv = tokens[i + 1..].iter().map(|s| s.to_string()).collect();
                break;
            }
            _ => {}
        }
        i += 1;
    }
    (!info.pv.is_empty()).then_some(info)
}

/// What an engine evaluates with, read from the `info string` texts it
/// printed at start-up: `nnue` with the file, `material`, or `unknown`
/// (engines other than Sekirei).
pub fn evaluator_from(messages: &[String]) -> Value {
    for text in messages {
        if let Some(path) = text.strip_prefix("NNUE weights loaded from ") {
            return json!({"kind": "nnue", "file": path});
        }
        if text.starts_with("evaluator material") {
            return json!({"kind": "material", "file": null});
        }
    }
    json!({"kind": "unknown", "file": null})
}

/// Result of a normal search.
pub struct SearchResult {
    pub bestmove: String,
    pub ponder: Option<String>,
    /// Last info line per MultiPV rank, ordered by rank.
    pub lines: Vec<InfoLine>,
    pub stopped_by_server: bool,
}

/// Result of `go mate`.
pub enum MateResult {
    Mate(Vec<String>),
    NoMate,
    Timeout,
    NotImplemented,
}

impl Engine {
    /// Start the engine, run the USI handshake, send options and wait for `readyok`.
    pub fn start(config: &EngineConfig) -> Result<Engine, String> {
        let mut command = Command::new(&config.path);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        // A client such as Claude Desktop starts this server without a
        // console; without this flag Windows would open a console window
        // for the engine.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = command
            .spawn()
            .map_err(|e| format!("cannot start engine {}: {e}", config.path.display()))?;
        let stdin = child.stdin.take().ok_or("engine stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("engine stdout unavailable")?;
        let (tx, rx) = channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut engine = Engine {
            child,
            stdin,
            lines: rx,
            id: Map::new(),
            options: Vec::new(),
            startup_messages: Vec::new(),
            multipv: 1,
            previous: None,
        };
        engine.send("usi")?;
        let deadline = Instant::now() + USI_HANDSHAKE_TIMEOUT;
        loop {
            let line = engine
                .recv_until(deadline)?
                .ok_or("engine did not answer usi")?;
            if line == "usiok" {
                break;
            }
            if let Some(rest) = line.strip_prefix("id ") {
                let (key, value) = rest.split_once(' ').unwrap_or((rest, ""));
                engine
                    .id
                    .insert(key.to_string(), Value::String(value.to_string()));
            } else if line.starts_with("option ") {
                engine.options.push(line);
            }
        }
        for (name, value) in &config.options {
            engine.send(&format!("setoption name {name} value {value}"))?;
            if name.eq_ignore_ascii_case("MultiPV") {
                engine.multipv = value.parse().unwrap_or(1);
            }
        }
        engine.startup_messages = engine.wait_ready()?;
        Ok(engine)
    }

    fn send(&mut self, command: &str) -> Result<(), String> {
        writeln!(self.stdin, "{command}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("engine closed its input: {e}"))
    }

    /// Next line before `deadline`; `Ok(None)` on timeout.
    fn recv_until(&mut self, deadline: Instant) -> Result<Option<String>, String> {
        let wait = deadline.saturating_duration_since(Instant::now());
        match self.lines.recv_timeout(wait) {
            Ok(line) => Ok(Some(line.trim_end().to_string())),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err("engine exited".into()),
        }
    }

    /// Send `isready` and wait for `readyok`; returns the `info string`
    /// texts printed meanwhile.
    fn wait_ready(&mut self) -> Result<Vec<String>, String> {
        self.send("isready")?;
        let deadline = Instant::now() + READY_TIMEOUT;
        let mut messages = Vec::new();
        loop {
            match self.recv_until(deadline)? {
                Some(line) if line == "readyok" => return Ok(messages),
                Some(line) => {
                    if let Some(text) = line.strip_prefix("info string ") {
                        messages.push(text.to_string());
                    }
                }
                None => return Err("engine did not answer isready".into()),
            }
        }
    }

    /// What the engine evaluates with; see [`evaluator_from`].
    pub fn evaluator(&self) -> Value {
        evaluator_from(&self.startup_messages)
    }

    /// True while the child process is still running.
    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn set_multipv(&mut self, multipv: u32) -> Result<(), String> {
        if multipv != self.multipv {
            self.send(&format!("setoption name MultiPV value {multipv}"))?;
            self.multipv = multipv;
        }
        Ok(())
    }

    /// Search `position_body` with the given `go` arguments.
    ///
    /// `stop_after` bounds the search even when the `go` arguments do not
    /// (depth or node limits): when it passes, the server sends `stop`.
    pub fn search(
        &mut self,
        position_body: &str,
        go_args: &str,
        multipv: u32,
        stop_after: Duration,
    ) -> Result<SearchResult, String> {
        self.set_multipv(multipv)?;
        // An unrelated position must not be judged with what the engine
        // learned from the one before.
        if let Some(previous) = self.previous.replace(position_body.to_string())
            && !continues(position_body, &previous)
        {
            self.send("usinewgame")?;
        }
        self.wait_ready()?;
        self.send(&format!("position {position_body}"))?;
        self.send(&format!("go {go_args}"))?;
        let mut stop_at = Some(Instant::now() + stop_after);
        let mut kill_at = None;
        let mut stopped_by_server = false;
        let mut lines: Vec<InfoLine> = Vec::new();
        loop {
            let deadline = stop_at.or(kill_at).expect("one deadline is set");
            match self.recv_until(deadline)? {
                Some(line) => {
                    if let Some(rest) = line.strip_prefix("bestmove") {
                        let mut tokens = rest.split_whitespace();
                        let bestmove = tokens.next().unwrap_or("resign").to_string();
                        let ponder = match (tokens.next(), tokens.next()) {
                            (Some("ponder"), Some(m)) => Some(m.to_string()),
                            _ => None,
                        };
                        lines.sort_by_key(|l| l.multipv);
                        return Ok(SearchResult {
                            bestmove,
                            ponder,
                            lines,
                            stopped_by_server,
                        });
                    }
                    if let Some(info) = parse_info(&line) {
                        match lines.iter_mut().find(|l| l.multipv == info.multipv) {
                            Some(slot) => *slot = info,
                            None => lines.push(info),
                        }
                    }
                }
                None if stop_at.is_some() => {
                    self.send("stop")?;
                    stopped_by_server = true;
                    stop_at = None;
                    kill_at = Some(Instant::now() + STOP_GRACE);
                }
                None => {
                    let _ = self.child.kill();
                    return Err("engine did not stop; it was terminated".into());
                }
            }
        }
    }

    /// Run `go mate <ms>` on `position_body`.
    pub fn mate(&mut self, position_body: &str, time_ms: u64) -> Result<MateResult, String> {
        self.wait_ready()?;
        self.send(&format!("position {position_body}"))?;
        self.send(&format!("go mate {time_ms}"))?;
        let mut stop_at = Some(Instant::now() + Duration::from_millis(time_ms) + SEARCH_GRACE);
        let mut kill_at = None;
        loop {
            let deadline = stop_at.or(kill_at).expect("one deadline is set");
            match self.recv_until(deadline)? {
                Some(line) => {
                    if let Some(rest) = line.strip_prefix("checkmate") {
                        let rest = rest.trim();
                        return Ok(match rest {
                            "nomate" => MateResult::NoMate,
                            "timeout" => MateResult::Timeout,
                            "notimplemented" => MateResult::NotImplemented,
                            _ => MateResult::Mate(
                                rest.split_whitespace().map(str::to_string).collect(),
                            ),
                        });
                    }
                }
                None if stop_at.is_some() => {
                    self.send("stop")?;
                    stop_at = None;
                    kill_at = Some(Instant::now() + STOP_GRACE);
                }
                None => {
                    let _ = self.child.kill();
                    return Err("engine did not stop; it was terminated".into());
                }
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if !matches!(self.child.try_wait(), Ok(None)) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_same_game_continues() {
        let one = "startpos moves 7g7f";
        assert!(continues("startpos", "startpos"));
        assert!(continues(one, "startpos"));
        assert!(continues("startpos moves 7g7f 3c3d", one));
        assert!(!continues("startpos", one));
        assert!(!continues("startpos moves 2g2f", one));
        assert!(!continues("startpos moves 7g7f+", one));
        assert!(!continues("sfen 9/9 b - 1", "startpos"));
    }

    #[test]
    fn reads_the_evaluator_from_startup_messages() {
        let msgs = |m: &[&str]| m.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let nnue = evaluator_from(&msgs(&[
            "default EvalFile /x/nn.bin",
            "NNUE weights loaded from /x/nn.bin",
        ]));
        assert_eq!(nnue, json!({"kind": "nnue", "file": "/x/nn.bin"}));
        let material = evaluator_from(&msgs(&["evaluator material: no EvalFile"]));
        assert_eq!(material["kind"], "material");
        assert_eq!(evaluator_from(&msgs(&["loading"]))["kind"], "unknown");
    }

    #[test]
    fn parses_cp_line_without_multipv() {
        let info = parse_info(
            "info depth 12 score cp 35 nodes 1000 nps 5000 time 200 hashfull 1 pv 7g7f 3c3d",
        )
        .unwrap();
        assert_eq!(info.multipv, 1);
        assert_eq!(info.depth, Some(12));
        assert_eq!(info.score, Some(("cp", 35)));
        assert_eq!(info.nodes, Some(1000));
        assert_eq!(info.time_ms, Some(200));
        assert_eq!(info.pv, vec!["7g7f", "3c3d"]);
    }

    #[test]
    fn parses_mate_and_bounds() {
        let info = parse_info("info multipv 2 depth 3 score mate -4 upperbound pv 5a4b").unwrap();
        assert_eq!(info.multipv, 2);
        assert_eq!(info.score, Some(("mate", -4)));
        assert_eq!(info.bound, Some("upper"));
        let info = parse_info("info depth 0 score mate + nodes 1 pv G*5b").unwrap();
        assert_eq!(info.score, Some(("mate", 1)));
    }

    #[test]
    fn ignores_strings_and_lines_without_pv() {
        assert!(parse_info("info string hello pv 7g7f").is_none());
        assert!(parse_info("info depth 0 nodes 10 nps 10 time 1 hashfull 0").is_none());
        assert!(parse_info("bestmove 7g7f").is_none());
    }
}
