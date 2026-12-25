//! Helpers for driving the `sekirei` USI binary from integration tests.
//! Each test binary uses its own subset.
#![allow(dead_code)]

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

pub type Engine = (Child, Receiver<String>, ChildStdin);

/// The engine binary with no evaluation file from the environment.
pub fn engine_command() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sekirei"));
    command.env("SEKIREI_EVAL_FILE", "none");
    command
}

/// Starts `command` with piped stdin and a thread that forwards stdout lines.
pub fn spawn(mut command: Command) -> Engine {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to spawn sekirei binary");
    let stdout = child.stdout.take().unwrap();
    let stdin = child.stdin.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    (child, rx, stdin)
}

pub fn spawn_engine() -> Engine {
    spawn(engine_command())
}

pub fn send(stdin: &mut ChildStdin, line: &str) {
    writeln!(stdin, "{line}").unwrap();
    stdin.flush().unwrap();
}

/// Collects lines up to and including the first one `pred` accepts.
pub fn recv_until(
    rx: &Receiver<String>,
    mut pred: impl FnMut(&str) -> bool,
    timeout: Duration,
) -> Vec<String> {
    let deadline = Instant::now() + timeout;
    let mut seen = Vec::new();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            panic!("timed out waiting for expected line; saw: {seen:?}");
        }
        match rx.recv_timeout(remaining) {
            Ok(line) => {
                let matched = pred(&line);
                seen.push(line);
                if matched {
                    return seen;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                panic!("timed out waiting for expected line; saw: {seen:?}")
            }
            Err(RecvTimeoutError::Disconnected) => {
                panic!("engine stdout closed before expected line arrived; saw: {seen:?}")
            }
        }
    }
}
