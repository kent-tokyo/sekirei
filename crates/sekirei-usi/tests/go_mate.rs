//! `go mate` keeps proven mate, proven no-mate and an undecided search apart.
//!
//! Each case waits for the `checkmate` reply before sending the next
//! command, so the test depends on program order, not on timing.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

fn spawn_engine() -> (Child, Receiver<String>, ChildStdin) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sekirei"))
        .env("SEKIREI_EVAL_FILE", "none")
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

fn send(stdin: &mut ChildStdin, line: &str) {
    writeln!(stdin, "{line}").unwrap();
    stdin.flush().unwrap();
}

/// Return the `info string mate ...` line and the `checkmate ...` line.
fn wait_checkmate(rx: &Receiver<String>) -> (String, String) {
    let mut info = String::new();
    loop {
        let line = rx
            .recv_timeout(Duration::from_secs(60))
            .expect("engine did not answer go mate");
        assert!(
            !line.starts_with("bestmove"),
            "go mate must not answer bestmove"
        );
        if line.starts_with("info string mate ") {
            info = line;
        } else if line.starts_with("checkmate") {
            return (info, line);
        }
    }
}

#[test]
fn go_mate_reports_mate_nomate_and_timeout_separately() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    send(&mut stdin, "isready");

    // Mate in 3 (Generated Tsume-Shogi v5 test split, CC BY 4.0).
    send(
        &mut stdin,
        "position sfen 9/9/9/9/9/3+PB4/3gkS3/9/2+R6 b rb3g3s4n4l17p 1",
    );
    send(&mut stdin, "go mate 10000");
    let (info, reply) = wait_checkmate(&rx);
    assert_eq!(reply, "checkmate 6f6g 5g4h G*3h");
    assert!(info.contains("outcome mate"), "{info}");

    // No check exists at all: a completed search proves no mate.
    send(&mut stdin, "position sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1");
    send(&mut stdin, "go mate infinite");
    let (info, reply) = wait_checkmate(&rx);
    assert_eq!(reply, "checkmate nomate");
    assert!(info.contains("outcome no_mate"), "{info}");

    // A position rich in checks: `stop` must yield timeout, never nomate.
    send(
        &mut stdin,
        "position sfen 1r5k1/9/9/9/9/9/9/9/K8 b 2G2S2N2L9Prb2g2s2n2l9p 1",
    );
    send(&mut stdin, "go mate infinite");
    std::thread::sleep(Duration::from_millis(100));
    send(&mut stdin, "stop");
    let (info, reply) = wait_checkmate(&rx);
    assert_eq!(reply, "checkmate timeout");
    assert!(info.contains("outcome unknown stop stopped"), "{info}");

    // The same position under a short time limit is a deadline, not nomate.
    send(&mut stdin, "go mate 20");
    let (info, reply) = wait_checkmate(&rx);
    assert_eq!(reply, "checkmate timeout");
    assert!(info.contains("outcome unknown stop deadline"), "{info}");

    send(&mut stdin, "quit");
    child.wait().unwrap();
}
