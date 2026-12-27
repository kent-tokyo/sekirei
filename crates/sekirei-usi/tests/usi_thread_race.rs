//! Regression test for the USI search-thread race (stale `bestmove`), fixed in
//! v0.2.2: "USI search thread race: JoinHandle now stored and joined on
//! stop/usinewgame/go/quit; prevents stale bestmove output."
//!
//! `stop` must block until the in-flight search thread has fully finished and
//! printed its `bestmove` before the main loop answers the next command.
//! Commands that replace or terminate the current question (`position`,
//! `usinewgame`, `quit`, and stdin EOF) instead invalidate that response before
//! joining. These tests verify both contracts by program order rather than a
//! timing threshold.

mod common;
use common::{recv_until, send, spawn_engine};
use std::process::Child;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

fn wait_for_child_exit(child: &mut Child, timeout: Duration, context: &str) {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().expect("failed to poll engine") {
            assert!(status.success(), "engine exited unsuccessfully: {status}");
            return;
        }
        assert!(Instant::now() < deadline, "{context}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn assert_no_late_bestmove(rx: &Receiver<String>, context: &str) {
    // stdout closes with the child, but give the reader thread a moment to
    // forward the final buffered lines into the channel.
    std::thread::sleep(Duration::from_millis(20));
    let lines: Vec<_> = rx.try_iter().collect();
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "{context}: {lines:?}"
    );
}

fn recv_line_matching(
    rx: &Receiver<String>,
    mut pred: impl FnMut(&str) -> bool,
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            panic!("timed out waiting for expected line");
        }
        match rx.recv_timeout(remaining) {
            Ok(line) if pred(&line) => return,
            Ok(_) => continue,
            Err(_) => panic!("engine stdout closed before expected line arrived"),
        }
    }
}

#[test]
fn stop_flushes_bestmove_before_answering_the_next_command() {
    stop_flushes_bestmove_before_answering_next_command(None, "position startpos");
}

#[test]
fn lazy_smp_stop_flushes_bestmove_before_answering_next_command() {
    stop_flushes_bestmove_before_answering_next_command(Some("LazySMP"), "position startpos");
}

#[test]
fn history_replayed_stop_flushes_bestmove_before_readyok() {
    // A rescued CSA prefix with a capture, replayed from its original
    // non-starting SFEN. This pins the same stop/join ordering after the
    // history-aware position path, rather than only after `startpos`.
    stop_flushes_bestmove_before_answering_next_command(
        None,
        "position sfen lnsg1gsnl/5k3/p1pppp1pp/6p2/9/1P4P2/P1PPPP1PP/2G1KG1S1/L+rS4NL w Brbnp 22 moves 8i9i 9g9f",
    );
}

#[test]
fn infinite_search_answers_repeated_isready_without_stopping() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go infinite");
    std::thread::sleep(Duration::from_millis(50));

    for _ in 0..2 {
        send(&mut stdin, "isready");
        let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
        assert!(
            lines.iter().all(|line| !line.starts_with("bestmove ")),
            "isready stopped an infinite search or leaked bestmove: {lines:?}"
        );
    }

    send(&mut stdin, "stop");
    recv_line_matching(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    send(&mut stdin, "quit");
    let status = child
        .wait()
        .expect("failed to wait for infinite-ready test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn entering_king_infinite_waits_for_stop_and_emits_win_once() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        "setoption name EnteringKingRule value CSARule27",
    );
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    // Existing rule-conformance position: Black has 28 points and at least
    // ten other pieces in White's camp.
    send(
        &mut stdin,
        "position sfen K1RPBPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 b - 1",
    );
    send(&mut stdin, "go infinite");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "declaration leaked before stop: {lines:?}"
    );

    send(&mut stdin, "stop");
    recv_line_matching(&rx, |line| line == "bestmove win", Duration::from_secs(5));
    send(&mut stdin, "stop");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "duplicate declaration: {lines:?}"
    );

    send(&mut stdin, "quit");
    wait_for_child_exit(
        &mut child,
        Duration::from_secs(5),
        "declaration engine did not exit",
    );
}

#[test]
fn entering_king_ponder_infinite_waits_after_ponderhit() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(
        &mut stdin,
        "setoption name EnteringKingRule value CSARule27",
    );
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    send(
        &mut stdin,
        "position sfen K1RPBPPP1/1GPGPSPS1/1NPNPLPL1/9/4k4/9/9/9/9 b - 1",
    );
    send(&mut stdin, "go ponder infinite");
    send(&mut stdin, "ponderhit");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "infinite ponder leaked: {lines:?}"
    );

    send(&mut stdin, "stop");
    recv_line_matching(&rx, |line| line == "bestmove win", Duration::from_secs(5));
    send(&mut stdin, "quit");
    wait_for_child_exit(
        &mut child,
        Duration::from_secs(5),
        "ponder declaration engine did not exit",
    );
}

#[test]
fn ponder_isready_then_ponderhit_keeps_one_search_response() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name SearchMode value LazySMP");
    send(&mut stdin, "setoption name Threads value 2");
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position startpos");
    send(
        &mut stdin,
        "go ponder btime 600000 wtime 600000 binc 2000 winc 2000",
    );
    std::thread::sleep(Duration::from_millis(50));
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "isready published a ponder result: {lines:?}"
    );

    send(&mut stdin, "ponderhit");
    std::thread::sleep(Duration::from_millis(50));
    send(&mut stdin, "stop");
    recv_line_matching(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    send(&mut stdin, "isready");
    let after_stop = recv_until(&rx, |line| line == "readyok", Duration::from_secs(5));
    assert!(
        after_stop.iter().all(|line| !line.starts_with("bestmove ")),
        "ponderhit/stop produced a duplicate bestmove: {after_stop:?}"
    );

    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for ponder-ready test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn ponder_stop_then_new_position_has_one_fresh_bestmove() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |l| l == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go ponder btime 600000 wtime 600000");
    std::thread::sleep(Duration::from_millis(50));
    send(&mut stdin, "stop");
    recv_line_matching(&rx, |l| l.starts_with("bestmove "), Duration::from_secs(5));

    // The second position must not inherit the ponder search's root, abort
    // state, or a stale exact TT answer. The invariant checker also verifies
    // that the emitted move is legal for this new position.
    send(&mut stdin, "position startpos moves 7g7f");
    send(&mut stdin, "go depth 1");
    recv_line_matching(&rx, |l| l.starts_with("bestmove "), Duration::from_secs(5));

    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for ponder reset test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn position_discards_an_inflight_normal_search_without_stale_bestmove() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go infinite");
    std::thread::sleep(Duration::from_millis(50));
    send(&mut stdin, "position startpos moves 7g7f");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(10));
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "position accepted a new board but old search still published bestmove: {lines:?}"
    );

    send(&mut stdin, "go depth 1");
    recv_line_matching(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for generation test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn malformed_position_fails_closed_and_discards_the_inflight_search() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go infinite");
    std::thread::sleep(Duration::from_millis(50));

    // Even though the replacement is malformed, command arrival invalidates
    // the old question. A later stop must not publish a move for startpos.
    send(&mut stdin, "position sfen invalid");
    send(&mut stdin, "stop");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(10));
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "malformed position left the old search alive: {lines:?}"
    );

    // The last valid board remains usable after the rejected command.
    send(&mut stdin, "go depth 1");
    recv_line_matching(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    send(&mut stdin, "quit");
    let status = child
        .wait()
        .expect("failed to wait for malformed-position test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn position_discards_a_completed_ponder_result() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go ponder infinite");
    std::thread::sleep(Duration::from_millis(50));
    send(&mut stdin, "position startpos moves 7g7f");
    send(&mut stdin, "stop");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(10));
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "position leaked a ponder result into the replacement position: {lines:?}"
    );

    send(&mut stdin, "go depth 1");
    recv_line_matching(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    send(&mut stdin, "quit");
    let status = child
        .wait()
        .expect("failed to wait for ponder generation test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn ponderhit_publishes_a_completed_forced_mate_exactly_once() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position sfen k8/2K6/9/9/4R4/9/9/9/9 b - 1");
    send(&mut stdin, "go ponder depth 1");
    std::thread::sleep(Duration::from_millis(250));
    send(&mut stdin, "ponderhit");
    recv_line_matching(
        &rx,
        |line| line.starts_with("bestmove ") && !line.ends_with("resign"),
        Duration::from_secs(5),
    );
    std::thread::sleep(Duration::from_millis(50));
    let late: Vec<_> = rx.try_iter().collect();
    assert!(
        late.iter().all(|line| !line.starts_with("bestmove ")),
        "completed ponder result was published more than once: {late:?}"
    );

    send(&mut stdin, "quit");
    let status = child
        .wait()
        .expect("failed to wait for completed ponder test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn usinewgame_discards_an_inflight_ponder_result() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |line| line == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |line| line == "readyok", Duration::from_secs(5));

    send(&mut stdin, "position startpos");
    send(&mut stdin, "go ponder infinite");
    std::thread::sleep(Duration::from_millis(50));
    send(&mut stdin, "usinewgame");

    // A later stop belongs to the new game and must not publish the aborted
    // ponder result retained by the previous one.
    send(&mut stdin, "stop");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(10));
    assert!(
        lines.iter().all(|line| !line.starts_with("bestmove ")),
        "usinewgame leaked a ponder result from the previous game: {lines:?}"
    );

    send(&mut stdin, "go depth 1");
    recv_line_matching(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(5),
    );
    send(&mut stdin, "quit");
    let status = child
        .wait()
        .expect("failed to wait for usinewgame ponder-reset test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn dfpn_stop_flushes_bestmove_before_answering_next_command() {
    stop_flushes_bestmove_before_answering_next_command(Some("Dfpn"), "position startpos");
}

#[test]
fn shared_mcts_stop_flushes_bestmove_before_answering_next_command() {
    stop_flushes_bestmove_before_answering_next_command(Some("SharedMcts"), "position startpos");
}

#[test]
fn lazy_smp_quit_joins_without_publishing_an_inflight_search() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name SearchMode value LazySMP");
    send(&mut stdin, "setoption name Threads value 2");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go btime 600000 wtime 600000");
    std::thread::sleep(Duration::from_millis(150));
    send(&mut stdin, "quit");

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = child.try_wait().expect("failed to poll engine") {
            assert!(status.success(), "engine exited unsuccessfully: {status}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "quit did not join the Lazy SMP search"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_no_late_bestmove(&rx, "quit published a Lazy SMP bestmove");
}

#[test]
fn speculative_quit_joins_without_publishing_an_inflight_search() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    send(&mut stdin, "setoption name SearchMode value Speculative");
    send(&mut stdin, "setoption name SpecTopN value 3");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go btime 600000 wtime 600000");
    std::thread::sleep(Duration::from_millis(150));
    send(&mut stdin, "quit");

    wait_for_child_exit(
        &mut child,
        Duration::from_secs(10),
        "quit did not join the speculative search",
    );
    assert_no_late_bestmove(&rx, "quit published a speculative bestmove");
}

#[test]
fn stdin_eof_joins_without_publishing_inflight_multi_thread_search() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    send(&mut stdin, "setoption name SearchMode value LazySMP");
    send(&mut stdin, "setoption name Threads value 2");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go btime 600000 wtime 600000");
    std::thread::sleep(Duration::from_millis(150));
    drop(stdin);

    wait_for_child_exit(
        &mut child,
        Duration::from_secs(10),
        "stdin EOF did not join the Lazy SMP search",
    );
    assert_no_late_bestmove(&rx, "stdin EOF published a Lazy SMP bestmove");
}

#[test]
fn shared_mcts_quit_joins_without_publishing_an_inflight_search() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    send(&mut stdin, "setoption name SearchMode value SharedMcts");
    send(&mut stdin, "position startpos");
    // Shared MCTS defaults to only 128 simulations and can legitimately
    // finish before `quit`, especially in release builds. A large explicit
    // budget keeps this test on the in-flight shutdown path.
    send(&mut stdin, "go nodes 100000000 depth 65535");
    std::thread::sleep(Duration::from_millis(50));
    send(&mut stdin, "quit");

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = child.try_wait().expect("failed to poll engine") {
            assert!(status.success(), "engine exited unsuccessfully: {status}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "quit did not join the SharedMcts search"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_no_late_bestmove(&rx, "quit published a Shared MCTS bestmove");
}

#[test]
fn shared_mcts_emits_diagnostic_transcript() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "setoption name SearchMode value SharedMcts");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go nodes 4 depth 2");
    recv_line_matching(
        &rx,
        |l| {
            l.starts_with("info string shared_mcts ")
                && l.contains("simulations ")
                && l.contains("arena_nodes ")
                && l.contains("transposition_hits ")
        },
        Duration::from_secs(5),
    );
    recv_line_matching(&rx, |l| l.starts_with("bestmove "), Duration::from_secs(5));
    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for diagnostic test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn dfpn_mode_returns_a_mating_bestmove() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l.contains("var Dfpn"), Duration::from_secs(5));
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "setoption name SearchMode value Dfpn");
    send(&mut stdin, "position sfen k8/2K6/9/9/4R4/9/9/9/9 b - 1");
    send(&mut stdin, "go depth 1");

    let lines = recv_until(
        &rx,
        |l| l.starts_with("bestmove ") && !l.ends_with("resign"),
        Duration::from_secs(5),
    );
    assert!(lines.iter().any(|line| {
        line.starts_with("info string dfpn outcome proven ")
            && line.contains("distance unknown")
            && line.contains("limit_depth 1")
            && line.contains("bestmove_source proof")
    }));
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("info depth 0 score mate + "))
    );
    assert!(lines.iter().all(|line| !line.contains("score mate 1")));
    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for dfpn engine");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn dfpn_unknown_marks_fallback_and_omits_a_fake_score_and_pv() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "setoption name SearchMode value Dfpn");
    send(&mut stdin, "position sfen k8/2K6/9/9/4R4/9/9/9/9 b - 1");
    send(&mut stdin, "go nodes 1");

    let lines = recv_until(
        &rx,
        |line| line.starts_with("bestmove ") && !line.ends_with("resign"),
        Duration::from_secs(5),
    );
    assert!(lines.iter().any(|line| {
        line.starts_with("info string dfpn outcome unknown ")
            && line.contains("completed false")
            && line.contains("aborted true")
            && line.contains("bestmove_source fallback")
    }));
    let search_info = lines
        .iter()
        .find(|line| line.starts_with("info depth 0 nodes "))
        .expect("unknown DFPN search must emit score-free budget diagnostics");
    assert!(!search_info.contains(" score "));
    assert!(!search_info.contains(" pv "));

    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for dfpn unknown test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn dfpn_mode_accepts_movetime_and_returns_before_timeout() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "setoption name SearchMode value Dfpn");
    send(&mut stdin, "position sfen k8/2K6/9/9/4R4/9/9/9/9 b - 1");
    send(&mut stdin, "go movetime 1000");

    recv_line_matching(
        &rx,
        |l| l.starts_with("bestmove ") && !l.ends_with("resign"),
        Duration::from_secs(5),
    );
    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for dfpn engine");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn search_modes_can_be_switched_in_one_usi_session() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");

    for mode in ["Speculative", "LazySMP", "Dfpn", "SharedMcts"] {
        send(
            &mut stdin,
            &format!("setoption name SearchMode value {mode}"),
        );
        send(&mut stdin, "position sfen k8/2K6/9/9/4R4/9/9/9/9 b - 1");
        send(&mut stdin, "go depth 1");
        recv_line_matching(
            &rx,
            |l| l.starts_with("bestmove ") && !l.ends_with("resign"),
            Duration::from_secs(5),
        );
    }

    send(&mut stdin, "quit");
    let status = child.wait().expect("failed to wait for mode-switch test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn dfpn_search_mode_survives_ready_and_newgame() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "setoption name SearchMode value Dfpn");
    send(&mut stdin, "isready");
    recv_line_matching(&rx, |l| l == "readyok", Duration::from_secs(5));
    send(&mut stdin, "usinewgame");
    send(&mut stdin, "position sfen k8/2K6/9/9/4R4/9/9/9/9 b - 1");
    send(&mut stdin, "go depth 1");
    recv_line_matching(
        &rx,
        |l| l.starts_with("bestmove ") && !l.ends_with("resign"),
        Duration::from_secs(5),
    );

    send(&mut stdin, "quit");
    let status = child
        .wait()
        .expect("failed to wait for dfpn lifecycle test");
    assert!(status.success(), "engine exited unsuccessfully: {status}");
}

#[test]
fn dfpn_quit_joins_inflight_search() {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));
    send(&mut stdin, "setoption name UseBook value false");
    send(&mut stdin, "setoption name SearchMode value Dfpn");
    send(&mut stdin, "position startpos");
    send(&mut stdin, "go depth 50");
    std::thread::sleep(Duration::from_millis(10));
    send(&mut stdin, "quit");

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = child.try_wait().expect("failed to poll engine") {
            assert!(status.success(), "engine exited unsuccessfully: {status}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "quit did not join the dfpn search"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn stop_flushes_bestmove_before_answering_next_command(mode: Option<&str>, position: &str) {
    let (mut child, rx, mut stdin) = spawn_engine();

    send(&mut stdin, "usi");
    recv_line_matching(&rx, |l| l == "usiok", Duration::from_secs(5));

    send(&mut stdin, "isready");
    recv_line_matching(&rx, |l| l == "readyok", Duration::from_secs(5));

    if let Some(mode) = mode {
        send(
            &mut stdin,
            &format!("setoption name SearchMode value {mode}"),
        );
    }

    send(&mut stdin, position);

    // Deep default max_depth (50) + a large clock budget keeps the search
    // thread busy well past the sleep below, so it is genuinely in flight
    // when `stop` is sent.
    send(&mut stdin, "go btime 600000 wtime 600000");
    std::thread::sleep(Duration::from_millis(150));

    // Sent back-to-back with no delay: if `stop` doesn't block on the join,
    // the main loop can race ahead to answer `isready` before the search
    // thread finishes printing its (now stale) `bestmove`.
    send(&mut stdin, "stop");
    send(&mut stdin, "isready");

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut bestmove_seen = false;
    let mut readyok_seen = false;
    let mut bestmove_first = false;
    while !readyok_seen {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            panic!(
                "timed out waiting for bestmove+readyok (bestmove_seen={bestmove_seen}, readyok_seen={readyok_seen})"
            );
        }
        match rx.recv_timeout(remaining) {
            Ok(line) if line.starts_with("bestmove") => bestmove_seen = true,
            Ok(line) if line == "readyok" => {
                readyok_seen = true;
                bestmove_first = bestmove_seen;
            }
            Ok(_) => {}
            Err(_) => panic!("engine stdout closed before bestmove/readyok arrived"),
        }
    }

    assert!(
        bestmove_first,
        "readyok arrived before bestmove — stop must join the search thread \
         (and its bestmove output) before the main loop reads/answers the next \
         command; this is the USI thread race fixed in v0.2.2 (stale bestmove)"
    );

    send(&mut stdin, "quit");
    let _ = child.wait();
}

#[test]
fn timed_turn_returns_its_only_legal_move_without_searching() {
    let (mut child, rx, mut stdin) = spawn_engine();
    send(&mut stdin, "setoption name Threads value 1");
    send(&mut stdin, "isready");
    recv_until(&rx, |line| line == "readyok", Duration::from_secs(3));
    let only = "position sfen 4k4/9/9/9/9/9/1r7/9/K1g6 w - 1 moves 8g9g";
    send(&mut stdin, only);
    send(&mut stdin, "go btime 0 wtime 0 byoyomi 200");
    let lines = recv_until(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(3),
    );
    assert!(
        lines
            .iter()
            .any(|line| line == "info string only legal move")
    );
    assert_eq!(lines.last().unwrap(), "bestmove 9i8h");

    send(&mut stdin, only);
    send(&mut stdin, "go depth 2 byoyomi 200");
    let lines = recv_until(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(3),
    );
    assert!(lines.iter().any(|line| line.starts_with("info depth ")));
    assert!(
        !lines
            .iter()
            .any(|line| line == "info string only legal move")
    );
    assert!(lines.last().unwrap().starts_with("bestmove 9i8h"));

    send(
        &mut stdin,
        "position sfen 4k4/9/9/9/9/9/1r7/9/K8 w - 1 moves 8g9g",
    );
    send(&mut stdin, "go btime 0 wtime 0 byoyomi 200");
    let lines = recv_until(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(3),
    );
    assert!(lines.iter().any(|line| line.starts_with("info depth ")));
    assert!(
        !lines
            .iter()
            .any(|line| line == "info string only legal move")
    );

    send(&mut stdin, only);
    send(&mut stdin, "go ponder byoyomi 200");
    send(&mut stdin, "isready");
    let lines = recv_until(&rx, |line| line == "readyok", Duration::from_secs(3));
    assert!(!lines.iter().any(|line| line.starts_with("bestmove ")));
    send(&mut stdin, "stop");
    let lines = recv_until(
        &rx,
        |line| line.starts_with("bestmove "),
        Duration::from_secs(3),
    );
    assert!(
        !lines
            .iter()
            .any(|line| line == "info string only legal move")
    );
    assert!(lines.last().unwrap().starts_with("bestmove 9i8h"));
    send(&mut stdin, "quit");
    wait_for_child_exit(
        &mut child,
        Duration::from_secs(3),
        "forced-move engine did not exit",
    );
    assert_no_late_bestmove(&rx, "forced-move exit");
}
