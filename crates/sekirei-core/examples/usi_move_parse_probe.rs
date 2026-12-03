//! Print how `move_from_usi` treats candidate move strings, for an oracle diff.
//!
//! Each input line is `sfen<TAB>candidate`. Each output line is the
//! re-rendered USI move when accepted, or `reject`.

use std::io::{BufRead, Write};

use sekirei_core::sfen::{move_from_usi, move_to_usi, parse_position_cmd};

fn main() {
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("read stdin");
        let (sfen, candidate) = line.split_once('\t').expect("sfen<TAB>move");
        let board = parse_position_cmd(&format!("sfen {sfen}")).expect("valid sfen");
        match move_from_usi(candidate, &board) {
            Ok(mv) => writeln!(out, "{}", move_to_usi(mv)).unwrap(),
            Err(_) => writeln!(out, "reject").unwrap(),
        }
    }
}
