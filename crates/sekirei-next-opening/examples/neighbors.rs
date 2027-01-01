//! Positions near a seed, made only of legal moves (see the weakness plan).
//!
//! ```text
//! neighbors SEEDS.jsonl OUT.jsonl [PER_SEED]
//! ```
//!
//! Each input line is `{"id", "position": "startpos moves ..."}`. A neighbour
//! keeps the side to move: it replaces the last move, or the move three or
//! five plies back and keeps the later moves when they are still legal.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::process::ExitCode;

use sekirei_core::board::Board;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::sfen::{move_from_usi, move_to_usi};
use serde_json::{Value, json};

/// xorshift64*, enough to pick moves reproducibly.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    }
}

/// The moves of `startpos moves ...`, checked for legality.
fn replay(moves: &[&str]) -> Option<Board> {
    let mut board = Board::startpos();
    for m in moves {
        let m = move_from_usi(m, &board).ok()?;
        board.do_move(m);
    }
    Some(board)
}

fn neighbours(moves: &[&str], want: usize, rng: &mut Rng) -> Vec<String> {
    let mut seen = HashSet::from([moves.join(" ")]);
    let mut out = Vec::new();
    for _ in 0..want * 20 {
        let back = [1, 3, 5][rng.below(3)];
        if out.len() == want || back > moves.len() {
            continue;
        }
        let at = moves.len() - back;
        let Some(mut board) = replay(&moves[..at]) else {
            break;
        };
        let legal = generate_legal_moves(&mut board);
        let other = move_to_usi(legal[rng.below(legal.len())]);
        let mut line: Vec<&str> = moves.to_vec();
        line[at] = &other;
        if replay(&line).is_none_or(|mut b| generate_legal_moves(&mut b).is_empty()) {
            continue;
        }
        if seen.insert(line.join(" ")) {
            out.push(format!("startpos moves {}", line.join(" ")));
        }
    }
    out
}

fn run(args: &[String]) -> Result<(), String> {
    let [input, output, rest @ ..] = args else {
        return Err("usage: neighbors SEEDS.jsonl OUT.jsonl [PER_SEED]".into());
    };
    let want = rest
        .first()
        .map_or(Ok(30), |n| n.parse::<usize>())
        .map_err(|e| e.to_string())?;
    let text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let mut out = String::new();
    for (i, line) in text.lines().enumerate() {
        let seed: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let id = seed["id"].as_str().ok_or("no id")?;
        let position = seed["position"].as_str().ok_or("no position")?;
        let moves: Vec<&str> = position
            .strip_prefix("startpos moves ")
            .ok_or("not a startpos line")?
            .split_whitespace()
            .collect();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (i as u64 + 1));
        for (k, position) in neighbours(&moves, want, &mut rng).iter().enumerate() {
            let row = json!({"id": format!("{id}~{k}"), "seed": id, "position": position});
            out += &format!("{row}\n");
        }
    }
    std::fs::write(output, out).map_err(|e| format!("{output}: {e}"))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
