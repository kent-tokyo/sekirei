//! Encode every position of an SFEN file as `s95-v1` tokens, check that they
//! decode back, and time the conversion. `--print` also prints the tokens.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use sekirei_core::board::Board;
use sekirei_next_eval::tokenizer::{HAND_KINDS, Position, SCHEMA, Tokens};
use sekirei_types::color::Color;
use sekirei_types::piece::PieceKind;
use sekirei_types::square::Square;

/// Passes over the whole file in one timed sample, and the number of samples.
const PASSES: usize = 100;
const SAMPLES: usize = 1000;

fn position(board: &Board) -> Position {
    Position {
        side: board.side_to_move,
        board: std::array::from_fn(|i| board.piece_at(Square::from_index(i as u8))),
        hands: [Color::Black, Color::White].map(|c| HAND_KINDS.map(|kind| board.hand(c).get(kind))),
    }
}

/// Nanoseconds per item: the median and the 95th percentile of the samples.
fn time<T, R>(items: &[T], samples: usize, mut f: impl FnMut(&T) -> R) -> (f64, f64) {
    let mut run = || {
        let start = Instant::now();
        for _ in 0..PASSES {
            for item in items {
                black_box(f(black_box(item)));
            }
        }
        start.elapsed().as_nanos() as f64 / (PASSES * items.len()) as f64
    };
    (0..samples.div_ceil(10)).for_each(|_| {
        run(); // warm-up
    });
    let mut times: Vec<f64> = (0..samples).map(|_| run()).collect();
    times.sort_by(f64::total_cmp);
    (times[samples / 2], times[samples * 95 / 100])
}

/// The report for the SFEN lines of `text`.
pub fn inspect(text: &str, print: bool, samples: usize) -> Result<String, String> {
    let mut out = String::new();
    let (mut refused, mut mismatches, mut kings) = (0, 0, 0);
    let (mut lines, mut boards, mut positions, mut encoded) = (vec![], vec![], vec![], vec![]);
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let sfen = line.strip_prefix("sfen ").unwrap_or(line);
        let result = Board::from_sfen(sfen).and_then(|board| {
            let p = position(&board);
            let tokens = Tokens::encode(&p).map_err(|e| e.to_string())?;
            Ok((board, p, tokens))
        });
        let (board, p, tokens) = match result {
            Ok(done) => done,
            Err(reason) => {
                refused += 1;
                let _ = writeln!(out, "line {}: refused: {reason}", n + 1);
                continue;
            }
        };
        let same = tokens.decode(p.side) == p && tokens.mirrored().mirrored() == tokens;
        mismatches += usize::from(!same);
        let king = |c| {
            p.board
                .iter()
                .flatten()
                .filter(|x| x.kind == PieceKind::Ou && x.color == c)
                .count()
        };
        kings += usize::from(king(Color::Black) != 1 || king(Color::White) != 1);
        if print {
            let _ = writeln!(out, "{sfen}\n{:?}", tokens.as_array());
        }
        let side = p.side;
        lines.push(sfen);
        boards.push(board);
        positions.push(p);
        encoded.push((tokens, side));
    }
    if positions.is_empty() {
        return Err(format!("no position to encode\n{out}"));
    }
    let _ = writeln!(
        out,
        "{SCHEMA}: {} encoded, {refused} refused, {mismatches} round-trip mismatches, \
         {kings} without one king each\n\
         {samples} samples of {PASSES} passes (SFEN: {} samples), ns per position (median, 95%):",
        positions.len(),
        samples / 10
    );
    let rows = [
        (
            "read SFEN",
            time(&lines, samples / 10, |s| Board::from_sfen(s)),
        ),
        ("board to arrays", time(&boards, samples, position)),
        ("encode", time(&positions, samples, Tokens::encode)),
        (
            "decode",
            time(&encoded, samples, |(t, side)| t.decode(*side)),
        ),
        ("mirror", time(&encoded, samples, |(t, _)| t.mirrored())),
    ];
    for (name, (median, high)) in rows {
        let _ = writeln!(out, "  {name:<16} {median:>8.1} {high:>8.1}");
    }
    Ok(out)
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let before = args.len();
    args.retain(|a| a != "--print");
    let print = args.len() < before;
    let [path] = args.as_slice() else {
        eprintln!("usage: inspect_tokens [--print] POSITIONS.sfen");
        return ExitCode::FAILURE;
    };
    let report = std::fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|text| inspect(&text, print, SAMPLES));
    match report {
        Ok(report) => {
            print!("{report}");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("{path}: {reason}");
            ExitCode::FAILURE
        }
    }
}
