//! Statistical opening book built from real game records, via `sekirei-book`.
//! This module walks CSA games into one record per ply (position = SFEN, move
//! = USI) and lets `sekirei-book` smooth and rank them.
//!
//! Unlike the NNUE eval (which never saw an opening-phase position until
//! this session's fix — see the ply<20 gap documented in the training
//! pipeline), this is built directly from what strong players actually
//! played, weighted by how often and how successfully. It's a short-term
//! complement to opening-phase training, not a replacement: a book only
//! helps for known positions and falls back to search the moment the
//! opponent deviates, so the eval still needs to carry its own weight past
//! the book's coverage.

use std::io::{self, Write};

use sekirei_book::{BuildConfig, Outcome, Record};
use sekirei_core::color::Color;
use sekirei_core::sfen::{board_to_sfen, move_to_usi};

use crate::csa::{CsaGame, GameResult};

/// What went into a generated book.
#[derive(Debug, Clone)]
pub struct BookBuildReport {
    pub observation_count: usize,
    pub retained_state_count: usize,
    pub config: BuildConfig,
    pub config_fingerprint: u64,
}

/// Replays every game up to `max_ply`, one record per ply. Games are assumed
/// already rating-filtered by the caller (`--min-rate`).
pub fn build_book(
    games: &[CsaGame],
    max_ply: usize,
    min_count: u64,
    out: &mut impl Write,
) -> io::Result<BookBuildReport> {
    let mut records = Vec::new();

    for game in games {
        let mut board = game.initial_board.clone();
        for (ply, &mv) in game.moves.iter().take(max_ply).enumerate() {
            let mover = if ply % 2 == 0 {
                Color::Black
            } else {
                Color::White
            };
            let (outcome, score) = match (mover, game.result) {
                (Color::Black, GameResult::BlackWin) | (Color::White, GameResult::WhiteWin) => {
                    (Outcome::Success, Some(1.0))
                }
                (Color::Black, GameResult::WhiteWin) | (Color::White, GameResult::BlackWin) => {
                    (Outcome::Failure, Some(0.0))
                }
                (_, GameResult::Draw) => (Outcome::Draw, Some(0.5)),
                (_, GameResult::Unknown) => (Outcome::Unknown, None),
            };

            records.push(Record {
                state: board_to_sfen(&board),
                action: move_to_usi(mv),
                outcome,
                score,
            });

            board.do_move(mv);
        }
    }

    let seen = records.len();
    let config = BuildConfig {
        min_count,
        max_actions_per_state: 6,
        smoothing_alpha: 5.0,
    };
    let book = sekirei_book::build(&records, &config);
    if book.is_empty() {
        return Err(io::Error::other("book: no positions to keep"));
    }

    let kept = book.len();
    let config_fingerprint = sekirei_book::save(&book, &config, out)?;
    eprintln!(
        "book: {kept} positions kept (of {seen} observations, min_count={min_count}, max_ply={max_ply})"
    );
    Ok(BookBuildReport {
        observation_count: seen,
        retained_state_count: kept,
        config_fingerprint,
        config,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csa::parse_csa;

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("intentional writer failure"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn generated_book_records_schema_and_build_config() {
        let game = parse_csa("V2.2\nPI\n+7776FU\n%TORYO\n").expect("valid CSA");
        let mut output = Vec::new();
        let report = build_book(&[game], 1, 1, &mut output).expect("build book");

        let text = String::from_utf8(output).expect("UTF-8 JSONL");
        let header: serde_json::Value =
            serde_json::from_str(text.lines().next().expect("metadata header"))
                .expect("valid metadata JSON");
        assert_eq!(header["prior_book_schema_version"], 1);
        assert_eq!(header["producer_version"], sekirei_book::VERSION);
        assert_eq!(header["build_config"]["min_count"], 1);

        let loaded = sekirei_book::load(text.as_bytes()).expect("reload generated book");
        assert_eq!(loaded.len(), 1);
        assert_eq!(report.observation_count, 1);
        assert_eq!(report.retained_state_count, 1);
        assert!(report.config_fingerprint != 0);
        assert!(build_book(&[], 1, 1, &mut Vec::new()).is_err());
    }

    #[test]
    fn every_game_result_and_mover_perspective_builds_observations() {
        let parsed = parse_csa("V2.2\nPI\n+7776FU\n-3334FU\n%CHUDAN\n").unwrap();
        let games: Vec<_> = [
            GameResult::BlackWin,
            GameResult::WhiteWin,
            GameResult::Draw,
            GameResult::Unknown,
        ]
        .into_iter()
        .map(|result| CsaGame {
            initial_board: parsed.initial_board.clone(),
            moves: parsed.moves.clone(),
            result,
            black_rate: None,
            white_rate: None,
        })
        .collect();

        let mut output = Vec::new();
        let report = build_book(&games, 2, 1, &mut output).unwrap();
        assert_eq!(report.observation_count, 8);
        assert!(!output.is_empty());
    }

    #[test]
    fn output_failure_is_reported_without_a_partial_success() {
        let game = parse_csa("V2.2\nPI\n+7776FU\n%TORYO\n").unwrap();
        let error = build_book(&[game], 1, 1, &mut FailingWriter).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Other);
    }
}
