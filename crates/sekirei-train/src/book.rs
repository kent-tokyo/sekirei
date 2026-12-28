//! Statistical opening book built from real game records, via `sekirei-book`.
//! This module walks CSA games into one record per ply (position = SFEN, move
//! = USI) and lets `sekirei-book` count, smooth and rank them.
//!
//! Unlike the NNUE eval (which never saw an opening-phase position until
//! this session's fix — see the ply<20 gap documented in the training
//! pipeline), this is built directly from what strong players actually
//! played, weighted by how often and how successfully. It's a short-term
//! complement to opening-phase training, not a replacement: a book only
//! helps for known positions and falls back to search the moment the
//! opponent deviates, so the eval still needs to carry its own weight past
//! the book's coverage.

use std::collections::HashMap;
use std::io::{self, Write};

use sekirei_book::{BuildConfig, Builder, Outcome};
use sekirei_core::color::Color;
use sekirei_core::sfen::{board_to_sfen, move_to_usi};

use crate::csa::{CsaGame, GameResult};

/// What went into a generated book.
#[derive(Debug, Clone)]
pub struct BookBuildReport {
    pub observation_count: usize,
    pub retained_state_count: usize,
    pub outcome_rejected_actions: Option<usize>,
    pub config: BuildConfig,
    pub config_fingerprint: u64,
}

/// Check that both ratings are known and comparable within the requested gap.
pub(crate) fn within_rating_gap(game: &CsaGame, max_gap: f32) -> bool {
    match (game.black_rate, game.white_rate) {
        (Some(black), Some(white)) if black.is_finite() && white.is_finite() => {
            (black - white).abs() <= max_gap
        }
        _ => false,
    }
}

/// Replays every game up to `max_ply`, one observation per ply. Games are assumed
/// already rating-filtered by the caller (`--min-rate`).
pub fn build_book(
    games: &[CsaGame],
    max_ply: usize,
    min_count: u64,
    min_outcomes: Option<u64>,
    out: &mut impl Write,
) -> io::Result<BookBuildReport> {
    let mut builder = Builder::default();
    let mut matchups = HashMap::new();

    for game in games {
        let matchup = min_outcomes.and(game.players.as_ref()).map(|players| {
            let next = matchups.len();
            *matchups.entry(players).or_insert(next)
        });
        let mut board = game.initial_board.clone();
        for &mv in game.moves.iter().take(max_ply) {
            // From the board, not the ply: a game may start with White to move.
            let (outcome, score) = match (board.side_to_move, game.result) {
                (Color::Black, GameResult::BlackWin) | (Color::White, GameResult::WhiteWin) => {
                    (Outcome::Success, Some(1.0))
                }
                (Color::Black, GameResult::WhiteWin) | (Color::White, GameResult::BlackWin) => {
                    (Outcome::Failure, Some(0.0))
                }
                (_, GameResult::Draw) => (Outcome::Draw, Some(0.5)),
                (_, GameResult::Unknown) => (Outcome::Unknown, None),
            };

            let state = board_to_sfen(&board);
            let action = move_to_usi(mv);
            if let Some(matchup) = matchup {
                builder.add_with_matchup(&state, &action, outcome, score, matchup);
            } else {
                builder.add(&state, &action, outcome, score);
            }

            board.do_move(mv);
        }
    }

    let seen = builder.observations();
    let config = BuildConfig {
        min_count,
        max_actions_per_state: 6,
        smoothing_alpha: 5.0,
    };
    let (book, outcome_rejected_actions) = if let Some(min_results) = min_outcomes {
        let (book, rejected) = builder.finish_with_outcome_filter(&config, min_results);
        eprintln!("book: {rejected} actions rejected by the outcome filter");
        (book, Some(rejected))
    } else {
        (builder.finish(&config), None)
    };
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
        outcome_rejected_actions,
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
    fn rating_gap_requires_known_ratings_and_includes_the_boundary() {
        let mut game = parse_csa("V2.2\nPI\n+7776FU\n%TORYO\n").unwrap();
        game.black_rate = Some(2600.0);
        game.white_rate = Some(2400.0);
        assert!(within_rating_gap(&game, 200.0));
        assert!(!within_rating_gap(&game, 199.0));
        std::mem::swap(&mut game.black_rate, &mut game.white_rate);
        assert!(within_rating_gap(&game, 200.0));
        game.white_rate = None;
        assert!(!within_rating_gap(&game, 200.0));
        game.white_rate = Some(f32::NAN);
        assert!(!within_rating_gap(&game, 200.0));
    }

    #[test]
    fn generated_book_records_schema_and_build_config() {
        let game = parse_csa("V2.2\nPI\n+7776FU\n%TORYO\n").expect("valid CSA");
        let mut output = Vec::new();
        let report = build_book(&[game], 1, 1, None, &mut output).expect("build book");

        let text = String::from_utf8(output).expect("UTF-8 JSONL");
        let header: serde_json::Value =
            serde_json::from_str(text.lines().next().expect("metadata header"))
                .expect("valid metadata JSON");
        assert_eq!(header["prior_book_schema_version"], 2);
        assert_eq!(header["producer_version"], sekirei_book::VERSION);
        assert_eq!(header["build_config"]["min_count"], 1);

        let loaded = sekirei_book::load(text.as_bytes()).expect("reload generated book");
        assert_eq!(loaded.len(), 1);
        assert_eq!(report.observation_count, 1);
        assert_eq!(report.retained_state_count, 1);
        assert!(report.config_fingerprint != 0);
        assert!(build_book(&[], 1, 1, None, &mut Vec::new()).is_err());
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
            players: None,
        })
        .collect();

        let mut output = Vec::new();
        let report = build_book(&games, 2, 1, None, &mut output).unwrap();
        assert_eq!(report.observation_count, 8);
        assert!(!output.is_empty());
    }

    #[test]
    fn a_game_starting_with_white_credits_white() {
        let start = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1";
        let text = format!("V2.2\n'sekirei_initial_sfen:{start}\n-3334FU\n%TORYO\n");
        let game = parse_csa(&text).expect("valid CSA");
        assert_eq!(game.result, GameResult::WhiteWin);
        let mut output = Vec::new();
        build_book(&[game], 1, 1, None, &mut output).unwrap();
        let book = sekirei_book::load(output.as_slice()).unwrap();
        assert_eq!(book.actions(start)[0].success_rate, Some(1.0));
    }

    #[test]
    fn output_failure_is_reported_without_a_partial_success() {
        let game = parse_csa("V2.2\nPI\n+7776FU\n%TORYO\n").unwrap();
        let error = build_book(&[game], 1, 1, None, &mut FailingWriter).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Other);
    }
}
