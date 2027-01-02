//! Sekirei match runner — USI-vs-USI game manager for strength testing.
//!
//! Usage:
//!
//! ```text
//! sekirei-match --engine1 ./sekirei --engine2 /path/to/other --games 100 --byoyomi 10000
//!
//! Options:
//!   --engine1 <path>     first engine binary
//!   --engine2 <path>     second engine binary
//!   --args1 <str>        extra args for engine1 (e.g. "weights.bin")
//!   --args2 <str>        extra args for engine2
//!   --games <n>          number of games (default: 100; colors alternate)
//!   --byoyomi <ms>       byoyomi per move in ms (default: 10000)
//!   --nodes <n>          fixed node limit per move, without a game clock
//!   --output <dir>       directory to write USI game records (optional)
//!   --max-moves <n>      max moves before draw declaration (default: 512)
//!   --positions <file>   one startpos/raw SFEN per line, with optional legal moves prefix
//!   --json <file>        write result summary as JSON
//! ```
//!
//! `sekirei-match pairs` runs the standard strength test: colour-reversed
//! pairs in parallel, judged by an SPRT. See `sekirei-match pairs --help`.

mod cli;
mod elo;
mod engine;
mod game;

use cli::*;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{self, Write as IoWrite};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use engine::{SearchInfo, UsiEngine, response_timeout_budget};
use game::{
    EndReason, Outcome, byoyomi_clock_after_move, end_reason_for_go_error, engine1_to_move,
    fischer_clock_after_move, gameover_results, repetition_result,
};
#[cfg(test)]
use sekirei_core::sfen::RepetitionOutcome;
use sekirei_core::{
    board::Board,
    color::Color,
    entering_king::{EnteringKingRule, check_declaration},
    movegen::{generate_legal_moves, is_in_check},
    piece::PieceKind,
    sfen::{PositionHistory, board_to_sfen, move_from_usi, move_to_usi},
};
use sekirei_stats::Sprt;
use sekirei_stats::gate::{Game, Model, Verdict, elo_gate, parse_games, sprt_gate, tally};

// ---- Args ----

fn main() {
    // Dispatch gate subcommand before normal arg parsing
    let argv0: Vec<String> = std::env::args().skip(1).collect();
    if argv0.first().map(|s| s.as_str()) == Some("gate") {
        run_gate(&argv0[1..]);
        return;
    }
    if argv0.first().map(|s| s.as_str()) == Some("summarize") {
        run_summarize(&argv0[1..]);
        return;
    }
    if argv0.first().map(|s| s.as_str()) == Some("pairs") {
        std::process::exit(run_pairs(&argv0[1..]));
    }
    if argv0.first().map(|s| s.as_str()) == Some("validate-positions") {
        run_validate_positions(&argv0[1..]);
        return;
    }

    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        print_usage();
        std::process::exit(1);
    });

    run_match(&args);
}

#[cfg(test)]
#[path = "cli/tests.rs"]
mod tests;
