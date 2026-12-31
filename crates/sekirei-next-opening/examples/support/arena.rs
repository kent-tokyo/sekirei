//! Paired games in one process, judged by the standard SPRT.

use std::io::Write;
use std::time::Instant;

use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::is_in_check;
use sekirei_core::mv::Move;
use sekirei_core::search::{MATE_SCORE, SearchConfig, Searcher};
use sekirei_core::sfen::{PositionHistory, RepetitionOutcome, move_to_usi};
use sekirei_core::tt::Tt;
use sekirei_stats::{Sprt, SprtResult, Verdict, Wdl};

use super::support::{option, parallel, position};

const HASH_MB: usize = 16;
const MAX_DEPTH: u32 = 32;
const MAX_PLIES: usize = 320;
/// The game ends when both sides see at least this score for the same side.
const WIN_CP: i32 = 2_000;

pub fn limits(nodes: u64) -> SearchConfig {
    SearchConfig {
        max_depth: MAX_DEPTH,
        node_limit: Some(nodes),
        ..SearchConfig::default()
    }
}

pub fn new_searcher() -> Searcher {
    let mut searcher = Searcher::new(Tt::new(HASH_MB));
    searcher.set_ybw_split(false);
    searcher
}

/// The position of the side to move.
pub struct Turn<'a> {
    pub board: &'a Board,
    pub history: &'a PositionHistory,
    pub side: Color,
    pub ply: usize,
    pub last: Option<&'a str>,
}

/// Why a game ended.
#[derive(Clone, Copy, Debug)]
pub enum End {
    Repetition,
    PerpetualCheck,
    TooLong,
    NoMove,
    /// A search proved a mate.
    Mate,
    /// Both sides saw a decisive score.
    Agreed,
}

/// Its move, and the score unless it was not searched.
pub type Reply = (Option<Move>, Option<i32>);

/// Play on from `opening`: 1, 0 or -1 for Black, the last ply, and why the game
/// ended.
pub fn play(opening: &[String], mut choose: impl FnMut(&Turn) -> Reply) -> (i32, usize, End) {
    let (mut board, mut history) = position(opening);
    let mut last = opening.last().cloned();
    let mut ply = opening.len();
    // What the previous mover saw, for Black.
    let mut seen = 0i32;
    let points = |winner: Color| if winner == Color::Black { 1 } else { -1 };
    let (result, end) = loop {
        let side = board.side_to_move;
        match history.outcome_at_current_position() {
            Some(RepetitionOutcome::Draw) => break (0, End::Repetition),
            Some(RepetitionOutcome::PerpetualCheck(loser)) => {
                break (points(loser.flip()), End::PerpetualCheck);
            }
            None => {}
        }
        if ply >= MAX_PLIES {
            break (0, End::TooLong);
        }
        let (mv, score) = choose(&Turn {
            board: &board,
            history: &history,
            side,
            ply,
            last: last.as_deref(),
        });
        let Some(mv) = mv else {
            break (points(side.flip()), End::NoMove);
        };
        let score = score.unwrap_or(0);
        let for_black = score * points(side);
        let agreed =
            for_black.signum() == seen.signum() && for_black.abs().min(seen.abs()) >= WIN_CP;
        if score.abs() >= MATE_SCORE - 1000 {
            break (for_black.signum(), End::Mate);
        }
        if agreed {
            break (for_black.signum(), End::Agreed);
        }
        seen = for_black;
        board.do_move(mv);
        history.push_after_move(board.hash(), side, is_in_check(&board, board.side_to_move));
        last = Some(move_to_usi(mv));
        ply += 1;
    };
    (result, ply, end)
}

fn pair_counts(text: &str) -> Wdl {
    let mut counts = Wdl::default();
    for line in text.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        let sum = |i: usize| fields[i].parse::<i32>().expect("a result");
        match (sum(1) + sum(2)).signum() {
            1 => counts.wins += 1,
            0 => counts.draws += 1,
            _ => counts.losses += 1,
        }
    }
    counts
}

/// Play pairs until the SPRT decides, the start positions run out or the time
/// (`--minutes`) is up. `pair` returns the results of both games for the side
/// under test and more fields. Lines go to `out`; a second call goes on there.
pub fn run(
    args: &[String],
    out: &str,
    openings: usize,
    pair: impl Fn(usize) -> String + Sync,
) -> serde_json::Value {
    let jobs = option(args, "--jobs", 1) as usize;
    let skip = option(args, "--skip", 0) as usize;
    let minutes = option(args, "--minutes", 0);
    let last = openings.min(skip + option(args, "--pairs", 10_000) as usize);
    let sprt = Sprt::default();
    let judge = |text: &str| -> SprtResult { sprt.judge(pair_counts(text)).expect("SPRT") };
    let started = Instant::now();
    let mut text = std::fs::read_to_string(out).unwrap_or_default();
    // Whole batches are judged, so that short games do not count first.
    while (text.is_empty() || judge(&text).verdict == Verdict::Undecided)
        && (minutes == 0 || started.elapsed().as_secs() < minutes * 60)
    {
        let from = skip + text.lines().count();
        let batch = last.saturating_sub(from).min(jobs * 25);
        if batch == 0 {
            break;
        }
        let lines = parallel(batch, jobs, |i| {
            format!("{}\t{}\n", from + i, pair(from + i))
        });
        let lines = lines.concat();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out)
            .expect("open the results");
        file.write_all(lines.as_bytes()).expect("write results");
        text.push_str(&lines);
    }
    let counts = pair_counts(&text);
    let judged = judge(&text);
    serde_json::json!({
        "openings": openings,
        "jobs": jobs,
        "pairs_won_drawn_lost": [counts.wins, counts.draws, counts.losses],
        "llr": judged.llr,
        "verdict": format!("{:?}", judged.verdict),
        "seconds": started.elapsed().as_secs(),
    })
}
