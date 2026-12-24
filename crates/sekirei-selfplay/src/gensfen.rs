//! Generate training positions by self-play with Sekirei's own search.
//!
//! ```text
//! gensfen --out FILE --games N [--depth D] [--nodes N] [--random-plies R]
//!         [--seed S] [--eval PATH] [--fv-scale F] [--max-ply P] [--hash-mb M]
//!         [--stop-file PATH] [--threads T] [--resume]
//! ```
//!
//! Each game starts from the initial position, plays `--random-plies` uniformly
//! random legal moves (2 plies per move pair; odd values are fine), then lets
//! the search (fixed depth, optionally capped by nodes) choose every move. Every
//! searched position that is quiet (side to move not in check, best move not a
//! capture) and whose score is not decisive is written as one line
//!
//! ```text
//! <sfen>\t<score>\t<result>\t<ply>\t<bestmove>\t<source_game_id>
//! ```
//!
//! where `score` is the search score from the side to move's point of view and
//! `result` is the game result from the same side's point of view (1 win,
//! 0 draw, -1 loss). `source_game_id` is stable for one seed/game pair and
//! lets dataset preparation keep every position from one game on the same
//! side of the train/validation boundary. The evaluator is material unless
//! `--eval` loads a SEKIRW01 or HalfKP file. Games end by mate, fourfold
//! repetition (perpetual check loses), a decisive search score (|score| >=
//! 3000 for the side to move), or `--max-ply` (draw). Lines are appended game
//! by game in game order, so an interrupted run keeps every finished game; the
//! run also stops starting games when `--stop-file` exists.
//!
//! `--threads` plays that many games at once. Each game's random moves depend
//! only on `--seed` and the game number, so the output is the same for any
//! thread count.
//!
//! `--resume` continues a run that stopped: the last game in the file is
//! dropped and played again, so that a partly written game cannot remain.
//! A new file gets a `FILE.args` note of the options that shape the games, and
//! resuming with different ones is refused.
use sekirei_core::board::Board;
use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::search::{RECURSIVE_SEARCH_STACK_BYTES, SearchConfig, Searcher};
use sekirei_core::sfen::{PositionHistory, RepetitionOutcome, board_to_sfen, move_to_usi};
use sekirei_core::tt::Tt;
use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

const DECISIVE: i32 = 3000;

fn source_game_id(seed: u64, game: u64) -> String {
    format!("{seed:016x}-{game:016x}")
}

struct Rng(u64);

impl Rng {
    /// The random stream of one game, independent of the other games.
    fn for_game(seed: u64, game: u64) -> Self {
        // splitmix64 of the pair, so neighbouring games do not correlate.
        let mut z = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(game.wrapping_mul(0xD1B5_4A32_D192_ED03));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self((z ^ (z >> 31)) | 1)
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

struct Args {
    out: String,
    games: u64,
    depth: u32,
    nodes: Option<u64>,
    random_plies: u32,
    seed: u64,
    eval: Option<String>,
    fv_scale: i32,
    max_ply: u32,
    hash_mb: usize,
    stop_file: Option<String>,
    threads: usize,
    resume: bool,
}

fn parse_args(argv: &[String]) -> Args {
    let mut a = Args {
        out: String::new(),
        games: 1,
        depth: 6,
        nodes: None,
        random_plies: 8,
        seed: 1,
        eval: None,
        fv_scale: 24,
        max_ply: 320,
        hash_mb: 16,
        stop_file: None,
        threads: 1,
        resume: false,
    };
    let mut i = 0;
    while i < argv.len() {
        if argv[i] == "--resume" {
            a.resume = true;
            i += 1;
            continue;
        }
        let v = argv.get(i + 1).cloned().unwrap_or_default();
        match argv[i].as_str() {
            "--out" => a.out = v,
            "--games" => a.games = v.parse().expect("--games"),
            "--depth" => a.depth = v.parse().expect("--depth"),
            "--nodes" => a.nodes = Some(v.parse().expect("--nodes")),
            "--random-plies" => a.random_plies = v.parse().expect("--random-plies"),
            "--seed" => a.seed = v.parse().expect("--seed"),
            "--eval" => a.eval = Some(v),
            "--fv-scale" => a.fv_scale = v.parse().expect("--fv-scale"),
            "--max-ply" => a.max_ply = v.parse().expect("--max-ply"),
            "--hash-mb" => a.hash_mb = v.parse().expect("--hash-mb"),
            "--stop-file" => a.stop_file = Some(v),
            "--threads" => a.threads = v.parse().expect("--threads"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    assert!(!a.out.is_empty(), "--out is required");
    assert!(a.threads > 0, "--threads must be at least 1");
    a
}

/// One searched position of a finished game.
type Line = (String, i32, bool, u32, String);

/// Result of a finished game from Black's point of view (1, 0, -1).
fn play_game(args: &Args, rng: &mut Rng, lines: &mut Vec<Line>) -> i32 {
    let mut board = Board::startpos();
    let mut history = PositionHistory::initial(board.hash());
    let searcher = Searcher::new(Tt::new(args.hash_mb));
    let config = SearchConfig {
        max_depth: args.depth,
        time_limit: None,
        node_limit: args.nodes,
        soft_limit: None,
        multi_pv: 1,
    };
    let mut ply = 0u32;
    loop {
        let stm = board.side_to_move;
        let black = stm == sekirei_core::color::Color::Black;
        let sign = if black { 1 } else { -1 };
        let legal = generate_legal_moves(&mut board);
        if legal.is_empty() {
            return -sign; // side to move is mated
        }
        if ply >= args.max_ply {
            return 0;
        }
        let m = if ply < args.random_plies {
            legal[rng.below(legal.len())]
        } else {
            let info = searcher.search_with_history(&mut board, config, &history);
            let Some(best) = info.best_move else {
                return -sign;
            };
            let score = info.score;
            if score >= DECISIVE {
                return sign;
            }
            if score <= -DECISIVE {
                return -sign;
            }
            let capture = best.from.is_some() && board.piece_at(best.to).is_some();
            if !capture && !is_in_check(&board, stm) {
                lines.push((board_to_sfen(&board), score, black, ply, move_to_usi(best)));
            }
            best
        };
        let mover = stm;
        board.do_move(m);
        let gave_check = is_in_check(&board, board.side_to_move);
        history.push_after_move(board.hash(), mover, gave_check);
        ply += 1;
        match history.outcome_at_current_position() {
            Some(RepetitionOutcome::Draw) => return 0,
            Some(RepetitionOutcome::PerpetualCheck(loser)) => {
                return if loser == sekirei_core::color::Color::Black {
                    -1
                } else {
                    1
                };
            }
            None => {}
        }
    }
}

/// The options that decide what the games look like, as noted beside the
/// output.
fn game_options(args: &Args) -> String {
    format!(
        "depth={} nodes={:?} random_plies={} seed={} eval={:?} fv_scale={} max_ply={} hash_mb={}\n",
        args.depth,
        args.nodes,
        args.random_plies,
        args.seed,
        args.eval,
        args.fv_scale,
        args.max_ply,
        args.hash_mb
    )
}

/// Cuts the last game (and any partial line) off the output of an earlier run
/// and returns that game's number, the first one still to play.
fn resume_point(path: &str, seed: u64) -> std::io::Result<u64> {
    let mut reader = std::io::BufReader::new(std::fs::File::open(path)?);
    let prefix = source_game_id(seed, 0);
    let prefix = &prefix[..17];
    let (mut offset, mut keep, mut game) = (0u64, 0u64, 0u64);
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)? as u64;
        if line.last() != Some(&b'\n') {
            break;
        }
        let number = std::str::from_utf8(&line)
            .ok()
            .and_then(|text| text.trim_end().rsplit('\t').next())
            .and_then(|id| id.strip_prefix(prefix))
            .and_then(|hex| u64::from_str_radix(hex, 16).ok())
            .ok_or_else(|| {
                std::io::Error::other(format!(
                    "{path}: the line at byte {offset} is not from a run with this --seed"
                ))
            })?;
        if offset == 0 || number != game {
            game = number;
            keep = offset;
        }
        offset += read;
    }
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)?
        .set_len(keep)?;
    Ok(game)
}

/// Opens the output, returning the first game to play.
fn open_output(args: &Args) -> (std::fs::File, u64) {
    let note = format!("{}.args", args.out);
    let size = std::fs::metadata(&args.out).map_or(0, |m| m.len());
    let mut first = 0;
    if args.resume && size > 0 {
        let noted = std::fs::read_to_string(&note)
            .unwrap_or_else(|error| panic!("cannot resume without {note}: {error}"));
        assert_eq!(
            noted,
            game_options(args),
            "cannot resume: the options differ from {note}"
        );
        first = resume_point(&args.out, args.seed).expect("resume");
    } else if size == 0 {
        std::fs::write(&note, game_options(args)).expect("options note");
    } else {
        // Appending another run: the note would no longer describe the file.
        let _ = std::fs::remove_file(&note);
    }
    let out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .expect("output file");
    (out, first)
}

/// Plays the games described by `argv` (the options above).
///
/// # Panics
///
/// Panics on a bad option or when a file cannot be read or written.
pub fn run(argv: &[String]) {
    let args = parse_args(argv);
    if let Some(path) = &args.eval {
        sekirei_core::halfkp::set_fv_scale(args.fv_scale).expect("fv scale");
        let format =
            sekirei_core::nnue::load_evaluator(std::path::Path::new(path)).expect("eval file");
        eprintln!("eval {path} ({format:?})");
    } else {
        eprintln!("eval material");
    }
    let (mut out, first) = open_output(&args);
    if first > 0 {
        eprintln!("resuming at game {first}");
    }
    let start = std::time::Instant::now();
    let mut positions = 0u64;
    let mut results = [0u64; 3];
    let mut done = first;
    let next = AtomicU64::new(first);
    std::thread::scope(|scope| {
        let (send, receive) = mpsc::sync_channel(args.threads);
        for _ in 0..args.threads {
            let send = send.clone();
            let (args, next) = (&args, &next);
            // Every game taken is finished, so the games written are a prefix.
            let worker = move || {
                while !args
                    .stop_file
                    .as_ref()
                    .is_some_and(|path| std::path::Path::new(path).exists())
                {
                    let game = next.fetch_add(1, Ordering::Relaxed);
                    if game >= args.games {
                        break;
                    }
                    let mut lines = Vec::new();
                    let result = play_game(args, &mut Rng::for_game(args.seed, game), &mut lines);
                    if send.send((game, result, lines)).is_err() {
                        break;
                    }
                }
            };
            std::thread::Builder::new()
                .stack_size(RECURSIVE_SEARCH_STACK_BYTES)
                .spawn_scoped(scope, worker)
                .expect("spawn worker");
        }
        drop(send);
        let mut waiting = BTreeMap::new();
        for (game, result, lines) in receive {
            waiting.insert(game, (result, lines));
            while let Some((black_result, lines)) = waiting.remove(&done) {
                let game_id = source_game_id(args.seed, done);
                done += 1;
                results[(black_result + 1) as usize] += 1;
                let mut text = String::new();
                for (sfen, score, black, ply, best) in &lines {
                    let result = if *black { black_result } else { -black_result };
                    text += &format!("{sfen}\t{score}\t{result}\t{ply}\t{best}\t{game_id}\n");
                }
                out.write_all(text.as_bytes()).expect("write");
                positions += lines.len() as u64;
                if done % 10 == 0 {
                    let secs = start.elapsed().as_secs_f64();
                    eprintln!(
                        "games {done} positions {positions} ({:.0}/s) black {} draw {} white {}",
                        positions as f64 / secs,
                        results[2],
                        results[1],
                        results[0]
                    );
                }
            }
        }
    });
    if done < args.games {
        eprintln!("stop file found after {done} games");
    }
}

#[cfg(test)]
mod tests {
    use super::source_game_id;

    #[test]
    fn source_game_id_is_stable_and_separates_games() {
        assert_eq!(source_game_id(7, 3), "0000000000000007-0000000000000003");
        assert_ne!(source_game_id(7, 3), source_game_id(7, 4));
        assert_ne!(source_game_id(7, 3), source_game_id(8, 3));
    }
}
