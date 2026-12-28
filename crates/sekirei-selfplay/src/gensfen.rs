//! Generate training positions by self-play with Sekirei's own search.
//!
//! ```text
//! gensfen --out FILE --games N [--depth D] [--nodes N] [--random-plies R]
//!         [--seed S] [--eval PATH] [--fv-scale F] [--max-ply P] [--hash-mb M]
//!         [--stop-file PATH] [--threads T] [--diagnostics-every PLY] [--resume]
//!         [--record-games] [--restart-pool FILE] [--focus-pool FILE]
//!         [--variable-nodes]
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
//!
//! `--diagnostics-every N` samples every Nth searched ply, including positions
//! omitted from training. `FILE.diagnostics.jsonl` contains one record per game
//! with its termination reason and samples. Each sample includes the static
//! score, a separate bounded quiescence score, and completed search iterations.
//! Use the same diagnostic interval when resuming.
//!
//! `--record-games` also writes complete move histories to the sidecar. Pass a
//! sidecar with recorded moves to `--restart-pool` to start 30% of games in the
//! middle (plies 40–99) and 20% from ply 100 onward. The other games use the
//! usual opening. A restarted game also records its parent's game ID.
//! `--focus-pool` supplies positions with an explicit `selected_ply`.
//! It replaces 6 percentage points of middle starts and 4 of late starts.
//! `--variable-nodes` uses 1/6, 1, or 3 times the explicit node limit for
//! 70%, 20%, or 10% of searched moves, respectively. Light searches play
//! moves and do not generate training rows.
use sekirei_core::board::Board;
use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::search::{RECURSIVE_SEARCH_STACK_BYTES, SearchConfig, SearchIteration, Searcher};
use sekirei_core::sfen::{PositionHistory, RepetitionOutcome, board_to_sfen, move_to_usi};
use sekirei_core::tt::Tt;
use serde::Serialize;

mod restarts;
use restarts::{Restart, RestartPool};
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
    diagnostics_every: Option<u32>,
    record_games: bool,
    restart_pool: Option<String>,
    focus_pool: Option<String>,
    variable_nodes: bool,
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
        diagnostics_every: None,
        record_games: false,
        restart_pool: None,
        focus_pool: None,
        variable_nodes: false,
    };
    let mut i = 0;
    while i < argv.len() {
        if argv[i] == "--resume" {
            a.resume = true;
            i += 1;
            continue;
        }
        if argv[i] == "--variable-nodes" {
            a.variable_nodes = true;
            i += 1;
            continue;
        }
        if argv[i] == "--record-games" {
            a.record_games = true;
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
            "--diagnostics-every" => {
                let period = v.parse::<u32>().expect("--diagnostics-every");
                assert!(period > 0, "--diagnostics-every must be positive");
                a.diagnostics_every = Some(period);
            }
            "--restart-pool" => a.restart_pool = Some(v),
            "--focus-pool" => a.focus_pool = Some(v),
            "--threads" => a.threads = v.parse().expect("--threads"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    assert!(!a.out.is_empty(), "--out is required");
    assert!(a.threads > 0, "--threads must be at least 1");
    assert!(
        a.focus_pool.is_none() || a.restart_pool.is_some(),
        "--focus-pool needs --restart-pool"
    );
    a.record_games |= a.restart_pool.is_some();
    assert!(
        !a.variable_nodes
            || a.nodes
                .is_some_and(|limit| (6..=u64::MAX / 3).contains(&limit)),
        "--variable-nodes requires --nodes between 6 and u64::MAX / 3"
    );
    a
}

/// One searched position of a finished game.
type Line = (String, i32, bool, u32, String);

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum EndReason {
    Mate,
    PlyLimit,
    Repetition,
    PerpetualCheck,
    DecisiveScore,
    SearchNoMove,
}

#[derive(Serialize)]
struct Iteration {
    depth: u32,
    score: i32,
    bound: &'static str,
    bestmove: Option<String>,
    nodes: u64,
}

impl From<SearchIteration> for Iteration {
    fn from(iteration: SearchIteration) -> Self {
        Self {
            depth: iteration.depth,
            score: iteration.score,
            bound: iteration.bound.as_str(),
            bestmove: iteration.best_move.map(move_to_usi),
            nodes: iteration.nodes,
        }
    }
}

#[derive(Serialize)]
struct PositionDiagnostic {
    sfen: String,
    ply: u32,
    in_check: bool,
    bestmove: Option<String>,
    capture: bool,
    retained: bool,
    static_score: i32,
    quiescence_score: Option<i32>,
    quiescence_nodes: u64,
    iterations: Vec<Iteration>,
}

#[derive(Clone, Copy)]
enum BudgetClass {
    Fixed,
    Light,
    Normal,
    Deep,
}

impl BudgetClass {
    fn choose(base: Option<u64>, rng: Option<&mut Rng>) -> (Self, Option<u64>) {
        let Some(rng) = rng else {
            return (Self::Fixed, base);
        };
        let base = base.expect("validated variable node budget");
        match rng.below(100) {
            0..70 => (Self::Light, Some(base / 6)),
            70..90 => (Self::Normal, Some(base)),
            _ => (Self::Deep, Some(3 * base)),
        }
    }
}

#[derive(Default, Serialize)]
struct SearchTotals {
    // Each position can request a u64 budget, and this total spans a game.
    requested_nodes: u128,
    nodes: u64,
    searched: u64,
    depth_completed: u64,
    retained: u64,
}

#[derive(Default, Serialize)]
struct BudgetTotals {
    fixed: SearchTotals,
    light: SearchTotals,
    normal: SearchTotals,
    deep: SearchTotals,
}

impl BudgetTotals {
    fn class_mut(&mut self, class: BudgetClass) -> &mut SearchTotals {
        match class {
            BudgetClass::Fixed => &mut self.fixed,
            BudgetClass::Light => &mut self.light,
            BudgetClass::Normal => &mut self.normal,
            BudgetClass::Deep => &mut self.deep,
        }
    }
}

#[derive(Serialize)]
struct GameDiagnostic {
    source_game_id: String,
    result_black: i32,
    end: EndReason,
    positions: Vec<PositionDiagnostic>,
    #[serde(skip_serializing_if = "Option::is_none")]
    moves: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_source_game_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    restart_ply: Option<u32>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    focused_restart: bool,
    budgets: BudgetTotals,
}

#[derive(Default)]
struct GameOutput {
    lines: Vec<Line>,
    samples: Vec<PositionDiagnostic>,
    moves: Vec<String>,
    budgets: BudgetTotals,
}

/// Plays a game and reports its Black-relative result and termination reason.
fn play_game(
    args: &Args,
    rng: &mut Rng,
    mut budget_rng: Option<Rng>,
    restart: Option<Restart<'_>>,
    output: &mut GameOutput,
) -> (i32, EndReason) {
    let (mut board, mut history, mut ply) = if let Some(start) = restart {
        let (board, history) = start.replay();
        output.moves.extend_from_slice(start.prefix());
        (board, history, start.ply as u32)
    } else {
        let board = Board::startpos();
        let history = PositionHistory::initial(board.hash());
        (board, history, 0)
    };
    let searcher = Searcher::new(Tt::new(args.hash_mb));
    let diagnostic_searcher = args.diagnostics_every.map(|_| Searcher::new(Tt::new(1)));
    let base_config = SearchConfig {
        max_depth: args.depth,
        time_limit: None,
        node_limit: args.nodes,
        soft_limit: None,
        multi_pv: 1,
    };
    loop {
        let stm = board.side_to_move;
        let black = stm == sekirei_core::color::Color::Black;
        let sign = if black { 1 } else { -1 };
        let legal = generate_legal_moves(&mut board);
        if legal.is_empty() {
            return (-sign, EndReason::Mate);
        }
        if ply >= args.max_ply {
            return (0, EndReason::PlyLimit);
        }
        let m = if ply < args.random_plies {
            legal[rng.below(legal.len())]
        } else {
            let (class, nodes) = BudgetClass::choose(args.nodes, budget_rng.as_mut());
            let config = SearchConfig {
                node_limit: nodes,
                ..base_config
            };
            let sample = args
                .diagnostics_every
                .is_some_and(|period| ply.is_multiple_of(period));
            let (info, trace) = if sample {
                searcher.search_with_history_trace(&mut board, config, &history)
            } else {
                (
                    searcher.search_with_history(&mut board, config, &history),
                    Vec::new(),
                )
            };
            let score = info.score;
            let capture = info
                .best_move
                .is_some_and(|best| best.from.is_some() && board.piece_at(best.to).is_some());
            let in_check = is_in_check(&board, stm);
            let retained = !matches!(class, BudgetClass::Light)
                && info.best_move.is_some()
                && !capture
                && !in_check
                && (-DECISIVE + 1..DECISIVE).contains(&score);
            if write_sidecar(args) {
                let counters = output.budgets.class_mut(class);
                counters.requested_nodes += u128::from(nodes.unwrap_or_default());
                counters.nodes += info.nodes;
                counters.searched += 1;
                counters.depth_completed += u64::from(info.depth == config.max_depth);
                counters.retained += u64::from(retained);
            }
            if sample {
                let (static_score, quiescence_score, quiescence_nodes) = diagnostic_searcher
                    .as_ref()
                    .expect("diagnostic searcher")
                    .probe_quiescence_with_history(&mut board.clone(), &history, 12_000);
                output.samples.push(PositionDiagnostic {
                    sfen: board_to_sfen(&board),
                    ply,
                    in_check,
                    bestmove: info.best_move.map(move_to_usi),
                    capture,
                    retained,
                    static_score,
                    quiescence_score,
                    quiescence_nodes,
                    iterations: trace.into_iter().map(Iteration::from).collect(),
                });
            }
            let Some(best) = info.best_move else {
                return (-sign, EndReason::SearchNoMove);
            };
            if score >= DECISIVE {
                return (sign, EndReason::DecisiveScore);
            }
            if score <= -DECISIVE {
                return (-sign, EndReason::DecisiveScore);
            }
            if retained {
                output
                    .lines
                    .push((board_to_sfen(&board), score, black, ply, move_to_usi(best)));
            }
            if let Some(start) = restart.filter(|start| start.ply == ply as usize) {
                start.branch_move(&mut board, &history, config, best, rng)
            } else {
                best
            }
        };
        if args.record_games {
            output.moves.push(move_to_usi(m));
        }
        let mover = stm;
        board.do_move(m);
        let gave_check = is_in_check(&board, board.side_to_move);
        history.push_after_move(board.hash(), mover, gave_check);
        ply += 1;
        match history.outcome_at_current_position() {
            Some(RepetitionOutcome::Draw) => return (0, EndReason::Repetition),
            Some(RepetitionOutcome::PerpetualCheck(loser)) => {
                let result = if loser == sekirei_core::color::Color::Black {
                    -1
                } else {
                    1
                };
                return (result, EndReason::PerpetualCheck);
            }
            None => {}
        }
    }
}

/// The options that decide what the games look like, as noted beside the
/// output.
fn game_options(args: &Args, pool: Option<&RestartPool>, focus: Option<&RestartPool>) -> String {
    let mut options = format!(
        "depth={} nodes={:?} random_plies={} seed={} eval={:?} fv_scale={} max_ply={} hash_mb={}\n",
        args.depth,
        args.nodes,
        args.random_plies,
        args.seed,
        args.eval,
        args.fv_scale,
        args.max_ply,
        args.hash_mb
    );
    if let Some(period) = args.diagnostics_every {
        options.push_str(&format!("diagnostics_every={period}\n"));
    }
    if args.record_games {
        options.push_str("record_games=true\n");
    }
    if let Some(pool) = pool {
        options.push_str(&format!("restart_pool_sha256={}\n", pool.sha256));
    }
    if let Some(pool) = focus {
        options.push_str(&format!("focus_pool_sha256={}\n", pool.sha256));
    }
    if args.variable_nodes {
        options.push_str("variable_nodes=true\n");
    }
    options
}

/// Cuts the last game (and any partial line) off the output of an earlier run
/// and returns that game's number, the first one still to play.
fn resume_point(path: &str, seed: u64) -> std::io::Result<(u64, u64)> {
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
    Ok((game, keep))
}

/// Opens the output, returning the first game to play.
fn open_output(
    args: &Args,
    pool: Option<&RestartPool>,
    focus: Option<&RestartPool>,
) -> (std::fs::File, Option<std::fs::File>, u64) {
    let note = format!("{}.args", args.out);
    let diagnostics_path = format!("{}.diagnostics.jsonl", args.out);
    let size = std::fs::metadata(&args.out).map_or(0, |m| m.len());
    let has_diagnostics = std::fs::exists(&diagnostics_path).expect("check diagnostic output");
    let mut resume = None;
    assert!(
        args.resume || (!has_diagnostics && (!write_sidecar(args) || size == 0)),
        "use a new training file for diagnostic generation or pass --resume"
    );
    if args.resume
        && (size > 0 || has_diagnostics || std::fs::exists(&note).expect("check options note"))
    {
        let noted = std::fs::read_to_string(&note)
            .unwrap_or_else(|error| panic!("cannot resume without {note}: {error}"));
        assert_eq!(
            noted,
            game_options(args, pool, focus),
            "cannot resume: the options differ from {note}"
        );
        if size > 0 {
            resume = Some(resume_point(&args.out, args.seed).expect("resume"));
        }
    } else if size == 0 {
        std::fs::write(&note, game_options(args, pool, focus)).expect("options note");
    } else {
        // Appending another run: the note would no longer describe the file.
        let _ = std::fs::remove_file(&note);
    }
    let first = resume.map_or(0, |(game, _)| game);
    let diagnostics = open_diagnostics(args, &diagnostics_path, first);
    let out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .expect("output file");
    if let Some((_, offset)) = resume {
        out.set_len(offset).expect("truncate training output");
    }
    (out, diagnostics, first)
}

fn write_sidecar(args: &Args) -> bool {
    args.record_games || args.diagnostics_every.is_some() || args.variable_nodes
}

/// Keep the sidecar aligned with the training file's resume prefix. Each
/// diagnostic is written before its corresponding training rows.
fn open_diagnostics(args: &Args, path: &str, first: u64) -> Option<std::fs::File> {
    if !write_sidecar(args) {
        return None;
    }
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create_new(!args.resume)
        .create(args.resume && first == 0)
        .open(path)
        .expect("open diagnostics");
    if args.resume {
        let mut reader = std::io::BufReader::new(&mut file);
        let mut bytes = 0;
        let mut line = String::new();
        for game in 0..first {
            line.clear();
            let len = reader.read_line(&mut line).expect("read diagnostic prefix");
            let record: serde_json::Value =
                serde_json::from_str(&line).expect("invalid diagnostic prefix");
            assert_eq!(record["source_game_id"], source_game_id(args.seed, game));
            assert!(line.ends_with('\n'), "unterminated diagnostic record");
            bytes += len as u64;
        }
        file.set_len(bytes).expect("truncate diagnostics");
    }
    Some(file)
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
    let read_pool = |path: &String, selected| {
        RestartPool::read(path, args.max_ply, args.random_plies, args.seed, selected)
            .unwrap_or_else(|err| panic!("restart pool {path}: {err}"))
    };
    let pool = args
        .restart_pool
        .as_ref()
        .map(|path| read_pool(path, false));
    let focus = args.focus_pool.as_ref().map(|path| read_pool(path, true));
    let (mut out, mut diagnostics, first) = open_output(&args, pool.as_ref(), focus.as_ref());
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
            let (args, next, pool, focus) = (&args, &next, pool.as_ref(), focus.as_ref());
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
                    let budget_rng = args
                        .variable_nodes
                        .then(|| Rng::for_game(args.seed ^ 0xAA38_1940_A007_5CA3, game));
                    let mut output = GameOutput::default();
                    let mut restart_rng = Rng::for_game(args.seed ^ 0xAF9C_99B7_186D_54D4, game);
                    let restart = pool.and_then(|pool| pool.choose(focus, &mut restart_rng));
                    let (result, reason) = play_game(
                        args,
                        &mut Rng::for_game(args.seed, game),
                        budget_rng,
                        restart,
                        &mut output,
                    );
                    if send.send((game, result, reason, restart, output)).is_err() {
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
        for (game, result, reason, restart, output) in receive {
            waiting.insert(game, (result, reason, restart, output));
            while let Some((black_result, reason, restart, output)) = waiting.remove(&done) {
                let GameOutput {
                    lines,
                    samples,
                    moves,
                    budgets,
                } = output;
                let game_id = source_game_id(args.seed, done);
                if let Some(out) = &mut diagnostics {
                    let diagnostic = GameDiagnostic {
                        source_game_id: game_id.clone(),
                        result_black: black_result,
                        end: reason,
                        positions: samples,
                        moves: args.record_games.then_some(moves),
                        parent_source_game_id: restart.map(|s| s.parent_id().to_owned()),
                        restart_ply: restart.map(|s| s.ply as u32),
                        focused_restart: restart.is_some_and(|s| s.focused),
                        budgets,
                    };
                    let mut json = serde_json::to_vec(&diagnostic).expect("serialize diagnostics");
                    json.push(b'\n');
                    out.write_all(&json).expect("write diagnostics");
                }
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
