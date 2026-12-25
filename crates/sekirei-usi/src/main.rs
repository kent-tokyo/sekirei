//! Sekirei — USI (Universal Shogi Interface) engine binary.
//!
//! Run: `cargo run --release -p sekirei`
//! Then paste USI commands on stdin.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use sekirei_core::{
    board::Board,
    color::Color,
    dfpn::{DfpnConfig, DfpnOutcome, DfpnResult, DfpnSolver},
    entering_king::{EnteringKingRule, check_declaration},
    eval::{
        NnueOutputMode, set_nnue_output_mode, set_nnue_residual_scale_permille,
        validate_nnue_residual_scale_permille,
    },
    halfkp,
    lazy_smp::{
        LAZY_DEFAULT_FLAGS, LazySmpRootHintEffectiveness, LazySmpSearcher, LazySmpWorkOverlap,
        LazySmpWorkerInfo, LazySmpWorkerTtReuse,
    },
    mcts::{MaterialValue, SharedTreeMcts, SharedTreeMctsConfig},
    movegen::generate_legal_moves,
    nnue::load_evaluator,
    search::{
        AspirationSnapshot, CooperativeRootPrestartStats, CooperativeRootStats,
        CooperativeRootWaitStats, MATE_SCORE, NmpSnapshot, RECURSIVE_SEARCH_STACK_BYTES,
        SearchConfig, SearchDiagnostics, SearchDiagnosticsSnapshot, SearchInfo, Searcher,
        SpecSearchInfo, SpecTaskDrainStats, SpeculativeSearcher,
    },
    sfen::{PositionHistory, RepetitionOutcome, move_to_usi, parse_position_cmd_with_history},
    tt::{Tt, TtWriteSnapshot},
};

#[cfg(feature = "opening-book")]
mod book;
#[cfg(feature = "opening-book")]
mod book_log;
mod declaration;
mod default_eval;
mod go;
mod invariant;
mod mate_cmd;
mod session;
#[cfg(feature = "opening-book")]
use book::{Book, BookProvenance};
#[cfg(feature = "opening-book")]
use book_log::{BookDecisionLogger, DecisionContext};
use declaration::has_declaration_time;
use invariant::DiagCtx;
#[cfg(feature = "opening-book")]
use sekirei_core::sfen::board_to_sfen;
use session::{
    abort_and_join as abort_and_join_inflight_search,
    invalidate_and_join as invalidate_and_join_inflight_search,
    mutate_after_join as mutate_evaluator_after_join,
};
mod backend;
mod options;
mod report;
pub(crate) use backend::*;
pub(crate) use options::*;
pub(crate) use report::*;

// ---- Engine identity ----

const ENGINE_NAME: &str = "Sekirei";
const ENGINE_AUTHOR: &str = "Kentaro Tanabe";
const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_HASH_MB: usize = 64;
const HASH_MB_RANGE: SpinRange = SpinRange::new(1, 2048);
const THREADS_RANGE: SpinRange = SpinRange::new(0, 512);
const SPEC_TOP_N_RANGE: SpinRange = SpinRange::new(0, 512);
const LAZY_FLAGS_RANGE: SpinRange = SpinRange::new(0, 32767);
const MOVE_OVERHEAD_RANGE: SpinRange = SpinRange::new(0, 5000);
const INCREMENT_USE_PERCENT_RANGE: SpinRange = SpinRange::new(0, 100);
const MULTI_PV_RANGE: SpinRange = SpinRange::new(1, 256);
const BOOK_MAX_PLY_RANGE: SpinRange = SpinRange::new(0, 200);
#[cfg(feature = "opening-book")]
const DEFAULT_BOOK_FILE: &str = "data/opening_book.jsonl";
// Keep the USI controller and core speculative pool on one documented stack
// contract for recursive alpha-beta searches.
const SEARCH_STACK_BYTES: usize = RECURSIVE_SEARCH_STACK_BYTES;
// Dedicated speculative-search pool size. Was hardcoded in make_searcher()
// with no USI option (issue #9); this is that same value now exposed as
// the SpecTopN option's default, so not setting it changes nothing.
const DEFAULT_SPEC_TOP_N: usize = 0;
// Lazy SMP behaviour switches (USI option LazyFlags, `lazy_smp::LAZY_*`).
static LAZY_FLAGS: AtomicU32 = AtomicU32::new(LAZY_DEFAULT_FLAGS);
// Opt-in per-node counters for Lazy SMP scaling measurements. Production
// searches keep this false because even relaxed atomics perturb throughput.
static LAZY_DIAGNOSTICS: AtomicBool = AtomicBool::new(false);
static NMP_DIAGNOSTICS: AtomicBool = AtomicBool::new(false);
static ASPIRATION_DIAGNOSTICS: AtomicBool = AtomicBool::new(false);
// MultiPV as last set; `SearchMode=Auto` needs a root-candidate backend for
// MultiPV > 1 (only the speculative searcher reports several root lines).
static AUTO_MULTI_PV: AtomicU32 = AtomicU32::new(1);
// Share (percent) of the Fischer increment added to each move's base time
// (USI option IncrementUsePercent, default 75). 0 restores the historical
// rule, which spreads the increment over the remaining-moves estimate.
static INC_USE_PCT: AtomicU32 = AtomicU32::new(75);
// USI option TimePolicy: 0 = Standard (hard + soft limit), 1 = CsaLegacy
// (the CSA client's historical hard-only budget, kept for comparison matches).
static TIME_POLICY: AtomicU32 = AtomicU32::new(0);
// SpecTopN used by `Auto` for MultiPV analysis (the former default).
const AUTO_MULTI_PV_SPEC_TOP_N: usize = 3;

/// Initialize Rayon's process-global pool before the first search, with a
/// stack budget sufficient for the engine's supported recursive search depth.
/// Rayon permits this only once; later calls intentionally preserve the pool
/// selected by an earlier `Threads` option.
fn ensure_search_pool(threads: usize) {
    let builder = rayon::ThreadPoolBuilder::new().stack_size(SEARCH_STACK_BYTES);
    let builder = if threads == 0 {
        builder
    } else {
        builder.num_threads(threads)
    };
    let _ = builder.build_global();
}

/// Run a top-level USI search with the same stack guarantee as its Rayon
/// workers. A failed spawn is unrecoverable because no valid USI response can
/// be produced without a search controller.
fn spawn_search_thread(task: impl FnOnce() + Send + 'static) -> JoinHandle<()> {
    std::thread::Builder::new()
        .name("sekirei-search".to_owned())
        .stack_size(SEARCH_STACK_BYTES)
        .spawn(task)
        .expect("failed to spawn sekirei search thread")
}

fn emit_declaration_win() {
    println!("bestmove win");
    io::stdout().lock().flush().ok();
}

fn diagnostic_context(
    board: &Board,
    game_counter: u64,
    last_position_cmd: &str,
    weight_path: &str,
    weight_hash: Option<u64>,
    threads: u32,
) -> DiagCtx {
    DiagCtx {
        game_counter,
        last_position_cmd: last_position_cmd.to_owned(),
        weight_path: weight_path.to_owned(),
        weight_hash,
        threads,
        board_hash_at_search_start: board.hash(),
        accumulator_hash_at_search_start: invariant::hash_accumulator(&board.acc),
    }
}

fn main() {
    if let Some(arg) = std::env::args().nth(1)
        && matches!(arg.as_str(), "--version" | "-V")
    {
        println!("Sekirei {ENGINE_VERSION}");
        return;
    }
    if let Some(arg) = std::env::args().nth(1)
        && matches!(arg.as_str(), "--help" | "-h")
    {
        println!(
            "Sekirei {}\n\nUSI shogi engine\n\nUsage:\n  sekirei [NNUE_WEIGHTS]\n  sekirei --version\n  sekirei --help\n\nThe engine reads USI commands from stdin.\nWithout EvalFile or NNUE_WEIGHTS it loads {} from the executable directory\nor the user data directory (~/.local/share/sekirei) if present.\nSEKIREI_EVAL_FILE=<path> overrides that search; SEKIREI_EVAL_FILE=none keeps material evaluation.",
            ENGINE_VERSION,
            default_eval::DEFAULT_WEIGHT_FILE
        );
        return;
    }

    // Optional: load NNUE weights from first command-line argument
    // Usage: cargo run --release -p usi -- weights.bin
    let mut weight_path = String::new();
    let mut weight_hash: Option<u64> = None;
    if let Some(path) = std::env::args().nth(1) {
        match load_evaluator(Path::new(&path)) {
            Ok(format) => {
                sekirei_core::elog!(
                    "info string NNUE weights loaded from {path} ({})",
                    format.as_str()
                );
                weight_hash = invariant::hash_file(&path);
                weight_path = path;
            }
            Err(e) => sekirei_core::elog!("info string weight load failed ({path}): {e}"),
        }
    }
    let binary_hash = std::env::current_exe()
        .ok()
        .and_then(|p| invariant::hash_file(p.to_str()?));

    let stdin = io::stdin();
    let stdout = io::stdout();

    let mut hash_mb = DEFAULT_HASH_MB;
    let mut spec_top_n = DEFAULT_SPEC_TOP_N;
    // Mirrors the USI Threads option; zero means one Lazy SMP worker.
    let mut threads: u32 = 0;
    let mut search_mode = SearchMode::Auto;
    let mut entering_king_rule = EnteringKingRule::NoEnteringKing;
    let mut searcher = make_searcher(hash_mb, spec_top_n, threads_for_lazy_smp(0), search_mode);
    let mut eval_file: Option<String> = None;
    // Set once the default-weight search has run, or when the GUI chose
    // material evaluation with `EvalFile none`.
    let mut default_eval_checked = false;
    // NNUE is intentionally a process-global OnceLock.  Remember the path
    // which filled it so every `isready` barrier (including match-runner's
    // per-game barrier) is quiet and does not attempt a second load.
    let mut loaded_eval_file = (!weight_path.is_empty()).then(|| weight_path.clone());
    let mut move_overhead_ms: u64 = 50;
    let mut multi_pv: u32 = 1;
    #[cfg(feature = "opening-book")]
    let mut use_book = false;
    #[cfg(feature = "opening-book")]
    let mut book_max_ply: usize = 30;
    #[cfg(feature = "opening-book")]
    let mut book_min_confidence: f64 = 0.20;
    #[cfg(feature = "opening-book")]
    let mut book_file = DEFAULT_BOOK_FILE.to_string();
    #[cfg(feature = "opening-book")]
    let mut book: Option<Book> = None;
    #[cfg(feature = "opening-book")]
    let mut book_loaded_path: Option<String> = None;
    #[cfg(feature = "opening-book")]
    let mut book_load_failed = false;
    #[cfg(feature = "opening-book")]
    let mut book_decision_logger = BookDecisionLogger::default();
    #[cfg(feature = "opening-book")]
    let mut book_decision_counter: u64 = 0;

    // Current board position (updated by "position" commands)
    let mut board = Board::startpos();
    let mut position_history = PositionHistory::initial(board.hash());
    // Ply reached by the last "position" command's move list (0 = startpos) --
    // used only to gate book lookups to the opening phase (BookMaxPly).
    #[cfg(feature = "opening-book")]
    let mut current_ply: usize = 0;

    // ---- invariant-check bookkeeping (crates/sekirei-usi/src/invariant.rs) ----
    // Incremented on every "usinewgame" -- carried into a bestmove-illegal
    // diagnostic dump so a failure can be tied back to a specific game in a
    // long-lived process, the way sprint_gate.sh's per-game logs are.
    let mut game_counter: u64 = 0;
    // Raw body of the last "position" command, for the same reason.
    let mut last_position_cmd = String::from("startpos");
    // Abort flag and handle for the currently running search (None if no search in flight)
    let mut search_abort: Option<Arc<AtomicBool>> = None;
    let mut search_handle: Option<JoinHandle<()>> = None;
    // A completed worker may be just about to publish `bestmove` when the
    // GUI replaces the position.  The abort flag alone is cooperative, so a
    // monotonically increasing generation gives publication an exact command
    // boundary: a worker may only publish or retain ponder output for the
    // `go` command that created it.
    let search_generation = Arc::new(AtomicU64::new(0));
    // Set true before aborting a ponder search so the dying thread skips bestmove output
    let suppress_bm: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    // Saved args from `go ponder ...` so ponderhit can restart with real time limits
    let mut ponder_go_args: Option<String> = None;
    // A ponder search may finish before the GUI sends either `ponderhit` or
    // `stop` (a mate-in-one is the usual case).  USI must not send that
    // bestmove early: retain it and associate it with the command that ends
    // the ponder generation instead.
    let ponder_result: Arc<Mutex<Option<SearchResult>>> = Arc::new(Mutex::new(None));
    let mut active_ponder = false;
    // An eligible `go ponder` retains its terminal action until stop/ponderhit.
    let mut pending_declaration = false;
    let mut declaration_waits_for_stop = false;

    for raw in stdin.lock().lines() {
        let Ok(line) = raw else { break };
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }

        let (cmd, rest) = line
            .split_once(' ')
            .map(|(c, r)| (c, r.trim()))
            .unwrap_or((&line, ""));

        match cmd {
            "usi" => {
                println!("id name {ENGINE_NAME}");
                println!("id author {ENGINE_AUTHOR}");
                println!("id version {ENGINE_VERSION}");
                print_spin_option("Hash", DEFAULT_HASH_MB as u64, HASH_MB_RANGE);
                print_spin_option("Threads", 0, THREADS_RANGE);
                println!(
                    "option name SearchMode type combo default Auto var Auto var Speculative var LazySMP var Dfpn var SharedMcts"
                );
                println!(
                    "option name EnteringKingRule type combo default NoEnteringKing var NoEnteringKing var CSARule27"
                );
                print_spin_option("SpecTopN", DEFAULT_SPEC_TOP_N as u64, SPEC_TOP_N_RANGE);
                print_spin_option("LazyFlags", u64::from(LAZY_DEFAULT_FLAGS), LAZY_FLAGS_RANGE);
                println!("option name LazyDiagnostics type check default false");
                println!("option name NmpDiagnostics type check default false");
                println!("option name AspirationDiagnostics type check default false");
                print_spin_option("MoveOverhead", 50, MOVE_OVERHEAD_RANGE);
                print_spin_option("IncrementUsePercent", 75, INCREMENT_USE_PERCENT_RANGE);
                println!(
                    "option name TimePolicy type combo default Standard var Standard var CsaLegacy"
                );
                println!("option name Ponder type check default false");
                print_spin_option("MultiPV", 1, MULTI_PV_RANGE);
                println!("option name EvalFile type string default ");
                println!(
                    "option name NnueOutput type combo default absolute var absolute var residual-material"
                );
                println!(
                    "option name NnueResidualScalePermille type spin default 1000 min 0 max 2000"
                );
                println!(
                    "option name FV_SCALE type spin default {} min 1 max 128",
                    halfkp::DEFAULT_FV_SCALE
                );
                #[cfg(feature = "opening-book")]
                {
                    println!("option name UseBook type check default false");
                    print_spin_option("BookMaxPly", 30, BOOK_MAX_PLY_RANGE);
                    println!("option name BookMinConfidence type string default 0.20");
                    println!("option name BookFile type string default {DEFAULT_BOOK_FILE}");
                    println!("option name BookDecisionLog type string default");
                    println!("option name BookExperimentId type string default default");
                }
                #[cfg(feature = "tune")]
                for spec in sekirei_core::search::params::ALL {
                    println!(
                        "option name T_{} type spin default {} min {} max {}",
                        spec.name, spec.default, spec.min, spec.max
                    );
                }
                println!("usiok");
                stdout.lock().flush().ok();
            }

            "isready" => {
                // Without EvalFile or a command-line weight, look once for
                // the recommended weight (see default_eval.rs).
                if eval_file.is_none() && loaded_eval_file.is_none() && !default_eval_checked {
                    default_eval_checked = true;
                    match default_eval::discover(&default_eval::SearchEnv::from_process()) {
                        default_eval::Discovery::Disabled => {}
                        default_eval::Discovery::Found(path) => {
                            let path = path.display().to_string();
                            println!("info string default EvalFile {path}");
                            eval_file = Some(path);
                        }
                        default_eval::Discovery::NotFound(paths) => {
                            let checked = paths
                                .iter()
                                .map(|p| p.display().to_string())
                                .collect::<Vec<_>>()
                                .join(", ");
                            println!(
                                "info string evaluator material: no EvalFile and {} not found (checked {checked}); run scripts/install_default_weights.sh or set EvalFile",
                                default_eval::DEFAULT_WEIGHT_FILE
                            );
                        }
                    }
                }
                if let Some(ref path) = eval_file
                    && loaded_eval_file.as_deref() != Some(path.as_str())
                {
                    if let Some(loaded) = &loaded_eval_file {
                        println!(
                            "info string weight load failed: EvalFile switch rejected; already loaded {loaded}; restart the engine to use {path}"
                        );
                    } else {
                        let loaded = mutate_evaluator_after_join(
                            &mut search_abort,
                            &mut search_handle,
                            || match load_evaluator(Path::new(path)) {
                                Ok(format) => {
                                    println!("info string NNUE weights loaded from {path}");
                                    println!("info string evaluator format {}", format.as_str());
                                    true
                                }
                                Err(e) => {
                                    println!("info string weight load failed: {e}");
                                    false
                                }
                            },
                        );
                        if loaded {
                            // The board and searcher were constructed before
                            // the load. Refresh the accumulator and rebuild
                            // the backend so its optional NNUE cache observes
                            // the newly active global evaluator.
                            board.refresh_acc();
                            weight_hash = invariant::hash_file(path);
                            weight_path = path.clone();
                            searcher = make_searcher(
                                hash_mb,
                                spec_top_n,
                                threads_for_lazy_smp(threads),
                                search_mode,
                            );
                            loaded_eval_file = Some(path.clone());
                        }
                    }
                }
                #[cfg(feature = "opening-book")]
                if use_book && book_loaded_path.as_deref() != Some(book_file.as_str()) {
                    match Book::load(&book_file) {
                        Ok(b) => {
                            let provenance = match b.provenance() {
                                BookProvenance::Versioned {
                                    schema_version,
                                    producer_version,
                                    build_config,
                                    build_config_fingerprint,
                                } => format!(
                                    "schema={schema_version} producer={producer_version} build_config={build_config} build_config_fingerprint={build_config_fingerprint}"
                                ),
                                BookProvenance::LegacyFingerprint => {
                                    "legacy-fingerprint".to_string()
                                }
                                BookProvenance::Headerless => "headerless".to_string(),
                            };
                            println!(
                                "info string opening book loaded from {book_file} ({} positions; {provenance})",
                                b.len(),
                            );
                            book = Some(b);
                            book_loaded_path = Some(book_file.clone());
                            book_load_failed = false;
                        }
                        Err(e) => {
                            println!("info string opening book load failed ({book_file}): {e}");
                            book = None;
                            book_loaded_path = Some(book_file.clone()); // don't retry every isready
                            book_load_failed = true;
                        }
                    }
                }
                println!("readyok");
                stdout.lock().flush().ok();
            }

            "setoption" => {
                // "setoption name <Name> value <Value>"
                let parts: Vec<&str> = rest.split_whitespace().collect();
                let option_name = parts.get(1).copied();
                // GUIs send the standard `USI_Hash` (the USI protocol's
                // table size option) whether or not the engine lists it.
                if matches!(option_name, Some("Hash" | "USI_Hash"))
                    && let Some(mb) =
                        parse_spin_option_or_report(&parts, option_name.unwrap(), HASH_MB_RANGE)
                {
                    abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                    hash_mb = mb as usize;
                    searcher = make_searcher(
                        hash_mb,
                        spec_top_n,
                        threads_for_lazy_smp(threads),
                        search_mode,
                    );
                } else if let Some(name) = option_name.and_then(|n| n.strip_prefix("T_")) {
                    // Search constants for self-play tuning (builds with the
                    // `tune` feature only).
                    let value = parts.get(3).and_then(|v| v.parse::<i32>().ok());
                    if !value.is_some_and(|v| sekirei_core::search::params::set(name, v)) {
                        println!(
                            "info string cannot set T_{name}: unknown, bad value, or a build without the tune feature"
                        );
                    }
                } else if matches!(
                    option_name,
                    Some("LazyDiagnostics" | "NmpDiagnostics" | "AspirationDiagnostics")
                ) {
                    let Some(enabled) = parse_check_option_or_report(&parts, option_name.unwrap())
                    else {
                        continue;
                    };
                    abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                    if option_name == Some("LazyDiagnostics") {
                        LAZY_DIAGNOSTICS.store(enabled, Ordering::Relaxed);
                    } else if option_name == Some("NmpDiagnostics") {
                        NMP_DIAGNOSTICS.store(enabled, Ordering::Relaxed);
                    } else {
                        ASPIRATION_DIAGNOSTICS.store(enabled, Ordering::Relaxed);
                    }
                    searcher = make_searcher(
                        hash_mb,
                        spec_top_n,
                        threads_for_lazy_smp(threads),
                        search_mode,
                    );
                } else if option_name == Some("LazyFlags")
                    && let Some(flags) =
                        parse_spin_option_or_report(&parts, "LazyFlags", LAZY_FLAGS_RANGE)
                {
                    abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                    LAZY_FLAGS.store(flags as u32, Ordering::Relaxed);
                    searcher = make_searcher(
                        hash_mb,
                        spec_top_n,
                        threads_for_lazy_smp(threads),
                        search_mode,
                    );
                } else if option_name == Some("SpecTopN")
                    && let Some(top_n) =
                        parse_spin_option_or_report(&parts, "SpecTopN", SPEC_TOP_N_RANGE)
                {
                    // Same abort+join requirement as Hash just above, and for the
                    // identical reason: this rebuilds the searcher's dedicated
                    // speculative-search pool, which the in-flight search's own
                    // Arc<SpeculativeSearcher> clone is unaffected by, but nothing
                    // else here would otherwise block the main loop from moving on
                    // to the next command before that search's bestmove is printed.
                    abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                    spec_top_n = top_n as usize;
                    searcher = make_searcher(
                        hash_mb,
                        spec_top_n,
                        threads_for_lazy_smp(threads),
                        search_mode,
                    );
                } else if option_name == Some("Threads")
                    && let Some(worker_count) =
                        parse_spin_option_or_report(&parts, "Threads", THREADS_RANGE)
                {
                    threads = worker_count as u32;
                    ensure_search_pool(worker_count as usize);
                    if matches!(search_mode, SearchMode::LazySmp | SearchMode::Auto) {
                        abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                        searcher = make_searcher(
                            hash_mb,
                            spec_top_n,
                            threads_for_lazy_smp(threads),
                            search_mode,
                        );
                    }
                } else if option_name == Some("SearchMode")
                    && let Some(mode) = parts.get(3)
                {
                    let new_mode = match *mode {
                        "Auto" => SearchMode::Auto,
                        "LazySMP" => SearchMode::LazySmp,
                        "Speculative" => SearchMode::Speculative,
                        "Dfpn" => SearchMode::Dfpn,
                        "SharedMcts" => SearchMode::SharedMcts,
                        _ => continue,
                    };
                    abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                    search_mode = new_mode;
                    searcher = make_searcher(
                        hash_mb,
                        spec_top_n,
                        threads_for_lazy_smp(threads),
                        search_mode,
                    );
                } else if option_name == Some("EnteringKingRule") {
                    let new_rule = match parts.get(3).copied() {
                        Some("NoEnteringKing") => EnteringKingRule::NoEnteringKing,
                        Some("CSARule27") => EnteringKingRule::CsaRule27,
                        _ => {
                            println!("info string invalid EnteringKingRule value");
                            continue;
                        }
                    };
                    if entering_king_rule != new_rule {
                        invalidate_and_join_inflight_search(
                            &search_generation,
                            &mut search_abort,
                            &mut search_handle,
                        );
                        pending_declaration = false;
                        declaration_waits_for_stop = false;
                        active_ponder = false;
                        ponder_go_args = None;
                        ponder_result
                            .lock()
                            .expect("ponder result lock poisoned")
                            .take();
                        searcher.clear_tt();
                        entering_king_rule = new_rule;
                    }
                } else if option_name == Some("IncrementUsePercent")
                    && let Some(percent) = parse_spin_option_or_report(
                        &parts,
                        "IncrementUsePercent",
                        INCREMENT_USE_PERCENT_RANGE,
                    )
                {
                    INC_USE_PCT.store(percent as u32, Ordering::Relaxed);
                } else if option_name == Some("TimePolicy") {
                    match parts.get(3).copied() {
                        Some("Standard") => TIME_POLICY.store(0, Ordering::Relaxed),
                        Some("CsaLegacy") => TIME_POLICY.store(1, Ordering::Relaxed),
                        other => println!(
                            "info string invalid TimePolicy value {}; expected Standard or CsaLegacy",
                            other.unwrap_or("")
                        ),
                    }
                } else if option_name == Some("MoveOverhead")
                    && let Some(overhead) =
                        parse_spin_option_or_report(&parts, "MoveOverhead", MOVE_OVERHEAD_RANGE)
                {
                    move_overhead_ms = overhead;
                } else if option_name == Some("MultiPV")
                    && let Some(value) =
                        parse_spin_option_or_report(&parts, "MultiPV", MULTI_PV_RANGE)
                {
                    multi_pv = value as u32;
                    let before = AUTO_MULTI_PV.swap(multi_pv, Ordering::Relaxed);
                    if search_mode == SearchMode::Auto && (before > 1) != (multi_pv > 1) {
                        abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                        searcher = make_searcher(
                            hash_mb,
                            spec_top_n,
                            threads_for_lazy_smp(threads),
                            search_mode,
                        );
                    }
                } else if parts.get(1) == Some(&"EvalFile") {
                    // value may contain spaces (e.g. paths with spaces)
                    if let Some(val) = rest.split_once("value ").map(|(_, v)| v.trim())
                        && !val.is_empty()
                    {
                        if default_eval::is_material_keyword(val) {
                            // Explicit material evaluation: skip discovery.
                            eval_file = None;
                            default_eval_checked = true;
                        } else {
                            eval_file = Some(val.to_string());
                        }
                    }
                } else if parts.get(1) == Some(&"NnueOutput") {
                    let mode = match parts.get(3).copied() {
                        Some("absolute") => NnueOutputMode::Absolute,
                        Some("residual-material") => NnueOutputMode::ResidualMaterial,
                        Some(value) => {
                            println!(
                                "info string invalid NnueOutput {value}; expected absolute or residual-material"
                            );
                            continue;
                        }
                        None => continue,
                    };
                    // TT scores depend on the evaluator, so never retain entries
                    // across a semantic switch.  The default is absolute and
                    // residual files require their training sidecar to be checked
                    // by the caller before this option is selected.
                    mutate_evaluator_after_join(&mut search_abort, &mut search_handle, || {
                        set_nnue_output_mode(mode)
                    });
                    searcher = make_searcher(
                        hash_mb,
                        spec_top_n,
                        threads_for_lazy_smp(threads),
                        search_mode,
                    );
                    println!("info string NNUE output mode {}", mode.as_str());
                } else if parts.get(1) == Some(&"NnueResidualScalePermille") {
                    let Some(scale) = parts.get(3).and_then(|value| value.parse::<u16>().ok())
                    else {
                        println!(
                            "info string invalid NnueResidualScalePermille; expected 0..=2000"
                        );
                        continue;
                    };
                    if let Err(error) = validate_nnue_residual_scale_permille(scale) {
                        println!("info string invalid NnueResidualScalePermille: {error}");
                        continue;
                    }
                    // A residual-scale change alters every static evaluation,
                    // so cached bounds from the prior scale cannot be reused.
                    // Validation must remain side-effect-free: only update the
                    // global scale after the old search has fully joined.
                    mutate_evaluator_after_join(&mut search_abort, &mut search_handle, || {
                        set_nnue_residual_scale_permille(scale)
                            .expect("residual scale was validated before search shutdown")
                    });
                    searcher = make_searcher(
                        hash_mb,
                        spec_top_n,
                        threads_for_lazy_smp(threads),
                        search_mode,
                    );
                    println!("info string NNUE residual scale {scale} permille");
                } else if parts.get(1) == Some(&"FV_SCALE") {
                    // Output divisor for external HalfKP networks. Some
                    // published networks recommend a value other than 16.
                    let Some(scale) = parts.get(3).and_then(|value| value.parse::<i32>().ok())
                    else {
                        println!("info string invalid FV_SCALE; expected 1..=128");
                        continue;
                    };
                    if !(1..=128).contains(&scale) {
                        println!("info string invalid FV_SCALE; expected 1..=128");
                        continue;
                    }
                    mutate_evaluator_after_join(&mut search_abort, &mut search_handle, || {
                        halfkp::set_fv_scale(scale).expect("FV_SCALE was validated")
                    });
                    searcher = make_searcher(
                        hash_mb,
                        spec_top_n,
                        threads_for_lazy_smp(threads),
                        search_mode,
                    );
                    println!("info string FV_SCALE {scale}");
                } else if cfg!(feature = "opening-book") && parts.get(1) == Some(&"UseBook") {
                    #[cfg(feature = "opening-book")]
                    if let Some(v) = parts.get(3) {
                        use_book = *v == "true";
                    }
                } else if cfg!(feature = "opening-book")
                    && option_name == Some("BookMaxPly")
                    && let Some(_max_ply) =
                        parse_spin_option_or_report(&parts, "BookMaxPly", BOOK_MAX_PLY_RANGE)
                {
                    #[cfg(feature = "opening-book")]
                    {
                        book_max_ply = _max_ply as usize;
                    }
                } else if cfg!(feature = "opening-book")
                    && option_name == Some("BookMinConfidence")
                    && let Some(_confidence) =
                        parse_unit_interval_option_or_report(&parts, "BookMinConfidence")
                {
                    #[cfg(feature = "opening-book")]
                    {
                        book_min_confidence = _confidence;
                    }
                } else if cfg!(feature = "opening-book")
                    && parts.get(1) == Some(&"BookFile")
                    && let Some(val) = rest.split_once("value ").map(|(_, v)| v.trim())
                    && !val.is_empty()
                {
                    #[cfg(feature = "opening-book")]
                    {
                        book_file = val.to_string();
                        book = None;
                        book_loaded_path = None;
                        book_load_failed = false;
                    }
                } else if cfg!(feature = "opening-book") && parts.get(1) == Some(&"BookDecisionLog")
                {
                    #[cfg(feature = "opening-book")]
                    {
                        let value = rest
                            .split_once("value ")
                            .map(|(_, value)| value.trim())
                            .unwrap_or("");
                        let experiment = book_decision_logger.experiment_id().to_string();
                        book_decision_logger.configure(value, &experiment);
                    }
                } else if cfg!(feature = "opening-book")
                    && parts.get(1) == Some(&"BookExperimentId")
                {
                    #[cfg(feature = "opening-book")]
                    {
                        let value = rest
                            .split_once("value ")
                            .map(|(_, value)| value.trim())
                            .unwrap_or("default");
                        book_decision_logger.set_experiment_id(value);
                    }
                }
            }

            "usinewgame" => {
                invalidate_and_join_inflight_search(
                    &search_generation,
                    &mut search_abort,
                    &mut search_handle,
                );
                active_ponder = false;
                pending_declaration = false;
                declaration_waits_for_stop = false;
                ponder_go_args = None;
                ponder_result
                    .lock()
                    .expect("ponder result lock poisoned")
                    .take();
                suppress_bm.store(false, Ordering::Relaxed);
                board = Board::startpos();
                position_history = PositionHistory::initial(board.hash());
                #[cfg(feature = "opening-book")]
                {
                    current_ply = 0;
                    book_decision_counter = 0;
                }
                last_position_cmd = String::from("startpos");
                searcher.clear_tt();
                game_counter += 1;
            }

            "position" => {
                // `position` supersedes the old question at command arrival,
                // not only after the replacement position parses.  Parsing a
                // long move list can take long enough for the old worker to
                // publish in the meantime, and malformed input must fail
                // closed instead of leaving the old search alive.
                invalidate_and_join_inflight_search(
                    &search_generation,
                    &mut search_abort,
                    &mut search_handle,
                );
                active_ponder = false;
                pending_declaration = false;
                declaration_waits_for_stop = false;
                ponder_go_args = None;
                ponder_result
                    .lock()
                    .expect("ponder result lock poisoned")
                    .take();
                suppress_bm.store(false, Ordering::Relaxed);

                match parse_position_cmd_with_history(rest) {
                    Ok((b, history)) => {
                        board = b;
                        position_history = history;
                        // Only gates book lookups (BookMaxPly) -- doesn't need to
                        // handle every conceivable "position" form, just the
                        // "startpos moves ..." shape this project's own tooling
                        // always sends.
                        #[cfg(feature = "opening-book")]
                        {
                            current_ply = rest
                                .split_whitespace()
                                .skip_while(|&t| t != "moves")
                                .skip(1)
                                .count();
                        }
                        last_position_cmd = rest.to_string();
                        // Must run before any search on this position -- an
                        // already-desynced board must never be allowed to
                        // search at all, since its bestmove would be answering
                        // the wrong question. Panics (stderr diagnostics) on
                        // mismatch instead of returning, by design. Replays the
                        // move list independently against a shadow board (not
                        // just the base SFEN) -- see invariant.rs's
                        // verify_position_replay doc comment for why.
                        invariant::verify_position_replay(
                            rest,
                            &board,
                            &invariant::ReplayDiagCtx {
                                game_counter,
                                weight_path: weight_path.clone(),
                                weight_hash,
                                binary_hash,
                            },
                        );
                    }
                    Err(e) => sekirei_core::elog!("position error: {e}"),
                }
            }

            "go" => {
                // Abort any in-flight search and join before starting a new one.
                // suppress_bm stays false so the dying thread still emits bestmove.
                abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                if let Some(time_limit) = mate_cmd::parse_go_mate(rest) {
                    // Tsume search: answers with `checkmate ...`, never `bestmove`.
                    active_ponder = false;
                    ponder_go_args = None;
                    pending_declaration = false;
                    declaration_waits_for_stop = false;
                    suppress_bm.store(false, Ordering::Relaxed);
                    let generation = search_generation.fetch_add(1, Ordering::AcqRel) + 1;
                    let stop = Arc::new(AtomicBool::new(false));
                    search_abort = Some(Arc::clone(&stop));
                    let limits = mate_cmd::limits(time_limit, stop);
                    let board2 = board.clone();
                    let search_generation2 = Arc::clone(&search_generation);
                    search_handle = Some(spawn_search_thread(move || {
                        let started = Instant::now();
                        let report = sekirei_core::mate::solve_mate_report(&board2, limits);
                        if search_generation2.load(Ordering::Acquire) != generation {
                            return;
                        }
                        let elapsed_ms = started.elapsed().as_millis() as u64;
                        let mut out = io::stdout().lock();
                        for line in mate_cmd::render(&report, elapsed_ms) {
                            writeln!(out, "{line}").ok();
                        }
                        out.flush().ok();
                    }));
                    continue;
                }
                let pondering = rest.split_whitespace().any(|t| t == "ponder");
                let infinite = rest.split_whitespace().any(|t| t == "infinite");
                active_ponder = pondering;
                pending_declaration = false;
                declaration_waits_for_stop = false;
                ponder_result
                    .lock()
                    .expect("ponder result lock poisoned")
                    .take();
                if pondering {
                    ponder_go_args = Some(rest.to_string());
                } else {
                    ponder_go_args = None;
                }
                // Reset suppress flag now that the previous thread has joined.
                suppress_bm.store(false, Ordering::Relaxed);
                let generation = search_generation.fetch_add(1, Ordering::AcqRel) + 1;

                if position_history.outcome_at_current_position().is_none()
                    && has_declaration_time(rest, board.side_to_move)
                    && check_declaration(&board, entering_king_rule).eligible()
                {
                    if pondering || infinite {
                        pending_declaration = true;
                        declaration_waits_for_stop = infinite;
                    } else {
                        emit_declaration_win();
                    }
                    continue;
                }

                // Book lookup: skip search entirely for a known opening
                // position, within BookMaxPly. Not applied while pondering --
                // that has its own ponderhit/new-position protocol flow that
                // an instant book bestmove would short-circuit incorrectly.
                #[cfg(feature = "opening-book")]
                if !pondering && book_decision_logger.enabled() {
                    book_decision_counter += 1;
                    let sfen = board_to_sfen(&board);
                    let mut candidates = Vec::new();
                    let mut selected = None;
                    let fallback_reason = if !use_book {
                        Some("use_book_false")
                    } else if current_ply >= book_max_ply {
                        Some("past_book_max_ply")
                    } else if let Some(loaded_book) = &book {
                        let decision = loaded_book.decision(&sfen, &board, book_min_confidence);
                        candidates = decision.candidates;
                        selected = decision.selected;
                        decision.fallback_reason
                    } else if book_load_failed {
                        Some("load_failure")
                    } else {
                        Some("book_unavailable")
                    };
                    let selected_action = selected.map(move_to_usi);
                    let experiment_id = book_decision_logger.experiment_id();
                    if let Err(error) = book_decision_logger.decision(DecisionContext {
                        experiment_id,
                        game_counter,
                        decision_counter: book_decision_counter,
                        ply: current_ply,
                        sfen: &sfen,
                        use_book,
                        book_max_ply,
                        book_min_confidence,
                        book_sha256: book.as_ref().map(Book::sha256),
                        book_schema_version: book.as_ref().and_then(Book::schema_version),
                        book_producer_version: book.as_ref().and_then(Book::producer_version),
                        build_config_fingerprint: book
                            .as_ref()
                            .and_then(Book::build_config_fingerprint),
                        candidates: &candidates,
                        selected_action: selected_action.as_deref(),
                        action_source: if selected.is_some() { "book" } else { "search" },
                        fallback_reason,
                    }) {
                        println!("info string book decision log failed: {error}");
                    }
                    if let Some(mv) = selected {
                        println!("info string book move");
                        invariant::assert_legal_bestmove(
                            &board,
                            mv,
                            &diagnostic_context(
                                &board,
                                game_counter,
                                &last_position_cmd,
                                &weight_path,
                                weight_hash,
                                threads,
                            ),
                        );
                        println!("bestmove {}", move_to_usi(mv));
                        stdout.lock().flush().ok();
                        continue;
                    }
                } else if !pondering
                    && use_book
                    && current_ply < book_max_ply
                    && let Some(loaded_book) = &book
                    && let Some(mv) =
                        loaded_book.lookup(&board_to_sfen(&board), &board, book_min_confidence)
                {
                    println!("info string book move");
                    invariant::assert_legal_bestmove(
                        &board,
                        mv,
                        &diagnostic_context(
                            &board,
                            game_counter,
                            &last_position_cmd,
                            &weight_path,
                            weight_hash,
                            threads,
                        ),
                    );
                    println!("bestmove {}", move_to_usi(mv));
                    stdout.lock().flush().ok();
                    continue;
                }

                let config = parse_go(
                    rest,
                    board.side_to_move,
                    move_overhead_ms,
                    pondering,
                    multi_pv,
                );
                ensure_search_pool(threads as usize);
                searcher.reset_abort_flag();
                let abort = searcher.abort_flag();
                search_abort = Some(abort);

                let searcher2 = Arc::clone(&searcher);
                let mut board2 = board.clone();
                let position_history2 = position_history.clone();
                let suppress2 = Arc::clone(&suppress_bm);
                let ponder_result2 = Arc::clone(&ponder_result);
                let search_generation2 = Arc::clone(&search_generation);
                let diag_ctx = diagnostic_context(
                    &board,
                    game_counter,
                    &last_position_cmd,
                    &weight_path,
                    weight_hash,
                    threads,
                );

                search_handle = Some(spawn_search_thread(move || {
                    let info = searcher2.search(&mut board2, config, &position_history2);

                    if pondering {
                        if search_generation2.load(Ordering::Acquire) == generation {
                            *ponder_result2.lock().expect("ponder result lock poisoned") =
                                Some(info);
                        }
                        return;
                    }
                    if search_generation2.load(Ordering::Acquire) != generation
                        || suppress2.load(Ordering::Relaxed)
                    {
                        return; // ponderhit aborted this search; caller starts a new one
                    }
                    emit_search_result(&searcher2, &mut board2, info, &diag_ctx);
                }));
            }

            "stop" => {
                let was_pondering = active_ponder;
                abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                active_ponder = false;
                ponder_go_args = None;
                if pending_declaration {
                    pending_declaration = false;
                    declaration_waits_for_stop = false;
                    emit_declaration_win();
                    continue;
                }
                if was_pondering
                    && let Some(info) = ponder_result
                        .lock()
                        .expect("ponder result lock poisoned")
                        .take()
                {
                    let diag_ctx = diagnostic_context(
                        &board,
                        game_counter,
                        &last_position_cmd,
                        &weight_path,
                        weight_hash,
                        threads,
                    );
                    emit_search_result(&searcher, &mut board, info, &diag_ctx);
                }
            }

            "ponderhit" => {
                if !active_ponder {
                    continue;
                }
                if pending_declaration {
                    active_ponder = false;
                    ponder_go_args = None;
                    if !declaration_waits_for_stop {
                        pending_declaration = false;
                        emit_declaration_win();
                    }
                    continue;
                }
                // If ponder already completed (notably a forced mate), return
                // that single retained response.  Otherwise discard the
                // aborted partial search and restart with real time limits.
                let completed = search_handle.as_ref().is_some_and(JoinHandle::is_finished);
                abort_and_join_inflight_search(&mut search_abort, &mut search_handle);
                active_ponder = false;
                if completed
                    && let Some(info) = ponder_result
                        .lock()
                        .expect("ponder result lock poisoned")
                        .take()
                {
                    ponder_go_args = None;
                    let diag_ctx = diagnostic_context(
                        &board,
                        game_counter,
                        &last_position_cmd,
                        &weight_path,
                        weight_hash,
                        threads,
                    );
                    emit_search_result(&searcher, &mut board, info, &diag_ctx);
                    continue;
                }
                ponder_result
                    .lock()
                    .expect("ponder result lock poisoned")
                    .take();
                suppress_bm.store(false, Ordering::Relaxed);
                if let Some(ref args) = ponder_go_args.take() {
                    let config =
                        parse_go(args, board.side_to_move, move_overhead_ms, false, multi_pv);
                    ensure_search_pool(threads as usize);
                    searcher.reset_abort_flag();
                    let abort = searcher.abort_flag();
                    search_abort = Some(abort);
                    let searcher2 = Arc::clone(&searcher);
                    let mut board2 = board.clone();
                    let position_history2 = position_history.clone();
                    let suppress2 = Arc::clone(&suppress_bm);
                    let generation = search_generation.fetch_add(1, Ordering::AcqRel) + 1;
                    let search_generation2 = Arc::clone(&search_generation);
                    let diag_ctx = diagnostic_context(
                        &board,
                        game_counter,
                        &last_position_cmd,
                        &weight_path,
                        weight_hash,
                        threads,
                    );
                    search_handle = Some(spawn_search_thread(move || {
                        let info = searcher2.search(&mut board2, config, &position_history2);
                        if search_generation2.load(Ordering::Acquire) != generation
                            || suppress2.load(Ordering::Relaxed)
                        {
                            return;
                        }
                        emit_search_result(&searcher2, &mut board2, info, &diag_ctx);
                    }));
                }
            }

            "gameover" => {
                // The game is over, so no search has an answer left to give.
                // A ponder search has no limits and would otherwise keep
                // running until the next `position` or `usinewgame`.
                invalidate_and_join_inflight_search(
                    &search_generation,
                    &mut search_abort,
                    &mut search_handle,
                );
                ponder_result
                    .lock()
                    .expect("ponder result lock poisoned")
                    .take();
                pending_declaration = false;
                declaration_waits_for_stop = false;
                active_ponder = false;
                ponder_go_args = None;
                #[cfg(feature = "opening-book")]
                if let Err(error) = book_decision_logger.terminal(game_counter, rest) {
                    println!("info string book decision log failed: {error}");
                }
            }

            "quit" => {
                invalidate_and_join_inflight_search(
                    &search_generation,
                    &mut search_abort,
                    &mut search_handle,
                );
                break;
            }

            _ => {
                sekirei_core::elog!("unknown command: '{cmd}'");
            }
        }
    }

    // A GUI or CSA adapter may terminate by closing stdin instead of sending
    // `quit`.  Dropping a JoinHandle would detach the search worker, so apply
    // the same abort-and-join barrier on every input-loop exit.
    invalidate_and_join_inflight_search(&search_generation, &mut search_abort, &mut search_handle);
}

// ---- Helpers ----

fn threads_for_lazy_smp(threads: u32) -> usize {
    threads.max(1) as usize
}

fn make_searcher(
    hash_mb: usize,
    spec_top_n: usize,
    threads: usize,
    mode: SearchMode,
) -> Arc<SearchBackend> {
    Arc::new(match mode {
        SearchMode::Auto if AUTO_MULTI_PV.load(Ordering::Relaxed) > 1 => {
            SearchBackend::speculative(hash_mb, AUTO_MULTI_PV_SPEC_TOP_N)
        }
        SearchMode::Auto if threads <= 1 => SearchBackend::speculative(hash_mb, 0),
        SearchMode::Auto => SearchBackend::lazy_smp(hash_mb, threads),
        SearchMode::Speculative => SearchBackend::speculative(hash_mb, spec_top_n),
        SearchMode::LazySmp => SearchBackend::lazy_smp(hash_mb, threads),
        SearchMode::Dfpn => SearchBackend::dfpn(),
        SearchMode::SharedMcts => SearchBackend::shared_mcts(),
    })
}

// ---- Go command time-control parsing ----

fn parse_go(
    args: &str,
    side: Color,
    overhead_ms: u64,
    pondering: bool,
    multi_pv: u32,
) -> SearchConfig {
    go::parse(
        args,
        side,
        overhead_ms,
        pondering,
        multi_pv,
        u64::from(INC_USE_PCT.load(Ordering::Relaxed)),
        if TIME_POLICY.load(Ordering::Relaxed) == 1 {
            go::TimePolicy::CsaLegacy
        } else {
            go::TimePolicy::Standard
        },
    )
}

// Not named `tests.rs`: cargo-llvm-cov drops such files from the coverage gate.
#[cfg(test)]
#[path = "unit.rs"]
mod tests;
