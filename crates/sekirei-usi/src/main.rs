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
mod engine;
mod options;
mod report;
pub(crate) use backend::*;
use engine::Engine;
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

    let mut engine = Engine::new(weight_path, weight_hash, binary_hash);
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

        if !engine.handle(cmd, rest) {
            break;
        }
    }

    // A GUI or CSA adapter may terminate by closing stdin instead of sending
    // `quit`.  Dropping a JoinHandle would detach the search worker, so apply
    // the same abort-and-join barrier on every input-loop exit.
    engine.shutdown();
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
