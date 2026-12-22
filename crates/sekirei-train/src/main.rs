// Checkpoint metadata's `json!` invocation has grown past the default
// macro recursion limit (many `.meta.json` fields, several per-neuron
// arrays).
#![recursion_limit = "512"]

//! Sekirei NNUE trainer — supervised learning from CSA game files.
//!
//! # Usage
//!
//!   cargo run --release -p train -- --games /path/to/csa_dir --output weights.bin
//!
//! # Data
//!
//! Download floodgate game archives from:
//!   <http://wdoor.c.u-tokyo.ac.jp/shogi/>
//! Extract .csa files into a directory and pass it as --games.

mod artifact_io;
mod book;
mod csa;
mod dataset_reader;
mod diagnostics;
mod exporter;
mod position_dataset;
mod position_store;
mod positions;
mod scored;
mod teacher_cache;
mod trainer;

use std::collections::{BTreeMap, HashMap};
use std::fmt::Display;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sekirei_core::board::Board;
use sekirei_core::{
    eval::{NnueOutputMode, set_nnue_output_mode},
    nnue::{load_weights, save_weights},
    sfen::{board_to_sfen, move_from_usi, move_to_usi},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use artifact_io::{copy_atomic, write_atomic, write_atomic_stream};
use csa::{CsaGame, parse_csa};
use exporter::export_game;
use position_dataset::{PositionDataset, PositionStorage};
use scored::load_scored;
use trainer::{ConflictMaskLayer, FreezeLayer, LrSchedule, ReplayComponent, Trainer};

// ---- CLI argument parsing ----

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TeacherEval {
    Material,
    Nnue,
}

/// Meaning of the trained NNUE output.  This is distinct from the teacher:
/// teachers and their cache always store absolute centipawns, while this mode
/// chooses whether the model learns that full score or its material residual.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NnueOutput {
    Absolute,
    ResidualMaterial,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RankingObjective {
    Pairwise,
    ListwiseSoftmax,
}

/// How much a pairwise root-ranking update trusts an external teacher gap.
///
/// `Uniform` preserves the historical behavior. `CappedTeacherGap` is an
/// explicit diagnostic mode: ordinary centipawn pairs are weighted by their
/// teacher gap up to one listwise-temperature (400cp), while mate ordinals
/// remain unit-weighted because they deliberately have no fabricated cp unit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RankingPairWeighting {
    Uniform,
    CappedTeacherGap,
}

impl RankingPairWeighting {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "uniform" => Ok(Self::Uniform),
            "capped-teacher-gap" => Ok(Self::CappedTeacherGap),
            _ => Err(format!(
                "unknown --ranking-pair-weighting {value:?}; expected uniform or capped-teacher-gap"
            )),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::CappedTeacherGap => "capped-teacher-gap",
        }
    }

    fn weight(self, teacher_margin: i32, label_kind: RankingLabelKind) -> f32 {
        if label_kind != RankingLabelKind::Centipawn {
            return 1.0;
        }
        match self {
            Self::CappedTeacherGap => (teacher_margin as f32 / 400.0).clamp(0.05, 1.0),
            Self::Uniform => 1.0,
        }
    }
}

impl RankingObjective {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "pairwise" => Ok(Self::Pairwise),
            "listwise-softmax" => Ok(Self::ListwiseSoftmax),
            _ => Err(format!(
                "unknown --ranking-objective {value:?}; expected pairwise or listwise-softmax"
            )),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Pairwise => "pairwise",
            Self::ListwiseSoftmax => "listwise-softmax",
        }
    }
}

impl NnueOutput {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "absolute" => Ok(Self::Absolute),
            "residual-material" => Ok(Self::ResidualMaterial),
            _ => Err(format!(
                "unknown --nnue-output {value:?}; expected absolute or residual-material"
            )),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Absolute => "absolute",
            Self::ResidualMaterial => "residual-material",
        }
    }
}

impl TeacherEval {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "material" => Ok(Self::Material),
            "nnue" => Ok(Self::Nnue),
            _ => Err(format!(
                "unknown --teacher-eval {value:?}; expected material or nnue"
            )),
        }
    }
}

struct Args {
    games_dir: Option<PathBuf>,
    positions_path: Option<PathBuf>, // --positions: shogiesa positions.jsonl
    positions_sha256: Option<String>, // optional expected content digest
    positions_storage: PositionStorage,
    positions_manifest: Option<PathBuf>,
    positions_audit_only: bool,
    // Optional shogiesa diagnostic provenance. These observations remain
    // diagnostics/weights only; Sekirei's own --label-* search produces the
    // training target.
    diagnostic_manifest: Option<PathBuf>,
    diagnostic_manifest_sha256: Option<String>,
    validation_positions_path: Option<PathBuf>, // --validation-positions: frozen hold-out JSONL
    validation_positions_sha256: Option<String>, // optional expected hold-out digest
    ranking_pairs_path: Option<PathBuf>, // --ranking-pairs: strict diagnostic root-ranking JSON
    ranking_epochs: usize,               // --ranking-epochs (ranking-pairs mode only)
    ranking_max_pairs: usize,            // --ranking-max-pairs (0 = every input pair)
    ranking_batch_pairs: usize, // --ranking-batch-pairs (default 1 preserves pair-step semantics)
    ranking_parent_balanced: bool, // --ranking-parent-balanced (one averaged update per parent)
    ranking_objective: RankingObjective,
    ranking_pair_weighting: RankingPairWeighting,
    ranking_temperature_cp: f32,
    output: PathBuf,
    epochs: usize,
    sample: usize,                    // sample every N plies per game
    best_every: usize,                // save best-loss checkpoint every N games (0 = disabled)
    min_rate: f32,                    // minimum rating for both players (0 = no filter)
    quiet: bool,                      // skip check / capture positions
    min_ply: usize,                   // skip early-game plies
    label_depth: u32,                 // search depth for teacher label
    label_time_ms: Option<u64>,       // optional hard limit per teacher search
    label_nodes: Option<u64>,         // optional deterministic node limit per search
    teacher_score_cap: f32,           // symmetric CP cap applied to teacher labels
    search_target_weight: f32,        // searched-label share; remainder is fixed static NNUE
    teacher_eval: TeacherEval,        // --teacher-eval <material|nnue>
    teacher_weights: Option<PathBuf>, // --teacher-weights <checkpoint.bin>
    teacher_nnue_output: NnueOutput,  // --teacher-nnue-output <absolute|residual-material>
    nnue_output: NnueOutput,          // --nnue-output <absolute|residual-material>
    // Inference-only checkpoint used as a fresh optimizer starting point.
    // Unlike --resume-*, its Adam state is deliberately reset to zero.
    init_weights: Option<PathBuf>, // --init-weights <checkpoint.bin>
    export: Option<PathBuf>,       // --export: write observations JSONL for quietset
    depths: Vec<u32>,              // --depths: comma-separated depths for export (default: 4,6,8)
    build_book: Option<PathBuf>,   // --build-book: write a statistical opening book JSONL
    book_max_ply: usize,           // --book-max-ply (default: 30)
    book_min_count: u64,           // --book-min-count (default: 20)
    scored_path: Option<PathBuf>,  // --scored: quietset scored JSONL
    min_stability: f32,            // --min-stability (default: 0.85)
    stability_weighted: bool,      // --stability-weighted
    label_threshold_cp: i32,       // --label-threshold-cp (default: 120)
    // positions mode extras
    phase_weights: HashMap<String, f32>, // --phase-weights opening=0.5,middlegame=1.0,...
    side_balance: bool,                  // --side-balance
    source_cap: usize,                   // --source-cap N (0 = unlimited)
    validation_ratio: f32,               // --validation-ratio (0.0 = no split)
    // `--seed` used to double-duty as both weight-init seed and
    // validation-split/source-cap seed -- split so init-sensitivity and
    // data-split differences (e.g. a seed-sweep experiment) can't be
    // conflated. `--seed <n>` still sets both at once for convenience;
    // `--init-seed`/`--split-seed` override it individually.
    init_seed: u64,    // TrainWeights::new_seeded
    l2_bias_init: f32, // --l2-bias-init (default: 0.5)
    split_seed: u64,   // validation split + positions-path source_cap hashing
    // Within-epoch iteration-order seed (--shuffle-seed), independent of
    // `init_seed`/`split_seed` for the same reason those were split from
    // `--seed`: isolating whether a collapse is init-driven or data-order-
    // driven needs to vary exactly one of the two. `None` (the default,
    // *not* derived from `--seed`) means no shuffling at all -- games/
    // samples are trained in their original file order, byte-identical to
    // every run before this flag existed. `Some(n)` reshuffles every
    // epoch, seeded from `n` mixed with the epoch number (see
    // `trainer::shuffled_order`'s call sites), so different epochs see
    // different orders under one `--shuffle-seed` value, same as
    // standard SGD practice.
    shuffle_seed: Option<u64>,
    // Decomposes the blended training gradient into its CP-only and
    // WDL-only contributions per position (CSA path with --wdl-lambda
    // set only -- see `Trainer::cp_wdl_grad_trace`'s doc comment). Off by
    // default; two extra diagnostic-only backward passes per position
    // when on, so real compute cost -- only meant for a focused window
    // (--epochs 1, a handful of --trace-positions), not routine training.
    cp_wdl_grad_trace: bool, // --cp-wdl-grad-trace
    // Native range of `wdl_target` (the game-result training signal),
    // via `(wdl - 0.5) * wdl_target_scale`. Default 1200.0 reproduces
    // today's ±600 exactly. See `docs/experiments/cp_wdl_target_residual_trace.md`
    // for why this is a lever worth testing: the fixed ±600 constant
    // structurally dominates the blended gradient over the fine-grained
    // per-position `eval_teacher`, independent of --wdl-lambda's weight.
    wdl_target_scale: f32, // --wdl-target-scale
    // Stage 1 of the epoch-1 gradient-direction investigation (see
    // `Trainer::sample_grad_trace_limit`'s doc comment) -- records one
    // per-position gradient-correlation record for up to this many
    // positions per epoch. `0` (default) is off: zero added records, zero
    // added compute. Never reorders training; writes
    // `<output>.epochN.sample_grad.jsonl` for offline reordering analysis
    // (Stage 2, a separate script, not part of the trainer).
    sample_grad_trace: u64, // --sample-grad-trace
    // P0b of the same investigation: at each `--trace-positions` marker,
    // additionally dump a full weights checkpoint (`<output>.epochN.posM.
    // bin`, same format `--checkpoint-dir` epoch-end saves use) so an
    // offline probe can decompose Δz_L2 between two markers into FT-output-
    // movement / L2-weight-update / L2-bias-update contributions. Requires
    // `--trace-positions` to also be set (no-op otherwise). Off by default.
    trace_weights: bool, // --trace-weights
    // Causal freeze diagnostic (`docs/experiments/l2_saturation_mechanism_p0.md`'s
    // conditional next step): while `diagnostic_freeze_from_position <=
    // l2_sample_count <= diagnostic_freeze_until_position` this epoch, the
    // named layer's own Adam update is skipped -- gradient still flows
    // through it to the other layers as usual, see
    // `Trainer::diagnostic_freeze_layer`'s doc comment. `None` (default) is
    // off, byte-identical to this flag never existing. `from_position`
    // defaults to `0` (freeze from the very first position, the original
    // behavior before windowed freezing was added). Diagnostic-only, not
    // a training feature.
    diagnostic_freeze_layer: Option<FreezeLayer>, // --diagnostic-freeze-layer <ft|l2|out>
    diagnostic_freeze_from_position: u64,         // --diagnostic-freeze-from-position
    diagnostic_freeze_until_position: u64,        // --diagnostic-freeze-until-position
    // Intermittent FT freeze (`docs/experiments/l2_saturation_ft_freeze_dense_clock.md`'s
    // continuity-vs-total-movement follow-up): FT-only, only takes effect
    // together with `--diagnostic-freeze-layer ft`. Both default to `0`
    // (periodic mode off, plain single-window freeze), see
    // `Trainer::diagnostic_ft_active_block`'s doc comment.
    diagnostic_ft_active_block: u64, // --diagnostic-ft-active-block
    diagnostic_ft_frozen_block: u64, // --diagnostic-ft-frozen-block
    // Phase-paired continuity isolation (`docs/experiments/l2_saturation_ft_freeze_continuity.md`'s
    // follow-up): see `Trainer::diagnostic_ft_frozen_first`'s doc comment.
    diagnostic_ft_frozen_first: bool, // --diagnostic-ft-frozen-first
    // 8-block necessity/sufficiency screen (`l2_saturation_ft_freeze_phase_paired.md`'s
    // follow-up): see `Trainer::diagnostic_ft_reactivate_from_position`'s
    // doc comment.
    diagnostic_ft_reactivate_from_position: u64, // --diagnostic-ft-reactivate-from-position
    diagnostic_ft_reactivate_until_position: u64, // --diagnostic-ft-reactivate-until-position
    // Second, independent reactivation window (`l2_saturation_ft_freeze_block_screen_stage_c.md`'s
    // follow-up): see `Trainer::diagnostic_ft_reactivate2_from_position`'s
    // doc comment.
    diagnostic_ft_reactivate2_from_position: u64, // --diagnostic-ft-reactivate2-from-position
    diagnostic_ft_reactivate2_until_position: u64, // --diagnostic-ft-reactivate2-until-position
    // Counterfactual CP/WDL replay (`l2_b5_ft_unit_collapse.md`'s causal
    // decomposition follow-up): see `Trainer::diagnostic_replay_component`'s
    // doc comment.
    diagnostic_replay_component: Option<ReplayComponent>, // --diagnostic-replay-component <cp|wdl>
    diagnostic_replay_from_position: u64,                 // --diagnostic-replay-from-position
    diagnostic_replay_until_position: u64,                // --diagnostic-replay-until-position
    // B5-limited one-step shadow trace (`l2_b5_cp_wdl_component_replay.md`'s
    // open question): see `Trainer::diagnostic_shadow_trace_from_position`'s
    // doc comment. `diagnostic_shadow_trace_probe_set` is a path to a file
    // of one SFEN board per line; unset (`None`) leaves the probe-board
    // list empty, which is this mechanism's own off-switch.
    diagnostic_shadow_trace_from_position: u64, // --diagnostic-shadow-trace-from-position
    diagnostic_shadow_trace_until_position: u64, // --diagnostic-shadow-trace-until-position
    diagnostic_shadow_trace_probe_set: Option<PathBuf>, // --diagnostic-shadow-trace-probe-set
    // Teacher-conflict masking (`l2_b5_shadow_trace.md`'s fix-experiment
    // follow-up): see `Trainer::diagnostic_conflict_mask`'s doc comment.
    // The rate-matched control's `count`/`total`/`seed` are normally
    // filled in from a prior `diagnostic_conflict_mask` run's own
    // `.meta.json` (`masked_position_count`/`wdl_component_count`), not
    // computed by this run itself.
    diagnostic_conflict_mask: Option<ConflictMaskLayer>, // --diagnostic-conflict-mask <ft|ft-l2>
    diagnostic_rate_matched_mask_count: u64,             // --diagnostic-rate-matched-mask-count
    diagnostic_rate_matched_mask_total: u64,             // --diagnostic-rate-matched-mask-total
    diagnostic_rate_matched_mask_seed: u64,              // --diagnostic-rate-matched-mask-seed
    checkpoint_dir: Option<PathBuf>,                     // --checkpoint-dir
    resume_adam: Option<PathBuf>,                        // --resume-adam <checkpoint.json>
    resume_checkpoint: Option<PathBuf>,                  // --resume-checkpoint <path>
    resume_checkpoint_every_games: usize,                // --resume-checkpoint-every-games
    stop_after_resume_checkpoint: bool,                  // --stop-after-resume-checkpoint
    teacher_cache_path: Option<PathBuf>,                 // --teacher-cache
    reuse_teacher_cache: bool,                           // --reuse-teacher-cache
    cache_only: bool,       // --cache-only: never search for a missing teacher label
    strict_positions: bool, // --strict-positions: reject invalid JSONL rows
    exclude_mate_labels: bool, // --exclude-mate-labels: positions mode diagnostic
    wdl_lambda: Option<f32>, // --wdl-lambda (CSA or typed positions WDL; None = eval-only)
    lr: f32,                // --lr (base learning rate, default 0.001)
    lr_schedule: LrSchedule, // --lr-schedule (default: step-half, today's original behavior)
    min_lr: f32,            // --min-lr (floor applied to every schedule, default 0.0)
    warmup_epochs: u32,     // --warmup-epochs (linear ramp to base_lr, default 0 = off)
    // Schedule horizon the LR curve is shaped for -- may exceed `epochs`,
    // to reproduce the first N epochs of a longer schedule. Defaults to
    // `epochs` (today's original behavior) when --lr-schedule-epochs is
    // omitted; see `trainer::resolve_schedule_epochs`.
    lr_schedule_epochs: u32,
    eval_only: Option<PathBuf>, // --eval-only <checkpoint.bin> (CSA path only)
    // Global gradient-norm clip threshold (--grad-clip-norm). `None`
    // (default) means no clipping -- exact prior behavior.
    grad_clip_norm: Option<f32>,
    // Per-layer clip thresholds -- independent of `grad_clip_norm` and of
    // each other; see `Trainer`'s field docs.
    ft_clip_norm: Option<f32>,
    l2_clip_norm: Option<f32>,
    out_clip_norm: Option<f32>,
    // Position-counts (since epoch start) at which to snapshot L2/FT's
    // per-neuron trace (`--trace-positions 0,1,2,4,8,16,32,64`). Empty
    // (the default) means the feature is off -- no `.trace.json` written,
    // see `Trainer::maybe_trace_snapshot`.
    trace_positions: Vec<u64>,
}

/// Strict, diagnostic-only input format for pairwise root-ranking training.
/// The corresponding `ranking_audit` binary checks the same reconstruction
/// contract independently; this loader repeats the security/correctness
/// boundary because a trainer must never trust a prior audit report alone.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RankingPairsFile {
    schema: String,
    diagnostic_only: bool,
    strength_claim: String,
    source_contract: RankingSourceContract,
    source_teacher: RankingSourceTeacher,
    #[serde(default = "default_ranking_pair_selection")]
    pair_selection: String,
    pairs: Vec<RankingPairRecord>,
}

fn default_ranking_pair_selection() -> String {
    "all".to_owned()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RankingSourceContract {
    depth: u32,
    threads: u32,
    spec_top_n: u32,
    root_candidate_mode: String,
    root_candidate_limit: u32,
    complete_legal_root_set: bool,
    #[serde(default)]
    candidate_source_sha256: Option<String>,
    per_category_unique_positions: u32,
    normal_score_abs_max_cp: i32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RankingSourceTeacher {
    binary: String,
    binary_sha256: String,
    weights: String,
    weights_sha256: String,
    nnue_output: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RankingPairRecord {
    parent_id: String,
    category: String,
    initial_sfen: String,
    history_before_usi: Vec<String>,
    parent_sfen: String,
    /// Replay provenance is retained by the Python splitter for group-level
    /// isolation.  Training does not interpret it, but strict decoding must
    /// accept the audited artifact rather than forcing provenance to be lost.
    #[serde(default)]
    source: Option<serde_json::Value>,
    higher_move_usi: String,
    lower_move_usi: String,
    /// Centipawn gaps are meaningful only for `centipawn` labels. A mate
    /// result must never be encoded as an invented centipawn value.
    #[serde(default)]
    teacher_score_gap_cp: Option<i32>,
    #[serde(default = "default_ranking_label_kind")]
    label_kind: RankingLabelKind,
    /// Strict ordinal margin for a mate-derived pair; it has no cp unit.
    #[serde(default)]
    teacher_order_margin: Option<u8>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
enum RankingLabelKind {
    Centipawn,
    MateOrdinal,
    TerminalOrdinal,
}

fn default_ranking_label_kind() -> RankingLabelKind {
    RankingLabelKind::Centipawn
}

type LoadedRankingPair = (
    String,
    Board,
    sekirei_core::mv::Move,
    sekirei_core::mv::Move,
    i32,
    RankingLabelKind,
);
type ParentRankingPair = (
    Board,
    sekirei_core::mv::Move,
    sekirei_core::mv::Move,
    i32,
    RankingLabelKind,
);

fn load_ranking_pairs(path: &Path) -> Result<Vec<LoadedRankingPair>, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("cannot read ranking pairs {path:?}: {error}"))?;
    let input: RankingPairsFile = serde_json::from_str(&text)
        .map_err(|error| format!("invalid ranking pairs {path:?}: {error}"))?;
    if input.schema != "sekirei.root-rank-pairs.v1"
        || !input.diagnostic_only
        || input.strength_claim != "not_permitted"
        || input.pairs.is_empty()
    {
        return Err(
            "ranking pairs must use non-empty diagnostic-only sekirei.root-rank-pairs.v1"
                .to_owned(),
        );
    }
    if !matches!(
        input.pair_selection.as_str(),
        "all" | "adjacent" | "top-vs-rest"
    ) {
        return Err("ranking pairs have an unsupported pair selection".to_owned());
    }
    let source = &input.source_contract;
    let source_scope_valid = match source.root_candidate_mode.as_str() {
        "complete_legal_set" => {
            source.complete_legal_root_set && source.candidate_source_sha256.is_none()
        }
        "preregistered_candidate_union" => {
            !source.complete_legal_root_set
                && source
                    .candidate_source_sha256
                    .as_ref()
                    .is_some_and(|digest| {
                        digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
        }
        _ => false,
    };
    if source.depth == 0
        || source.threads != 1
        || source.spec_top_n != 0
        || source.root_candidate_limit == 0
        || source.per_category_unique_positions == 0
        || source.normal_score_abs_max_cp <= 0
        || !source_scope_valid
    {
        return Err("ranking pairs have an unsupported source contract".to_owned());
    }
    let teacher = &input.source_teacher;
    if teacher.binary.is_empty()
        || teacher.weights.is_empty()
        || teacher.binary_sha256.len() != 64
        || teacher.weights_sha256.len() != 64
        || !matches!(
            teacher.nnue_output.as_str(),
            "absolute" | "residual-material"
        )
    {
        return Err("ranking pairs have an incomplete source teacher identity".to_owned());
    }
    input
        .pairs
        .into_iter()
        .enumerate()
        .map(|(index, pair)| {
            let label = format!("ranking pair {index} ({})", pair.parent_id);
            let _source = &pair.source;
            if pair.category.is_empty() || pair.parent_id.is_empty() {
                return Err(format!("{label}: non-strict or incomplete pair"));
            }
            let margin = match pair.label_kind {
                RankingLabelKind::Centipawn => {
                    let Some(gap) = pair.teacher_score_gap_cp else {
                        return Err(format!("{label}: centipawn label lacks a cp gap"));
                    };
                    if gap <= 0
                        || gap
                            > input
                                .source_contract
                                .normal_score_abs_max_cp
                                .saturating_mul(2)
                        || pair.teacher_order_margin.is_some()
                    {
                        return Err(format!("{label}: invalid centipawn label"));
                    }
                    gap
                }
                RankingLabelKind::MateOrdinal | RankingLabelKind::TerminalOrdinal => {
                    if pair.teacher_score_gap_cp.is_some() || pair.teacher_order_margin != Some(1) {
                        return Err(format!("{label}: invalid mate ordinal label"));
                    }
                    1
                }
            };
            let mut board = Board::from_sfen(&pair.initial_sfen)
                .map_err(|error| format!("{label}: invalid initial SFEN: {error}"))?;
            for move_usi in &pair.history_before_usi {
                let mv = move_from_usi(move_usi, &board)
                    .map_err(|error| format!("{label}: invalid history {move_usi:?}: {error}"))?;
                board.do_move(mv);
            }
            if board_to_sfen(&board) != pair.parent_sfen {
                return Err(format!("{label}: history does not reconstruct parent SFEN"));
            }
            let high = move_from_usi(&pair.higher_move_usi, &board)
                .map_err(|error| format!("{label}: invalid preferred move: {error}"))?;
            let low = move_from_usi(&pair.lower_move_usi, &board)
                .map_err(|error| format!("{label}: invalid lower move: {error}"))?;
            if high == low {
                return Err(format!("{label}: moves must be distinct"));
            }
            Ok((pair.parent_id, board, high, low, margin, pair.label_kind))
        })
        .collect()
}

fn listwise_choices(
    pairs: &[ParentRankingPair],
) -> Result<(Board, Vec<(sekirei_core::mv::Move, f32)>), String> {
    let (first_board, _, _, _, _) = pairs
        .first()
        .ok_or_else(|| "listwise parent has no pairs".to_string())?;
    let expected_sfen = board_to_sfen(first_board);
    let mut choices: Vec<(sekirei_core::mv::Move, i32)> = Vec::new();
    let mut insert = |mv, score| -> Result<(), String> {
        if let Some((_, previous)) = choices.iter().find(|(known, _)| *known == mv) {
            if *previous != score {
                return Err("listwise move has inconsistent teacher score".to_string());
            }
        } else {
            choices.push((mv, score));
        }
        Ok(())
    };
    for (board, higher, lower, gap, label_kind) in pairs {
        if *label_kind != RankingLabelKind::Centipawn {
            return Err("listwise parent cannot use mate ordinal labels".to_string());
        }
        if board_to_sfen(board) != expected_sfen {
            return Err("listwise parent group contains different boards".to_string());
        }
        insert(*higher, 0)?;
        insert(*lower, -*gap)?;
    }
    if choices.len() < 2 {
        return Err("listwise parent has fewer than two unique moves".to_string());
    }
    choices.sort_by_key(|(mv, _)| move_to_usi(*mv));
    Ok((
        first_board.clone(),
        choices
            .into_iter()
            .map(|(mv, score)| (mv, score as f32))
            .collect(),
    ))
}

fn parse_phase_weights(s: &str) -> Result<HashMap<String, f32>, String> {
    let mut weights = HashMap::new();
    for pair in s.split(',') {
        let (key, value) = pair
            .split_once('=')
            .ok_or_else(|| format!("--phase-weights entry {pair:?} must use key=value"))?;
        let key = key.trim();
        if key.is_empty() {
            return Err("--phase-weights keys must not be empty".to_string());
        }
        let weight: f32 = value
            .trim()
            .parse()
            .map_err(|error| format!("--phase-weights value {value:?} is invalid: {error}"))?;
        if !weight.is_finite() {
            return Err(format!("--phase-weights value {value:?} must be finite"));
        }
        if weights.insert(key.to_string(), weight).is_some() {
            return Err(format!("--phase-weights contains duplicate key {key:?}"));
        }
    }
    if weights.is_empty() {
        return Err("--phase-weights requires at least one key=value entry".to_string());
    }
    Ok(weights)
}

fn next_value<T>(argv: &[String], index: &mut usize, option: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: Display,
{
    *index += 1;
    let value = argv
        .get(*index)
        .ok_or_else(|| format!("{option} requires a value"))?;
    value
        .parse()
        .map_err(|error| format!("{option} has invalid value {value:?}: {error}"))
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut games_dir = None;
    let mut positions_path: Option<PathBuf> = None;
    let mut positions_sha256: Option<String> = None;
    let mut positions_storage = PositionStorage::Memory;
    let mut positions_storage_set = false;
    let mut positions_manifest = None;
    let mut positions_audit_only = false;
    let mut diagnostic_manifest: Option<PathBuf> = None;
    let mut diagnostic_manifest_sha256: Option<String> = None;
    let mut validation_positions_path: Option<PathBuf> = None;
    let mut validation_positions_sha256: Option<String> = None;
    let mut ranking_pairs_path: Option<PathBuf> = None;
    let mut ranking_epochs = 1usize;
    let mut ranking_max_pairs = 0usize;
    let mut ranking_batch_pairs = 1usize;
    let mut ranking_parent_balanced = false;
    let mut ranking_objective = RankingObjective::Pairwise;
    let mut ranking_pair_weighting = RankingPairWeighting::Uniform;
    let mut ranking_temperature_cp = 400.0f32;
    let mut output = PathBuf::from("weights.bin");
    let mut epochs = 3usize;
    let mut sample = 4usize;
    let mut best_every = 0usize;
    let mut min_rate = 1500.0f32;
    let mut quiet = false;
    let mut min_ply = 0usize;
    let mut label_depth = 1u32;
    let mut label_time_ms: Option<u64> = None;
    let mut label_nodes: Option<u64> = None;
    let mut teacher_score_cap = 600.0f32;
    let mut search_target_weight = 1.0f32;
    let mut teacher_eval = TeacherEval::Material;
    let mut teacher_weights: Option<PathBuf> = None;
    let mut teacher_nnue_output = NnueOutput::Absolute;
    let mut nnue_output = NnueOutput::Absolute;
    let mut init_weights: Option<PathBuf> = None;
    let mut export: Option<PathBuf> = None;
    let mut depths: Vec<u32> = vec![4, 6, 8];
    let mut build_book: Option<PathBuf> = None;
    let mut book_max_ply = 30usize;
    let mut book_min_count = 20u64;
    let mut scored_path: Option<PathBuf> = None;
    let mut min_stability = 0.85f32;
    let mut stability_weighted = false;
    let mut label_threshold_cp = 120i32;
    let mut phase_weights: HashMap<String, f32> = HashMap::new();
    let mut side_balance = false;
    let mut source_cap = 0usize;
    let mut validation_ratio = 0.0f32;
    let mut seed = 42u64;
    let mut l2_bias_init = 0.5f32;
    let mut trace_positions: Vec<u64> = Vec::new();
    let mut shuffle_seed: Option<u64> = None;
    let mut cp_wdl_grad_trace = false;
    let mut wdl_target_scale = 1200.0f32;
    let mut sample_grad_trace = 0u64;
    let mut trace_weights = false;
    let mut diagnostic_freeze_layer: Option<FreezeLayer> = None;
    let mut diagnostic_freeze_from_position = 0u64;
    let mut diagnostic_freeze_until_position = 0u64;
    let mut diagnostic_ft_active_block = 0u64;
    let mut diagnostic_ft_frozen_block = 0u64;
    let mut diagnostic_ft_frozen_first = false;
    let mut diagnostic_ft_reactivate_from_position = 0u64;
    let mut diagnostic_ft_reactivate_until_position = 0u64;
    let mut diagnostic_ft_reactivate2_from_position = 0u64;
    let mut diagnostic_ft_reactivate2_until_position = 0u64;
    let mut diagnostic_replay_component: Option<ReplayComponent> = None;
    let mut diagnostic_replay_from_position = 0u64;
    let mut diagnostic_replay_until_position = 0u64;
    let mut diagnostic_shadow_trace_from_position = 0u64;
    let mut diagnostic_shadow_trace_until_position = 0u64;
    let mut diagnostic_shadow_trace_probe_set: Option<PathBuf> = None;
    let mut diagnostic_conflict_mask: Option<ConflictMaskLayer> = None;
    let mut diagnostic_rate_matched_mask_count = 0u64;
    let mut diagnostic_rate_matched_mask_total = 0u64;
    let mut diagnostic_rate_matched_mask_seed = 0u64;
    let mut init_seed: Option<u64> = None;
    let mut split_seed: Option<u64> = None;
    let mut checkpoint_dir: Option<PathBuf> = None;
    let mut resume_adam: Option<PathBuf> = None;
    let mut resume_checkpoint: Option<PathBuf> = None;
    let mut resume_checkpoint_every_games = 0usize;
    let mut stop_after_resume_checkpoint = false;
    let mut teacher_cache_path: Option<PathBuf> = None;
    let mut reuse_teacher_cache = false;
    let mut cache_only = false;
    let mut strict_positions = false;
    let mut exclude_mate_labels = false;
    let mut wdl_lambda: Option<f32> = None;
    let mut lr = 0.001f32;
    let mut lr_schedule = LrSchedule::StepHalf;
    let mut min_lr = 0.0f32;
    let mut warmup_epochs = 0u32;
    let mut lr_schedule_epochs: Option<u32> = None;
    let mut eval_only: Option<PathBuf> = None;
    let mut grad_clip_norm: Option<f32> = None;
    let mut ft_clip_norm: Option<f32> = None;
    let mut l2_clip_norm: Option<f32> = None;
    let mut out_clip_norm: Option<f32> = None;
    let mut i = 0;

    while i < argv.len() {
        match argv[i].as_str() {
            "--games" => {
                i += 1;
                games_dir = argv.get(i).map(PathBuf::from);
            }
            "--positions" => {
                i += 1;
                positions_path = argv.get(i).map(PathBuf::from);
            }
            "--positions-storage" => {
                positions_storage = PositionStorage::parse(&next_value::<String>(
                    &argv,
                    &mut i,
                    "--positions-storage",
                )?)?;
                positions_storage_set = true;
            }
            "--positions-manifest" => {
                positions_manifest = Some(next_value(&argv, &mut i, "--positions-manifest")?);
            }
            "--positions-audit-only" => {
                positions_audit_only = true;
            }
            "--positions-sha256" => {
                positions_sha256 = Some(next_value(&argv, &mut i, "--positions-sha256")?);
            }
            "--diagnostic-manifest" => {
                i += 1;
                diagnostic_manifest = argv.get(i).map(PathBuf::from);
            }
            "--diagnostic-manifest-sha256" => {
                diagnostic_manifest_sha256 =
                    Some(next_value(&argv, &mut i, "--diagnostic-manifest-sha256")?);
            }
            "--validation-positions" => {
                i += 1;
                validation_positions_path = argv.get(i).map(PathBuf::from);
            }
            "--validation-positions-sha256" => {
                validation_positions_sha256 =
                    Some(next_value(&argv, &mut i, "--validation-positions-sha256")?);
            }
            "--ranking-pairs" => {
                ranking_pairs_path = Some(next_value(&argv, &mut i, "--ranking-pairs")?);
            }
            "--ranking-epochs" => {
                ranking_epochs = next_value(&argv, &mut i, "--ranking-epochs")?;
            }
            "--ranking-max-pairs" => {
                ranking_max_pairs = next_value(&argv, &mut i, "--ranking-max-pairs")?;
            }
            "--ranking-batch-pairs" => {
                ranking_batch_pairs = next_value(&argv, &mut i, "--ranking-batch-pairs")?;
            }
            "--ranking-parent-balanced" => {
                ranking_parent_balanced = true;
            }
            "--ranking-objective" => {
                let value: String = next_value(&argv, &mut i, "--ranking-objective")?;
                ranking_objective = RankingObjective::parse(&value)?;
            }
            "--ranking-pair-weighting" => {
                let value: String = next_value(&argv, &mut i, "--ranking-pair-weighting")?;
                ranking_pair_weighting = RankingPairWeighting::parse(&value)?;
            }
            "--ranking-temperature-cp" => {
                ranking_temperature_cp = next_value(&argv, &mut i, "--ranking-temperature-cp")?;
            }
            "--output" => {
                i += 1;
                if let Some(s) = argv.get(i) {
                    output = PathBuf::from(s);
                }
            }
            "--epochs" => {
                epochs = next_value(&argv, &mut i, "--epochs")?;
            }
            "--sample" => {
                sample = next_value(&argv, &mut i, "--sample")?;
            }
            "--best-every" => {
                best_every = next_value(&argv, &mut i, "--best-every")?;
            }
            "--min-rate" => {
                min_rate = next_value(&argv, &mut i, "--min-rate")?;
            }
            "--quiet" => {
                quiet = true;
            }
            "--min-ply" => {
                min_ply = next_value(&argv, &mut i, "--min-ply")?;
            }
            "--label-depth" => {
                label_depth = next_value(&argv, &mut i, "--label-depth")?;
            }
            "--label-time-ms" => {
                i += 1;
                label_time_ms = Some(
                    argv.get(i)
                        .ok_or_else(|| "--label-time-ms requires a positive integer".to_string())?
                        .parse()
                        .map_err(|_| "--label-time-ms requires a positive integer".to_string())?,
                );
            }
            "--label-nodes" => {
                i += 1;
                label_nodes = Some(
                    argv.get(i)
                        .ok_or_else(|| "--label-nodes requires a positive integer".to_string())?
                        .parse()
                        .map_err(|_| "--label-nodes requires a positive integer".to_string())?,
                );
            }
            "--teacher-score-cap" => {
                teacher_score_cap = next_value(&argv, &mut i, "--teacher-score-cap")?;
            }
            "--search-target-weight" => {
                search_target_weight = next_value(&argv, &mut i, "--search-target-weight")?;
            }
            "--teacher-eval" => {
                i += 1;
                let value = argv
                    .get(i)
                    .ok_or_else(|| "--teacher-eval requires material or nnue".to_string())?;
                teacher_eval = TeacherEval::parse(value)?;
            }
            "--teacher-weights" => {
                i += 1;
                teacher_weights = argv.get(i).map(PathBuf::from);
            }
            "--teacher-nnue-output" => {
                i += 1;
                let value = argv.get(i).ok_or_else(|| {
                    "--teacher-nnue-output requires absolute or residual-material".to_string()
                })?;
                teacher_nnue_output = NnueOutput::parse(value)?;
            }
            "--nnue-output" => {
                i += 1;
                let value = argv.get(i).ok_or_else(|| {
                    "--nnue-output requires absolute or residual-material".to_string()
                })?;
                nnue_output = NnueOutput::parse(value)?;
            }
            "--init-weights" => {
                init_weights = Some(next_value(&argv, &mut i, "--init-weights")?);
            }
            "--export" => {
                i += 1;
                export = argv.get(i).map(PathBuf::from);
            }
            "--depths" => {
                let value: String = next_value(&argv, &mut i, "--depths")?;
                depths = value
                    .split(',')
                    .map(|depth| {
                        let depth: u32 = depth.trim().parse().map_err(|error| {
                            format!("--depths value {depth:?} is invalid: {error}")
                        })?;
                        if depth == 0 {
                            return Err("--depths values must be greater than zero".to_string());
                        }
                        Ok(depth)
                    })
                    .collect::<Result<Vec<_>, String>>()?;
            }
            "--build-book" => {
                i += 1;
                build_book = argv.get(i).map(PathBuf::from);
            }
            "--book-max-ply" => {
                book_max_ply = next_value(&argv, &mut i, "--book-max-ply")?;
            }
            "--book-min-count" => {
                book_min_count = next_value(&argv, &mut i, "--book-min-count")?;
            }
            "--scored" => {
                i += 1;
                scored_path = argv.get(i).map(PathBuf::from);
            }
            "--min-stability" => {
                min_stability = next_value(&argv, &mut i, "--min-stability")?;
            }
            "--stability-weighted" => {
                stability_weighted = true;
            }
            "--label-threshold-cp" => {
                label_threshold_cp = next_value(&argv, &mut i, "--label-threshold-cp")?;
            }
            "--wdl-lambda" => {
                wdl_lambda = Some(next_value(&argv, &mut i, "--wdl-lambda")?);
            }
            "--lr" => {
                lr = next_value(&argv, &mut i, "--lr")?;
            }
            "--lr-schedule" => {
                let value: String = next_value(&argv, &mut i, "--lr-schedule")?;
                lr_schedule = LrSchedule::parse(&value)
                    .ok_or_else(|| format!("unknown --lr-schedule {value:?}"))?;
            }
            "--min-lr" => {
                min_lr = next_value(&argv, &mut i, "--min-lr")?;
            }
            "--warmup-epochs" => {
                warmup_epochs = next_value(&argv, &mut i, "--warmup-epochs")?;
            }
            "--lr-schedule-epochs" => {
                lr_schedule_epochs = Some(next_value(&argv, &mut i, "--lr-schedule-epochs")?);
            }
            "--grad-clip-norm" => {
                grad_clip_norm = Some(next_value(&argv, &mut i, "--grad-clip-norm")?);
            }
            "--ft-clip-norm" => {
                ft_clip_norm = Some(next_value(&argv, &mut i, "--ft-clip-norm")?);
            }
            "--l2-clip-norm" => {
                l2_clip_norm = Some(next_value(&argv, &mut i, "--l2-clip-norm")?);
            }
            "--out-clip-norm" => {
                out_clip_norm = Some(next_value(&argv, &mut i, "--out-clip-norm")?);
            }
            "--l2-bias-init" => {
                l2_bias_init = next_value(&argv, &mut i, "--l2-bias-init")?;
            }
            "--trace-positions" => {
                let value: String = next_value(&argv, &mut i, "--trace-positions")?;
                trace_positions = value
                    .split(',')
                    .map(|position| {
                        position.trim().parse().map_err(|error| {
                            format!("--trace-positions value {position:?} is invalid: {error}")
                        })
                    })
                    .collect::<Result<Vec<u64>, String>>()?;
            }
            "--shuffle-seed" => {
                shuffle_seed = Some(next_value(&argv, &mut i, "--shuffle-seed")?);
            }
            "--cp-wdl-grad-trace" => {
                cp_wdl_grad_trace = true;
            }
            "--wdl-target-scale" => {
                wdl_target_scale = next_value(&argv, &mut i, "--wdl-target-scale")?;
            }
            "--sample-grad-trace" => {
                sample_grad_trace = next_value(&argv, &mut i, "--sample-grad-trace")?;
            }
            "--trace-weights" => {
                trace_weights = true;
            }
            "--diagnostic-freeze-layer" => {
                i += 1;
                if let Some(s) = argv.get(i) {
                    diagnostic_freeze_layer = FreezeLayer::parse(s);
                }
            }
            "--diagnostic-freeze-from-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_freeze_from_position = v;
                }
            }
            "--diagnostic-freeze-until-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_freeze_until_position = v;
                }
            }
            "--diagnostic-ft-active-block" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_ft_active_block = v;
                }
            }
            "--diagnostic-ft-frozen-block" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_ft_frozen_block = v;
                }
            }
            "--diagnostic-ft-frozen-first" => {
                diagnostic_ft_frozen_first = true;
            }
            "--diagnostic-ft-reactivate-from-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_ft_reactivate_from_position = v;
                }
            }
            "--diagnostic-ft-reactivate-until-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_ft_reactivate_until_position = v;
                }
            }
            "--diagnostic-ft-reactivate2-from-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_ft_reactivate2_from_position = v;
                }
            }
            "--diagnostic-ft-reactivate2-until-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_ft_reactivate2_until_position = v;
                }
            }
            "--diagnostic-replay-component" => {
                i += 1;
                if let Some(s) = argv.get(i) {
                    diagnostic_replay_component = ReplayComponent::parse(s);
                }
            }
            "--diagnostic-replay-from-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_replay_from_position = v;
                }
            }
            "--diagnostic-replay-until-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_replay_until_position = v;
                }
            }
            "--diagnostic-shadow-trace-from-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_shadow_trace_from_position = v;
                }
            }
            "--diagnostic-shadow-trace-until-position" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_shadow_trace_until_position = v;
                }
            }
            "--diagnostic-shadow-trace-probe-set" => {
                i += 1;
                if let Some(s) = argv.get(i) {
                    diagnostic_shadow_trace_probe_set = Some(PathBuf::from(s));
                }
            }
            "--diagnostic-conflict-mask" => {
                i += 1;
                if let Some(s) = argv.get(i) {
                    diagnostic_conflict_mask = ConflictMaskLayer::parse(s);
                }
            }
            "--diagnostic-rate-matched-mask-count" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_rate_matched_mask_count = v;
                }
            }
            "--diagnostic-rate-matched-mask-total" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_rate_matched_mask_total = v;
                }
            }
            "--diagnostic-rate-matched-mask-seed" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    diagnostic_rate_matched_mask_seed = v;
                }
            }
            "--eval-only" => {
                i += 1;
                if let Some(s) = argv.get(i) {
                    eval_only = Some(PathBuf::from(s));
                }
            }
            "--phase-weights" => {
                let value: String = next_value(&argv, &mut i, "--phase-weights")?;
                phase_weights = parse_phase_weights(&value)?;
            }
            "--side-balance" => {
                side_balance = true;
            }
            "--source-cap" => {
                source_cap = next_value(&argv, &mut i, "--source-cap")?;
            }
            "--validation-ratio" => {
                validation_ratio = next_value(&argv, &mut i, "--validation-ratio")?;
            }
            "--seed" => {
                seed = next_value(&argv, &mut i, "--seed")?;
            }
            "--init-seed" => {
                init_seed = Some(next_value(&argv, &mut i, "--init-seed")?);
            }
            "--split-seed" => {
                split_seed = Some(next_value(&argv, &mut i, "--split-seed")?);
            }
            "--checkpoint-dir" => {
                i += 1;
                checkpoint_dir = argv.get(i).map(PathBuf::from);
            }
            "--resume-adam" => {
                i += 1;
                resume_adam = argv.get(i).map(PathBuf::from);
            }
            "--resume-checkpoint" => {
                i += 1;
                resume_checkpoint = argv.get(i).map(PathBuf::from);
            }
            "--resume-checkpoint-every-games" => {
                resume_checkpoint_every_games =
                    next_value(&argv, &mut i, "--resume-checkpoint-every-games")?;
            }
            "--stop-after-resume-checkpoint" => {
                stop_after_resume_checkpoint = true;
            }
            "--teacher-cache" => {
                i += 1;
                teacher_cache_path = argv.get(i).map(PathBuf::from);
            }
            "--reuse-teacher-cache" => {
                reuse_teacher_cache = true;
            }
            "--cache-only" => {
                cache_only = true;
            }
            "--strict-positions" => {
                strict_positions = true;
            }
            "--exclude-mate-labels" => {
                exclude_mate_labels = true;
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            option => return Err(format!("unknown option {option:?}")),
        }
        i += 1;
    }

    let input_modes = usize::from(games_dir.is_some())
        + usize::from(positions_path.is_some())
        + usize::from(ranking_pairs_path.is_some());
    if input_modes == 0 {
        return Err(
            "one of --games <dir>, --positions <jsonl>, or --ranking-pairs <json> is required"
                .to_string(),
        );
    }
    if input_modes > 1 {
        return Err("--games, --positions, and --ranking-pairs are mutually exclusive".to_string());
    }
    if (positions_storage_set || positions_manifest.is_some() || positions_audit_only)
        && positions_path.is_none()
    {
        return Err("--positions-storage, --positions-manifest and --positions-audit-only require --positions".to_string());
    }
    if validation_positions_path.is_some() && positions_path.is_none() {
        return Err("--validation-positions requires --positions <jsonl>".to_string());
    }
    if positions_sha256.is_some() && positions_path.is_none() {
        return Err("--positions-sha256 requires --positions <jsonl>".to_string());
    }
    if validation_positions_sha256.is_some() && validation_positions_path.is_none() {
        return Err(
            "--validation-positions-sha256 requires --validation-positions <jsonl>".to_string(),
        );
    }
    if diagnostic_manifest.is_some() != diagnostic_manifest_sha256.is_some() {
        return Err(
            "--diagnostic-manifest and --diagnostic-manifest-sha256 must be supplied together"
                .to_string(),
        );
    }
    if diagnostic_manifest.is_some() && positions_path.is_none() {
        return Err("--diagnostic-manifest requires --positions <jsonl>".to_string());
    }
    if let Some(hash) = &diagnostic_manifest_sha256
        && (hash.len() != 64
            || !hash
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
    {
        return Err(
            "--diagnostic-manifest-sha256 must be 64 lowercase hexadecimal characters".to_string(),
        );
    }
    if validation_positions_path.is_some() && validation_ratio > 0.0 {
        return Err(
            "--validation-positions and --validation-ratio are mutually exclusive".to_string(),
        );
    }
    if exclude_mate_labels && positions_path.is_none() {
        return Err("--exclude-mate-labels requires --positions <jsonl>".to_string());
    }
    if eval_only.is_some() && positions_path.is_some() {
        return Err("--eval-only requires --games (CSA path)".to_string());
    }
    if cache_only && !reuse_teacher_cache {
        return Err(
            "--cache-only requires --reuse-teacher-cache --teacher-cache <path>".to_string(),
        );
    }
    if label_time_ms == Some(0) {
        return Err("--label-time-ms must be greater than zero".to_string());
    }
    if label_nodes == Some(0) {
        return Err("--label-nodes must be greater than zero".to_string());
    }
    if !teacher_score_cap.is_finite() || teacher_score_cap <= 0.0 {
        return Err("--teacher-score-cap must be finite and greater than zero".to_string());
    }
    if !search_target_weight.is_finite() || !(0.0..=1.0).contains(&search_target_weight) {
        return Err("--search-target-weight must be finite and between 0 and 1".to_string());
    }
    if sample == 0 {
        return Err("--sample must be greater than zero".to_string());
    }
    if !min_rate.is_finite() {
        return Err("--min-rate must be finite".to_string());
    }
    if !min_stability.is_finite() || !(0.0..=1.0).contains(&min_stability) {
        return Err("--min-stability must be finite and between 0 and 1".to_string());
    }
    if !validation_ratio.is_finite() || !(0.0..=1.0).contains(&validation_ratio) {
        return Err("--validation-ratio must be finite and between 0 and 1".to_string());
    }
    if !lr.is_finite() || lr <= 0.0 {
        return Err("--lr must be finite and greater than zero".to_string());
    }
    if !min_lr.is_finite() || min_lr < 0.0 {
        return Err("--min-lr must be finite and non-negative".to_string());
    }
    if !l2_bias_init.is_finite() {
        return Err("--l2-bias-init must be finite".to_string());
    }
    if !wdl_target_scale.is_finite() || wdl_target_scale <= 0.0 {
        return Err("--wdl-target-scale must be finite and greater than zero".to_string());
    }
    if let Some(lambda) = wdl_lambda
        && (!lambda.is_finite() || !(0.0..=1.0).contains(&lambda))
    {
        return Err("--wdl-lambda must be finite and between 0 and 1".to_string());
    }
    for (name, value) in [
        ("--grad-clip-norm", grad_clip_norm),
        ("--ft-clip-norm", ft_clip_norm),
        ("--l2-clip-norm", l2_clip_norm),
        ("--out-clip-norm", out_clip_norm),
    ] {
        if let Some(value) = value
            && (!value.is_finite() || value <= 0.0)
        {
            return Err(format!("{name} must be finite and greater than zero"));
        }
    }
    match (teacher_eval, teacher_weights.as_ref()) {
        (TeacherEval::Material, Some(_)) => {
            return Err("--teacher-weights requires --teacher-eval nnue".to_string());
        }
        (TeacherEval::Nnue, None) => {
            return Err(
                "--teacher-eval nnue requires --teacher-weights <checkpoint.bin>".to_string(),
            );
        }
        _ => {}
    }
    if teacher_eval == TeacherEval::Material && teacher_nnue_output != NnueOutput::Absolute {
        return Err("--teacher-nnue-output requires --teacher-eval nnue".to_string());
    }
    if search_target_weight < 1.0 && teacher_eval != TeacherEval::Nnue {
        return Err("--search-target-weight below 1 requires --teacher-eval nnue".to_string());
    }
    if nnue_output == NnueOutput::ResidualMaterial && wdl_lambda.is_some() {
        return Err(
            "--nnue-output residual-material does not support --wdl-lambda; use an absolute output or a residual-compatible WDL target"
                .to_string(),
        );
    }
    if let (Some(path), Some(expected_hash)) = (&diagnostic_manifest, &diagnostic_manifest_sha256) {
        let actual_hash = file_sha256(path)?;
        if &actual_hash != expected_hash {
            return Err(format!(
                "--diagnostic-manifest-sha256 mismatch for {path:?}: expected {expected_hash}, got {actual_hash}"
            ));
        }
    }
    if init_weights.is_some() && (resume_adam.is_some() || resume_checkpoint.is_some()) {
        return Err(
            "--init-weights is mutually exclusive with --resume-adam and --resume-checkpoint"
                .to_string(),
        );
    }
    if ranking_epochs == 0 {
        return Err("--ranking-epochs must be greater than zero".to_string());
    }
    if ranking_batch_pairs == 0 {
        return Err("--ranking-batch-pairs must be greater than zero".to_string());
    }
    if !ranking_temperature_cp.is_finite() || ranking_temperature_cp <= 0.0 {
        return Err("--ranking-temperature-cp must be finite and greater than zero".to_string());
    }
    if ranking_pairs_path.is_some() {
        if init_weights.is_none() {
            return Err("--ranking-pairs requires --init-weights <checkpoint.bin>".to_string());
        }
        if resume_adam.is_some() || resume_checkpoint.is_some() {
            return Err(
                "--ranking-pairs does not support --resume-adam or --resume-checkpoint yet"
                    .to_string(),
            );
        }
        if wdl_lambda.is_some() || search_target_weight != 1.0 {
            return Err("--ranking-pairs does not mix scalar WDL/static targets".to_string());
        }
        if ranking_parent_balanced && ranking_max_pairs != 0 {
            return Err(
                "--ranking-parent-balanced cannot combine with --ranking-max-pairs".to_string(),
            );
        }
        if ranking_objective == RankingObjective::ListwiseSoftmax
            && (!ranking_parent_balanced || ranking_batch_pairs != 1)
        {
            return Err(
                "--ranking-objective listwise-softmax requires --ranking-parent-balanced and --ranking-batch-pairs 1"
                    .to_string(),
            );
        }
        if ranking_objective != RankingObjective::Pairwise
            && ranking_pair_weighting != RankingPairWeighting::Uniform
        {
            return Err(
                "--ranking-pair-weighting applies only to --ranking-objective pairwise".to_string(),
            );
        }
    }
    let epochs_u32 = u32::try_from(epochs)
        .map_err(|_| "--epochs exceeds the supported u32 range".to_string())?;
    let lr_schedule_epochs =
        trainer::resolve_schedule_epochs(epochs_u32, lr_schedule_epochs, warmup_epochs)?;

    Ok(Args {
        games_dir,
        positions_path,
        positions_sha256,
        positions_storage,
        positions_manifest,
        positions_audit_only,
        diagnostic_manifest,
        diagnostic_manifest_sha256,
        validation_positions_path,
        validation_positions_sha256,
        ranking_pairs_path,
        ranking_epochs,
        ranking_max_pairs,
        ranking_batch_pairs,
        ranking_parent_balanced,
        ranking_objective,
        ranking_pair_weighting,
        ranking_temperature_cp,
        output,
        epochs,
        sample,
        best_every,
        min_rate,
        quiet,
        min_ply,
        label_depth,
        label_time_ms,
        label_nodes,
        teacher_score_cap,
        search_target_weight,
        teacher_eval,
        teacher_weights,
        teacher_nnue_output,
        nnue_output,
        init_weights,
        export,
        build_book,
        book_max_ply,
        book_min_count,
        depths,
        scored_path,
        min_stability,
        stability_weighted,
        label_threshold_cp,
        phase_weights,
        side_balance,
        source_cap,
        validation_ratio,
        init_seed: init_seed.unwrap_or(seed),
        l2_bias_init,
        split_seed: split_seed.unwrap_or(seed),
        checkpoint_dir,
        resume_adam,
        resume_checkpoint,
        resume_checkpoint_every_games,
        stop_after_resume_checkpoint,
        teacher_cache_path,
        reuse_teacher_cache,
        cache_only,
        strict_positions,
        exclude_mate_labels,
        wdl_lambda,
        lr,
        lr_schedule,
        min_lr,
        warmup_epochs,
        lr_schedule_epochs,
        eval_only,
        grad_clip_norm,
        ft_clip_norm,
        l2_clip_norm,
        out_clip_norm,
        trace_positions,
        shuffle_seed,
        cp_wdl_grad_trace,
        wdl_target_scale,
        sample_grad_trace,
        trace_weights,
        diagnostic_freeze_layer,
        diagnostic_freeze_from_position,
        diagnostic_freeze_until_position,
        diagnostic_ft_active_block,
        diagnostic_ft_frozen_block,
        diagnostic_ft_frozen_first,
        diagnostic_ft_reactivate_from_position,
        diagnostic_ft_reactivate_until_position,
        diagnostic_ft_reactivate2_from_position,
        diagnostic_ft_reactivate2_until_position,
        diagnostic_replay_component,
        diagnostic_replay_from_position,
        diagnostic_replay_until_position,
        diagnostic_shadow_trace_from_position,
        diagnostic_shadow_trace_until_position,
        diagnostic_shadow_trace_probe_set,
        diagnostic_conflict_mask,
        diagnostic_rate_matched_mask_count,
        diagnostic_rate_matched_mask_total,
        diagnostic_rate_matched_mask_seed,
    })
}

/// Reads `git rev-parse HEAD` once at trainer startup. `None` if git
/// isn't available or this isn't a git checkout -- metadata should
/// degrade gracefully, not fail the whole run over a missing commit hash.
fn git_commit_hash() -> Option<String> {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
}

/// Cheap dataset fingerprint: hashes each file's path and size, not its
/// contents -- fine for noticing "this run used a different dataset than
/// that one," not meant to detect a byte-for-byte content change (reading
/// every CSA file's contents just to fingerprint it would cost as much as
/// parsing the dataset a second time). Reuses `positions::sfen_hash`'s
/// FNV-1a as a general string hash rather than writing a second hash
/// algorithm for the same purpose.
fn dataset_hash(paths: &[PathBuf]) -> u64 {
    let mut sorted: Vec<&PathBuf> = paths.iter().collect();
    sorted.sort();
    let joined: String = sorted
        .iter()
        .map(|p| {
            let len = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            format!("{}:{}\0", p.display(), len)
        })
        .collect();
    positions::sfen_hash(&joined, 0)
}

fn file_sha256(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|error| format!("cannot read {path:?}: {error}"))?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| format!("cannot hash {path:?}: {error}"))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn corpus_sha256(paths: &[PathBuf]) -> Result<String, String> {
    let mut members = Vec::with_capacity(paths.len());
    for path in paths {
        let size = fs::metadata(path)
            .map_err(|error| format!("cannot stat {path:?}: {error}"))?
            .len();
        members.push((file_sha256(path)?, size));
    }
    members.sort();
    let mut digest = Sha256::new();
    digest.update(b"sekirei-corpus-sha256-v1\0");
    for (member, size) in members {
        digest.update(size.to_le_bytes());
        digest.update(member.as_bytes());
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[derive(Serialize)]
struct OpeningBookManifest<'a> {
    schema: &'static str,
    sekirei_version: &'static str,
    source_commit: Option<&'a str>,
    book_library: &'static str,
    book_library_version: &'static str,
    input_corpus: OpeningBookCorpus<'a>,
    adapter: OpeningBookAdapter,
    effective_parameters: OpeningBookParameters<'a>,
    build_config: &'a sekirei_book::BuildConfig,
    build_config_fingerprint: u64,
    observation_count: usize,
    retained_state_count: usize,
    output_sha256: &'a str,
}

#[derive(Serialize)]
struct OpeningBookCorpus<'a> {
    identifier: &'a str,
    sha256: &'a str,
    source_file_count: usize,
    parsed_game_count: usize,
}

#[derive(Serialize)]
struct OpeningBookAdapter {
    id: &'static str,
    version: u32,
}

#[derive(Serialize)]
struct OpeningBookParameters<'a> {
    min_rate: f32,
    max_ply: usize,
    min_count: u64,
    output_format: &'a str,
}

fn verify_expected_sha256(label: &str, expected: Option<&str>, actual: &str) -> Result<(), String> {
    let Some(expected) = expected else {
        return Ok(());
    };
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(
            "expected SHA-256 for {label} must be 64 hexadecimal characters"
        ));
    }
    if !expected.eq_ignore_ascii_case(actual) {
        return Err(format!(
            "{label} SHA-256 mismatch: expected {expected}, found {actual}"
        ));
    }
    Ok(())
}

/// Order-independent fingerprint of which positions/games landed in the
/// validation split -- wrapping-add so duplicate keys can't cancel each
/// other out the way XOR would. `dataset_hash` alone can't distinguish two
/// different splits of the same dataset (different seed or ratio); this
/// closes that gap.
fn split_hash(keys: impl Iterator<Item = String>) -> u64 {
    keys.fold(0u64, |acc, k| acc.wrapping_add(positions::sfen_hash(&k, 0)))
}

/// Fingerprint of a saved checkpoint's raw weight bytes -- same FNV-1a as
/// `positions::sfen_hash`, applied directly to bytes instead of a `&str`
/// since weight files aren't valid UTF-8. Re-reading the just-written file
/// doubles as a write-integrity check.
fn checkpoint_hash(bytes: &[u8]) -> u64 {
    let mut h = 14695981039346656037u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

/// Activates the evaluator used at teacher-search leaves and returns its
/// stable cache/resume identity. Material remains the default and preserves
/// all previous behavior. A fixed NNUE teacher is loaded once for the process;
/// its weight-byte hash prevents cache or resume reuse with another teacher.
fn configure_teacher(args: &Args) -> Result<String, String> {
    let mut identity = match args.teacher_eval {
        TeacherEval::Material => "material".to_string(),
        TeacherEval::Nnue => {
            let path = args
                .teacher_weights
                .as_ref()
                .ok_or_else(|| "NNUE teacher has no weight path".to_string())?;
            let bytes = fs::read(path)
                .map_err(|error| format!("cannot read NNUE teacher weights {path:?}: {error}"))?;
            validate_nnue_output_metadata(path, args.teacher_nnue_output, &bytes)?;
            set_nnue_output_mode(match args.teacher_nnue_output {
                NnueOutput::Absolute => NnueOutputMode::Absolute,
                NnueOutput::ResidualMaterial => NnueOutputMode::ResidualMaterial,
            });
            load_weights(path)
                .map_err(|error| format!("cannot load NNUE teacher weights {path:?}: {error}"))?;
            format!(
                "nnue:{}:{:016x}",
                args.teacher_nnue_output.as_str(),
                checkpoint_hash(&bytes)
            )
        }
    };
    if let Some(limit_ms) = args.label_time_ms {
        identity.push_str(&format!(":time{limit_ms}ms"));
    }
    if let Some(limit) = args.label_nodes {
        identity.push_str(&format!(":nodes{limit}"));
    }
    // Positions mode historically used interactive `Searcher::search()` for
    // cache misses while CSA labels used `search_for_teacher()`.  The
    // positions route now uses the latter as well.  Keep the old cache
    // namespace separate: cached scores do not record iteration completion
    // or which root-only filter produced them, so reusing old entries would
    // silently retain the previous training contract.
    if args.positions_path.is_some() {
        identity.push_str(":positions-teacher-v2");
    }
    Ok(identity)
}

/// Residual teachers are never inferred from their raw binary: their output
/// sidecar and byte fingerprint must agree before they are allowed to label a
/// new run.  Legacy absolute teachers without a sidecar remain supported.
fn validate_nnue_output_metadata(
    weights: &Path,
    expected: NnueOutput,
    bytes: &[u8],
) -> Result<(), String> {
    let sidecar = weights.with_extension("meta.json");
    if !sidecar.exists() {
        return if expected == NnueOutput::Absolute {
            Ok(())
        } else {
            Err(format!(
                "residual NNUE weights require output metadata {sidecar:?}"
            ))
        };
    }
    let text = fs::read_to_string(&sidecar)
        .map_err(|error| format!("cannot read NNUE teacher metadata {sidecar:?}: {error}"))?;
    let metadata: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| format!("invalid NNUE teacher metadata {sidecar:?}: {error}"))?;
    if metadata.get("format").and_then(|v| v.as_str()) != Some("sekirei-nnue-output-v1") {
        return Err(format!(
            "unsupported NNUE output metadata format in {sidecar:?}"
        ));
    }
    if metadata.get("nnue_output").and_then(|v| v.as_str()) != Some(expected.as_str()) {
        return Err(format!(
            "NNUE output mode does not match the requested output mode {}",
            expected.as_str()
        ));
    }
    let expected_hash = format!("{:016x}", checkpoint_hash(bytes));
    if metadata.get("checkpoint_hash").and_then(|v| v.as_str()) != Some(expected_hash.as_str()) {
        return Err(format!(
            "NNUE output metadata hash does not match {weights:?}"
        ));
    }
    if expected == NnueOutput::ResidualMaterial
        && metadata.get("baseline").and_then(|v| v.as_str()) != Some("material-v1")
    {
        return Err(format!(
            "residual NNUE metadata lacks material-v1 baseline in {sidecar:?}"
        ));
    }
    Ok(())
}

/// Loads inference-only weights for a fresh fine-tuning run.  Optimizer
/// moments are intentionally not part of an NNUE binary, so converting it to
/// `TrainWeights` yields zeroed Adam state rather than pretending this is a
/// resumable checkpoint.  The byte identity is included in the resume recipe
/// so a later `--resume-checkpoint` cannot silently switch its origin.
fn load_initial_weights(args: &Args) -> Result<Option<(trainer::TrainWeights, String)>, String> {
    let Some(path) = &args.init_weights else {
        return Ok(None);
    };
    let bytes = fs::read(path)
        .map_err(|error| format!("cannot read initial NNUE weights {path:?}: {error}"))?;
    validate_nnue_output_metadata(path, args.nnue_output, &bytes)?;
    let weights = sekirei_core::nnue::read_weights(path)
        .map_err(|error| format!("cannot load initial NNUE weights {path:?}: {error}"))?;
    let identity = format!(
        "{}:{:016x}",
        args.nnue_output.as_str(),
        checkpoint_hash(&bytes)
    );
    Ok(Some((
        trainer::TrainWeights::from_nnue_weights(&weights),
        identity,
    )))
}

/// Stable recipe identity for complete resume. Output paths and the total
/// target epoch are intentionally excluded: extending a run must be allowed,
/// while changing data or any optimization/label setting must be rejected.
fn resume_config_fingerprint(
    args: &Args,
    dataset: &str,
    split: u64,
    teacher_identity: &str,
    initial_weights_identity: Option<&str>,
) -> String {
    let mut phase_weights: Vec<_> = args.phase_weights.iter().collect();
    phase_weights.sort_by(|a, b| a.0.cmp(b.0));
    let recipe = format!(
        "dataset={dataset};split={split};teacher={teacher_identity};initial_weights={initial_weights_identity:?};nnue_output={};sample={};quiet={};min_ply={};label_depth={};label_time_ms={:?};label_nodes={:?};teacher_score_cap={};exclude_mate_labels={};search_target_weight={};min_rate={};stability={};stability_weighted={};side_balance={};source_cap={};validation_ratio={:.9};init_seed={};split_seed={};shuffle_seed={:?};wdl_lambda={:?};wdl_target_scale={};lr={};schedule={:?};min_lr={};warmup={};schedule_epochs={};phase_weights={phase_weights:?}",
        args.nnue_output.as_str(),
        args.sample,
        args.quiet,
        args.min_ply,
        args.label_depth,
        args.label_time_ms,
        args.label_nodes,
        args.teacher_score_cap,
        args.exclude_mate_labels,
        args.search_target_weight,
        args.min_rate,
        args.min_stability,
        args.stability_weighted,
        args.side_balance,
        args.source_cap,
        args.validation_ratio,
        args.init_seed,
        args.split_seed,
        args.shuffle_seed,
        args.wdl_lambda,
        args.wdl_target_scale,
        args.lr,
        args.lr_schedule,
        args.min_lr,
        args.warmup_epochs,
        args.lr_schedule_epochs,
    );
    format!("{:016x}", positions::sfen_hash(&recipe, 0))
}

/// Folds `Trainer::eval_game` over every game in `valid_idxs` -- the CSA
/// path's validation pass, shared by the per-epoch loop and `--eval-only`
/// (which runs it once against an externally loaded checkpoint instead of
/// a just-trained one).
fn eval_validation_set(
    trainer: &mut Trainer,
    games: &[csa::CsaGame],
    valid_idxs: &[usize],
    args: &Args,
    cache: &mut HashMap<String, i32>,
) -> trainer::ValidStats {
    let start = Instant::now();
    let mut last_progress = Instant::now();
    let mut acc = trainer::ValidStats::default();
    // Same time-based heartbeat as the training loop -- without it,
    // validation is completely invisible: it's a real teacher-search cost
    // (every held-out position may need a fresh search, same as training)
    // but was previously silent, which once looked indistinguishable from
    // a stuck/hung process during a long cold-cache run.
    for (i, &gi) in valid_idxs.iter().enumerate() {
        acc = acc
            + trainer.eval_game(
                &games[gi],
                args.sample,
                args.quiet,
                args.min_ply,
                args.label_depth,
                args.wdl_lambda,
                args.wdl_target_scale,
                cache,
            );
        if last_progress.elapsed() >= Duration::from_secs(5) {
            let elapsed = start.elapsed().as_secs_f64();
            eprintln!(
                "  valid progress: game {}/{}  positions={}  elapsed={elapsed:.1}s  cache_hits={}  cache_misses={}  search_time={:.1}s",
                i + 1,
                valid_idxs.len(),
                acc.count,
                trainer.cache_hits,
                trainer.cache_misses,
                trainer.search_time_ns as f64 / 1e9,
            );
            last_progress = Instant::now();
        }
    }
    acc
}

/// Assembles one epoch's `EpochDiagnostics` from `Trainer`'s accumulated
/// counters -- shared by both the `--positions` and `--games` paths so the
/// growing metric list only needs updating in one place.
fn build_diag(
    trainer: &Trainer,
    w: &sekirei_core::nnue::NnueWeights,
    param_update_norm: Option<f32>,
) -> diagnostics::EpochDiagnostics {
    let (output_mean, output_std) = diagnostics::mean_std(
        trainer.output_sum,
        trainer.output_sum_sq,
        trainer.total_count,
    );
    let l2_activation_frequency_per_neuron = diagnostics::l2_activation_frequency_per_neuron(
        &trainer.l2_zero_count,
        trainer.l2_sample_count,
    );
    let l2_saturation_frequency_per_neuron = diagnostics::l2_saturation_frequency_per_neuron(
        &trainer.l2_sat_count,
        trainer.l2_sample_count,
    );
    let l2_activation_frequency_mean = if l2_activation_frequency_per_neuron.is_empty() {
        0.0
    } else {
        l2_activation_frequency_per_neuron.iter().sum::<f32>()
            / l2_activation_frequency_per_neuron.len() as f32
    };
    let l2_saturation_frequency_mean = if l2_saturation_frequency_per_neuron.is_empty() {
        0.0
    } else {
        l2_saturation_frequency_per_neuron.iter().sum::<f32>()
            / l2_saturation_frequency_per_neuron.len() as f32
    };
    let pooled_l2_values: Vec<f32> = trainer.l2_values.iter().flatten().copied().collect();
    let p = diagnostics::percentiles(&pooled_l2_values, &[0.01, 0.10, 0.50, 0.90, 0.99]);
    let (ft_grad_norm_mean, ft_grad_norm_std) = diagnostics::mean_std(
        trainer.ft_grad_norm_sum,
        trainer.ft_grad_norm_sum_sq,
        trainer.total_count,
    );
    let (l2_grad_norm_mean, l2_grad_norm_std) = diagnostics::mean_std(
        trainer.l2_grad_norm_sum,
        trainer.l2_grad_norm_sum_sq,
        trainer.total_count,
    );
    let (out_grad_norm_mean, out_grad_norm_std) = diagnostics::mean_std(
        trainer.out_grad_norm_sum,
        trainer.out_grad_norm_sum_sq,
        trainer.total_count,
    );
    let gp = diagnostics::percentiles(&trainer.global_grad_norm_values, &[0.50, 0.90, 0.95, 0.99]);
    let op = diagnostics::percentiles(&trainer.out_grad_norm_values, &[0.95, 0.99]);
    let (out_grad_norm_after_mean, out_grad_norm_after_std) = diagnostics::mean_std(
        trainer.out_grad_norm_after_sum,
        trainer.out_grad_norm_after_sum_sq,
        trainer.total_count,
    );
    let clip_rate = |count: u64| {
        if trainer.total_count > 0 {
            count as f64 / trainer.total_count as f64
        } else {
            0.0
        }
    };
    let (ft_update_norm_mean, ft_update_norm_std) = diagnostics::mean_std(
        trainer.ft_update_norm_sum,
        trainer.ft_update_norm_sum_sq,
        trainer.total_count,
    );
    let (l2_update_norm_mean, l2_update_norm_std) = diagnostics::mean_std(
        trainer.l2_update_norm_sum,
        trainer.l2_update_norm_sum_sq,
        trainer.total_count,
    );
    let (out_update_norm_mean, out_update_norm_std) = diagnostics::mean_std(
        trainer.out_update_norm_sum,
        trainer.out_update_norm_sum_sq,
        trainer.total_count,
    );
    let (target_mean, target_std) = diagnostics::mean_std(
        trainer.target_sum,
        trainer.target_sum_sq,
        trainer.total_count,
    );
    let pred_eval_correlation = diagnostics::pearson_correlation(
        trainer.total_count,
        trainer.output_sum,
        trainer.output_sum_sq,
        trainer.eval_teacher_sum,
        trainer.eval_teacher_sum_sq,
        trainer.pred_eval_prod_sum,
    );
    let train_cp_component = if trainer.total_count > 0 {
        trainer.cp_component_sum / trainer.total_count as f64
    } else {
        0.0
    };
    let train_wdl_component = if trainer.wdl_component_count > 0 {
        Some(trainer.wdl_component_sum / trainer.wdl_component_count as f64)
    } else {
        None
    };
    diagnostics::EpochDiagnostics {
        param_update_norm,
        ft_active_ratio: diagnostics::ratio(&trainer.ft_ever_active),
        ft_saturation_ratio: diagnostics::ratio(&trainer.ft_ever_saturated),
        output_mean,
        output_std,
        quantized_ft_zero_ratio: diagnostics::quantized_ft_zero_ratio(w),
        l2_ever_active_ratio: diagnostics::ratio(&trainer.l2_ever_active),
        l2_ever_saturated_ratio: diagnostics::ratio(&trainer.l2_ever_saturated),
        l2_dead_neurons: diagnostics::l2_dead_neurons(
            &trainer.l2_zero_count,
            trainer.l2_sample_count,
        ),
        l2_activation_frequency_mean,
        l2_saturation_frequency_mean,
        l2_activation_frequency_per_neuron,
        l2_saturation_frequency_per_neuron,
        l2_preactivation_p01: p[0],
        l2_preactivation_p10: p[1],
        l2_preactivation_p50: p[2],
        l2_preactivation_p90: p[3],
        l2_preactivation_p99: p[4],
        l2_bias_per_neuron: trainer.weights.l2_bias().to_vec(),
        l2_row_weight_norm_per_neuron: diagnostics::l2_row_weight_norm_per_neuron(
            trainer.weights.l2(),
            2 * sekirei_core::nnue::L1,
            sekirei_core::nnue::L2,
        ),
        output_weight_norm: diagnostics::output_weight_norm(trainer.weights.out()),
        output_bias: trainer.weights.out_bias(),
        ft_grad_norm_mean,
        ft_grad_norm_std,
        l2_grad_norm_mean,
        l2_grad_norm_std,
        out_grad_norm_mean,
        out_grad_norm_std,
        global_grad_norm_p50: gp[0],
        global_grad_norm_p90: gp[1],
        global_grad_norm_p95: gp[2],
        global_grad_norm_p99: gp[3],
        ft_update_norm_mean,
        ft_update_norm_std,
        l2_update_norm_mean,
        l2_update_norm_std,
        out_update_norm_mean,
        out_update_norm_std,
        target_mean,
        target_std,
        pred_eval_correlation,
        train_cp_component,
        train_wdl_component,
        grad_clip_count: trainer.grad_clip_count,
        ft_clip_trigger_rate: clip_rate(trainer.ft_clip_count),
        l2_clip_trigger_rate: clip_rate(trainer.l2_clip_count),
        out_clip_trigger_rate: clip_rate(trainer.out_clip_count),
        out_grad_norm_p95: op[0],
        out_grad_norm_p99: op[1],
        out_grad_norm_after_mean,
        out_grad_norm_after_std,
        masked_position_count: trainer.masked_position_count,
        eligible_position_count: trainer.wdl_component_count,
        conflict_group: diagnostics::build_conflict_group_summary(&trainer.conflict_group),
        nonconflict_group: diagnostics::build_conflict_group_summary(&trainer.nonconflict_group),
        ft_dead_neurons: diagnostics::l2_dead_neurons(
            &trainer.ft_zero_count,
            trainer.l2_sample_count,
        ),
        ft_activation_frequency_mean: {
            let f = diagnostics::l2_activation_frequency_per_neuron(
                &trainer.ft_zero_count,
                trainer.l2_sample_count,
            );
            if f.is_empty() {
                0.0
            } else {
                f.iter().sum::<f32>() / f.len() as f32
            }
        },
    }
}

/// Prints the per-epoch gradient/update-norm/target diagnostics -- shared
/// by both training paths so the two call sites don't drift.
fn print_grad_diag_lines(diag: &diagnostics::EpochDiagnostics, train_count: u64) {
    let clip_rate = if train_count > 0 {
        diag.grad_clip_count as f64 / train_count as f64
    } else {
        0.0
    };
    eprintln!(
        "  grad: ft={:.4}±{:.4}  l2={:.4}±{:.4}  out={:.5}±{:.5}  (mean±std)  global_p50={:.4}  p90={:.4}  p95={:.4}  p99={:.4}  clipped={}/{} ({:.1}%)",
        diag.ft_grad_norm_mean,
        diag.ft_grad_norm_std,
        diag.l2_grad_norm_mean,
        diag.l2_grad_norm_std,
        diag.out_grad_norm_mean,
        diag.out_grad_norm_std,
        diag.global_grad_norm_p50,
        diag.global_grad_norm_p90,
        diag.global_grad_norm_p95,
        diag.global_grad_norm_p99,
        diag.grad_clip_count,
        train_count,
        clip_rate * 100.0,
    );
    eprintln!(
        "  layer_clip: ft={:.1}%  l2={:.1}%  out={:.1}%  (independent per-layer trigger rates)  out_grad_p95={:.4}  p99={:.4}  out_grad_norm={:.4}→{:.4} (before→after, mean)",
        diag.ft_clip_trigger_rate * 100.0,
        diag.l2_clip_trigger_rate * 100.0,
        diag.out_clip_trigger_rate * 100.0,
        diag.out_grad_norm_p95,
        diag.out_grad_norm_p99,
        diag.out_grad_norm_mean,
        diag.out_grad_norm_after_mean,
    );
    eprintln!(
        "  update: ft={:.6}±{:.6}  l2={:.6}±{:.6}  out={:.6}±{:.6}  (mean±std, applied Adam step)",
        diag.ft_update_norm_mean,
        diag.ft_update_norm_std,
        diag.l2_update_norm_mean,
        diag.l2_update_norm_std,
        diag.out_update_norm_mean,
        diag.out_update_norm_std,
    );
    eprintln!(
        "  target: mean={:.3}  std={:.3}  pred_eval_corr={:.4}  cp_component={:.3}  wdl_component={}  out_weight_norm={:.4}  out_bias={:.4}",
        diag.target_mean,
        diag.target_std,
        diag.pred_eval_correlation,
        diag.train_cp_component,
        diag.train_wdl_component
            .map(|w| format!("{w:.3}"))
            .unwrap_or_else(|| "n/a".to_string()),
        diag.output_weight_norm,
        diag.output_bias,
    );
}

/// Writes `--trace-positions`'s per-neuron snapshots for one epoch, if any
/// were taken (empty `snapshots` -- the flag was omitted -- writes
/// nothing, matching every other diagnostic flag's "default unchanged"
/// behavior). Mirrors `save_checkpoint_meta`'s sidecar-file shape.
fn save_trace_json(path: &Path, snapshots: &[diagnostics::TraceSnapshot]) -> std::io::Result<()> {
    if snapshots.is_empty() {
        return Ok(());
    }
    let json = serde_json::to_string_pretty(snapshots)?;
    write_atomic(path, json.as_bytes())
}

/// One JSON object per line (not a pretty array like `save_trace_json`) --
/// `--sample-grad-trace` can record hundreds of positions per epoch, and
/// the Stage 2 offline analyzer streams this file line by line.
fn save_sample_grad_jsonl(
    path: &Path,
    records: &[diagnostics::SampleGradRecord],
) -> std::io::Result<()> {
    if records.is_empty() {
        return Ok(());
    }
    let mut out = String::new();
    for r in records {
        out.push_str(&serde_json::to_string(r)?);
        out.push('\n');
    }
    write_atomic(path, out.as_bytes())
}

/// `--diagnostic-shadow-trace-probe-set`: one SFEN board per line, blank
/// lines and `#`-prefixed comments skipped, unparseable lines skipped with
/// a warning (same tolerance as `l2_alignment_formation_probe.rs`'s own
/// stdin reader -- this is operator-supplied diagnostic input, not
/// something to fail the whole run over a single bad line).
fn load_shadow_trace_probe_boards(path: &Path) -> std::io::Result<Vec<Board>> {
    let text = fs::read_to_string(path)?;
    let mut boards = Vec::new();
    for line in text.lines() {
        let sfen = line.trim();
        if sfen.is_empty() || sfen.starts_with('#') {
            continue;
        }
        match Board::from_sfen(sfen) {
            Ok(b) => boards.push(b),
            Err(e) => eprintln!("  shadow-trace probe set: skip unparseable line ({e}): {sfen}"),
        }
    }
    Ok(boards)
}

/// One JSON object per line, same convention as `save_sample_grad_jsonl`.
fn save_shadow_trace_jsonl(
    path: &Path,
    records: &[diagnostics::ShadowTraceRecord],
) -> std::io::Result<()> {
    if records.is_empty() {
        return Ok(());
    }
    let mut out = String::new();
    for r in records {
        out.push_str(&serde_json::to_string(r)?);
        out.push('\n');
    }
    write_atomic(path, out.as_bytes())
}

/// `--trace-weights`: one full weights checkpoint per `--trace-positions`
/// marker, named `<checkpoint base>.posM.bin` (`checkpoint` already carries
/// the `.epochN` part, e.g. `out.epoch1.bin` -> `out.epoch1.pos128.bin`).
/// Saved via the same `to_nnue_weights()`/`save_weights` path epoch-end
/// checkpoints use, so existing tooling (e.g. `l2_saturation_probe`) reads
/// these directly.
fn save_weight_snapshots(checkpoint: &Path, snapshots: &[(u64, trainer::TrainWeights)]) {
    for (pos, w) in snapshots {
        let nn = w.to_nnue_weights();
        let path = checkpoint.with_extension(format!("pos{pos}.bin"));
        match sekirei_core::nnue::save_weights(&nn, &path) {
            Ok(_) => eprintln!("  weights   → {:?} (pos {pos})", path),
            Err(e) => eprintln!("  weight snapshot save failed (pos {pos}): {e}"),
        }
    }
}

/// A binary `SEKIRW01` checkpoint intentionally has no semantic tag so old
/// engines remain able to read it.  Residual candidates therefore carry this
/// adjacent, atomically-written declaration; consumers must default missing
/// sidecars to `absolute`, never infer a residual mode from parameter values.
fn save_output_mode_sidecar(output: &Path, mode: NnueOutput) -> io::Result<()> {
    let path = output.with_extension("meta.json");
    let bytes_on_disk = fs::read(output)?;
    let bytes = serde_json::to_vec_pretty(&serde_json::json!({
        "format": "sekirei-nnue-output-v1",
        "nnue_output": mode.as_str(),
        "baseline": if mode == NnueOutput::ResidualMaterial {
            Some("material-v1")
        } else {
            None
        },
        "checkpoint_hash": format!("{:016x}", checkpoint_hash(&bytes_on_disk)),
    }))
    .map_err(io::Error::other)?;
    write_atomic(&path, &bytes)
}

#[allow(clippy::too_many_arguments)]
fn save_checkpoint_meta(
    path: &Path,
    args: &Args,
    teacher_identity: &str,
    epoch: usize,
    train_count: u64,
    valid_count: u64,
    train_games: Option<u64>,
    valid_games: Option<u64>,
    split_hash: u64,
    diag: &diagnostics::EpochDiagnostics,
    git_commit: Option<&str>,
    dataset_hash: u64,
    positions_sha256: Option<&str>,
    validation_positions_sha256: Option<&str>,
    checkpoint_hash: u64,
    cache_hits: Option<u64>,
    cache_misses: Option<u64>,
    search_time_ns: Option<u64>,
    // `None` on the positions path, which has no per-game WDL target to
    // compare against -- only the CSA path's `eval_game` produces this.
    valid_stats: Option<&trainer::ValidStats>,
) -> std::io::Result<()> {
    let (
        valid_cp_mse,
        valid_wdl_loss,
        valid_calibration_error,
        valid_output_mean,
        valid_output_std,
        valid_output_min,
        valid_output_max,
        valid_output_range,
    ) = match valid_stats {
        Some(s) => {
            let cp_mse = if s.count > 0 {
                Some(s.cp_mse_sum / s.count as f64)
            } else {
                None
            };
            let wdl_loss = if s.wdl_count > 0 {
                Some(s.wdl_loss_sum / s.wdl_count as f64)
            } else {
                None
            };
            let calibration_error = if s.wdl_count > 0 {
                Some(diagnostics::expected_calibration_error(
                    &s.calibration_bucket_count,
                    &s.calibration_bucket_predicted_sum,
                    &s.calibration_bucket_actual_sum,
                ))
            } else {
                None
            };
            let (mean, std) = diagnostics::mean_std(s.output_sum, s.output_sum_sq, s.count);
            // min/max are computed directly (no variance-formula
            // cancellation), so they're the reliable signal for "is output
            // truly constant" when `std` rounds to 0.000 -- see ValidStats.
            let (min, max, range) = if s.count > 0 {
                (
                    Some(s.output_min),
                    Some(s.output_max),
                    Some(s.output_max - s.output_min),
                )
            } else {
                (None, None, None)
            };
            (
                cp_mse,
                wdl_loss,
                calibration_error,
                Some(mean),
                Some(std),
                min,
                max,
                range,
            )
        }
        None => (None, None, None, None, None, None, None, None),
    };
    let meta = serde_json::json!({
        "epoch": epoch,
        "positions": args.positions_path,
        "teacher_source": "sekirei_internal_search",
        "diagnostic_observations_used_as_teacher": false,
        "diagnostic_manifest": args.diagnostic_manifest,
        "diagnostic_manifest_sha256": args.diagnostic_manifest_sha256,
        "validation_positions": args.validation_positions_path,
        "games_dir": args.games_dir,
        "min_rate": args.min_rate,
        "sample": args.sample,
        "scored": args.scored_path,
        "label_depth": args.label_depth,
        "label_time_ms": args.label_time_ms,
        "label_nodes": args.label_nodes,
        "teacher_score_cap": args.teacher_score_cap,
        "exclude_mate_labels": args.exclude_mate_labels,
        "search_target_weight": args.search_target_weight,
        "teacher_eval": format!("{:?}", args.teacher_eval).to_lowercase(),
        "teacher_nnue_output": args.teacher_nnue_output.as_str(),
        "nnue_output": args.nnue_output.as_str(),
        "teacher_identity": teacher_identity,
        "teacher_weights": args.teacher_weights,
        "wdl_lambda": args.wdl_lambda,
        "wdl_target_scale": args.wdl_target_scale,
        "phase_weights": args.phase_weights,
        "side_balance": args.side_balance,
        "source_cap": args.source_cap,
        "validation_ratio": args.validation_ratio,
        // Split from a single dual-purpose `seed` (2026-07-14): init_seed
        // drives TrainWeights::new_seeded, split_seed drives the
        // validation split and positions-path source_cap -- separable so
        // an init-sensitivity sweep doesn't also reshuffle the data split.
        "init_seed": args.init_seed,
        "l2_bias_init": args.l2_bias_init,
        "split_seed": args.split_seed,
        // `None` (the default) means natural game order -- see
        // `epoch1_batch_trace.md`'s Stage 2 for the order-sensitivity
        // finding this records the recipe for.
        "shuffle_seed": args.shuffle_seed,
        "lr": args.lr,
        "lr_schedule": format!("{:?}", args.lr_schedule),
        "min_lr": args.min_lr,
        "warmup_epochs": args.warmup_epochs,
        "cache_only": args.cache_only,
        // `epochs` is the run's planned total epoch count; `lr_schedule_epochs`
        // is the (possibly longer) horizon the LR curve was shaped for --
        // e.g. epochs=3/lr_schedule_epochs=20 reproduces the first 3 epochs
        // of a 20-epoch schedule. Equal unless --lr-schedule-epochs was set.
        "epochs": args.epochs,
        "lr_schedule_epochs": args.lr_schedule_epochs,
        "train_count": train_count,
        "valid_count": valid_count,
        // Game-level counts; `None` on the positions path, which has no
        // game grouping (each row is an independent labeled position).
        "train_games": train_games,
        "valid_games": valid_games,
        // Fingerprint of which positions/games landed in validation --
        // distinguishes different splits of the same dataset, which
        // dataset_hash alone cannot.
        "split_hash": split_hash,
        "architecture": format!(
            "INPUT={} L1={} L2={}",
            sekirei_core::nnue::INPUT,
            sekirei_core::nnue::L1,
            sekirei_core::nnue::L2
        ),
        "git_commit": git_commit,
        "dataset_hash": dataset_hash,
        "positions_sha256": positions_sha256,
        "positions_storage": args.positions_path.as_ref().map(|_| args.positions_storage.as_str()),
        "positions_ingest_manifest": args.positions_path.as_ref().map(|_| positions_manifest_path(args)),
        "validation_positions_sha256": validation_positions_sha256,
        // FNV-1a over the just-saved checkpoint's raw weight bytes -- lets a
        // later gate/selection step verify a checkpoint file is exactly the
        // one this metadata describes.
        "checkpoint_hash": format!("{checkpoint_hash:016x}"),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "search_time_secs": search_time_ns.map(|ns| ns as f64 / 1e9),
        "param_update_norm": diag.param_update_norm,
        "ft_active_ratio": diag.ft_active_ratio,
        "ft_saturation_ratio": diag.ft_saturation_ratio,
        "output_mean": diag.output_mean,
        "output_std": diag.output_std,
        "quantized_ft_zero_ratio": diag.quantized_ft_zero_ratio,
        // "ever" = at least once during the epoch (set-membership), distinct
        // from the frequency-based fields below. See diagnostics.rs.
        "l2_ever_active_ratio": diag.l2_ever_active_ratio,
        "l2_ever_saturated_ratio": diag.l2_ever_saturated_ratio,
        "l2_dead_neurons": diag.l2_dead_neurons,
        "l2_activation_frequency_mean": diag.l2_activation_frequency_mean,
        "l2_saturation_frequency_mean": diag.l2_saturation_frequency_mean,
        "l2_activation_frequency_per_neuron": diag.l2_activation_frequency_per_neuron,
        "l2_saturation_frequency_per_neuron": diag.l2_saturation_frequency_per_neuron,
        "l2_preactivation_p01": diag.l2_preactivation_p01,
        "l2_preactivation_p10": diag.l2_preactivation_p10,
        "l2_preactivation_p50": diag.l2_preactivation_p50,
        "l2_preactivation_p90": diag.l2_preactivation_p90,
        "l2_preactivation_p99": diag.l2_preactivation_p99,
        "l2_bias_per_neuron": diag.l2_bias_per_neuron,
        "l2_row_weight_norm_per_neuron": diag.l2_row_weight_norm_per_neuron,
        "output_weight_norm": diag.output_weight_norm,
        "output_bias": diag.output_bias,
        // Per-position gradient norm mean/std, one pair per layer. Distinct
        // from update norm below -- under Adam, a smaller gradient doesn't
        // imply a smaller applied step (√v̂ normalizes scale out).
        "ft_grad_norm_mean": diag.ft_grad_norm_mean,
        "ft_grad_norm_std": diag.ft_grad_norm_std,
        "l2_grad_norm_mean": diag.l2_grad_norm_mean,
        "l2_grad_norm_std": diag.l2_grad_norm_std,
        "out_grad_norm_mean": diag.out_grad_norm_mean,
        "out_grad_norm_std": diag.out_grad_norm_std,
        // Percentiles of the whole-network per-position gradient norm --
        // p95/p99 are what a --grad-clip-norm threshold should be chosen
        // from (the tail), not the mean.
        "global_grad_norm_p50": diag.global_grad_norm_p50,
        "global_grad_norm_p90": diag.global_grad_norm_p90,
        "global_grad_norm_p95": diag.global_grad_norm_p95,
        "global_grad_norm_p99": diag.global_grad_norm_p99,
        // Per-position applied-update norm mean/std, one pair per layer --
        // the actual step Adam takes.
        "ft_update_norm_mean": diag.ft_update_norm_mean,
        "ft_update_norm_std": diag.ft_update_norm_std,
        "l2_update_norm_mean": diag.l2_update_norm_mean,
        "l2_update_norm_std": diag.l2_update_norm_std,
        "out_update_norm_mean": diag.out_update_norm_mean,
        "out_update_norm_std": diag.out_update_norm_std,
        // Training target distribution (the blended teacher actually
        // trained against -- within-run monitoring, not comparable across
        // wdl_lambda) and prediction-vs-raw-eval correlation (comparable
        // across wdl_lambda, same rationale as valid_cp_mse).
        "target_mean": diag.target_mean,
        "target_std": diag.target_std,
        "pred_eval_correlation": diag.pred_eval_correlation,
        // Training-side loss split into CP/WDL components -- distinguishes
        // "λ=0.7 is a genuinely better-fitting auxiliary signal" from "λ=0.7
        // just produces a smaller/smoother combined objective while cp fit
        // is no better." Never fed back into the gradient.
        "train_cp_component": diag.train_cp_component,
        "train_wdl_component": diag.train_wdl_component,
        "grad_clip_norm": args.grad_clip_norm,
        "grad_clip_count": diag.grad_clip_count,
        // Independent per-layer clip thresholds -- see Trainer's field docs.
        // ft/l2_clip_trigger_rate == 0.0 with only out_clip_norm set proves
        // output-only clipping left those layers untouched.
        "ft_clip_norm": args.ft_clip_norm,
        "l2_clip_norm": args.l2_clip_norm,
        "out_clip_norm": args.out_clip_norm,
        // Causal freeze diagnostic -- see `Trainer::diagnostic_freeze_layer`'s
        // doc comment. `null`/`0` (both defaults) mean this run never froze
        // anything, byte-identical to the flag not existing.
        "diagnostic_freeze_layer": args.diagnostic_freeze_layer.map(|l| l.as_str()),
        "diagnostic_freeze_from_position": args.diagnostic_freeze_from_position,
        "diagnostic_freeze_until_position": args.diagnostic_freeze_until_position,
        // Intermittent FT freeze pattern -- see
        // `Trainer::diagnostic_ft_active_block`'s doc comment. `0`/`0`
        // (both defaults) mean plain single-window freeze (or no freeze at
        // all if diagnostic_freeze_layer is also null).
        "diagnostic_ft_active_block": args.diagnostic_ft_active_block,
        "diagnostic_ft_frozen_block": args.diagnostic_ft_frozen_block,
        // `false` (default) is the plain active-first cycle -- see
        // `Trainer::diagnostic_ft_frozen_first`'s doc comment.
        "diagnostic_ft_frozen_first": args.diagnostic_ft_frozen_first,
        // `0`/`0` (both defaults) mean no reactivation window -- see
        // `Trainer::diagnostic_ft_reactivate_from_position`'s doc comment.
        "diagnostic_ft_reactivate_from_position": args.diagnostic_ft_reactivate_from_position,
        "diagnostic_ft_reactivate_until_position": args.diagnostic_ft_reactivate_until_position,
        // `0`/`0` (both defaults) mean no second reactivation window -- see
        // `Trainer::diagnostic_ft_reactivate2_from_position`'s doc comment.
        "diagnostic_ft_reactivate2_from_position": args.diagnostic_ft_reactivate2_from_position,
        "diagnostic_ft_reactivate2_until_position": args.diagnostic_ft_reactivate2_until_position,
        // `null` (default) means the counterfactual replay mechanism never
        // ran this epoch -- see `Trainer::diagnostic_replay_component`'s
        // doc comment.
        "diagnostic_replay_component": args.diagnostic_replay_component.map(|c| c.as_str()),
        "diagnostic_replay_from_position": args.diagnostic_replay_from_position,
        "diagnostic_replay_until_position": args.diagnostic_replay_until_position,
        // `null` probe-set path (default) means the shadow trace mechanism
        // never ran this epoch -- see
        // `Trainer::diagnostic_shadow_trace_from_position`'s doc comment.
        // The path itself is recorded (not just on/off) because the probe
        // file lives in ephemeral scratch, not the repo.
        "diagnostic_shadow_trace_from_position": args.diagnostic_shadow_trace_from_position,
        "diagnostic_shadow_trace_until_position": args.diagnostic_shadow_trace_until_position,
        "diagnostic_shadow_trace_probe_set": args.diagnostic_shadow_trace_probe_set.as_ref().map(|p| p.display().to_string()),
        // `null` (default) means teacher-conflict masking never ran this
        // epoch -- see `Trainer::diagnostic_conflict_mask`'s doc comment.
        // Deliberately not called "pcgrad" -- see `ConflictMaskLayer`'s
        // doc comment for why per-position PCGrad-style projection
        // degenerates to this same masking outcome.
        "diagnostic_conflict_mask": args.diagnostic_conflict_mask.map(|c| c.as_str()),
        // `0` (default) means the rate-matched control mechanism never ran
        // this epoch.
        "diagnostic_rate_matched_mask_count": args.diagnostic_rate_matched_mask_count,
        "diagnostic_rate_matched_mask_total": args.diagnostic_rate_matched_mask_total,
        "diagnostic_rate_matched_mask_seed": args.diagnostic_rate_matched_mask_seed,
        "masked_position_count": diag.masked_position_count,
        "eligible_position_count": diag.eligible_position_count,
        "conflict_group": diag.conflict_group,
        "nonconflict_group": diag.nonconflict_group,
        "ft_dead_neurons": diag.ft_dead_neurons,
        "ft_activation_frequency_mean": diag.ft_activation_frequency_mean,
        "ft_clip_trigger_rate": diag.ft_clip_trigger_rate,
        "l2_clip_trigger_rate": diag.l2_clip_trigger_rate,
        "out_clip_trigger_rate": diag.out_clip_trigger_rate,
        "out_grad_norm_p95": diag.out_grad_norm_p95,
        "out_grad_norm_p99": diag.out_grad_norm_p99,
        // "before" is out_grad_norm_mean/std above (always pre-clip); this
        // is the same distribution's mean/std after per-layer clipping.
        "out_grad_norm_after_mean": diag.out_grad_norm_after_mean,
        "out_grad_norm_after_std": diag.out_grad_norm_after_std,
        // Common cross-run yardstick: computed against the same raw
        // teacher components regardless of this run's own `wdl_lambda`,
        // so runs trained at different λ can be compared on one scale
        // (unlike `valid_loss`, which is only comparable within one λ).
        "valid_cp_mse": valid_cp_mse,
        "valid_wdl_loss": valid_wdl_loss,
        "valid_calibration_error": valid_calibration_error,
        "valid_output_mean": valid_output_mean,
        "valid_output_std": valid_output_std,
        // min/max/range computed directly (no variance-formula cancellation)
        // -- the reliable way to tell "truly constant output" (range==0.0)
        // from "collapsed but not literally frozen" when `valid_output_std`
        // rounds to 0.000.
        "valid_output_min": valid_output_min,
        "valid_output_max": valid_output_max,
        "valid_output_range": valid_output_range,
    });
    let json = serde_json::to_vec_pretty(&meta)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    write_atomic(path, &json)
}

/// Number of plies retained in a CSA validation grouping key.  Initial SFEN
/// alone is too coarse for ordinary CSA archives: nearly every game starts
/// from `startpos`, which would put the entire corpus on one split side.  The
/// early move prefix keeps identical opening lines together without making a
/// useful hold-out impossible.
const VALIDATION_OPENING_PLIES: usize = 12;

/// Stable, opening-aware validation key for a CSA game.  A custom initial
/// position remains part of the key; the first `VALIDATION_OPENING_PLIES`
/// legal moves then distinguish standard-start games by their opening line.
/// This is deliberately a grouping key, not a position label: later
/// transpositions can still occur and must not be interpreted as independent
/// external test evidence.
fn game_validation_key(game: &CsaGame) -> String {
    let mut key = board_to_sfen(&game.initial_board);
    for mv in game.moves.iter().take(VALIDATION_OPENING_PLIES) {
        key.push('\0');
        key.push_str(&move_to_usi(*mv));
    }
    key
}

/// Partitions CSA games by an opening-aware validation key. All games with an
/// identical initial position and early move sequence land on the same side,
/// so the validation set cannot inherit an exact opening line from training.
fn split_games_by_validation_key(
    validation_keys: &[String],
    validation_ratio: f32,
    seed: u64,
) -> (Vec<usize>, Vec<usize>) {
    let split_threshold = (validation_ratio.clamp(0.0, 1.0) * 1000.0) as u64;
    (0..validation_keys.len())
        .partition(|&i| positions::sfen_hash(&validation_keys[i], seed) % 1000 >= split_threshold)
}

fn print_usage() {
    eprintln!(
        "Usage: train (--games <dir> | --positions <jsonl> | --ranking-pairs <json>) [--output weights.bin]"
    );
    eprintln!();
    eprintln!("  --games <dir>       Directory containing .csa game files");
    eprintln!(
        "  --positions <jsonl> shogiesa JSONL; optional positions-gzip/positions-zstd features enable compressed input"
    );
    eprintln!("                     Compression is detected by magic; zstd window limit: 8 MiB");
    eprintln!(
        "  --diagnostic-manifest <json>  Validated shogiesa diagnostic manifest; observations never become teacher targets"
    );
    eprintln!(
        "  --diagnostic-manifest-sha256 <hex>  SHA-256 of --diagnostic-manifest (required together)"
    );
    eprintln!(
        "  --ranking-pairs <json>  Audited root-ranking corpus (alternative to --games/--positions)"
    );
    eprintln!("  --ranking-objective <name>  pairwise or listwise-softmax (default: pairwise)");
    eprintln!(
        "  --ranking-temperature-cp <f>  Softmax temperature in cp for listwise training (default: 400)"
    );
    eprintln!(
        "  --ranking-parent-balanced  Apply one optimizer step per parent (required by listwise-softmax)"
    );
    eprintln!(
        "  --validation-positions <jsonl>  Explicit frozen hold-out (requires --positions; excludes --validation-ratio)"
    );
    eprintln!("  --strict-positions  Reject invalid JSONL/SFEN rows instead of skipping them");
    eprintln!(
        "  --exclude-mate-labels  Positions only: omit mate-scale labels from CP regression (diagnostic, default: off)"
    );
    eprintln!(
        "  --positions-storage <memory|disk>  Accepted-position storage (default: memory); disk retains row offsets, not all boards"
    );
    eprintln!(
        "  --positions-manifest <json>  Ingest audit output (default: <output stem>.positions-manifest.json)"
    );
    eprintln!("  --positions-audit-only  Verify/read inputs and save audit without training");
    eprintln!("  --output <file>     Output weight file (default: weights.bin)");
    eprintln!("  --epochs <n>        Training epochs (default: 3)");
    eprintln!("  --sample <n>        Sample every N plies per game (default: 4)");
    eprintln!("  --best-every <n>    Save best-loss checkpoint every N games (default: 0 = off)");
    eprintln!(
        "  --min-rate <r>      Minimum rating for both players (default: 1500, 0 = no filter)"
    );
    eprintln!("  --quiet             Skip positions in check or where next move is a capture");
    eprintln!("  --min-ply <n>       Skip the first N plies per game (default: 0)");
    eprintln!("  --label-depth <n>   Search depth for teacher labels (default: 1)");
    eprintln!(
        "  --positions-sha256 <hex>  Require SHA-256 of physical --positions file (before decoding)"
    );
    eprintln!(
        "  --validation-positions-sha256 <hex>  Require SHA-256 of physical explicit hold-out file"
    );
    eprintln!(
        "  --label-time-ms <n>  Hard limit per teacher search; part of cache identity (default: unlimited)"
    );
    eprintln!(
        "  --label-nodes <n>    Deterministic node limit per teacher search; part of cache identity (default: unlimited)"
    );
    eprintln!("  --teacher-score-cap <cp>  Symmetric CP cap for teacher labels (default: 600)");
    eprintln!(
        "  --search-target-weight <f>  Search-label share in [0,1]; remainder anchors to fixed NNUE (default: 1)"
    );
    eprintln!(
        "  --teacher-eval <mode>  Teacher leaf evaluator: material or nnue (default: material)"
    );
    eprintln!("  --teacher-weights <file>  Fixed NNUE weights (required with --teacher-eval nnue)");
    eprintln!("  --teacher-nnue-output <mode>  Fixed NNUE teacher output mode (default: absolute)");
    eprintln!(
        "  --nnue-output <mode>  Network output: absolute or residual-material (default: absolute)"
    );
    eprintln!("  --export <path>     Export observations JSONL for quietset (skips training)");
    eprintln!("  --depths <list>     Comma-separated depths for export (default: 4,6,8)");
    eprintln!(
        "  --build-book <path> Build a statistical opening book from --games (skips training;"
    );
    eprintln!("                      reuses --min-rate to filter which games count)");
    eprintln!("  --book-max-ply <n>  Max ply to record into the book (default: 30)");
    eprintln!("  --book-min-count <n>  Minimum times a move must appear to be kept (default: 20)");
    eprintln!("  --scored <path>     quietset scored JSONL — train only stable samples");
    eprintln!("  --min-stability <f> Minimum stability_score to include (default: 0.85)");
    eprintln!("  --stability-weighted  Weight loss by stability_score instead of binary keep/drop");
    eprintln!(
        "  --label-threshold-cp <n>  Score threshold for adv/equal/disadv label (default: 120)"
    );
    eprintln!(
        "  --wdl-lambda <f>    Blend in typed game results from CSA or shogiesa JSONL: teacher = λ·eval + (1-λ)·wdl; unknown/missing outcomes are skipped (default: unset = eval-only)"
    );
    eprintln!("  --lr <f>                Base learning rate (default: 0.001)");
    eprintln!(
        "  --lr-schedule <name>    constant | step-half | cosine (default: step-half, today's original behavior)"
    );
    eprintln!("  --min-lr <f>            Floor applied to every schedule (default: 0.0)");
    eprintln!(
        "  --warmup-epochs <n>     Linear ramp to base_lr over the first N epochs (default: 0 = off)"
    );
    eprintln!(
        "  --lr-schedule-epochs <n> Schedule horizon the LR curve is shaped for; may exceed --epochs to reproduce the first N epochs of a longer schedule (default: --epochs)"
    );
    eprintln!(
        "  --grad-clip-norm <f>    Global gradient-norm clip threshold; scales all layers' gradients down together when exceeded (default: unset = no clipping)"
    );
    eprintln!(
        "  --ft-clip-norm <f>      FT-layer-only gradient-norm clip threshold, independent of --grad-clip-norm and the other --*-clip-norm flags (default: unset)"
    );
    eprintln!(
        "  --l2-clip-norm <f>      L2-layer-only gradient-norm clip threshold (default: unset)"
    );
    eprintln!(
        "  --out-clip-norm <f>     Output-layer-only gradient-norm clip threshold (default: unset)"
    );
    eprintln!("  --l2-bias-init <f>      L2 layer's bias value at initialization (default: 0.5)");
    eprintln!(
        "  --trace-positions <n1,n2,...>  Position-counts since epoch start to snapshot L2/FT's per-neuron state (e.g. 0,1,2,4,8,16,32,64); writes <output>.epochN.trace.json. Default: unset (off)"
    );
    eprintln!(
        "  --shuffle-seed <n>      Reshuffle each epoch's training order, seeded (default: unset -- original file order, unchanged)"
    );
    eprintln!(
        "  --cp-wdl-grad-trace     Decompose the blended gradient into CP-only/WDL-only per position (CSA path + --wdl-lambda only; adds two diagnostic backward passes per position, real compute cost, default: off)"
    );
    eprintln!(
        "  --wdl-target-scale <f>  Native range of wdl_target, via (wdl - 0.5) * scale (default: 1200.0, giving +/-600)"
    );
    eprintln!(
        "  --sample-grad-trace <n>  Record a per-position gradient-correlation trace (game_id/outcome/residuals/L2 grad cosine similarity/gate state) for the first n positions each epoch; writes <output>.epochN.sample_grad.jsonl. Never reorders training. Default: 0 (off)"
    );
    eprintln!(
        "  --trace-weights         At each --trace-positions marker, also dump a full weights checkpoint (<output>.epochN.posM.bin) for offline Δz decomposition. Requires --trace-positions. Default: off"
    );
    eprintln!(
        "  --diagnostic-freeze-layer <ft|l2|out>  Causal freeze probe: skip the named layer's own Adam update while --diagnostic-freeze-from-position <= l2_sample_count <= --diagnostic-freeze-until-position this epoch. Gradient still flows through it to the other layers (not stop-gradient). Diagnostic only. Default: unset (off)"
    );
    eprintln!(
        "  --diagnostic-freeze-from-position <n>  Position count (since epoch start) the freeze above starts being active at; no-op without --diagnostic-freeze-layer. Default: 0 (freeze from the first position)"
    );
    eprintln!(
        "  --diagnostic-freeze-until-position <n>  Position count (since epoch start) the freeze above stays active until; no-op without --diagnostic-freeze-layer. Default: 0"
    );
    eprintln!(
        "  --diagnostic-ft-active-block <n>  FT-only: within the freeze window above, cycle <n> positions of normal FT updates then --diagnostic-ft-frozen-block positions frozen, repeating. No-op unless --diagnostic-freeze-layer ft and both block flags are set (nonzero). Default: 0 (off, plain single-window freeze)"
    );
    eprintln!(
        "  --diagnostic-ft-frozen-block <n>  Paired with --diagnostic-ft-active-block, see above. Default: 0 (off)"
    );
    eprintln!(
        "  --diagnostic-ft-frozen-first  Paired with --diagnostic-ft-active-block/--diagnostic-ft-frozen-block: start each cycle frozen instead of active (for equal block lengths, produces the exact complement pattern of the default). No-op unless periodic mode is on. Default: off (cycle starts active)"
    );
    eprintln!(
        "  --diagnostic-ft-reactivate-from-position <n>  Carves out one additional active sub-window inside an otherwise-frozen --diagnostic-freeze-layer ft span, for single-block necessity/sufficiency screens (freeze the whole window, reactivate exactly one block). Independent of --diagnostic-ft-active-block cycling. Default: 0"
    );
    eprintln!(
        "  --diagnostic-ft-reactivate-until-position <n>  Paired with --diagnostic-ft-reactivate-from-position, see above. Default: 0 (off, no reactivation window)"
    );
    eprintln!(
        "  --diagnostic-ft-reactivate2-from-position <n>  Second, independent reactivation window (for reactivating two disjoint blocks at once, e.g. a block-interaction screen). Same semantics as --diagnostic-ft-reactivate-from-position. Default: 0"
    );
    eprintln!(
        "  --diagnostic-ft-reactivate2-until-position <n>  Paired with --diagnostic-ft-reactivate2-from-position, see above. Default: 0 (off)"
    );
    eprintln!(
        "  --diagnostic-replay-component <cp|wdl>  CSA path only: within --diagnostic-replay-from-position/--diagnostic-replay-until-position, replace the normal blended (teacher,weight) with just this component's contribution, still scaled by its own wdl_lambda coefficient (not renormalized). Mathematically exact counterfactual replay, diagnostic only. Default: unset (off)"
    );
    eprintln!(
        "  --diagnostic-replay-from-position <n>  Paired with --diagnostic-replay-component, see above. Default: 0"
    );
    eprintln!(
        "  --diagnostic-replay-until-position <n>  Paired with --diagnostic-replay-component, see above. Default: 0 (off, no window)"
    );
    eprintln!(
        "  --diagnostic-shadow-trace-probe-set <path>  CSA path only: file of one SFEN board per line. Within --diagnostic-shadow-trace-from-position/-until-position, branches CP-only/WDL-only/Blended one-step counterfactual FT+L2 updates from each live position's own pre-update state, evaluates every branch on this probe set, then discards -- never perturbs real training. Requires --wdl-lambda. Default: unset (off)"
    );
    eprintln!(
        "  --diagnostic-shadow-trace-from-position <n>  Paired with --diagnostic-shadow-trace-probe-set, see above. Default: 0"
    );
    eprintln!(
        "  --diagnostic-shadow-trace-until-position <n>  Paired with --diagnostic-shadow-trace-probe-set, see above. Default: 0 (off, no window)"
    );
    eprintln!(
        "  --diagnostic-conflict-mask <ft|ft-l2>  CSA path only: stop the named layer(s)' update at positions where (score-eval_teacher)*(score-wdl_target) < 0 (prediction sits between the two teachers). Not PCGrad/projection -- per-position CP/WDL gradients are always exact scalar multiples, so projection degenerates to this same masking. Default: unset (off)"
    );
    eprintln!(
        "  --diagnostic-rate-matched-mask-count <n>  Rate-matched control: mask FT at exactly this many positions per epoch, chosen independent of teacher conflict (seeded, unbiased selection). Normally set from a prior --diagnostic-conflict-mask run's own masked_position_count. Default: 0 (off)"
    );
    eprintln!(
        "  --diagnostic-rate-matched-mask-total <n>  Paired with --diagnostic-rate-matched-mask-count: total eligible (wdl_target-having) positions per epoch, from the same prior run's eligible_position_count. Default: 0"
    );
    eprintln!(
        "  --diagnostic-rate-matched-mask-seed <n>  Paired with --diagnostic-rate-matched-mask-count: seed for the position-selection RNG. Default: 0"
    );
    eprintln!(
        "  --eval-only <ckpt.bin>  CSA path only: load a checkpoint, run one validation pass with cp_mse/wdl_loss, print, exit (no training)"
    );
    eprintln!(
        "  --init-weights <ckpt.bin>  Start a fresh run from inference weights with zeroed Adam state; incompatible with --resume-*"
    );
    eprintln!(
        "  --phase-weights <spec>  Phase multipliers: opening=0.5,middlegame=1.0,endgame=1.2"
    );
    eprintln!("  --side-balance          Equalise black/white sample weights");
    eprintln!("  --source-cap <n>        Max samples per source file (0 = unlimited)");
    eprintln!(
        "  --validation-ratio <f>  Hold-out fraction for valid_loss, both --games and --positions (default: 0.0 = off)"
    );
    eprintln!(
        "  --seed <n>              Sets both --init-seed and --split-seed at once (default: 42)"
    );
    eprintln!(
        "  --init-seed <n>         Weight-init seed only, overrides --seed (default: --seed's value)"
    );
    eprintln!(
        "  --split-seed <n>        Validation-split/source_cap seed only, overrides --seed (default: --seed's value)"
    );
    eprintln!("  --checkpoint-dir <dir>  Directory for epoch checkpoints");
    eprintln!(
        "  --resume-adam <path>   Resume raw weights and Adam state from a training checkpoint"
    );
    eprintln!(
        "  --resume-checkpoint <path>  Resume epoch, data cursor, recipe, weights, and Adam state"
    );
    eprintln!(
        "  --resume-checkpoint-every-games <n>  Save resumable CSA state every n games (0 = epoch end only)"
    );
    eprintln!(
        "  --stop-after-resume-checkpoint  Exit successfully immediately after the first atomic mid-epoch save"
    );
    eprintln!("  --teacher-cache <path>  JSONL cache of teacher scores (sfen → score_cp)");
    eprintln!("  --reuse-teacher-cache   Load teacher cache; skip search on cache hits");
    eprintln!(
        "  --cache-only            Keep only cached positions; fail-safe for bounded runs (requires --reuse-teacher-cache)"
    );
    eprintln!();
    eprintln!("Data: download floodgate archives from http://wdoor.c.u-tokyo.ac.jp/shogi/");
}

// ---- CSA file discovery ----

fn collect_csa_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_csa_recursive(dir, &mut files);
    files.sort();
    files
}

fn collect_csa_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_csa_recursive(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("csa") {
                out.push(path);
            }
        }
    }
}

struct LoadedPositionInputs {
    train: PositionDataset,
    validation: Option<PositionDataset>,
    train_sha256: String,
    validation_sha256: Option<String>,
}

fn position_result<T>(result: Result<T, String>) -> T {
    result.unwrap_or_else(|error| {
        eprintln!("error: {error}");
        std::process::exit(1);
    })
}

fn resolved_artifact_path(path: &Path) -> Result<PathBuf, String> {
    if let Ok(resolved) = path.canonicalize() {
        return Ok(resolved);
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join(path)
    };
    // Resolve every existing prefix before processing `..`: a symlink's
    // physical parent may differ from its lexical parent. Missing suffixes
    // still need normalization because create_dir_all can make a path such
    // as `new/../input.jsonl` writable after this read-only alias check.
    let mut resolved = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                resolved.pop();
            }
            std::path::Component::Normal(name) => {
                resolved.push(name);
                match resolved.canonicalize() {
                    Ok(existing) => resolved = existing,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        if fs::symlink_metadata(&resolved)
                            .is_ok_and(|metadata| metadata.file_type().is_symlink())
                        {
                            return Err(format!(
                                "cannot resolve dangling artifact symlink {resolved:?}"
                            ));
                        }
                    }
                    Err(error) => {
                        return Err(format!(
                            "cannot resolve artifact path {resolved:?}: {error}"
                        ));
                    }
                }
            }
            prefix_or_root => resolved.push(prefix_or_root.as_os_str()),
        }
    }
    Ok(resolved)
}

fn paths_alias(left: &Path, right: &Path) -> Result<bool, String> {
    if resolved_artifact_path(left)? == resolved_artifact_path(right)? {
        return Ok(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (fs::metadata(left), fs::metadata(right))
            && a.dev() == b.dev()
            && a.ino() == b.ino()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn positions_manifest_path(args: &Args) -> PathBuf {
    args.positions_manifest
        .clone()
        .unwrap_or_else(|| args.output.with_extension("positions-manifest.json"))
}

fn validate_positions_manifest_path(args: &Args, destination: &Path) -> Result<(), String> {
    let paths = [
        args.positions_path.as_deref(),
        args.validation_positions_path.as_deref(),
        args.diagnostic_manifest.as_deref(),
        args.teacher_weights.as_deref(),
        args.init_weights.as_deref(),
        args.scored_path.as_deref(),
        args.teacher_cache_path.as_deref(),
        args.resume_checkpoint.as_deref(),
        args.resume_adam.as_deref(),
        args.diagnostic_shadow_trace_probe_set.as_deref(),
        args.export.as_deref(),
        args.build_book.as_deref(),
        Some(args.output.as_path()),
    ];
    validate_positions_manifest_destination(
        destination,
        &paths,
        &args.output,
        &[
            args.teacher_weights.as_deref(),
            args.init_weights.as_deref(),
        ],
        args.checkpoint_dir.as_deref(),
        args.epochs,
    )
}

fn validate_positions_manifest_destination(
    destination: &Path,
    inputs_and_outputs: &[Option<&Path>],
    output: &Path,
    source_weights: &[Option<&Path>],
    checkpoint_dir: Option<&Path>,
    epochs: usize,
) -> Result<(), String> {
    let best_output = output.with_extension("best.bin");
    let mut companions = vec![
        output.with_extension("resume.json"),
        output.with_extension("meta.json"),
        best_output.with_extension("meta.json"),
        best_output,
    ];
    // Audit-only bypasses evaluator initialization, but must still preserve
    // the mode/hash sidecars required to use those input weights later.
    companions.extend(
        source_weights
            .iter()
            .flatten()
            .map(|weights| weights.with_extension("meta.json")),
    );
    for source in inputs_and_outputs
        .iter()
        .flatten()
        .copied()
        .chain(companions.iter().map(PathBuf::as_path))
    {
        if paths_alias(destination, source)? {
            return Err(format!(
                "positions manifest {destination:?} aliases an input or another output {source:?}"
            ));
        }
    }
    let checkpoint_dir =
        checkpoint_dir.unwrap_or_else(|| output.parent().unwrap_or(Path::new(".")));
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("weights");
    let resolved_destination = resolved_artifact_path(destination)?;
    if let Some(name) = resolved_destination.file_name().and_then(|n| n.to_str())
        && let Some(tail) = name.strip_prefix(&format!("{stem}.epoch"))
    {
        let epoch = tail.split('.').next().and_then(|n| n.parse::<usize>().ok());
        if epoch.is_some_and(|e| e > 0 && e <= epochs)
            && paths_alias(destination, &checkpoint_dir.join(name))?
        {
            return Err("positions manifest aliases an epoch artifact".to_string());
        }
    }
    Ok(())
}

fn load_position_inputs(args: &Args) -> Result<LoadedPositionInputs, String> {
    let train_path = args
        .positions_path
        .as_deref()
        .ok_or("--positions is required")?;
    let manifest_path = positions_manifest_path(args);
    validate_positions_manifest_path(args, &manifest_path)?;
    let started = Instant::now();
    let (train, train_report) =
        PositionDataset::load(train_path, args.strict_positions, args.positions_storage)?;
    verify_expected_sha256(
        "positions",
        args.positions_sha256.as_deref(),
        &train_report.sha256,
    )?;
    let (validation, validation_report) = if let Some(path) = &args.validation_positions_path {
        let (dataset, report) =
            PositionDataset::load(path, args.strict_positions, args.positions_storage)?;
        verify_expected_sha256(
            "validation positions",
            args.validation_positions_sha256.as_deref(),
            &report.sha256,
        )?;
        (Some(dataset), Some(report))
    } else {
        (None, None)
    };
    let elapsed = started.elapsed().as_secs_f64();
    let document = serde_json::json!({
        "schema": "sekirei.positions-ingest.v1",
        "complete": true,
        "storage": args.positions_storage.as_str(),
        "strict": args.strict_positions,
        "ingest_seconds": elapsed,
        "train": { "path": train_path, "report": &train_report },
        "validation": validation_report.as_ref().map(|report| serde_json::json!({
            "path": args.validation_positions_path, "report": report,
        })),
        "counts_scope": "before source cap, split, teacher-cache selection and training filters",
        "offset_unit": "zero-based byte offset in decoded JSONL stream",
        "input_hash_scope": "physical file bytes before decompression",
        "decoded_hash_scope": "exact decoded JSONL bytes including original line endings",
        "row_hash_scope": "exact decoded row bytes including original line ending",
        "memory_scope": "disk mode retains row offsets; shuffle indices and teacher caches remain proportional to dataset size",
    });
    // Only publish after both inputs reach EOF, callback writes succeed, and
    // requested content hashes match. A failed read cannot publish a complete report.
    if let Some(parent) = manifest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create audit directory {parent:?}: {e}"))?;
    }
    let bytes = serde_json::to_vec_pretty(&document).map_err(|e| e.to_string())?;
    write_atomic(&manifest_path, &bytes)
        .map_err(|e| format!("cannot save positions manifest {manifest_path:?}: {e}"))?;
    eprintln!(
        "positions: accepted={} skipped={} bytes={} storage={} ingest={elapsed:.3}s manifest={manifest_path:?}",
        train_report.accepted,
        train_report.skipped,
        train_report.input_bytes,
        args.positions_storage.as_str()
    );
    Ok(LoadedPositionInputs {
        train,
        validation,
        train_sha256: train_report.sha256,
        validation_sha256: validation_report.map(|report| report.sha256),
    })
}

// ---- Main ----

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            std::process::exit(1);
        }
    };

    if args.positions_audit_only {
        if let Err(error) = load_position_inputs(&args) {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
        return;
    }

    let teacher_identity = match configure_teacher(&args) {
        Ok(identity) => identity,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    };
    eprintln!("Teacher evaluator: {teacher_identity}");
    let initial_weights = match load_initial_weights(&args) {
        Ok(weights) => weights,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    };
    if let Some((_, identity)) = &initial_weights {
        eprintln!("Initial weights: {identity} (fresh Adam state)");
    }

    let git_commit = git_commit_hash();

    // ---- explicit root-ranking mode ----
    // This is intentionally isolated from scalar CSA/positions training.
    if let Some(pair_path) = &args.ranking_pairs_path {
        let mut pairs = match load_ranking_pairs(pair_path) {
            Ok(pairs) => pairs,
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        };
        let input_pair_count = pairs.len();
        if args.ranking_max_pairs > 0 {
            pairs.truncate(args.ranking_max_pairs);
        }
        let parent_groups: BTreeMap<String, Vec<_>> = if args.ranking_parent_balanced {
            let mut groups: BTreeMap<String, Vec<_>> = BTreeMap::new();
            for (parent_id, board, higher, lower, teacher_gap, label_kind) in &pairs {
                groups.entry(parent_id.clone()).or_default().push((
                    board.clone(),
                    *higher,
                    *lower,
                    *teacher_gap,
                    *label_kind,
                ));
            }
            groups
        } else {
            BTreeMap::new()
        };
        if args.ranking_objective == RankingObjective::ListwiseSoftmax
            && pairs
                .iter()
                .any(|(_, _, _, _, _, label_kind)| *label_kind != RankingLabelKind::Centipawn)
        {
            eprintln!(
                "error: listwise-softmax does not accept mate ordinal labels; use pairwise or a cp-only corpus"
            );
            std::process::exit(1);
        }
        let (initial, initial_identity) = initial_weights
            .as_ref()
            .expect("--ranking-pairs requires --init-weights during parse");
        let mut trainer = Trainer::new(args.init_seed, args.l2_bias_init);
        trainer.weights = initial.clone();
        trainer.lr = args.lr;
        let initial_params = trainer.weights.snapshot_params();
        let ranking_output_mode = match args.nnue_output {
            NnueOutput::Absolute => NnueOutputMode::Absolute,
            NnueOutput::ResidualMaterial => NnueOutputMode::ResidualMaterial,
        };
        eprintln!(
            "Ranking mode: objective={}, pair_weighting={}, temperature_cp={:.3}, {}/{} strict diagnostic pairs, {} epoch(s), batch={}, parent_balanced={}, parents={}, lr={:.6}",
            args.ranking_objective.as_str(),
            args.ranking_pair_weighting.as_str(),
            args.ranking_temperature_cp,
            pairs.len(),
            input_pair_count,
            args.ranking_epochs,
            args.ranking_batch_pairs,
            args.ranking_parent_balanced,
            parent_groups.len(),
            args.lr
        );
        let mut final_loss = 0.0f64;
        for epoch in 1..=args.ranking_epochs {
            let mut sum = 0.0f64;
            let observations = match args.ranking_objective {
                RankingObjective::ListwiseSoftmax => {
                    for batch in parent_groups.values() {
                        let (parent, choices) = match listwise_choices(batch) {
                            Ok(value) => value,
                            Err(error) => {
                                eprintln!("error: invalid listwise parent: {error}");
                                std::process::exit(1);
                            }
                        };
                        sum += trainer.train_listwise_parent(
                            &parent,
                            &choices,
                            ranking_output_mode,
                            args.ranking_temperature_cp,
                        ) as f64;
                    }
                    parent_groups.len()
                }
                RankingObjective::Pairwise if args.ranking_parent_balanced => {
                    for batch in parent_groups.values() {
                        if args.ranking_pair_weighting == RankingPairWeighting::Uniform {
                            let pair_batch: Vec<_> = batch
                                .iter()
                                .map(|(board, higher, lower, _, _)| {
                                    (board.clone(), *higher, *lower)
                                })
                                .collect();
                            sum += trainer.train_ranking_batch(&pair_batch, ranking_output_mode)
                                as f64
                                * pair_batch.len() as f64;
                        } else {
                            let pair_batch: Vec<_> = batch
                                .iter()
                                .map(|(board, higher, lower, margin, label_kind)| {
                                    (
                                        board.clone(),
                                        *higher,
                                        *lower,
                                        args.ranking_pair_weighting.weight(*margin, *label_kind),
                                    )
                                })
                                .collect();
                            sum += trainer
                                .train_ranking_batch_weighted(&pair_batch, ranking_output_mode)
                                as f64
                                * pair_batch.len() as f64;
                        }
                    }
                    pairs.len()
                }
                RankingObjective::Pairwise => {
                    for chunk in pairs.chunks(args.ranking_batch_pairs) {
                        if args.ranking_pair_weighting == RankingPairWeighting::Uniform {
                            let batch: Vec<_> = chunk
                                .iter()
                                .map(|(_, board, higher, lower, _, _)| {
                                    (board.clone(), *higher, *lower)
                                })
                                .collect();
                            sum += trainer.train_ranking_batch(&batch, ranking_output_mode) as f64
                                * batch.len() as f64;
                        } else {
                            let batch: Vec<_> = chunk
                                .iter()
                                .map(|(_, board, higher, lower, margin, label_kind)| {
                                    (
                                        board.clone(),
                                        *higher,
                                        *lower,
                                        args.ranking_pair_weighting.weight(*margin, *label_kind),
                                    )
                                })
                                .collect();
                            sum += trainer.train_ranking_batch_weighted(&batch, ranking_output_mode)
                                as f64
                                * batch.len() as f64;
                        }
                    }
                    pairs.len()
                }
            };
            final_loss = sum / observations as f64;
            eprintln!(
                "  ranking epoch {epoch}/{}: mean_{}_loss={final_loss:.6}",
                args.ranking_epochs,
                args.ranking_objective.as_str(),
            );
        }
        let final_params = trainer.weights.snapshot_params();
        let mut parameter_update_sq = 0.0f64;
        let mut parameter_update_max_abs = 0.0f32;
        let mut parameters_changed = 0usize;
        for (before, after) in initial_params.iter().zip(&final_params) {
            let delta = after - before;
            parameter_update_sq += f64::from(delta) * f64::from(delta);
            parameter_update_max_abs = parameter_update_max_abs.max(delta.abs());
            parameters_changed += usize::from(delta != 0.0);
        }
        let weights = trainer.weights.to_nnue_weights();
        if let Err(error) = save_weights(&weights, &args.output) {
            eprintln!(
                "error: cannot save ranking checkpoint {:?}: {error}",
                args.output
            );
            std::process::exit(1);
        }
        if let Err(error) = save_output_mode_sidecar(&args.output, args.nnue_output) {
            eprintln!("error: cannot save output metadata: {error}");
            std::process::exit(1);
        }
        let metadata = serde_json::json!({
            "schema": "sekirei.ranking-training-run.v1",
            "diagnostic_only": true,
            "strength_claim": "not_permitted",
            "training_mode": "audited-root-ranking",
            "ranking_objective": args.ranking_objective.as_str(),
            "ranking_pair_weighting": args.ranking_pair_weighting.as_str(),
            "ranking_temperature_cp": args.ranking_temperature_cp,
            "pairs_path": pair_path,
            "input_pairs": input_pair_count,
            "pairs": pairs.len(),
            "ranking_max_pairs": args.ranking_max_pairs,
            "ranking_batch_pairs": args.ranking_batch_pairs,
            "ranking_parent_balanced": args.ranking_parent_balanced,
            "parent_groups": parent_groups.len(),
            "epochs": args.ranking_epochs,
            "learning_rate": args.lr,
            "mean_ranking_loss_final": final_loss,
            "mean_pairwise_loss_final": if args.ranking_objective == RankingObjective::Pairwise { Some(final_loss) } else { None },
            "mean_listwise_cross_entropy_final": if args.ranking_objective == RankingObjective::ListwiseSoftmax { Some(final_loss) } else { None },
            "parameter_update_l2": parameter_update_sq.sqrt(),
            "parameter_update_max_abs": parameter_update_max_abs,
            "parameters_changed": parameters_changed,
            "parameter_count": final_params.len(),
            "initial_weights": initial_identity,
            "output": args.output,
            "nnue_output": args.nnue_output.as_str(),
            "git_commit": git_commit,
        });
        let metadata_path = args.output.with_extension("ranking.json");
        if let Err(error) = write_atomic(
            &metadata_path,
            &serde_json::to_vec_pretty(&metadata).expect("ranking metadata serializes"),
        ) {
            eprintln!("error: cannot save ranking metadata {metadata_path:?}: {error}");
            std::process::exit(1);
        }
        eprintln!(
            "ranking checkpoint → {:?}; metadata → {:?} (diagnostic only; no strength claim)",
            args.output, metadata_path
        );
        return;
    }

    // ---- positions mode (shogiesa JSONL) ----
    if let Some(pos_path) = &args.positions_path {
        eprintln!("Positions mode: loading {:?}", pos_path);
        let mut dataset_paths = vec![pos_path.clone()];
        if let Some(path) = &args.validation_positions_path {
            dataset_paths.push(path.clone());
        }
        let ds_hash = dataset_hash(&dataset_paths);
        let loaded = position_result(load_position_inputs(&args));
        let train_sha256 = loaded.train_sha256;
        let validation_sha256 = loaded.validation_sha256;
        let raw_samples = loaded.train;
        if raw_samples.is_empty() {
            eprintln!("No valid positions loaded");
            std::process::exit(1);
        }
        let n_before = raw_samples.len();
        let all_samples = position_result(raw_samples.source_cap(args.source_cap, args.split_seed));
        eprintln!(
            "{} positions loaded, {} after source_cap={}",
            n_before,
            all_samples.len(),
            args.source_cap
        );
        // Keep the frozen explicit hold-out and the legacy SFEN hash split
        // exactly as before. Storage changes must not redefine the split.
        let (mut train_samples, mut valid_samples) = if let Some(validation) = loaded.validation {
            if validation.is_empty() {
                eprintln!("No valid explicit validation positions loaded");
                std::process::exit(1);
            }
            (all_samples, validation)
        } else {
            let split_threshold = (args.validation_ratio.clamp(0.0, 1.0) * 1000.0) as u64;
            position_result(all_samples.partition(|sample| {
                let sfen = board_to_sfen(&sample.board);
                positions::sfen_hash(&sfen, args.split_seed) % 1000 >= split_threshold
            }))
        };
        let dataset_content_identity = format!(
            "train={train_sha256};validation={}",
            validation_sha256.as_deref().unwrap_or("derived-split")
        );
        let train_stats = position_result(train_samples.stats());
        let valid_stats = position_result(valid_samples.stats());
        let mut split_h = valid_stats.split_hash;
        eprintln!(
            "  train={} valid={} (validation_ratio={:.2}, explicit_validation={}, split_seed={})",
            train_samples.len(),
            valid_samples.len(),
            args.validation_ratio,
            args.validation_positions_path.is_some(),
            args.split_seed
        );
        if args.wdl_lambda.is_some() {
            let train_known = train_stats.known_result;
            let valid_known = valid_stats.known_result;
            eprintln!(
                "  positions WDL: train_known={train_known} train_unknown={} valid_known={valid_known} valid_unknown={}",
                train_samples.len() - train_known,
                valid_samples.len() - valid_known,
            );
            if train_known == 0 {
                eprintln!(
                    "error: --wdl-lambda requires at least one training position with a known shogiesa game_result"
                );
                std::process::exit(1);
            }
        }

        let scored: HashMap<String, f32> = match &args.scored_path {
            Some(p) => load_scored(p, args.min_stability),
            None => HashMap::new(),
        };

        let side_weights = if args.side_balance {
            train_stats.side_weights()
        } else {
            HashMap::new()
        };
        if args.side_balance {
            eprintln!(
                "  side_balance: black={:.3} white={:.3}",
                side_weights.get("black").copied().unwrap_or(1.0),
                side_weights.get("white").copied().unwrap_or(1.0)
            );
        }

        let checkpoint_dir = args
            .checkpoint_dir
            .clone()
            .unwrap_or_else(|| args.output.parent().unwrap_or(Path::new(".")).to_path_buf());
        if let Err(e) = fs::create_dir_all(&checkpoint_dir) {
            eprintln!(
                "error: cannot create checkpoint directory {:?}: {e}",
                checkpoint_dir
            );
            std::process::exit(1);
        }
        let output_stem = args
            .output
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("weights")
            .to_string();

        // Load teacher cache if requested
        let mut combined_cache: HashMap<String, i32> = if args.reuse_teacher_cache {
            match &args.teacher_cache_path {
                Some(p) => teacher_cache::load(p, args.label_depth, &teacher_identity),
                None => {
                    eprintln!("error: --reuse-teacher-cache requires --teacher-cache <path>");
                    std::process::exit(1);
                }
            }
        } else {
            HashMap::new()
        };

        if args.cache_only {
            let train_total = train_samples.len();
            let valid_total = valid_samples.len();
            position_result(
                train_samples
                    .retain(|sample| combined_cache.contains_key(&board_to_sfen(&sample.board))),
            );
            position_result(
                valid_samples
                    .retain(|sample| combined_cache.contains_key(&board_to_sfen(&sample.board))),
            );
            eprintln!(
                "  cache-only: kept train {}/{} valid {}/{} positions",
                train_samples.len(),
                train_total,
                valid_samples.len(),
                valid_total
            );
            split_h = position_result(valid_samples.stats()).split_hash;
            if train_samples.is_empty() && valid_samples.is_empty() {
                eprintln!("error: --cache-only found no matching teacher labels");
                std::process::exit(1);
            }
        }

        let resume_fingerprint = resume_config_fingerprint(
            &args,
            &dataset_content_identity,
            split_h,
            &teacher_identity,
            initial_weights
                .as_ref()
                .map(|(_, identity)| identity.as_str()),
        );
        let mut resume_epoch_completed = 0u64;
        let mut resume_cursor = 0usize;
        let mut resume_teacher_cache = HashMap::new();
        let mut trainer = Trainer::new(args.init_seed, args.l2_bias_init);
        trainer.set_residual_material_target(args.nnue_output == NnueOutput::ResidualMaterial);
        trainer.teacher_time_limit = args.label_time_ms.map(Duration::from_millis);
        trainer.teacher_node_limit = args.label_nodes;
        trainer.teacher_score_cap = args.teacher_score_cap;
        trainer.exclude_mate_labels = args.exclude_mate_labels;
        trainer.search_target_weight = args.search_target_weight;
        if args.resume_adam.is_some() && args.resume_checkpoint.is_some() {
            eprintln!("error: --resume-adam and --resume-checkpoint are mutually exclusive");
            std::process::exit(1);
        }
        if let Some(path) = &args.resume_checkpoint {
            let state = match trainer::TrainWeights::load_resume_checkpoint(path) {
                Ok(state) => state,
                Err(error) => {
                    eprintln!(
                        "error: failed to load resume checkpoint {:?}: {error}",
                        path
                    );
                    std::process::exit(1);
                }
            };
            if state.config_fingerprint != resume_fingerprint {
                eprintln!(
                    "error: resume checkpoint recipe fingerprint mismatch (checkpoint={}, current={})",
                    state.config_fingerprint, resume_fingerprint
                );
                std::process::exit(1);
            }
            resume_epoch_completed = state.epoch_completed;
            resume_cursor = match usize::try_from(state.next_game_index) {
                Ok(index) => index,
                Err(_) => {
                    eprintln!(
                        "error: resume checkpoint next_data_index {} does not fit this platform",
                        state.next_game_index
                    );
                    std::process::exit(1);
                }
            };
            resume_teacher_cache = state.teacher_cache;
            trainer.weights = state.weights;
            eprintln!(
                "  resumed complete state from {:?} (epoch={}, next_data_index={})",
                path, resume_epoch_completed, resume_cursor
            );
        } else if let Some(path) = &args.resume_adam {
            trainer.weights = match trainer::TrainWeights::load_adam_checkpoint(path) {
                Ok(weights) => weights,
                Err(error) => {
                    eprintln!("error: failed to load Adam checkpoint {:?}: {error}", path);
                    std::process::exit(1);
                }
            };
            eprintln!("  resumed Adam state from {:?}", path);
        } else if let Some((weights, _)) = &initial_weights {
            trainer.weights = weights.clone();
            eprintln!("  initialized fresh optimizer from --init-weights");
        }
        combined_cache.extend(resume_teacher_cache);
        trainer.grad_clip_norm = args.grad_clip_norm;
        trainer.ft_clip_norm = args.ft_clip_norm;
        trainer.l2_clip_norm = args.l2_clip_norm;
        trainer.out_clip_norm = args.out_clip_norm;
        trainer.trace_positions = args.trace_positions.iter().copied().collect();
        trainer.cp_wdl_grad_trace = args.cp_wdl_grad_trace;
        trainer.sample_grad_trace_limit = args.sample_grad_trace;
        trainer.weight_snapshot_trace = args.trace_weights;
        trainer.diagnostic_freeze_layer = args.diagnostic_freeze_layer;
        trainer.diagnostic_freeze_from_position = args.diagnostic_freeze_from_position;
        trainer.diagnostic_freeze_until_position = args.diagnostic_freeze_until_position;
        trainer.diagnostic_ft_active_block = args.diagnostic_ft_active_block;
        trainer.diagnostic_ft_frozen_block = args.diagnostic_ft_frozen_block;
        trainer.diagnostic_ft_frozen_first = args.diagnostic_ft_frozen_first;
        trainer.diagnostic_ft_reactivate_from_position =
            args.diagnostic_ft_reactivate_from_position;
        trainer.diagnostic_ft_reactivate_until_position =
            args.diagnostic_ft_reactivate_until_position;
        trainer.diagnostic_ft_reactivate2_from_position =
            args.diagnostic_ft_reactivate2_from_position;
        trainer.diagnostic_ft_reactivate2_until_position =
            args.diagnostic_ft_reactivate2_until_position;
        trainer.diagnostic_replay_component = args.diagnostic_replay_component;
        trainer.diagnostic_replay_from_position = args.diagnostic_replay_from_position;
        trainer.diagnostic_replay_until_position = args.diagnostic_replay_until_position;
        trainer.diagnostic_shadow_trace_from_position = args.diagnostic_shadow_trace_from_position;
        trainer.diagnostic_shadow_trace_until_position =
            args.diagnostic_shadow_trace_until_position;
        trainer.diagnostic_shadow_trace_wdl_lambda = args.wdl_lambda.unwrap_or(0.0);
        if let Some(probe_path) = &args.diagnostic_shadow_trace_probe_set {
            match load_shadow_trace_probe_boards(probe_path) {
                Ok(boards) => trainer.diagnostic_shadow_trace_probe_boards = boards,
                Err(e) => eprintln!("  shadow-trace probe set load failed: {e}"),
            }
        }
        trainer.diagnostic_conflict_mask = args.diagnostic_conflict_mask;
        trainer.diagnostic_rate_matched_mask_count = args.diagnostic_rate_matched_mask_count;
        trainer.diagnostic_rate_matched_mask_total = args.diagnostic_rate_matched_mask_total;
        trainer.diagnostic_rate_matched_mask_seed = args.diagnostic_rate_matched_mask_seed;
        let mut prev_snapshot: Option<Vec<f32>> = None;
        let mut best_valid_loss = f64::MAX;
        let mut best_valid_checkpoint: Option<PathBuf> = None;

        let first_epoch = match usize::try_from(resume_epoch_completed.saturating_add(1)) {
            Ok(epoch) => epoch,
            Err(_) => {
                eprintln!(
                    "error: resume checkpoint epoch {} does not fit this platform",
                    resume_epoch_completed
                );
                std::process::exit(1);
            }
        };
        if first_epoch > args.epochs && resume_epoch_completed > 0 {
            eprintln!(
                "error: resume checkpoint already completed {} epochs; --epochs is {}",
                resume_epoch_completed, args.epochs
            );
            std::process::exit(1);
        }
        for epoch in first_epoch..=args.epochs {
            trainer.lr = trainer::compute_lr(
                args.lr_schedule,
                args.lr,
                args.min_lr,
                epoch as u32,
                args.lr_schedule_epochs,
                args.warmup_epochs,
            );
            trainer.reset_epoch_stats();
            eprintln!("Epoch {epoch}/{} — lr = {:.6}", args.epochs, trainer.lr);

            // Preserve the existing Fisher-Yates permutation exactly. Only
            // indices are shuffled; full PositionSample clones are no longer retained.
            let order = args
                .shuffle_seed
                .map(|seed| trainer::shuffled_order(train_samples.len(), seed ^ epoch as u64));
            let epoch_resume_offset = if epoch == first_epoch {
                resume_cursor
            } else {
                0
            };
            if epoch_resume_offset > train_samples.len() {
                eprintln!(
                    "error: resume data cursor {} exceeds position cursor {}",
                    epoch_resume_offset,
                    train_samples.len()
                );
                std::process::exit(1);
            }
            let mut epoch_samples = position_result(train_samples.epoch_iter(order.as_deref()));
            // Propagate snapshot read failures even before the resume cursor;
            // Iterator::skip would discard these Result values.
            for _ in 0..epoch_resume_offset {
                position_result(epoch_samples.next().unwrap_or_else(|| {
                    Err("positions snapshot ended before resume cursor".to_string())
                }));
            }
            let epoch_sample_count = train_samples.len() - epoch_resume_offset;
            resume_cursor = 0;

            let mut new_entries: Vec<(String, i32)> = Vec::new();
            if args.resume_checkpoint_every_games > 0 {
                let chunk_size = args.resume_checkpoint_every_games;
                for chunk_index in 0..epoch_sample_count.div_ceil(chunk_size) {
                    let mut chunk_entries = Vec::new();
                    position_result(trainer.train_position_iter(
                        epoch_samples.by_ref().take(chunk_size),
                        args.label_depth,
                        &scored,
                        args.stability_weighted,
                        &args.phase_weights,
                        &side_weights,
                        &combined_cache,
                        &mut chunk_entries,
                        args.wdl_lambda,
                        args.wdl_target_scale,
                    ));
                    for (sfen, cp) in &chunk_entries {
                        combined_cache.entry(sfen.clone()).or_insert(*cp);
                    }
                    new_entries.extend(chunk_entries);
                    let resume_path = args.output.with_extension("resume.json");
                    let cursor = ((chunk_index + 1) * chunk_size).min(epoch_sample_count);
                    if let Err(error) = trainer.weights.save_resume_checkpoint_with_cache(
                        &resume_path,
                        epoch.saturating_sub(1) as u64,
                        (epoch_resume_offset + cursor) as u64,
                        &resume_fingerprint,
                        &combined_cache,
                    ) {
                        eprintln!("  mid-epoch resume checkpoint save failed: {error}");
                    } else {
                        eprintln!(
                            "  mid-epoch resume checkpoint → {:?} (next position {})",
                            resume_path, cursor
                        );
                        if args.stop_after_resume_checkpoint {
                            eprintln!("  stopping after requested atomic resume checkpoint");
                            return;
                        }
                    }
                }
            } else {
                position_result(trainer.train_position_iter(
                    epoch_samples,
                    args.label_depth,
                    &scored,
                    args.stability_weighted,
                    &args.phase_weights,
                    &side_weights,
                    &combined_cache,
                    &mut new_entries,
                    args.wdl_lambda,
                    args.wdl_target_scale,
                ));
            }

            let mut new_val_entries: Vec<(String, i32)> = Vec::new();
            let (vloss_raw, vloss_w, valid_stats) = if valid_samples.is_empty() {
                (0.0, 0.0, trainer::ValidStats::default())
            } else {
                position_result(trainer.eval_position_iter(
                    position_result(valid_samples.iter()),
                    args.label_depth,
                    &args.phase_weights,
                    &side_weights,
                    &combined_cache,
                    &mut new_val_entries,
                    args.wdl_lambda,
                    args.wdl_target_scale,
                ))
            };
            let vcount = valid_stats.count;
            new_entries.extend(new_val_entries);
            let cache_misses_epoch = new_entries.len() as u64;
            let processed_positions = trainer.total_count + valid_stats.count;
            let cache_hits_epoch = processed_positions.saturating_sub(cache_misses_epoch);

            // After epoch 1: merge new entries into cache so later epochs skip search
            if epoch == 1 && !new_entries.is_empty() {
                let n = new_entries.len();
                for (sfen, cp) in new_entries {
                    combined_cache.entry(sfen).or_insert(cp);
                }
                eprintln!("  teacher cache: {n} new entries computed");
                if let Some(cache_path) = &args.teacher_cache_path {
                    match teacher_cache::write(
                        cache_path,
                        &combined_cache,
                        args.label_depth,
                        &teacher_identity,
                    ) {
                        Ok(_) => eprintln!("  teacher cache written → {:?}", cache_path),
                        Err(e) => eprintln!("  teacher cache write failed: {e}"),
                    }
                }
            } else if epoch == 1 {
                eprintln!(
                    "  teacher cache: all {} entries from cache (no search)",
                    combined_cache.len()
                );
            }

            if !scored.is_empty() {
                let total_seen = trainer.total_count + trainer.dropped_missing;
                let missing_rate = if total_seen > 0 {
                    trainer.dropped_missing as f64 / total_seen as f64
                } else {
                    0.0
                };
                let avg_weight = if trainer.total_count > 0 {
                    trainer.total_weight / trainer.total_count as f64
                } else {
                    1.0
                };
                eprintln!(
                    "  quietset: entries={} matched={} dropped_missing={} missing_rate={:.1}% avg_weight={:.3}",
                    scored.len(),
                    trainer.total_count,
                    trainer.dropped_missing,
                    missing_rate * 100.0,
                    avg_weight,
                );
                if missing_rate > 0.5 {
                    eprintln!(
                        "  warn: missing_rate={:.1}% — SFEN mismatch?",
                        missing_rate * 100.0
                    );
                }
                if trainer.total_count == 0 && trainer.dropped_missing > 0 {
                    eprintln!(
                        "error: scored file loaded ({} entries) but 0 positions matched.",
                        scored.len()
                    );
                    eprintln!(
                        "hint: --export and --scored must cover the same --games / --sample / --quiet / --min-ply / --min-rate."
                    );
                    eprintln!(
                        "hint: check `head -1 scored.jsonl` — sample_id or sfen must be a SFEN string."
                    );
                    std::process::exit(1);
                }
            }
            let avg_final_weight = if trainer.total_count > 0 {
                trainer.total_weight / trainer.total_count as f64
            } else {
                1.0
            };
            eprintln!(
                "  train: avg_loss={:.4}  samples={}  dropped_mate_labels={}  dropped_unknown_wdl={}  avg_final_weight={:.3}",
                trainer.avg_loss(),
                trainer.total_count,
                trainer.dropped_mate_labels,
                trainer.dropped_unknown_wdl,
                avg_final_weight,
            );

            let valid_count = valid_stats.count;
            if !valid_samples.is_empty() {
                eprintln!(
                    "  valid: loss_raw={:.4}  loss_weighted={:.4}  samples={}",
                    vloss_raw, vloss_w, vcount,
                );
            }

            let checkpoint = checkpoint_dir.join(format!("{output_stem}.epoch{epoch}.bin"));
            let w = trainer.weights.to_nnue_weights();
            let mut ckpt_hash = 0u64;
            match sekirei_core::nnue::save_weights(&w, &checkpoint) {
                Ok(_) => {
                    eprintln!("  checkpoint → {:?}", checkpoint);
                    match fs::read(&checkpoint) {
                        Ok(bytes) => ckpt_hash = checkpoint_hash(&bytes),
                        Err(e) => eprintln!("  checkpoint hash read failed: {e}"),
                    }
                }
                Err(e) => eprintln!("  checkpoint save failed: {e}"),
            }
            let adam_checkpoint = checkpoint.with_extension("adam.json");
            if let Err(e) = trainer.weights.save_adam_checkpoint(&adam_checkpoint) {
                eprintln!("  Adam checkpoint save failed: {e}");
            } else {
                eprintln!("  Adam checkpoint → {:?}", adam_checkpoint);
            }
            let resume_checkpoint = checkpoint.with_extension("resume.json");
            if let Err(e) = trainer.weights.save_resume_checkpoint_with_cache(
                &resume_checkpoint,
                epoch as u64,
                0,
                &resume_fingerprint,
                &combined_cache,
            ) {
                eprintln!("  resume checkpoint save failed: {e}");
            } else {
                eprintln!("  resume checkpoint → {:?}", resume_checkpoint);
            }

            let snapshot = trainer.weights.snapshot_params();
            let param_update_norm = prev_snapshot
                .as_ref()
                .map(|prev| diagnostics::l2_diff_norm(prev, &snapshot));
            prev_snapshot = Some(snapshot);
            let diag = build_diag(&trainer, &w, param_update_norm);
            eprintln!(
                "  diag: ft_active={:.3}  l2_ever_active={:.3}  ft_sat={:.3}  l2_ever_sat={:.3}  l2_dead={}  l2_act_freq={:.3}  l2_sat_freq={:.3}  out_mean={:.3}  out_std={:.3}  ft_zero={:.3}  update_norm={}",
                diag.ft_active_ratio,
                diag.l2_ever_active_ratio,
                diag.ft_saturation_ratio,
                diag.l2_ever_saturated_ratio,
                diag.l2_dead_neurons,
                diag.l2_activation_frequency_mean,
                diag.l2_saturation_frequency_mean,
                diag.output_mean,
                diag.output_std,
                diag.quantized_ft_zero_ratio,
                diag.param_update_norm
                    .map(|n| format!("{n:.4}"))
                    .unwrap_or_else(|| "n/a".to_string()),
            );
            print_grad_diag_lines(&diag, trainer.total_count);

            let meta_path = checkpoint.with_extension("meta.json");
            if let Err(e) = save_checkpoint_meta(
                &meta_path,
                &args,
                &teacher_identity,
                epoch,
                trainer.total_count,
                valid_count,
                None, // positions path has no game grouping
                None,
                split_h,
                &diag,
                git_commit.as_deref(),
                ds_hash,
                Some(&train_sha256),
                validation_sha256.as_deref(),
                ckpt_hash,
                Some(cache_hits_epoch),
                Some(cache_misses_epoch),
                None,               // positions path has no per-game search-time accumulator
                Some(&valid_stats), // positions path has CP-only validation statistics
            ) {
                eprintln!("  metadata save failed: {e}");
            } else {
                eprintln!("  metadata  → {:?}", meta_path);
            }

            let trace_path = checkpoint.with_extension("trace.json");
            if let Err(e) = save_trace_json(&trace_path, &trainer.trace_snapshots) {
                eprintln!("  trace save failed: {e}");
            } else if !trainer.trace_snapshots.is_empty() {
                eprintln!("  trace     → {:?}", trace_path);
            }

            let sample_grad_path = checkpoint.with_extension("sample_grad.jsonl");
            if let Err(e) = save_sample_grad_jsonl(&sample_grad_path, &trainer.sample_grad_records)
            {
                eprintln!("  sample-grad trace save failed: {e}");
            } else if !trainer.sample_grad_records.is_empty() {
                eprintln!("  sample_grad → {:?}", sample_grad_path);
            }
            let shadow_trace_path = checkpoint.with_extension("shadow_trace.jsonl");
            if let Err(e) =
                save_shadow_trace_jsonl(&shadow_trace_path, &trainer.shadow_trace_records)
            {
                eprintln!("  shadow trace save failed: {e}");
            } else if !trainer.shadow_trace_records.is_empty() {
                eprintln!("  shadow_trace → {:?}", shadow_trace_path);
            }
            save_weight_snapshots(&checkpoint, &trainer.weight_snapshots);

            // Valid-loss-based best checkpoint. Only tracked when
            // validation is actually on -- with no held-out set there is
            // no valid loss to select by, and `vcount==0` would otherwise
            // make every epoch tie at 0.0.
            if !valid_samples.is_empty() && vcount > 0 && vloss_raw < best_valid_loss {
                best_valid_loss = vloss_raw;
                best_valid_checkpoint = Some(checkpoint.clone());
            }
        }

        if let Some(best_ckpt) = &best_valid_checkpoint {
            let best_path = args.output.with_extension("best.bin");
            match copy_atomic(best_ckpt, &best_path) {
                Ok(_) => match save_output_mode_sidecar(&best_path, args.nnue_output) {
                    Ok(()) => eprintln!(
                        "  best (valid_loss={best_valid_loss:.4}) → {:?} (from {:?})",
                        best_path, best_ckpt
                    ),
                    Err(error) => eprintln!(
                        "  best checkpoint metadata save failed; do not select {:?}: {error}",
                        best_path
                    ),
                },
                Err(e) => eprintln!("  best checkpoint copy failed: {e}"),
            }
        }

        let w = trainer.weights.to_nnue_weights();
        match sekirei_core::nnue::save_weights(&w, &args.output) {
            Ok(_) => {
                if let Err(error) = save_output_mode_sidecar(&args.output, args.nnue_output) {
                    eprintln!("output metadata save failed: {error}");
                    std::process::exit(1);
                }
                eprintln!("Final weights saved → {:?}", args.output)
            }
            Err(e) => {
                eprintln!("Save failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // ---- CSA games mode ----
    let files = collect_csa_files(args.games_dir.as_ref().unwrap());
    if files.is_empty() {
        eprintln!("No .csa files found in {:?}", args.games_dir);
        std::process::exit(1);
    }
    eprintln!("Found {} CSA files in {:?}", files.len(), args.games_dir);
    let ds_hash = dataset_hash(&files);

    // Parse games once and cache (avoids re-parsing every epoch)
    eprint!("Parsing games... ");
    let games: Vec<_> = files
        .iter()
        .filter_map(|p| fs::read_to_string(p).ok())
        .filter_map(|text| parse_csa(&text))
        .filter(|g| {
            if args.min_rate <= 0.0 {
                return true;
            }
            g.black_rate.is_some_and(|r| r >= args.min_rate)
                && g.white_rate.is_some_and(|r| r >= args.min_rate)
        })
        .collect();
    eprintln!("{} games loaded (min_rate={})", games.len(), args.min_rate);

    if games.is_empty() {
        eprintln!("No valid games parsed — check CSA format");
        std::process::exit(1);
    }

    // Book mode: build a statistical opening book from these (already
    // min-rate-filtered) games, then exit.
    if let Some(book_path) = &args.build_book {
        eprintln!(
            "Book mode → {:?}  max_ply={} min_count={}",
            book_path, args.book_max_ply, args.book_min_count
        );
        let corpus_sha256 = corpus_sha256(&files).unwrap_or_else(|error| {
            eprintln!("Cannot identify opening-book corpus: {error}");
            std::process::exit(1);
        });
        let mut build_report = None;
        if let Err(e) = write_atomic_stream(book_path, |out| {
            build_report = Some(book::build_book(
                &games,
                args.book_max_ply,
                args.book_min_count,
                out,
            )?);
            Ok(())
        }) {
            eprintln!("Cannot write book file: {e}");
            std::process::exit(1);
        }
        let report = build_report.expect("successful book write returns a report");
        let output_sha256 = file_sha256(book_path).unwrap_or_else(|error| {
            eprintln!("Cannot hash opening-book output: {error}");
            std::process::exit(1);
        });
        let source_commit = git_commit_hash();
        let manifest = OpeningBookManifest {
            schema: "sekirei-opening-book-manifest-v1",
            sekirei_version: env!("CARGO_PKG_VERSION"),
            source_commit: source_commit.as_deref(),
            book_library: "sekirei-book",
            book_library_version: sekirei_book::VERSION,
            input_corpus: OpeningBookCorpus {
                identifier: &corpus_sha256,
                sha256: &corpus_sha256,
                source_file_count: files.len(),
                parsed_game_count: games.len(),
            },
            adapter: OpeningBookAdapter {
                id: "sekirei-csa-to-book",
                version: 1,
            },
            effective_parameters: OpeningBookParameters {
                min_rate: args.min_rate,
                max_ply: args.book_max_ply,
                min_count: args.book_min_count,
                output_format: "sekirei-book-jsonl-v1",
            },
            build_config: &report.config,
            build_config_fingerprint: report.config_fingerprint,
            observation_count: report.observation_count,
            retained_state_count: report.retained_state_count,
            output_sha256: &output_sha256,
        };
        let manifest_path = book_path.with_extension("manifest.json");
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .expect("opening-book manifest contains serializable values");
        if let Err(error) = write_atomic(&manifest_path, &manifest_bytes) {
            eprintln!("Cannot write opening-book manifest {manifest_path:?}: {error}");
            std::process::exit(1);
        }
        eprintln!(
            "Book done → {:?}; manifest → {:?}",
            book_path, manifest_path
        );
        return;
    }

    // Export mode: write observations JSONL for quietset, then exit
    if let Some(export_path) = &args.export {
        eprintln!("Export mode → {:?}  depths={:?}", export_path, args.depths);
        if let Err(e) = write_atomic_stream(export_path, |out| {
            for game in &games {
                export_game(
                    game,
                    args.sample,
                    args.quiet,
                    args.min_ply,
                    &args.depths,
                    args.label_threshold_cp,
                    out,
                )?;
            }
            Ok(())
        }) {
            eprintln!("Cannot write export file: {e}");
            std::process::exit(1);
        }
        eprintln!("Export done → {:?}", export_path);
        return;
    }

    let scored: HashMap<String, f32> = match &args.scored_path {
        Some(p) => load_scored(p, args.min_stability),
        None => HashMap::new(),
    };

    // Group-aware validation split: partition by initial position plus a
    // fixed opening prefix, not individual position or CSA file.  Initial
    // SFEN alone collapses ordinary startpos archives into one group; the
    // prefix preserves an opening-level hold-out while yielding usable folds.
    let validation_keys: Vec<String> = games.iter().map(game_validation_key).collect();
    let (train_idxs, valid_idxs) =
        split_games_by_validation_key(&validation_keys, args.validation_ratio, args.split_seed);
    let split_h = split_hash(valid_idxs.iter().map(|i| validation_keys[*i].clone()));
    eprintln!(
        "  train_games={} valid_games={} (validation_ratio={:.2}, split_seed={})",
        train_idxs.len(),
        valid_idxs.len(),
        args.validation_ratio,
        args.split_seed
    );

    let resume_fingerprint = resume_config_fingerprint(
        &args,
        &format!("legacy-csa:{ds_hash:016x}"),
        split_h,
        &teacher_identity,
        initial_weights
            .as_ref()
            .map(|(_, identity)| identity.as_str()),
    );
    let mut resume_epoch_completed = 0u64;
    let mut resume_cursor = 0usize;
    let mut resume_teacher_cache = HashMap::new();
    let mut trainer = Trainer::new(args.init_seed, args.l2_bias_init);
    trainer.set_residual_material_target(args.nnue_output == NnueOutput::ResidualMaterial);
    trainer.teacher_time_limit = args.label_time_ms.map(Duration::from_millis);
    trainer.teacher_node_limit = args.label_nodes;
    trainer.teacher_score_cap = args.teacher_score_cap;
    trainer.search_target_weight = args.search_target_weight;
    if args.resume_adam.is_some() && args.resume_checkpoint.is_some() {
        eprintln!("error: --resume-adam and --resume-checkpoint are mutually exclusive");
        std::process::exit(1);
    }
    if let Some(path) = &args.resume_checkpoint {
        let state = match trainer::TrainWeights::load_resume_checkpoint(path) {
            Ok(state) => state,
            Err(error) => {
                eprintln!(
                    "error: failed to load resume checkpoint {:?}: {error}",
                    path
                );
                std::process::exit(1);
            }
        };
        if state.config_fingerprint != resume_fingerprint {
            eprintln!(
                "error: resume checkpoint recipe fingerprint mismatch (checkpoint={}, current={})",
                state.config_fingerprint, resume_fingerprint
            );
            std::process::exit(1);
        }
        resume_epoch_completed = state.epoch_completed;
        resume_cursor = match usize::try_from(state.next_game_index) {
            Ok(index) => index,
            Err(_) => {
                eprintln!(
                    "error: resume checkpoint next_data_index {} does not fit this platform",
                    state.next_game_index
                );
                std::process::exit(1);
            }
        };
        resume_teacher_cache = state.teacher_cache;
        trainer.weights = state.weights;
        eprintln!(
            "  resumed complete state from {:?} (epoch={}, next_game_index={})",
            path, resume_epoch_completed, resume_cursor
        );
    } else if let Some(path) = &args.resume_adam {
        trainer.weights = match trainer::TrainWeights::load_adam_checkpoint(path) {
            Ok(weights) => weights,
            Err(error) => {
                eprintln!("error: failed to load Adam checkpoint {:?}: {error}", path);
                std::process::exit(1);
            }
        };
        eprintln!("  resumed Adam state from {:?}", path);
    } else if let Some((weights, _)) = &initial_weights {
        trainer.weights = weights.clone();
        eprintln!("  initialized fresh optimizer from --init-weights");
    }
    trainer.grad_clip_norm = args.grad_clip_norm;
    trainer.ft_clip_norm = args.ft_clip_norm;
    trainer.l2_clip_norm = args.l2_clip_norm;
    trainer.out_clip_norm = args.out_clip_norm;
    trainer.trace_positions = args.trace_positions.iter().copied().collect();
    trainer.cp_wdl_grad_trace = args.cp_wdl_grad_trace;
    trainer.sample_grad_trace_limit = args.sample_grad_trace;
    trainer.weight_snapshot_trace = args.trace_weights;
    trainer.diagnostic_freeze_layer = args.diagnostic_freeze_layer;
    trainer.diagnostic_freeze_from_position = args.diagnostic_freeze_from_position;
    trainer.diagnostic_freeze_until_position = args.diagnostic_freeze_until_position;
    trainer.diagnostic_ft_active_block = args.diagnostic_ft_active_block;
    trainer.diagnostic_ft_frozen_block = args.diagnostic_ft_frozen_block;
    trainer.diagnostic_ft_frozen_first = args.diagnostic_ft_frozen_first;
    trainer.diagnostic_ft_reactivate_from_position = args.diagnostic_ft_reactivate_from_position;
    trainer.diagnostic_ft_reactivate_until_position = args.diagnostic_ft_reactivate_until_position;
    trainer.diagnostic_ft_reactivate2_from_position = args.diagnostic_ft_reactivate2_from_position;
    trainer.diagnostic_ft_reactivate2_until_position =
        args.diagnostic_ft_reactivate2_until_position;
    trainer.diagnostic_replay_component = args.diagnostic_replay_component;
    trainer.diagnostic_replay_from_position = args.diagnostic_replay_from_position;
    trainer.diagnostic_replay_until_position = args.diagnostic_replay_until_position;
    trainer.diagnostic_shadow_trace_from_position = args.diagnostic_shadow_trace_from_position;
    trainer.diagnostic_shadow_trace_until_position = args.diagnostic_shadow_trace_until_position;
    trainer.diagnostic_shadow_trace_wdl_lambda = args.wdl_lambda.unwrap_or(0.0);
    if let Some(probe_path) = &args.diagnostic_shadow_trace_probe_set {
        match load_shadow_trace_probe_boards(probe_path) {
            Ok(boards) => trainer.diagnostic_shadow_trace_probe_boards = boards,
            Err(e) => eprintln!("  shadow-trace probe set load failed: {e}"),
        }
    }
    trainer.diagnostic_conflict_mask = args.diagnostic_conflict_mask;
    trainer.diagnostic_rate_matched_mask_count = args.diagnostic_rate_matched_mask_count;
    trainer.diagnostic_rate_matched_mask_total = args.diagnostic_rate_matched_mask_total;
    trainer.diagnostic_rate_matched_mask_seed = args.diagnostic_rate_matched_mask_seed;

    // `--eval-only`: back-applies the common cross-λ validation metrics
    // (see `docs/experiments/gate_b_lambda07.md`'s 2026-07-14 correction)
    // to an already-trained checkpoint using this same seed/split/λ
    // recipe -- loads the checkpoint in place of the freshly initialised
    // weights, runs one validation pass, prints, and exits without
    // training or saving anything.
    //
    // Uses `read_weights`, not `load_weights`: the latter also flips the
    // global `nnue::weights_active()` flag that `Searcher`'s leaf
    // evaluation checks, which would silently redirect the teacher-search
    // itself onto the checkpoint being scored (instead of its normal fixed
    // material-count baseline) -- making the "teacher" circular with the
    // candidate and defeating the entire point of a common yardstick.
    if let Some(eval_ckpt) = &args.eval_only {
        let nn = match sekirei_core::nnue::read_weights(eval_ckpt) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("eval-only: failed to load {:?}: {e}", eval_ckpt);
                std::process::exit(1);
            }
        };
        trainer.weights = trainer::TrainWeights::from_nnue_weights(&nn);
        let mut cache: HashMap<String, i32> = if args.reuse_teacher_cache {
            match &args.teacher_cache_path {
                Some(p) => teacher_cache::load(p, args.label_depth, &teacher_identity),
                None => {
                    eprintln!("error: --reuse-teacher-cache requires --teacher-cache <path>");
                    std::process::exit(1);
                }
            }
        } else {
            HashMap::new()
        };
        let stats = eval_validation_set(&mut trainer, &games, &valid_idxs, &args, &mut cache);
        let vloss = if stats.count > 0 {
            stats.loss_sum / stats.count as f64
        } else {
            0.0
        };
        let cp_mse = if stats.count > 0 {
            stats.cp_mse_sum / stats.count as f64
        } else {
            0.0
        };
        let wdl_loss = if stats.wdl_count > 0 {
            stats.wdl_loss_sum / stats.wdl_count as f64
        } else {
            0.0
        };
        let (out_mean, out_std) =
            diagnostics::mean_std(stats.output_sum, stats.output_sum_sq, stats.count);
        let out_range = if stats.count > 0 {
            stats.output_max - stats.output_min
        } else {
            0.0
        };
        println!(
            "eval-only {:?}: valid_loss={vloss:.4}  valid_cp_mse={cp_mse:.4}  valid_wdl_loss={wdl_loss:.4}  valid_output_mean={out_mean:.3}  valid_output_std={out_std:.6}  valid_output_range={out_range:.6}  samples={}  wdl_samples={}",
            eval_ckpt, stats.count, stats.wdl_count,
        );
        return;
    }

    let mut best_loss = f64::MAX;
    let mut prev_snapshot: Option<Vec<f32>> = None;
    let mut best_valid_loss = f64::MAX;
    let mut best_valid_checkpoint: Option<PathBuf> = None;
    let checkpoint_dir = args
        .checkpoint_dir
        .clone()
        .unwrap_or_else(|| args.output.parent().unwrap_or(Path::new(".")).to_path_buf());
    if let Err(error) = fs::create_dir_all(&checkpoint_dir) {
        eprintln!(
            "error: cannot create checkpoint directory {:?}: {error}",
            checkpoint_dir
        );
        std::process::exit(1);
    }
    let output_stem = args
        .output
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("weights");
    // Shared across epochs and across train/valid: a position's teacher
    // score never changes between epochs (the searcher's eval function is
    // fixed for the process lifetime), so caching it turns epochs 2+ into
    // pure forward/backward passes instead of re-running label-depth search.
    // Optionally seeded from disk (--reuse-teacher-cache) so *separate
    // process invocations* skip the search too -- e.g. a seed-sweep
    // experiment that varies only --init-seed across several runs of the
    // same dataset/label_depth doesn't need to rebuild the same cache from
    // scratch every run (previously CSA-path-only gap; the positions path
    // already had this via teacher_cache::load/write).
    let mut teacher_cache: HashMap<String, i32> = if args.reuse_teacher_cache {
        match &args.teacher_cache_path {
            Some(p) => teacher_cache::load(p, args.label_depth, &teacher_identity),
            None => {
                eprintln!("error: --reuse-teacher-cache requires --teacher-cache <path>");
                std::process::exit(1);
            }
        }
    } else {
        HashMap::new()
    };
    teacher_cache.extend(resume_teacher_cache);

    let first_epoch = match usize::try_from(resume_epoch_completed.saturating_add(1)) {
        Ok(epoch) => epoch,
        Err(_) => {
            eprintln!(
                "error: resume checkpoint epoch {} does not fit this platform",
                resume_epoch_completed
            );
            std::process::exit(1);
        }
    };
    if first_epoch > args.epochs && resume_epoch_completed > 0 {
        eprintln!(
            "error: resume checkpoint already completed {} epochs; --epochs is {}",
            resume_epoch_completed, args.epochs
        );
        std::process::exit(1);
    }
    for epoch in first_epoch..=args.epochs {
        trainer.lr = trainer::compute_lr(
            args.lr_schedule,
            args.lr,
            args.min_lr,
            epoch as u32,
            args.lr_schedule_epochs,
            args.warmup_epochs,
        );
        trainer.reset_epoch_stats();
        eprintln!("Epoch {epoch}/{} — lr = {:.6}", args.epochs, trainer.lr);

        // `--shuffle-seed`: same reasoning as the positions path's
        // `epoch_samples` above -- reshuffled fresh each epoch, `None`
        // (default) leaves `train_idxs`'s original order untouched.
        let mut epoch_train_idxs: Vec<usize> = if let Some(seed) = args.shuffle_seed {
            let order = trainer::shuffled_order(train_idxs.len(), seed ^ epoch as u64);
            order.iter().map(|&oi| train_idxs[oi]).collect()
        } else {
            train_idxs.clone()
        };
        let epoch_resume_offset = if epoch == first_epoch {
            resume_cursor
        } else {
            0
        };
        if epoch == first_epoch {
            if resume_cursor > epoch_train_idxs.len() {
                eprintln!(
                    "error: resume data cursor {} exceeds epoch train cursor {}",
                    resume_cursor,
                    epoch_train_idxs.len()
                );
                std::process::exit(1);
            }
            epoch_train_idxs.drain(..resume_cursor);
            resume_cursor = 0;
        }

        let train_phase_start = Instant::now();
        let mut last_progress = Instant::now();
        let total_games = epoch_train_idxs.len();
        for (i, &gi) in epoch_train_idxs.iter().enumerate() {
            let game = &games[gi];
            trainer.train_game(
                gi as u64,
                game,
                args.sample,
                args.quiet,
                args.min_ply,
                args.label_depth,
                &scored,
                args.stability_weighted,
                args.wdl_lambda,
                args.wdl_target_scale,
                &mut teacher_cache,
            );

            let game_num = i + 1;
            if args.resume_checkpoint_every_games > 0
                && game_num % args.resume_checkpoint_every_games == 0
            {
                let resume_path = args.output.with_extension("resume.json");
                if let Err(error) = trainer.weights.save_resume_checkpoint_with_cache(
                    &resume_path,
                    epoch.saturating_sub(1) as u64,
                    (epoch_resume_offset + game_num) as u64,
                    &resume_fingerprint,
                    &teacher_cache,
                ) {
                    eprintln!("  mid-epoch resume checkpoint save failed: {error}");
                } else {
                    eprintln!(
                        "  mid-epoch resume checkpoint → {:?} (next game {})",
                        resume_path, game_num
                    );
                    if args.stop_after_resume_checkpoint {
                        eprintln!("  stopping after requested atomic resume checkpoint");
                        return;
                    }
                }
            }
            // Time-based (not count-based) heartbeat: a count-based-only
            // interval (see the game_num % 10_000 block below) never fires
            // on small datasets (e.g. 337 games), leaving a run with zero
            // visible progress for its entire duration.
            if last_progress.elapsed() >= Duration::from_secs(5) {
                let elapsed = train_phase_start.elapsed().as_secs_f64();
                let pos_per_sec = if elapsed > 0.0 {
                    trainer.total_count as f64 / elapsed
                } else {
                    0.0
                };
                eprintln!(
                    "  progress: game {game_num}/{total_games} (idx {gi})  positions={}  elapsed={elapsed:.1}s  pos/s={pos_per_sec:.1}  cache_hits={}  cache_misses={}  searches={}  search_time={:.1}s",
                    trainer.total_count,
                    trainer.cache_hits,
                    trainer.cache_misses,
                    trainer.cache_misses,
                    trainer.search_time_ns as f64 / 1e9,
                );
                last_progress = Instant::now();
            }
            if game_num % 10_000 == 0 {
                let loss = trainer.avg_loss();
                eprintln!(
                    "  epoch {epoch}  game {:>7}  avg_loss = {:.4}",
                    game_num, loss
                );

                // Save best-loss checkpoint if loss improved
                if args.best_every > 0 && game_num % args.best_every == 0 && loss < best_loss {
                    best_loss = loss;
                    let best_path = args.output.with_extension("best.bin");
                    let w = trainer.weights.to_nnue_weights();
                    match save_weights(&w, &best_path) {
                        Ok(_) => {
                            eprintln!("  *** best checkpoint (loss={loss:.4}) → {best_path:?}")
                        }
                        Err(e) => eprintln!("  best checkpoint save failed: {e}"),
                    }
                }
            }
        }
        let train_phase_secs = train_phase_start.elapsed().as_secs_f64();

        let valid_phase_start = Instant::now();
        let valid_stats =
            eval_validation_set(&mut trainer, &games, &valid_idxs, &args, &mut teacher_cache);
        let valid_phase_secs = valid_phase_start.elapsed().as_secs_f64();
        let vloss_sum = valid_stats.loss_sum;
        let vcount = valid_stats.count;
        let valid_cp_mse = if vcount > 0 {
            valid_stats.cp_mse_sum / vcount as f64
        } else {
            0.0
        };
        let valid_wdl_loss = if valid_stats.wdl_count > 0 {
            valid_stats.wdl_loss_sum / valid_stats.wdl_count as f64
        } else {
            0.0
        };
        let (valid_output_mean, valid_output_std) =
            diagnostics::mean_std(valid_stats.output_sum, valid_stats.output_sum_sq, vcount);
        let valid_output_range = if vcount > 0 {
            valid_stats.output_max - valid_stats.output_min
        } else {
            0.0
        };
        if !valid_idxs.is_empty() {
            let vloss = if vcount > 0 {
                vloss_sum / vcount as f64
            } else {
                0.0
            };
            eprintln!(
                "  valid: loss={vloss:.4}  cp_mse={valid_cp_mse:.4}  wdl_loss={valid_wdl_loss:.4}  out_mean={valid_output_mean:.3}  out_std={valid_output_std:.6}  out_range={valid_output_range:.6}  samples={vcount}"
            );
        }

        // Cache is fully populated after epoch 1 (both train and valid
        // positions have been searched at least once by now) -- write it
        // once so later, separate process invocations against the same
        // dataset/label_depth can skip the search entirely.
        if epoch == 1
            && let Some(cache_path) = &args.teacher_cache_path
        {
            match teacher_cache::write(
                cache_path,
                &teacher_cache,
                args.label_depth,
                &teacher_identity,
            ) {
                Ok(_) => eprintln!(
                    "  teacher cache written → {:?} ({} entries)",
                    cache_path,
                    teacher_cache.len()
                ),
                Err(e) => eprintln!("  teacher cache write failed: {e}"),
            }
        }

        if !scored.is_empty() {
            let total_seen = trainer.total_count + trainer.dropped_missing;
            let missing_rate = if total_seen > 0 {
                trainer.dropped_missing as f64 / total_seen as f64
            } else {
                0.0
            };
            let avg_weight = if trainer.total_count > 0 {
                trainer.total_weight / trainer.total_count as f64
            } else {
                1.0
            };
            eprintln!(
                "  quietset: entries={} matched={} dropped_missing={} missing_rate={:.1}% avg_weight={:.3}",
                scored.len(),
                trainer.total_count,
                trainer.dropped_missing,
                missing_rate * 100.0,
                avg_weight,
            );
            if missing_rate > 0.5 {
                eprintln!(
                    "  warn: missing_rate={:.1}% is high — SFEN mismatch or incomplete scored file?",
                    missing_rate * 100.0
                );
            }
            if trainer.total_count == 0 && trainer.dropped_missing > 0 {
                eprintln!(
                    "error: scored file loaded ({} entries) but 0 positions matched.",
                    scored.len()
                );
                eprintln!("hint: scored.jsonl must cover the same games used for training.");
                eprintln!(
                    "hint: check `head -1 scored.jsonl` — sample_id or sfen must be a SFEN string."
                );
                std::process::exit(1);
            }
        }
        eprintln!(
            "Epoch {epoch}/{}: avg_loss = {:.4}  samples = {}",
            args.epochs,
            trainer.avg_loss(),
            trainer.total_count,
        );

        // Save checkpoint after each epoch
        let serialize_phase_start = Instant::now();
        let checkpoint = checkpoint_dir.join(format!("{output_stem}.epoch{epoch}.bin"));
        let w = trainer.weights.to_nnue_weights();
        let mut ckpt_hash = 0u64;
        match save_weights(&w, &checkpoint) {
            Ok(_) => {
                eprintln!("  checkpoint saved → {:?}", checkpoint);
                match fs::read(&checkpoint) {
                    Ok(bytes) => ckpt_hash = checkpoint_hash(&bytes),
                    Err(e) => eprintln!("  checkpoint hash read failed: {e}"),
                }
            }
            Err(e) => eprintln!("  checkpoint save failed: {e}"),
        }
        let adam_checkpoint = checkpoint.with_extension("adam.json");
        if let Err(e) = trainer.weights.save_adam_checkpoint(&adam_checkpoint) {
            eprintln!("  Adam checkpoint save failed: {e}");
        } else {
            eprintln!("  Adam checkpoint saved → {:?}", adam_checkpoint);
        }
        let resume_checkpoint = checkpoint.with_extension("resume.json");
        if let Err(e) = trainer.weights.save_resume_checkpoint_with_cache(
            &resume_checkpoint,
            epoch as u64,
            0,
            &resume_fingerprint,
            &teacher_cache,
        ) {
            eprintln!("  resume checkpoint save failed: {e}");
        } else {
            eprintln!("  resume checkpoint saved → {:?}", resume_checkpoint);
        }

        let snapshot = trainer.weights.snapshot_params();
        let param_update_norm = prev_snapshot
            .as_ref()
            .map(|prev| diagnostics::l2_diff_norm(prev, &snapshot));
        prev_snapshot = Some(snapshot);
        let diag = build_diag(&trainer, &w, param_update_norm);
        eprintln!(
            "  diag: ft_active={:.3}  l2_ever_active={:.3}  ft_sat={:.3}  l2_ever_sat={:.3}  l2_dead={}  l2_act_freq={:.3}  l2_sat_freq={:.3}  out_mean={:.3}  out_std={:.3}  ft_zero={:.3}  update_norm={}  cache_hit={}  cache_miss={}",
            diag.ft_active_ratio,
            diag.l2_ever_active_ratio,
            diag.ft_saturation_ratio,
            diag.l2_ever_saturated_ratio,
            diag.l2_dead_neurons,
            diag.l2_activation_frequency_mean,
            diag.l2_saturation_frequency_mean,
            diag.output_mean,
            diag.output_std,
            diag.quantized_ft_zero_ratio,
            diag.param_update_norm
                .map(|n| format!("{n:.4}"))
                .unwrap_or_else(|| "n/a".to_string()),
            trainer.cache_hits,
            trainer.cache_misses,
        );
        print_grad_diag_lines(&diag, trainer.total_count);

        // First time the CSA path writes checkpoint metadata at all --
        // previously only the positions path did.
        let meta_path = checkpoint.with_extension("meta.json");
        if let Err(e) = save_checkpoint_meta(
            &meta_path,
            &args,
            &teacher_identity,
            epoch,
            trainer.total_count,
            vcount,
            Some(train_idxs.len() as u64),
            Some(valid_idxs.len() as u64),
            split_h,
            &diag,
            git_commit.as_deref(),
            ds_hash,
            None,
            None,
            ckpt_hash,
            Some(trainer.cache_hits),
            Some(trainer.cache_misses),
            Some(trainer.search_time_ns),
            Some(&valid_stats),
        ) {
            eprintln!("  metadata save failed: {e}");
        } else {
            eprintln!("  metadata → {:?}", meta_path);
        }
        let serialize_phase_secs = serialize_phase_start.elapsed().as_secs_f64();

        eprintln!(
            "  epoch {epoch} summary: games={}  positions={}  search_time={:.1}s  train_phase={:.1}s  valid_phase={:.1}s  serialize_phase={:.1}s  epoch_total={:.1}s  cache_hits={}  cache_misses={}",
            total_games,
            trainer.total_count,
            trainer.search_time_ns as f64 / 1e9,
            train_phase_secs,
            valid_phase_secs,
            serialize_phase_secs,
            train_phase_secs + valid_phase_secs + serialize_phase_secs,
            trainer.cache_hits,
            trainer.cache_misses,
        );

        let trace_path = checkpoint.with_extension("trace.json");
        if let Err(e) = save_trace_json(&trace_path, &trainer.trace_snapshots) {
            eprintln!("  trace save failed: {e}");
        } else if !trainer.trace_snapshots.is_empty() {
            eprintln!("  trace    → {:?}", trace_path);
        }

        let sample_grad_path = checkpoint.with_extension("sample_grad.jsonl");
        if let Err(e) = save_sample_grad_jsonl(&sample_grad_path, &trainer.sample_grad_records) {
            eprintln!("  sample-grad trace save failed: {e}");
        } else if !trainer.sample_grad_records.is_empty() {
            eprintln!("  sample_grad → {:?}", sample_grad_path);
        }
        let shadow_trace_path = checkpoint.with_extension("shadow_trace.jsonl");
        if let Err(e) = save_shadow_trace_jsonl(&shadow_trace_path, &trainer.shadow_trace_records) {
            eprintln!("  shadow trace save failed: {e}");
        } else if !trainer.shadow_trace_records.is_empty() {
            eprintln!("  shadow_trace → {:?}", shadow_trace_path);
        }
        save_weight_snapshots(&checkpoint, &trainer.weight_snapshots);

        // Valid-loss-based best checkpoint -- only tracked when validation
        // is on. Gating on validation_ratio>0 is what keeps this from
        // colliding with the existing train-loss `--best-every` above:
        // that one writes mid-epoch on train-loss improvement, this one
        // writes once at the very end of all epochs on valid-loss
        // improvement, so with validation on this always wins as the
        // final state of `{output}.best.bin`.
        if args.validation_ratio > 0.0 && vcount > 0 {
            let vloss = vloss_sum / vcount as f64;
            if vloss < best_valid_loss {
                best_valid_loss = vloss;
                best_valid_checkpoint = Some(checkpoint.clone());
            }
        }
    }

    if let Some(best_ckpt) = &best_valid_checkpoint {
        let best_path = args.output.with_extension("best.bin");
        match copy_atomic(best_ckpt, &best_path) {
            Ok(_) => match save_output_mode_sidecar(&best_path, args.nnue_output) {
                Ok(()) => eprintln!(
                    "  best (valid_loss={best_valid_loss:.4}) → {:?} (from {:?})",
                    best_path, best_ckpt
                ),
                Err(error) => eprintln!(
                    "  best checkpoint metadata save failed; do not select {:?}: {error}",
                    best_path
                ),
            },
            Err(e) => eprintln!("  best checkpoint copy failed: {e}"),
        }
    }

    // Save final weights
    let w = trainer.weights.to_nnue_weights();
    match save_weights(&w, &args.output) {
        Ok(_) => {
            if let Err(error) = save_output_mode_sidecar(&args.output, args.nnue_output) {
                eprintln!("output metadata save failed: {error}");
                std::process::exit(1);
            }
            eprintln!("Final weights saved → {:?}", args.output)
        }
        Err(e) => {
            eprintln!("Save failed: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn manifest_alias_check_normalizes_missing_ancestor_and_parent_components() {
        let root = tempfile::tempdir().unwrap();
        let input = root.path().join("input.jsonl");
        fs::write(&input, b"protected input").unwrap();
        let destination = root.path().join("missing/../input.jsonl");
        let output = root.path().join("weights.bin");
        assert!(
            validate_positions_manifest_destination(
                &destination,
                &[Some(&input)],
                &output,
                &[],
                None,
                3,
            )
            .is_err()
        );
        assert!(!root.path().join("missing").exists());
        assert_eq!(fs::read(&input).unwrap(), b"protected input");
        let separate = root.path().join("missing/../new-audit/report.json");
        assert!(
            validate_positions_manifest_destination(
                &separate,
                &[Some(&input)],
                &output,
                &[],
                None,
                3,
            )
            .is_ok()
        );
        assert!(!root.path().join("new-audit").exists());
    }

    #[test]
    fn manifest_alias_check_protects_final_and_input_weight_companions() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("weights.bin");
        let teacher = root.path().join("teacher.bin");
        let initial = root.path().join("initial.bin");
        let companions = [
            output.with_extension("meta.json"),
            output.with_extension("resume.json"),
            output.with_extension("best.bin"),
            output.with_extension("best.meta.json"),
            teacher.with_extension("meta.json"),
            initial.with_extension("meta.json"),
        ];
        for path in companions {
            fs::write(&path, b"protected artifact").unwrap();
            assert!(
                validate_positions_manifest_destination(
                    &path,
                    &[],
                    &output,
                    &[Some(&teacher), Some(&initial)],
                    None,
                    3,
                )
                .is_err(),
                "did not protect {path:?}"
            );
            assert_eq!(fs::read(&path).unwrap(), b"protected artifact");
        }
        assert!(
            validate_positions_manifest_destination(
                &root.path().join("separate-audit.json"),
                &[],
                &output,
                &[Some(&teacher), Some(&initial)],
                None,
                3,
            )
            .is_ok()
        );
    }

    #[cfg(unix)]
    #[test]
    fn manifest_alias_check_resolves_symlink_before_parent_component() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let physical = root.path().join("physical");
        fs::create_dir_all(physical.join("child")).unwrap();
        symlink(physical.join("child"), root.path().join("link")).unwrap();
        let input = physical.join("input.jsonl");
        fs::write(&input, b"protected input").unwrap();
        let destination = root.path().join("link/missing/../../input.jsonl");
        assert!(paths_alias(&destination, &input).unwrap());
        assert!(!physical.join("child/missing").exists());
        assert_eq!(fs::read(&input).unwrap(), b"protected input");
        // A legitimate sibling resolves from the symlink target as well.
        assert_eq!(
            resolved_artifact_path(&root.path().join("link/missing/../../audit.json")).unwrap(),
            physical.canonicalize().unwrap().join("audit.json"),
        );
    }

    #[cfg(unix)]
    #[test]
    fn manifest_alias_check_rejects_companion_and_epoch_symlink_aliases() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("weights.bin");
        for (index, artifact) in [
            output.with_extension("best.meta.json"),
            root.path().join("weights.epoch1.meta.json"),
        ]
        .iter()
        .enumerate()
        {
            fs::write(artifact, b"protected artifact").unwrap();
            let alias = root.path().join(format!("audit-{index}.json"));
            symlink(artifact, &alias).unwrap();
            assert!(
                validate_positions_manifest_destination(&alias, &[], &output, &[], None, 3,)
                    .is_err()
            );
            assert_eq!(fs::read(artifact).unwrap(), b"protected artifact");
        }
    }

    #[test]
    fn ranking_pair_loader_replays_strict_parent_context() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pairs.json");
        let start = board_to_sfen(&Board::startpos());
        let document = serde_json::json!({
            "schema": "sekirei.root-rank-pairs.v1",
            "diagnostic_only": true,
            "strength_claim": "not_permitted",
            "source_contract": {
                "depth": 3, "threads": 1, "spec_top_n": 0,
                "root_candidate_mode": "complete_legal_set",
                "root_candidate_limit": 32, "complete_legal_root_set": true,
                "per_category_unique_positions": 1, "normal_score_abs_max_cp": 10000
            },
            "source_teacher": {
                "binary": "teacher", "binary_sha256": "a".repeat(64),
                "weights": "weights", "weights_sha256": "b".repeat(64),
                "nnue_output": "absolute"
            },
            "pairs": [{
                "parent_id": "start",
                "category": "opening_control",
                "initial_sfen": start,
                "history_before_usi": [],
                "parent_sfen": board_to_sfen(&Board::startpos()),
                "higher_move_usi": "7g7f",
                "lower_move_usi": "2g2f",
                "teacher_score_gap_cp": 1
            }]
        });
        fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        let pairs = load_ranking_pairs(&path).unwrap();
        assert_eq!(pairs.len(), 1);
    }

    #[test]
    fn ranking_pair_loader_accepts_bound_preregistered_candidate_union() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pairs.json");
        let start = board_to_sfen(&Board::startpos());
        let document = serde_json::json!({
            "schema": "sekirei.root-rank-pairs.v1",
            "diagnostic_only": true,
            "strength_claim": "not_permitted",
            "source_contract": {
                "depth": 7, "threads": 1, "spec_top_n": 0,
                "root_candidate_mode": "preregistered_candidate_union",
                "root_candidate_limit": 9, "complete_legal_root_set": false,
                "candidate_source_sha256": "c".repeat(64),
                "per_category_unique_positions": 2, "normal_score_abs_max_cp": 10000
            },
            "source_teacher": {
                "binary": "teacher", "binary_sha256": "a".repeat(64),
                "weights": "weights", "weights_sha256": "b".repeat(64),
                "nnue_output": "residual-material"
            },
            "pair_selection": "adjacent",
            "pairs": [{
                "parent_id": "start",
                "category": "opening_control",
                "initial_sfen": start,
                "history_before_usi": [],
                "parent_sfen": board_to_sfen(&Board::startpos()),
                "higher_move_usi": "7g7f",
                "lower_move_usi": "2g2f",
                "teacher_score_gap_cp": 1
            }]
        });
        fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        assert_eq!(load_ranking_pairs(&path).unwrap().len(), 1);

        let mut top_vs_rest = document.clone();
        top_vs_rest["pair_selection"] = serde_json::json!("top-vs-rest");
        fs::write(&path, serde_json::to_vec(&top_vs_rest).unwrap()).unwrap();
        let loaded = load_ranking_pairs(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        let parent_pairs: Vec<_> = loaded
            .iter()
            .map(|(_, board, higher, lower, gap, label_kind)| {
                (board.clone(), *higher, *lower, *gap, *label_kind)
            })
            .collect();
        let (_, choices) = listwise_choices(&parent_pairs).unwrap();
        assert_eq!(choices.len(), 2);
        let scores: Vec<_> = choices.iter().map(|(_, score)| *score).collect();
        assert!(scores.contains(&0.0));
        assert!(scores.contains(&-1.0));

        let mut unbound = document;
        unbound["source_contract"]["candidate_source_sha256"] = serde_json::Value::Null;
        fs::write(&path, serde_json::to_vec(&unbound).unwrap()).unwrap();
        assert!(load_ranking_pairs(&path).is_err());
    }

    #[test]
    fn ranking_pair_loader_rejects_non_strict_labels() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pairs.json");
        let start = board_to_sfen(&Board::startpos());
        let document = serde_json::json!({
            "schema": "sekirei.root-rank-pairs.v1",
            "diagnostic_only": true,
            "strength_claim": "not_permitted",
            "source_contract": {
                "depth": 3, "threads": 1, "spec_top_n": 0,
                "root_candidate_mode": "complete_legal_set",
                "root_candidate_limit": 32, "complete_legal_root_set": true,
                "per_category_unique_positions": 1, "normal_score_abs_max_cp": 10000
            },
            "source_teacher": {
                "binary": "teacher", "binary_sha256": "a".repeat(64),
                "weights": "weights", "weights_sha256": "b".repeat(64),
                "nnue_output": "absolute"
            },
            "pairs": [{
                "parent_id": "start",
                "category": "opening_control",
                "initial_sfen": start,
                "history_before_usi": [],
                "parent_sfen": board_to_sfen(&Board::startpos()),
                "higher_move_usi": "7g7f",
                "lower_move_usi": "2g2f",
                "teacher_score_gap_cp": 0
            }]
        });
        fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        assert!(load_ranking_pairs(&path).is_err());
    }

    #[test]
    fn ranking_pair_loader_accepts_only_explicit_mate_ordinal_labels() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pairs.json");
        let start = board_to_sfen(&Board::startpos());
        let document = serde_json::json!({
            "schema": "sekirei.root-rank-pairs.v1",
            "diagnostic_only": true,
            "strength_claim": "not_permitted",
            "source_contract": {
                "depth": 3, "threads": 1, "spec_top_n": 0,
                "root_candidate_mode": "complete_legal_set",
                "root_candidate_limit": 32, "complete_legal_root_set": true,
                "per_category_unique_positions": 1, "normal_score_abs_max_cp": 10000
            },
            "source_teacher": {
                "binary": "teacher", "binary_sha256": "a".repeat(64),
                "weights": "weights", "weights_sha256": "b".repeat(64),
                "nnue_output": "absolute"
            },
            "pairs": [{
                "parent_id": "start", "category": "opening_control",
                "initial_sfen": start, "history_before_usi": [],
                "parent_sfen": board_to_sfen(&Board::startpos()),
                "higher_move_usi": "7g7f", "lower_move_usi": "2g2f",
                "label_kind": "mate_ordinal", "teacher_order_margin": 1
            }]
        });
        fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        let pairs = load_ranking_pairs(&path).unwrap();
        assert_eq!(pairs[0].5, RankingLabelKind::MateOrdinal);

        let mut invalid = document;
        invalid["pairs"][0]["teacher_score_gap_cp"] = serde_json::json!(1);
        fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
        assert!(load_ranking_pairs(&path).is_err());
    }

    #[test]
    fn split_games_by_validation_key_partitions_every_index_exactly_once() {
        let openings: Vec<String> = (0..500).map(|i| format!("opening-{i}")).collect();
        let (train, valid) = split_games_by_validation_key(&openings, 0.2, 42);
        let mut combined: Vec<usize> = train.iter().chain(valid.iter()).copied().collect();
        combined.sort_unstable();
        let expected: Vec<usize> = (0..500).collect();
        assert_eq!(combined, expected);

        let train_set: HashSet<usize> = train.into_iter().collect();
        let valid_set: HashSet<usize> = valid.into_iter().collect();
        assert!(train_set.is_disjoint(&valid_set));
    }

    #[test]
    fn split_games_by_validation_key_zero_ratio_holds_out_nothing() {
        let openings = vec!["a".to_string(), "b".to_string()];
        let (train, valid) = split_games_by_validation_key(&openings, 0.0, 42);
        assert_eq!(train.len(), 2);
        assert!(valid.is_empty());
    }

    #[test]
    fn split_games_by_validation_key_ratio_one_holds_out_everything() {
        let openings = vec!["a".to_string(), "b".to_string()];
        let (train, valid) = split_games_by_validation_key(&openings, 1.0, 42);
        assert!(train.is_empty());
        assert_eq!(valid.len(), 2);
    }

    #[test]
    fn split_games_by_validation_key_is_deterministic_for_the_same_seed() {
        let openings: Vec<String> = (0..300).map(|i| format!("sfen-{i}")).collect();
        let a = split_games_by_validation_key(&openings, 0.3, 7);
        let b = split_games_by_validation_key(&openings, 0.3, 7);
        assert_eq!(a, b);
    }

    #[test]
    fn split_games_by_validation_key_keeps_identical_openings_together() {
        let openings = vec![
            "opening-a".to_string(),
            "opening-a".to_string(),
            "opening-b".to_string(),
            "opening-b".to_string(),
        ];
        let (train, valid) = split_games_by_validation_key(&openings, 0.5, 42);
        let train_set: HashSet<usize> = train.into_iter().collect();
        let valid_set: HashSet<usize> = valid.into_iter().collect();
        for pair in [[0, 1], [2, 3]] {
            assert_eq!(train_set.contains(&pair[0]), train_set.contains(&pair[1]));
            assert_eq!(valid_set.contains(&pair[0]), valid_set.contains(&pair[1]));
        }
    }

    #[test]
    fn dataset_hash_is_deterministic_for_the_same_file_list() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.csa");
        let b = dir.path().join("b.csa");
        fs::write(&a, "hello").unwrap();
        fs::write(&b, "worldworld").unwrap();
        let h1 = dataset_hash(&[a.clone(), b.clone()]);
        let h2 = dataset_hash(&[b, a]); // order-independent: sorted internally
        assert_eq!(h1, h2);
    }

    #[test]
    fn dataset_hash_changes_when_a_file_size_changes() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.csa");
        fs::write(&a, "hello").unwrap();
        let before = dataset_hash(std::slice::from_ref(&a));
        fs::write(&a, "hello, much longer content now").unwrap();
        let after = dataset_hash(&[a]);
        assert_ne!(before, after);
    }

    #[test]
    fn corpus_sha256_is_path_independent_and_content_sensitive() {
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        let a = first.path().join("one.csa");
        let b = second.path().join("renamed.csa");
        fs::write(&a, b"same bytes").unwrap();
        fs::write(&b, b"same bytes").unwrap();
        assert_eq!(
            corpus_sha256(std::slice::from_ref(&a)).unwrap(),
            corpus_sha256(std::slice::from_ref(&b)).unwrap()
        );
        fs::write(&b, b"Same bytes").unwrap();
        assert_ne!(
            corpus_sha256(std::slice::from_ref(&a)).unwrap(),
            corpus_sha256(std::slice::from_ref(&b)).unwrap()
        );
    }

    #[test]
    fn diagnostic_manifest_sha256_uses_file_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("label_manifest.json");
        fs::write(&manifest, b"abc").unwrap();
        assert_eq!(
            file_sha256(&manifest).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        fs::write(&manifest, b"abd").unwrap();
        assert_ne!(
            file_sha256(&manifest).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn expected_position_sha256_fails_closed() {
        let actual = "a".repeat(64);
        assert!(verify_expected_sha256("positions", None, &actual).is_ok());
        assert!(verify_expected_sha256("positions", Some(&actual.to_uppercase()), &actual).is_ok());
        assert!(verify_expected_sha256("positions", Some(&"b".repeat(64)), &actual).is_err());
        assert!(verify_expected_sha256("positions", Some("short"), &actual).is_err());
    }

    #[test]
    fn checkpoint_sidecar_write_is_atomic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint.meta.json");
        write_atomic(&path, b"first").unwrap();
        write_atomic(&path, b"second").unwrap();

        assert_eq!(fs::read(&path).unwrap(), b"second");
        assert!(
            !path
                .with_file_name(format!(".checkpoint.meta.json.tmp-{}", std::process::id()))
                .exists()
        );
    }

    #[test]
    fn nnue_output_parses_known_modes_and_rejects_unknown() {
        assert_eq!(NnueOutput::parse("absolute"), Ok(NnueOutput::Absolute));
        assert_eq!(
            NnueOutput::parse("residual-material"),
            Ok(NnueOutput::ResidualMaterial)
        );
        assert!(NnueOutput::parse("guessed").is_err());
    }

    #[test]
    fn output_mode_sidecar_declares_residual_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("candidate.bin");
        fs::write(&output, b"synthetic checkpoint").unwrap();
        save_output_mode_sidecar(&output, NnueOutput::ResidualMaterial).unwrap();
        let text = fs::read_to_string(output.with_extension("meta.json")).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["nnue_output"], "residual-material");
        assert_eq!(value["baseline"], "material-v1");
        assert!(value["checkpoint_hash"].as_str().is_some());
    }

    #[test]
    fn residual_teacher_metadata_requires_matching_sidecar_and_hash() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("teacher.bin");
        let bytes = b"fixed teacher checkpoint";
        fs::write(&weights, bytes).unwrap();

        assert!(
            validate_nnue_output_metadata(&weights, NnueOutput::ResidualMaterial, bytes).is_err()
        );

        save_output_mode_sidecar(&weights, NnueOutput::ResidualMaterial).unwrap();
        validate_nnue_output_metadata(&weights, NnueOutput::ResidualMaterial, bytes).unwrap();
        assert!(validate_nnue_output_metadata(&weights, NnueOutput::Absolute, bytes).is_err());

        fs::write(&weights, b"different teacher checkpoint").unwrap();
        assert!(
            validate_nnue_output_metadata(
                &weights,
                NnueOutput::ResidualMaterial,
                b"different teacher checkpoint"
            )
            .is_err()
        );
    }

    #[test]
    fn legacy_absolute_teacher_without_sidecar_is_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("legacy.bin");
        let bytes = b"legacy absolute teacher";
        fs::write(&weights, bytes).unwrap();
        validate_nnue_output_metadata(&weights, NnueOutput::Absolute, bytes).unwrap();
    }

    #[test]
    fn best_checkpoint_copy_is_atomic_and_cleans_up_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("weights.epoch1.bin");
        let destination = dir.path().join("weights.best.bin");
        fs::write(&source, b"new checkpoint").unwrap();
        fs::write(&destination, b"old checkpoint").unwrap();

        assert_eq!(copy_atomic(&source, &destination).unwrap(), 14);
        assert_eq!(fs::read(&destination).unwrap(), b"new checkpoint");
        assert_eq!(
            fs::read_dir(dir.path())
                .unwrap()
                .filter_map(Result::ok)
                .filter(|entry| entry
                    .file_name()
                    .to_string_lossy()
                    .contains(".best.bin.tmp-"))
                .count(),
            0
        );
    }

    #[test]
    fn split_games_by_validation_key_differs_across_well_separated_seeds() {
        // NOT `seed=1` vs `seed=2`: `sfen_hash` XORs the seed in as a
        // single final step rather than mixing it through the FNV rounds,
        // so adjacent seeds barely perturb `hash % 1000` -- verified this
        // empirically (0/300 indices changed side for seeds 1 vs 2, in
        // this same 0.3 split). Pre-existing property of shared
        // `positions::sfen_hash`, not something this function can or
        // should work around -- use seeds far enough apart that the XOR
        // actually flips high bits too.
        let openings: Vec<String> = (0..300).map(|i| format!("sfen-{i}")).collect();
        let a = split_games_by_validation_key(&openings, 0.3, 1);
        let b = split_games_by_validation_key(&openings, 0.3, 999_983);
        assert_ne!(a, b);
    }

    #[test]
    fn standard_start_opening_prefixes_produce_a_nonempty_holdout() {
        // Regression for the ordinary-CSA failure mode: grouping only by
        // startpos made all games train or all games validation. Distinct
        // early lines must instead be eligible for a deterministic fold.
        let keys: Vec<String> = (0..128)
            .map(|i| format!("startpos\0opening-move-{i}"))
            .collect();
        let (train, valid) = split_games_by_validation_key(&keys, 0.2, 42);
        assert!(!train.is_empty());
        assert!(!valid.is_empty());
    }
}
