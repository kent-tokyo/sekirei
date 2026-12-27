use crate::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TeacherEval {
    Material,
    Nnue,
}

/// Meaning of the trained NNUE output.  This is distinct from the teacher:
/// teachers and their cache always store absolute centipawns, while this mode
/// chooses whether the model learns that full score or its material residual.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NnueOutput {
    Absolute,
    ResidualMaterial,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RankingObjective {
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
pub(crate) enum RankingPairWeighting {
    Uniform,
    CappedTeacherGap,
}

impl RankingPairWeighting {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "uniform" => Ok(Self::Uniform),
            "capped-teacher-gap" => Ok(Self::CappedTeacherGap),
            _ => Err(format!(
                "unknown --ranking-pair-weighting {value:?}; expected uniform or capped-teacher-gap"
            )),
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::CappedTeacherGap => "capped-teacher-gap",
        }
    }

    pub(crate) fn weight(self, teacher_margin: i32, label_kind: RankingLabelKind) -> f32 {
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
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "pairwise" => Ok(Self::Pairwise),
            "listwise-softmax" => Ok(Self::ListwiseSoftmax),
            _ => Err(format!(
                "unknown --ranking-objective {value:?}; expected pairwise or listwise-softmax"
            )),
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Pairwise => "pairwise",
            Self::ListwiseSoftmax => "listwise-softmax",
        }
    }
}

impl NnueOutput {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "absolute" => Ok(Self::Absolute),
            "residual-material" => Ok(Self::ResidualMaterial),
            _ => Err(format!(
                "unknown --nnue-output {value:?}; expected absolute or residual-material"
            )),
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Absolute => "absolute",
            Self::ResidualMaterial => "residual-material",
        }
    }
}

impl TeacherEval {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "material" => Ok(Self::Material),
            "nnue" => Ok(Self::Nnue),
            _ => Err(format!(
                "unknown --teacher-eval {value:?}; expected material or nnue"
            )),
        }
    }
}

pub(crate) struct Args {
    pub(crate) games_dir: Option<PathBuf>,
    pub(crate) positions_path: Option<PathBuf>, // --positions: shogiesa positions.jsonl
    pub(crate) positions_sha256: Option<String>, // optional expected content digest
    pub(crate) positions_storage: PositionStorage,
    pub(crate) positions_manifest: Option<PathBuf>,
    pub(crate) positions_audit_only: bool,
    // Optional shogiesa diagnostic provenance. These observations remain
    // diagnostics/weights only; Sekirei's own --label-* search produces the
    // training target.
    pub(crate) diagnostic_manifest: Option<PathBuf>,
    pub(crate) diagnostic_manifest_sha256: Option<String>,
    pub(crate) validation_positions_path: Option<PathBuf>, // --validation-positions: frozen hold-out JSONL
    pub(crate) validation_positions_sha256: Option<String>, // optional expected hold-out digest
    pub(crate) ranking_pairs_path: Option<PathBuf>, // --ranking-pairs: strict diagnostic root-ranking JSON
    pub(crate) ranking_epochs: usize,               // --ranking-epochs (ranking-pairs mode only)
    pub(crate) ranking_max_pairs: usize,            // --ranking-max-pairs (0 = every input pair)
    pub(crate) ranking_batch_pairs: usize, // --ranking-batch-pairs (default 1 preserves pair-step semantics)
    pub(crate) ranking_parent_balanced: bool, // --ranking-parent-balanced (one averaged update per parent)
    pub(crate) ranking_objective: RankingObjective,
    pub(crate) ranking_pair_weighting: RankingPairWeighting,
    pub(crate) ranking_temperature_cp: f32,
    pub(crate) output: PathBuf,
    pub(crate) epochs: usize,
    pub(crate) sample: usize,              // sample every N plies per game
    pub(crate) best_every: usize,          // save best-loss checkpoint every N games (0 = disabled)
    pub(crate) min_rate: f32,              // minimum rating for both players (0 = no filter)
    pub(crate) quiet: bool,                // skip check / capture positions
    pub(crate) min_ply: usize,             // skip early-game plies
    pub(crate) label_depth: u32,           // search depth for teacher label
    pub(crate) label_time_ms: Option<u64>, // optional hard limit per teacher search
    pub(crate) label_nodes: Option<u64>,   // optional deterministic node limit per search
    pub(crate) teacher_score_cap: f32,     // symmetric CP cap applied to teacher labels
    pub(crate) search_target_weight: f32,  // searched-label share; remainder is fixed static NNUE
    pub(crate) teacher_eval: TeacherEval,  // --teacher-eval <material|nnue>
    pub(crate) teacher_weights: Option<PathBuf>, // --teacher-weights <checkpoint.bin>
    pub(crate) teacher_nnue_output: NnueOutput, // --teacher-nnue-output <absolute|residual-material>
    pub(crate) nnue_output: NnueOutput,         // --nnue-output <absolute|residual-material>
    // Inference-only checkpoint used as a fresh optimizer starting point.
    // Unlike --resume-*, its Adam state is deliberately reset to zero.
    pub(crate) init_weights: Option<PathBuf>, // --init-weights <checkpoint.bin>
    pub(crate) export: Option<PathBuf>,       // --export: write observations JSONL for quietset
    pub(crate) depths: Vec<u32>, // --depths: comma-separated depths for export (default: 4,6,8)
    pub(crate) build_book: Option<PathBuf>, // --build-book: write a statistical opening book JSONL
    pub(crate) book_max_ply: usize, // --book-max-ply (default: 30)
    pub(crate) book_min_count: u64, // --book-min-count (default: 20)
    pub(crate) book_max_rating_gap: Option<f32>, // --book-max-rating-gap (optional)
    pub(crate) book_min_outcomes: Option<u64>, // --book-min-outcomes (optional)
    pub(crate) scored_path: Option<PathBuf>, // --scored: quietset scored JSONL
    pub(crate) min_stability: f32, // --min-stability (default: 0.85)
    pub(crate) stability_weighted: bool, // --stability-weighted
    pub(crate) label_threshold_cp: i32, // --label-threshold-cp (default: 120)
    // positions mode extras
    pub(crate) phase_weights: HashMap<String, f32>, // --phase-weights opening=0.5,middlegame=1.0,...
    pub(crate) side_balance: bool,                  // --side-balance
    pub(crate) source_cap: usize,                   // --source-cap N (0 = unlimited)
    pub(crate) validation_ratio: f32,               // --validation-ratio (0.0 = no split)
    // `--seed` used to double-duty as both weight-init seed and
    // validation-split/source-cap seed -- split so init-sensitivity and
    // data-split differences (e.g. a seed-sweep experiment) can't be
    // conflated. `--seed <n>` still sets both at once for convenience;
    // `--init-seed`/`--split-seed` override it individually.
    pub(crate) init_seed: u64,    // TrainWeights::new_seeded
    pub(crate) l2_bias_init: f32, // --l2-bias-init (default: 0.5)
    pub(crate) split_seed: u64,   // validation split + positions-path source_cap hashing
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
    pub(crate) shuffle_seed: Option<u64>,
    // Decomposes the blended training gradient into its CP-only and
    // WDL-only contributions per position (CSA path with --wdl-lambda
    // set only -- see `Trainer::cp_wdl_grad_trace`'s doc comment). Off by
    // default; two extra diagnostic-only backward passes per position
    // when on, so real compute cost -- only meant for a focused window
    // (--epochs 1, a handful of --trace-positions), not routine training.
    pub(crate) cp_wdl_grad_trace: bool, // --cp-wdl-grad-trace
    // Native range of `wdl_target` (the game-result training signal),
    // via `(wdl - 0.5) * wdl_target_scale`. Default 1200.0 reproduces
    // today's ±600 exactly. See `docs/experiments/cp_wdl_target_residual_trace.md`
    // for why this is a lever worth testing: the fixed ±600 constant
    // structurally dominates the blended gradient over the fine-grained
    // per-position `eval_teacher`, independent of --wdl-lambda's weight.
    pub(crate) wdl_target_scale: f32, // --wdl-target-scale
    // Stage 1 of the epoch-1 gradient-direction investigation (see
    // `Trainer::sample_grad_trace_limit`'s doc comment) -- records one
    // per-position gradient-correlation record for up to this many
    // positions per epoch. `0` (default) is off: zero added records, zero
    // added compute. Never reorders training; writes
    // `<output>.epochN.sample_grad.jsonl` for offline reordering analysis
    // (Stage 2, a separate script, not part of the trainer).
    pub(crate) sample_grad_trace: u64, // --sample-grad-trace
    // P0b of the same investigation: at each `--trace-positions` marker,
    // additionally dump a full weights checkpoint (`<output>.epochN.posM.
    // bin`, same format `--checkpoint-dir` epoch-end saves use) so an
    // offline probe can decompose Δz_L2 between two markers into FT-output-
    // movement / L2-weight-update / L2-bias-update contributions. Requires
    // `--trace-positions` to also be set (no-op otherwise). Off by default.
    pub(crate) trace_weights: bool, // --trace-weights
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
    pub(crate) diagnostic_freeze_layer: Option<FreezeLayer>, // --diagnostic-freeze-layer <ft|l2|out>
    pub(crate) diagnostic_freeze_from_position: u64,         // --diagnostic-freeze-from-position
    pub(crate) diagnostic_freeze_until_position: u64,        // --diagnostic-freeze-until-position
    // Intermittent FT freeze (`docs/experiments/l2_saturation_ft_freeze_dense_clock.md`'s
    // continuity-vs-total-movement follow-up): FT-only, only takes effect
    // together with `--diagnostic-freeze-layer ft`. Both default to `0`
    // (periodic mode off, plain single-window freeze), see
    // `Trainer::diagnostic_ft_active_block`'s doc comment.
    pub(crate) diagnostic_ft_active_block: u64, // --diagnostic-ft-active-block
    pub(crate) diagnostic_ft_frozen_block: u64, // --diagnostic-ft-frozen-block
    // Phase-paired continuity isolation (`docs/experiments/l2_saturation_ft_freeze_continuity.md`'s
    // follow-up): see `Trainer::diagnostic_ft_frozen_first`'s doc comment.
    pub(crate) diagnostic_ft_frozen_first: bool, // --diagnostic-ft-frozen-first
    // 8-block necessity/sufficiency screen (`l2_saturation_ft_freeze_phase_paired.md`'s
    // follow-up): see `Trainer::diagnostic_ft_reactivate_from_position`'s
    // doc comment.
    pub(crate) diagnostic_ft_reactivate_from_position: u64, // --diagnostic-ft-reactivate-from-position
    pub(crate) diagnostic_ft_reactivate_until_position: u64, // --diagnostic-ft-reactivate-until-position
    // Second, independent reactivation window (`l2_saturation_ft_freeze_block_screen_stage_c.md`'s
    // follow-up): see `Trainer::diagnostic_ft_reactivate2_from_position`'s
    // doc comment.
    pub(crate) diagnostic_ft_reactivate2_from_position: u64, // --diagnostic-ft-reactivate2-from-position
    pub(crate) diagnostic_ft_reactivate2_until_position: u64, // --diagnostic-ft-reactivate2-until-position
    // Counterfactual CP/WDL replay (`l2_b5_ft_unit_collapse.md`'s causal
    // decomposition follow-up): see `Trainer::diagnostic_replay_component`'s
    // doc comment.
    pub(crate) diagnostic_replay_component: Option<ReplayComponent>, // --diagnostic-replay-component <cp|wdl>
    pub(crate) diagnostic_replay_from_position: u64, // --diagnostic-replay-from-position
    pub(crate) diagnostic_replay_until_position: u64, // --diagnostic-replay-until-position
    // B5-limited one-step shadow trace (`l2_b5_cp_wdl_component_replay.md`'s
    // open question): see `Trainer::diagnostic_shadow_trace_from_position`'s
    // doc comment. `diagnostic_shadow_trace_probe_set` is a path to a file
    // of one SFEN board per line; unset (`None`) leaves the probe-board
    // list empty, which is this mechanism's own off-switch.
    pub(crate) diagnostic_shadow_trace_from_position: u64, // --diagnostic-shadow-trace-from-position
    pub(crate) diagnostic_shadow_trace_until_position: u64, // --diagnostic-shadow-trace-until-position
    pub(crate) diagnostic_shadow_trace_probe_set: Option<PathBuf>, // --diagnostic-shadow-trace-probe-set
    // Teacher-conflict masking (`l2_b5_shadow_trace.md`'s fix-experiment
    // follow-up): see `Trainer::diagnostic_conflict_mask`'s doc comment.
    // The rate-matched control's `count`/`total`/`seed` are normally
    // filled in from a prior `diagnostic_conflict_mask` run's own
    // `.meta.json` (`masked_position_count`/`wdl_component_count`), not
    // computed by this run itself.
    pub(crate) diagnostic_conflict_mask: Option<ConflictMaskLayer>, // --diagnostic-conflict-mask <ft|ft-l2>
    pub(crate) diagnostic_rate_matched_mask_count: u64, // --diagnostic-rate-matched-mask-count
    pub(crate) diagnostic_rate_matched_mask_total: u64, // --diagnostic-rate-matched-mask-total
    pub(crate) diagnostic_rate_matched_mask_seed: u64,  // --diagnostic-rate-matched-mask-seed
    pub(crate) checkpoint_dir: Option<PathBuf>,         // --checkpoint-dir
    pub(crate) resume_adam: Option<PathBuf>,            // --resume-adam <checkpoint.json>
    pub(crate) resume_checkpoint: Option<PathBuf>,      // --resume-checkpoint <path>
    pub(crate) resume_checkpoint_every_games: usize,    // --resume-checkpoint-every-games
    pub(crate) stop_after_resume_checkpoint: bool,      // --stop-after-resume-checkpoint
    pub(crate) teacher_cache_path: Option<PathBuf>,     // --teacher-cache
    pub(crate) reuse_teacher_cache: bool,               // --reuse-teacher-cache
    pub(crate) cache_only: bool, // --cache-only: never search for a missing teacher label
    pub(crate) strict_positions: bool, // --strict-positions: reject invalid JSONL rows
    pub(crate) exclude_mate_labels: bool, // --exclude-mate-labels: positions mode diagnostic
    pub(crate) wdl_lambda: Option<f32>, // --wdl-lambda (CSA or typed positions WDL; None = eval-only)
    pub(crate) lr: f32,                 // --lr (base learning rate, default 0.001)
    pub(crate) lr_schedule: LrSchedule, // --lr-schedule (default: step-half, today's original behavior)
    pub(crate) min_lr: f32,             // --min-lr (floor applied to every schedule, default 0.0)
    pub(crate) warmup_epochs: u32,      // --warmup-epochs (linear ramp to base_lr, default 0 = off)
    // Schedule horizon the LR curve is shaped for -- may exceed `epochs`,
    // to reproduce the first N epochs of a longer schedule. Defaults to
    // `epochs` (today's original behavior) when --lr-schedule-epochs is
    // omitted; see `trainer::resolve_schedule_epochs`.
    pub(crate) lr_schedule_epochs: u32,
    pub(crate) eval_only: Option<PathBuf>, // --eval-only <checkpoint.bin> (CSA path only)
    // Global gradient-norm clip threshold (--grad-clip-norm). `None`
    // (default) means no clipping -- exact prior behavior.
    pub(crate) grad_clip_norm: Option<f32>,
    // Per-layer clip thresholds -- independent of `grad_clip_norm` and of
    // each other; see `Trainer`'s field docs.
    pub(crate) ft_clip_norm: Option<f32>,
    pub(crate) l2_clip_norm: Option<f32>,
    pub(crate) out_clip_norm: Option<f32>,
    // Position-counts (since epoch start) at which to snapshot L2/FT's
    // per-neuron trace (`--trace-positions 0,1,2,4,8,16,32,64`). Empty
    // (the default) means the feature is off -- no `.trace.json` written,
    // see `Trainer::maybe_trace_snapshot`.
    pub(crate) trace_positions: Vec<u64>,
}

pub(crate) fn parse_phase_weights(s: &str) -> Result<HashMap<String, f32>, String> {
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

pub(crate) fn next_value<T>(argv: &[String], index: &mut usize, option: &str) -> Result<T, String>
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

pub(crate) fn parse_args() -> Result<Args, String> {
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
    let mut book_max_rating_gap: Option<f32> = None;
    let mut book_min_outcomes: Option<u64> = None;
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
            "--book-max-rating-gap" => {
                book_max_rating_gap = Some(next_value(&argv, &mut i, "--book-max-rating-gap")?);
            }
            "--book-min-outcomes" => {
                book_min_outcomes = Some(next_value(&argv, &mut i, "--book-min-outcomes")?);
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
    if let Some(gap) = book_max_rating_gap {
        if !gap.is_finite() || gap < 0.0 {
            return Err("--book-max-rating-gap must be finite and non-negative".to_string());
        }
        if build_book.is_none() {
            return Err("--book-max-rating-gap requires --build-book".to_string());
        }
    }
    if let Some(n) = book_min_outcomes {
        if n == 0 || build_book.is_none() {
            return Err(
                "--book-min-outcomes requires --build-book and a positive count".to_string(),
            );
        }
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
        book_max_rating_gap,
        book_min_outcomes,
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

pub(crate) fn print_usage() {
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
    eprintln!(
        "  --book-max-rating-gap <points>  Keep only games with two known ratings and at most this gap"
    );
    eprintln!(
        "  --book-min-outcomes <n>  Rank and filter moves using at least n known outcomes per player pairing"
    );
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
