//! NNUE training loop — supervised learning from search-eval labels, with an
//! optional WDL (game-result) term for CSA games or typed shogiesa records.
#![allow(clippy::needless_range_loop)] // index-based loops match matrix layout; don't change
//!
//! # Architecture
//!   Input → FT (L1=256, per perspective) → ClippedReLU → L2 (32) → ClippedReLU → Out
//!
//! # Algorithm
//!   eval_teacher = clamp(search_score_cp, ±600)
//!   teacher      = eval_teacher                                  (wdl_lambda = None, default)
//!              or  λ·eval_teacher + (1-λ)·wdl_target              (wdl_lambda = Some(λ))
//!     where wdl_target = (game_result_from_stm_perspective − 0.5) × 1200,
//!     mapping loss/draw/win to ∓600/0/±600 on the same scale as eval_teacher.
//!     `GameResult::Unknown` CSA games (see `csa.rs`) fall back to pure
//!     eval_teacher. Typed positions records are skipped instead when WDL
//!     blending is requested, so missing provenance cannot become a default.
//!   loss = (score − teacher)²   where score = output / 64.0
//!   gradients backpropagated through ClippedReLU layers
//!   weights updated with Adam
//!
//! Mixing via a single blended teacher, rather than a two-term loss
//! `λ(x−a)² + (1−λ)(x−b)²`, is deliberate, not a shortcut: the two have
//! identical gradients (`d/dx` of the two-term loss is `2(x − (λa+(1−λ)b))`,
//! exactly the blended-teacher squared-error gradient), so blending first
//! reuses `train_position`'s existing single-teacher backprop unchanged.
//!
//! FT weights are quantised to i16 at save time; L2/out stay f32.

use std::collections::HashMap;

use sekirei_core::{
    board::Board,
    color::Color,
    eval::{NnueOutputMode, evaluate, material_score},
    movegen::{generate_legal_moves, is_in_check},
    mv::Move,
    nnue::{INPUT, L1, L2, NnueWeights, feature_index_with_king, hand_feature_index},
    piece::PieceKind,
    search::{MATE_SCORE, SearchBound, SearchConfig, SearchInfo, Searcher},
    sfen::board_to_sfen,
    tt::Tt,
};

use crate::csa::{CsaGame, GameResult};
use crate::diagnostics;

#[path = "checkpoint.rs"]
mod checkpoint;
mod gradients;
mod loss;
mod schedule;
mod stats;
mod weights;
pub(crate) use gradients::*;
pub(crate) use loss::*;
pub(crate) use schedule::*;
pub(crate) use stats::*;
pub(crate) use weights::*;

/// A single teacher-search call slower than this gets its position logged
/// (see `position_teacher_components`) -- cheap positions never pay for
/// the extra legal-move-count call, but a rare slow one leaves a concrete
/// SFEN to investigate instead of an unexplained gap in the progress log.
const SLOW_SEARCH_LOG_THRESHOLD: std::time::Duration = std::time::Duration::from_secs(5);

pub struct Trainer {
    pub weights: TrainWeights,
    pub total_loss: f64,
    pub total_count: u64,
    pub total_weight: f64,    // sum of weights (for avg_weight log)
    pub dropped_missing: u64, // positions skipped (not in scored map)
    pub lr: f32,
    /// Optional hard wall-clock limit for each cache-miss teacher search.
    /// The caller binds this value into the cache identity and resume recipe,
    /// so bounded and full-depth labels cannot be mixed silently.
    pub teacher_time_limit: Option<std::time::Duration>,
    /// Optional deterministic node limit for each cache-miss teacher search.
    pub teacher_node_limit: Option<u64>,
    /// Symmetric CP cap applied after a teacher search and before it becomes a
    /// regression target.  This is explicit run configuration rather than an
    /// implicit trainer constant so cache-backed experiments cannot silently
    /// compare different target scales.
    pub teacher_score_cap: f32,
    /// Positions-mode diagnostic: exclude mate-scale search labels rather
    /// than collapsing them into the ordinary CP regression cap.
    pub exclude_mate_labels: bool,
    /// Number of positions skipped under `exclude_mate_labels` this epoch.
    pub dropped_mate_labels: u64,
    /// Positions-mode records skipped because `--wdl-lambda` was requested
    /// but shogiesa reported an unknown or missing game result.
    pub dropped_unknown_wdl: u64,
    /// Weight given to the searched teacher target.  The remaining weight is
    /// the fixed teacher's static evaluation, which is useful when fine-
    /// tuning an imported NNUE must retain its root move ordering.
    pub search_target_weight: f32,
    /// When enabled, the NNUE predicts the correction to material rather
    /// than the complete score.  Search labels stay absolute until this
    /// boundary, which prevents teacher-cache semantics from changing.
    pub residual_material_target: bool,
    // Global (whole-network) gradient-norm clip threshold -- `None` (the
    // default) means no clipping, byte-identical to pre-clipping behavior.
    // Run-level config, not reset by `reset_epoch_stats`, same as `lr`.
    // Scales all layers' gradients down together (preserving direction)
    // when the pre-clip global norm exceeds this, applied *after* the
    // gradient-norm diagnostics above capture the unclipped value -- so
    // the diagnostic always reflects the natural distribution regardless
    // of whether clipping is active, letting a clip threshold be chosen
    // from a run's own diagnostic output.
    pub grad_clip_norm: Option<f32>,
    pub grad_clip_count: u64,
    // Per-layer clip thresholds -- independent of `grad_clip_norm` above and
    // of each other: each layer's gradient is compared against *its own*
    // norm and *its own* threshold (not the combined global norm), and only
    // that layer's gradient is scaled if it's exceeded. `None` (the default
    // for all three) means that layer is never touched. Applied *before*
    // `grad_clip_norm`'s global-norm check, so setting only `out_clip_norm`
    // (the 2026-07-15 output-only-clipping experiment) leaves FT/L2
    // completely untouched -- a real single-variable change, not global
    // clipping with FT/L2 thresholds set very high.
    pub ft_clip_norm: Option<f32>,
    pub l2_clip_norm: Option<f32>,
    pub out_clip_norm: Option<f32>,
    pub ft_clip_count: u64,
    pub l2_clip_count: u64,
    pub out_clip_count: u64,
    // Per-position output-layer gradient norm, captured unconditionally
    // (like `global_grad_norm_values`) so a per-layer clip threshold can be
    // chosen from a run's own percentile output rather than reusing
    // `grad_clip_norm`'s global-norm-derived value, which is dominated by
    // whichever layer has the largest raw scale (empirically `out` itself,
    // so the two distributions are related but not the same thing).
    pub out_grad_norm_values: Vec<f32>,
    // Mean/std of the output-layer gradient norm *after* per-layer clipping
    // is applied -- alongside `out_grad_norm_sum`/`sum_sq` above (which,
    // like the diagnostics elsewhere in this struct, stay pre-clip), this
    // pair shows how much clipping actually moved the distribution.
    pub out_grad_norm_after_sum: f64,
    pub out_grad_norm_after_sum_sq: f64,
    // Per-epoch diagnostics. These are "ever" flags over the whole epoch,
    // not a per-sample snapshot -- a dead neuron is one that never fires
    // across an entire epoch of real data, not one that happens to read
    // zero on a single sample (that's what actually distinguishes the
    // 2026-07-09 capacity-collapse bug from normal ReLU sparsity). Only
    // `train_position`'s forward pass updates these; `eval_positions`/
    // `eval_game`'s validation-only forward passes must not, since these
    // measure what training actually touched, not what validation looked
    // at. Reset every epoch by `reset_epoch_stats`.
    pub ft_ever_active: Vec<bool>,
    pub ft_ever_saturated: Vec<bool>,
    pub l2_ever_active: Vec<bool>,
    pub l2_ever_saturated: Vec<bool>,
    pub output_sum: f64,
    pub output_sum_sq: f64,
    // Frequency-based L2 diagnostics -- per-sample counts, distinct from
    // the ever-flags above (see `diagnostics.rs`'s `l2_dead_neurons` doc
    // comment for why "ever active" and "always active" are different
    // questions). `l2_values` holds every sample's raw pre-clamp L2 value
    // per neuron for percentile computation.
    //
    // ponytail: `l2_values` is O(epoch samples × L2) memory (one epoch's
    // worth of f32s); fine at this dataset's scale, switch to a streaming
    // quantile sketch if that changes.
    pub l2_zero_count: Vec<u64>,
    pub l2_sat_count: Vec<u64>,
    pub l2_sample_count: u64,
    pub l2_values: Vec<Vec<f32>>,
    // Per-position gradient-norm diagnostics, one accumulator triple per
    // layer (mean/std via sum + sum_sq, matching `output_sum`'s pattern).
    // "Layer" bundles a weight matrix with its bias (e.g. FT = `ft` +
    // `ft_bias`). Distinct from update-norm below: under Adam, a smaller
    // gradient doesn't imply a smaller applied step (√v̂ normalizes scale
    // out), so gradient norm alone can't answer "does λ just shrink the
    // gradient" -- update norm is the complementary signal for that.
    pub ft_grad_norm_sum: f64,
    pub ft_grad_norm_sum_sq: f64,
    pub l2_grad_norm_sum: f64,
    pub l2_grad_norm_sum_sq: f64,
    pub out_grad_norm_sum: f64,
    pub out_grad_norm_sum_sq: f64,
    // Global (whole-network) gradient norm, one entry per position --
    // full capture (not just sum/sum_sq) because picking a gradient-clip
    // threshold needs percentiles (p95/p99), not just a mean.
    //
    // ponytail: O(epoch samples) memory, same tradeoff as `l2_values`.
    pub global_grad_norm_values: Vec<f32>,
    // Per-position *applied* update norm per layer -- the actual step
    // Adam takes, as opposed to the raw gradient magnitude above.
    pub ft_update_norm_sum: f64,
    pub ft_update_norm_sum_sq: f64,
    pub l2_update_norm_sum: f64,
    pub l2_update_norm_sum_sq: f64,
    pub out_update_norm_sum: f64,
    pub out_update_norm_sum_sq: f64,
    // Target/prediction distribution and their relationship. `target_*`
    // is the blended teacher actually trained against (within-run
    // monitoring only -- not comparable across `wdl_lambda`). The
    // prediction-target correlation instead uses the *raw* eval component
    // (`eval_teacher_*`/`pred_eval_prod_sum`), so it stays comparable
    // across runs at different λ, matching `valid_cp_mse`'s rationale.
    pub target_sum: f64,
    pub target_sum_sq: f64,
    pub eval_teacher_sum: f64,
    pub eval_teacher_sum_sq: f64,
    pub pred_eval_prod_sum: f64,
    // Training-side CP/WDL loss components, computed against the same raw
    // components as `ValidStats` (see `position_teacher_components`) but
    // never used for the actual gradient -- purely diagnostic, so a run's
    // reported total training loss and its optimization target are
    // unchanged. Answers "is λ=0.7 a genuinely better-fitting auxiliary
    // signal, or just a smaller/smoother objective that masks a worse
    // cp fit" -- total_loss alone can't distinguish those.
    pub cp_component_sum: f64,
    pub wdl_component_sum: f64,
    pub wdl_component_count: u64,
    // CSA-path teacher-search cache counters (see `position_teacher`).
    // Reset every epoch by `reset_epoch_stats`, same as the diagnostics
    // above.
    pub cache_hits: u64,
    pub cache_misses: u64,
    // Cumulative wall-clock time spent inside real (cache-miss) teacher
    // search this epoch -- lets a caller separate "search-bound" from
    // "training-bound" wall time without a second profiling pass.
    pub search_time_ns: u64,

    // ---- Epoch-1 batch-level trace (--trace-positions) ----
    // Run-level config, not reset by `reset_epoch_stats`, same as `lr`.
    // Position-counts (since epoch start, 1-indexed by `l2_sample_count`
    // after each `train_position` call) at which to snapshot the
    // accumulators below. Empty means the feature is off -- the
    // accumulators are still maintained (cheap counters/sums), but nothing
    // is ever pushed to `trace_snapshots` and no `.trace.json` is written.
    // Requesting `0` is a harmless no-op (the first snapshot opportunity is
    // after position 1 completes) -- the pre-training state is already
    // available via the existing `--epochs 0` + `l2_saturation_probe`
    // methodology, not something this trace needs to duplicate.
    pub trace_positions: std::collections::HashSet<u64>,
    // One entry per snapshot taken so far this epoch. Reset every epoch by
    // `reset_epoch_stats`, consumed (written to `.trace.json`) by the
    // caller at epoch end, same lifecycle as `l2_values` etc.
    pub trace_snapshots: Vec<diagnostics::TraceSnapshot>,
    // Opt-in (`--trace-weights`, default off): at each `trace_positions`
    // marker, additionally clone the full raw f32 `TrainWeights` (not the
    // quantized `NnueWeights` epoch-end checkpoints use) into
    // `weight_snapshots` -- feeds the P0b forward-side Δz decomposition
    // (`docs/experiments/`'s epoch-1 zero-gradient-collapse investigation),
    // which needs FT output computed exactly as training itself computes
    // it, not through i16 quantization noise. Off by default: cloning full
    // weights (a few MB) at every trace point is real cost, unlike the
    // existing aggregate `TraceSnapshot`.
    pub weight_snapshot_trace: bool,
    pub weight_snapshots: Vec<(u64, TrainWeights)>,
    // Per-neuron accumulators for the trace, all epoch-scoped (reset in
    // `reset_epoch_stats`, never mid-epoch -- a snapshot reads these
    // cumulative-since-epoch-start, the same semantic the existing
    // epoch-end diagnostics already use for `l2_values`/`l2_zero_count`).
    //
    // `l2_weighted_input_values[o]` is `l2_values[o]` minus that sample's
    // `l2_bias[o]` -- the two terms of `L2_preactivation = FT_output ×
    // L2_weight + L2_bias` (see `train_position`), so a trace can tell
    // whether a neuron's pre-activation moved because its incoming weights
    // /FT input moved, or because its own bias moved.
    pub l2_weighted_input_values: Vec<Vec<f32>>,
    // `d_l2_acc[o]`/`d_bias[j]` (see `train_position`'s backward pass) are
    // the gradient of the loss w.r.t. that neuron's own pre-activation --
    // the most direct answer to "which wall is this neuron being pushed
    // toward this step", more direct than aggregating incoming
    // weight-gradients would be. Sum/sum-of-squares for mean/norm,
    // pos/neg counts for sign consistency (`|pos-neg|/(pos+neg)`).
    pub l2_dacc_sum: Vec<f64>,
    pub l2_dacc_sq_sum: Vec<f64>,
    pub l2_dacc_pos_count: Vec<u64>,
    pub l2_dacc_neg_count: Vec<u64>,
    pub ft_dacc_sum: Vec<f64>,
    pub ft_dacc_sq_sum: Vec<f64>,
    pub ft_dacc_pos_count: Vec<u64>,
    pub ft_dacc_neg_count: Vec<u64>,
    // Per-neuron applied-Adam-update norm, from the bias parameter only
    // (not the incoming weight rows -- L2's are dense but strided, FT's
    // are sparse over `active_features`; the bias update is already
    // exactly one element per neuron for both layers, the cheapest
    // available per-neuron signal for "how much is this neuron's
    // threshold moving").
    pub l2_bias_update_sq_sum: Vec<f64>,
    pub ft_bias_update_sq_sum: Vec<f64>,
    // FT's existing `ft_ever_active`/`ft_ever_saturated` are "ever this
    // epoch" booleans, not frequencies -- mirrors L2's
    // `l2_zero_count`/`l2_sat_count`/`l2_sample_count` so FT reaches the
    // same frequency-based granularity. "Dead" mirrors `ft_ever_active`'s
    // OR-across-perspectives convention negated (neither side fires);
    // "saturated" mirrors `ft_ever_saturated`'s OR convention directly
    // (either side saturates).
    pub ft_zero_count: Vec<u64>,
    pub ft_sat_count: Vec<u64>,
    // Norm of the concatenated 2×L1-wide FT-output vector feeding L2 for
    // each position (`relu_us`/`relu_them`) -- not per-neuron, one pair of
    // running sums for mean/std across positions processed so far.
    pub l2_input_norm_sum: f64,
    pub l2_input_norm_sq_sum: f64,
    // Mean/std of FT's own post-activation output -- pooled across both
    // perspectives and all L1 neurons (not per-neuron, layer-wide, same
    // shape as `l2_input_norm_*` above), across positions so far.
    pub ft_output_sum: f64,
    pub ft_output_sum_sq: f64,
    pub ft_output_count: u64,

    // ---- CP/WDL gradient decomposition (--cp-wdl-grad-trace) ----
    // Run-level config, not reset by `reset_epoch_stats`, same as `lr`.
    // Off by default -- `diagnostic_backward` (see its doc comment) is
    // simply never called when this is `false`, zero added cost to
    // ordinary training. Only meaningful where `wdl_target` is `Some`
    // (CSA path with `--wdl-lambda` set); positions without a WDL signal
    // are skipped for this diagnostic, same gating `wdl_component_count`
    // already uses.
    pub cp_wdl_grad_trace: bool,
    // Per-neuron L2/FT gradient accumulators, one pair per teacher signal,
    // same shape as `l2_dacc_sum`/`ft_dacc_sum` above (mean/RMS/sign-
    // consistency) but computed from `err_cp`/`err_wdl` alone instead of
    // the blended `err`. `{l2,ft}_cp_wdl_dot_sum` is the running dot
    // product between the two signals' per-position gradients -- combined
    // with `..._sq_sum` above, gives per-neuron cosine similarity
    // (`dot_sum / sqrt(cp_sq_sum * wdl_sq_sum)`) without storing full
    // per-position history.
    pub l2_cp_dacc_sum: Vec<f64>,
    pub l2_cp_dacc_sq_sum: Vec<f64>,
    pub l2_cp_dacc_pos_count: Vec<u64>,
    pub l2_cp_dacc_neg_count: Vec<u64>,
    pub l2_wdl_dacc_sum: Vec<f64>,
    pub l2_wdl_dacc_sq_sum: Vec<f64>,
    pub l2_wdl_dacc_pos_count: Vec<u64>,
    pub l2_wdl_dacc_neg_count: Vec<u64>,
    pub l2_cp_wdl_dot_sum: Vec<f64>,
    pub ft_cp_dacc_sum: Vec<f64>,
    pub ft_cp_dacc_sq_sum: Vec<f64>,
    pub ft_cp_dacc_pos_count: Vec<u64>,
    pub ft_cp_dacc_neg_count: Vec<u64>,
    pub ft_wdl_dacc_sum: Vec<f64>,
    pub ft_wdl_dacc_sq_sum: Vec<f64>,
    pub ft_wdl_dacc_pos_count: Vec<u64>,
    pub ft_wdl_dacc_neg_count: Vec<u64>,
    pub ft_cp_wdl_dot_sum: Vec<f64>,
    // Whole-layer gradient-norm mean/std, one pair per (layer, signal) --
    // same shape as `ft_grad_norm_sum`/`l2_grad_norm_sum`/
    // `out_grad_norm_sum` above, split by CP-only vs. WDL-only instead of
    // blended. Denominator for mean/std is `wdl_component_count` (already
    // tracks exactly "positions this diagnostic ran on").
    pub cp_ft_grad_norm_sum: f64,
    pub cp_ft_grad_norm_sum_sq: f64,
    pub wdl_ft_grad_norm_sum: f64,
    pub wdl_ft_grad_norm_sum_sq: f64,
    pub cp_l2_grad_norm_sum: f64,
    pub cp_l2_grad_norm_sum_sq: f64,
    pub wdl_l2_grad_norm_sum: f64,
    pub wdl_l2_grad_norm_sum_sq: f64,
    pub cp_out_grad_norm_sum: f64,
    pub cp_out_grad_norm_sum_sq: f64,
    pub wdl_out_grad_norm_sum: f64,
    pub wdl_out_grad_norm_sum_sq: f64,
    // Target/prediction/residual/dL-dOutput distributions, scoped to the
    // same wdl-having position subset the CP/WDL gradient fields above
    // already use (not the epoch-wide `eval_teacher_sum`/`output_sum`,
    // which include positions this diagnostic never touches) -- so every
    // field here is a fair, apples-to-apples comparison over the identical
    // position set. Explains *why* the CP/WDL gradient scales differ
    // (target/prediction/residual magnitude), not just that they do.
    pub cp_target_sum: f64,
    pub cp_target_sum_sq: f64,
    pub wdl_target_sum: f64,
    pub wdl_target_sum_sq: f64,
    pub prediction_sum: f64,
    pub prediction_sum_sq: f64,
    // Signed residual (score - target), distinct from `cp_component_sum`/
    // `wdl_component_sum` above, which are squared-error (MSE) sums --
    // those can't distinguish "consistently offset" from "large but
    // symmetric" error, which is exactly what motivates the gradient-scale
    // question this trace answers.
    pub cp_residual_sum: f64,
    pub cp_residual_sum_sq: f64,
    pub wdl_residual_sum: f64,
    pub wdl_residual_sum_sq: f64,
    // `d_output` (gradient of the loss w.r.t. the network's scalar output)
    // per signal -- `diagnostic_backward` already computes this internally
    // for both CP-only and WDL-only `err`, previously discarded.
    pub cp_d_output_sum: f64,
    pub cp_d_output_sum_sq: f64,
    pub wdl_d_output_sum: f64,
    pub wdl_d_output_sum_sq: f64,

    // ---- Per-sample gradient correlation trace (--sample-grad-trace) ----
    // Run-level config, not reset by `reset_epoch_stats`, same as `lr`.
    // Stage 1 of the "does epoch-1's gradient accumulate in one direction"
    // investigation (`docs/experiments/wdl_target_scale_ablation.md`'s
    // deferred next-direction note) -- records one `SampleGradRecord` per
    // position, up to this many positions per epoch, *without* changing
    // training order or applying any update the flag wouldn't otherwise
    // apply. `0` (default) means off: no records pushed, no extra compute
    // beyond the two cheap scalar `d_output` values already derivable from
    // `eval_teacher`/`wdl_target` (no full `diagnostic_backward` call
    // needed for those, unlike `--cp-wdl-grad-trace`). Reordering the
    // recorded samples offline (game-shuffled / sample-shuffled / outcome-
    // balanced) is Stage 2, done by a separate analysis script against this
    // trace's JSONL output -- this flag alone never reorders anything.
    pub sample_grad_trace_limit: u64,
    // One entry per position recorded so far this epoch. Reset every epoch
    // by `reset_epoch_stats`, consumed (written to
    // `.epochN.sample_grad.jsonl`) by the caller at epoch end.
    pub sample_grad_records: Vec<diagnostics::SampleGradRecord>,
    // Previous recorded sample's raw 32-wide `d_l2_acc` vector, for
    // `cosine_prev`. `None` for the first recorded sample of the epoch (no
    // previous vector to compare against) and after `reset_epoch_stats`.
    sample_grad_prev_d_l2_acc: Option<[f32; L2]>,
    // Running arithmetic mean of `d_l2_acc` across all recorded samples so
    // far this epoch, updated incrementally (`mean += (x - mean) / count`)
    // so no per-position history needs to be kept just for this. Reset
    // (zeroed, alongside `sample_grad_running_count`) every epoch.
    sample_grad_running_mean_d_l2_acc: [f32; L2],
    sample_grad_running_count: u64,

    // ---- Freeze diagnostic (--diagnostic-freeze-layer / --diagnostic-freeze-from-position / --diagnostic-freeze-until-position) ----
    // Run-level config, not reset by `reset_epoch_stats`, same as `lr`.
    // `None` (default) means no freezing -- byte-identical to this flag
    // never having existed. When set, the named layer's own Adam update
    // (its params *and* its `m`/`v` moments) is skipped entirely for as
    // long as `diagnostic_freeze_from_position <= l2_sample_count <=
    // diagnostic_freeze_until_position` this epoch -- a closed window, not
    // just an from-the-start cutoff (`from_position` defaults to `0`, which
    // is always `<= l2_sample_count`, so the original "freeze from the very
    // first position" behavior is exactly `from_position=0`, unchanged).
    // This is NOT stop-gradient: the ordinary backward pass above already
    // computes every layer's gradient through this layer's *current*
    // (frozen) weight values before the freeze gate is checked, so
    // upstream/downstream layers still receive a real gradient signal
    // through it -- only this layer's own parameter update is discarded.
    // A causal probe for `docs/experiments/l2_saturation_mechanism_p0.md`'s
    // correlated FT+L2 co-movement finding (which the frozen-weights Δz
    // decomposition there could show but not prove causally), not a
    // training improvement. Multiple simultaneous frozen layers are not
    // supported (single `Option`, not a set) -- not needed for the first
    // pass at isolating which single layer's movement is necessary.
    pub diagnostic_freeze_layer: Option<FreezeLayer>,
    pub diagnostic_freeze_from_position: u64,
    pub diagnostic_freeze_until_position: u64,

    // ---- Intermittent FT freeze (--diagnostic-ft-active-block / --diagnostic-ft-frozen-block) ----
    // FT-only extension of the freeze window above, for testing whether
    // *continuity* of FT updates (not just their total count) matters --
    // `l2_saturation_ft_freeze_dense_clock.md`'s intermittent-freeze
    // follow-up. Both default to `0`, meaning periodic mode is off and the
    // freeze window above behaves exactly as a plain single block (frozen
    // for its entire `[from,until]` span) -- byte-identical to these flags
    // never having existed. Only takes effect when `diagnostic_freeze_layer
    // == Some(FreezeLayer::Ft)` *and* both block lengths are nonzero; it is
    // a no-op for L2/Out freezing (periodic support is FT-only for now, not
    // needed elsewhere yet). When active, within `[from,until]` FT cycles
    // `active_block` positions of normal updates then `frozen_block`
    // positions of frozen updates, repeating from `from_position` (which is
    // always the start of an active sub-block); past `until_position` FT
    // resumes updating unconditionally, same as the plain single-window
    // case. FT's Adam `m`/`v` moments are left completely untouched during
    // each frozen sub-block (identical discipline to the plain freeze) and
    // simply resume from wherever they were once an active sub-block
    // starts again -- never reset, never decayed across a frozen sub-block.
    pub diagnostic_ft_active_block: u64,
    pub diagnostic_ft_frozen_block: u64,
    // Inverts which sub-block of the cycle above position `from_position`
    // starts in (`l2_saturation_ft_freeze_continuity.md`'s phase-paired
    // isolation follow-up): `false` (default) is today's behavior, the
    // cycle starts active. `true` starts the cycle frozen instead -- for
    // equal-length active/frozen blocks this produces the exact complement
    // pattern (every position that's active under `false` is frozen under
    // `true` and vice versa), letting a pair of otherwise-identical runs
    // cancel out which specific positions happened to be active. No-op
    // when periodic mode itself is off (either block length is `0`).
    pub diagnostic_ft_frozen_first: bool,

    // ---- Single-block FT reactivation (--diagnostic-ft-reactivate-from-position / --diagnostic-ft-reactivate-until-position) ----
    // 8-block necessity/sufficiency screen
    // (`l2_saturation_ft_freeze_phase_paired.md`'s block-localization
    // follow-up): carves out ONE additional active sub-window inside an
    // otherwise-fully-frozen `[diagnostic_freeze_from_position,
    // diagnostic_freeze_until_position]` span, for the "single-active"
    // series (freeze the whole intervention window, reactivate exactly one
    // 32-position block). Independent of the periodic active/frozen-block
    // cycling above -- both are checked, either being satisfied is enough
    // to keep FT updating. Both default to `0`, and since
    // `l2_sample_count` is always `>= 1`, the default `0..=0` range never
    // matches any real position -- byte-identical to this mechanism never
    // existing, with no separate on/off flag needed (verified by unit
    // test, not just inferred). The "single-frozen" series (freeze exactly
    // one block, active everywhere else) needs no new mechanism at all --
    // it's just the existing plain windowed freeze with `from`/`until` set
    // to that one block's bounds.
    pub diagnostic_ft_reactivate_from_position: u64,
    pub diagnostic_ft_reactivate_until_position: u64,
    // Second, independent reactivation window (`l2_saturation_ft_freeze_block_screen_stage_c.md`'s
    // B2xB7 interaction follow-up): needed to reactivate two disjoint
    // blocks at once (e.g. "B2 active AND B7 active, everything else in
    // the main window frozen") -- one window pair can't express two
    // non-adjacent active blocks. Identical semantics and byte-identical-
    // when-unset default (`0`/`0`) to the first window; the two windows
    // are OR'd together in `ft_reactivated`.
    pub diagnostic_ft_reactivate2_from_position: u64,
    pub diagnostic_ft_reactivate2_until_position: u64,

    // ---- Counterfactual CP/WDL replay (--diagnostic-replay-component / --diagnostic-replay-from-position / --diagnostic-replay-until-position) ----
    // `l2_b5_ft_unit_collapse.md`'s causal decomposition follow-up: within
    // `[diagnostic_replay_from_position, diagnostic_replay_until_position]`,
    // replace the normal blended `(teacher, weight)` pair `train_game` would
    // pass to `train_position` with just one component's contribution,
    // still scaled by its own blend coefficient (`wdl_lambda` for CP,
    // `1-wdl_lambda` for WDL) -- NOT renormalized to look like a pure-CP or
    // pure-WDL run. This is mathematically exact, not an approximation:
    // squared-error's gradient is linear in the teacher value, so training
    // against `teacher=eval_teacher` with `weight` scaled by `λ` produces
    // exactly `λ·gCP`, the same term that appears inside the normal blended
    // gradient `λ·gCP + (1-λ)·gWDL`. `diagnostic_replay_component: None`
    // (default) leaves `train_game` completely unchanged -- see
    // `Trainer::replay_override`'s doc comment for the exact override
    // logic. `from`/`until` default to `0`, and since positions are always
    // `>= 1`, the default `0..=0` range never matches -- byte-identical to
    // this mechanism never existing when `diagnostic_replay_component` is
    // left `None`, regardless of the window fields.
    pub diagnostic_replay_component: Option<ReplayComponent>,
    pub diagnostic_replay_from_position: u64,
    pub diagnostic_replay_until_position: u64,

    // ---- B5-limited one-step shadow trace (--diagnostic-shadow-trace-from-position / --diagnostic-shadow-trace-until-position / --diagnostic-shadow-trace-probe-set) ----
    // `l2_b5_cp_wdl_component_replay.md`'s open question: whether Blended's
    // deeper FT collapse over the 32-step counterfactual replay reflects
    // genuine within-step interaction or 32-step trajectory divergence.
    // Unlike `diagnostic_replay_component` (which permanently redirects the
    // real training trajectory), this NEVER mutates real training: at each
    // live position inside
    // `[diagnostic_shadow_trace_from_position, diagnostic_shadow_trace_until_position]`
    // (and only once `diagnostic_shadow_trace_probe_boards` is non-empty --
    // both must hold), `train_position` additionally branches CP-only/
    // WDL-only/Blended one-step counterfactual FT+L2 updates from a *clone*
    // of the exact pre-update weights+Adam-moments state, evaluates each
    // clone's dead-unit outcome on the fixed probe set, then discards every
    // clone -- the real backward pass and Adam update proceed completely
    // unaffected (see `train_position`'s own comment at the hook site, and
    // `shadow_trace_active_run_is_byte_identical_to_inactive` for the
    // non-perturbation proof). Left empty/`0`/`0` by default, which never
    // matches any real position (`l2_sample_count` is always `>= 1`) and
    // short-circuits on the empty probe set besides -- byte-identical to
    // this mechanism never existing.
    pub diagnostic_shadow_trace_from_position: u64,
    pub diagnostic_shadow_trace_until_position: u64,
    /// This run's own WDL blend coefficient, mirrored here because
    /// `train_position` only receives the already-blended `teacher`, not
    /// `λ` itself -- the shadow trace needs `λ`/`1-λ` to scale the CP-only/
    /// WDL-only branches so they sum exactly to the real blended gradient
    /// (see `shadow_component_grad`'s doc comment). Unused when the window
    /// above never matches.
    pub diagnostic_shadow_trace_wdl_lambda: f32,
    /// Fixed probe set (parsed once by the caller from
    /// `--diagnostic-shadow-trace-probe-set`) the shadow branches are
    /// evaluated against every window position -- empty by default, which
    /// is also this mechanism's off-switch (see above).
    pub diagnostic_shadow_trace_probe_boards: Vec<Board>,
    /// One record per window position actually visited, in training order.
    pub shadow_trace_records: Vec<diagnostics::ShadowTraceRecord>,

    // ---- Teacher-conflict masking (--diagnostic-conflict-mask) and its rate-matched control ----
    // (`l2_b5_shadow_trace.md`'s follow-up fix experiment.) At every
    // position where `wdl_target` is present and `(score - eval_teacher) *
    // (score - wdl_target) < 0` (the prediction sits strictly between the
    // two teachers -- see `ConflictMaskLayer`'s doc comment for why this
    // sign check, not gradient projection, is the correct and exact
    // mechanism), stops the targeted layer(s)' update for that position
    // only -- the ordinary forward/backward pass still runs unchanged, only
    // that layer's own Adam-applied delta becomes zero. `None` (default)
    // leaves `train_position` byte-identical to today.
    pub diagnostic_conflict_mask: Option<ConflictMaskLayer>,
    // Rate-matched control: masks FT at a *fixed, exact count* of positions
    // per epoch, chosen independent of the teacher-conflict signal (a
    // seeded, unbiased "exactly K of N" streaming selection -- see
    // `Trainer::rate_matched_should_mask`), so any improvement over Control
    // that Conflict-mask-FT shows can be checked against "did masking a
    // random subset of the same size do just as well" (simple training-
    // volume reduction) before crediting the teacher-conflict signal
    // itself. `diagnostic_rate_matched_mask_count == 0` (default) is off;
    // mutually exclusive with `diagnostic_conflict_mask` in practice (both
    // could technically be set, but no experiment in this investigation
    // does that).
    pub diagnostic_rate_matched_mask_count: u64,
    pub diagnostic_rate_matched_mask_total: u64,
    pub diagnostic_rate_matched_mask_seed: u64,
    rate_matched_remaining_needed: u64,
    rate_matched_remaining_pool: u64,
    rate_matched_rng: Lcg,
    /// Positions this epoch where the active masking mechanism (conflict-
    /// based or rate-matched) actually zeroed a targeted layer's gradient.
    pub masked_position_count: u64,
    pub conflict_group: ConflictGroupStats,
    pub nonconflict_group: ConflictGroupStats,
    /// `(is_conflict, dead_before_ft, dead_before_l2)` for the position
    /// currently mid-`train_position`, captured before the real Adam
    /// update runs, consumed right after it -- carries state across the
    /// gap since "dead after" needs the *post-update* weights.
    pending_conflict_dead_before: Option<(bool, u64, u64)>,

    searcher: Searcher,
}

impl Trainer {
    pub fn new(seed: u64, l2_bias_init: f32) -> Self {
        let tt = Tt::new(4); // Tt::new returns Arc<Tt>
        Trainer {
            weights: TrainWeights::new_seeded(seed, l2_bias_init),
            total_loss: 0.0,
            total_count: 0,
            total_weight: 0.0,
            dropped_missing: 0,
            lr: 0.001,
            teacher_time_limit: None,
            teacher_node_limit: None,
            teacher_score_cap: 600.0,
            exclude_mate_labels: false,
            dropped_mate_labels: 0,
            dropped_unknown_wdl: 0,
            search_target_weight: 1.0,
            residual_material_target: false,
            grad_clip_norm: None,
            grad_clip_count: 0,
            ft_clip_norm: None,
            l2_clip_norm: None,
            out_clip_norm: None,
            ft_clip_count: 0,
            l2_clip_count: 0,
            out_clip_count: 0,
            out_grad_norm_values: Vec::new(),
            out_grad_norm_after_sum: 0.0,
            out_grad_norm_after_sum_sq: 0.0,
            ft_ever_active: vec![false; L1],
            ft_ever_saturated: vec![false; L1],
            l2_ever_active: vec![false; L2],
            l2_ever_saturated: vec![false; L2],
            output_sum: 0.0,
            output_sum_sq: 0.0,
            l2_zero_count: vec![0; L2],
            l2_sat_count: vec![0; L2],
            l2_sample_count: 0,
            l2_values: vec![Vec::new(); L2],
            ft_grad_norm_sum: 0.0,
            ft_grad_norm_sum_sq: 0.0,
            l2_grad_norm_sum: 0.0,
            l2_grad_norm_sum_sq: 0.0,
            out_grad_norm_sum: 0.0,
            out_grad_norm_sum_sq: 0.0,
            global_grad_norm_values: Vec::new(),
            ft_update_norm_sum: 0.0,
            ft_update_norm_sum_sq: 0.0,
            l2_update_norm_sum: 0.0,
            l2_update_norm_sum_sq: 0.0,
            out_update_norm_sum: 0.0,
            out_update_norm_sum_sq: 0.0,
            target_sum: 0.0,
            target_sum_sq: 0.0,
            eval_teacher_sum: 0.0,
            eval_teacher_sum_sq: 0.0,
            pred_eval_prod_sum: 0.0,
            cp_component_sum: 0.0,
            wdl_component_sum: 0.0,
            wdl_component_count: 0,
            cache_hits: 0,
            cache_misses: 0,
            search_time_ns: 0,
            trace_positions: std::collections::HashSet::new(),
            trace_snapshots: Vec::new(),
            weight_snapshot_trace: false,
            weight_snapshots: Vec::new(),
            l2_weighted_input_values: vec![Vec::new(); L2],
            l2_dacc_sum: vec![0.0; L2],
            l2_dacc_sq_sum: vec![0.0; L2],
            l2_dacc_pos_count: vec![0; L2],
            l2_dacc_neg_count: vec![0; L2],
            ft_dacc_sum: vec![0.0; L1],
            ft_dacc_sq_sum: vec![0.0; L1],
            ft_dacc_pos_count: vec![0; L1],
            ft_dacc_neg_count: vec![0; L1],
            l2_bias_update_sq_sum: vec![0.0; L2],
            ft_bias_update_sq_sum: vec![0.0; L1],
            ft_zero_count: vec![0; L1],
            ft_sat_count: vec![0; L1],
            l2_input_norm_sum: 0.0,
            l2_input_norm_sq_sum: 0.0,
            ft_output_sum: 0.0,
            ft_output_sum_sq: 0.0,
            ft_output_count: 0,
            cp_wdl_grad_trace: false,
            l2_cp_dacc_sum: vec![0.0; L2],
            l2_cp_dacc_sq_sum: vec![0.0; L2],
            l2_cp_dacc_pos_count: vec![0; L2],
            l2_cp_dacc_neg_count: vec![0; L2],
            l2_wdl_dacc_sum: vec![0.0; L2],
            l2_wdl_dacc_sq_sum: vec![0.0; L2],
            l2_wdl_dacc_pos_count: vec![0; L2],
            l2_wdl_dacc_neg_count: vec![0; L2],
            l2_cp_wdl_dot_sum: vec![0.0; L2],
            ft_cp_dacc_sum: vec![0.0; L1],
            ft_cp_dacc_sq_sum: vec![0.0; L1],
            ft_cp_dacc_pos_count: vec![0; L1],
            ft_cp_dacc_neg_count: vec![0; L1],
            ft_wdl_dacc_sum: vec![0.0; L1],
            ft_wdl_dacc_sq_sum: vec![0.0; L1],
            ft_wdl_dacc_pos_count: vec![0; L1],
            ft_wdl_dacc_neg_count: vec![0; L1],
            ft_cp_wdl_dot_sum: vec![0.0; L1],
            cp_ft_grad_norm_sum: 0.0,
            cp_ft_grad_norm_sum_sq: 0.0,
            wdl_ft_grad_norm_sum: 0.0,
            wdl_ft_grad_norm_sum_sq: 0.0,
            cp_l2_grad_norm_sum: 0.0,
            cp_l2_grad_norm_sum_sq: 0.0,
            wdl_l2_grad_norm_sum: 0.0,
            wdl_l2_grad_norm_sum_sq: 0.0,
            cp_out_grad_norm_sum: 0.0,
            cp_out_grad_norm_sum_sq: 0.0,
            wdl_out_grad_norm_sum: 0.0,
            wdl_out_grad_norm_sum_sq: 0.0,
            cp_target_sum: 0.0,
            cp_target_sum_sq: 0.0,
            wdl_target_sum: 0.0,
            wdl_target_sum_sq: 0.0,
            prediction_sum: 0.0,
            prediction_sum_sq: 0.0,
            cp_residual_sum: 0.0,
            cp_residual_sum_sq: 0.0,
            wdl_residual_sum: 0.0,
            wdl_residual_sum_sq: 0.0,
            cp_d_output_sum: 0.0,
            cp_d_output_sum_sq: 0.0,
            wdl_d_output_sum: 0.0,
            wdl_d_output_sum_sq: 0.0,
            sample_grad_trace_limit: 0,
            sample_grad_records: Vec::new(),
            sample_grad_prev_d_l2_acc: None,
            sample_grad_running_mean_d_l2_acc: [0.0; L2],
            sample_grad_running_count: 0,
            diagnostic_freeze_layer: None,
            diagnostic_freeze_from_position: 0,
            diagnostic_freeze_until_position: 0,
            diagnostic_ft_active_block: 0,
            diagnostic_ft_frozen_block: 0,
            diagnostic_ft_frozen_first: false,
            diagnostic_ft_reactivate_from_position: 0,
            diagnostic_ft_reactivate_until_position: 0,
            diagnostic_ft_reactivate2_from_position: 0,
            diagnostic_ft_reactivate2_until_position: 0,
            diagnostic_replay_component: None,
            diagnostic_replay_from_position: 0,
            diagnostic_replay_until_position: 0,
            diagnostic_shadow_trace_from_position: 0,
            diagnostic_shadow_trace_until_position: 0,
            diagnostic_shadow_trace_wdl_lambda: 0.0,
            diagnostic_shadow_trace_probe_boards: Vec::new(),
            shadow_trace_records: Vec::new(),
            diagnostic_conflict_mask: None,
            diagnostic_rate_matched_mask_count: 0,
            diagnostic_rate_matched_mask_total: 0,
            diagnostic_rate_matched_mask_seed: 0,
            rate_matched_remaining_needed: 0,
            rate_matched_remaining_pool: 0,
            rate_matched_rng: Lcg(0),
            masked_position_count: 0,
            conflict_group: ConflictGroupStats::default(),
            nonconflict_group: ConflictGroupStats::default(),
            pending_conflict_dead_before: None,
            searcher: Searcher::new(tt),
        }
    }

    /// Select the target meaning before training or validation.  This is a
    /// run-level setting and is included in the caller's resume fingerprint
    /// and metadata.
    pub fn set_residual_material_target(&mut self, enabled: bool) {
        self.residual_material_target = enabled;
    }

    #[inline]
    fn capped_teacher_score(&self, score_cp: i32) -> f32 {
        (score_cp as f32).clamp(-self.teacher_score_cap, self.teacher_score_cap)
    }

    #[inline]
    fn excludes_mate_label(&self, score_cp: i32) -> bool {
        self.exclude_mate_labels && score_cp.abs() >= MATE_SCORE - 1_000
    }

    #[inline]
    fn target_from_absolute(&self, board: &Board, absolute: f32) -> f32 {
        if self.residual_material_target {
            absolute - material_score(board) as f32
        } else {
            absolute
        }
    }

    /// Blend a bounded search label with the process-global fixed NNUE
    /// teacher, which `configure_teacher` loads before the trainer starts.
    /// `search_target_weight == 1.0` is byte-for-byte the legacy target.
    #[inline]
    fn target_from_search_teacher(&self, board: &Board, search_absolute: f32) -> f32 {
        let searched = self.target_from_absolute(board, search_absolute);
        if self.search_target_weight >= 1.0 {
            return searched;
        }
        let static_target = self.target_from_absolute(board, evaluate(board) as f32);
        blend_search_target(self.search_target_weight, searched, static_target)
    }

    /// Train on a slice of PositionSamples (from shogiesa positions.jsonl).
    /// `teacher_cache`: sfen → score_cp; cache hits skip search entirely.
    /// `new_entries`: receives (sfen, score_cp) for each search actually run (cache miss).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn train_positions(
        &mut self,
        samples: &[crate::positions::PositionSample],
        label_depth: u32,
        scored: &HashMap<String, f32>,
        stability_weighted: bool,
        phase_weights: &HashMap<String, f32>,
        side_weights: &HashMap<String, f32>,
        teacher_cache: &HashMap<String, i32>,
        new_entries: &mut Vec<(String, i32)>,
        wdl_lambda: Option<f32>,
        wdl_target_scale: f32,
    ) {
        self.train_position_iter(
            samples.iter().cloned().map(Ok),
            label_depth,
            scored,
            stability_weighted,
            phase_weights,
            side_weights,
            teacher_cache,
            new_entries,
            wdl_lambda,
            wdl_target_scale,
        )
        .expect("in-memory position iteration is infallible");
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_position_iter(
        &mut self,
        samples: impl IntoIterator<Item = Result<crate::positions::PositionSample, String>>,
        label_depth: u32,
        scored: &HashMap<String, f32>,
        stability_weighted: bool,
        phase_weights: &HashMap<String, f32>,
        side_weights: &HashMap<String, f32>,
        teacher_cache: &HashMap<String, i32>,
        new_entries: &mut Vec<(String, i32)>,
        wdl_lambda: Option<f32>,
        wdl_target_scale: f32,
    ) -> Result<(), String> {
        for sample in samples {
            let sample = sample?;
            let absolute_wdl_target = wdl_target_cp(
                sample.game_result,
                sample.board.side_to_move,
                wdl_target_scale,
            );
            if wdl_lambda.is_some() && absolute_wdl_target.is_none() {
                self.dropped_unknown_wdl += 1;
                continue;
            }
            let sfen = sekirei_core::sfen::board_to_sfen(&sample.board);
            let stability = if scored.is_empty() {
                1.0f32
            } else {
                match scored.get(&sfen) {
                    Some(&s) => {
                        if stability_weighted {
                            s
                        } else {
                            1.0
                        }
                    }
                    None => {
                        self.dropped_missing += 1;
                        continue;
                    }
                }
            };
            let phase_w = phase_weights.get(&sample.phase).copied().unwrap_or(1.0);
            let side_w = side_weights
                .get(&sample.side_to_move)
                .copied()
                .unwrap_or(1.0);
            let weight = stability * phase_w * side_w;

            let score_cp = if let Some(&cp) = teacher_cache.get(&sfen) {
                cp
            } else {
                let config = SearchConfig {
                    max_depth: label_depth,
                    time_limit: self.teacher_time_limit,
                    node_limit: self.teacher_node_limit,
                    soft_limit: None,
                    multi_pv: 1,
                };
                let mut b = sample.board.clone();
                // Positions JSONL is a training-label path, not an
                // interactive move-selection path.  Match the CSA path's
                // bounded teacher search so the root-only mate safety filter
                // cannot consume a small node budget before one iteration is
                // completed.
                let cp = completed_teacher_score(
                    self.searcher.search_for_teacher(&mut b, config),
                    &sfen,
                );
                new_entries.push((sfen, cp));
                cp
            };
            if self.excludes_mate_label(score_cp) {
                self.dropped_mate_labels += 1;
                continue;
            }
            let absolute_teacher = self.capped_teacher_score(score_cp);
            let eval_teacher = self.target_from_search_teacher(&sample.board, absolute_teacher);
            let wdl_target =
                absolute_wdl_target.map(|target| self.target_from_absolute(&sample.board, target));
            let teacher = match (wdl_lambda, wdl_target) {
                (Some(lambda), Some(wdl_target)) => {
                    lambda * eval_teacher + (1.0 - lambda) * wdl_target
                }
                _ => eval_teacher,
            };
            self.train_position(
                &sample.board,
                teacher,
                weight,
                eval_teacher,
                wdl_target,
                0,
                sample.game_result,
            );
        }
        Ok(())
    }

    /// Forward-only pass for validation loss (no weight updates).
    /// Returns the raw and weighted losses plus the same output/CP/WDL
    /// statistics used by CSA validation. Unknown or missing shogiesa game
    /// outcomes are excluded when WDL blending is enabled.
    /// `loss_raw` = plain MSE; `loss_weighted` = MSE weighted by phase/side multipliers.
    /// Teacher scores are looked up in `teacher_cache` first, same as
    /// `train_positions` — without this, validation re-ran a real
    /// label-depth search on every sample on every epoch, even when the
    /// cache already had every score (this was the actual cause of a
    /// training run taking ~15 min/epoch on a fully-cached 10k dataset).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn eval_positions(
        &mut self,
        samples: &[crate::positions::PositionSample],
        label_depth: u32,
        phase_weights: &HashMap<String, f32>,
        side_weights: &HashMap<String, f32>,
        teacher_cache: &HashMap<String, i32>,
        new_entries: &mut Vec<(String, i32)>,
        wdl_lambda: Option<f32>,
        wdl_target_scale: f32,
    ) -> (f64, f64, ValidStats) {
        self.eval_position_iter(
            samples.iter().cloned().map(Ok),
            label_depth,
            phase_weights,
            side_weights,
            teacher_cache,
            new_entries,
            wdl_lambda,
            wdl_target_scale,
        )
        .expect("in-memory position iteration is infallible")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_position_iter(
        &mut self,
        samples: impl IntoIterator<Item = Result<crate::positions::PositionSample, String>>,
        label_depth: u32,
        phase_weights: &HashMap<String, f32>,
        side_weights: &HashMap<String, f32>,
        teacher_cache: &HashMap<String, i32>,
        new_entries: &mut Vec<(String, i32)>,
        wdl_lambda: Option<f32>,
        wdl_target_scale: f32,
    ) -> Result<(f64, f64, ValidStats), String> {
        let mut loss_raw = 0.0f64;
        let mut loss_weighted = 0.0f64;
        let mut total_w = 0.0f64;
        let mut stats = ValidStats::default();
        for sample in samples {
            let sample = sample?;
            let absolute_wdl_target = wdl_target_cp(
                sample.game_result,
                sample.board.side_to_move,
                wdl_target_scale,
            );
            if wdl_lambda.is_some() && absolute_wdl_target.is_none() {
                self.dropped_unknown_wdl += 1;
                continue;
            }
            let sfen = sekirei_core::sfen::board_to_sfen(&sample.board);
            let teacher_cp = if let Some(&cp) = teacher_cache.get(&sfen) {
                cp
            } else {
                let config = SearchConfig {
                    max_depth: label_depth,
                    time_limit: self.teacher_time_limit,
                    node_limit: self.teacher_node_limit,
                    soft_limit: None,
                    multi_pv: 1,
                };
                let mut b = sample.board.clone();
                // Keep validation on exactly the same teacher-search route
                // as train_positions.  Otherwise cached labels and cache
                // misses would measure different objectives.
                let cp = completed_teacher_score(
                    self.searcher.search_for_teacher(&mut b, config),
                    &sfen,
                );
                new_entries.push((sfen, cp));
                cp
            };
            if self.excludes_mate_label(teacher_cp) {
                self.dropped_mate_labels += 1;
                continue;
            }
            let absolute_teacher = self.capped_teacher_score(teacher_cp);
            let eval_teacher = self.target_from_search_teacher(&sample.board, absolute_teacher);
            let wdl_target =
                absolute_wdl_target.map(|target| self.target_from_absolute(&sample.board, target));
            let teacher = match (wdl_lambda, wdl_target) {
                (Some(lambda), Some(wdl_target)) => {
                    lambda * eval_teacher + (1.0 - lambda) * wdl_target
                }
                _ => eval_teacher,
            };
            let score = self.forward(&sample.board);
            let err2 = ((score - teacher) * (score - teacher)) as f64;
            loss_raw += err2;
            stats.loss_sum += err2;
            let cp_error = score - eval_teacher;
            stats.cp_mse_sum += (cp_error * cp_error) as f64;
            if let Some(wdl_target) = wdl_target {
                let wdl_error = score - wdl_target;
                stats.wdl_loss_sum += (wdl_error * wdl_error) as f64;
                stats.wdl_count += 1;
                let predicted = ((score / wdl_target_scale) as f64 + 0.5).clamp(0.0, 1.0);
                let actual = ((wdl_target / wdl_target_scale) as f64 + 0.5).clamp(0.0, 1.0);
                let bucket = ((predicted * CALIBRATION_BUCKETS as f64) as usize)
                    .min(CALIBRATION_BUCKETS - 1);
                stats.calibration_bucket_count[bucket] += 1;
                stats.calibration_bucket_predicted_sum[bucket] += predicted;
                stats.calibration_bucket_actual_sum[bucket] += actual;
            }
            stats.output_sum += score as f64;
            stats.output_sum_sq += (score * score) as f64;
            stats.output_min = stats.output_min.min(score);
            stats.output_max = stats.output_max.max(score);
            let w = phase_weights.get(&sample.phase).copied().unwrap_or(1.0)
                * side_weights
                    .get(&sample.side_to_move)
                    .copied()
                    .unwrap_or(1.0);
            loss_weighted += w as f64 * err2;
            total_w += w as f64;
            stats.count += 1;
        }
        let raw = if stats.count > 0 {
            loss_raw / stats.count as f64
        } else {
            0.0
        };
        let weighted = if total_w > 0.0 {
            loss_weighted / total_w
        } else {
            0.0
        };
        Ok((raw, weighted, stats))
    }

    /// Computes the teacher target for a single position: a clamped
    /// search eval, optionally blended with the game's own WDL result.
    /// Shared by `train_game` (updates weights) and `eval_game`
    /// (validation-only) so both measure against the exact same
    /// objective -- routing validation through a pure-eval-only path
    /// (like `eval_positions`) would silently validate against a
    /// different target than the one being trained whenever `wdl_lambda`
    /// is set, since `eval_positions` never blends in a WDL term.
    ///
    /// `cache` maps sfen -> raw search score (pre-clamp, pre-WDL-blend),
    /// mirroring `train_positions`/`eval_positions`'s `teacher_cache`. Only
    /// `eval_teacher` is cached, not any blended result: the same position
    /// can recur in different games with different results, so the WDL
    /// term is always recomputed from this call's own `result`/
    /// side-to-move. Without this, every epoch re-ran a real label-depth
    /// search on every sampled position -- the exact bug `eval_positions`'s
    /// doc comment describes already being fixed once on the positions path.
    ///
    /// Returns the two raw components a caller blends into its own teacher
    /// (`train_game`/`eval_game` both do this inline, rather than through a
    /// shared blending helper, so the raw components are available to pass
    /// through for diagnostics/common cross-`wdl_lambda` metrics): the
    /// clamped search eval (always present) and the WDL game-outcome target
    /// (`None` for `GameResult::Unknown`, which carries no result signal).
    fn position_teacher_components(
        &mut self,
        board: &mut Board,
        result: GameResult,
        label_depth: u32,
        cache: &mut HashMap<String, i32>,
        wdl_target_scale: f32,
    ) -> (f32, Option<f32>) {
        let sfen = board_to_sfen(board);
        let score_cp = if let Some(&cp) = cache.get(&sfen) {
            self.cache_hits += 1;
            cp
        } else {
            self.cache_misses += 1;
            let config = SearchConfig {
                max_depth: label_depth,
                time_limit: self.teacher_time_limit,
                node_limit: self.teacher_node_limit,
                soft_limit: None,
                multi_pv: 1,
            };
            let search_start = std::time::Instant::now();
            let info = self.searcher.search_for_teacher(board, config);
            let search_elapsed = search_start.elapsed();
            self.search_time_ns += search_elapsed.as_nanos() as u64;
            // A search this slow is rare enough that the extra
            // generate_legal_moves() call (board-mutating legality checks,
            // not free) is negligible -- this line exists so a future long
            // cold-cache run has a concrete position to investigate instead
            // of an unexplained multi-minute gap in the progress heartbeat.
            if search_elapsed >= SLOW_SEARCH_LOG_THRESHOLD {
                let legal_move_count = generate_legal_moves(board).len();
                eprintln!(
                    "  slow search: {:.1}s  depth={}  nodes={}  stm={:?}  legal_moves={legal_move_count}  sfen={sfen}",
                    search_elapsed.as_secs_f64(),
                    info.depth,
                    info.nodes,
                    board.side_to_move,
                );
            }
            let cp = info.score;
            cache.insert(sfen, cp);
            cp
        };
        let eval_teacher = self.capped_teacher_score(score_cp);
        (
            eval_teacher,
            wdl_target_cp(result, board.side_to_move, wdl_target_scale),
        )
    }

    /// Train on a single game.  Samples every `sample_every` plies.
    /// `wdl_lambda`: `None` trains on `eval_teacher` alone (default,
    /// backward-compatible). `Some(λ)` blends in the game's own result from
    /// each sampled position's side-to-move perspective, skipping the blend
    /// (falling back to pure eval) for `GameResult::Unknown` games, since
    /// there's no result signal to mix in for those (see `csa.rs`).
    /// `game_id`: the game's stable index into the caller's game list
    /// (e.g. its position in `games: Vec<CsaGame>`, independent of
    /// `--shuffle-seed`'s epoch-order permutation) -- diagnostic-only,
    /// threaded through to `--sample-grad-trace`'s `SampleGradRecord`
    /// alone, never affects training.
    /// Diagnostic-only counterfactual replay override for `train_game`: when
    /// `diagnostic_replay_component` is set and `position` (the 1-indexed
    /// `l2_sample_count` this position is about to become) falls inside
    /// `[diagnostic_replay_from_position, diagnostic_replay_until_position]`,
    /// returns `(component_teacher, component_weight)` in place of the
    /// normal blended `(teacher, weight)` -- see the field's doc comment for
    /// why scaling `weight` by `λ`/`1-λ` (rather than renormalizing to `1.0`)
    /// is the mathematically exact way to isolate one component's
    /// contribution to the blended gradient. Falls through to
    /// `(default_teacher, weight)` unchanged whenever the replay mechanism
    /// is off, out of window, or `wdl_target` is unavailable this position.
    fn replay_override(
        &self,
        position: u64,
        wdl_lambda: Option<f32>,
        eval_teacher: f32,
        wdl_target: Option<f32>,
        weight: f32,
        default_teacher: f32,
    ) -> (f32, f32) {
        let (Some(component), Some(lambda), Some(wdl_target)) =
            (self.diagnostic_replay_component, wdl_lambda, wdl_target)
        else {
            return (default_teacher, weight);
        };
        if position < self.diagnostic_replay_from_position
            || position > self.diagnostic_replay_until_position
        {
            return (default_teacher, weight);
        }
        match component {
            ReplayComponent::Cp => (eval_teacher, weight * lambda),
            ReplayComponent::Wdl => (wdl_target, weight * (1.0 - lambda)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_game(
        &mut self,
        game_id: u64,
        game: &CsaGame,
        sample_every: usize,
        quiet: bool,
        min_ply: usize,
        label_depth: u32,
        scored: &HashMap<String, f32>,
        stability_weighted: bool,
        wdl_lambda: Option<f32>,
        wdl_target_scale: f32,
        cache: &mut HashMap<String, i32>,
    ) {
        let mut board = game.initial_board.clone();

        for (ply, &mv) in game.moves.iter().enumerate() {
            if ply < min_ply || ply % sample_every != 0 {
                board.do_move(mv);
                continue;
            }

            if quiet {
                // skip positions in check (tactically unstable)
                if is_in_check(&board, board.side_to_move) {
                    board.do_move(mv);
                    continue;
                }
                // skip if next move is a capture (tactically unstable)
                if board.piece_at(mv.to).is_some() {
                    board.do_move(mv);
                    continue;
                }
            }

            // quietset filter / weighting
            let weight = if scored.is_empty() {
                1.0f32
            } else {
                let sfen = board_to_sfen(&board);
                match scored.get(&sfen) {
                    Some(&s) => {
                        if stability_weighted {
                            s
                        } else {
                            1.0
                        }
                    }
                    None => {
                        self.dropped_missing += 1;
                        board.do_move(mv);
                        continue; // not in keep set
                    }
                }
            };

            // Call `position_teacher_components` directly (rather than the
            // `position_teacher` convenience wrapper) so the raw components
            // are available to thread into `train_position` for diagnostics
            // -- mirrors `eval_game`'s pattern below.
            let (absolute_eval_teacher, wdl_target) = self.position_teacher_components(
                &mut board,
                game.result,
                label_depth,
                cache,
                wdl_target_scale,
            );
            let eval_teacher = self.target_from_search_teacher(&board, absolute_eval_teacher);
            let wdl_target = wdl_target.map(|target| self.target_from_absolute(&board, target));
            let teacher = match (wdl_lambda, wdl_target) {
                (Some(lambda), Some(wdl_target)) => {
                    lambda * eval_teacher + (1.0 - lambda) * wdl_target
                }
                _ => eval_teacher,
            };
            let (teacher, weight) = self.replay_override(
                self.l2_sample_count + 1,
                wdl_lambda,
                eval_teacher,
                wdl_target,
                weight,
                teacher,
            );
            self.train_position(
                &board,
                teacher,
                weight,
                eval_teacher,
                wdl_target,
                game_id,
                game.result,
            );

            board.do_move(mv);
        }
    }

    /// Forward-only pass over a single game for validation loss (no
    /// weight updates, no epoch-stat/diagnostic-counter mutation --
    /// validation measures what training touched, not what validation
    /// itself looked at). Mirrors `train_game`'s replay/sample loop.
    ///
    /// Returns `ValidStats`, not just `(loss_sum, count)`: alongside the
    /// run's own `wdl_lambda`-blended loss, it also accumulates `cp_mse`
    /// (vs. the raw search eval) and `wdl_loss` (vs. the raw game-outcome
    /// target) unconditionally -- the common yardstick that lets runs with
    /// different `wdl_lambda` be compared on the same scale (see
    /// `position_teacher_components`'s doc comment). Free to compute: both
    /// raw components are already produced by the single cached lookup.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_game(
        &mut self,
        game: &CsaGame,
        sample_every: usize,
        quiet: bool,
        min_ply: usize,
        label_depth: u32,
        wdl_lambda: Option<f32>,
        wdl_target_scale: f32,
        cache: &mut HashMap<String, i32>,
    ) -> ValidStats {
        let mut board = game.initial_board.clone();
        let mut stats = ValidStats::default();

        for (ply, &mv) in game.moves.iter().enumerate() {
            if ply < min_ply || ply % sample_every != 0 {
                board.do_move(mv);
                continue;
            }
            if quiet {
                if is_in_check(&board, board.side_to_move) {
                    board.do_move(mv);
                    continue;
                }
                if board.piece_at(mv.to).is_some() {
                    board.do_move(mv);
                    continue;
                }
            }

            let (absolute_eval_teacher, wdl_target) = self.position_teacher_components(
                &mut board,
                game.result,
                label_depth,
                cache,
                wdl_target_scale,
            );
            let eval_teacher = self.target_from_search_teacher(&board, absolute_eval_teacher);
            let wdl_target = wdl_target.map(|target| self.target_from_absolute(&board, target));
            let teacher = match (wdl_lambda, wdl_target) {
                (Some(lambda), Some(wdl_target)) => {
                    lambda * eval_teacher + (1.0 - lambda) * wdl_target
                }
                _ => eval_teacher,
            };
            let score = self.forward(&board);

            let err = (score - teacher) as f64;
            stats.loss_sum += err * err;
            stats.count += 1;

            let cp_err = (score - eval_teacher) as f64;
            stats.cp_mse_sum += cp_err * cp_err;

            if let Some(wdl_target) = wdl_target {
                let wdl_err = (score - wdl_target) as f64;
                stats.wdl_loss_sum += wdl_err * wdl_err;
                stats.wdl_count += 1;
                let predicted = ((score / wdl_target_scale) as f64 + 0.5).clamp(0.0, 1.0);
                let actual = ((wdl_target / wdl_target_scale) as f64 + 0.5).clamp(0.0, 1.0);
                let bucket = ((predicted * CALIBRATION_BUCKETS as f64) as usize)
                    .min(CALIBRATION_BUCKETS - 1);
                stats.calibration_bucket_count[bucket] += 1;
                stats.calibration_bucket_predicted_sum[bucket] += predicted;
                stats.calibration_bucket_actual_sum[bucket] += actual;
            }

            stats.output_sum += score as f64;
            stats.output_sum_sq += (score as f64) * (score as f64);
            stats.output_min = stats.output_min.min(score);
            stats.output_max = stats.output_max.max(score);

            board.do_move(mv);
        }

        stats
    }

    /// Forward pass only — returns score without any weight update.
    fn forward(&self, board: &Board) -> f32 {
        let stm = board.side_to_move;
        let w = &self.weights;
        let mut acc_us = w.ft_bias.clone();
        let mut acc_them = acc_us.clone();
        for feat in &active_features(board, stm) {
            let base = feat * L1;
            for j in 0..L1 {
                acc_us[j] += w.ft[base + j];
            }
        }
        for feat in &active_features(board, stm.flip()) {
            let base = feat * L1;
            for j in 0..L1 {
                acc_them[j] += w.ft[base + j];
            }
        }
        let relu_us: Vec<f32> = acc_us.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        let relu_them: Vec<f32> = acc_them.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        let mut l2_acc = w.l2_bias.clone();
        for j in 0..L1 {
            let base_us = j * L2;
            let base_them = (L1 + j) * L2;
            for o in 0..L2 {
                l2_acc[o] += relu_us[j] * w.l2[base_us + o];
                l2_acc[o] += relu_them[j] * w.l2[base_them + o];
            }
        }
        let relu_l2: Vec<f32> = l2_acc.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        let mut output = w.out_bias;
        for o in 0..L2 {
            output += relu_l2[o] * w.out[o];
        }
        output / 64.0
    }

    /// Batch ranking updates average full pairwise gradients over the supplied
    /// pairs and make one Adam step.  This preserves simultaneous child
    /// gradients within each pair while avoiding a dense `INPUT × L1` Adam
    /// scan for every individual pair.
    pub fn train_ranking_batch(
        &mut self,
        pairs: &[(Board, Move, Move)],
        output_mode: NnueOutputMode,
    ) -> f32 {
        assert!(!pairs.is_empty(), "ranking batch must not be empty");
        let mut gradient = FullGradient::zero();
        let mut total_loss = 0.0;
        for (parent, higher, lower) in pairs {
            assert_ne!(higher, lower, "ranking pair requires distinct moves");
            let mut high_board = parent.clone();
            high_board.do_move(*higher);
            let mut low_board = parent.clone();
            low_board.do_move(*lower);
            let high_cache = forward_cache(&self.weights, &high_board);
            let low_cache = forward_cache(&self.weights, &low_board);
            let (loss, high_parent_derivative, low_parent_derivative) =
                pairwise_logistic_loss_and_gradient(
                    ranking_parent_score(
                        high_cache.score,
                        material_score(&high_board),
                        output_mode,
                    ),
                    ranking_parent_score(low_cache.score, material_score(&low_board), output_mode),
                );
            total_loss += loss;
            accumulate_full_backward(
                &self.weights,
                &high_cache,
                -high_parent_derivative,
                &mut gradient,
            );
            accumulate_full_backward(
                &self.weights,
                &low_cache,
                -low_parent_derivative,
                &mut gradient,
            );
        }
        gradient.scale(1.0 / pairs.len() as f32);
        self.apply_ranking_gradient(&mut gradient);
        total_loss / pairs.len() as f32
    }

    /// Weighted variant of [`Self::train_ranking_batch`]. Every pair keeps its
    /// two child gradients simultaneous; weights only change the contribution
    /// of complete pairs before the one Adam step. This is used for explicit
    /// teacher-confidence experiments, never to synthesize a mate centipawn.
    pub fn train_ranking_batch_weighted(
        &mut self,
        pairs: &[(Board, Move, Move, f32)],
        output_mode: NnueOutputMode,
    ) -> f32 {
        assert!(!pairs.is_empty(), "ranking batch must not be empty");
        let mut gradient = FullGradient::zero();
        let mut total_loss = 0.0;
        let mut total_weight = 0.0;
        for (parent, higher, lower, weight) in pairs {
            assert_ne!(higher, lower, "ranking pair requires distinct moves");
            assert!(
                weight.is_finite() && *weight > 0.0,
                "ranking pair weight must be positive"
            );
            let mut high_board = parent.clone();
            high_board.do_move(*higher);
            let mut low_board = parent.clone();
            low_board.do_move(*lower);
            let high_cache = forward_cache(&self.weights, &high_board);
            let low_cache = forward_cache(&self.weights, &low_board);
            let (loss, high_parent_derivative, low_parent_derivative) =
                pairwise_logistic_loss_and_gradient(
                    ranking_parent_score(
                        high_cache.score,
                        material_score(&high_board),
                        output_mode,
                    ),
                    ranking_parent_score(low_cache.score, material_score(&low_board), output_mode),
                );
            total_loss += loss * *weight;
            total_weight += *weight;
            accumulate_full_backward(
                &self.weights,
                &high_cache,
                -high_parent_derivative * *weight,
                &mut gradient,
            );
            accumulate_full_backward(
                &self.weights,
                &low_cache,
                -low_parent_derivative * *weight,
                &mut gradient,
            );
        }
        gradient.scale(1.0 / total_weight);
        self.apply_ranking_gradient(&mut gradient);
        total_loss / total_weight
    }

    /// One parent-balanced listwise update.  Teacher scores may use an
    /// arbitrary additive offset; only their softmax distribution matters.
    pub fn train_listwise_parent(
        &mut self,
        parent: &Board,
        choices: &[(Move, f32)],
        output_mode: NnueOutputMode,
        temperature_cp: f32,
    ) -> f32 {
        assert!(
            choices.len() >= 2,
            "listwise parent needs at least two moves"
        );
        let mut caches = Vec::with_capacity(choices.len());
        let mut model_scores = Vec::with_capacity(choices.len());
        let mut teacher_scores = Vec::with_capacity(choices.len());
        for &(mv, teacher_score) in choices {
            let mut child = parent.clone();
            child.do_move(mv);
            let cache = forward_cache(&self.weights, &child);
            model_scores.push(ranking_parent_score(
                cache.score,
                material_score(&child),
                output_mode,
            ));
            teacher_scores.push(teacher_score);
            caches.push(cache);
        }
        let (loss, derivatives) =
            listwise_softmax_loss_and_gradient(&model_scores, &teacher_scores, temperature_cp);
        let mut gradient = FullGradient::zero();
        for (cache, parent_derivative) in caches.iter().zip(derivatives) {
            accumulate_full_backward(&self.weights, cache, -parent_derivative, &mut gradient);
        }
        self.apply_ranking_gradient(&mut gradient);
        loss
    }

    fn apply_ranking_gradient(&mut self, gradient: &mut FullGradient) {
        self.weights.step += 1;
        let step = self.weights.step;
        let lr = self.lr;
        adam_update_slice(
            &mut self.weights.ft,
            &mut self.weights.ft_m,
            &mut self.weights.ft_v,
            &mut gradient.ft,
            lr,
            step,
        );
        adam_update_slice(
            &mut self.weights.ft_bias,
            &mut self.weights.bias_m,
            &mut self.weights.bias_v,
            &mut gradient.ft_bias,
            lr,
            step,
        );
        adam_update_slice(
            &mut self.weights.l2,
            &mut self.weights.l2_m,
            &mut self.weights.l2_v,
            &mut gradient.l2,
            lr,
            step,
        );
        adam_update_slice(
            &mut self.weights.l2_bias,
            &mut self.weights.l2bias_m,
            &mut self.weights.l2bias_v,
            &mut gradient.l2_bias,
            lr,
            step,
        );
        adam_update_slice(
            &mut self.weights.out,
            &mut self.weights.out_m,
            &mut self.weights.out_v,
            &mut gradient.out,
            lr,
            step,
        );
        adam_update_scalar(
            &mut self.weights.out_bias,
            &mut self.weights.obias_m,
            &mut self.weights.obias_v,
            gradient.out_bias,
            lr,
            step,
        );
    }

    /// One SGD step on a single position. `weight` scales the loss (quietset
    /// stability). `teacher` is the (possibly WDL-blended) value the
    /// gradient is actually computed against -- unchanged from before.
    /// `eval_teacher`/`wdl_target` are the same raw components
    /// `position_teacher_components` produces, threaded through purely for
    /// diagnostics (`cp_component`/`wdl_component`/prediction-eval
    /// correlation below); they never affect the gradient or the weight
    /// update. `train_positions` (no WDL signal available) passes
    /// `eval_teacher = teacher`, `wdl_target = None`. `game_id`/
    /// `game_result` are likewise diagnostic-only, feeding
    /// `--sample-grad-trace`'s `SampleGradRecord` alone -- `train_positions`
    /// (no CSA game to attribute a position to) passes `game_id = 0`,
    /// `game_result = GameResult::Unknown`, meaningless sentinels that only
    /// matter if this trace is ever enabled on that path.
    /// Whether periodic FT freezing (`diagnostic_ft_active_block`/
    /// `diagnostic_ft_frozen_block`) is enabled *and* the current position
    /// falls in an "active" sub-block of the cycle -- i.e. FT should update
    /// despite otherwise being inside the frozen `[from,until]` window.
    /// `diagnostic_ft_frozen_first` flips which sub-block starts at
    /// `from_position` (see its doc comment). Returns `false` (no override)
    /// whenever either block length is `0`, preserving byte-identical
    /// behavior with the plain single-window freeze when these fields are
    /// left at their defaults. Only called from within the already-
    /// `ft_targeted` branch, so this never needs to check
    /// `diagnostic_freeze_layer`/the window bounds itself.
    fn ft_periodic_active_phase(&self) -> bool {
        if self.diagnostic_ft_active_block == 0 || self.diagnostic_ft_frozen_block == 0 {
            return false;
        }
        let cycle = self.diagnostic_ft_active_block + self.diagnostic_ft_frozen_block;
        let offset = self.l2_sample_count - self.diagnostic_freeze_from_position;
        let phase = offset % cycle;
        if self.diagnostic_ft_frozen_first {
            phase >= self.diagnostic_ft_frozen_block
        } else {
            phase < self.diagnostic_ft_active_block
        }
    }

    /// Whether the current position falls inside the single-block FT
    /// reactivation window (`diagnostic_ft_reactivate_from_position`/
    /// `diagnostic_ft_reactivate_until_position`) -- i.e. FT should update
    /// despite otherwise being inside the frozen `[from,until]` window.
    /// Independent of `ft_periodic_active_phase`; only called from within
    /// the already-`ft_targeted` branch. `l2_sample_count` is always `>=
    /// 1`, so the `0..=0` default range never matches -- byte-identical to
    /// this mechanism never existing when left unset. Also checks the
    /// second, independent reactivation window (`diagnostic_ft_reactivate2_from_position`/
    /// `diagnostic_ft_reactivate2_until_position`) -- either window being
    /// hit is enough to reactivate FT.
    fn ft_reactivated(&self) -> bool {
        let window1 = self.l2_sample_count >= self.diagnostic_ft_reactivate_from_position
            && self.l2_sample_count <= self.diagnostic_ft_reactivate_until_position;
        let window2 = self.l2_sample_count >= self.diagnostic_ft_reactivate2_from_position
            && self.l2_sample_count <= self.diagnostic_ft_reactivate2_until_position;
        window1 || window2
    }

    #[allow(clippy::too_many_arguments)]
    fn train_position(
        &mut self,
        board: &Board,
        teacher: f32,
        weight: f32,
        eval_teacher: f32,
        wdl_target: Option<f32>,
        game_id: u64,
        game_result: GameResult,
    ) {
        let stm = board.side_to_move;
        let w = &self.weights;

        // ── Forward pass ──────────────────────────────────────────────────────

        // FT accumulation
        let mut acc_us = w.ft_bias.clone();
        let mut acc_them = acc_us.clone();

        let active_us = active_features(board, stm);
        let active_them = active_features(board, stm.flip());

        for feat in &active_us {
            let base = feat * L1;
            for j in 0..L1 {
                acc_us[j] += w.ft[base + j];
            }
        }
        for feat in &active_them {
            let base = feat * L1;
            for j in 0..L1 {
                acc_them[j] += w.ft[base + j];
            }
        }

        // FT ClippedReLU [0, 127]
        let relu_us: Vec<f32> = acc_us.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        let relu_them: Vec<f32> = acc_them.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        for &x in relu_us.iter().chain(relu_them.iter()) {
            self.ft_output_sum += x as f64;
            self.ft_output_sum_sq += (x as f64) * (x as f64);
        }
        self.ft_output_count += 2 * L1 as u64;
        for j in 0..L1 {
            if relu_us[j] > 0.0 || relu_them[j] > 0.0 {
                self.ft_ever_active[j] = true;
            }
            if relu_us[j] >= 127.0 || relu_them[j] >= 127.0 {
                self.ft_ever_saturated[j] = true;
            }
            // Frequency-based counterparts of the ever-flags above (see
            // `Trainer::ft_zero_count`'s doc comment): "dead" is the
            // logical complement of `ft_ever_active`'s OR (neither
            // perspective fires this position), "saturated" mirrors
            // `ft_ever_saturated`'s OR directly (either perspective
            // saturates).
            if acc_us[j] <= 0.0 && acc_them[j] <= 0.0 {
                self.ft_zero_count[j] += 1;
            }
            if acc_us[j] >= 127.0 || acc_them[j] >= 127.0 {
                self.ft_sat_count[j] += 1;
            }
        }

        // L2 accumulation
        let mut l2_acc = w.l2_bias.clone(); // Vec<f32> len=L2
        for j in 0..L1 {
            let a = relu_us[j];
            let b = relu_them[j];
            let base_us = j * L2;
            let base_them = (L1 + j) * L2;
            for o in 0..L2 {
                l2_acc[o] += a * w.l2[base_us + o];
                l2_acc[o] += b * w.l2[base_them + o];
            }
        }

        // L2 ClippedReLU [0, 127]
        let relu_l2: Vec<f32> = l2_acc.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        for o in 0..L2 {
            if relu_l2[o] > 0.0 {
                self.l2_ever_active[o] = true;
            }
            if relu_l2[o] >= 127.0 {
                self.l2_ever_saturated[o] = true;
            }
            let pre = l2_acc[o];
            if pre <= 0.0 {
                self.l2_zero_count[o] += 1;
            }
            if pre >= 127.0 {
                self.l2_sat_count[o] += 1;
            }
            self.l2_values[o].push(pre);
            // `pre` is `weighted_input + l2_bias[o]` (see the accumulation
            // loop above, which starts from `w.l2_bias.clone()`) -- the
            // weighted-input term alone, for `--trace-positions`'s
            // bias-vs-weight-input split.
            self.l2_weighted_input_values[o].push(pre - w.l2_bias[o]);
        }
        self.l2_sample_count += 1;
        let l2_input_norm_sq: f64 = relu_us
            .iter()
            .chain(relu_them.iter())
            .map(|&x| (x as f64).powi(2))
            .sum();
        self.l2_input_norm_sum += l2_input_norm_sq.sqrt();
        self.l2_input_norm_sq_sum += l2_input_norm_sq;

        // Output
        let mut output = w.out_bias;
        for o in 0..L2 {
            output += relu_l2[o] * w.out[o];
        }
        let score = output / 64.0;
        self.output_sum += score as f64;
        self.output_sum_sq += (score as f64) * (score as f64);

        // ── Loss ──────────────────────────────────────────────────────────────

        let err = score - teacher;
        self.total_loss += (weight as f64) * (err * err) as f64;
        self.total_count += 1;
        self.total_weight += weight as f64;

        // Diagnostic-only: target/prediction distribution and their
        // relationship, and the loss split into its CP/WDL components --
        // none of this feeds the gradient below, which is still computed
        // from `err` (score - blended teacher) exactly as before.
        self.target_sum += teacher as f64;
        self.target_sum_sq += (teacher as f64) * (teacher as f64);
        self.eval_teacher_sum += eval_teacher as f64;
        self.eval_teacher_sum_sq += (eval_teacher as f64) * (eval_teacher as f64);
        self.pred_eval_prod_sum += (score as f64) * (eval_teacher as f64);
        let cp_err = (score - eval_teacher) as f64;
        self.cp_component_sum += cp_err * cp_err;
        if let Some(wdl_target) = wdl_target {
            let wdl_err = (score - wdl_target) as f64;
            self.wdl_component_sum += wdl_err * wdl_err;
            self.wdl_component_count += 1;

            // `--cp-wdl-grad-trace`: two extra, diagnostic-only backward
            // passes -- one with `eval_teacher` as the sole teacher, one
            // with `wdl_target` -- decomposing the blended gradient below
            // into its two contributions. Never applied to `self.weights`;
            // see `diagnostic_backward`'s doc comment.
            if self.cp_wdl_grad_trace {
                let cp = diagnostic_backward(
                    &self.weights,
                    &l2_acc,
                    &relu_l2,
                    &acc_us,
                    &acc_them,
                    &relu_us,
                    &relu_them,
                    &active_us,
                    &active_them,
                    score - eval_teacher,
                    weight,
                );
                let wdl = diagnostic_backward(
                    &self.weights,
                    &l2_acc,
                    &relu_l2,
                    &acc_us,
                    &acc_them,
                    &relu_us,
                    &relu_them,
                    &active_us,
                    &active_them,
                    score - wdl_target,
                    weight,
                );
                for o in 0..L2 {
                    let gc = cp.d_l2_acc[o] as f64;
                    let gw = wdl.d_l2_acc[o] as f64;
                    self.l2_cp_dacc_sum[o] += gc;
                    self.l2_cp_dacc_sq_sum[o] += gc * gc;
                    self.l2_wdl_dacc_sum[o] += gw;
                    self.l2_wdl_dacc_sq_sum[o] += gw * gw;
                    self.l2_cp_wdl_dot_sum[o] += gc * gw;
                    if gc > 0.0 {
                        self.l2_cp_dacc_pos_count[o] += 1;
                    } else if gc < 0.0 {
                        self.l2_cp_dacc_neg_count[o] += 1;
                    }
                    if gw > 0.0 {
                        self.l2_wdl_dacc_pos_count[o] += 1;
                    } else if gw < 0.0 {
                        self.l2_wdl_dacc_neg_count[o] += 1;
                    }
                }
                for j in 0..L1 {
                    let gc = cp.d_ft_acc[j] as f64;
                    let gw = wdl.d_ft_acc[j] as f64;
                    self.ft_cp_dacc_sum[j] += gc;
                    self.ft_cp_dacc_sq_sum[j] += gc * gc;
                    self.ft_wdl_dacc_sum[j] += gw;
                    self.ft_wdl_dacc_sq_sum[j] += gw * gw;
                    self.ft_cp_wdl_dot_sum[j] += gc * gw;
                    if gc > 0.0 {
                        self.ft_cp_dacc_pos_count[j] += 1;
                    } else if gc < 0.0 {
                        self.ft_cp_dacc_neg_count[j] += 1;
                    }
                    if gw > 0.0 {
                        self.ft_wdl_dacc_pos_count[j] += 1;
                    } else if gw < 0.0 {
                        self.ft_wdl_dacc_neg_count[j] += 1;
                    }
                }
                self.cp_ft_grad_norm_sum += cp.ft_grad_norm;
                self.cp_ft_grad_norm_sum_sq += cp.ft_grad_norm * cp.ft_grad_norm;
                self.wdl_ft_grad_norm_sum += wdl.ft_grad_norm;
                self.wdl_ft_grad_norm_sum_sq += wdl.ft_grad_norm * wdl.ft_grad_norm;
                self.cp_l2_grad_norm_sum += cp.l2_grad_norm;
                self.cp_l2_grad_norm_sum_sq += cp.l2_grad_norm * cp.l2_grad_norm;
                self.wdl_l2_grad_norm_sum += wdl.l2_grad_norm;
                self.wdl_l2_grad_norm_sum_sq += wdl.l2_grad_norm * wdl.l2_grad_norm;
                self.cp_out_grad_norm_sum += cp.out_grad_norm;
                self.cp_out_grad_norm_sum_sq += cp.out_grad_norm * cp.out_grad_norm;
                self.wdl_out_grad_norm_sum += wdl.out_grad_norm;
                self.wdl_out_grad_norm_sum_sq += wdl.out_grad_norm * wdl.out_grad_norm;

                // Target/prediction/residual/dL-dOutput distributions --
                // explains *why* the gradient-scale fields above differ,
                // not just that they do. Scoped to this same wdl-having
                // subset (not the epoch-wide `eval_teacher_sum`/
                // `output_sum`), so every field is a fair comparison over
                // the identical position set.
                let eval_teacher_f64 = eval_teacher as f64;
                let wdl_target_f64 = wdl_target as f64;
                let score_f64 = score as f64;
                self.cp_target_sum += eval_teacher_f64;
                self.cp_target_sum_sq += eval_teacher_f64 * eval_teacher_f64;
                self.wdl_target_sum += wdl_target_f64;
                self.wdl_target_sum_sq += wdl_target_f64 * wdl_target_f64;
                self.prediction_sum += score_f64;
                self.prediction_sum_sq += score_f64 * score_f64;
                self.cp_residual_sum += cp_err;
                self.cp_residual_sum_sq += cp_err * cp_err;
                self.wdl_residual_sum += wdl_err;
                self.wdl_residual_sum_sq += wdl_err * wdl_err;
                let cp_d_output = cp.d_output as f64;
                let wdl_d_output = wdl.d_output as f64;
                self.cp_d_output_sum += cp_d_output;
                self.cp_d_output_sum_sq += cp_d_output * cp_d_output;
                self.wdl_d_output_sum += wdl_d_output;
                self.wdl_d_output_sum_sq += wdl_d_output * wdl_d_output;
            }
        }

        // ── Backward pass ─────────────────────────────────────────────────────

        let d_score = weight * 2.0 * err;
        let d_output = d_score / 64.0;

        // Output layer gradients
        let mut d_out = vec![0.0f32; L2];
        for o in 0..L2 {
            d_out[o] = d_output * relu_l2[o];
        }
        let mut d_out_bias = d_output;

        // Backprop through L2 ClippedReLU
        let mut d_l2_acc = [0.0f32; L2];
        for o in 0..L2 {
            if l2_acc[o] > 0.0 && l2_acc[o] < 127.0 {
                d_l2_acc[o] = d_output * self.weights.out[o];
            }
        }
        // `d_l2_acc[o]` is the gradient of the loss w.r.t. neuron o's own
        // pre-activation -- the per-neuron trace's most direct "which wall
        // is this neuron being pushed toward" signal (see
        // `Trainer::l2_dacc_sum`'s doc comment).
        for o in 0..L2 {
            let g = d_l2_acc[o] as f64;
            self.l2_dacc_sum[o] += g;
            self.l2_dacc_sq_sum[o] += g * g;
            if g > 0.0 {
                self.l2_dacc_pos_count[o] += 1;
            } else if g < 0.0 {
                self.l2_dacc_neg_count[o] += 1;
            }
        }

        // `--sample-grad-trace`: one record per position, up to the
        // requested limit, from the real blended `d_l2_acc` above -- never
        // reorders or otherwise changes what training does, purely reads
        // already-computed forward/backward state (see
        // `Trainer::sample_grad_trace_limit`'s doc comment).
        if self.sample_grad_trace_limit > 0 && self.l2_sample_count <= self.sample_grad_trace_limit
        {
            let cp_d_output = weight * 2.0 * (score - eval_teacher) / 64.0;
            let wdl_d_output = wdl_target.map(|t| weight * 2.0 * (score - t) / 64.0);
            let l2_grad_norm = (d_l2_acc.iter().map(|&x| (x as f64).powi(2)).sum::<f64>()).sqrt();
            let cosine_prev = self
                .sample_grad_prev_d_l2_acc
                .as_ref()
                .map(|prev| diagnostics::vector_cosine_similarity(prev, &d_l2_acc));
            let cosine_running_mean = if self.sample_grad_running_count > 0 {
                Some(diagnostics::vector_cosine_similarity(
                    &self.sample_grad_running_mean_d_l2_acc,
                    &d_l2_acc,
                ))
            } else {
                None
            };
            let l2_gate: Vec<i8> = l2_acc
                .iter()
                .map(|&x| {
                    if x <= 0.0 {
                        -1
                    } else if x >= 127.0 {
                        1
                    } else {
                        0
                    }
                })
                .collect();
            self.sample_grad_records
                .push(diagnostics::SampleGradRecord {
                    game_id,
                    game_result: format!("{game_result:?}"),
                    position_index: self.l2_sample_count,
                    prediction: score,
                    cp_target: eval_teacher,
                    wdl_target,
                    cp_d_output,
                    wdl_d_output,
                    l2_grad_vector: d_l2_acc.to_vec(),
                    l2_grad_norm,
                    cosine_prev,
                    cosine_running_mean,
                    l2_gate,
                });
            self.sample_grad_prev_d_l2_acc = Some(d_l2_acc);
            self.sample_grad_running_count += 1;
            let n = self.sample_grad_running_count as f32;
            for o in 0..L2 {
                self.sample_grad_running_mean_d_l2_acc[o] +=
                    (d_l2_acc[o] - self.sample_grad_running_mean_d_l2_acc[o]) / n;
            }
        }

        // L2 weight gradients and propagate to FT
        let mut d_l2 = vec![0.0f32; 2 * L1 * L2];
        let mut d_l2_bias = vec![0.0f32; L2];
        let mut d_relu_us = vec![0.0f32; L1];
        let mut d_relu_them = vec![0.0f32; L1];

        for j in 0..L1 {
            let base_us = j * L2;
            let base_them = (L1 + j) * L2;
            for o in 0..L2 {
                let g = d_l2_acc[o];
                d_l2[base_us + o] += g * relu_us[j];
                d_l2[base_them + o] += g * relu_them[j];
                d_relu_us[j] += g * self.weights.l2[base_us + o];
                d_relu_them[j] += g * self.weights.l2[base_them + o];
            }
        }
        d_l2_bias[..L2].copy_from_slice(&d_l2_acc[..L2]);

        // Backprop through FT ClippedReLU
        let mut d_acc_us = vec![0.0f32; L1];
        let mut d_acc_them = vec![0.0f32; L1];
        for j in 0..L1 {
            if acc_us[j] > 0.0 && acc_us[j] < 127.0 {
                d_acc_us[j] = d_relu_us[j];
            }
            if acc_them[j] > 0.0 && acc_them[j] < 127.0 {
                d_acc_them[j] = d_relu_them[j];
            }
        }

        // FT weight gradients (sparse)
        let mut d_ft = vec![0.0f32; INPUT * L1];
        let mut d_bias = vec![0.0f32; L1];

        for feat in &active_us {
            let base = feat * L1;
            for j in 0..L1 {
                d_ft[base + j] += d_acc_us[j];
            }
        }
        for feat in &active_them {
            let base = feat * L1;
            for j in 0..L1 {
                d_ft[base + j] += d_acc_them[j];
            }
        }
        for j in 0..L1 {
            d_bias[j] = d_acc_us[j] + d_acc_them[j];
        }
        // `d_bias[j]` (the FT bias gradient) is exactly the gradient of the
        // loss w.r.t. neuron j's own pre-activation, summed across both
        // perspectives -- FT's direct counterpart to `d_l2_acc` above.
        for j in 0..L1 {
            let g = d_bias[j] as f64;
            self.ft_dacc_sum[j] += g;
            self.ft_dacc_sq_sum[j] += g * g;
            if g > 0.0 {
                self.ft_dacc_pos_count[j] += 1;
            } else if g < 0.0 {
                self.ft_dacc_neg_count[j] += 1;
            }
        }

        // ── Gradient-norm diagnostics ────────────────────────────────────────
        // Diagnostic-only, computed from the gradients above without altering
        // them. `d_ft`'s only nonzero entries are the rows touched by
        // `active_us`/`active_them`, and `d_ft[base+j] == d_acc_us[j]` (or
        // `d_acc_them[j]`) for every touched row of that side -- so its
        // squared-norm contribution is exactly `active_us.len() * Σ
        // d_acc_us[j]²` plus the `active_them` term, without a second pass
        // over the full `INPUT*L1`-length array.
        //
        // ponytail: this slightly over-counts in the (architecture-rare)
        // case where the same feature index appears in both `active_us` and
        // `active_them`, since that row's true `d_ft` value is their sum,
        // not two independent entries -- acceptable for a monitoring metric.
        let d_acc_us_sq: f64 = d_acc_us.iter().map(|&x| (x as f64).powi(2)).sum();
        let d_acc_them_sq: f64 = d_acc_them.iter().map(|&x| (x as f64).powi(2)).sum();
        let d_bias_sq: f64 = d_bias.iter().map(|&x| (x as f64).powi(2)).sum();
        let ft_grad_sq = d_acc_us_sq * active_us.len() as f64
            + d_acc_them_sq * active_them.len() as f64
            + d_bias_sq;
        let l2_grad_sq: f64 = d_l2.iter().map(|&x| (x as f64).powi(2)).sum::<f64>()
            + d_l2_bias.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
        let out_grad_sq: f64 =
            d_out.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() + (d_out_bias as f64).powi(2);

        let ft_grad_norm = ft_grad_sq.sqrt();
        let l2_grad_norm = l2_grad_sq.sqrt();
        let out_grad_norm = out_grad_sq.sqrt();
        self.ft_grad_norm_sum += ft_grad_norm;
        self.ft_grad_norm_sum_sq += ft_grad_norm * ft_grad_norm;
        self.l2_grad_norm_sum += l2_grad_norm;
        self.l2_grad_norm_sum_sq += l2_grad_norm * l2_grad_norm;
        self.out_grad_norm_sum += out_grad_norm;
        self.out_grad_norm_sum_sq += out_grad_norm * out_grad_norm;
        self.out_grad_norm_values.push(out_grad_norm as f32);
        let global_grad_norm = (ft_grad_sq + l2_grad_sq + out_grad_sq).sqrt();
        self.global_grad_norm_values.push(global_grad_norm as f32);

        // ── Per-layer gradient clipping (optional) ───────────────────────────
        // Each layer's gradient is compared against *its own* norm and *its
        // own* threshold, independent of the other layers -- unlike the
        // global-norm clipping below, setting only `out_clip_norm` leaves
        // FT/L2 completely untouched (a real single-variable change). Applied
        // before the diagnostics-vs-clip ordering matters the same way as
        // global clipping: the sums/percentiles above already captured the
        // unclipped norms, so this can't retroactively change what a
        // threshold-selection read from this run's own output.
        if let Some(clip_norm) = self.ft_clip_norm {
            let clip_norm = clip_norm as f64;
            if ft_grad_norm > clip_norm {
                self.ft_clip_count += 1;
                let scale = (clip_norm / ft_grad_norm) as f32;
                d_ft.iter_mut().for_each(|x| *x *= scale);
                d_bias.iter_mut().for_each(|x| *x *= scale);
            }
        }
        if let Some(clip_norm) = self.l2_clip_norm {
            let clip_norm = clip_norm as f64;
            if l2_grad_norm > clip_norm {
                self.l2_clip_count += 1;
                let scale = (clip_norm / l2_grad_norm) as f32;
                d_l2.iter_mut().for_each(|x| *x *= scale);
                d_l2_bias.iter_mut().for_each(|x| *x *= scale);
            }
        }
        let mut out_grad_norm_after = out_grad_norm;
        if let Some(clip_norm) = self.out_clip_norm {
            let clip_norm = clip_norm as f64;
            if out_grad_norm > clip_norm {
                self.out_clip_count += 1;
                let scale = (clip_norm / out_grad_norm) as f32;
                d_out.iter_mut().for_each(|x| *x *= scale);
                d_out_bias *= scale;
                out_grad_norm_after = clip_norm;
            }
        }
        self.out_grad_norm_after_sum += out_grad_norm_after;
        self.out_grad_norm_after_sum_sq += out_grad_norm_after * out_grad_norm_after;

        // ── Global gradient clipping (optional) ──────────────────────────────
        // Global-norm clipping: if the whole-network gradient norm exceeds
        // `grad_clip_norm`, scale every layer's gradient down by the same
        // factor (direction preserved, only magnitude reduced). Applied
        // after the diagnostics above capture the unclipped norm, so
        // `global_grad_norm_p95`/`p99` always describe the natural
        // distribution a threshold should be chosen from, not a value
        // that's already been clamped by whatever threshold is active.
        // Independent of the per-layer clipping above -- if both are set,
        // this acts on whatever the per-layer step already produced (an
        // untested combination; the 2026-07 experiments use exactly one
        // clipping mechanism at a time).
        if let Some(clip_norm) = self.grad_clip_norm {
            let clip_norm = clip_norm as f64;
            if global_grad_norm > clip_norm {
                self.grad_clip_count += 1;
                let scale = (clip_norm / global_grad_norm) as f32;
                d_ft.iter_mut().for_each(|x| *x *= scale);
                d_bias.iter_mut().for_each(|x| *x *= scale);
                d_l2.iter_mut().for_each(|x| *x *= scale);
                d_l2_bias.iter_mut().for_each(|x| *x *= scale);
                d_out.iter_mut().for_each(|x| *x *= scale);
                d_out_bias *= scale;
            }
        }

        // `--diagnostic-conflict-mask`/`--diagnostic-rate-matched-mask-*`:
        // stop the targeted layer(s)' update for this position only, either
        // because the prediction sits between the two teachers (real
        // signal) or because a seeded, conflict-independent draw selected
        // this position (rate-matched control) -- see `ConflictMaskLayer`'s
        // and `Trainer::rate_matched_should_mask`'s doc comments. Tracked
        // per group (conflict / non-conflict) regardless of which
        // mechanism (if any) is actually active this run, so the analysis
        // can confirm the masked positions are the dangerous ones -- not
        // just wherever the RNG happened to land.
        let eligible = wdl_target.is_some();
        if eligible {
            let wdl_target = wdl_target.expect("eligible checked wdl_target.is_some()");
            let cp_residual = (score - eval_teacher) as f64;
            let wdl_residual = (score - wdl_target) as f64;
            let is_conflict = cp_residual * wdl_residual < 0.0;

            let (mask_ft, mask_l2) = match self.diagnostic_conflict_mask {
                Some(ConflictMaskLayer::Ft) => (is_conflict, false),
                Some(ConflictMaskLayer::FtAndL2) => (is_conflict, is_conflict),
                None if self.diagnostic_rate_matched_mask_count > 0 => {
                    (self.rate_matched_should_mask(), false)
                }
                None => (false, false),
            };

            let dead_before_ft = acc_us
                .iter()
                .chain(acc_them.iter())
                .filter(|&&x| x.clamp(0.0, 127.0) == 0.0)
                .count() as u64;
            let dead_before_l2 = l2_acc.iter().filter(|&&x| x <= 0.0).count() as u64;

            let group = if is_conflict {
                &mut self.conflict_group
            } else {
                &mut self.nonconflict_group
            };
            group.count += 1;
            group.cp_residual_abs_sum += cp_residual.abs();
            group.cp_residual_abs_sq_sum += cp_residual * cp_residual;
            group.wdl_residual_abs_sum += wdl_residual.abs();
            group.wdl_residual_abs_sq_sum += wdl_residual * wdl_residual;
            group.ft_grad_norm_sum += ft_grad_norm;
            group.ft_grad_norm_sq_sum += ft_grad_norm * ft_grad_norm;
            group.l2_grad_norm_sum += l2_grad_norm;
            group.l2_grad_norm_sq_sum += l2_grad_norm * l2_grad_norm;

            if mask_ft {
                d_ft.iter_mut().for_each(|x| *x = 0.0);
                d_bias.iter_mut().for_each(|x| *x = 0.0);
            }
            if mask_l2 {
                d_l2.iter_mut().for_each(|x| *x = 0.0);
                d_l2_bias.iter_mut().for_each(|x| *x = 0.0);
            }
            if mask_ft || mask_l2 {
                self.masked_position_count += 1;
            }
            self.pending_conflict_dead_before = Some((is_conflict, dead_before_ft, dead_before_l2));
        } else {
            self.pending_conflict_dead_before = None;
        }

        // ── Adam update ───────────────────────────────────────────────────────

        self.weights.step += 1;
        let t = self.weights.step;
        let lr = self.lr;

        // `--diagnostic-shadow-trace-from-position`/`-until-position`:
        // branch CP-only/WDL-only/Blended one-step counterfactual FT+L2
        // updates from this exact pre-update anchor (`self.weights`, read
        // here before any Adam call below mutates it), evaluate each on the
        // fixed probe set, and stash the result to finalize once the real
        // update below has actually run (see `ShadowTracePending`'s doc
        // comment). `d_ft`/`d_bias`/`d_l2`/`d_l2_bias` (the real,
        // already clip-adjusted gradient) are read by value/copy only --
        // the real Adam calls below still consume their own untouched
        // buffers, this never perturbs training.
        let shadow_trace_active = !self.diagnostic_shadow_trace_probe_boards.is_empty()
            && self.l2_sample_count >= self.diagnostic_shadow_trace_from_position
            && self.l2_sample_count <= self.diagnostic_shadow_trace_until_position
            && wdl_target.is_some();
        let shadow_pending = shadow_trace_active.then(|| {
            compute_shadow_trace(
                &self.weights,
                &l2_acc,
                &relu_us,
                &relu_them,
                &acc_us,
                &acc_them,
                &active_us,
                &active_them,
                score,
                eval_teacher,
                wdl_target.expect("shadow_trace_active checked wdl_target.is_some()"),
                weight,
                self.diagnostic_shadow_trace_wdl_lambda,
                lr,
                t,
                &d_ft,
                &d_bias,
                &d_l2,
                &d_l2_bias,
                &self.diagnostic_shadow_trace_probe_boards,
                self.l2_sample_count,
            )
        });

        // Freeze gates (diagnostic only, `--diagnostic-freeze-layer`). A
        // frozen layer's params *and* Adam `m`/`v` are left completely
        // untouched this position -- the gradients above (`d_ft`/`d_l2`/
        // `d_out` etc.) were already fully computed through this layer's
        // *current* (frozen) weight values by the ordinary backward pass,
        // so this only discards that layer's own parameter update; it does
        // not cut the gradient path to upstream/downstream layers (see
        // `diagnostic_freeze_layer`'s doc comment -- this is deliberately
        // not stop-gradient).
        let freeze_active = self.diagnostic_freeze_layer.is_some()
            && self.l2_sample_count >= self.diagnostic_freeze_from_position
            && self.l2_sample_count <= self.diagnostic_freeze_until_position;
        let ft_targeted = freeze_active && self.diagnostic_freeze_layer == Some(FreezeLayer::Ft);
        let ft_frozen = ft_targeted && !self.ft_periodic_active_phase() && !self.ft_reactivated();
        let l2_frozen = freeze_active && self.diagnostic_freeze_layer == Some(FreezeLayer::L2);
        let out_frozen = freeze_active && self.diagnostic_freeze_layer == Some(FreezeLayer::Out);

        let (ft_update_sq, ft_bias_update_sq) = if ft_frozen {
            d_bias.iter_mut().for_each(|x| *x = 0.0);
            (0.0, 0.0)
        } else {
            let ft_update_sq = adam_update_slice(
                &mut self.weights.ft,
                &mut self.weights.ft_m,
                &mut self.weights.ft_v,
                &mut d_ft,
                lr,
                t,
            );
            let ft_bias_update_sq = adam_update_slice(
                &mut self.weights.ft_bias,
                &mut self.weights.bias_m,
                &mut self.weights.bias_v,
                &mut d_bias,
                lr,
                t,
            );
            (ft_update_sq, ft_bias_update_sq)
        };
        // `d_bias` now holds each FT neuron's own applied bias delta (see
        // `adam_update_slice`'s doc comment) -- exactly the per-neuron
        // trace's update-norm signal (`Trainer::ft_bias_update_sq_sum`).
        // Zeroed above when frozen, so this correctly records "no update
        // applied" rather than the discarded raw gradient.
        for j in 0..L1 {
            self.ft_bias_update_sq_sum[j] += (d_bias[j] as f64).powi(2);
        }
        let (l2_update_sq, l2_bias_update_sq) = if l2_frozen {
            d_l2_bias.iter_mut().for_each(|x| *x = 0.0);
            (0.0, 0.0)
        } else {
            let l2_update_sq = adam_update_slice(
                &mut self.weights.l2,
                &mut self.weights.l2_m,
                &mut self.weights.l2_v,
                &mut d_l2,
                lr,
                t,
            );
            let l2_bias_update_sq = adam_update_slice(
                &mut self.weights.l2_bias,
                &mut self.weights.l2bias_m,
                &mut self.weights.l2bias_v,
                &mut d_l2_bias,
                lr,
                t,
            );
            (l2_update_sq, l2_bias_update_sq)
        };
        for o in 0..L2 {
            self.l2_bias_update_sq_sum[o] += (d_l2_bias[o] as f64).powi(2);
        }

        // Finalize the shadow trace's correctness guard now that the real
        // FT+L2 Adam updates above have actually run: the Blend branch was
        // built from a clone of the same pre-update anchor plus a copy of
        // this exact position's real gradient, so it must reproduce
        // `self.weights.ft`/`l2` bit-for-bit. A mismatch means the shadow
        // mechanism itself is broken (wrong scaling, wrong `t`, or a stale
        // anchor) -- not a finding about CP/WDL interaction -- so this
        // panics rather than silently recording a bad sample.
        if let Some(mut pending) = shadow_pending {
            pending.record.blend_matches_real_ft = self.weights.ft == pending.shadow_blend_ft
                && self.weights.ft_bias == pending.shadow_blend_ft_bias;
            pending.record.blend_matches_real_l2 = self.weights.l2 == pending.shadow_blend_l2
                && self.weights.l2_bias == pending.shadow_blend_l2_bias;
            assert!(
                pending.record.blend_matches_real_ft && pending.record.blend_matches_real_l2,
                "shadow trace: Blend branch diverged from the real applied update at position {}",
                pending.record.position_index
            );
            self.shadow_trace_records.push(pending.record);
        }

        // Finalize `--diagnostic-conflict-mask`'s "new dead" tracking now
        // that the real FT+L2 Adam updates above have actually run (masked
        // or not): re-evaluate this same board's own dead-unit state under
        // the post-update weights and compare against the pre-update state
        // captured earlier this call.
        if let Some((is_conflict, dead_before_ft, dead_before_l2)) =
            self.pending_conflict_dead_before.take()
        {
            let dead_after_ft = ft_dead_count(&self.weights.ft, &self.weights.ft_bias, board);
            let dead_after_l2 = l2_state_for_board(
                &self.weights.ft,
                &self.weights.ft_bias,
                &self.weights.l2,
                &self.weights.l2_bias,
                board,
            )
            .0 as u64;
            let group = if is_conflict {
                &mut self.conflict_group
            } else {
                &mut self.nonconflict_group
            };
            group.new_dead_ft_sum += dead_after_ft.saturating_sub(dead_before_ft);
            group.new_dead_l2_sum += dead_after_l2.saturating_sub(dead_before_l2);
        }

        let (out_update_sq, out_bias_delta) = if out_frozen {
            (0.0, 0.0f32)
        } else {
            let out_update_sq = adam_update_slice(
                &mut self.weights.out,
                &mut self.weights.out_m,
                &mut self.weights.out_v,
                &mut d_out,
                lr,
                t,
            );
            let out_bias_delta = adam_update_scalar(
                &mut self.weights.out_bias,
                &mut self.weights.obias_m,
                &mut self.weights.obias_v,
                d_out_bias,
                lr,
                t,
            );
            (out_update_sq, out_bias_delta)
        };

        // Diagnostic-only: the applied update norm per layer, as opposed to
        // the gradient norm captured above -- see the `Trainer` field docs
        // for why these can diverge under Adam.
        let ft_update_norm = (ft_update_sq + ft_bias_update_sq).sqrt();
        let l2_update_norm = (l2_update_sq + l2_bias_update_sq).sqrt();
        let out_update_norm = (out_update_sq + (out_bias_delta as f64).powi(2)).sqrt();
        self.ft_update_norm_sum += ft_update_norm;
        self.ft_update_norm_sum_sq += ft_update_norm * ft_update_norm;
        self.l2_update_norm_sum += l2_update_norm;
        self.l2_update_norm_sum_sq += l2_update_norm * l2_update_norm;
        self.out_update_norm_sum += out_update_norm;
        self.out_update_norm_sum_sq += out_update_norm * out_update_norm;

        self.maybe_trace_snapshot();
    }

    /// If `l2_sample_count` (positions fully processed so far this epoch)
    /// matches a requested `--trace-positions` point, builds and records a
    /// `TraceSnapshot` from the accumulators above. No-op (one `HashSet`
    /// lookup) when `trace_positions` is empty, i.e. the flag was omitted.
    fn maybe_trace_snapshot(&mut self) {
        if !self.trace_positions.contains(&self.l2_sample_count) {
            return;
        }
        if self.weight_snapshot_trace {
            self.weight_snapshots
                .push((self.l2_sample_count, self.weights.clone()));
        }
        let l2_weight_row_norm: Vec<f32> = (0..L2)
            .map(|o| {
                (0..2 * L1)
                    .map(|j| self.weights.l2[j * L2 + o].powi(2))
                    .sum::<f32>()
                    .sqrt()
            })
            .collect();
        let ft_weight_row_norm: Vec<f32> = (0..L1)
            .map(|j| {
                (0..INPUT)
                    .map(|feat| self.weights.ft[feat * L1 + j].powi(2))
                    .sum::<f32>()
                    .sqrt()
            })
            .collect();
        let l2 = diagnostics::build_trace_layer_snapshot(
            &self.l2_values,
            &self.l2_weighted_input_values,
            &self.l2_zero_count,
            &self.l2_sat_count,
            self.l2_sample_count,
            l2_weight_row_norm,
            self.weights.l2_bias.clone(),
            &self.l2_dacc_sum,
            &self.l2_dacc_sq_sum,
            &self.l2_dacc_pos_count,
            &self.l2_dacc_neg_count,
            &self.l2_bias_update_sq_sum,
        );
        let ft = diagnostics::build_trace_layer_snapshot(
            &[], // FT's own pre-activation history isn't accumulated per-sample
            &[], // (no weighted-input split for FT either -- see the doc comment)
            &self.ft_zero_count,
            &self.ft_sat_count,
            self.l2_sample_count,
            ft_weight_row_norm,
            self.weights.ft_bias.clone(),
            &self.ft_dacc_sum,
            &self.ft_dacc_sq_sum,
            &self.ft_dacc_pos_count,
            &self.ft_dacc_neg_count,
            &self.ft_bias_update_sq_sum,
        );
        let (l2_input_norm_mean, l2_input_norm_std) = diagnostics::mean_std(
            self.l2_input_norm_sum,
            self.l2_input_norm_sq_sum,
            self.l2_sample_count,
        );
        let (ft_output_mean, ft_output_std) = diagnostics::mean_std(
            self.ft_output_sum,
            self.ft_output_sum_sq,
            self.ft_output_count,
        );
        // `wdl_component_count` is exactly "positions this diagnostic ran
        // on" (same gating `--cp-wdl-grad-trace`'s hook in `train_position`
        // uses) -- `None` when the flag never ran (off, or a run with no
        // WDL signal at all), not an empty/zeroed struct.
        let cp_wdl = if self.cp_wdl_grad_trace && self.wdl_component_count > 0 {
            let n = self.wdl_component_count;
            let (cp_ft_grad_rms, _) =
                diagnostics::mean_std(self.cp_ft_grad_norm_sum, self.cp_ft_grad_norm_sum_sq, n);
            let (wdl_ft_grad_rms, _) =
                diagnostics::mean_std(self.wdl_ft_grad_norm_sum, self.wdl_ft_grad_norm_sum_sq, n);
            let (cp_l2_grad_rms, _) =
                diagnostics::mean_std(self.cp_l2_grad_norm_sum, self.cp_l2_grad_norm_sum_sq, n);
            let (wdl_l2_grad_rms, _) =
                diagnostics::mean_std(self.wdl_l2_grad_norm_sum, self.wdl_l2_grad_norm_sum_sq, n);
            let (cp_out_grad_rms, _) =
                diagnostics::mean_std(self.cp_out_grad_norm_sum, self.cp_out_grad_norm_sum_sq, n);
            let (wdl_out_grad_rms, _) =
                diagnostics::mean_std(self.wdl_out_grad_norm_sum, self.wdl_out_grad_norm_sum_sq, n);
            let (cp_target_mean, cp_target_std) =
                diagnostics::mean_std(self.cp_target_sum, self.cp_target_sum_sq, n);
            let (wdl_target_mean, wdl_target_std) =
                diagnostics::mean_std(self.wdl_target_sum, self.wdl_target_sum_sq, n);
            let (prediction_mean, prediction_std) =
                diagnostics::mean_std(self.prediction_sum, self.prediction_sum_sq, n);
            let (cp_residual_mean, cp_residual_std) =
                diagnostics::mean_std(self.cp_residual_sum, self.cp_residual_sum_sq, n);
            let (wdl_residual_mean, wdl_residual_std) =
                diagnostics::mean_std(self.wdl_residual_sum, self.wdl_residual_sum_sq, n);
            let (cp_d_output_mean, cp_d_output_std) =
                diagnostics::mean_std(self.cp_d_output_sum, self.cp_d_output_sum_sq, n);
            let (wdl_d_output_mean, wdl_d_output_std) =
                diagnostics::mean_std(self.wdl_d_output_sum, self.wdl_d_output_sum_sq, n);
            Some(diagnostics::CpWdlTrace {
                l2: diagnostics::build_cp_wdl_layer_trace(
                    &self.l2_cp_dacc_sum,
                    &self.l2_cp_dacc_sq_sum,
                    &self.l2_cp_dacc_pos_count,
                    &self.l2_cp_dacc_neg_count,
                    &self.l2_wdl_dacc_sum,
                    &self.l2_wdl_dacc_sq_sum,
                    &self.l2_wdl_dacc_pos_count,
                    &self.l2_wdl_dacc_neg_count,
                    &self.l2_cp_wdl_dot_sum,
                    n,
                ),
                ft: diagnostics::build_cp_wdl_layer_trace(
                    &self.ft_cp_dacc_sum,
                    &self.ft_cp_dacc_sq_sum,
                    &self.ft_cp_dacc_pos_count,
                    &self.ft_cp_dacc_neg_count,
                    &self.ft_wdl_dacc_sum,
                    &self.ft_wdl_dacc_sq_sum,
                    &self.ft_wdl_dacc_pos_count,
                    &self.ft_wdl_dacc_neg_count,
                    &self.ft_cp_wdl_dot_sum,
                    n,
                ),
                cp_ft_grad_rms,
                wdl_ft_grad_rms,
                cp_l2_grad_rms,
                wdl_l2_grad_rms,
                cp_out_grad_rms,
                wdl_out_grad_rms,
                cp_target_mean,
                cp_target_std,
                wdl_target_mean,
                wdl_target_std,
                prediction_mean,
                prediction_std,
                cp_residual_mean,
                cp_residual_std,
                wdl_residual_mean,
                wdl_residual_std,
                cp_d_output_mean,
                cp_d_output_std,
                wdl_d_output_mean,
                wdl_d_output_std,
            })
        } else {
            None
        };
        self.trace_snapshots.push(diagnostics::TraceSnapshot {
            position_index: self.l2_sample_count,
            l2,
            ft,
            l2_input_norm_mean,
            l2_input_norm_std,
            ft_output_mean,
            ft_output_std,
            cp_wdl,
        });
    }

    pub fn avg_loss(&self) -> f64 {
        if self.total_weight > 0.0 {
            self.total_loss / self.total_weight
        } else {
            0.0
        }
    }

    pub fn reset_epoch_stats(&mut self) {
        self.total_loss = 0.0;
        self.total_count = 0;
        self.total_weight = 0.0;
        self.dropped_missing = 0;
        self.dropped_mate_labels = 0;
        self.dropped_unknown_wdl = 0;
        self.ft_ever_active.iter_mut().for_each(|b| *b = false);
        self.ft_ever_saturated.iter_mut().for_each(|b| *b = false);
        self.l2_ever_active.iter_mut().for_each(|b| *b = false);
        self.l2_ever_saturated.iter_mut().for_each(|b| *b = false);
        self.output_sum = 0.0;
        self.output_sum_sq = 0.0;
        self.l2_zero_count.iter_mut().for_each(|c| *c = 0);
        self.l2_sat_count.iter_mut().for_each(|c| *c = 0);
        self.l2_sample_count = 0;
        self.l2_values.iter_mut().for_each(|v| v.clear());
        self.ft_grad_norm_sum = 0.0;
        self.ft_grad_norm_sum_sq = 0.0;
        self.l2_grad_norm_sum = 0.0;
        self.l2_grad_norm_sum_sq = 0.0;
        self.out_grad_norm_sum = 0.0;
        self.out_grad_norm_sum_sq = 0.0;
        self.global_grad_norm_values.clear();
        self.ft_update_norm_sum = 0.0;
        self.ft_update_norm_sum_sq = 0.0;
        self.l2_update_norm_sum = 0.0;
        self.l2_update_norm_sum_sq = 0.0;
        self.out_update_norm_sum = 0.0;
        self.out_update_norm_sum_sq = 0.0;
        self.target_sum = 0.0;
        self.target_sum_sq = 0.0;
        self.eval_teacher_sum = 0.0;
        self.eval_teacher_sum_sq = 0.0;
        self.pred_eval_prod_sum = 0.0;
        self.cp_component_sum = 0.0;
        self.wdl_component_sum = 0.0;
        self.wdl_component_count = 0;
        self.grad_clip_count = 0;
        self.ft_clip_count = 0;
        self.l2_clip_count = 0;
        self.out_clip_count = 0;
        self.out_grad_norm_values.clear();
        self.out_grad_norm_after_sum = 0.0;
        self.out_grad_norm_after_sum_sq = 0.0;
        self.cache_hits = 0;
        self.cache_misses = 0;
        self.search_time_ns = 0;
        self.trace_snapshots.clear();
        self.weight_snapshots.clear();
        self.l2_weighted_input_values
            .iter_mut()
            .for_each(|v| v.clear());
        self.l2_dacc_sum.iter_mut().for_each(|x| *x = 0.0);
        self.l2_dacc_sq_sum.iter_mut().for_each(|x| *x = 0.0);
        self.l2_dacc_pos_count.iter_mut().for_each(|x| *x = 0);
        self.l2_dacc_neg_count.iter_mut().for_each(|x| *x = 0);
        self.ft_dacc_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_dacc_sq_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_dacc_pos_count.iter_mut().for_each(|x| *x = 0);
        self.ft_dacc_neg_count.iter_mut().for_each(|x| *x = 0);
        self.l2_bias_update_sq_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_bias_update_sq_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_zero_count.iter_mut().for_each(|x| *x = 0);
        self.ft_sat_count.iter_mut().for_each(|x| *x = 0);
        self.l2_input_norm_sum = 0.0;
        self.l2_input_norm_sq_sum = 0.0;
        self.ft_output_sum = 0.0;
        self.ft_output_sum_sq = 0.0;
        self.ft_output_count = 0;
        self.l2_cp_dacc_sum.iter_mut().for_each(|x| *x = 0.0);
        self.l2_cp_dacc_sq_sum.iter_mut().for_each(|x| *x = 0.0);
        self.l2_cp_dacc_pos_count.iter_mut().for_each(|x| *x = 0);
        self.l2_cp_dacc_neg_count.iter_mut().for_each(|x| *x = 0);
        self.l2_wdl_dacc_sum.iter_mut().for_each(|x| *x = 0.0);
        self.l2_wdl_dacc_sq_sum.iter_mut().for_each(|x| *x = 0.0);
        self.l2_wdl_dacc_pos_count.iter_mut().for_each(|x| *x = 0);
        self.l2_wdl_dacc_neg_count.iter_mut().for_each(|x| *x = 0);
        self.l2_cp_wdl_dot_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_cp_dacc_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_cp_dacc_sq_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_cp_dacc_pos_count.iter_mut().for_each(|x| *x = 0);
        self.ft_cp_dacc_neg_count.iter_mut().for_each(|x| *x = 0);
        self.ft_wdl_dacc_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_wdl_dacc_sq_sum.iter_mut().for_each(|x| *x = 0.0);
        self.ft_wdl_dacc_pos_count.iter_mut().for_each(|x| *x = 0);
        self.ft_wdl_dacc_neg_count.iter_mut().for_each(|x| *x = 0);
        self.ft_cp_wdl_dot_sum.iter_mut().for_each(|x| *x = 0.0);
        self.cp_ft_grad_norm_sum = 0.0;
        self.cp_ft_grad_norm_sum_sq = 0.0;
        self.wdl_ft_grad_norm_sum = 0.0;
        self.wdl_ft_grad_norm_sum_sq = 0.0;
        self.cp_l2_grad_norm_sum = 0.0;
        self.cp_l2_grad_norm_sum_sq = 0.0;
        self.wdl_l2_grad_norm_sum = 0.0;
        self.wdl_l2_grad_norm_sum_sq = 0.0;
        self.cp_out_grad_norm_sum = 0.0;
        self.cp_out_grad_norm_sum_sq = 0.0;
        self.wdl_out_grad_norm_sum = 0.0;
        self.wdl_out_grad_norm_sum_sq = 0.0;
        self.cp_target_sum = 0.0;
        self.cp_target_sum_sq = 0.0;
        self.wdl_target_sum = 0.0;
        self.wdl_target_sum_sq = 0.0;
        self.prediction_sum = 0.0;
        self.prediction_sum_sq = 0.0;
        self.cp_residual_sum = 0.0;
        self.cp_residual_sum_sq = 0.0;
        self.wdl_residual_sum = 0.0;
        self.wdl_residual_sum_sq = 0.0;
        self.cp_d_output_sum = 0.0;
        self.cp_d_output_sum_sq = 0.0;
        self.wdl_d_output_sum = 0.0;
        self.wdl_d_output_sum_sq = 0.0;
        self.sample_grad_records.clear();
        self.sample_grad_prev_d_l2_acc = None;
        self.sample_grad_running_mean_d_l2_acc = [0.0; L2];
        self.sample_grad_running_count = 0;
        self.shadow_trace_records.clear();
        self.masked_position_count = 0;
        self.conflict_group = ConflictGroupStats::default();
        self.nonconflict_group = ConflictGroupStats::default();
        // Re-seeded identically every epoch: the *pattern* of which
        // eligibility-index gets selected is reproducible epoch to epoch,
        // even though the board actually occupying that index differs
        // (per-epoch `--shuffle-seed` reordering) -- see
        // `Trainer::rate_matched_should_mask`'s doc comment.
        self.rate_matched_remaining_needed = self.diagnostic_rate_matched_mask_count;
        self.rate_matched_remaining_pool = self.diagnostic_rate_matched_mask_total;
        self.rate_matched_rng = Lcg(self.diagnostic_rate_matched_mask_seed ^ 0xA5A5_5A5A_1234_5678);
    }

    /// Exact "K of N" unbiased streaming selection: decides, causally and
    /// without knowing future positions, whether *this* eligible position
    /// (the next one in encounter order) is one of the
    /// `diagnostic_rate_matched_mask_count` positions to mask out of
    /// `diagnostic_rate_matched_mask_total` total -- the standard
    /// online algorithm for sampling exactly K of a stream of N known
    /// length: include with probability `remaining_needed/remaining_pool`,
    /// which guarantees exactly K inclusions by the time the pool is
    /// exhausted, and spreads selections roughly evenly across the stream
    /// (no periodic or boundary-clustered bias) because each remaining
    /// item has equal inclusion probability at every step. Never reads
    /// `score`/`eval_teacher`/`wdl_target` -- by construction, independent
    /// of the teacher-conflict signal.
    fn rate_matched_should_mask(&mut self) -> bool {
        if self.rate_matched_remaining_pool == 0 {
            return false;
        }
        let r = self.rate_matched_rng.next_u64() as f64 / u64::MAX as f64;
        let threshold =
            self.rate_matched_remaining_needed as f64 / self.rate_matched_remaining_pool as f64;
        let select = r < threshold;
        if select {
            self.rate_matched_remaining_needed =
                self.rate_matched_remaining_needed.saturating_sub(1);
        }
        self.rate_matched_remaining_pool -= 1;
        select
    }
}

// ---- Active feature extraction ----

// Not named `tests.rs`: cargo-llvm-cov drops such files from the coverage gate.
#[cfg(test)]
#[path = "trainer/unit.rs"]
mod tests;
