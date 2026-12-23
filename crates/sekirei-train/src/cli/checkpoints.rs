use crate::*;

/// Activates the evaluator used at teacher-search leaves and returns its
/// stable cache/resume identity. Material remains the default and preserves
/// all previous behavior. A fixed NNUE teacher is loaded once for the process;
/// its weight-byte hash prevents cache or resume reuse with another teacher.
pub(crate) fn configure_teacher(args: &Args) -> Result<String, String> {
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
pub(crate) fn validate_nnue_output_metadata(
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
pub(crate) fn load_initial_weights(
    args: &Args,
) -> Result<Option<(trainer::TrainWeights, String)>, String> {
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
pub(crate) fn resume_config_fingerprint(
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

/// A binary `SEKIRW01` checkpoint intentionally has no semantic tag so old
/// engines remain able to read it.  Residual candidates therefore carry this
/// adjacent, atomically-written declaration; consumers must default missing
/// sidecars to `absolute`, never infer a residual mode from parameter values.
pub(crate) fn save_output_mode_sidecar(output: &Path, mode: NnueOutput) -> io::Result<()> {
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
pub(crate) fn save_checkpoint_meta(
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
