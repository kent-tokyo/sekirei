//! Setup and output steps shared by the positions and CSA-games training modes.

use crate::*;

/// A trainer with the targets, clipping and diagnostics the arguments ask for.
pub(crate) fn new_trainer(args: &Args) -> Trainer {
    let mut trainer = Trainer::new(args.init_seed, args.l2_bias_init);
    trainer.set_residual_material_target(args.nnue_output == NnueOutput::ResidualMaterial);
    trainer.teacher_time_limit = args.label_time_ms.map(Duration::from_millis);
    trainer.teacher_node_limit = args.label_nodes;
    trainer.teacher_score_cap = args.teacher_score_cap;
    trainer.search_target_weight = args.search_target_weight;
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
    trainer
}

/// What a resume checkpoint said had already been done.
pub(crate) struct Resumed {
    pub(crate) epoch_completed: u64,
    pub(crate) cursor: usize,
    pub(crate) teacher_cache: HashMap<String, i32>,
}

/// Loads the weights the run starts from: a full resume checkpoint, an Adam
/// checkpoint or `--init-weights`, in that order. Exits on a bad checkpoint.
/// `cursor_label` names the resume cursor in the messages.
pub(crate) fn restore_trainer_state(
    args: &Args,
    trainer: &mut Trainer,
    resume_fingerprint: &str,
    initial_weights: Option<&(trainer::TrainWeights, String)>,
    cursor_label: &str,
) -> Resumed {
    let mut resume_epoch_completed = 0u64;
    let mut resume_cursor = 0usize;
    let mut resume_teacher_cache = HashMap::new();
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
            "  resumed complete state from {:?} (epoch={}, {cursor_label}={})",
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
    Resumed {
        epoch_completed: resume_epoch_completed,
        cursor: resume_cursor,
        teacher_cache: resume_teacher_cache,
    }
}

/// The `--teacher-cache` contents when `--reuse-teacher-cache` is set.
pub(crate) fn reused_teacher_cache(args: &Args, teacher_identity: &str) -> HashMap<String, i32> {
    if !args.reuse_teacher_cache {
        return HashMap::new();
    }
    match &args.teacher_cache_path {
        Some(path) => teacher_cache::load(path, args.label_depth, teacher_identity),
        None => {
            eprintln!("error: --reuse-teacher-cache requires --teacher-cache <path>");
            std::process::exit(1);
        }
    }
}

/// Writes the weights, Adam state and resume state of a finished epoch.
/// `saved` is the word the calling mode adds to its progress lines. Returns the
/// quantized weights and the checkpoint's hash (0 if it could not be read).
pub(crate) fn save_epoch_checkpoint(
    trainer: &Trainer,
    checkpoint: &Path,
    epoch: usize,
    resume_fingerprint: &str,
    teacher_cache: &HashMap<String, i32>,
    saved: &str,
) -> (sekirei_core::nnue::NnueWeights, u64) {
    let w = trainer.weights.to_nnue_weights();
    let mut ckpt_hash = 0u64;
    match save_weights(&w, checkpoint) {
        Ok(_) => {
            eprintln!("  checkpoint{saved} → {:?}", checkpoint);
            match fs::read(checkpoint) {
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
        eprintln!("  Adam checkpoint{saved} → {:?}", adam_checkpoint);
    }
    let resume_checkpoint = checkpoint.with_extension("resume.json");
    if let Err(e) = trainer.weights.save_resume_checkpoint_with_cache(
        &resume_checkpoint,
        epoch as u64,
        0,
        resume_fingerprint,
        teacher_cache,
    ) {
        eprintln!("  resume checkpoint save failed: {e}");
    } else {
        eprintln!("  resume checkpoint{saved} → {:?}", resume_checkpoint);
    }
    (w, ckpt_hash)
}

/// The per-epoch `diag:` progress line.
pub(crate) fn diag_line(diag: &diagnostics::EpochDiagnostics) -> String {
    format!(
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
    )
}

/// Writes the optional traces and weight snapshots collected during an epoch.
/// `pad` aligns the trace line with the calling mode's other lines.
pub(crate) fn save_epoch_traces(trainer: &Trainer, checkpoint: &Path, pad: &str) {
    let trace_path = checkpoint.with_extension("trace.json");
    if let Err(e) = save_trace_json(&trace_path, &trainer.trace_snapshots) {
        eprintln!("  trace save failed: {e}");
    } else if !trainer.trace_snapshots.is_empty() {
        eprintln!("  trace    {pad}→ {:?}", trace_path);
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
    save_weight_snapshots(checkpoint, &trainer.weight_snapshots);
}

/// Copies the best-validation checkpoint and writes the final weights.
pub(crate) fn save_final_outputs(
    args: &Args,
    trainer: &Trainer,
    best_valid_checkpoint: Option<&Path>,
    best_valid_loss: f64,
) {
    if let Some(best_ckpt) = best_valid_checkpoint {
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
