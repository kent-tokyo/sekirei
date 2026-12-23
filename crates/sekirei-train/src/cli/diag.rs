use crate::*;

/// Folds `Trainer::eval_game` over every game in `valid_idxs` -- the CSA
/// path's validation pass, shared by the per-epoch loop and `--eval-only`
/// (which runs it once against an externally loaded checkpoint instead of
/// a just-trained one).
pub(crate) fn eval_validation_set(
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
pub(crate) fn build_diag(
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
pub(crate) fn print_grad_diag_lines(diag: &diagnostics::EpochDiagnostics, train_count: u64) {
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
pub(crate) fn save_trace_json(
    path: &Path,
    snapshots: &[diagnostics::TraceSnapshot],
) -> std::io::Result<()> {
    if snapshots.is_empty() {
        return Ok(());
    }
    let json = serde_json::to_string_pretty(snapshots)?;
    write_atomic(path, json.as_bytes())
}

/// One JSON object per line (not a pretty array like `save_trace_json`) --
/// `--sample-grad-trace` can record hundreds of positions per epoch, and
/// the Stage 2 offline analyzer streams this file line by line.
pub(crate) fn save_sample_grad_jsonl(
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
pub(crate) fn load_shadow_trace_probe_boards(path: &Path) -> std::io::Result<Vec<Board>> {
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
pub(crate) fn save_shadow_trace_jsonl(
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
pub(crate) fn save_weight_snapshots(checkpoint: &Path, snapshots: &[(u64, trainer::TrainWeights)]) {
    for (pos, w) in snapshots {
        let nn = w.to_nnue_weights();
        let path = checkpoint.with_extension(format!("pos{pos}.bin"));
        match sekirei_core::nnue::save_weights(&nn, &path) {
            Ok(_) => eprintln!("  weights   → {:?} (pos {pos})", path),
            Err(e) => eprintln!("  weight snapshot save failed (pos {pos}): {e}"),
        }
    }
}
