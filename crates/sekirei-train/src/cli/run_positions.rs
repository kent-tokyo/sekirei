//! Positions training mode (`--positions`).

use crate::*;

pub(crate) fn run_positions(
    args: &Args,
    pos_path: &Path,
    teacher_identity: &str,
    initial_weights: Option<&(trainer::TrainWeights, String)>,
    git_commit: Option<&str>,
) {
    eprintln!("Positions mode: loading {:?}", pos_path);
    let mut dataset_paths = vec![pos_path.to_path_buf()];
    if let Some(path) = &args.validation_positions_path {
        dataset_paths.push(path.clone());
    }
    let ds_hash = dataset_hash(&dataset_paths);
    let loaded = position_result(load_position_inputs(args));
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
    let mut combined_cache: HashMap<String, i32> = reused_teacher_cache(args, teacher_identity);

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
        args,
        &dataset_content_identity,
        split_h,
        teacher_identity,
        initial_weights
            .as_ref()
            .map(|(_, identity)| identity.as_str()),
    );
    let mut trainer = new_trainer(args);
    trainer.exclude_mate_labels = args.exclude_mate_labels;
    let mut resumed = restore_trainer_state(
        args,
        &mut trainer,
        &resume_fingerprint,
        initial_weights,
        "next_data_index",
    );
    let resume_epoch_completed = resumed.epoch_completed;
    let mut resume_cursor = resumed.cursor;
    combined_cache.extend(std::mem::take(&mut resumed.teacher_cache));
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
                    teacher_identity,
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
            args,
            teacher_identity,
            epoch,
            trainer.total_count,
            valid_count,
            None, // positions path has no game grouping
            None,
            split_h,
            &diag,
            git_commit,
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

        // Valid-loss-based best checkpoint. Only tracked when
        // validation is actually on -- with no held-out set there is
        // no valid loss to select by, and `vcount==0` would otherwise
        // make every epoch tie at 0.0.
        if !valid_samples.is_empty() && vcount > 0 && vloss_raw < best_valid_loss {
            best_valid_loss = vloss_raw;
            best_valid_checkpoint = Some(checkpoint.clone());
        }
    }

    save_final_outputs(
        args,
        &trainer,
        best_valid_checkpoint.as_deref(),
        best_valid_loss,
    );
}
