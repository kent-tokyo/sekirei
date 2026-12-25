//! CSA-games modes: opening book, export, evaluation only and training.

use crate::*;

pub(crate) fn run_csa_games(
    args: &Args,
    teacher_identity: &str,
    initial_weights: Option<&(trainer::TrainWeights, String)>,
    git_commit: Option<&str>,
) {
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
        build_opening_book(args, book_path, &files, &games);
        return;
    }

    // Export mode: write observations JSONL for quietset, then exit
    if let Some(export_path) = &args.export {
        export_observations(args, export_path, &games);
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
        args,
        &format!("legacy-csa:{ds_hash:016x}"),
        split_h,
        teacher_identity,
        initial_weights
            .as_ref()
            .map(|(_, identity)| identity.as_str()),
    );
    let mut trainer = new_trainer(args);
    let mut resumed = restore_trainer_state(
        args,
        &mut trainer,
        &resume_fingerprint,
        initial_weights,
        "next_game_index",
    );
    let resume_epoch_completed = resumed.epoch_completed;
    let mut resume_cursor = resumed.cursor;

    if let Some(eval_ckpt) = &args.eval_only {
        evaluate_only(
            args,
            eval_ckpt,
            teacher_identity,
            trainer,
            &games,
            &valid_idxs,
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
    let mut teacher_cache: HashMap<String, i32> = reused_teacher_cache(args, teacher_identity);
    teacher_cache.extend(std::mem::take(&mut resumed.teacher_cache));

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
            eval_validation_set(&mut trainer, &games, &valid_idxs, args, &mut teacher_cache);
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
                teacher_identity,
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
            args,
            teacher_identity,
            epoch,
            trainer.total_count,
            vcount,
            Some(train_idxs.len() as u64),
            Some(valid_idxs.len() as u64),
            split_h,
            &diag,
            git_commit,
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

    save_final_outputs(
        args,
        &trainer,
        best_valid_checkpoint.as_deref(),
        best_valid_loss,
    );
}

/// Builds a statistical opening book from the (already min-rate-filtered) games,
/// with a manifest of its inputs.
fn build_opening_book(args: &Args, book_path: &Path, files: &[PathBuf], games: &[CsaGame]) {
    eprintln!(
        "Book mode → {:?}  max_ply={} min_count={}",
        book_path, args.book_max_ply, args.book_min_count
    );
    let corpus_sha256 = corpus_sha256(files).unwrap_or_else(|error| {
        eprintln!("Cannot identify opening-book corpus: {error}");
        std::process::exit(1);
    });
    let mut build_report = None;
    if let Err(e) = write_atomic_stream(book_path, |out| {
        build_report = Some(book::build_book(
            games,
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
            output_format: "sekirei-book-jsonl-v2",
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
}

/// Writes observations JSONL for quietset.
fn export_observations(args: &Args, export_path: &Path, games: &[CsaGame]) {
    eprintln!("Export mode → {:?}  depths={:?}", export_path, args.depths);
    if let Err(e) = write_atomic_stream(export_path, |out| {
        for game in games {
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
}

/// `--eval-only`: back-applies the common cross-λ validation metrics
/// (see `docs/experiments/gate_b_lambda07.md`'s 2026-07-14 correction)
/// to an already-trained checkpoint using this same seed/split/λ
/// recipe -- loads the checkpoint in place of the freshly initialised
/// weights, runs one validation pass, prints, and exits without
/// training or saving anything.
///
/// Uses `read_weights`, not `load_weights`: the latter also flips the
/// global `nnue::weights_active()` flag that `Searcher`'s leaf
/// evaluation checks, which would silently redirect the teacher-search
/// itself onto the checkpoint being scored (instead of its normal fixed
/// material-count baseline) -- making the "teacher" circular with the
/// candidate and defeating the entire point of a common yardstick.
fn evaluate_only(
    args: &Args,
    eval_ckpt: &Path,
    teacher_identity: &str,
    mut trainer: Trainer,
    games: &[CsaGame],
    valid_idxs: &[usize],
) {
    let nn = match sekirei_core::nnue::read_weights(eval_ckpt) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("eval-only: failed to load {:?}: {e}", eval_ckpt);
            std::process::exit(1);
        }
    };
    trainer.weights = trainer::TrainWeights::from_nnue_weights(&nn);
    let mut cache = reused_teacher_cache(args, teacher_identity);
    let stats = eval_validation_set(&mut trainer, games, valid_idxs, args, &mut cache);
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
}
