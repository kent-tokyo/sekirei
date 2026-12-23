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
mod cli;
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

use cli::*;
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
#[path = "cli/tests.rs"]
mod tests;
