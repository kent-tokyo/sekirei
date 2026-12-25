//! Root-ranking training mode (`--ranking-pairs`).

use crate::*;

pub(crate) fn run_ranking(
    args: &Args,
    pair_path: &Path,
    initial_weights: Option<&(trainer::TrainWeights, String)>,
    git_commit: Option<&str>,
) {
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
                            .map(|(board, higher, lower, _, _)| (board.clone(), *higher, *lower))
                            .collect();
                        sum += trainer.train_ranking_batch(&pair_batch, ranking_output_mode) as f64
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
                            .map(|(_, board, higher, lower, _, _)| (board.clone(), *higher, *lower))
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
}
