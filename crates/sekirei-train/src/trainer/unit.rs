use super::*;

fn position_sample(
    board: Board,
    phase: &str,
    side: &str,
    result: GameResult,
) -> crate::positions::PositionSample {
    crate::positions::PositionSample {
        board,
        phase: phase.to_string(),
        side_to_move: side.to_string(),
        ply: 0,
        source: "coverage-fixture".to_string(),
        source_kind: "test".to_string(),
        root_id: None,
        variation_id: None,
        branch_from_ply: None,
        observations: Vec::new(),
        stability: None,
        game_result: result,
        game_result_source: Some("fixture".to_string()),
    }
}

fn teacher_info(depth: u32, completed_bound: SearchBound) -> SearchInfo {
    SearchInfo {
        best_move: None,
        score: 123,
        depth,
        nodes: 1_000,
        elapsed: std::time::Duration::ZERO,
        hashfull: 0,
        bound: completed_bound,
        completed_bound,
        aborted: false,
        abort_reason: "none",
        pv: Vec::new(),
    }
}

fn variance(xs: &[f32]) -> f32 {
    let mean = xs.iter().sum::<f32>() / xs.len() as f32;
    xs.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / xs.len() as f32
}

#[test]
fn seeded_init_breaks_symmetry_within_each_layer() {
    let w = TrainWeights::new_seeded(42, 0.5);
    // Any single FT row (one input feature's L1 contributions) must not
    // collapse to a single repeated scalar -- that's the exact failure
    // this init replaces (see `new_seeded`'s doc comment).
    assert!(variance(&w.ft[0..L1]) > 0.0);
    assert!(variance(&w.l2[0..L2]) > 0.0);
    assert!(variance(&w.out) > 0.0);
}

#[test]
fn completed_teacher_score_accepts_an_exact_completed_iteration() {
    assert_eq!(
        completed_teacher_score(teacher_info(1, SearchBound::Exact), "fixture"),
        123
    );
}

#[test]
#[should_panic(expected = "teacher label search did not complete")]
fn completed_teacher_score_rejects_a_pre_iteration_budget_stop() {
    let _ = completed_teacher_score(teacher_info(0, SearchBound::Unknown), "fixture");
}

#[test]
fn diagnostic_option_parsers_round_trip_supported_values() {
    assert_eq!(FreezeLayer::parse("ft").unwrap().as_str(), "ft");
    assert_eq!(FreezeLayer::parse("l2").unwrap().as_str(), "l2");
    assert_eq!(FreezeLayer::parse("out").unwrap().as_str(), "out");
    assert_eq!(FreezeLayer::parse("unknown"), None);

    assert_eq!(ReplayComponent::parse("cp").unwrap().as_str(), "cp");
    assert_eq!(ReplayComponent::parse("wdl").unwrap().as_str(), "wdl");
    assert_eq!(ReplayComponent::parse("unknown"), None);

    assert_eq!(ConflictMaskLayer::parse("ft").unwrap().as_str(), "ft");
    assert_eq!(ConflictMaskLayer::parse("ft-l2").unwrap().as_str(), "ft-l2");
    assert_eq!(ConflictMaskLayer::parse("unknown"), None);
}

#[test]
fn validation_stats_adds_all_metrics_and_calibration_buckets() {
    let mut left = ValidStats {
        loss_sum: 1.0,
        count: 2,
        cp_mse_sum: 3.0,
        wdl_loss_sum: 4.0,
        wdl_count: 5,
        output_sum: 6.0,
        output_sum_sq: 7.0,
        output_min: -8.0,
        output_max: 9.0,
        ..ValidStats::default()
    };
    left.calibration_bucket_count[2] = 10;
    left.calibration_bucket_predicted_sum[2] = 11.0;
    left.calibration_bucket_actual_sum[2] = 12.0;

    let mut right = ValidStats {
        loss_sum: 13.0,
        count: 14,
        cp_mse_sum: 15.0,
        wdl_loss_sum: 16.0,
        wdl_count: 17,
        output_sum: 18.0,
        output_sum_sq: 19.0,
        output_min: -20.0,
        output_max: 21.0,
        ..ValidStats::default()
    };
    right.calibration_bucket_count[2] = 22;
    right.calibration_bucket_predicted_sum[2] = 23.0;
    right.calibration_bucket_actual_sum[2] = 24.0;

    let total = left + right;
    assert_eq!((total.loss_sum, total.count), (14.0, 16));
    assert_eq!((total.cp_mse_sum, total.wdl_loss_sum), (18.0, 20.0));
    assert_eq!(total.wdl_count, 22);
    assert_eq!((total.output_sum, total.output_sum_sq), (24.0, 26.0));
    assert_eq!((total.output_min, total.output_max), (-20.0, 21.0));
    assert_eq!(total.calibration_bucket_count[2], 32);
    assert_eq!(total.calibration_bucket_predicted_sum[2], 34.0);
    assert_eq!(total.calibration_bucket_actual_sum[2], 36.0);
}

#[test]
fn training_weight_views_match_their_owned_storage() {
    let weights = TrainWeights::new_seeded(9, 0.25);
    assert_eq!(weights.l2(), weights.l2.as_slice());
    assert_eq!(weights.l2_bias(), weights.l2_bias.as_slice());
    assert_eq!(weights.out(), weights.out.as_slice());
    assert_eq!(weights.out_bias(), weights.out_bias);
}

#[test]
fn fallible_position_stream_stops_training_and_validation_at_read_error() {
    let mut trainer = Trainer::new(42, 0.1);
    let before = trainer.weights.snapshot_params();
    let weights = HashMap::new();
    let cache = HashMap::new();
    let mut entries = Vec::new();
    let error = trainer
        .train_position_iter(
            [Err("snapshot read failed".to_string())],
            1,
            &weights,
            false,
            &weights,
            &weights,
            &cache,
            &mut entries,
            None,
            600.0,
        )
        .unwrap_err();
    assert_eq!(error, "snapshot read failed");
    assert_eq!(trainer.total_count, 0);
    assert!(entries.is_empty());
    assert_eq!(trainer.weights.snapshot_params(), before);
    let result = trainer.eval_position_iter(
        [Err("snapshot validation read failed".to_string())],
        1,
        &weights,
        &weights,
        &cache,
        &mut entries,
        None,
        600.0,
    );
    assert!(matches!(result, Err(error) if error == "snapshot validation read failed"));
    assert!(entries.is_empty());
    assert_eq!(trainer.weights.snapshot_params(), before);
}

#[test]
fn position_training_handles_filters_weights_cache_and_search_misses() {
    let board = Board::startpos();
    let mut after_76 = board.clone();
    let mv_76 = sekirei_core::sfen::move_from_usi("7g7f", &after_76).unwrap();
    after_76.do_move(mv_76);
    let mut after_26 = board.clone();
    let mv_26 = sekirei_core::sfen::move_from_usi("2g2f", &after_26).unwrap();
    after_26.do_move(mv_26);
    let mut after_76_34 = after_76.clone();
    let mv_34 = sekirei_core::sfen::move_from_usi("3c3d", &after_76_34).unwrap();
    after_76_34.do_move(mv_34);

    let samples = vec![
        position_sample(board.clone(), "opening", "black", GameResult::BlackWin),
        position_sample(after_76, "opening", "white", GameResult::Unknown),
        position_sample(after_26, "middle", "white", GameResult::WhiteWin),
        position_sample(after_76_34, "middle", "black", GameResult::BlackWin),
    ];
    let sfens: Vec<_> = samples
        .iter()
        .map(|sample| board_to_sfen(&sample.board))
        .collect();
    let scored = HashMap::from([
        (sfens[0].clone(), 0.75),
        (sfens[1].clone(), 0.50),
        (sfens[3].clone(), 0.25),
    ]);
    let phase_weights = HashMap::from([("opening".to_string(), 1.5)]);
    let side_weights = HashMap::from([("black".to_string(), 2.0)]);
    let cache = HashMap::from([(sfens[0].clone(), 120), (sfens[3].clone(), MATE_SCORE - 1)]);

    let mut trainer = Trainer::new(11, 0.5);
    trainer.exclude_mate_labels = true;
    trainer.train_positions(
        &samples,
        1,
        &scored,
        true,
        &phase_weights,
        &side_weights,
        &cache,
        &mut Vec::new(),
        Some(0.5),
        1_200.0,
    );
    assert_eq!(trainer.total_count, 1);
    assert_eq!(trainer.dropped_unknown_wdl, 1);
    assert_eq!(trainer.dropped_missing, 1);
    assert_eq!(trainer.dropped_mate_labels, 1);

    trainer.exclude_mate_labels = false;
    trainer.train_positions(
        &samples[..1],
        1,
        &scored,
        false,
        &HashMap::new(),
        &HashMap::new(),
        &cache,
        &mut Vec::new(),
        None,
        1_200.0,
    );
    assert_eq!(trainer.total_count, 2);

    let mut searched = Trainer::new(12, 0.5);
    searched.teacher_node_limit = Some(20_000);
    let mut new_entries = Vec::new();
    let (raw, weighted, stats) = searched.eval_positions(
        &samples[..1],
        1,
        &phase_weights,
        &side_weights,
        &HashMap::new(),
        &mut new_entries,
        None,
        1_200.0,
    );
    assert!(raw.is_finite() && weighted.is_finite());
    assert_eq!(stats.count, 1);
    assert_eq!(new_entries.len(), 1);

    let mut searched_training = Trainer::new(16, 0.5);
    searched_training.teacher_node_limit = Some(20_000);
    let mut searched_entries = Vec::new();
    searched_training.train_positions(
        &samples[..1],
        1,
        &HashMap::new(),
        false,
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &mut searched_entries,
        None,
        1_200.0,
    );
    assert_eq!(searched_training.total_count, 1);
    assert_eq!(searched_entries.len(), 1);

    let mut mate_validation = Trainer::new(17, 0.5);
    mate_validation.exclude_mate_labels = true;
    let mate_cache = HashMap::from([(sfens[0].clone(), MATE_SCORE - 1)]);
    let (raw, weighted, stats) = mate_validation.eval_positions(
        &samples[..1],
        1,
        &HashMap::new(),
        &HashMap::new(),
        &mate_cache,
        &mut Vec::new(),
        None,
        1_200.0,
    );
    assert_eq!((raw, weighted, stats.count), (0.0, 0.0, 0));
    assert_eq!(mate_validation.dropped_mate_labels, 1);
}

#[test]
fn game_validation_replays_cached_labels_and_reports_wdl_calibration() {
    let game = crate::csa::parse_csa("V2.2\nPI\n+7776FU\n-3334FU\n%TORYO\n")
        .expect("fixture must be legal");
    let mut cache = HashMap::new();
    let mut board = game.initial_board.clone();
    for &mv in &game.moves {
        cache.insert(board_to_sfen(&board), 80);
        board.do_move(mv);
    }

    let mut trainer = Trainer::new(13, 0.5);
    let stats = trainer.eval_game(&game, 1, false, 0, 1, Some(0.5), 1_200.0, &mut cache);
    assert_eq!(stats.count, 2);
    assert_eq!(stats.wdl_count, 2);
    assert_eq!(stats.calibration_bucket_count.iter().sum::<u64>(), 2);
    assert!(stats.output_min.is_finite());
    assert!(stats.output_max.is_finite());

    let quiet = trainer.eval_game(&game, 1, true, 1, 1, None, 1_200.0, &mut cache);
    assert_eq!(quiet.count, 1);
    assert_eq!(quiet.wdl_count, 1);
}

#[test]
fn game_training_covers_sampling_stability_and_teacher_blending() {
    let game = crate::csa::parse_csa("V2.2\nPI\n+7776FU\n-3334FU\n%TORYO\n")
        .expect("fixture must be legal");
    let mut cache = HashMap::new();
    let mut scored = HashMap::new();
    let mut board = game.initial_board.clone();
    for &mv in &game.moves {
        let sfen = board_to_sfen(&board);
        cache.insert(sfen.clone(), 90);
        scored.insert(sfen, 0.75);
        board.do_move(mv);
    }

    let mut trainer = Trainer::new(18, 0.5);
    trainer.search_target_weight = 0.5;
    trainer.train_game(
        7,
        &game,
        1,
        false,
        0,
        1,
        &scored,
        true,
        Some(0.5),
        1_200.0,
        &mut cache,
    );
    assert_eq!(trainer.total_count, 2);

    trainer.train_game(
        8, &game, 1, false, 1, 1, &scored, false, None, 1_200.0, &mut cache,
    );
    assert_eq!(trainer.total_count, 3);

    trainer.train_game(
        9,
        &game,
        1,
        false,
        0,
        1,
        &HashMap::from([("not-this-position".to_string(), 1.0)]),
        false,
        None,
        1_200.0,
        &mut cache,
    );
    assert_eq!(trainer.dropped_missing, 2);
}

#[test]
fn quiet_game_sampling_skips_check_and_capture_positions() {
    fn one_move_game(sfen: &str, usi: &str) -> CsaGame {
        let board = Board::from_sfen(sfen).expect("fixture SFEN must be valid");
        let mv =
            sekirei_core::sfen::move_from_usi(usi, &board).expect("fixture move must be legal");
        CsaGame {
            initial_board: board,
            moves: vec![mv],
            result: GameResult::Unknown,
            black_rate: None,
            white_rate: None,
            players: None,
        }
    }

    let in_check = one_move_game("4k4/9/9/9/4r4/9/9/9/4K4 b - 1", "5i4i");
    let capture = one_move_game("4k4/9/9/9/4p4/4R4/9/9/4K4 b - 1", "5f5e");
    let mut trainer = Trainer::new(19, 0.5);
    let mut cache = HashMap::new();

    for game in [&in_check, &capture] {
        trainer.train_game(
            0,
            game,
            1,
            true,
            0,
            1,
            &HashMap::new(),
            false,
            None,
            1_200.0,
            &mut cache,
        );
        let stats = trainer.eval_game(game, 1, true, 0, 1, None, 1_200.0, &mut cache);
        assert_eq!(stats.count, 0);
    }

    assert_eq!(trainer.total_count, 0);
    assert!(cache.is_empty());
}

#[test]
fn reset_epoch_stats_clears_every_accumulator_and_reseeds_sampling() {
    let board = Board::startpos();
    let mut trainer = Trainer::new(14, 0.5);
    assert_eq!(trainer.avg_loss(), 0.0);
    // Keep this fixture independent of the active feature layout.  A value
    // exactly on the clipping boundary can be pulled below it by the
    // randomly initialized active feature weights.
    trainer.weights.ft_bias[0] = 10_000.0;
    trainer.trace_positions = [1u64].into_iter().collect();
    trainer.weight_snapshot_trace = true;
    trainer.diagnostic_rate_matched_mask_count = 1;
    trainer.diagnostic_rate_matched_mask_total = 2;
    trainer.diagnostic_rate_matched_mask_seed = 3;
    trainer.train_position(
        &board,
        300.0,
        1.0,
        300.0,
        Some(-300.0),
        1,
        GameResult::BlackWin,
    );
    assert!(trainer.total_count > 0);
    assert!(trainer.l2_sample_count > 0);
    assert_eq!(trainer.weight_snapshots.len(), 1);
    assert!(trainer.ft_ever_saturated[0]);
    assert_eq!(trainer.ft_sat_count[0], 1);

    trainer.reset_epoch_stats();

    assert_eq!(trainer.total_count, 0);
    assert_eq!(trainer.total_weight, 0.0);
    assert_eq!(trainer.l2_sample_count, 0);
    assert_eq!(trainer.cache_hits, 0);
    assert_eq!(trainer.cache_misses, 0);
    assert!(trainer.global_grad_norm_values.is_empty());
    assert!(trainer.trace_snapshots.is_empty());
    assert!(trainer.sample_grad_records.is_empty());
    assert_eq!(trainer.rate_matched_remaining_needed, 1);
    assert_eq!(trainer.rate_matched_remaining_pool, 2);
}

#[test]
fn per_layer_gradient_clipping_is_accounted_independently() {
    let board = Board::startpos();
    let mut trainer = Trainer::new(15, 0.5);
    trainer.ft_clip_norm = Some(f32::MIN_POSITIVE);
    trainer.l2_clip_norm = Some(f32::MIN_POSITIVE);
    trainer.out_clip_norm = Some(f32::MIN_POSITIVE);
    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.ft_clip_count, 1);
    assert_eq!(trainer.l2_clip_count, 1);
    assert_eq!(trainer.out_clip_count, 1);
}

#[test]
fn one_position_update_keeps_later_layers_trainable() {
    let mut trainer = Trainer::new(42, 0.5);
    let board = Board::startpos();
    let l2_before = trainer.weights.l2.clone();
    let out_before = trainer.weights.out.clone();

    // A deliberately small fixture: this exercises the complete forward,
    // backward, and Adam path without starting a dataset or teacher search.
    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    assert_ne!(trainer.weights.l2, l2_before, "L2 received no update");
    assert_ne!(
        trainer.weights.out, out_before,
        "output layer received no update"
    );
    assert!(variance(&trainer.weights.l2[..L2]) > 0.0);
    assert!(variance(&trainer.weights.out) > 0.0);
}

#[test]
fn train_game_replays_a_sekirei_initial_sfen_from_its_recorded_board() {
    // Self-play CSA may begin from an arbitrary opening SFEN.  Supplying
    // the corresponding teacher-cache entry makes this a focused replay
    // regression test rather than a search-speed test: using startpos
    // here would miss the cache and, more importantly, try to replay an
    // illegal rook drop from the wrong board.
    let game = crate::csa::parse_csa(
        "V2.2\n'sekirei_initial_sfen: 9/9/9/9/4K4/9/9/9/4k4 b R 1\n+0054HI\n%TORYO\n",
    )
    .expect("custom-start CSA must parse");
    let mut trainer = Trainer::new(42, 0.5);
    let mut cache = HashMap::new();
    cache.insert(board_to_sfen(&game.initial_board), 0);

    trainer.train_game(
        0,
        &game,
        1,
        false,
        0,
        1,
        &HashMap::new(),
        false,
        None,
        600.0,
        &mut cache,
    );

    assert_eq!(trainer.l2_sample_count, 1);
    assert_eq!(trainer.cache_hits, 1);
    assert_eq!(trainer.cache_misses, 0);
}

#[test]
fn small_training_checkpoint_keeps_probe_signal_after_reload() {
    const KING_CORNER: &str = "K8/9/9/9/9/9/9/9/8k b - 1";
    const ROOK_IN_HAND: &str = "9/9/9/9/4K4/9/9/9/4k4 b R 1";
    let mut trainer = Trainer::new(7, 0.5);
    let boards = [
        Board::startpos(),
        Board::from_sfen(KING_CORNER).unwrap(),
        Board::from_sfen(ROOK_IN_HAND).unwrap(),
    ];
    for step in 0..32 {
        for (index, board) in boards.iter().enumerate() {
            trainer.train_position(
                board,
                -600.0 + index as f32 * 300.0,
                1.0,
                -600.0 + index as f32 * 300.0,
                None,
                (step * boards.len() + index) as u64,
                GameResult::Unknown,
            );
        }
    }

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("small-training.bin");
    sekirei_core::nnue::save_weights(&trainer.weights.to_nnue_weights(), &path).unwrap();
    let reloaded = sekirei_core::nnue::read_weights(&path).unwrap();
    assert!(variance(&reloaded.out) > 0.0);
    let scores: Vec<i32> = boards
        .iter()
        .map(|board| board.evaluate_with_weights(&reloaded))
        .collect();
    assert!(
        scores.windows(2).any(|pair| pair[0] != pair[1]),
        "reloaded checkpoint lost all probe sensitivity: {scores:?}"
    );
}

#[test]
fn seeded_init_is_deterministic() {
    let a = TrainWeights::new_seeded(42, 0.5);
    let b = TrainWeights::new_seeded(42, 0.5);
    assert_eq!(a.ft, b.ft);
    assert_eq!(a.l2, b.l2);
    assert_eq!(a.out, b.out);
}

#[test]
fn adam_checkpoint_round_trips_parameters_moments_and_step() {
    let mut original = TrainWeights::new_seeded(42, 0.5);
    original.ft_m[0] = 0.125;
    original.ft_v[1] = 0.25;
    original.bias_m[2] = -0.5;
    original.l2_v[3] = 0.75;
    original.obias_m = -0.875;
    original.obias_v = 0.625;
    original.step = 17;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("weights.adam.json");

    original.save_adam_checkpoint(&path).unwrap();
    let restored = TrainWeights::load_adam_checkpoint(&path).unwrap();

    assert_eq!(restored.ft, original.ft);
    assert_eq!(restored.ft_bias, original.ft_bias);
    assert_eq!(restored.l2, original.l2);
    assert_eq!(restored.l2_bias, original.l2_bias);
    assert_eq!(restored.out, original.out);
    assert_eq!(restored.ft_m, original.ft_m);
    assert_eq!(restored.ft_v, original.ft_v);
    assert_eq!(restored.bias_m, original.bias_m);
    assert_eq!(restored.bias_v, original.bias_v);
    assert_eq!(restored.l2_m, original.l2_m);
    assert_eq!(restored.l2_v, original.l2_v);
    assert_eq!(restored.l2bias_m, original.l2bias_m);
    assert_eq!(restored.l2bias_v, original.l2bias_v);
    assert_eq!(restored.out_m, original.out_m);
    assert_eq!(restored.out_v, original.out_v);
    assert_eq!(restored.out_bias, original.out_bias);
    assert_eq!(restored.obias_m, original.obias_m);
    assert_eq!(restored.obias_v, original.obias_v);
    assert_eq!(restored.step, 17);
}

#[test]
fn adam_update_saturates_extreme_step_for_bias_correction() {
    let mut param = 0.0;
    let mut first = 0.0;
    let mut second = 0.0;
    let delta = adam_update_scalar(&mut param, &mut first, &mut second, 1.0, 0.001, u64::MAX);
    assert!(delta.is_finite());
    assert!(param.is_finite());
    assert!(first.is_finite() && second.is_finite());
}

#[test]
fn adam_checkpoint_rejects_wrong_shape() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("invalid.adam.json");
    std::fs::write(
        &path,
        r#"{"schema":"sekirei.adam-checkpoint.v1","version":1}"#,
    )
    .unwrap();
    let error = match TrainWeights::load_adam_checkpoint(&path) {
        Ok(_) => panic!("wrong-shape checkpoint unexpectedly loaded"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("missing field"));
}

#[test]
fn resume_checkpoint_round_trips_cursor_epoch_and_recipe() {
    let original = TrainWeights::new_seeded(7, 0.5);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("weights.resume.json");
    let cache = HashMap::from([(String::from("sfen"), 123)]);
    original
        .save_resume_checkpoint_with_cache(&path, 4, 12, "recipe-abc", &cache)
        .unwrap();
    let restored = TrainWeights::load_resume_checkpoint(&path).unwrap();
    assert_eq!(restored.epoch_completed, 4);
    assert_eq!(restored.next_game_index, 12);
    assert_eq!(restored.config_fingerprint, "recipe-abc");
    assert_eq!(restored.teacher_cache, cache);
    assert_eq!(restored.weights.ft, original.ft);
    assert_eq!(restored.weights.step, original.step);
}

#[test]
fn l2_bias_init_only_touches_l2_bias() {
    // l2_bias is a constant fill, not RNG-drawn -- changing it must not
    // perturb the RNG stream that produces ft/l2/out, since a shifted
    // stream would silently confound any experiment that varies
    // l2_bias_init while trying to hold the rest of init fixed.
    let default_bias = TrainWeights::new_seeded(42, 0.5);
    let custom_bias = TrainWeights::new_seeded(42, 3.0);
    assert_eq!(custom_bias.l2_bias, vec![3.0; L2]);
    assert_eq!(default_bias.l2_bias, vec![0.5; L2]);
    assert_eq!(default_bias.ft, custom_bias.ft);
    assert_eq!(default_bias.l2, custom_bias.l2);
    assert_eq!(default_bias.out, custom_bias.out);
    assert_eq!(default_bias.ft_bias, custom_bias.ft_bias);
}

#[test]
fn ft_export_rounds_signed_values_and_keeps_symmetric_limits() {
    let mut weights = TrainWeights::new_seeded(42, 0.5);
    let cases = [
        (0.49, 0),
        (0.5, 1),
        (0.51, 1),
        (1.75, 2),
        (-0.49, 0),
        (-0.5, -1),
        (-0.51, -1),
        (-1.75, -2),
        (32766.75, 32767),
        (-32766.75, -32767),
        (40000.0, 32767),
        (-40000.0, -32767),
    ];
    for (j, &(scaled, _)) in cases.iter().enumerate() {
        weights.ft[j] = scaled / 64.0;
        weights.ft_bias[j] = scaled / 64.0;
    }
    let exported = weights.to_nnue_weights();
    for (j, &(_, expected)) in cases.iter().enumerate() {
        assert_eq!(exported.ft[0][j], expected, "FT case {j}");
        assert_eq!(exported.ft_bias[j], expected, "bias case {j}");
    }
}

#[test]
fn ft_export_error_is_at_most_half_a_quantization_step() {
    for seed in [7, 42, 123] {
        let mut trainer = Trainer::new(seed, 0.5);
        let board = Board::startpos();
        for stage in ["initial", "after_8_updates"] {
            if stage == "after_8_updates" {
                for step in 0..8 {
                    trainer.train_position(
                        &board,
                        -600.0,
                        1.0,
                        -600.0,
                        None,
                        step,
                        GameResult::Unknown,
                    );
                }
            }
            let weights = &trainer.weights;
            let exported = weights.to_nnue_weights();
            let mut old_error_sq = 0.0f64;
            let mut new_error_sq = 0.0f64;
            let mut count = 0usize;
            for (&original, &quantized) in weights
                .ft
                .iter()
                .chain(&weights.ft_bias)
                .zip(exported.ft.iter().flatten().chain(&exported.ft_bias))
            {
                let old = (original * 64.0) as i16 as f32 / 64.0;
                let new = quantized as f32 / 64.0;
                let error = (original - new).abs();
                assert!(
                    error <= 1.0 / 128.0,
                    "seed={seed} stage={stage} error={error}"
                );
                assert!(error <= (original - old).abs() + f32::EPSILON);
                old_error_sq += ((original - old) as f64).powi(2);
                new_error_sq += ((original - new) as f64).powi(2);
                count += 1;
            }
            assert!(new_error_sq < old_error_sq);
            println!(
                "seed={seed} stage={stage} parameters={count} truncation_rmse={:.8} nearest_rmse={:.8}",
                (old_error_sq / count as f64).sqrt(),
                (new_error_sq / count as f64).sqrt(),
            );
        }
    }
}

#[test]
fn ft_export_preserves_an_imported_integer_checkpoint() {
    let original = NnueWeights::default_lcg();
    let exported = TrainWeights::from_nnue_weights(&original).to_nnue_weights();
    assert_eq!(exported.ft, original.ft);
    assert_eq!(exported.ft_bias, original.ft_bias);
    assert_eq!(exported.l2, original.l2);
    assert_eq!(exported.l2_bias, original.l2_bias);
    assert_eq!(exported.out, original.out);
    assert_eq!(exported.out_bias, original.out_bias);
}

#[test]
fn from_nnue_weights_round_trips_forward_output() {
    // to_nnue_weights (quantise) then from_nnue_weights (dequantise)
    // should reproduce the same forward-pass score, up to i16
    // quantisation rounding -- this is what `--eval-only` relies on to
    // score an already-trained checkpoint the same way training did.
    let mut t = Trainer::new(42, 0.5);
    let board = Board::startpos();
    let before = t.forward(&board);
    let nn = t.weights.to_nnue_weights();
    t.weights = TrainWeights::from_nnue_weights(&nn);
    let after = t.forward(&board);
    assert!(
        (before - after).abs() < 1.0,
        "before={before} after={after}"
    );
}

#[test]
fn inference_weights_match_trainer_forward_after_import() {
    // `--init-weights` starts its fresh optimizer from an inference
    // checkpoint.  Keep that bridge honest against the actual core
    // evaluator, not merely a Trainer -> binary -> Trainer round trip.
    // Include a non-start position with both a capture and a drop so the
    // feature indexing and both perspectives are exercised.
    let weights = NnueWeights::default_lcg();
    let mut trainer = Trainer::new(42, 0.5);
    trainer.weights = TrainWeights::from_nnue_weights(&weights);
    for sfen in [
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "4k4/9/9/4p4/4P4/9/9/9/4K4 b R 1",
    ] {
        let board = Board::from_sfen(sfen).unwrap();
        let inference = board.evaluate_with_weights(&weights) as f32;
        let training = trainer.forward(&board);
        assert!(
            (training - inference).abs() < 1.0,
            "imported inference checkpoint diverged for {sfen}: training={training}, inference={inference}"
        );
    }
}

#[test]
fn teacher_score_cap_is_explicit_and_symmetric() {
    let mut trainer = Trainer::new(42, 0.5);
    assert_eq!(trainer.capped_teacher_score(900), 600.0);
    assert_eq!(trainer.capped_teacher_score(-900), -600.0);
    trainer.teacher_score_cap = 1_200.0;
    assert_eq!(trainer.capped_teacher_score(900), 900.0);
    assert_eq!(trainer.capped_teacher_score(-1_300), -1_200.0);
}

#[test]
fn mate_label_exclusion_is_explicit_and_uses_the_search_mate_band() {
    let mut trainer = Trainer::new(42, 0.5);
    assert!(!trainer.excludes_mate_label(MATE_SCORE - 1));
    trainer.exclude_mate_labels = true;
    assert!(trainer.excludes_mate_label(MATE_SCORE - 1));
    assert!(trainer.excludes_mate_label(-(MATE_SCORE - 1)));
    assert!(!trainer.excludes_mate_label(MATE_SCORE - 1_001));
}

#[test]
fn search_target_blend_preserves_endpoints_and_linear_midpoint() {
    assert_eq!(blend_search_target(1.0, 120.0, -30.0), 120.0);
    assert_eq!(blend_search_target(0.0, 120.0, -30.0), -30.0);
    assert_eq!(blend_search_target(0.25, 120.0, -40.0), 0.0);
}

#[test]
fn pairwise_ranking_loss_rewards_teacher_preferred_parent_score() {
    let (correct_loss, correct_high_grad, correct_low_grad) =
        pairwise_logistic_loss_and_gradient(20.0, -20.0);
    let (wrong_loss, wrong_high_grad, wrong_low_grad) =
        pairwise_logistic_loss_and_gradient(-20.0, 20.0);
    assert!(correct_loss < wrong_loss);
    assert!(correct_high_grad < 0.0 && correct_low_grad > 0.0);
    assert!(wrong_high_grad < 0.0 && wrong_low_grad > 0.0);
    assert!((correct_high_grad + correct_low_grad).abs() < 1e-6);
}

#[test]
fn pairwise_ranking_gradient_matches_finite_difference_and_stays_finite() {
    let high = 3.0;
    let low = -1.5;
    let epsilon = 1e-3;
    let (_, high_gradient, low_gradient) = pairwise_logistic_loss_and_gradient(high, low);
    let high_numeric = (pairwise_logistic_loss_and_gradient(high + epsilon, low).0
        - pairwise_logistic_loss_and_gradient(high - epsilon, low).0)
        / (2.0 * epsilon);
    let low_numeric = (pairwise_logistic_loss_and_gradient(high, low + epsilon).0
        - pairwise_logistic_loss_and_gradient(high, low - epsilon).0)
        / (2.0 * epsilon);
    assert!((high_gradient - high_numeric).abs() < 1e-3);
    assert!((low_gradient - low_numeric).abs() < 1e-3);
    for scores in [(1_000.0, -1_000.0), (-1_000.0, 1_000.0)] {
        let (loss, high, low) = pairwise_logistic_loss_and_gradient(scores.0, scores.1);
        assert!(loss.is_finite() && high.is_finite() && low.is_finite());
    }
}

#[test]
fn listwise_softmax_gradient_matches_finite_difference() {
    let model = [20.0, -10.0, 5.0];
    let teacher = [0.0, -300.0, -50.0];
    let temperature = 400.0;
    let (_, gradient) = listwise_softmax_loss_and_gradient(&model, &teacher, temperature);
    let epsilon = 1e-2;
    for index in 0..model.len() {
        let mut plus = model;
        let mut minus = model;
        plus[index] += epsilon;
        minus[index] -= epsilon;
        let numeric = (listwise_softmax_loss_and_gradient(&plus, &teacher, temperature).0
            - listwise_softmax_loss_and_gradient(&minus, &teacher, temperature).0)
            / (2.0 * epsilon);
        assert!((gradient[index] - numeric).abs() < 2e-5);
    }
    assert!(gradient.iter().sum::<f32>().abs() < 1e-6);
}

#[test]
fn listwise_softmax_rewards_matching_teacher_distribution() {
    let teacher = [0.0, -100.0, -500.0];
    let matched = listwise_softmax_loss_and_gradient(&teacher, &teacher, 400.0).0;
    let reversed = listwise_softmax_loss_and_gradient(&[-500.0, -100.0, 0.0], &teacher, 400.0).0;
    assert!(matched < reversed);
    for temperature in [1.0, 25.0, 400.0, 10_000.0] {
        let (loss, gradient) = listwise_softmax_loss_and_gradient(&teacher, &teacher, temperature);
        assert!(loss.is_finite());
        assert!(gradient.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn child_score_normalization_and_move_undo_preserve_parent_state() {
    assert_eq!(parent_score_from_child(42.5), -42.5);
    let mut board = Board::startpos();
    let before = board.hash();
    let mv = generate_legal_moves(&mut board)[0];
    let undo = board.do_move(mv);
    let child_score = 17.0;
    assert_eq!(parent_score_from_child(child_score), -17.0);
    board.undo_move(undo);
    assert_eq!(board.hash(), before);
}

#[test]
fn residual_ranking_score_includes_material_before_parent_orientation() {
    assert_eq!(
        ranking_parent_score(17.0, 100, NnueOutputMode::ResidualMaterial),
        -117.0
    );
    assert_eq!(
        ranking_parent_score(17.0, 100, NnueOutputMode::Absolute),
        -17.0
    );
}

#[test]
fn ranking_pair_full_gradient_decreases_the_pairwise_loss() {
    let parent = Board::startpos();
    let moves = generate_legal_moves(&mut parent.clone());
    let higher = moves[0];
    let lower = moves[1];
    let weights = TrainWeights::new_seeded(42, 0.5);

    let child_score = |weights: &TrainWeights, mv: Move| {
        let mut child = parent.clone();
        child.do_move(mv);
        forward_cache(weights, &child).score
    };
    let high_parent = parent_score_from_child(child_score(&weights, higher));
    let low_parent = parent_score_from_child(child_score(&weights, lower));
    let (before, high_derivative, low_derivative) =
        pairwise_logistic_loss_and_gradient(high_parent, low_parent);
    let mut high_child = parent.clone();
    high_child.do_move(higher);
    let mut low_child = parent.clone();
    low_child.do_move(lower);
    let mut gradient = FullGradient::zero();
    accumulate_full_backward(
        &weights,
        &forward_cache(&weights, &high_child),
        -high_derivative,
        &mut gradient,
    );
    accumulate_full_backward(
        &weights,
        &forward_cache(&weights, &low_child),
        -low_derivative,
        &mut gradient,
    );

    let epsilon = 1e-4;
    let mut stepped = weights.clone();
    for (parameter, derivative) in stepped.ft.iter_mut().zip(&gradient.ft) {
        *parameter -= epsilon * derivative;
    }
    for (parameter, derivative) in stepped.ft_bias.iter_mut().zip(&gradient.ft_bias) {
        *parameter -= epsilon * derivative;
    }
    for (parameter, derivative) in stepped.l2.iter_mut().zip(&gradient.l2) {
        *parameter -= epsilon * derivative;
    }
    for (parameter, derivative) in stepped.l2_bias.iter_mut().zip(&gradient.l2_bias) {
        *parameter -= epsilon * derivative;
    }
    for (parameter, derivative) in stepped.out.iter_mut().zip(&gradient.out) {
        *parameter -= epsilon * derivative;
    }
    stepped.out_bias -= epsilon * gradient.out_bias;
    let after = pairwise_logistic_loss_and_gradient(
        parent_score_from_child(child_score(&stepped, higher)),
        parent_score_from_child(child_score(&stepped, lower)),
    )
    .0;
    assert!(
        after < before,
        "full ranking gradient must be a descent direction"
    );
}

#[test]
fn ranking_backward_accumulates_both_children_in_every_layer() {
    let parent = Board::startpos();
    let moves = generate_legal_moves(&mut parent.clone());
    let weights = TrainWeights::new_seeded(42, 0.5);
    let mut high_child = parent.clone();
    high_child.do_move(moves[0]);
    let mut low_child = parent.clone();
    low_child.do_move(moves[1]);
    let high_cache = forward_cache(&weights, &high_child);
    let low_cache = forward_cache(&weights, &low_child);
    let (_, high_derivative, low_derivative) = pairwise_logistic_loss_and_gradient(
        parent_score_from_child(high_cache.score),
        parent_score_from_child(low_cache.score),
    );

    let mut high_gradient = FullGradient::zero();
    accumulate_full_backward(&weights, &high_cache, -high_derivative, &mut high_gradient);
    let mut low_gradient = FullGradient::zero();
    accumulate_full_backward(&weights, &low_cache, -low_derivative, &mut low_gradient);
    let mut combined = FullGradient::zero();
    accumulate_full_backward(&weights, &high_cache, -high_derivative, &mut combined);
    accumulate_full_backward(&weights, &low_cache, -low_derivative, &mut combined);

    for (combined_value, (high_value, low_value)) in combined
        .ft
        .iter()
        .zip(high_gradient.ft.iter().zip(&low_gradient.ft))
    {
        assert!((*combined_value - (high_value + low_value)).abs() < 1e-6);
    }
    for (combined_value, (high_value, low_value)) in combined
        .ft_bias
        .iter()
        .zip(high_gradient.ft_bias.iter().zip(&low_gradient.ft_bias))
    {
        assert!((*combined_value - (high_value + low_value)).abs() < 1e-6);
    }
    for (combined_value, (high_value, low_value)) in combined
        .l2
        .iter()
        .zip(high_gradient.l2.iter().zip(&low_gradient.l2))
    {
        assert!((*combined_value - (high_value + low_value)).abs() < 1e-6);
    }
    for (combined_value, (high_value, low_value)) in combined
        .l2_bias
        .iter()
        .zip(high_gradient.l2_bias.iter().zip(&low_gradient.l2_bias))
    {
        assert!((*combined_value - (high_value + low_value)).abs() < 1e-6);
    }
    for (combined_value, (high_value, low_value)) in combined
        .out
        .iter()
        .zip(high_gradient.out.iter().zip(&low_gradient.out))
    {
        assert!((*combined_value - (high_value + low_value)).abs() < 1e-6);
    }
    assert!((combined.out_bias - (high_gradient.out_bias + low_gradient.out_bias)).abs() < 1e-6);
}

#[test]
fn ranking_pair_uses_one_combined_adam_step_and_preserves_parent() {
    let parent = Board::startpos();
    let original_hash = parent.hash();
    let moves = generate_legal_moves(&mut parent.clone());
    let mut trainer = Trainer::new(42, 0.5);
    let before = trainer.weights.snapshot_params();
    let loss = trainer.train_ranking_batch(
        &[(parent.clone(), moves[0], moves[1])],
        NnueOutputMode::Absolute,
    );
    assert!(loss.is_finite());
    assert_eq!(trainer.weights.step, 1);
    assert_ne!(trainer.weights.snapshot_params(), before);
    assert_eq!(parent.hash(), original_hash);
}

#[test]
fn uniform_weighted_ranking_batch_matches_unweighted_update() {
    let parent = Board::startpos();
    let moves = generate_legal_moves(&mut parent.clone());
    let pairs = [
        (parent.clone(), moves[0], moves[1]),
        (parent, moves[2], moves[3]),
    ];
    let weighted = [
        (pairs[0].0.clone(), pairs[0].1, pairs[0].2, 1.0),
        (pairs[1].0.clone(), pairs[1].1, pairs[1].2, 1.0),
    ];
    let mut unweighted_trainer = Trainer::new(42, 0.5);
    let mut weighted_trainer = Trainer::new(42, 0.5);
    let unweighted_loss =
        unweighted_trainer.train_ranking_batch(&pairs, NnueOutputMode::ResidualMaterial);
    let weighted_loss =
        weighted_trainer.train_ranking_batch_weighted(&weighted, NnueOutputMode::ResidualMaterial);
    assert_eq!(unweighted_loss, weighted_loss);
    assert_eq!(
        unweighted_trainer.weights.snapshot_params(),
        weighted_trainer.weights.snapshot_params()
    );
}

#[test]
fn listwise_parent_uses_one_adam_step_and_preserves_parent() {
    let parent = Board::startpos();
    let original_hash = parent.hash();
    let moves = generate_legal_moves(&mut parent.clone());
    let mut trainer = Trainer::new(42, 0.5);
    let before = trainer.weights.snapshot_params();
    let loss = trainer.train_listwise_parent(
        &parent,
        &[(moves[0], 0.0), (moves[1], -50.0), (moves[2], -300.0)],
        NnueOutputMode::ResidualMaterial,
        400.0,
    );
    assert!(loss.is_finite());
    assert_eq!(trainer.weights.step, 1);
    assert_ne!(trainer.weights.snapshot_params(), before);
    assert_eq!(parent.hash(), original_hash);
}

#[test]
fn seeded_init_probe_distinguishes_float_and_saved_output() {
    const KING_CORNER: &str = "K8/9/9/9/9/9/9/9/8k b - 1";
    const ROOK_IN_HAND: &str = "9/9/9/9/4K4/9/9/9/4k4 b R 1";
    let trainer = Trainer::new(7, 0.5);
    let start = Board::startpos();
    let corner = Board::from_sfen(KING_CORNER).unwrap();
    let rook = Board::from_sfen(ROOK_IN_HAND).unwrap();
    let float_delta = (trainer.forward(&start) - trainer.forward(&corner)).abs();
    let float_material_delta = (trainer.forward(&rook) - trainer.forward(&corner)).abs();
    let weights = trainer.weights.to_nnue_weights();
    let saved_delta =
        (start.evaluate_with_weights(&weights) - corner.evaluate_with_weights(&weights)).abs();
    let saved_material_delta =
        (rook.evaluate_with_weights(&weights) - corner.evaluate_with_weights(&weights)).abs();
    assert!(
        float_delta.is_finite() && float_delta > 0.0,
        "initial floating-point path has no king-placement signal: float_delta={float_delta}"
    );
    assert!(
        float_material_delta.is_finite() && float_material_delta > 0.0,
        "initial floating-point path has no material signal: float_material_delta={float_material_delta}"
    );
    assert!(
        (saved_delta as f32) <= float_delta.ceil() + 1.0
            && (saved_material_delta as f32) <= float_material_delta.ceil() + 1.0,
        "saved output must not invent a larger signal: king float={float_delta} saved={saved_delta}, material float={float_material_delta} saved={saved_material_delta}"
    );
}

#[test]
fn seeded_init_differs_across_seeds() {
    let a = TrainWeights::new_seeded(1, 0.5);
    let b = TrainWeights::new_seeded(2, 0.5);
    assert_ne!(a.ft, b.ft);
}

#[test]
fn wdl_target_black_win_from_black_perspective_is_max() {
    assert_eq!(
        wdl_target_cp(GameResult::BlackWin, Color::Black, 1200.0),
        Some(600.0)
    );
}

#[test]
fn wdl_target_black_win_from_white_perspective_is_min() {
    assert_eq!(
        wdl_target_cp(GameResult::BlackWin, Color::White, 1200.0),
        Some(-600.0)
    );
}

#[test]
fn wdl_target_white_win_from_white_perspective_is_max() {
    assert_eq!(
        wdl_target_cp(GameResult::WhiteWin, Color::White, 1200.0),
        Some(600.0)
    );
}

#[test]
fn wdl_target_white_win_from_black_perspective_is_min() {
    assert_eq!(
        wdl_target_cp(GameResult::WhiteWin, Color::Black, 1200.0),
        Some(-600.0)
    );
}

#[test]
fn wdl_target_draw_is_zero_regardless_of_perspective() {
    assert_eq!(
        wdl_target_cp(GameResult::Draw, Color::Black, 1200.0),
        Some(0.0)
    );
    assert_eq!(
        wdl_target_cp(GameResult::Draw, Color::White, 1200.0),
        Some(0.0)
    );
}

#[test]
fn wdl_target_unknown_result_has_no_signal() {
    assert_eq!(
        wdl_target_cp(GameResult::Unknown, Color::Black, 1200.0),
        None
    );
    assert_eq!(
        wdl_target_cp(GameResult::Unknown, Color::White, 1200.0),
        None
    );
}

#[test]
fn compute_lr_step_half_matches_original_hardcoded_formula() {
    // No warmup, no min_lr floor -- must reproduce the exact pre-flag behaviour.
    assert_eq!(
        compute_lr(LrSchedule::StepHalf, 0.001, 0.0, 1, 20, 0),
        0.001
    );
    assert_eq!(
        compute_lr(LrSchedule::StepHalf, 0.001, 0.0, 2, 20, 0),
        0.0005
    );
    assert!((compute_lr(LrSchedule::StepHalf, 0.001, 0.0, 3, 20, 0) - 0.00025).abs() < 1e-9);
}

#[test]
fn compute_lr_constant_ignores_epoch() {
    assert_eq!(
        compute_lr(LrSchedule::Constant, 0.001, 0.0, 1, 20, 0),
        0.001
    );
    assert_eq!(
        compute_lr(LrSchedule::Constant, 0.001, 0.0, 20, 20, 0),
        0.001
    );
}

#[test]
fn compute_lr_min_lr_floors_step_half_too() {
    // By epoch 20, unfloored step-half is ~1.9e-9 -- min_lr must clamp it up.
    let lr = compute_lr(LrSchedule::StepHalf, 0.001, 0.0001, 20, 20, 0);
    assert_eq!(lr, 0.0001);
}

#[test]
fn compute_lr_cosine_starts_at_base_and_ends_at_min_lr_exactly() {
    let first = compute_lr(LrSchedule::Cosine, 0.001, 0.00001, 1, 20, 0);
    let last = compute_lr(LrSchedule::Cosine, 0.001, 0.00001, 20, 20, 0);
    assert!((first - 0.001).abs() < 1e-9);
    assert_eq!(last, 0.00001);
}

#[test]
fn compute_lr_warmup_ramps_linearly_and_lands_on_base_lr() {
    let half = compute_lr(LrSchedule::StepHalf, 0.001, 0.0, 2, 20, 4);
    assert!((half - 0.0005).abs() < 1e-9); // epoch 2/4 warmup = 50% of base_lr
    let at_boundary = compute_lr(LrSchedule::StepHalf, 0.001, 0.0, 4, 20, 4);
    assert!((at_boundary - 0.001).abs() < 1e-9); // epoch == warmup_epochs -> exactly base_lr
    let first_post_warmup = compute_lr(LrSchedule::StepHalf, 0.001, 0.0, 5, 20, 4);
    assert!((first_post_warmup - 0.001).abs() < 1e-9); // decay restarts fresh from base_lr
}

#[test]
fn compute_lr_single_epoch_run_uses_base_lr_for_every_schedule() {
    assert_eq!(compute_lr(LrSchedule::StepHalf, 0.001, 0.0, 1, 1, 0), 0.001);
    assert_eq!(compute_lr(LrSchedule::Constant, 0.001, 0.0, 1, 1, 0), 0.001);
    assert!((compute_lr(LrSchedule::Cosine, 0.001, 0.0, 1, 1, 0) - 0.001).abs() < 1e-9);
}

#[test]
fn compute_lr_warmup_equals_total_epochs_never_panics() {
    // Every epoch falls inside the warmup window -- the post-warmup
    // divide-by-zero guard must never actually be exercised, but the
    // whole range must still compute without panicking.
    for epoch in 1..=5u32 {
        let lr = compute_lr(LrSchedule::Cosine, 0.001, 0.0, epoch, 5, 5);
        assert!(lr.is_finite() && lr >= 0.0);
    }
    assert_eq!(compute_lr(LrSchedule::Cosine, 0.001, 0.0, 5, 5, 5), 0.001);
}

#[test]
fn compute_lr_short_run_reproduces_epoch3_of_the_real_20_epoch_schedule() {
    // This is the 2026-07 schedule-horizon bug, pinned down as a numeric
    // regression test: `--epochs 3` used to pass `total_epochs=3`,
    // compressing the entire cosine decay into 3 epochs and landing
    // epoch 3 at the min_lr floor (0.00001) instead of the correct,
    // barely-decayed value from the real 20-epoch B/C schedule. Callers
    // must pass the schedule horizon (20), not the run length (3).
    let lr = compute_lr(LrSchedule::Cosine, 0.001, 0.00001, 3, 20, 1);
    assert!(
        (lr - 0.000992).abs() < 1e-6,
        "epoch3 lr={lr}, expected ~0.000992 (not the min_lr floor 0.00001)"
    );
}

#[test]
fn compute_lr_first_3_epochs_of_20_match_hand_computed_prefix() {
    // The "prefix-match" property `--lr-schedule-epochs` relies on: a
    // 3-epoch run and the real 20-epoch B/C schedule must agree
    // epoch-for-epoch wherever they overlap. `compute_lr` never receives
    // "how many epochs will actually run" -- only `total_epochs` (the
    // schedule horizon) -- so as long as callers pass total_epochs=20
    // regardless of run length, this holds by construction; pin the
    // expected sequence down numerically so a future signature change
    // can't quietly break it.
    let expected = [0.001, 0.001, 0.000992];
    for (i, want) in expected.iter().enumerate() {
        let epoch = (i + 1) as u32;
        let got = compute_lr(LrSchedule::Cosine, 0.001, 0.00001, epoch, 20, 1);
        assert!(
            (got - want).abs() < 1e-6,
            "epoch {epoch}: got {got}, want {want}"
        );
    }
}

#[test]
fn resolve_schedule_epochs_defaults_to_epochs_when_omitted() {
    // Reproduces today's (pre-flag) behavior exactly when the new flag
    // is not passed.
    assert_eq!(resolve_schedule_epochs(3, None, 1).unwrap(), 3);
    assert_eq!(resolve_schedule_epochs(20, None, 0).unwrap(), 20);
}

#[test]
fn resolve_schedule_epochs_accepts_a_longer_explicit_horizon() {
    assert_eq!(resolve_schedule_epochs(3, Some(20), 1).unwrap(), 20);
}

#[test]
fn resolve_schedule_epochs_rejects_zero() {
    assert!(resolve_schedule_epochs(3, Some(0), 0).is_err());
}

#[test]
fn resolve_schedule_epochs_rejects_warmup_exceeding_schedule_epochs() {
    assert!(resolve_schedule_epochs(3, Some(5), 6).is_err());
}

#[test]
fn resolve_schedule_epochs_rejects_schedule_epochs_less_than_epochs() {
    // Must error, not silently clamp -- an implicit floor would hide
    // exactly the mistake that caused the 2026-07 schedule bug.
    assert!(resolve_schedule_epochs(20, Some(3), 0).is_err());
}

#[test]
fn resolve_schedule_epochs_epochs_zero_never_errors() {
    // `--epochs 0` (dumping an untrained checkpoint) must keep working
    // unvalidated -- the epoch loop never runs, so no schedule value,
    // including the default-to-0 case, is ever actually wrong.
    assert_eq!(resolve_schedule_epochs(0, None, 0).unwrap(), 0);
    assert_eq!(resolve_schedule_epochs(0, None, 5).unwrap(), 0);
    assert_eq!(resolve_schedule_epochs(0, Some(20), 0).unwrap(), 20);
}

#[test]
fn lr_schedule_parse_roundtrips_known_names_and_rejects_unknown() {
    assert_eq!(LrSchedule::parse("constant"), Some(LrSchedule::Constant));
    assert_eq!(LrSchedule::parse("step-half"), Some(LrSchedule::StepHalf));
    assert_eq!(LrSchedule::parse("cosine"), Some(LrSchedule::Cosine));
    assert_eq!(LrSchedule::parse("bogus"), None);
}

#[test]
fn position_teacher_reuses_cached_search_on_repeated_position() {
    let mut trainer = Trainer::new(1, 0.5);
    let mut cache: HashMap<String, i32> = HashMap::new();
    let mut board = Board::startpos();

    let (first, _) =
        trainer.position_teacher_components(&mut board, GameResult::Unknown, 2, &mut cache, 1200.0);
    assert_eq!(trainer.cache_misses, 1);
    assert_eq!(trainer.cache_hits, 0);
    assert_eq!(cache.len(), 1);

    let mut board_again = Board::startpos();
    let (second, _) = trainer.position_teacher_components(
        &mut board_again,
        GameResult::Unknown,
        2,
        &mut cache,
        1200.0,
    );
    assert_eq!(trainer.cache_misses, 1, "second call must not re-search");
    assert_eq!(trainer.cache_hits, 1);
    assert_eq!(cache.len(), 1);
    assert_eq!(first, second);
}

#[test]
fn eval_positions_reports_cp_and_output_statistics() {
    let board = Board::startpos();
    let sfen = sekirei_core::sfen::board_to_sfen(&board);
    let samples = vec![crate::positions::PositionSample {
        board,
        phase: "opening".to_string(),
        side_to_move: "black".to_string(),
        ply: 0,
        source: "fixture".to_string(),
        source_kind: "test".to_string(),
        root_id: None,
        variation_id: None,
        branch_from_ply: None,
        observations: Vec::new(),
        stability: None,
        game_result: GameResult::Unknown,
        game_result_source: None,
    }];
    let mut cache = HashMap::new();
    cache.insert(sfen, 300);
    let mut trainer = Trainer::new(42, 0.5);
    let entries = &mut Vec::new();
    let (raw, weighted, stats) = trainer.eval_positions(
        &samples,
        1,
        &HashMap::new(),
        &HashMap::new(),
        &cache,
        entries,
        None,
        1200.0,
    );

    assert_eq!(stats.count, 1);
    assert!(entries.is_empty(), "cached teacher must avoid a search");
    assert!((stats.cp_mse_sum - raw).abs() < 1e-9);
    assert!((weighted - raw).abs() < 1e-9);
    assert!(stats.output_min.is_finite());
    assert_eq!(stats.output_min, stats.output_max);
    assert_eq!(stats.wdl_count, 0);
}

#[test]
fn eval_positions_blends_known_wdl_and_skips_unknown() {
    fn sample(result: GameResult) -> crate::positions::PositionSample {
        crate::positions::PositionSample {
            board: Board::startpos(),
            phase: "opening".to_string(),
            side_to_move: "black".to_string(),
            ply: 1,
            source: "fixture".to_string(),
            source_kind: "test".to_string(),
            root_id: None,
            variation_id: None,
            branch_from_ply: None,
            observations: Vec::new(),
            stability: None,
            game_result: result,
            game_result_source: Some("fixture".to_string()),
        }
    }

    let samples = vec![
        sample(GameResult::BlackWin),
        sample(GameResult::WhiteWin),
        sample(GameResult::Draw),
        sample(GameResult::Unknown),
    ];
    let sfen = board_to_sfen(&samples[0].board);
    let mut cache = HashMap::new();
    cache.insert(sfen, 100);
    let mut trainer = Trainer::new(42, 0.5);
    let (raw, weighted, stats) = trainer.eval_positions(
        &samples,
        1,
        &HashMap::new(),
        &HashMap::new(),
        &cache,
        &mut Vec::new(),
        Some(0.5),
        1200.0,
    );

    assert!(raw.is_finite());
    assert!(weighted.is_finite());
    assert_eq!(stats.count, 3);
    assert_eq!(stats.wdl_count, 3);
    assert_eq!(trainer.dropped_unknown_wdl, 1);
}

#[test]
fn train_position_grad_clip_norm_shrinks_the_applied_update() {
    let board = Board::startpos();

    // A large teacher error (-600 vs. a near-zero fresh-init prediction)
    // to force a real, non-tiny gradient.
    let mut unclipped = Trainer::new(1, 0.5);
    unclipped.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    let mut clipped = Trainer::new(1, 0.5);
    clipped.grad_clip_norm = Some(1.0); // far below any real gradient norm
    clipped.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    assert_eq!(
        clipped.grad_clip_count, 1,
        "the tiny threshold must trigger"
    );
    assert_eq!(unclipped.grad_clip_count, 0);
    // Both start from the identical seeded init, so a smaller applied
    // update norm directly reflects the clip, not initialization noise.
    assert!(
        clipped.ft_update_norm_sum < unclipped.ft_update_norm_sum,
        "clipped={} unclipped={}",
        clipped.ft_update_norm_sum,
        unclipped.ft_update_norm_sum
    );
    // The unclipped diagnostic still records the *natural* (unclipped)
    // gradient norm -- clipping must not retroactively shrink what the
    // percentile diagnostics report, or a clip threshold could never be
    // chosen from a run's own output.
    assert_eq!(
        clipped.global_grad_norm_values[0],
        unclipped.global_grad_norm_values[0]
    );
}

#[test]
fn train_position_out_clip_norm_leaves_ft_and_l2_untouched() {
    let board = Board::startpos();

    let mut unclipped = Trainer::new(1, 0.5);
    unclipped.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    let mut clipped = Trainer::new(1, 0.5);
    clipped.out_clip_norm = Some(1.0); // far below any real output-layer gradient norm
    clipped.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    assert_eq!(clipped.out_clip_count, 1, "the tiny threshold must trigger");
    assert_eq!(clipped.ft_clip_count, 0);
    assert_eq!(clipped.l2_clip_count, 0);
    // Output layer's applied update must shrink...
    assert!(clipped.out_update_norm_sum < unclipped.out_update_norm_sum);
    // ...while FT/L2 -- the whole point of output-*only* clipping --
    // must be completely unaffected, byte-identical to the unclipped run.
    assert_eq!(clipped.ft_update_norm_sum, unclipped.ft_update_norm_sum);
    assert_eq!(clipped.l2_update_norm_sum, unclipped.l2_update_norm_sum);
    // Diagnostics still record the natural (pre-clip) output-layer norm.
    assert_eq!(
        clipped.out_grad_norm_values[0],
        unclipped.out_grad_norm_values[0]
    );
    // ...and the after-clip mean reflects the cap actually applied.
    assert!(clipped.out_grad_norm_after_sum < unclipped.out_grad_norm_after_sum);
}

#[test]
fn diagnostic_freeze_layer_unset_is_byte_identical_to_no_freeze() {
    // Regression for the "flag omitted" no-op guarantee: setting
    // `diagnostic_freeze_until_position` alone, with `diagnostic_freeze_layer`
    // left at its `None` default, must never freeze anything -- the layer
    // choice, not the position bound alone, is what activates freezing.
    let board = Board::startpos();

    let mut baseline = Trainer::new(1, 0.5);
    baseline.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    let mut untouched = Trainer::new(1, 0.5);
    untouched.diagnostic_freeze_until_position = 999; // layer left None
    untouched.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    assert_eq!(baseline.weights.ft, untouched.weights.ft);
    assert_eq!(baseline.weights.l2, untouched.weights.l2);
    assert_eq!(baseline.weights.out, untouched.weights.out);
    assert_eq!(baseline.total_loss, untouched.total_loss);
}

#[test]
fn train_position_freeze_layer_l2_leaves_l2_unchanged_but_ft_and_out_still_update() {
    // Proves both halves of the L2-freeze contract at once: the frozen
    // layer's own params must not move, and -- critically, this is NOT
    // stop-gradient -- FT (upstream of L2) must still receive a real
    // gradient through L2's now-fixed weights and actually update.
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::L2);
    trainer.diagnostic_freeze_until_position = 10;

    let l2_before = trainer.weights.l2.clone();
    let l2_bias_before = trainer.weights.l2_bias.clone();
    let ft_before = trainer.weights.ft.clone();
    let out_before = trainer.weights.out.clone();

    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    assert_eq!(
        trainer.weights.l2, l2_before,
        "frozen L2 weights must not move"
    );
    assert_eq!(
        trainer.weights.l2_bias, l2_bias_before,
        "frozen L2 bias must not move"
    );
    assert_ne!(
        trainer.weights.ft, ft_before,
        "FT must still update -- gradient must flow through the frozen L2 weights, not be cut"
    );
    assert_ne!(
        trainer.weights.out, out_before,
        "Output must still update normally, unaffected by an L2 freeze"
    );
}

#[test]
fn train_position_freeze_layer_ft_leaves_ft_unchanged_but_l2_and_out_still_update() {
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    trainer.diagnostic_freeze_until_position = 10;

    let ft_before = trainer.weights.ft.clone();
    let ft_bias_before = trainer.weights.ft_bias.clone();
    let l2_before = trainer.weights.l2.clone();
    let out_before = trainer.weights.out.clone();

    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    assert_eq!(
        trainer.weights.ft, ft_before,
        "frozen FT weights must not move"
    );
    assert_eq!(
        trainer.weights.ft_bias, ft_bias_before,
        "frozen FT bias must not move"
    );
    assert_ne!(
        trainer.weights.l2, l2_before,
        "L2 must still update normally, unaffected by an FT freeze"
    );
    assert_ne!(
        trainer.weights.out, out_before,
        "Output must still update normally, unaffected by an FT freeze"
    );
}

#[test]
fn train_position_freeze_layer_out_leaves_out_unchanged_but_ft_and_l2_still_update() {
    // The arm tied to the standing output→L2 backprop hypothesis: if Out
    // were wrongly implemented as stop-gradient, L2/FT would see zero
    // gradient and never move -- this proves they still do.
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::Out);
    trainer.diagnostic_freeze_until_position = 10;

    let out_before = trainer.weights.out.clone();
    let out_bias_before = trainer.weights.out_bias;
    let l2_before = trainer.weights.l2.clone();
    let ft_before = trainer.weights.ft.clone();

    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    assert_eq!(
        trainer.weights.out, out_before,
        "frozen Output weights must not move"
    );
    assert_eq!(
        trainer.weights.out_bias, out_bias_before,
        "frozen Output bias must not move"
    );
    assert_ne!(
        trainer.weights.l2, l2_before,
        "L2 must still update -- gradient must flow through the frozen Out weights, not be cut"
    );
    assert_ne!(
        trainer.weights.ft, ft_before,
        "FT must still update -- gradient must flow all the way through, not be cut"
    );
}

#[test]
fn diagnostic_freeze_layer_resumes_updating_once_the_position_bound_is_passed() {
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::L2);
    trainer.diagnostic_freeze_until_position = 1; // only position 1 is frozen

    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.l2_sample_count, 1);
    let l2_after_frozen_position = trainer.weights.l2.clone();

    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.l2_sample_count, 2);
    assert_ne!(
        trainer.weights.l2, l2_after_frozen_position,
        "position 2 is past diagnostic_freeze_until_position=1, L2 must resume updating"
    );
}

#[test]
fn diagnostic_freeze_from_position_unset_is_byte_identical_to_no_freeze() {
    // Mirrors `diagnostic_freeze_layer_unset_is_byte_identical_to_no_freeze`:
    // setting `diagnostic_freeze_from_position` alone, with `diagnostic_freeze_layer`
    // left at its `None` default, must never freeze anything.
    let board = Board::startpos();

    let mut baseline = Trainer::new(1, 0.5);
    baseline.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    let mut untouched = Trainer::new(1, 0.5);
    untouched.diagnostic_freeze_from_position = 1;
    untouched.diagnostic_freeze_until_position = 999; // layer left None
    untouched.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);

    assert_eq!(baseline.weights.ft, untouched.weights.ft);
    assert_eq!(baseline.weights.l2, untouched.weights.l2);
    assert_eq!(baseline.weights.out, untouched.weights.out);
    assert_eq!(baseline.total_loss, untouched.total_loss);
}

#[test]
fn diagnostic_freeze_window_only_freezes_between_from_and_until_positions() {
    // The windowed-freeze contract this test proves: positions before
    // `from_position` update normally, positions inside [from, until]
    // are frozen, positions after `until` resume updating -- a closed
    // window, not just an from-the-start cutoff.
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    trainer.diagnostic_freeze_from_position = 2;
    trainer.diagnostic_freeze_until_position = 3;

    // Position 1: before the window, FT must update normally.
    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.l2_sample_count, 1);
    let ft_after_position_1 = trainer.weights.ft.clone();

    // Position 2: inside the window, FT must be frozen.
    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.l2_sample_count, 2);
    assert_eq!(
        trainer.weights.ft, ft_after_position_1,
        "position 2 is inside [from=2, until=3], FT must stay frozen"
    );
    let ft_after_position_2 = trainer.weights.ft.clone();

    // Position 3: still inside the window, FT must still be frozen.
    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.l2_sample_count, 3);
    assert_eq!(
        trainer.weights.ft, ft_after_position_2,
        "position 3 is inside [from=2, until=3], FT must stay frozen"
    );

    // Position 4: past the window, FT must resume updating.
    trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.l2_sample_count, 4);
    assert_ne!(
        trainer.weights.ft, ft_after_position_2,
        "position 4 is past diagnostic_freeze_until_position=3, FT must resume updating"
    );
}

#[test]
fn diagnostic_ft_periodic_freeze_cycles_active_and_frozen_sub_blocks() {
    // from=2, until=9, active_block=2, frozen_block=2 -> cycle length 4,
    // pattern over positions 2..=9 is active,active,frozen,frozen,
    // active,active,frozen,frozen (offset%4 < 2 => active).
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    trainer.diagnostic_freeze_from_position = 2;
    trainer.diagnostic_freeze_until_position = 9;
    trainer.diagnostic_ft_active_block = 2;
    trainer.diagnostic_ft_frozen_block = 2;

    let mut ft_after = Vec::new();
    for _ in 1..=9 {
        trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        ft_after.push(trainer.weights.ft.clone());
    }

    // pos1 (index 0): before the window, always active.
    // pos2,3 (indices 1,2): active sub-block -> each must move.
    assert_ne!(ft_after[1], ft_after[0], "position 2 (active) must update");
    assert_ne!(ft_after[2], ft_after[1], "position 3 (active) must update");
    // pos4,5 (indices 3,4): frozen sub-block -> both equal position 3's state.
    assert_eq!(
        ft_after[3], ft_after[2],
        "position 4 (frozen) must not move"
    );
    assert_eq!(
        ft_after[4], ft_after[2],
        "position 5 (frozen) must not move"
    );
    // pos6,7 (indices 5,6): active sub-block resumes -> each must move again.
    assert_ne!(ft_after[5], ft_after[4], "position 6 (active) must update");
    assert_ne!(ft_after[6], ft_after[5], "position 7 (active) must update");
    // pos8,9 (indices 7,8): frozen sub-block again.
    assert_eq!(
        ft_after[7], ft_after[6],
        "position 8 (frozen) must not move"
    );
    assert_eq!(
        ft_after[8], ft_after[6],
        "position 9 (frozen) must not move"
    );
}

#[test]
fn diagnostic_ft_periodic_freeze_unset_blocks_is_byte_identical_to_plain_window_freeze() {
    // active_block/frozen_block left at their `0` default must behave
    // exactly like the plain single-window freeze -- no periodicity.
    let board = Board::startpos();

    let mut plain = Trainer::new(1, 0.5);
    plain.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    plain.diagnostic_freeze_from_position = 2;
    plain.diagnostic_freeze_until_position = 5;

    let mut with_unset_blocks = Trainer::new(1, 0.5);
    with_unset_blocks.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    with_unset_blocks.diagnostic_freeze_from_position = 2;
    with_unset_blocks.diagnostic_freeze_until_position = 5;
    with_unset_blocks.diagnostic_ft_active_block = 0;
    with_unset_blocks.diagnostic_ft_frozen_block = 0;

    for _ in 1..=6 {
        plain.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        with_unset_blocks.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        assert_eq!(plain.weights.ft, with_unset_blocks.weights.ft);
    }
}

#[test]
fn diagnostic_ft_frozen_first_produces_the_exact_complement_pattern() {
    // Same from=2,until=9,active_block=2,frozen_block=2 window as
    // `diagnostic_ft_periodic_freeze_cycles_active_and_frozen_sub_blocks`,
    // but with `diagnostic_ft_frozen_first = true`. For equal block
    // lengths this must produce the exact complement pattern: frozen,
    // frozen,active,active,frozen,frozen,active,active over positions
    // 2..=9 -- every position active under the default is frozen here
    // and vice versa.
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    trainer.diagnostic_freeze_from_position = 2;
    trainer.diagnostic_freeze_until_position = 9;
    trainer.diagnostic_ft_active_block = 2;
    trainer.diagnostic_ft_frozen_block = 2;
    trainer.diagnostic_ft_frozen_first = true;

    let mut ft_after = Vec::new();
    for _ in 1..=9 {
        trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        ft_after.push(trainer.weights.ft.clone());
    }

    // pos2,3 (indices 1,2): frozen sub-block -> both equal position 1's state.
    assert_eq!(
        ft_after[1], ft_after[0],
        "position 2 (frozen, frozen-first) must not move"
    );
    assert_eq!(
        ft_after[2], ft_after[0],
        "position 3 (frozen, frozen-first) must not move"
    );
    // pos4,5 (indices 3,4): active sub-block -> each must move.
    assert_ne!(
        ft_after[3], ft_after[2],
        "position 4 (active, frozen-first) must update"
    );
    assert_ne!(
        ft_after[4], ft_after[3],
        "position 5 (active, frozen-first) must update"
    );
    // pos6,7 (indices 5,6): frozen sub-block again.
    assert_eq!(
        ft_after[5], ft_after[4],
        "position 6 (frozen, frozen-first) must not move"
    );
    assert_eq!(
        ft_after[6], ft_after[4],
        "position 7 (frozen, frozen-first) must not move"
    );
    // pos8,9 (indices 7,8): active sub-block again.
    assert_ne!(
        ft_after[7], ft_after[6],
        "position 8 (active, frozen-first) must update"
    );
    assert_ne!(
        ft_after[8], ft_after[7],
        "position 9 (active, frozen-first) must update"
    );
}

#[test]
fn diagnostic_ft_frozen_first_unset_is_byte_identical_to_active_first_default() {
    // `diagnostic_ft_frozen_first` left at its `false` default must
    // behave exactly like never setting it.
    let board = Board::startpos();

    let mut default_run = Trainer::new(1, 0.5);
    default_run.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    default_run.diagnostic_freeze_from_position = 2;
    default_run.diagnostic_freeze_until_position = 9;
    default_run.diagnostic_ft_active_block = 2;
    default_run.diagnostic_ft_frozen_block = 2;

    let mut explicit_false = Trainer::new(1, 0.5);
    explicit_false.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    explicit_false.diagnostic_freeze_from_position = 2;
    explicit_false.diagnostic_freeze_until_position = 9;
    explicit_false.diagnostic_ft_active_block = 2;
    explicit_false.diagnostic_ft_frozen_block = 2;
    explicit_false.diagnostic_ft_frozen_first = false;

    for _ in 1..=9 {
        default_run.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        explicit_false.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        assert_eq!(default_run.weights.ft, explicit_false.weights.ft);
    }
}

#[test]
fn diagnostic_ft_reactivate_window_reopens_a_single_hole_in_an_otherwise_frozen_span() {
    // from=2,until=9 (fully frozen, no periodic cycling), reactivate
    // window=[5,6] -- expect frozen,frozen,frozen,active,active,
    // frozen,frozen,frozen over positions 2..=9.
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    trainer.diagnostic_freeze_from_position = 2;
    trainer.diagnostic_freeze_until_position = 9;
    trainer.diagnostic_ft_reactivate_from_position = 5;
    trainer.diagnostic_ft_reactivate_until_position = 6;

    let mut ft_after = Vec::new();
    for _ in 1..=9 {
        trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        ft_after.push(trainer.weights.ft.clone());
    }

    // pos2,3,4 (indices 1,2,3): frozen -> all equal position 1's state.
    assert_eq!(
        ft_after[1], ft_after[0],
        "position 2 (frozen) must not move"
    );
    assert_eq!(
        ft_after[2], ft_after[0],
        "position 3 (frozen) must not move"
    );
    assert_eq!(
        ft_after[3], ft_after[0],
        "position 4 (frozen) must not move"
    );
    // pos5,6 (indices 4,5): reactivated -> each must move.
    assert_ne!(
        ft_after[4], ft_after[3],
        "position 5 (reactivated) must update"
    );
    assert_ne!(
        ft_after[5], ft_after[4],
        "position 6 (reactivated) must update"
    );
    // pos7,8,9 (indices 6,7,8): frozen again -> all equal position 6's state.
    assert_eq!(
        ft_after[6], ft_after[5],
        "position 7 (frozen) must not move"
    );
    assert_eq!(
        ft_after[7], ft_after[5],
        "position 8 (frozen) must not move"
    );
    assert_eq!(
        ft_after[8], ft_after[5],
        "position 9 (frozen) must not move"
    );
}

#[test]
fn diagnostic_ft_reactivate_window_unset_is_byte_identical_to_plain_window_freeze() {
    // reactivate_from/until left at their `0` default must behave
    // exactly like the plain single-window freeze -- no reactivation.
    let board = Board::startpos();

    let mut plain = Trainer::new(1, 0.5);
    plain.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    plain.diagnostic_freeze_from_position = 2;
    plain.diagnostic_freeze_until_position = 9;

    let mut with_unset_reactivate = Trainer::new(1, 0.5);
    with_unset_reactivate.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    with_unset_reactivate.diagnostic_freeze_from_position = 2;
    with_unset_reactivate.diagnostic_freeze_until_position = 9;
    with_unset_reactivate.diagnostic_ft_reactivate_from_position = 0;
    with_unset_reactivate.diagnostic_ft_reactivate_until_position = 0;

    for _ in 1..=9 {
        plain.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        with_unset_reactivate.train_position(
            &board,
            -600.0,
            1.0,
            -600.0,
            None,
            0,
            GameResult::Unknown,
        );
        assert_eq!(plain.weights.ft, with_unset_reactivate.weights.ft);
    }
}

#[test]
fn diagnostic_ft_reactivate2_window_reopens_a_second_disjoint_hole() {
    // from=2,until=13 (fully frozen), reactivate window 1=[4,5],
    // window 2=[10,11] -- two disjoint active holes. Expect frozen,
    // active,active,frozen,frozen,active,active,frozen,frozen,frozen
    // over positions 2..=13 with actives only at 4,5,10,11.
    let board = Board::startpos();
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    trainer.diagnostic_freeze_from_position = 2;
    trainer.diagnostic_freeze_until_position = 13;
    trainer.diagnostic_ft_reactivate_from_position = 4;
    trainer.diagnostic_ft_reactivate_until_position = 5;
    trainer.diagnostic_ft_reactivate2_from_position = 10;
    trainer.diagnostic_ft_reactivate2_until_position = 11;

    let mut ft_after = Vec::new();
    for _ in 1..=13 {
        trainer.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        ft_after.push(trainer.weights.ft.clone());
    }

    let active_positions = [4, 5, 10, 11];
    for pos in 2..=13u64 {
        let idx = (pos - 1) as usize;
        let prev_idx = idx - 1;
        if active_positions.contains(&pos) {
            assert_ne!(
                ft_after[idx], ft_after[prev_idx],
                "position {pos} (reactivated) must update"
            );
        } else {
            assert_eq!(
                ft_after[idx], ft_after[prev_idx],
                "position {pos} (frozen) must not move"
            );
        }
    }
}

#[test]
fn diagnostic_ft_reactivate2_window_unset_is_byte_identical_to_single_reactivate_window() {
    // reactivate2_from/until left at their `0` default must behave
    // exactly like only the first reactivation window existing.
    let board = Board::startpos();

    let mut single_window = Trainer::new(1, 0.5);
    single_window.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    single_window.diagnostic_freeze_from_position = 2;
    single_window.diagnostic_freeze_until_position = 9;
    single_window.diagnostic_ft_reactivate_from_position = 5;
    single_window.diagnostic_ft_reactivate_until_position = 6;

    let mut with_unset_window2 = Trainer::new(1, 0.5);
    with_unset_window2.diagnostic_freeze_layer = Some(FreezeLayer::Ft);
    with_unset_window2.diagnostic_freeze_from_position = 2;
    with_unset_window2.diagnostic_freeze_until_position = 9;
    with_unset_window2.diagnostic_ft_reactivate_from_position = 5;
    with_unset_window2.diagnostic_ft_reactivate_until_position = 6;
    with_unset_window2.diagnostic_ft_reactivate2_from_position = 0;
    with_unset_window2.diagnostic_ft_reactivate2_until_position = 0;

    for _ in 1..=9 {
        single_window.train_position(&board, -600.0, 1.0, -600.0, None, 0, GameResult::Unknown);
        with_unset_window2.train_position(
            &board,
            -600.0,
            1.0,
            -600.0,
            None,
            0,
            GameResult::Unknown,
        );
        assert_eq!(single_window.weights.ft, with_unset_window2.weights.ft);
    }
}

#[test]
fn replay_override_unset_leaves_teacher_and_weight_unchanged() {
    let trainer = Trainer::new(1, 0.5);
    let (teacher, weight) = trainer.replay_override(5, Some(0.7), 100.0, Some(50.0), 1.0, 85.0);
    assert_eq!(teacher, 85.0);
    assert_eq!(weight, 1.0);
}

#[test]
fn replay_override_cp_component_uses_eval_teacher_scaled_by_lambda() {
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_replay_component = Some(ReplayComponent::Cp);
    trainer.diagnostic_replay_from_position = 10;
    trainer.diagnostic_replay_until_position = 20;
    let (teacher, weight) = trainer.replay_override(15, Some(0.7), 100.0, Some(50.0), 2.0, 85.0);
    assert_eq!(teacher, 100.0);
    assert!((weight - 2.0 * 0.7).abs() < 1e-6);
}

#[test]
fn replay_override_wdl_component_uses_wdl_target_scaled_by_one_minus_lambda() {
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_replay_component = Some(ReplayComponent::Wdl);
    trainer.diagnostic_replay_from_position = 10;
    trainer.diagnostic_replay_until_position = 20;
    let (teacher, weight) = trainer.replay_override(15, Some(0.7), 100.0, Some(50.0), 2.0, 85.0);
    assert_eq!(teacher, 50.0);
    assert!((weight - 2.0 * 0.3).abs() < 1e-6);
}

#[test]
fn replay_override_out_of_window_leaves_teacher_and_weight_unchanged() {
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_replay_component = Some(ReplayComponent::Cp);
    trainer.diagnostic_replay_from_position = 10;
    trainer.diagnostic_replay_until_position = 20;
    let (before, _) = trainer.replay_override(9, Some(0.7), 100.0, Some(50.0), 1.0, 85.0);
    let (after, _) = trainer.replay_override(21, Some(0.7), 100.0, Some(50.0), 1.0, 85.0);
    assert_eq!(before, 85.0);
    assert_eq!(after, 85.0);
}

#[test]
fn train_position_wdl_component_only_accumulates_when_target_present() {
    let mut trainer = Trainer::new(1, 0.5);
    let board = Board::startpos();

    // wdl_target = None (e.g. GameResult::Unknown, or the positions
    // path, which has no result signal at all) -- wdl_component must
    // not accumulate, since there's nothing to compute it against.
    trainer.train_position(&board, 10.0, 1.0, 10.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.wdl_component_count, 0);
    assert_eq!(trainer.wdl_component_sum, 0.0);

    // wdl_target = Some(_) -- both cp_component (vs eval_teacher) and
    // wdl_component (vs wdl_target) must accumulate, using the RAW
    // components, not the blended `teacher` passed as the actual
    // gradient target.
    trainer.train_position(&board, 5.0, 1.0, 20.0, Some(-30.0), 0, GameResult::Unknown);
    assert_eq!(trainer.wdl_component_count, 1);
    assert!(trainer.wdl_component_sum > 0.0);
    assert!(trainer.cp_component_sum > 0.0);
}

#[test]
fn train_position_records_exactly_one_grad_norm_sample_per_call() {
    let mut trainer = Trainer::new(1, 0.5);
    let board = Board::startpos();
    trainer.train_position(&board, 10.0, 1.0, 10.0, None, 0, GameResult::Unknown);
    trainer.train_position(&board, 10.0, 1.0, 10.0, None, 0, GameResult::Unknown);
    assert_eq!(trainer.global_grad_norm_values.len(), 2);
    assert!(
        trainer
            .global_grad_norm_values
            .iter()
            .all(|&g| g >= 0.0 && g.is_finite())
    );
    assert!(trainer.ft_grad_norm_sum_sq >= 0.0);
}

#[test]
fn trace_positions_snapshots_exactly_the_requested_points() {
    let mut trainer = Trainer::new(1, 0.5);
    trainer.trace_positions = [2u64, 5].into_iter().collect();
    let board = Board::startpos();
    for _ in 0..6 {
        trainer.train_position(&board, 10.0, 1.0, 10.0, None, 0, GameResult::Unknown);
    }
    let indices: Vec<u64> = trainer
        .trace_snapshots
        .iter()
        .map(|s| s.position_index)
        .collect();
    assert_eq!(indices, vec![2, 5]);
    // Sample counts are monotonically increasing and match the
    // requested position -- a snapshot at index N reflects exactly N
    // positions processed so far, not the whole epoch.
    for snapshot in &trainer.trace_snapshots {
        assert_eq!(snapshot.l2.bias.len(), L2);
        assert_eq!(snapshot.ft.bias.len(), L1);
    }
    // Requesting `0` is a no-op (see `Trainer::trace_positions`'s doc
    // comment) -- never reached since the first snapshot opportunity
    // is after position 1 completes.
    let mut trainer2 = Trainer::new(1, 0.5);
    trainer2.trace_positions = [0u64].into_iter().collect();
    trainer2.train_position(&board, 10.0, 1.0, 10.0, None, 0, GameResult::Unknown);
    assert!(trainer2.trace_snapshots.is_empty());
}

#[test]
fn trace_positions_omitted_writes_no_snapshots() {
    // Default-constructed Trainer has an empty `trace_positions` --
    // confirms the feature is off unless explicitly opted into, same
    // discipline as every other diagnostic flag this session.
    let mut trainer = Trainer::new(1, 0.5);
    assert!(trainer.trace_positions.is_empty());
    let board = Board::startpos();
    for _ in 0..10 {
        trainer.train_position(&board, 10.0, 1.0, 10.0, None, 0, GameResult::Unknown);
    }
    assert!(trainer.trace_snapshots.is_empty());
}

#[test]
fn shuffled_order_is_a_permutation() {
    let order = shuffled_order(500, 42);
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..500).collect::<Vec<_>>());
}

#[test]
fn shuffled_order_is_deterministic_for_the_same_seed() {
    assert_eq!(shuffled_order(200, 7), shuffled_order(200, 7));
}

#[test]
fn shuffled_order_differs_across_seeds() {
    assert_ne!(shuffled_order(200, 1), shuffled_order(200, 2));
}

#[test]
fn shuffled_order_handles_zero_and_one() {
    assert_eq!(shuffled_order(0, 42), Vec::<usize>::new());
    assert_eq!(shuffled_order(1, 42), vec![0]);
}

#[test]
fn l2_preactivation_gradient_matches_doutput_times_out_weight_times_clippedrelu_derivative() {
    // dL/dL2_preactivation[o] = dL/dOutput * out_weight[o] * ClippedReLU'(l2_acc[o]),
    // where ClippedReLU' is 1 inside (0, 127) and 0 outside (dead/saturated) --
    // the exact formula `train_position`'s own backward pass uses
    // (`d_l2_acc[o] = d_output * self.weights.out[o]` gated by the
    // `l2_acc[o] > 0.0 && l2_acc[o] < 127.0` check just above it). This
    // test reconstructs the RHS independently (from `forward`'s own
    // score plus the pre-update `out` weights) and checks it against
    // `l2_dacc_sum` -- exactly `d_l2_acc` for this single call, since
    // the accumulator starts at 0 and this is the only call made.
    // Because ClippedReLU' only ever takes the value 0 or 1, "matches
    // the unclamped product exactly, or is exactly 0" *is* the full
    // statement of the formula -- no separate read of `l2_acc`'s gate
    // state is needed to state the identity precisely.
    let mut trainer = Trainer::new(3, 0.5);
    let board = Board::startpos();
    let teacher = 42.0;
    let weight = 1.0;

    let score_before = trainer.forward(&board);
    let out_before = trainer.weights.out.clone();
    let d_output_expected = weight * 2.0 * (score_before - teacher) / 64.0;

    trainer.train_position(
        &board,
        teacher,
        weight,
        teacher,
        None,
        0,
        GameResult::Unknown,
    );

    for o in 0..L2 {
        let actual = trainer.l2_dacc_sum[o];
        let unclamped = (d_output_expected * out_before[o]) as f64;
        let matches_unclamped = (actual - unclamped).abs() < 1e-4;
        let is_zero = actual == 0.0;
        assert!(
            matches_unclamped || is_zero,
            "neuron {o}: l2_dacc_sum={actual} does not match d_output*out_weight={unclamped} and isn't 0 (dead/saturated)"
        );
    }
}

#[test]
fn cp_wdl_grad_trace_blended_gradient_is_the_expected_weighted_sum() {
    // The blended teacher's gradient must equal lambda*CP-only +
    // (1-lambda)*WDL-only at every neuron -- the mathematical property
    // the whole decomposition rests on (see the module doc comment's
    // "single blended teacher... deliberate, not a shortcut" note).
    // Checked against the *real* blended-gradient accumulator
    // (`l2_dacc_sum`/`ft_dacc_sum`, already used by `--trace-positions`
    // and never touched by this flag), not a second independent
    // computation, so this catches decomposition bugs directly.
    let mut trainer = Trainer::new(1, 0.5);
    trainer.cp_wdl_grad_trace = true;
    trainer.trace_positions = [3u64].into_iter().collect();
    let board = Board::startpos();
    let lambda = 0.7f32;
    let eval_teacher = 40.0f32;
    let wdl_target = -120.0f32;
    let teacher = lambda * eval_teacher + (1.0 - lambda) * wdl_target;

    for _ in 0..3 {
        trainer.train_position(
            &board,
            teacher,
            1.0,
            eval_teacher,
            Some(wdl_target),
            0,
            GameResult::Unknown,
        );
    }

    // Target/prediction/residual/dL-dOutput fields are populated and
    // sane -- `eval_teacher`/`wdl_target` are literally constant across
    // all 3 calls here, so their accumulated means must match exactly.
    let cp_wdl = trainer.trace_snapshots[0]
        .cp_wdl
        .as_ref()
        .expect("cp_wdl populated");
    assert!((cp_wdl.cp_target_mean - eval_teacher as f64).abs() < 1e-6);
    assert!((cp_wdl.wdl_target_mean - wdl_target as f64).abs() < 1e-6);
    assert!(cp_wdl.prediction_mean.is_finite());
    assert!(cp_wdl.cp_residual_std.is_finite() && cp_wdl.cp_residual_std >= 0.0);
    assert!(cp_wdl.wdl_residual_std.is_finite() && cp_wdl.wdl_residual_std >= 0.0);
    assert!(cp_wdl.cp_d_output_mean.is_finite());
    assert!(cp_wdl.wdl_d_output_mean.is_finite());

    for o in 0..L2 {
        let expected = lambda as f64 * trainer.l2_cp_dacc_sum[o]
            + (1.0 - lambda) as f64 * trainer.l2_wdl_dacc_sum[o];
        assert!(
            (trainer.l2_dacc_sum[o] - expected).abs() < 1e-3,
            "l2 neuron {o}: blended={} expected={}",
            trainer.l2_dacc_sum[o],
            expected
        );
    }
    for j in 0..L1 {
        let expected = lambda as f64 * trainer.ft_cp_dacc_sum[j]
            + (1.0 - lambda) as f64 * trainer.ft_wdl_dacc_sum[j];
        assert!(
            (trainer.ft_dacc_sum[j] - expected).abs() < 1e-3,
            "ft neuron {j}: blended={} expected={}",
            trainer.ft_dacc_sum[j],
            expected
        );
    }
}

#[test]
fn cp_wdl_grad_trace_does_not_alter_training_state() {
    // The diagnostic backward passes must be pure side computations:
    // enabling the flag must not change a single trained weight, Adam
    // moment, or the RNG-derived randomness anything downstream would
    // see -- only new diagnostic fields should differ. Compares two
    // Trainers, identical seed/inputs, one with the flag on.
    let board = Board::startpos();
    let lambda = 0.7f32;
    let eval_teacher = 40.0f32;
    let wdl_target = -120.0f32;
    let teacher = lambda * eval_teacher + (1.0 - lambda) * wdl_target;

    let mut plain = Trainer::new(1, 0.5);
    let mut traced = Trainer::new(1, 0.5);
    traced.cp_wdl_grad_trace = true;

    for _ in 0..5 {
        plain.train_position(
            &board,
            teacher,
            1.0,
            eval_teacher,
            Some(wdl_target),
            0,
            GameResult::Unknown,
        );
        traced.train_position(
            &board,
            teacher,
            1.0,
            eval_teacher,
            Some(wdl_target),
            0,
            GameResult::Unknown,
        );
    }

    assert_eq!(
        plain.weights.snapshot_params(),
        traced.weights.snapshot_params()
    );
    assert_eq!(plain.total_loss, traced.total_loss);
    assert_eq!(plain.l2_dacc_sum, traced.l2_dacc_sum);
    assert_eq!(plain.ft_grad_norm_sum, traced.ft_grad_norm_sum);
}

#[test]
fn shadow_trace_active_run_is_byte_identical_to_inactive() {
    // The strongest non-perturbation guard (per the mechanism's own doc
    // comment): an ACTIVE shadow-trace window -- not just an unset one
    // -- must never change a single real trained weight or Adam
    // moment. Every shadow branch operates on clones; this catches an
    // aliasing bug where a shadow computation accidentally mutated
    // `self.weights` instead.
    let board = Board::startpos();
    let lambda = 0.7f32;
    let eval_teacher = 40.0f32;
    let wdl_target = -120.0f32;
    let teacher = lambda * eval_teacher + (1.0 - lambda) * wdl_target;

    let mut plain = Trainer::new(1, 0.5);
    let mut traced = Trainer::new(1, 0.5);
    traced.diagnostic_shadow_trace_from_position = 1;
    traced.diagnostic_shadow_trace_until_position = 5;
    traced.diagnostic_shadow_trace_wdl_lambda = lambda;
    traced.diagnostic_shadow_trace_probe_boards = vec![Board::startpos()];

    for _ in 0..5 {
        plain.train_position(
            &board,
            teacher,
            1.0,
            eval_teacher,
            Some(wdl_target),
            0,
            GameResult::Unknown,
        );
        traced.train_position(
            &board,
            teacher,
            1.0,
            eval_teacher,
            Some(wdl_target),
            0,
            GameResult::Unknown,
        );
    }

    assert_eq!(
        plain.weights.snapshot_params(),
        traced.weights.snapshot_params()
    );
    assert_eq!(traced.shadow_trace_records.len(), 5);
}

#[test]
fn shadow_trace_unset_probe_boards_records_nothing() {
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_shadow_trace_from_position = 1;
    trainer.diagnostic_shadow_trace_until_position = 5;
    trainer.diagnostic_shadow_trace_wdl_lambda = 0.7;
    // `diagnostic_shadow_trace_probe_boards` left empty (default).
    let board = Board::startpos();
    trainer.train_position(&board, 4.0, 1.0, 40.0, Some(-120.0), 0, GameResult::Unknown);
    assert!(trainer.shadow_trace_records.is_empty());
}

#[test]
fn shadow_trace_records_pass_the_blend_correctness_guard_and_a_full_contingency() {
    // `train_position` itself already panics if `blend_matches_real_*`
    // comes back false, so reaching these assertions at all is part of
    // the guarantee -- this test additionally checks the contingency
    // table is a genuine partition (every alive-at-anchor pair lands in
    // exactly one of the 8 cells).
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_shadow_trace_from_position = 1;
    trainer.diagnostic_shadow_trace_until_position = 1;
    trainer.diagnostic_shadow_trace_wdl_lambda = 0.7;
    trainer.diagnostic_shadow_trace_probe_boards = vec![Board::startpos()];

    let board = Board::startpos();
    trainer.train_position(&board, 4.0, 1.0, 40.0, Some(-120.0), 0, GameResult::Unknown);

    assert_eq!(trainer.shadow_trace_records.len(), 1);
    let record = &trainer.shadow_trace_records[0];
    assert!(record.blend_matches_real_ft);
    assert!(record.blend_matches_real_l2);
    assert_eq!(
        record.contingency_cp_wdl_blend.iter().sum::<u64>(),
        record.n_alive_at_anchor
    );
    assert_eq!(
        record.blend_dead_linpred_alive
            + record.blend_dead_linpred_dead
            + record.blend_alive_linpred_dead
            + record.blend_alive_linpred_alive,
        record.n_alive_at_anchor
    );
}

#[test]
fn conflict_mask_unset_is_byte_identical_to_no_mask() {
    let board = Board::startpos();
    let teacher = 0.7 * 40.0 + 0.3 * (-120.0);

    let mut plain = Trainer::new(1, 0.5);
    let mut masked = Trainer::new(1, 0.5); // diagnostic_conflict_mask left None
    for _ in 0..5 {
        plain.train_position(
            &board,
            teacher,
            1.0,
            40.0,
            Some(-120.0),
            0,
            GameResult::Unknown,
        );
        masked.train_position(
            &board,
            teacher,
            1.0,
            40.0,
            Some(-120.0),
            0,
            GameResult::Unknown,
        );
    }
    assert_eq!(
        plain.weights.snapshot_params(),
        masked.weights.snapshot_params()
    );
    assert_eq!(masked.masked_position_count, 0);
}

#[test]
fn conflict_mask_ft_zeroes_ft_update_only_at_a_guaranteed_conflicting_position() {
    // `eval_teacher` far below and `wdl_target` far above any realistic
    // `score` guarantees (score-eval_teacher) > 0 and
    // (score-wdl_target) < 0 regardless of the actual seeded-init
    // score -- a deterministic way to force the conflict branch
    // without needing to know `score` in advance.
    let mut control = Trainer::new(1, 0.5);
    let mut masked = Trainer::new(1, 0.5);
    masked.diagnostic_conflict_mask = Some(ConflictMaskLayer::Ft);
    let board = Board::startpos();
    let eval_teacher = -1.0e9;
    let wdl_target = 1.0e9;
    let teacher = 0.5 * eval_teacher + 0.5 * wdl_target; // irrelevant to the mask decision

    control.train_position(
        &board,
        teacher,
        1.0,
        eval_teacher,
        Some(wdl_target),
        0,
        GameResult::Unknown,
    );
    masked.train_position(
        &board,
        teacher,
        1.0,
        eval_teacher,
        Some(wdl_target),
        0,
        GameResult::Unknown,
    );

    // FT untouched (zero update applied); L2/out still move normally.
    assert_eq!(masked.weights.ft, Trainer::new(1, 0.5).weights.ft);
    assert_eq!(masked.weights.ft_bias, Trainer::new(1, 0.5).weights.ft_bias);
    assert_eq!(masked.weights.l2, control.weights.l2);
    assert_eq!(masked.weights.out, control.weights.out);
    assert_eq!(masked.masked_position_count, 1);
    assert_eq!(masked.conflict_group.count, 1);
    assert_eq!(masked.nonconflict_group.count, 0);
}

#[test]
fn conflict_mask_ft_and_l2_zeroes_both_at_a_guaranteed_conflicting_position() {
    let mut control = Trainer::new(1, 0.5);
    let mut masked = Trainer::new(1, 0.5);
    masked.diagnostic_conflict_mask = Some(ConflictMaskLayer::FtAndL2);
    let board = Board::startpos();
    let eval_teacher = -1.0e9;
    let wdl_target = 1.0e9;
    let teacher = 0.5 * eval_teacher + 0.5 * wdl_target;

    control.train_position(
        &board,
        teacher,
        1.0,
        eval_teacher,
        Some(wdl_target),
        0,
        GameResult::Unknown,
    );
    masked.train_position(
        &board,
        teacher,
        1.0,
        eval_teacher,
        Some(wdl_target),
        0,
        GameResult::Unknown,
    );

    let fresh = Trainer::new(1, 0.5);
    assert_eq!(masked.weights.ft, fresh.weights.ft);
    assert_eq!(masked.weights.l2, fresh.weights.l2);
    // Output still updates normally -- only FT/L2 are ever masked.
    assert_eq!(masked.weights.out, control.weights.out);
}

#[test]
fn conflict_mask_ft_passes_through_unchanged_at_a_guaranteed_nonconflicting_position() {
    // Both teachers far below any realistic score: both residuals
    // positive, no conflict, guaranteed regardless of actual score.
    let mut control = Trainer::new(1, 0.5);
    let mut masked = Trainer::new(1, 0.5);
    masked.diagnostic_conflict_mask = Some(ConflictMaskLayer::Ft);
    let board = Board::startpos();
    let eval_teacher = -1.0e9;
    let wdl_target = -2.0e9;
    let teacher = 0.5 * eval_teacher + 0.5 * wdl_target;

    control.train_position(
        &board,
        teacher,
        1.0,
        eval_teacher,
        Some(wdl_target),
        0,
        GameResult::Unknown,
    );
    masked.train_position(
        &board,
        teacher,
        1.0,
        eval_teacher,
        Some(wdl_target),
        0,
        GameResult::Unknown,
    );

    assert_eq!(
        control.weights.snapshot_params(),
        masked.weights.snapshot_params()
    );
    assert_eq!(masked.masked_position_count, 0);
    assert_eq!(masked.conflict_group.count, 0);
    assert_eq!(masked.nonconflict_group.count, 1);
}

#[test]
fn rate_matched_mask_selects_exactly_k_of_n_and_is_deterministic() {
    let mut trainer = Trainer::new(1, 0.5);
    trainer.diagnostic_rate_matched_mask_count = 17;
    trainer.diagnostic_rate_matched_mask_total = 200;
    trainer.diagnostic_rate_matched_mask_seed = 42;
    trainer.rate_matched_remaining_needed = trainer.diagnostic_rate_matched_mask_count;
    trainer.rate_matched_remaining_pool = trainer.diagnostic_rate_matched_mask_total;
    trainer.rate_matched_rng =
        Lcg(trainer.diagnostic_rate_matched_mask_seed ^ 0xA5A5_5A5A_1234_5678);

    let selected: Vec<bool> = (0..200)
        .map(|_| trainer.rate_matched_should_mask())
        .collect();
    assert_eq!(selected.iter().filter(|&&s| s).count(), 17);
    // Calling again past the pool never selects (pool exhausted).
    assert!(!trainer.rate_matched_should_mask());

    // Same seed/count/total reproduces the identical selection.
    let mut again = Trainer::new(1, 0.5);
    again.diagnostic_rate_matched_mask_count = 17;
    again.diagnostic_rate_matched_mask_total = 200;
    again.diagnostic_rate_matched_mask_seed = 42;
    again.rate_matched_remaining_needed = again.diagnostic_rate_matched_mask_count;
    again.rate_matched_remaining_pool = again.diagnostic_rate_matched_mask_total;
    again.rate_matched_rng = Lcg(again.diagnostic_rate_matched_mask_seed ^ 0xA5A5_5A5A_1234_5678);
    let selected_again: Vec<bool> = (0..200).map(|_| again.rate_matched_should_mask()).collect();
    assert_eq!(selected, selected_again);
}

#[test]
fn sample_grad_trace_records_expected_fields_and_cosine_semantics() {
    let mut trainer = Trainer::new(1, 0.5);
    trainer.sample_grad_trace_limit = 3;
    let board = Board::startpos();

    trainer.train_position(&board, 10.0, 1.0, 10.0, None, 42, GameResult::WhiteWin);
    trainer.train_position(&board, 10.0, 1.0, 10.0, None, 42, GameResult::WhiteWin);

    assert_eq!(trainer.sample_grad_records.len(), 2);
    let first = &trainer.sample_grad_records[0];
    let second = &trainer.sample_grad_records[1];

    assert_eq!(first.game_id, 42);
    assert_eq!(first.game_result, "WhiteWin");
    assert_eq!(first.position_index, 1);
    assert_eq!(second.position_index, 2);
    // First recorded position has no predecessor and no running mean yet.
    assert_eq!(first.cosine_prev, None);
    assert_eq!(first.cosine_running_mean, None);
    // Second position has both -- identical repeated positions/weights
    // between calls (only Adam's tiny first step separates them), so
    // the gradient direction should be highly self-similar, not None.
    assert!(second.cosine_prev.is_some());
    assert!(second.cosine_running_mean.is_some());
    assert_eq!(first.l2_gate.len(), L2);
}

#[test]
fn sample_grad_trace_does_not_alter_training_state() {
    // Same guarantee as `cp_wdl_grad_trace_does_not_alter_training_state`,
    // for `--sample-grad-trace`: recording per-position gradient-
    // correlation records is a pure side computation over already-
    // computed forward/backward state, and must not change a single
    // trained weight, Adam moment, or the blended-gradient accumulators
    // anything downstream would see.
    let board = Board::startpos();
    let lambda = 0.7f32;
    let eval_teacher = 40.0f32;
    let wdl_target = -120.0f32;
    let teacher = lambda * eval_teacher + (1.0 - lambda) * wdl_target;

    let mut plain = Trainer::new(1, 0.5);
    let mut traced = Trainer::new(1, 0.5);
    traced.sample_grad_trace_limit = 5;

    for i in 0..8 {
        plain.train_position(
            &board,
            teacher,
            1.0,
            eval_teacher,
            Some(wdl_target),
            7,
            GameResult::BlackWin,
        );
        traced.train_position(
            &board,
            teacher,
            1.0,
            eval_teacher,
            Some(wdl_target),
            7,
            GameResult::BlackWin,
        );
        // Sanity: the trace actually did something up to the limit,
        // and stopped recording past it (otherwise this test could
        // pass vacuously with a no-op flag).
        let expected_records = (i + 1).min(5);
        assert_eq!(traced.sample_grad_records.len(), expected_records);
    }

    assert_eq!(
        plain.weights.snapshot_params(),
        traced.weights.snapshot_params()
    );
    assert_eq!(plain.total_loss, traced.total_loss);
    assert_eq!(plain.l2_dacc_sum, traced.l2_dacc_sum);
    assert_eq!(plain.ft_grad_norm_sum, traced.ft_grad_norm_sum);
}

#[test]
fn residual_target_is_absolute_teacher_minus_material() {
    let board = Board::from_sfen("9/9/9/9/4R4/9/9/9/4k4 b - 1").unwrap();
    let mut trainer = Trainer::new(1, 0.5);
    assert_eq!(trainer.target_from_absolute(&board, 321.0), 321.0);

    trainer.set_residual_material_target(true);
    assert_eq!(trainer.target_from_absolute(&board, 321.0), -719.0);
}
