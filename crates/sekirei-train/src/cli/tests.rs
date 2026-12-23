use super::*;
use std::collections::HashSet;

#[test]
fn manifest_alias_check_normalizes_missing_ancestor_and_parent_components() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("input.jsonl");
    fs::write(&input, b"protected input").unwrap();
    let destination = root.path().join("missing/../input.jsonl");
    let output = root.path().join("weights.bin");
    assert!(
        validate_positions_manifest_destination(
            &destination,
            &[Some(&input)],
            &output,
            &[],
            None,
            3,
        )
        .is_err()
    );
    assert!(!root.path().join("missing").exists());
    assert_eq!(fs::read(&input).unwrap(), b"protected input");
    let separate = root.path().join("missing/../new-audit/report.json");
    assert!(
        validate_positions_manifest_destination(&separate, &[Some(&input)], &output, &[], None, 3,)
            .is_ok()
    );
    assert!(!root.path().join("new-audit").exists());
}

#[test]
fn manifest_alias_check_protects_final_and_input_weight_companions() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("weights.bin");
    let teacher = root.path().join("teacher.bin");
    let initial = root.path().join("initial.bin");
    let companions = [
        output.with_extension("meta.json"),
        output.with_extension("resume.json"),
        output.with_extension("best.bin"),
        output.with_extension("best.meta.json"),
        teacher.with_extension("meta.json"),
        initial.with_extension("meta.json"),
    ];
    for path in companions {
        fs::write(&path, b"protected artifact").unwrap();
        assert!(
            validate_positions_manifest_destination(
                &path,
                &[],
                &output,
                &[Some(&teacher), Some(&initial)],
                None,
                3,
            )
            .is_err(),
            "did not protect {path:?}"
        );
        assert_eq!(fs::read(&path).unwrap(), b"protected artifact");
    }
    assert!(
        validate_positions_manifest_destination(
            &root.path().join("separate-audit.json"),
            &[],
            &output,
            &[Some(&teacher), Some(&initial)],
            None,
            3,
        )
        .is_ok()
    );
}

#[cfg(unix)]
#[test]
fn manifest_alias_check_resolves_symlink_before_parent_component() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let physical = root.path().join("physical");
    fs::create_dir_all(physical.join("child")).unwrap();
    symlink(physical.join("child"), root.path().join("link")).unwrap();
    let input = physical.join("input.jsonl");
    fs::write(&input, b"protected input").unwrap();
    let destination = root.path().join("link/missing/../../input.jsonl");
    assert!(paths_alias(&destination, &input).unwrap());
    assert!(!physical.join("child/missing").exists());
    assert_eq!(fs::read(&input).unwrap(), b"protected input");
    // A legitimate sibling resolves from the symlink target as well.
    assert_eq!(
        resolved_artifact_path(&root.path().join("link/missing/../../audit.json")).unwrap(),
        physical.canonicalize().unwrap().join("audit.json"),
    );
}

#[cfg(unix)]
#[test]
fn manifest_alias_check_rejects_companion_and_epoch_symlink_aliases() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("weights.bin");
    for (index, artifact) in [
        output.with_extension("best.meta.json"),
        root.path().join("weights.epoch1.meta.json"),
    ]
    .iter()
    .enumerate()
    {
        fs::write(artifact, b"protected artifact").unwrap();
        let alias = root.path().join(format!("audit-{index}.json"));
        symlink(artifact, &alias).unwrap();
        assert!(
            validate_positions_manifest_destination(&alias, &[], &output, &[], None, 3,).is_err()
        );
        assert_eq!(fs::read(artifact).unwrap(), b"protected artifact");
    }
}

#[test]
fn ranking_pair_loader_replays_strict_parent_context() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pairs.json");
    let start = board_to_sfen(&Board::startpos());
    let document = serde_json::json!({
        "schema": "sekirei.root-rank-pairs.v1",
        "diagnostic_only": true,
        "strength_claim": "not_permitted",
        "source_contract": {
            "depth": 3, "threads": 1, "spec_top_n": 0,
            "root_candidate_mode": "complete_legal_set",
            "root_candidate_limit": 32, "complete_legal_root_set": true,
            "per_category_unique_positions": 1, "normal_score_abs_max_cp": 10000
        },
        "source_teacher": {
            "binary": "teacher", "binary_sha256": "a".repeat(64),
            "weights": "weights", "weights_sha256": "b".repeat(64),
            "nnue_output": "absolute"
        },
        "pairs": [{
            "parent_id": "start",
            "category": "opening_control",
            "initial_sfen": start,
            "history_before_usi": [],
            "parent_sfen": board_to_sfen(&Board::startpos()),
            "higher_move_usi": "7g7f",
            "lower_move_usi": "2g2f",
            "teacher_score_gap_cp": 1
        }]
    });
    fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
    let pairs = load_ranking_pairs(&path).unwrap();
    assert_eq!(pairs.len(), 1);
}

#[test]
fn ranking_pair_loader_accepts_bound_preregistered_candidate_union() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pairs.json");
    let start = board_to_sfen(&Board::startpos());
    let document = serde_json::json!({
        "schema": "sekirei.root-rank-pairs.v1",
        "diagnostic_only": true,
        "strength_claim": "not_permitted",
        "source_contract": {
            "depth": 7, "threads": 1, "spec_top_n": 0,
            "root_candidate_mode": "preregistered_candidate_union",
            "root_candidate_limit": 9, "complete_legal_root_set": false,
            "candidate_source_sha256": "c".repeat(64),
            "per_category_unique_positions": 2, "normal_score_abs_max_cp": 10000
        },
        "source_teacher": {
            "binary": "teacher", "binary_sha256": "a".repeat(64),
            "weights": "weights", "weights_sha256": "b".repeat(64),
            "nnue_output": "residual-material"
        },
        "pair_selection": "adjacent",
        "pairs": [{
            "parent_id": "start",
            "category": "opening_control",
            "initial_sfen": start,
            "history_before_usi": [],
            "parent_sfen": board_to_sfen(&Board::startpos()),
            "higher_move_usi": "7g7f",
            "lower_move_usi": "2g2f",
            "teacher_score_gap_cp": 1
        }]
    });
    fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
    assert_eq!(load_ranking_pairs(&path).unwrap().len(), 1);

    let mut top_vs_rest = document.clone();
    top_vs_rest["pair_selection"] = serde_json::json!("top-vs-rest");
    fs::write(&path, serde_json::to_vec(&top_vs_rest).unwrap()).unwrap();
    let loaded = load_ranking_pairs(&path).unwrap();
    assert_eq!(loaded.len(), 1);
    let parent_pairs: Vec<_> = loaded
        .iter()
        .map(|(_, board, higher, lower, gap, label_kind)| {
            (board.clone(), *higher, *lower, *gap, *label_kind)
        })
        .collect();
    let (_, choices) = listwise_choices(&parent_pairs).unwrap();
    assert_eq!(choices.len(), 2);
    let scores: Vec<_> = choices.iter().map(|(_, score)| *score).collect();
    assert!(scores.contains(&0.0));
    assert!(scores.contains(&-1.0));

    let mut unbound = document;
    unbound["source_contract"]["candidate_source_sha256"] = serde_json::Value::Null;
    fs::write(&path, serde_json::to_vec(&unbound).unwrap()).unwrap();
    assert!(load_ranking_pairs(&path).is_err());
}

#[test]
fn ranking_pair_loader_rejects_non_strict_labels() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pairs.json");
    let start = board_to_sfen(&Board::startpos());
    let document = serde_json::json!({
        "schema": "sekirei.root-rank-pairs.v1",
        "diagnostic_only": true,
        "strength_claim": "not_permitted",
        "source_contract": {
            "depth": 3, "threads": 1, "spec_top_n": 0,
            "root_candidate_mode": "complete_legal_set",
            "root_candidate_limit": 32, "complete_legal_root_set": true,
            "per_category_unique_positions": 1, "normal_score_abs_max_cp": 10000
        },
        "source_teacher": {
            "binary": "teacher", "binary_sha256": "a".repeat(64),
            "weights": "weights", "weights_sha256": "b".repeat(64),
            "nnue_output": "absolute"
        },
        "pairs": [{
            "parent_id": "start",
            "category": "opening_control",
            "initial_sfen": start,
            "history_before_usi": [],
            "parent_sfen": board_to_sfen(&Board::startpos()),
            "higher_move_usi": "7g7f",
            "lower_move_usi": "2g2f",
            "teacher_score_gap_cp": 0
        }]
    });
    fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
    assert!(load_ranking_pairs(&path).is_err());
}

#[test]
fn ranking_pair_loader_accepts_only_explicit_mate_ordinal_labels() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pairs.json");
    let start = board_to_sfen(&Board::startpos());
    let document = serde_json::json!({
        "schema": "sekirei.root-rank-pairs.v1",
        "diagnostic_only": true,
        "strength_claim": "not_permitted",
        "source_contract": {
            "depth": 3, "threads": 1, "spec_top_n": 0,
            "root_candidate_mode": "complete_legal_set",
            "root_candidate_limit": 32, "complete_legal_root_set": true,
            "per_category_unique_positions": 1, "normal_score_abs_max_cp": 10000
        },
        "source_teacher": {
            "binary": "teacher", "binary_sha256": "a".repeat(64),
            "weights": "weights", "weights_sha256": "b".repeat(64),
            "nnue_output": "absolute"
        },
        "pairs": [{
            "parent_id": "start", "category": "opening_control",
            "initial_sfen": start, "history_before_usi": [],
            "parent_sfen": board_to_sfen(&Board::startpos()),
            "higher_move_usi": "7g7f", "lower_move_usi": "2g2f",
            "label_kind": "mate_ordinal", "teacher_order_margin": 1
        }]
    });
    fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
    let pairs = load_ranking_pairs(&path).unwrap();
    assert_eq!(pairs[0].5, RankingLabelKind::MateOrdinal);

    let mut invalid = document;
    invalid["pairs"][0]["teacher_score_gap_cp"] = serde_json::json!(1);
    fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
    assert!(load_ranking_pairs(&path).is_err());
}

#[test]
fn split_games_by_validation_key_partitions_every_index_exactly_once() {
    let openings: Vec<String> = (0..500).map(|i| format!("opening-{i}")).collect();
    let (train, valid) = split_games_by_validation_key(&openings, 0.2, 42);
    let mut combined: Vec<usize> = train.iter().chain(valid.iter()).copied().collect();
    combined.sort_unstable();
    let expected: Vec<usize> = (0..500).collect();
    assert_eq!(combined, expected);

    let train_set: HashSet<usize> = train.into_iter().collect();
    let valid_set: HashSet<usize> = valid.into_iter().collect();
    assert!(train_set.is_disjoint(&valid_set));
}

#[test]
fn split_games_by_validation_key_zero_ratio_holds_out_nothing() {
    let openings = vec!["a".to_string(), "b".to_string()];
    let (train, valid) = split_games_by_validation_key(&openings, 0.0, 42);
    assert_eq!(train.len(), 2);
    assert!(valid.is_empty());
}

#[test]
fn split_games_by_validation_key_ratio_one_holds_out_everything() {
    let openings = vec!["a".to_string(), "b".to_string()];
    let (train, valid) = split_games_by_validation_key(&openings, 1.0, 42);
    assert!(train.is_empty());
    assert_eq!(valid.len(), 2);
}

#[test]
fn split_games_by_validation_key_is_deterministic_for_the_same_seed() {
    let openings: Vec<String> = (0..300).map(|i| format!("sfen-{i}")).collect();
    let a = split_games_by_validation_key(&openings, 0.3, 7);
    let b = split_games_by_validation_key(&openings, 0.3, 7);
    assert_eq!(a, b);
}

#[test]
fn split_games_by_validation_key_keeps_identical_openings_together() {
    let openings = vec![
        "opening-a".to_string(),
        "opening-a".to_string(),
        "opening-b".to_string(),
        "opening-b".to_string(),
    ];
    let (train, valid) = split_games_by_validation_key(&openings, 0.5, 42);
    let train_set: HashSet<usize> = train.into_iter().collect();
    let valid_set: HashSet<usize> = valid.into_iter().collect();
    for pair in [[0, 1], [2, 3]] {
        assert_eq!(train_set.contains(&pair[0]), train_set.contains(&pair[1]));
        assert_eq!(valid_set.contains(&pair[0]), valid_set.contains(&pair[1]));
    }
}

#[test]
fn dataset_hash_is_deterministic_for_the_same_file_list() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.csa");
    let b = dir.path().join("b.csa");
    fs::write(&a, "hello").unwrap();
    fs::write(&b, "worldworld").unwrap();
    let h1 = dataset_hash(&[a.clone(), b.clone()]);
    let h2 = dataset_hash(&[b, a]); // order-independent: sorted internally
    assert_eq!(h1, h2);
}

#[test]
fn dataset_hash_changes_when_a_file_size_changes() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.csa");
    fs::write(&a, "hello").unwrap();
    let before = dataset_hash(std::slice::from_ref(&a));
    fs::write(&a, "hello, much longer content now").unwrap();
    let after = dataset_hash(&[a]);
    assert_ne!(before, after);
}

#[test]
fn corpus_sha256_is_path_independent_and_content_sensitive() {
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    let a = first.path().join("one.csa");
    let b = second.path().join("renamed.csa");
    fs::write(&a, b"same bytes").unwrap();
    fs::write(&b, b"same bytes").unwrap();
    assert_eq!(
        corpus_sha256(std::slice::from_ref(&a)).unwrap(),
        corpus_sha256(std::slice::from_ref(&b)).unwrap()
    );
    fs::write(&b, b"Same bytes").unwrap();
    assert_ne!(
        corpus_sha256(std::slice::from_ref(&a)).unwrap(),
        corpus_sha256(std::slice::from_ref(&b)).unwrap()
    );
}

#[test]
fn diagnostic_manifest_sha256_uses_file_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("label_manifest.json");
    fs::write(&manifest, b"abc").unwrap();
    assert_eq!(
        file_sha256(&manifest).unwrap(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    fs::write(&manifest, b"abd").unwrap();
    assert_ne!(
        file_sha256(&manifest).unwrap(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn expected_position_sha256_fails_closed() {
    let actual = "a".repeat(64);
    assert!(verify_expected_sha256("positions", None, &actual).is_ok());
    assert!(verify_expected_sha256("positions", Some(&actual.to_uppercase()), &actual).is_ok());
    assert!(verify_expected_sha256("positions", Some(&"b".repeat(64)), &actual).is_err());
    assert!(verify_expected_sha256("positions", Some("short"), &actual).is_err());
}

#[test]
fn checkpoint_sidecar_write_is_atomic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("checkpoint.meta.json");
    write_atomic(&path, b"first").unwrap();
    write_atomic(&path, b"second").unwrap();

    assert_eq!(fs::read(&path).unwrap(), b"second");
    assert!(
        !path
            .with_file_name(format!(".checkpoint.meta.json.tmp-{}", std::process::id()))
            .exists()
    );
}

#[test]
fn nnue_output_parses_known_modes_and_rejects_unknown() {
    assert_eq!(NnueOutput::parse("absolute"), Ok(NnueOutput::Absolute));
    assert_eq!(
        NnueOutput::parse("residual-material"),
        Ok(NnueOutput::ResidualMaterial)
    );
    assert!(NnueOutput::parse("guessed").is_err());
}

#[test]
fn output_mode_sidecar_declares_residual_baseline() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("candidate.bin");
    fs::write(&output, b"synthetic checkpoint").unwrap();
    save_output_mode_sidecar(&output, NnueOutput::ResidualMaterial).unwrap();
    let text = fs::read_to_string(output.with_extension("meta.json")).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["nnue_output"], "residual-material");
    assert_eq!(value["baseline"], "material-v1");
    assert!(value["checkpoint_hash"].as_str().is_some());
}

#[test]
fn residual_teacher_metadata_requires_matching_sidecar_and_hash() {
    let dir = tempfile::tempdir().unwrap();
    let weights = dir.path().join("teacher.bin");
    let bytes = b"fixed teacher checkpoint";
    fs::write(&weights, bytes).unwrap();

    assert!(validate_nnue_output_metadata(&weights, NnueOutput::ResidualMaterial, bytes).is_err());

    save_output_mode_sidecar(&weights, NnueOutput::ResidualMaterial).unwrap();
    validate_nnue_output_metadata(&weights, NnueOutput::ResidualMaterial, bytes).unwrap();
    assert!(validate_nnue_output_metadata(&weights, NnueOutput::Absolute, bytes).is_err());

    fs::write(&weights, b"different teacher checkpoint").unwrap();
    assert!(
        validate_nnue_output_metadata(
            &weights,
            NnueOutput::ResidualMaterial,
            b"different teacher checkpoint"
        )
        .is_err()
    );
}

#[test]
fn legacy_absolute_teacher_without_sidecar_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let weights = dir.path().join("legacy.bin");
    let bytes = b"legacy absolute teacher";
    fs::write(&weights, bytes).unwrap();
    validate_nnue_output_metadata(&weights, NnueOutput::Absolute, bytes).unwrap();
}

#[test]
fn best_checkpoint_copy_is_atomic_and_cleans_up_temp_file() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("weights.epoch1.bin");
    let destination = dir.path().join("weights.best.bin");
    fs::write(&source, b"new checkpoint").unwrap();
    fs::write(&destination, b"old checkpoint").unwrap();

    assert_eq!(copy_atomic(&source, &destination).unwrap(), 14);
    assert_eq!(fs::read(&destination).unwrap(), b"new checkpoint");
    assert_eq!(
        fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry
                .file_name()
                .to_string_lossy()
                .contains(".best.bin.tmp-"))
            .count(),
        0
    );
}

#[test]
fn split_games_by_validation_key_differs_across_well_separated_seeds() {
    // NOT `seed=1` vs `seed=2`: `sfen_hash` XORs the seed in as a
    // single final step rather than mixing it through the FNV rounds,
    // so adjacent seeds barely perturb `hash % 1000` -- verified this
    // empirically (0/300 indices changed side for seeds 1 vs 2, in
    // this same 0.3 split). Pre-existing property of shared
    // `positions::sfen_hash`, not something this function can or
    // should work around -- use seeds far enough apart that the XOR
    // actually flips high bits too.
    let openings: Vec<String> = (0..300).map(|i| format!("sfen-{i}")).collect();
    let a = split_games_by_validation_key(&openings, 0.3, 1);
    let b = split_games_by_validation_key(&openings, 0.3, 999_983);
    assert_ne!(a, b);
}

#[test]
fn standard_start_opening_prefixes_produce_a_nonempty_holdout() {
    // Regression for the ordinary-CSA failure mode: grouping only by
    // startpos made all games train or all games validation. Distinct
    // early lines must instead be eligible for a deterministic fold.
    let keys: Vec<String> = (0..128)
        .map(|i| format!("startpos\0opening-move-{i}"))
        .collect();
    let (train, valid) = split_games_by_validation_key(&keys, 0.2, 42);
    assert!(!train.is_empty());
    assert!(!valid.is_empty());
}
