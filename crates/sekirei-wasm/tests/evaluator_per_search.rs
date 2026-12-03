//! Process-isolated test: one instance alternates NNUE and material searches
//! without reloading the network.

use sekirei_core::nnue::{NnueWeights, weights_active, weights_to_bytes};
use sekirei_core::sfen::STARTPOS_SFEN;
use sekirei_wasm::{computer_move, computer_move_with_evaluator, load_evaluator};
use sha2::{Digest, Sha256};

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn material_choice_skips_loaded_network_for_one_search() {
    // Before any load, both choices are material and agree with computerMove.
    let before_default = computer_move(STARTPOS_SFEN, 2, 10_000).unwrap();
    let before_material =
        computer_move_with_evaluator(STARTPOS_SFEN, 2, 10_000, "material").unwrap();
    assert_eq!(before_default.evaluator_id(), "material");
    assert_eq!(before_material.evaluator_id(), "material");
    assert_eq!(before_default.best_move(), before_material.best_move());
    assert_eq!(before_default.score(), before_material.score());
    assert_eq!(before_default.nodes(), before_material.nodes());
    let material_reference = (
        before_material.best_move(),
        before_material.score(),
        before_material.nodes(),
    );

    let bytes = weights_to_bytes(&NnueWeights::default_lcg()).unwrap();
    let hash = sha256_hex(&bytes);
    load_evaluator(&bytes).expect("valid in-memory SEKIRW must load");

    for round in 0..2 {
        let nnue = computer_move_with_evaluator(STARTPOS_SFEN, 2, 10_000, "active").unwrap();
        assert_eq!(nnue.evaluator_id(), "sekirei-nnue", "round {round}");
        assert_eq!(nnue.evaluator_version(), "SEKIRW01");
        assert_eq!(nnue.evaluator_weight_sha256(), Some(hash.clone()));

        let material = computer_move_with_evaluator(STARTPOS_SFEN, 2, 10_000, "material").unwrap();
        assert_eq!(material.evaluator_id(), "material", "round {round}");
        assert_eq!(material.evaluator_version(), "material-v1");
        assert_eq!(material.evaluator_weight_sha256(), None);
        assert_eq!(
            (material.best_move(), material.score(), material.nodes()),
            material_reference,
            "material search must match the pre-load search exactly"
        );
        assert!(weights_active(), "the loaded network must be restored");
    }

    let default_after = computer_move(STARTPOS_SFEN, 2, 10_000).unwrap();
    assert_eq!(default_after.evaluator_id(), "sekirei-nnue");
    assert_eq!(default_after.evaluator_weight_sha256(), Some(hash));
}
