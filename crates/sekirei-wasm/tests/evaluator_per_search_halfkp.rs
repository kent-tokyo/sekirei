//! Process-isolated test: a loaded HalfKP network survives material searches.

use sekirei_core::halfkp::{HalfKpNetwork, is_active};
use sekirei_core::sfen::STARTPOS_SFEN;
use sekirei_wasm::{computer_move_with_evaluator, load_evaluator};
use sha2::{Digest, Sha256};

#[test]
fn halfkp_material_halfkp_in_one_instance() {
    let reference = computer_move_with_evaluator(STARTPOS_SFEN, 2, 10_000, "material").unwrap();
    let reference = (reference.best_move(), reference.score(), reference.nodes());

    let bytes = HalfKpNetwork::random(23).to_bytes();
    let hash: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    load_evaluator(&bytes).expect("valid in-memory HalfKP must load");

    for _ in 0..2 {
        let network = computer_move_with_evaluator(STARTPOS_SFEN, 2, 10_000, "active").unwrap();
        assert_eq!(network.evaluator_id(), "halfkp");
        assert_eq!(network.evaluator_weight_sha256(), Some(hash.clone()));

        let material = computer_move_with_evaluator(STARTPOS_SFEN, 2, 10_000, "material").unwrap();
        assert_eq!(material.evaluator_id(), "material");
        assert_eq!(material.evaluator_weight_sha256(), None);
        assert_eq!(
            (material.best_move(), material.score(), material.nodes()),
            reference
        );
        assert!(is_active(), "the HalfKP network must be restored");
    }
}
