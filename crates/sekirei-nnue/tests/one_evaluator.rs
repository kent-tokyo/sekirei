//! A process uses one evaluator family. This lives in its own test binary
//! because loading either network changes process-wide state.

use std::io::ErrorKind;

use sekirei_nnue::{halfkp, nnue};

#[test]
fn halfkp_is_refused_once_sekirw01_weights_are_active() {
    nnue::install_weights(nnue::NnueWeights::default_lcg()).expect("first install");

    let error = halfkp::install_network(halfkp::HalfKpNetwork::random(1))
        .expect_err("a second evaluator family must be refused");

    assert_eq!(error.kind(), ErrorKind::AlreadyExists);
    assert!(halfkp::active_network().is_none());
}
