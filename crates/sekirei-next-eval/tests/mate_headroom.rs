//! The `mate_headroom` example.

#[allow(dead_code)]
#[path = "../examples/mate_headroom.rs"]
mod mate_headroom;

use mate_headroom::measure;

#[test]
fn a_proof_is_counted_and_rest_of_the_line_is_kept() {
    let out = measure("k8/2K6/9/9/4R4/9/9/9/9 b - 1\tgame", 1_000, 3).unwrap();
    assert_eq!(out["outcome"], "mate");
    assert_eq!(out["rest"], "game");
    // The position and the mated one.
    assert_eq!(out["proof"], 2);
}

#[test]
fn no_mate_has_no_proof_and_a_bad_position_is_an_error() {
    let start = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    let out = measure(start, 1_000, 3).unwrap();
    assert_ne!(out["outcome"], "mate");
    assert!(out["proof"].is_null());
    assert!(measure("not a position", 1_000, 3).is_err());
}
