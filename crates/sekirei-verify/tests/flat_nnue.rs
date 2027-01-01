//! The flat `SEKIRW01` evaluator: its accumulator uses *saturating* `i16`
//! arithmetic, which equals a full recomputation only while no lane reaches a
//! limit. This checks that bound for synthetic weights close to the limit, then
//! compares incremental updates with a full recomputation over random games.
//!
//! The evaluator is process-wide, which is why this file is a test binary of
//! its own.

use sekirei_core::board::Board;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::nnue::{L1, NnueWeights, install_weights, weights};
use sekirei_verify::SplitMix64;

/// Every piece of the set is at most one active feature.
const PIECES: usize = 40;

/// Scales the default weights (magnitude at most 32), so that a lane may come
/// close to the `i16` limit without reaching it: 32 * 24 * (PIECES + 1) = 31488.
const SCALE: i16 = 24;

fn synthetic_weights() -> NnueWeights {
    let mut w = NnueWeights::default_lcg();
    for value in w.ft.iter_mut().flatten().chain(&mut w.ft_bias) {
        *value *= SCALE;
    }
    w
}

/// The largest magnitude any lane can reach, over all positions and all orders
/// of updates: the bias plus the `PIECES` largest weights of that lane.
fn worst_lane() -> i32 {
    let w = weights();
    (0..L1)
        .map(|lane| {
            let mut magnitudes: Vec<i32> =
                w.ft.iter().map(|row| i32::from(row[lane]).abs()).collect();
            magnitudes.sort_unstable_by(|a, b| b.cmp(a));
            i32::from(w.ft_bias[lane]).abs() + magnitudes[..PIECES].iter().sum::<i32>()
        })
        .max()
        .unwrap()
}

#[test]
fn incremental_updates_equal_a_full_recomputation() {
    install_weights(synthetic_weights()).expect("no other evaluator is loaded");
    let worst = worst_lane();
    assert!(worst <= i32::from(i16::MAX), "a lane can saturate: {worst}");

    let fresh = |board: &Board| {
        let mut copy = board.clone();
        copy.refresh_acc();
        copy.acc
    };
    let mut random = SplitMix64(0x666c_6174);
    for _ in 0..24 {
        let mut board = Board::startpos();
        board.refresh_acc();
        let mut history = Vec::new();
        for _ in 0..200 {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            for _ in 0..4 {
                let m = moves[random.next_u64() as usize % moves.len()];
                let before = board.acc.clone();

                let token = board.do_move(m);
                assert_eq!(board.acc, fresh(&board));
                board.undo_move(token);
                assert_eq!(board.acc, before);

                let token = board.do_move_for_search(m);
                assert_eq!(board.acc, fresh(&board));
                board.undo_move_for_search(token);
                assert_eq!(board.acc, before);
            }
            let m = moves[random.next_u64() as usize % moves.len()];
            let before = board.acc.clone();
            history.push((board.do_move(m), before));
        }
        while let Some((token, before)) = history.pop() {
            board.undo_move(token);
            assert_eq!(board.acc, before);
        }
    }
}
