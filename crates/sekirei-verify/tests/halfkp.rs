//! Compares the incrementally updated HalfKP accumulator with a from-scratch
//! sum over the network's own feature columns.
//!
//! The network is synthetic, with weights over the whole `i16` range, so that
//! the lanes wrap all the time. The evaluator is process-wide, which is why this
//! file is a test binary of its own.

use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::eval::evaluate;
use sekirei_core::halfkp::{self, HALF_DIMS, HalfKpNetwork, INPUT_FEATURES};
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::mv::Move;
use sekirei_core::piece::PieceKind;
use sekirei_core::square::Square;
use sekirei_verify::{HAND_KINDS, SplitMix64};

/// The feature transformer, read straight from the file image.
struct Columns {
    bias: Vec<i16>,
    weights: Vec<i16>,
}

impl Columns {
    /// A file image whose transformer is uniformly random `i16`.
    fn image(random: &mut SplitMix64) -> (Vec<u8>, Self) {
        let mut bytes = HalfKpNetwork::random(1).to_bytes();
        let description = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let mut fill = |start: usize, len: usize| -> Vec<i16> {
            bytes[start..start + 2 * len]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .map(|lane| {
                    let value = random.next_u64() as i16;
                    *lane = value.to_le_bytes();
                    value
                })
                .collect()
        };
        // version, file hash, description length, description, section hash
        let bias_at = 12 + description + 4;
        let bias = fill(bias_at, HALF_DIMS);
        let weights = fill(bias_at + 2 * HALF_DIMS, INPUT_FEATURES * HALF_DIMS);
        (bytes, Columns { bias, weights })
    }

    fn add(&self, lanes: &mut [i16; HALF_DIMS], feature: usize) {
        let column = &self.weights[feature * HALF_DIMS..][..HALF_DIMS];
        for (lane, &weight) in lanes.iter_mut().zip(column) {
            *lane = lane.wrapping_add(weight);
        }
    }

    /// Both perspectives of `board`, computed from nothing but the position.
    fn accumulate(&self, board: &Board) -> [[i16; HALF_DIMS]; 2] {
        [Color::Black, Color::White].map(|view| {
            let king = board.king_square(view).expect("both kings stay on board");
            let mut lanes: [i16; HALF_DIMS] = self.bias.clone().try_into().unwrap();
            for square in (0..81).map(Square::from_index) {
                if let Some(piece) = board.piece_at(square)
                    && let Some(feature) =
                        halfkp::board_feature(king, square, piece.kind, piece.color, view)
                {
                    self.add(&mut lanes, feature);
                }
            }
            for color in [Color::Black, Color::White] {
                for kind in HAND_KINDS {
                    for count in 1..=board.hand(color).get(kind) {
                        let feature = halfkp::hand_feature(king, kind, count, color, view)
                            .expect("a held piece is a feature");
                        self.add(&mut lanes, feature);
                    }
                }
            }
            lanes
        })
    }

    fn check(&self, board: &Board) {
        let net = halfkp::active_network().unwrap();
        assert!(!board.hkp.needs_refresh());
        let expected = self.accumulate(board);
        assert_eq!(board.hkp.values, expected);
        let us = board.side_to_move.index();
        let score = (net.forward(&expected[us], &expected[1 - us]) / halfkp::fv_scale())
            .clamp(-halfkp::MAX_EVAL, halfkp::MAX_EVAL);
        assert_eq!(evaluate(board), score);
    }
}

#[derive(Default)]
struct Seen {
    king_moves: u32,
    captures: u32,
    promotions: u32,
    drops: u32,
    deferred: u32,
}

impl Seen {
    fn note(&mut self, board: &Board, m: Move) {
        self.king_moves += u32::from(m.piece_kind == PieceKind::Ou);
        self.captures += u32::from(m.from.is_some() && board.piece_at(m.to).is_some());
        self.promotions += u32::from(m.promote);
        self.drops += u32::from(m.from.is_none());
    }
}

/// A random legal move, taking a king move more often than chance would so
/// that the rebuild path is exercised.
fn pick(moves: &[Move], random: &mut SplitMix64) -> Move {
    let kings: Vec<Move> = moves
        .iter()
        .copied()
        .filter(|m| m.piece_kind == PieceKind::Ou)
        .collect();
    let pool = if !kings.is_empty() && random.next_u64().is_multiple_of(6) {
        &kings[..]
    } else {
        moves
    };
    pool[random.next_u64() as usize % pool.len()]
}

#[test]
fn incremental_updates_equal_a_full_recomputation() {
    let mut random = SplitMix64(0x4861_6c66_4b50);
    let (image, columns) = Columns::image(&mut random);
    let network = HalfKpNetwork::from_bytes(&image).expect("a valid file");
    halfkp::install_network(network).expect("first evaluator of this process");

    let mut seen = Seen::default();
    for _ in 0..24 {
        let mut board = Board::startpos();
        board.refresh_acc();
        columns.check(&board);

        // The eager pair: every accumulator is current after every call.
        let mut history = Vec::new();
        for _ in 0..200 {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            for _ in 0..3 {
                let m = pick(&moves, &mut random);
                seen.note(&board, m);
                let before = board.hkp.clone();
                let token = board.do_move(m);
                columns.check(&board);
                board.undo_move(token);
                assert_eq!(*board.hkp, *before);
            }
            let null = board.do_null_move();
            columns.check(&board);
            board.undo_null_move(null);

            let before = board.hkp.clone();
            let token = board.do_move(pick(&moves, &mut random));
            history.push((token, before));
        }
        while let Some((token, before)) = history.pop() {
            board.undo_move(token);
            assert_eq!(board.hkp, before);
        }

        // The search pair: updates are deferred until someone asks, so several
        // moves can be applied at once.
        let mut tokens = Vec::new();
        for _ in 0..200 {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            tokens.push(board.do_move_for_search(pick(&moves, &mut random)));
            if random.next_u64().is_multiple_of(4) {
                board.materialize_hkp();
                columns.check(&board);
            } else {
                seen.deferred += u32::from(board.hkp.needs_refresh());
            }
        }
        while let Some(token) = tokens.pop() {
            board.undo_move_for_search(token);
            if random.next_u64().is_multiple_of(3) {
                board.materialize_hkp();
                columns.check(&board);
                // A sibling below a level that may have been computed late.
                if let Some(&m) = generate_legal_moves(&mut board).first() {
                    let sibling = board.do_move_for_search(m);
                    board.materialize_hkp();
                    columns.check(&board);
                    board.undo_move_for_search(sibling);
                }
            }
        }
        board.materialize_hkp();
        columns.check(&board);
    }
    assert!(seen.king_moves > 0 && seen.captures > 0);
    assert!(seen.promotions > 0 && seen.drops > 0 && seen.deferred > 0);
}
