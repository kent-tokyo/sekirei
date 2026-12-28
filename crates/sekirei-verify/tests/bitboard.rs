//! Compares `Bitboard` with a set of square indices.

use std::collections::BTreeSet;

use sekirei_core::bitboard::Bitboard;
use sekirei_core::square::Square;
use sekirei_verify::SplitMix64;

type Model = BTreeSet<u8>;

fn model(board: Bitboard) -> Model {
    assert_eq!(board.0 >> 81, 0, "bit outside the board");
    (0..81).filter(|&i| board.0 >> i & 1 == 1).collect()
}

fn board(model: &Model) -> Bitboard {
    let mut board = Bitboard::EMPTY;
    for &i in model {
        board.set(Square::from_index(i));
    }
    board
}

fn check(bitboard: Bitboard, expected: &Model) {
    assert_eq!(&model(bitboard), expected);
    assert_eq!(bitboard.popcount() as usize, expected.len());
    assert_eq!(bitboard.is_empty(), expected.is_empty());
    assert_eq!(bitboard.lsb().map(Square::index), expected.first().copied());
    for i in 0..81 {
        assert_eq!(
            bitboard.contains(Square::from_index(i)),
            expected.contains(&i)
        );
    }
    let mut rest = bitboard;
    let popped: Vec<u8> = std::iter::from_fn(|| rest.pop_lsb())
        .map(Square::index)
        .collect();
    assert!(popped.iter().eq(expected.iter()));
    assert!(rest.is_empty());
}

fn check_pair(a: &Model, b: &Model) {
    let (x, y) = (board(a), board(b));
    let full: Model = (0..81).collect();
    check(x | y, &(a | b));
    check(x & y, &(a & b));
    check(x ^ y, &(a ^ b));
    check(x.and_not(y), &(a - b));
    check(!x, &(&full - a));

    let mut z = x;
    z |= y;
    assert_eq!(z, x | y);
    let mut z = x;
    z &= y;
    assert_eq!(z, x & y);
    let mut z = x;
    z ^= y;
    assert_eq!(z, x ^ y);
}

#[test]
fn every_pair_of_squares() {
    for a in 0..81 {
        let one = Model::from([a]);
        check(Bitboard::from_square(Square::from_index(a)), &one);
        for b in 0..81 {
            let mut set = board(&one);
            set.set(Square::from_index(b));
            assert_eq!(model(set), Model::from([a, b]));
            set.unset(Square::from_index(b));
            let rest: Model = one.iter().copied().filter(|&i| i != b).collect();
            assert_eq!(model(set), rest);
        }
    }
}

#[test]
fn seeded_random_sets() {
    let mut random = SplitMix64(0x5ec1_4e17);
    let mut set = || -> Model {
        let bits = u128::from(random.next_u64()) << 64 | u128::from(random.next_u64());
        (0..81).filter(|&i| bits >> i & 1 == 1).collect()
    };
    check_pair(&Model::new(), &(0..81).collect());
    for _ in 0..2_000 {
        check_pair(&set(), &set());
    }
}

#[test]
fn named_masks_cover_the_stated_squares() {
    let ranks = |from: u8, to: u8| -> Model {
        (0..81)
            .filter(|i| (from..=to).contains(&(i % 9 + 1)))
            .collect()
    };
    check(Bitboard::EMPTY, &Model::new());
    check(Bitboard::FULL, &(0..81).collect());
    for (mask, from, to) in [
        (Bitboard::RANK_1, 1, 1),
        (Bitboard::RANK_2, 2, 2),
        (Bitboard::RANK_3, 3, 3),
        (Bitboard::RANK_7, 7, 7),
        (Bitboard::RANK_8, 8, 8),
        (Bitboard::RANK_9, 9, 9),
        (Bitboard::PROMOTE_BLACK, 1, 3),
        (Bitboard::PROMOTE_WHITE, 7, 9),
        (Bitboard::STUCK_FU_KYOU_BLACK, 1, 1),
        (Bitboard::STUCK_FU_KYOU_WHITE, 9, 9),
        (Bitboard::STUCK_KEI_BLACK, 1, 2),
        (Bitboard::STUCK_KEI_WHITE, 8, 9),
    ] {
        check(mask, &ranks(from, to));
    }
    for file_0 in 0..9 {
        check(
            Bitboard::file_bb(file_0),
            &(0..81).filter(|i| i / 9 == file_0).collect(),
        );
    }
}
