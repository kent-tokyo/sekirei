//! Precomputed step and ray attack tables.

use super::*;

pub(super) const fn build_step_attacks<const N: usize>(
    deltas: [(i8, i8); N],
) -> [Bitboard; Square::NUM] {
    let mut table = [Bitboard::EMPTY; Square::NUM];
    let mut square_index = 0usize;
    while square_index < Square::NUM {
        let square = Square::from_index(square_index as u8);
        let file = square.file_0() as i8;
        let rank = square.rank_0() as i8;
        let mut mask = 0u128;
        let mut direction = 0usize;
        while direction < N {
            let (file_delta, rank_delta) = deltas[direction];
            let target_file = file + file_delta;
            let target_rank = rank + rank_delta;
            if target_file >= 0 && target_file < 9 && target_rank >= 0 && target_rank < 9 {
                let target = Square::from_fr(target_file as u8, target_rank as u8);
                mask |= 1u128 << target.index();
            }
            direction += 1;
        }
        table[square_index] = Bitboard(mask);
        square_index += 1;
    }
    table
}

pub(super) const PAWN_ATTACKS: [[Bitboard; Square::NUM]; 2] =
    [build_step_attacks([(0, -1)]), build_step_attacks([(0, 1)])];
pub(super) const KNIGHT_ATTACKS: [[Bitboard; Square::NUM]; 2] = [
    build_step_attacks([(-1, -2), (1, -2)]),
    build_step_attacks([(-1, 2), (1, 2)]),
];
pub(super) const SILVER_ATTACKS: [[Bitboard; Square::NUM]; 2] = [
    build_step_attacks([(0, -1), (-1, -1), (1, -1), (-1, 1), (1, 1)]),
    build_step_attacks([(0, 1), (-1, 1), (1, 1), (-1, -1), (1, -1)]),
];
pub(super) const GOLD_ATTACKS: [[Bitboard; Square::NUM]; 2] = [
    build_step_attacks([(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1)]),
    build_step_attacks([(0, 1), (-1, 1), (1, 1), (-1, 0), (1, 0), (0, -1)]),
];
pub(super) const KING_ATTACKS: [Bitboard; Square::NUM] = build_step_attacks([
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
]);
pub(super) const ORTHOGONAL_STEP_ATTACKS: [Bitboard; Square::NUM] =
    build_step_attacks([(0, -1), (0, 1), (-1, 0), (1, 0)]);
pub(super) const DIAGONAL_STEP_ATTACKS: [Bitboard; Square::NUM] =
    build_step_attacks([(-1, -1), (1, -1), (-1, 1), (1, 1)]);

pub(super) const fn build_drop_allowed_masks() -> [[Bitboard; 7]; 2] {
    [
        [
            Bitboard(Bitboard::FULL.0 & !Bitboard::STUCK_FU_KYOU_BLACK.0),
            Bitboard(Bitboard::FULL.0 & !Bitboard::STUCK_FU_KYOU_BLACK.0),
            Bitboard(Bitboard::FULL.0 & !Bitboard::STUCK_KEI_BLACK.0),
            Bitboard::FULL,
            Bitboard::FULL,
            Bitboard::FULL,
            Bitboard::FULL,
        ],
        [
            Bitboard(Bitboard::FULL.0 & !Bitboard::STUCK_FU_KYOU_WHITE.0),
            Bitboard(Bitboard::FULL.0 & !Bitboard::STUCK_FU_KYOU_WHITE.0),
            Bitboard(Bitboard::FULL.0 & !Bitboard::STUCK_KEI_WHITE.0),
            Bitboard::FULL,
            Bitboard::FULL,
            Bitboard::FULL,
            Bitboard::FULL,
        ],
    ]
}

pub(super) const DROP_ALLOWED_MASKS: [[Bitboard; 7]; 2] = build_drop_allowed_masks();

pub(super) const fn build_ray_attacks(file_delta: i8, rank_delta: i8) -> [Bitboard; Square::NUM] {
    let mut table = [Bitboard::EMPTY; Square::NUM];
    let mut square_index = 0usize;
    while square_index < Square::NUM {
        let square = Square::from_index(square_index as u8);
        let mut file = square.file_0() as i8 + file_delta;
        let mut rank = square.rank_0() as i8 + rank_delta;
        let mut mask = 0u128;
        while file >= 0 && file < 9 && rank >= 0 && rank < 9 {
            let target = Square::from_fr(file as u8, rank as u8);
            mask |= 1u128 << target.index();
            file += file_delta;
            rank += rank_delta;
        }
        table[square_index] = Bitboard(mask);
        square_index += 1;
    }
    table
}

pub(super) const RAY_ATTACKS: [[Bitboard; Square::NUM]; 8] = [
    build_ray_attacks(0, -1),
    build_ray_attacks(0, 1),
    build_ray_attacks(-1, 0),
    build_ray_attacks(1, 0),
    build_ray_attacks(-1, -1),
    build_ray_attacks(1, -1),
    build_ray_attacks(-1, 1),
    build_ray_attacks(1, 1),
];

pub(super) const fn combine_rays(indices: [usize; 4]) -> [Bitboard; Square::NUM] {
    let mut table = [Bitboard::EMPTY; Square::NUM];
    let mut square = 0usize;
    while square < Square::NUM {
        table[square] = Bitboard(
            RAY_ATTACKS[indices[0]][square].0
                | RAY_ATTACKS[indices[1]][square].0
                | RAY_ATTACKS[indices[2]][square].0
                | RAY_ATTACKS[indices[3]][square].0,
        );
        square += 1;
    }
    table
}

pub(super) const ORTHOGONAL_RAYS: [Bitboard; Square::NUM] = combine_rays([0, 1, 2, 3]);
pub(super) const DIAGONAL_RAYS: [Bitboard; Square::NUM] = combine_rays([4, 5, 6, 7]);

pub(super) const fn build_pin_rays() -> [[Bitboard; Square::NUM]; Square::NUM] {
    let mut table = [[Bitboard::EMPTY; Square::NUM]; Square::NUM];
    let mut king = 0usize;
    while king < Square::NUM {
        let mut pinned = 0usize;
        while pinned < Square::NUM {
            let mut direction = 0usize;
            while direction < RAY_ATTACKS.len() {
                let ray = RAY_ATTACKS[direction][king];
                if ray.contains(Square::from_index(pinned as u8)) {
                    table[king][pinned] = ray;
                    break;
                }
                direction += 1;
            }
            pinned += 1;
        }
        king += 1;
    }
    table
}

pub(super) static PIN_RAYS: [[Bitboard; Square::NUM]; Square::NUM] = build_pin_rays();

pub(super) const fn build_file_attacks() -> [[u16; 512]; 9] {
    let mut table = [[0u16; 512]; 9];
    let mut origin = 0usize;
    while origin < 9 {
        let mut occupied = 0usize;
        while occupied < 512 {
            let mut attacks = 0u16;
            let mut rank = origin as i32 - 1;
            while rank >= 0 {
                let bit = 1u16 << rank;
                attacks |= bit;
                if occupied & bit as usize != 0 {
                    break;
                }
                rank -= 1;
            }
            rank = origin as i32 + 1;
            while rank < 9 {
                let bit = 1u16 << rank;
                attacks |= bit;
                if occupied & bit as usize != 0 {
                    break;
                }
                rank += 1;
            }
            table[origin][occupied] = attacks;
            occupied += 1;
        }
        origin += 1;
    }
    table
}

pub(super) static FILE_ATTACKS: [[u16; 512]; 9] = build_file_attacks();

#[inline]
pub(super) const fn direction_index(direction: Direction) -> usize {
    match direction {
        Direction::N => 0,
        Direction::S => 1,
        Direction::E => 2,
        Direction::W => 3,
        Direction::NE => 4,
        Direction::NW => 5,
        Direction::SE => 6,
        Direction::SW => 7,
        Direction::KnightN1 | Direction::KnightN2 | Direction::KnightS1 | Direction::KnightS2 => {
            unreachable!()
        }
    }
}

#[inline(always)]
pub(super) fn sliding_attacks_index(
    from: Square,
    occupied: Bitboard,
    direction_index: usize,
) -> Bitboard {
    let ray = RAY_ATTACKS[direction_index][from.index() as usize];
    if matches!(direction_index, 0 | 1) {
        let file_start = (from.index() as usize / 9) * 9;
        let rank = from.index() as usize % 9;
        let file_occupied = ((occupied.0 >> file_start) & 0x1ff) as usize;
        return Bitboard((FILE_ATTACKS[rank][file_occupied] as u128) << file_start) & ray;
    }
    let blockers = ray & occupied;
    if matches!(direction_index, 1 | 3 | 5 | 7) {
        // The least-significant blocker formula also handles an empty ray:
        // `0 ^ 0.wrapping_sub(1)` is all ones, so no empty check is needed.
        Bitboard(ray.0 & (blockers.0 ^ blockers.0.wrapping_sub(1)))
    } else {
        if blockers.is_empty() {
            return ray;
        }
        let blocker_index = 127 - blockers.0.leading_zeros();
        Bitboard(ray.0 & !((1u128 << blocker_index) - 1))
    }
}

#[inline(always)]
pub(super) fn sliding_attacks_const<const DIRECTION: usize>(
    from: Square,
    occupied: Bitboard,
) -> Bitboard {
    let ray = RAY_ATTACKS[DIRECTION][from.index() as usize];
    if DIRECTION == 0 || DIRECTION == 1 {
        let file_start = (from.index() as usize / 9) * 9;
        let rank = from.index() as usize % 9;
        let file_occupied = ((occupied.0 >> file_start) & 0x1ff) as usize;
        return Bitboard((FILE_ATTACKS[rank][file_occupied] as u128) << file_start) & ray;
    }
    let blockers = ray & occupied;
    if DIRECTION == 1 || DIRECTION == 3 || DIRECTION == 5 || DIRECTION == 7 {
        // The least-significant blocker formula returns the complete ray when
        // `blockers` is empty, avoiding a branch in the common clear-ray case.
        Bitboard(ray.0 & (blockers.0 ^ blockers.0.wrapping_sub(1)))
    } else {
        if blockers.is_empty() {
            return ray;
        }
        let blocker_index = 127 - blockers.0.leading_zeros();
        Bitboard(ray.0 & !((1u128 << blocker_index) - 1))
    }
}

#[inline(always)]
pub(super) fn sliding_attacks(from: Square, occupied: Bitboard, direction: Direction) -> Bitboard {
    sliding_attacks_index(from, occupied, direction_index(direction))
}

#[inline]
pub(super) fn first_blocker_on_ray_index(
    from: Square,
    occupied: Bitboard,
    direction_index: usize,
) -> Option<Square> {
    let blockers = RAY_ATTACKS[direction_index][from.index() as usize] & occupied;
    first_blocker_on_ray(blockers, direction_index)
}

#[inline]
pub(super) fn first_blocker_on_ray(blockers: Bitboard, direction_index: usize) -> Option<Square> {
    if blockers.is_empty() {
        return None;
    }
    let index = if matches!(direction_index, 1 | 3 | 5 | 7) {
        blockers.0.trailing_zeros()
    } else {
        127 - blockers.0.leading_zeros()
    };
    Some(Square::from_index(index as u8))
}
