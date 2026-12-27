//! Per-move time budgets shared by the USI engine and the CSA client.
//!
//! Two policies exist:
//!
//! * [`clock_limits`] is the USI engine's policy: a hard limit plus a soft
//!   limit, after which the search stops once the best move is stable.
//! * [`csa_legacy_budget_ms`] and [`csa_fischer_bank_reserve_budget_ms`] are
//!   the CSA client's historical policies: one hard limit and no soft limit,
//!   so the whole budget is spent on every move.
//!
//! Both live here so that a USI match can play either policy (USI option
//! `TimePolicy`) and the standard SPRT can compare them.

use std::time::Duration;

/// Hard and soft limits for a move under the USI policy.
///
/// `our_time_ms` is the main time left before this move, `increment_ms` the
/// Fischer increment credited for this move, and `byoyomi_ms` the byoyomi
/// period. The search budget stays within the clock balance after overhead.
/// Byoyomi panic mode uses one hard limit, since unused byoyomi expires.
/// A clock with no usable balance also has no soft limit.
pub fn clock_limits(
    our_time_ms: u64,
    increment_ms: u64,
    byoyomi_ms: u64,
    moves_to_go: Option<u64>,
    overhead_ms: u64,
    increment_use_percent: u64,
) -> (Duration, Option<Duration>) {
    let effective_time = our_time_ms.saturating_add(increment_ms);
    let moves_left = moves_to_go.unwrap_or(30).max(1);
    let from_main = if increment_use_percent > 0 {
        (our_time_ms / moves_left)
            .saturating_add(increment_ms.saturating_mul(increment_use_percent) / 100)
    } else {
        effective_time / moves_left
    };
    let from_byo = byoyomi_ms.saturating_mul(13) / 20;
    let panic = our_time_ms < 5_000 && byoyomi_ms > 0;
    // Main time left ahead of a byoyomi period that would be lost if unused.
    let main_then_byo = byoyomi_ms > 0 && !panic && our_time_ms > 0;
    let base = if panic {
        byoyomi_ms
    } else if main_then_byo {
        from_main.saturating_add(byoyomi_ms)
    } else {
        from_main.max(from_byo)
    };
    let base = base.saturating_sub(overhead_ms).max(50);
    let byo_safe = byoyomi_ms.saturating_sub(overhead_ms).max(50);
    let hard_ms = if main_then_byo {
        let available = our_time_ms.saturating_add(byoyomi_ms);
        (base.saturating_mul(3) / 2).min(available.saturating_sub(overhead_ms))
    } else if byoyomi_ms > 0 {
        (base.saturating_mul(3) / 2).min(byo_safe)
    } else {
        base.saturating_mul(3) / 2
    }
    .max(50);
    let available_ms = if byoyomi_ms > 0 {
        our_time_ms.saturating_add(byoyomi_ms)
    } else {
        effective_time
    };
    // The normal allocation has a useful floor. An exhausted clock has
    // priority over that floor, including with IncrementUsePercent=0.
    let hard_ms = hard_ms.min(available_ms.saturating_sub(overhead_ms));
    let soft_ms = base.saturating_mul(4) / 5;
    let soft_ms = if main_then_byo {
        // Stopping inside the period would save nothing.
        soft_ms.max(byo_safe)
    } else {
        soft_ms
    };
    (
        Duration::from_millis(hard_ms),
        (!panic && hard_ms > 0).then(|| Duration::from_millis(soft_ms.min(hard_ms))),
    )
}

/// The CSA client's historical budget: about 1/30 of the main time on top of
/// 80% of the period (byoyomi or increment), spent in full on every move.
pub fn csa_legacy_budget_ms(main_ms: u64, period_ms: u64, is_fischer: bool) -> u64 {
    // Keep the established 30-move allocation, but never hand search more
    // than this turn's Fischer balance after reserving transport time.
    let floor_ms = if period_ms > 0 {
        period_ms.saturating_mul(4) / 5
    } else {
        500
    };
    let allot_ms = if main_ms > 1_000 {
        let share = main_ms / 30;
        let cap = period_ms.saturating_mul(3).max(floor_ms);
        share.min(cap)
    } else {
        0
    };
    let requested_ms = floor_ms.saturating_add(allot_ms).max(100);
    if is_fischer {
        let available_ms = main_ms.saturating_add(period_ms);
        let reserve_ms = (available_ms / 5).min(200);
        requested_ms.min(available_ms.saturating_sub(reserve_ms))
    } else {
        requested_ms
    }
}

/// Opt-in Fischer development policy. Spread only the bank above one minute
/// over twenty future moves. Search spends at most the increment less a
/// transport reserve, plus that bank surplus. A full-budget game approaches
/// the bank reserve even when transport consumes its allowance every turn.
pub fn csa_fischer_bank_reserve_budget_ms(main_ms: u64, increment_ms: u64) -> u64 {
    if increment_ms == 0 {
        return csa_legacy_budget_ms(main_ms, increment_ms, true);
    }
    let surplus_ms = main_ms.saturating_sub(60_000);
    let available_ms = main_ms.saturating_add(increment_ms);
    let transport_reserve_ms = (increment_ms / 5).max(200).min(available_ms);
    let requested_ms = increment_ms
        .saturating_sub(transport_reserve_ms)
        .saturating_add(surplus_ms / 20);
    requested_ms.min(available_ms.saturating_sub(transport_reserve_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usi_policy_keeps_soft_below_hard_and_within_fischer_balance() {
        let (hard, soft) = clock_limits(900_000, 5_000, 0, None, 200, 75);
        let soft = soft.expect("ample main time has a soft limit");
        assert!(soft < hard);
        // base = 900000/30 + 5000*75/100 - 200 = 33550
        assert_eq!(hard, Duration::from_millis(50_325));
        assert_eq!(soft, Duration::from_millis(26_840));

        let (hard, _) = clock_limits(100, 5_000, 0, None, 200, 75);
        assert!(hard <= Duration::from_millis(4_900));
    }

    #[test]
    fn main_time_is_spent_on_top_of_the_byoyomi() {
        let ms = |(hard, soft): (Duration, Option<Duration>)| {
            (hard.as_millis(), soft.unwrap().as_millis())
        };
        // 600 s / 30 moves on top of a 10 s period.
        assert_eq!(
            ms(clock_limits(600_000, 0, 10_000, None, 200, 75)),
            (44_700, 23_840)
        );
        // Little main time left: the hard limit stops at main time plus byoyomi.
        assert_eq!(
            ms(clock_limits(6_000, 0, 10_000, None, 200, 75)),
            (15_000, 9_800)
        );
        // The soft limit is never inside the period.
        assert_eq!(
            ms(clock_limits(5_000, 0, 1_000, None, 200, 75)),
            (1_449, 800)
        );
        // Byoyomi alone, and a clock without byoyomi, are unchanged.
        assert_eq!(
            clock_limits(0, 0, 10_000, None, 200, 75),
            (Duration::from_millis(9_800), None)
        );
        assert_eq!(
            ms(clock_limits(900_000, 0, 0, None, 200, 75)),
            (44_700, 23_840)
        );
    }

    #[test]
    fn clock_limits_reserve_overhead_even_below_the_normal_floor() {
        for percent in [0, 75, 100] {
            let (hard, soft) = clock_limits(10, 0, 0, None, 2, percent);
            assert_eq!(hard, Duration::from_millis(8));
            assert_eq!(soft, Some(hard));

            let (hard, soft) = clock_limits(3, 30, 0, None, 10, percent);
            assert_eq!(hard, Duration::from_millis(23));
            assert_eq!(soft, Some(hard));

            assert_eq!(
                clock_limits(0, 0, 27, None, 20, percent),
                (Duration::from_millis(7), None)
            );
            assert_eq!(
                clock_limits(0, 10, 0, None, 25, percent),
                (Duration::ZERO, None)
            );
        }
    }

    #[test]
    fn legacy_policy_matches_the_historical_csa_budget() {
        assert_eq!(csa_legacy_budget_ms(900_000, 5_000, true), 19_000);
        assert_eq!(csa_legacy_budget_ms(500, 1_000, true), 800);
        assert_eq!(csa_legacy_budget_ms(0, 100, true), 80);
        assert_eq!(csa_legacy_budget_ms(0, 0, true), 0);
        assert_eq!(csa_legacy_budget_ms(300_000, 10_000, true), 18_000);
    }
}
