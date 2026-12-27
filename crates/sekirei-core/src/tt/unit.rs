use super::*;
use std::sync::{Arc, Barrier};
use std::thread;

// Regression test for a bug where `Tt::new` computed capacity as
// `(bytes/16).next_power_of_two() >> 1`. When bytes/16 was already an
// exact power of two (as it is for a round size_mb like 64), that
// formula silently halved the requested capacity. 64 MiB / 16 bytes
// == 4,194,304 == 1<<22 exactly, which is the case that used to trigger it.
#[test]
fn new_does_not_halve_power_of_two_capacity() {
    let tt = Tt::new(64);
    assert_eq!(tt.len(), 1 << 22);
}

fn entry(depth: u8, bound: Bound, mv: Option<Move>) -> TtEntry {
    TtEntry {
        score: 0,
        depth,
        bound,
        mv,
    }
}

#[test]
fn pv_flag_round_trips_without_touching_the_score() {
    for layout in [0, 3] {
        let tt = Tt::new_with_layout(1, None, layout);
        for (i, score) in [-899_990, -1, 0, 1, 899_990].into_iter().enumerate() {
            let h = 0x1234_5678 + ((i as u64) << 30);
            let e = TtEntry {
                score,
                ..entry(5, Bound::Lower, None)
            };
            tt.store_pv(h, e, true);
            let (got, pv) = tt.probe_pv(h).expect("stored");
            assert_eq!((got.score, got.depth, pv), (score, 5, true));
            // A plain store of the same position clears the flag.
            tt.store(h, TtEntry { depth: 6, ..e });
            let (got, pv) = tt.probe_pv(h).expect("stored");
            assert_eq!((got.score, got.depth, pv), (score, 6, false));
        }
    }
}

#[test]
fn every_depth_preserves_score_bound_move_and_pv() {
    let moves = [
        None,
        Some(Move {
            from: Some(Square::from_index(10)),
            to: Square::from_index(11),
            piece_kind: PieceKind::Fu,
            promote: true,
        }),
        Some(Move {
            from: None,
            to: Square::from_index(80),
            piece_kind: PieceKind::Gin,
            promote: false,
        }),
    ];
    for layout in 0..=3 {
        let tt = Tt::new_with_layout(1, None, layout);
        tt.new_search();
        let mut hash = 0x1234_0000;
        for depth in 0..=u8::MAX {
            for score in [-(1 << 30), -899_990, -10, -1, 0, 2, 899_990, (1 << 30) - 1] {
                for bound in [Bound::Exact, Bound::Lower, Bound::Upper] {
                    for mv in moves {
                        for pv in [false, true] {
                            hash += 1;
                            tt.store_pv(
                                hash,
                                TtEntry {
                                    score,
                                    depth,
                                    bound,
                                    mv,
                                },
                                pv,
                            );
                            let (got, got_pv) = tt.probe_pv(hash).expect("stored");
                            assert_eq!(
                                (got.score, got.depth, got.bound, got.mv, got_pv),
                                (score, depth.min(127), bound, mv, pv),
                                "layout={layout}, input_depth={depth}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn saturated_depth_still_rejects_shallow_replacement() {
    for layout in 0..=3 {
        let stats = Arc::new(TtWriteStats::default());
        let tt = Tt::new_with_layout(1, Some(stats.clone()), layout);
        let hash = 0x1234_5678;
        tt.store_pv(
            hash,
            TtEntry {
                score: -10,
                ..entry(128, Bound::Lower, None)
            },
            true,
        );
        tt.store(
            hash,
            TtEntry {
                score: 2,
                ..entry(100, Bound::Upper, None)
            },
        );
        let (got, pv) = tt.probe_pv(hash).expect("deep entry retained");
        assert_eq!(
            (got.score, got.depth, got.bound, pv),
            (-10, 127, Bound::Lower, true)
        );
        assert_eq!(stats.snapshot().shallower_rejections, 1);
        tt.store(
            hash,
            TtEntry {
                score: 4,
                ..entry(255, Bound::Upper, None)
            },
        );
        let (got, pv) = tt
            .probe_pv(hash)
            .expect("equal representable depth replaces");
        assert_eq!(
            (got.score, got.depth, got.bound, pv),
            (4, 127, Bound::Upper, false)
        );
        if layout == 0 {
            assert_eq!(stats.snapshot().equal_depth_overwrites, 1);
        }
    }
}

#[test]
fn bucket_victim_selection_retains_saturated_deep_entry() {
    for layout in [1, 3] {
        let tt = Tt::new_with_layout(1, None, layout);
        let hashes: Vec<_> = (0..5u64).map(|i| 0x80 + (i << 24)).collect();
        tt.store(hashes[0], entry(128, Bound::Lower, None));
        for (i, &hash) in hashes[1..4].iter().enumerate() {
            tt.store(hash, entry(90 + i as u8, Bound::Lower, None));
        }
        tt.store(hashes[4], entry(94, Bound::Lower, None));
        assert_eq!(tt.probe(hashes[0]).expect("deep entry retained").depth, 127);
        assert!(tt.probe(hashes[1]).is_none());
        assert_eq!(tt.probe(hashes[4]).expect("new entry stored").depth, 94);
    }
}

#[test]
fn bucket_layout_keeps_four_positions_of_one_bucket() {
    let tt = Tt::new_with_layout(1, None, 3);
    let hashes: Vec<u64> = (0..4).map(|i| 0x40 + (i << 24)).collect();
    for (i, &h) in hashes.iter().enumerate() {
        tt.store(h, entry(i as u8 + 1, Bound::Exact, None));
    }
    for (i, &h) in hashes.iter().enumerate() {
        assert_eq!(tt.probe(h).map(|e| e.depth), Some(i as u8 + 1));
    }
    // A fifth position replaces the shallowest entry of the bucket.
    let fifth = 0x40 + (4 << 24);
    tt.store(fifth, entry(9, Bound::Exact, None));
    assert!(tt.probe(hashes[0]).is_none());
    assert_eq!(tt.probe(fifth).map(|e| e.depth), Some(9));
    for &h in &hashes[1..] {
        assert!(tt.probe(h).is_some());
    }
}

#[test]
fn replacement_layouts_cover_direct_generation_and_bucket_collisions() {
    let stats = Arc::new(TtWriteStats::default());
    let direct = Tt::new_with_layout(1, Some(stats.clone()), 2);
    let hash = 0x1234_5678;
    direct.store(hash, entry(8, Bound::Lower, None));
    direct.store(hash, entry(1, Bound::Upper, None));
    assert_eq!(direct.probe(hash).unwrap().depth, 8);
    direct.store(hash, entry(1, Bound::Exact, None));
    assert_eq!(direct.probe(hash).unwrap().depth, 1);
    direct.store(hash + direct.len() as u64, entry(3, Bound::Lower, None));
    assert_eq!(direct.probe(hash + direct.len() as u64).unwrap().depth, 3);
    assert!(!direct.is_empty());
    assert_eq!((floor_pow2(0), floor_pow2(3)), (1, 2));
    assert!(stats.snapshot().shallower_rejections > 0);

    let bucket_stats = Arc::new(TtWriteStats::default());
    let bucket = Tt::new_with_layout(1, Some(bucket_stats.clone()), 3);
    for index in 0..5u64 {
        bucket.store(0x80 + (index << 24), entry(2, Bound::Exact, None));
    }
    assert!(bucket_stats.snapshot().collision_overwrites > 0);
}

#[test]
fn bucket_layout_replaces_an_entry_of_an_older_search_first() {
    let tt = Tt::new_with_layout(1, None, 3);
    let hashes: Vec<u64> = (0..5).map(|i| 0x80 + (i << 24)).collect();
    tt.store(hashes[0], entry(20, Bound::Exact, None));
    tt.new_search();
    tt.new_search();
    tt.new_search();
    tt.new_search();
    for &h in &hashes[1..4] {
        tt.store(h, entry(2, Bound::Exact, None));
    }
    // Depth 20 aged by four searches ranks below depth 2 from this one.
    tt.store(hashes[4], entry(2, Bound::Exact, None));
    assert!(tt.probe(hashes[0]).is_none());
}

#[test]
fn bucket_layout_keeps_a_much_deeper_bound_of_the_same_position() {
    let tt = Tt::new_with_layout(1, None, 3);
    let h = 0x1234_5678;
    tt.store(h, entry(8, Bound::Lower, None));
    tt.store(h, entry(1, Bound::Upper, None));
    assert_eq!(tt.probe(h).map(|e| e.depth), Some(8));
    // A store at most TT_KEEP_DEPTH plies shallower replaces it.
    let keep = crate::search::params::TT_KEEP_DEPTH() as u8;
    tt.store(h, entry(8 - keep, Bound::Upper, None));
    assert_eq!(tt.probe(h).map(|e| e.depth), Some(8 - keep));
}

#[test]
fn bucket_layout_keeps_the_stored_move_when_a_new_entry_has_none() {
    use crate::square::Square;
    let tt = Tt::new_with_layout(1, None, 3);
    let h = 0x9999;
    let m = Move {
        from: Some(Square::from_index(10)),
        to: Square::from_index(11),
        piece_kind: PieceKind::Fu,
        promote: false,
    };
    tt.store(h, entry(3, Bound::Lower, Some(m)));
    tt.store(h, entry(4, Bound::Upper, None));
    let e = tt.probe(h).expect("entry");
    assert_eq!((e.depth, e.mv), (4, Some(m)));
}

#[test]
fn clear_removes_previously_stored_entries() {
    let tt = Tt::new(1);
    let hash = 0xdead_beef_cafe_0001;
    tt.store(
        hash,
        TtEntry {
            score: 123,
            depth: 5,
            bound: Bound::Exact,
            mv: None,
        },
    );
    assert!(tt.probe(hash).is_some());
    tt.clear();
    assert!(tt.probe(hash).is_none());
}

#[test]
fn clear_does_not_let_a_stale_deep_entry_block_a_fresh_shallow_store() {
    // Depth-preferred store() normally refuses to overwrite a deeper
    // entry with a shallower one -- clear() must reset that history too,
    // or a stale deep entry from a previous game would keep blocking
    // fresh writes to the same slot in the next game.
    let tt = Tt::new(1);
    let hash = 0x1234_5678_9abc_def0;
    tt.store(
        hash,
        TtEntry {
            score: 1,
            depth: 20,
            bound: Bound::Exact,
            mv: None,
        },
    );
    tt.clear();
    tt.store(
        hash,
        TtEntry {
            score: 2,
            depth: 1,
            bound: Bound::Exact,
            mv: None,
        },
    );
    assert_eq!(tt.probe(hash).unwrap().depth, 1);
}

#[test]
fn evaluator_domains_use_distinct_internal_keys() {
    let material = Tt::new_for_evaluation(1, false);
    let nnue = Tt::new_for_evaluation(1, true);
    let hash = 0x1234_5678_9abc_def0;
    assert_ne!(material.key_hash(hash), nnue.key_hash(hash));

    material.store(
        hash,
        TtEntry {
            score: 100,
            depth: 4,
            bound: Bound::Exact,
            mv: None,
        },
    );
    nnue.store(
        hash,
        TtEntry {
            score: -100,
            depth: 4,
            bound: Bound::Exact,
            mv: None,
        },
    );
    assert_eq!(material.probe(hash).unwrap().score, 100);
    assert_eq!(nnue.probe(hash).unwrap().score, -100);
}

#[test]
fn depth_preferred_store_keeps_deeper_entry_and_accepts_deeper_replacement() {
    let tt = Tt::new(1);
    let hash = 0x0bad_f00d_dead_beef;

    tt.store(
        hash,
        TtEntry {
            score: 10,
            depth: 8,
            bound: Bound::Exact,
            mv: None,
        },
    );
    tt.store(
        hash,
        TtEntry {
            score: 99,
            depth: 3,
            bound: Bound::Lower,
            mv: None,
        },
    );
    let retained = tt.probe(hash).unwrap();
    assert_eq!(retained.depth, 8);
    assert_eq!(retained.score, 10);
    assert_eq!(retained.bound, Bound::Exact);

    tt.store(
        hash,
        TtEntry {
            score: 20,
            depth: 12,
            bound: Bound::Upper,
            mv: None,
        },
    );
    let replaced = tt.probe(hash).unwrap();
    assert_eq!(replaced.depth, 12);
    assert_eq!(replaced.score, 20);
    assert_eq!(replaced.bound, Bound::Upper);
}

#[test]
fn tracked_store_reports_only_committed_entries() {
    let tt = Tt::new_with_layout(1, None, 0);
    let hash = 0x55aa_1234;
    assert!(tt.store_pv_with_result(
        hash,
        TtEntry {
            score: 10,
            depth: 8,
            bound: Bound::Exact,
            mv: None,
        },
        false,
    ));
    assert!(!tt.store_pv_with_result(
        hash,
        TtEntry {
            score: 20,
            depth: 2,
            bound: Bound::Lower,
            mv: None,
        },
        false,
    ));
    assert!(tt.store_pv_with_result(
        hash,
        TtEntry {
            score: 30,
            depth: 9,
            bound: Bound::Upper,
            mv: None,
        },
        true,
    ));
    assert_eq!(
        tt.probe_pv(hash).map(|(entry, pv)| (entry.score, pv)),
        Some((30, true))
    );
}

#[test]
fn concurrent_colliding_writes_are_misses_or_complete_matching_entries() {
    // Deliberately map four unrelated hashes to the same slot.  A probe
    // may miss while another writer is publishing, but must never decode
    // another hash's data as a valid entry for the requested hash.
    let tt = Tt::new(1);
    let stride = tt.len() as u64;
    let barrier = Arc::new(Barrier::new(4));
    let workers = (0..4u64)
        .map(|worker| {
            let table = tt.clone();
            let start = barrier.clone();
            thread::spawn(move || {
                let hash = 0x1000_0000_0000_0001u64 + worker * stride;
                start.wait();
                for round in 0..2_000u64 {
                    let score = (worker as i32) * 1_000_000 + round as i32;
                    table.store(
                        hash,
                        TtEntry {
                            score,
                            depth: (round % 32 + 1) as u8,
                            bound: Bound::Exact,
                            mv: None,
                        },
                    );
                    if let Some(entry) = table.probe(hash) {
                        assert!(
                            entry.score >= (worker as i32) * 1_000_000
                                && entry.score < (worker as i32 + 1) * 1_000_000,
                            "torn or foreign entry observed for hash {hash:#x}: {entry:?}"
                        );
                        assert!((1..=32).contains(&entry.depth));
                        assert_eq!(entry.bound, Bound::Exact);
                    }
                }
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().expect("concurrent TT worker must not panic");
    }
}

#[test]
#[ignore = "bounded concurrency stress; run explicitly before a parallel-search release"]
fn concurrent_colliding_writes_stay_well_formed_under_stress() {
    // Keep the contention topology identical to the small regression, but
    // repeat it often enough to exercise publication interleavings that a
    // single scheduler run is unlikely to cover.  This is intentionally
    // not a proof that every interleaving is safe: the small test above is
    // the deterministic invariant, while this is a release-gate soak.
    const ROUNDS: u64 = 100_000;
    let tt = Tt::new(1);
    let stride = tt.len() as u64;
    let barrier = Arc::new(Barrier::new(4));
    let workers = (0..4u64)
        .map(|worker| {
            let table = tt.clone();
            let start = barrier.clone();
            thread::spawn(move || {
                let hash = 0x2000_0000_0000_0001u64 + worker * stride;
                start.wait();
                for round in 0..ROUNDS {
                    let score = (worker as i32) * 1_000_000 + round as i32;
                    table.store(
                        hash,
                        TtEntry {
                            score,
                            depth: (round % 32 + 1) as u8,
                            bound: Bound::Exact,
                            mv: None,
                        },
                    );
                    if let Some(entry) = table.probe(hash) {
                        assert!(
                            entry.score >= (worker as i32) * 1_000_000
                                && entry.score < (worker as i32 + 1) * 1_000_000,
                            "torn or foreign entry observed for hash {hash:#x}: {entry:?}"
                        );
                        assert!((1..=32).contains(&entry.depth));
                        assert_eq!(entry.bound, Bound::Exact);
                    }
                }
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker
            .join()
            .expect("concurrent TT stress worker must not panic");
    }
}

#[test]
fn keep_depth_and_bucket_defaults_remain_the_existing_contract() {
    use crate::search::params as p;
    let keep = p::ALL
        .iter()
        .find(|spec| spec.name == "TT_KEEP_DEPTH")
        .unwrap();
    let bucket = p::ALL.iter().find(|spec| spec.name == "TT_BUCKET").unwrap();
    assert_eq!((keep.default, keep.min, keep.max), (2, 0, 8));
    assert_eq!((bucket.default, bucket.min, bucket.max), (3, 0, 3));
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-global parameters and cfg(test) TT replacement observations"]
fn tuned_keep_depth_one_exercises_same_generation_gap_and_searches() {
    use crate::board::Board;
    use crate::lazy_smp::LazySmpSearcher;
    use crate::movegen::generate_legal_moves;
    use crate::search::{SearchConfig, params as p};
    use tt_keep_depth_test_observer::Snapshot;

    struct RestoreParams(Vec<(&'static str, i32)>);
    impl Drop for RestoreParams {
        fn drop(&mut self) {
            for &(name, value) in &self.0 {
                assert!(p::set(name, value));
            }
        }
    }
    struct RestoreObserver {
        active: bool,
        counters: Snapshot,
    }
    impl Drop for RestoreObserver {
        fn drop(&mut self) {
            tt_keep_depth_test_observer::ACTIVE.store(false, Ordering::Relaxed);
            tt_keep_depth_test_observer::restore(self.counters);
            tt_keep_depth_test_observer::ACTIVE.store(self.active, Ordering::Relaxed);
        }
    }
    fn check_counts(sample: Snapshot, keep: i32) {
        assert_eq!(sample.attempts, sample.replaced + sample.rejected);
        assert_eq!(sample.attempts, sample.lower + sample.upper);
        assert_eq!(sample.lower, sample.lower_replaced + sample.lower_rejected);
        assert_eq!(sample.upper, sample.upper_replaced + sample.upper_rejected);
        assert_eq!(
            sample.replaced,
            sample.lower_replaced + sample.upper_replaced
        );
        assert_eq!(
            sample.rejected,
            sample.lower_rejected + sample.upper_rejected
        );
        if keep == 2 {
            assert_eq!(sample.replaced, sample.attempts);
            assert_eq!(sample.rejected, 0);
        } else {
            assert_eq!(keep, 1);
            assert_eq!(sample.rejected, sample.attempts);
            assert_eq!(sample.replaced, 0);
        }
    }
    fn log_counts(sample: Snapshot) -> String {
        format!(
            "attempts={} replaced={} rejected={} lower={} upper={} lower_replaced={} lower_rejected={} upper_replaced={} upper_rejected={}",
            sample.attempts,
            sample.replaced,
            sample.rejected,
            sample.lower,
            sample.upper,
            sample.lower_replaced,
            sample.lower_rejected,
            sample.upper_replaced,
            sample.upper_rejected
        )
    }
    fn add_counts(total: &mut Snapshot, sample: Snapshot) {
        total.attempts += sample.attempts;
        total.replaced += sample.replaced;
        total.rejected += sample.rejected;
        total.lower += sample.lower;
        total.upper += sample.upper;
        total.lower_replaced += sample.lower_replaced;
        total.lower_rejected += sample.lower_rejected;
        total.upper_replaced += sample.upper_replaced;
        total.upper_rejected += sample.upper_rejected;
    }
    assert!(
        !crate::halfkp::is_active() && !crate::nnue::weights_active(),
        "material-only isolated process required"
    );
    let settings = [
        ("TT_KEEP_DEPTH", p::TT_KEEP_DEPTH(), 2),
        ("TT_BUCKET", p::TT_BUCKET(), 3),
        ("SEARCH_V2", p::SEARCH_V2(), 1),
        ("V2_FH_BLEND", p::V2_FH_BLEND(), 0),
        ("ASP_VOLATILITY", p::ASP_VOLATILITY(), 0),
        ("COOP_PERSISTENT", p::COOP_PERSISTENT(), 0),
        ("COOP_MULTI", p::COOP_MULTI(), 0),
        ("COOP_PRESTART", p::COOP_PRESTART(), 0),
        ("COOP_PRESTART_CAP", p::COOP_PRESTART_CAP(), 0),
        ("COOP_PRESTART_DIAG", p::COOP_PRESTART_DIAG(), 0),
        ("COOP_DRAIN", p::COOP_DRAIN(), 0),
        ("COOP_LATENCY", p::COOP_LATENCY(), 0),
        ("COOP_PRIORITY", p::COOP_PRIORITY(), 0),
        ("COOP_HELPER_LMR", p::COOP_HELPER_LMR(), 0),
        ("ROOT_ORDER", p::ROOT_ORDER(), 0),
        ("ROOT_LMR", p::ROOT_LMR(), 0),
        ("V2_SORT", p::V2_SORT(), 0),
        ("V2_HINDSIGHT", p::V2_HINDSIGHT(), 0),
        ("V2_SHAPE", p::V2_SHAPE(), 0),
        ("V2_PVQ", p::V2_PVQ(), 0),
        ("V2_NMP_PRIOR", p::V2_NMP_PRIOR(), 0),
        ("V2_QUIET_LMP_SKIP", p::V2_QUIET_LMP_SKIP(), 0),
        ("V2_EAGER_LOSING_SORT", p::V2_EAGER_LOSING_SORT(), 0),
        ("V2_QUIET_TT_STAGE", p::V2_QUIET_TT_STAGE(), 0),
        ("V2_SEE_BOUND_CACHE", p::V2_SEE_BOUND_CACHE(), 0),
        ("V2_CONT_ROWS", p::V2_CONT_ROWS(), 0),
        ("V2_CONT_SPLIT", p::V2_CONT_SPLIT(), 0),
        ("V2_LAZY_QUIET_HKP", p::V2_LAZY_QUIET_HKP(), 0),
        ("V2_DIAG", p::V2_DIAG(), 0),
    ];
    let _restore_params =
        RestoreParams(settings.iter().map(|&(name, old, _)| (name, old)).collect());
    for &(name, _, value) in &settings {
        assert!(p::set(name, value));
    }
    let previous_counters = tt_keep_depth_test_observer::snapshot();
    let previous_active = tt_keep_depth_test_observer::ACTIVE.swap(true, Ordering::Relaxed);
    let _restore_observer = RestoreObserver {
        active: previous_active,
        counters: previous_counters,
    };
    assert!(!previous_active, "one isolated observer owner required");

    let old_move = Move::normal(
        Square::from_index(10),
        Square::from_index(11),
        PieceKind::Fu,
        false,
    );
    let mut boundary_cases = std::collections::HashSet::new();
    for keep in [1, 2] {
        assert!(p::set("TT_KEEP_DEPTH", keep));
        for gap in [1u8, 2, 3] {
            for bound in [Bound::Exact, Bound::Lower, Bound::Upper] {
                for new_generation in [false, true] {
                    assert!(boundary_cases.insert((keep, gap, bound as u8, new_generation)));
                    let table = Tt::new(1);
                    let hash = 0x1234_5678;
                    let old = TtEntry {
                        score: 111,
                        depth: 8,
                        bound: Bound::Lower,
                        mv: Some(old_move),
                    };
                    let incoming = TtEntry {
                        score: -222,
                        depth: 8 - gap,
                        bound,
                        mv: None,
                    };
                    table.store(hash, old);
                    let before = table.probe(hash).unwrap();
                    assert_eq!(
                        (before.score, before.depth, before.bound, before.mv),
                        (old.score, old.depth, old.bound, old.mv)
                    );
                    if new_generation {
                        table.new_search();
                    }
                    tt_keep_depth_test_observer::reset();
                    table.store(hash, incoming);
                    let got = table.probe(hash).unwrap();
                    let replaced = bound == Bound::Exact || gap <= keep as u8 || new_generation;
                    let expected = if replaced { incoming } else { old };
                    assert_eq!(
                        (got.score, got.depth, got.bound),
                        (expected.score, expected.depth, expected.bound)
                    );
                    assert_eq!(
                        got.mv,
                        Some(old_move),
                        "replacement without a move retains the previous move"
                    );
                    let sample = tt_keep_depth_test_observer::snapshot();
                    check_counts(sample, keep);
                    let eligible = gap == 2 && bound != Bound::Exact && !new_generation;
                    assert_eq!(sample.attempts, u64::from(eligible));
                    assert_eq!(sample.lower, u64::from(eligible && bound == Bound::Lower));
                    assert_eq!(sample.upper, u64::from(eligible && bound == Bound::Upper));
                    eprintln!(
                        "TT_KEEP_TEST boundary keep={keep} gap={gap} bound={bound:?} generation={} bucket=3 store_replaced={} score={} depth={} bound_after={:?} move_preserved=1 {}",
                        if new_generation { "new" } else { "same" },
                        u8::from(replaced),
                        got.score,
                        got.depth,
                        got.bound,
                        log_counts(sample)
                    );
                }
            }
        }
    }
    assert_eq!(boundary_cases.len(), 36);

    let corpus: Vec<_> = include_str!("../search/fixtures/fh_blend_diagnostic.sfen")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    assert_eq!(corpus.len(), 20, "retain the complete development corpus");
    let config = SearchConfig {
        max_depth: 6,
        ..SearchConfig::default()
    };
    let mut matrix_cases = std::collections::HashSet::new();
    for workers in [1, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .stack_size(crate::search::RECURSIVE_SEARCH_STACK_BYTES)
            .build()
            .unwrap();
        let mut totals = [Snapshot::default(); 2];
        for (position, sfen) in corpus.iter().enumerate() {
            for (arm, keep) in [2, 1].into_iter().enumerate() {
                assert!(matrix_cases.insert((workers, position, keep)));
                assert!(p::set("TT_KEEP_DEPTH", keep));
                tt_keep_depth_test_observer::reset();
                let mut board = Board::from_sfen(sfen).unwrap();
                let hash = board.hash();
                let accumulator = board.acc.clone();
                let root_moves = generate_legal_moves(&mut board);
                // Direct Lazy SMP is the SpecTopN=0 path; flags15 preserve
                // the existing independent-search baseline in both arms.
                let searcher =
                    LazySmpSearcher::with_flags_and_hash_mb(Tt::new(64), workers, 15, 64);
                let info = pool.install(|| searcher.search(&board, config));
                let sample = tt_keep_depth_test_observer::snapshot();
                check_counts(sample, keep);
                assert_eq!(info.workers, workers);
                assert_eq!(info.worker_results.len(), workers);
                assert!(info.worker_results[0].depth <= 6);
                assert!(info.result.depth <= 7);
                assert!(root_moves.contains(&info.result.best_move.unwrap()));
                assert_eq!(board.hash(), hash);
                assert_eq!(board.acc, accumulator);
                let mut replay = board.clone();
                for &mv in &info.result.pv {
                    assert!(
                        generate_legal_moves(&mut replay).contains(&mv),
                        "illegal PV: threads={workers} position={position} keep={keep}"
                    );
                    replay.do_move(mv);
                }
                assert!(!info.result.pv.is_empty());
                assert!(
                    info.worker_results
                        .iter()
                        .all(|worker| worker.best_move.is_none_or(|mv| root_moves.contains(&mv)))
                );
                eprintln!(
                    "TT_KEEP_TEST case threads={workers} position={position} keep={keep} requested_depth=6 completed_depth={} nodes={} participants={} hash_mb=64 lazy_flags=15 spec_top_n=0 bucket=3 {}",
                    info.result.depth,
                    info.total_nodes,
                    info.workers,
                    log_counts(sample)
                );
                add_counts(&mut totals[arm], sample);
            }
        }
        for (arm, keep) in [2, 1].into_iter().enumerate() {
            let sample = totals[arm];
            check_counts(sample, keep);
            assert!(
                sample.attempts > 0,
                "actual gap2 same-generation non-Exact domain must be reached at {workers}T keep={keep}"
            );
            eprintln!(
                "TT_KEEP_TEST total threads={workers} keep={keep} cases=20 bucket=3 {}",
                log_counts(sample)
            );
        }
    }
    assert_eq!(
        matrix_cases.len(),
        160,
        "retain all rows including inactive and early-terminal cases"
    );
}

/// `formal/lean` proves properties of this bit layout; this ties its model
/// to the code (regenerate with `scripts/check_lean_proofs.sh --write`).
#[test]
fn packed_words_match_the_lean_model() {
    let mut checked = 0;
    for line in include_str!("../../tests/lean_vectors/tt.txt").lines() {
        let mut fields = line.split_whitespace();
        let mut next = || fields.next().expect("a field");
        let score: i32 = next().parse().unwrap();
        let [depth, bound, to, from, promote, kind] =
            std::array::from_fn(|_| next().parse::<u8>().unwrap());
        let word: u64 = next().parse().unwrap();
        let mv = Move {
            from: (u64::from(from) != FROM_DROP).then(|| Square::from_index(from)),
            to: Square::from_index(to),
            piece_kind: PieceKind::from_u8(kind).unwrap(),
            promote: promote != 0,
        };
        let entry = TtEntry {
            score,
            depth,
            bound: [Bound::Exact, Bound::Lower, Bound::Upper][usize::from(bound)],
            mv: Some(mv),
        };
        assert_eq!(pack(&entry), word, "{line}");
        let read = unpack(word);
        assert_eq!(
            (read.score, read.depth, read.bound),
            (score, depth, entry.bound)
        );
        // A pawn drop on square 0 is written like "no move" (proved in Lean).
        let lost = mv.from.is_none() && to == 0 && kind == 0;
        assert_eq!(read.mv, (!lost).then_some(mv), "{line}");
        checked += 1;
    }
    assert!(checked >= 400);
}

#[test]
fn weaker_same_depth_bounds_leave_only_the_original_publication() {
    for layout in [1, 2, 3] {
        let stats = Arc::new(TtWriteStats::default());
        let tt = Tt::new_with_layout(1, Some(stats.clone()), layout);
        let hash = 42;
        let mv = Move::drop(Square::from_index(7), PieceKind::Fu);
        for (bound, strong, weak) in [(Bound::Lower, -20, -35), (Bound::Upper, -35, -20)] {
            tt.store_pv(
                hash,
                TtEntry {
                    score: strong,
                    depth: 7,
                    bound,
                    mv: Some(mv),
                },
                true,
            );
            let before = stats.snapshot();
            tt.store_pv(
                hash,
                TtEntry {
                    score: weak,
                    depth: 7,
                    bound,
                    mv: Some(mv),
                },
                true,
            );
            assert_eq!(
                stats.snapshot().committed,
                before.committed,
                "layout {layout}"
            );
            let (kept, pv) = tt.probe_pv(hash).unwrap();
            assert_eq!(
                (kept.score, kept.depth, kept.bound, kept.mv, pv),
                (strong, 7, bound, Some(mv), true)
            );
        }
    }
}

#[test]
fn bounds_publish_when_the_metadata_or_proof_changes() {
    let mv = Move::drop(Square::from_index(7), PieceKind::Fu);
    let other_move = Move::drop(Square::from_index(8), PieceKind::Fu);
    let hash = 42;
    let base = TtEntry {
        score: 30,
        depth: 7,
        bound: Bound::Lower,
        mv: Some(mv),
    };
    let replacement = |score| TtEntry { score, ..base };
    for (old, next, pv, new_search) in [
        (base, replacement(40), false, false),
        (
            base,
            TtEntry {
                mv: Some(other_move),
                ..replacement(10)
            },
            false,
            false,
        ),
        (base, replacement(10), true, false),
        (base, replacement(10), false, true),
        (
            base,
            TtEntry {
                depth: 8,
                ..replacement(10)
            },
            false,
            false,
        ),
        (
            base,
            TtEntry {
                bound: Bound::Exact,
                ..replacement(10)
            },
            false,
            false,
        ),
        (
            base,
            TtEntry {
                bound: Bound::Upper,
                ..replacement(10)
            },
            false,
            false,
        ),
        (
            TtEntry { depth: 0, ..base },
            TtEntry {
                depth: 0,
                ..replacement(10)
            },
            false,
            false,
        ),
        (
            replacement(crate::search::MATE_SCORE - 1),
            replacement(10),
            false,
            false,
        ),
    ] {
        let stats = Arc::new(TtWriteStats::default());
        let tt = Tt::new_with_layout(1, Some(stats.clone()), 3);
        tt.store(hash, old);
        if new_search {
            tt.new_search();
        }
        tt.store_pv(hash, next, pv);
        assert_eq!(stats.snapshot().committed, 2, "{old:?} → {next:?}");
        let (stored, stored_pv) = tt.probe_pv(hash).unwrap();
        assert_eq!(
            (
                stored.score,
                stored.depth,
                stored.bound,
                stored.mv,
                stored_pv
            ),
            (next.score, next.depth, next.bound, next.mv, pv)
        );
    }
}
