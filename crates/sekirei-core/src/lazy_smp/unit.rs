use super::*;
use crate::mv::Move;
use crate::piece::PieceKind;
use crate::search::SearchBound;
use crate::square::Square;
use crate::tt::{Bound, TtEntry};

// Real recursive searches use the production pool-stack budget. Keep this
// local to each fixture so ordinary cargo test needs no global pool/env mask.
fn on_search_pool(workers: usize, test: impl FnOnce() + Send) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .stack_size(crate::search::RECURSIVE_SEARCH_STACK_BYTES)
        .build()
        .expect("search regression pool");
    pool.install(test);
}

fn info(to: u8, score: i32, depth: u32) -> SearchInfo {
    let mv = Move::drop(Square::from_index(to), PieceKind::Kin);
    SearchInfo {
        best_move: Some(mv),
        score,
        depth,
        nodes: 0,
        elapsed: Duration::ZERO,
        hashfull: 0,
        bound: SearchBound::Exact,
        completed_bound: SearchBound::Exact,
        aborted: false,
        abort_reason: "none",
        pv: vec![mv],
    }
}

#[test]
fn depth_ladder_diversifies_four_workers_without_changing_default_skew() {
    let default = (0..4)
        .map(|worker| LazySmpSearcher::skew(LAZY_DEPTH_SKEW, worker))
        .collect::<Vec<_>>();
    let ladder = (0..8)
        .map(|worker| LazySmpSearcher::skew(LAZY_DEPTH_SKEW | LAZY_DEPTH_LADDER, worker))
        .collect::<Vec<_>>();

    assert_eq!(default, [0, 1, 0, 1]);
    assert_eq!(ladder, [0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(LazySmpSearcher::skew(LAZY_DEPTH_LADDER, 3), 0);
}

#[test]
fn root_rotation_keeps_main_order_and_offsets_helpers() {
    let flags = LAZY_DEFAULT_FLAGS | LAZY_ROOT_ROTATE;
    let offsets = (0..4)
        .map(|worker| LazySmpSearcher::root_order_offset(flags, worker))
        .collect::<Vec<_>>();

    assert_eq!(offsets, [0, 1, 2, 3]);
    assert_eq!(LazySmpSearcher::root_order_offset(LAZY_DEFAULT_FLAGS, 3), 0);
}

#[test]
fn dominated_retirement_is_opt_in_and_invocation_scoped() {
    let plain = LazySmpSearcher::new(Tt::new(1), 4);
    assert!(plain.retirement_stats().is_none());
    let single = LazySmpSearcher::with_flags(
        Tt::new(1),
        1,
        LAZY_DEFAULT_FLAGS | LAZY_DOMINATED_RETIREMENT,
    );
    assert!(single.retirement_stats().is_none());
    let searcher = LazySmpSearcher::with_flags(
        Tt::new(1),
        4,
        LAZY_DEFAULT_FLAGS | LAZY_DOMINATED_RETIREMENT,
    );
    let board = Board::startpos();
    let history = PositionHistory::initial(board.hash());
    let config = SearchConfig {
        max_depth: 2,
        ..SearchConfig::default()
    };
    let first = searcher.search_with_history(&board, config, &history);
    let stats = searcher.retirement_stats().unwrap();
    assert_eq!(stats.len(), 4);
    assert!(stats.iter().all(|(_, retired, _)| !retired));
    assert!(first.result.best_move.is_some());
    searcher.reset_abort_flag();
    let terminal = Board::empty();
    let history = PositionHistory::initial(terminal.hash());
    searcher.search_with_history(
        &terminal,
        SearchConfig {
            max_depth: 1,
            ..config
        },
        &history,
    );
    assert!(
        searcher
            .retirement_stats()
            .unwrap()
            .iter()
            .all(|(_, retired, _)| !retired)
    );
}

#[test]
fn cooperative_flag_is_exactly_two_worker_opt_in() {
    for workers in [1, 2, 4] {
        let searcher =
            LazySmpSearcher::with_flags(Tt::new(1), workers, LAZY_DEFAULT_FLAGS | LAZY_ROOT_SPLIT);
        let board = Board::startpos();
        let history = PositionHistory::initial(board.hash());
        let info = searcher.search_with_history(
            &board,
            SearchConfig {
                max_depth: 2,
                ..SearchConfig::default()
            },
            &history,
        );
        assert_eq!(searcher.cooperative_root_stats().is_some(), workers == 2);
        assert_eq!(
            searcher.cooperative_root_wait_stats().is_some(),
            workers == 2
        );
        if let Some(wait) = searcher.cooperative_root_wait_stats() {
            let stats = searcher.cooperative_root_stats().unwrap();
            assert!(wait.waiting_confirmations <= stats.main_confirmations);
            assert!(wait.waiting_confirmation_nodes <= stats.confirmation_nodes);
            assert!(wait.waiting_alpha_raises <= stats.confirmed_alpha_raises);
        }
        assert_eq!(
            info.worker_results.len(),
            if workers == 2 { 1 } else { workers }
        );
        assert!(info.result.best_move.is_some());
    }
}

#[test]
fn cooperative_snapshot_replaces_both_records_after_terminal_followup() {
    let searcher = LazySmpSearcher::with_flags(Tt::new(1), 2, LAZY_DEFAULT_FLAGS | LAZY_ROOT_SPLIT);
    assert!(searcher.cooperative_root_stats().is_none());
    assert!(searcher.cooperative_root_wait_stats().is_none());
    let board = Board::startpos();
    let config = SearchConfig {
        max_depth: 2,
        ..SearchConfig::default()
    };
    searcher.search_with_history(&board, config, &PositionHistory::initial(board.hash()));
    assert!(searcher.cooperative_root_stats().unwrap().generations > 0);
    assert!(searcher.cooperative_root_wait_stats().is_some());
    searcher.reset_abort_flag();
    let terminal = Board::empty();
    searcher.search_with_history(
        &terminal,
        config,
        &PositionHistory::initial(terminal.hash()),
    );
    let stats = searcher.cooperative_root_stats().unwrap();
    let wait = searcher.cooperative_root_wait_stats().unwrap();
    assert_eq!(stats.generations, 0);
    assert_eq!(stats.main_confirmations, 0);
    assert_eq!(wait.waiting_confirmations, 0);
    assert_eq!(wait.waiting_confirmation_nodes, 0);
    assert_eq!(wait.waiting_alpha_raises, 0);
    assert_eq!(wait.notification_wait_us, 0);
}

#[test]
fn helper_root_lmr_flag_does_not_change_a_single_worker() {
    on_search_pool(1, || {
        let board = Board::startpos();
        let config = SearchConfig {
            max_depth: 4,
            time_limit: None,
            node_limit: None,
            soft_limit: None,
            multi_pv: 1,
        };
        let baseline = LazySmpSearcher::with_flags(Tt::new(4), 1, LAZY_DEFAULT_FLAGS)
            .search(&board, config)
            .result;
        let candidate =
            LazySmpSearcher::with_flags(Tt::new(4), 1, LAZY_DEFAULT_FLAGS | LAZY_HELPER_ROOT_LMR)
                .search(&board, config)
                .result;

        assert_eq!(candidate.best_move, baseline.best_move);
        assert_eq!(candidate.score, baseline.score);
        assert_eq!(candidate.depth, baseline.depth);
        assert_eq!(candidate.nodes, baseline.nodes);
        assert_eq!(candidate.pv, baseline.pv);
    });
}

#[test]
fn helper_root_lmr_flag_only_configures_helpers() {
    let flags = LAZY_DEFAULT_FLAGS | LAZY_HELPER_ROOT_LMR;
    let main = LazySmpSearcher::worker_searcher(
        Tt::new(1),
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
        None,
        flags,
        0,
        None,
    );
    let helper = LazySmpSearcher::worker_searcher(
        Tt::new(1),
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
        None,
        flags,
        1,
        None,
    );
    let disabled_helper = LazySmpSearcher::worker_searcher(
        Tt::new(1),
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
        None,
        LAZY_DEFAULT_FLAGS,
        1,
        None,
    );

    assert!(!main.full_root_lmr_enabled());
    assert!(helper.full_root_lmr_enabled());
    assert!(!disabled_helper.full_root_lmr_enabled());
}

#[test]
fn foreign_root_hint_requires_multiple_workers_and_a_shared_tt() {
    let flagged = LAZY_DEFAULT_FLAGS | LAZY_FOREIGN_ROOT_HINT;
    let enabled = LazySmpSearcher::with_flags(Tt::new(1), 2, flagged);
    let default = LazySmpSearcher::with_flags(Tt::new(1), 2, LAZY_DEFAULT_FLAGS);
    let one_worker = LazySmpSearcher::with_flags(Tt::new(1), 1, flagged);
    let isolated = LazySmpSearcher::with_flags(Tt::new(1), 2, flagged | LAZY_ISOLATED_TT);

    assert!(enabled.root_hint.is_some());
    assert!(default.root_hint.is_none());
    assert!(one_worker.root_hint.is_none());
    assert!(isolated.root_hint.is_none());
}

#[test]
fn invocation_guard_rejects_overlap_and_releases_on_drop() {
    let active = std::sync::atomic::AtomicBool::new(false);
    let first = SearchInvocationGuard::try_acquire(&active).expect("first invocation");
    assert!(SearchInvocationGuard::try_acquire(&active).is_none());
    drop(first);
    assert!(SearchInvocationGuard::try_acquire(&active).is_some());
}

#[test]
fn blocking_invocation_guard_resumes_after_release() {
    let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let first = SearchInvocationGuard::try_acquire(&active).expect("first invocation");
    let worker_active = active.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let _guard = SearchInvocationGuard::acquire_blocking(&worker_active);
        tx.send(()).expect("signal acquired invocation");
    });

    drop(first);
    rx.recv_timeout(Duration::from_secs(5))
        .expect("waiting invocation must resume after release");
    worker.join().expect("blocking invocation worker");
}

fn wait_for_lifecycle_abort(searcher: &LazySmpSearcher) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !searcher
        .external_abort
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        assert!(
            Instant::now() < deadline,
            "lifecycle mutation must request cooperative abort"
        );
        std::thread::yield_now();
    }
}

#[test]
fn reset_abort_waits_for_the_active_invocation() {
    let searcher = Arc::new(LazySmpSearcher::with_flags(
        Tt::new(1),
        2,
        LAZY_DEFAULT_FLAGS,
    ));
    let active = SearchInvocationGuard::try_acquire(&searcher.search_active)
        .expect("hold one active invocation");
    let resetting = Arc::clone(&searcher);
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        resetting.reset_abort_flag();
        tx.send(()).expect("signal reset completion");
    });

    wait_for_lifecycle_abort(&searcher);
    assert!(rx.try_recv().is_err());
    drop(active);
    rx.recv_timeout(Duration::from_secs(5))
        .expect("reset must resume after the active invocation exits");
    worker.join().expect("reset worker");
    assert!(
        !searcher
            .external_abort
            .load(std::sync::atomic::Ordering::Relaxed)
    );
}

#[test]
fn lifecycle_mutations_cannot_rearm_abort_after_reset() {
    let searcher = Arc::new(LazySmpSearcher::with_flags(
        Tt::new(1),
        2,
        LAZY_DEFAULT_FLAGS,
    ));
    let active = SearchInvocationGuard::try_acquire(&searcher.search_active)
        .expect("hold one active invocation");

    let resetting = Arc::clone(&searcher);
    let (reset_tx, reset_rx) = std::sync::mpsc::channel();
    let reset_worker = std::thread::spawn(move || {
        resetting.reset_abort_flag();
        reset_tx.send(()).expect("signal reset completion");
    });
    wait_for_lifecycle_abort(&searcher);

    let clearing = Arc::clone(&searcher);
    let (clear_tx, clear_rx) = std::sync::mpsc::channel();
    let clear_worker = std::thread::spawn(move || {
        clearing.clear_tt();
        clear_tx.send(()).expect("signal clear completion");
    });

    drop(active);
    reset_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reset must finish first");
    clear_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("queued lifecycle mutation must finish");
    reset_worker.join().expect("reset worker");
    clear_worker.join().expect("clear worker");
    assert!(
        !searcher
            .external_abort
            .load(std::sync::atomic::Ordering::Relaxed),
        "a queued lifecycle mutation must not re-arm a stale stop request"
    );
}

#[test]
fn tt_lifecycle_mutations_wait_for_the_active_invocation() {
    let tt = Tt::new(1);
    let searcher = Arc::new(LazySmpSearcher::with_flags(
        tt.clone(),
        2,
        LAZY_DEFAULT_FLAGS,
    ));
    let hash = 0x1234_5678;
    tt.store(
        hash,
        TtEntry {
            score: 42,
            depth: 3,
            bound: Bound::Exact,
            mv: None,
        },
    );

    let active = SearchInvocationGuard::try_acquire(&searcher.search_active)
        .expect("hold one active invocation");
    let clearing = Arc::clone(&searcher);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        clearing.clear_tt();
        done_tx.send(()).expect("signal clear completion");
    });
    wait_for_lifecycle_abort(&searcher);
    assert!(done_rx.try_recv().is_err());
    assert!(tt.probe(hash).is_some(), "active search must retain its TT");
    drop(active);
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("clear must resume after the active invocation exits");
    worker.join().expect("clear worker");
    assert!(tt.probe(hash).is_none());

    searcher
        .external_abort
        .store(false, std::sync::atomic::Ordering::Relaxed);
    let active = SearchInvocationGuard::try_acquire(&searcher.search_active)
        .expect("hold another active invocation");
    let aging = Arc::clone(&searcher);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        aging.new_search();
        done_tx.send(()).expect("signal generation completion");
    });
    wait_for_lifecycle_abort(&searcher);
    let search_count = tt.search_count();
    assert!(done_rx.try_recv().is_err());
    assert_eq!(tt.search_count(), search_count);
    drop(active);
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("generation update must resume after the invocation exits");
    worker.join().expect("generation worker");
    assert_eq!(tt.search_count(), search_count + 1);
}

#[test]
fn lifecycle_abort_stops_and_joins_a_real_worker_group() {
    let searcher = Arc::new(LazySmpSearcher::diagnostic(2, LAZY_DEFAULT_FLAGS, 1));
    let searching = Arc::clone(&searcher);
    let (search_tx, search_rx) = std::sync::mpsc::channel();
    let search_worker = std::thread::spawn(move || {
        // Do not inherit the process-global Rayon width: coverage and
        // constrained CI jobs may intentionally run that pool with one
        // thread, which cannot start both logical Lazy SMP workers.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .stack_size(crate::search::RECURSIVE_SEARCH_STACK_BYTES)
            .build()
            .expect("two-thread test pool");
        let info = pool.install(|| {
            let board = Board::startpos();
            let history = PositionHistory::initial(board.hash());
            searching.search_with_history(
                &board,
                SearchConfig {
                    max_depth: 100,
                    ..SearchConfig::default()
                },
                &history,
            )
        });
        search_tx
            .send(info.result.aborted)
            .expect("signal search completion");
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    while !searcher
        .diagnostics
        .iter()
        .all(|observer| observer.snapshot().alpha_beta_calls > 0)
    {
        assert!(
            Instant::now() < deadline,
            "a real Lazy SMP worker must enter alpha-beta"
        );
        std::thread::yield_now();
    }

    let resetting = Arc::clone(&searcher);
    let (reset_tx, reset_rx) = std::sync::mpsc::channel();
    let reset_worker = std::thread::spawn(move || {
        resetting.reset_abort_flag();
        reset_tx.send(()).expect("signal reset completion");
    });

    assert!(
        search_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("cooperative abort must stop the active worker group")
    );
    reset_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reset must resume after every search worker joins");
    search_worker.join().expect("real search worker");
    reset_worker.join().expect("real reset worker");
    assert!(
        !searcher
            .external_abort
            .load(std::sync::atomic::Ordering::Relaxed)
    );
}

#[test]
fn root_hint_stats_are_invocation_bound_and_reset_between_searches() {
    on_search_pool(2, || {
        let flags = LAZY_DEFAULT_FLAGS | LAZY_FOREIGN_ROOT_HINT;
        let searcher = LazySmpSearcher::with_flags(Tt::new(1), 2, flags);
        let board = Board::startpos();
        let history = PositionHistory::initial(board.hash());
        let (_, first, _) = searcher
            .try_search_with_history_and_root_hint_stats(
                &board,
                SearchConfig {
                    max_depth: 2,
                    time_limit: None,
                    node_limit: None,
                    soft_limit: None,
                    multi_pv: 1,
                },
                &history,
            )
            .expect("first diagnostic invocation");
        let first = first.expect("enabled experiment must return one snapshot");
        assert!(first.applied <= first.eligible_reads);

        let (_, second, _) = searcher
            .try_search_with_history_and_root_hint_stats(
                &board,
                SearchConfig {
                    max_depth: 0,
                    time_limit: None,
                    node_limit: None,
                    soft_limit: None,
                    multi_pv: 1,
                },
                &history,
            )
            .expect("second diagnostic invocation");
        assert_eq!(second, Some(LazySmpRootHintStats::default()));

        let disabled = LazySmpSearcher::with_flags(Tt::new(1), 2, LAZY_DEFAULT_FLAGS);
        let (_, stats, _) = disabled
            .try_search_with_history_and_root_hint_stats(
                &board,
                SearchConfig {
                    max_depth: 0,
                    time_limit: None,
                    node_limit: None,
                    soft_limit: None,
                    multi_pv: 1,
                },
                &history,
            )
            .expect("disabled diagnostic invocation");
        assert_eq!(stats, None);
    });
}

#[test]
fn vote_prefers_the_move_most_workers_agree_on() {
    // One deeper worker alone against three agreeing workers.
    let picked = select_by_vote(vec![
        info(1, 120, 12),
        info(2, 100, 11),
        info(2, 105, 11),
        info(2, 98, 11),
    ]);
    assert_eq!(
        picked.best_move,
        Some(Move::drop(Square::from_index(2), PieceKind::Kin))
    );
    assert_eq!(picked.score, 105);
    // The deepest-worker rule would have taken move 1.
    let deepest = select_worker_result(vec![info(1, 120, 12), info(2, 100, 11)], 0);
    assert_eq!(
        deepest.best_move,
        Some(Move::drop(Square::from_index(1), PieceKind::Kin))
    );
}

#[test]
fn depth_consensus_uses_support_without_sacrificing_depth() {
    let picked = select_by_depth_consensus(vec![
        info(1, 120, 12),
        info(2, 100, 12),
        info(2, 90, 11),
        info(2, 80, 10),
    ]);

    assert_eq!(picked.depth, 12);
    assert_eq!(
        picked.best_move,
        Some(Move::drop(Square::from_index(2), PieceKind::Kin))
    );
    assert_eq!(picked.score, 100);
}

#[test]
fn selector_reports_the_exact_worker_when_results_are_identical() {
    let results = vec![info(2, 100, 12), info(2, 100, 12)];

    assert_eq!(select_worker_index(&results, 0), 0);
    assert_eq!(select_worker_index(&results, LAZY_TIE_FIRST), 0);
    assert_eq!(select_worker_index(&results, LAZY_DEPTH_CONSENSUS), 1);
}

#[test]
fn depth_consensus_cannot_promote_a_shallower_majority() {
    let picked = select_worker_result(
        vec![
            info(1, 120, 12),
            info(2, 100, 11),
            info(2, 105, 11),
            info(2, 98, 11),
        ],
        LAZY_DEPTH_CONSENSUS,
    );

    assert_eq!(picked.depth, 12);
    assert_eq!(
        picked.best_move,
        Some(Move::drop(Square::from_index(1), PieceKind::Kin))
    );
}

#[test]
fn depth_consensus_falls_back_deterministically_without_moves() {
    let mut first = info(1, 10, 8);
    first.best_move = None;
    let mut second = info(2, 20, 8);
    second.best_move = None;

    let picked = select_by_depth_consensus(vec![first, second]);

    assert_eq!(picked.depth, 8);
    assert_eq!(picked.score, 20);
    assert_eq!(picked.best_move, None);
}

#[test]
fn default_tiebreak_only_uses_an_exact_score_for_its_own_move() {
    let mut interrupted = info(2, 300, 12);
    interrupted.best_move = info(3, 0, 0).best_move;
    interrupted.bound = SearchBound::Unknown;
    interrupted.aborted = true;

    let mut upper = info(4, 200, 12);
    upper.completed_bound = SearchBound::Upper;
    let results = [interrupted, upper, info(1, -20, 12)];
    assert_eq!(select_worker_index(&results, 0), 2);
    assert_eq!(select_worker_index(&results, LAZY_TIE_FIRST), 0);

    // Preserve the deepest completed iteration even when nobody at that
    // depth is eligible for the score tie-break.
    let shallower = info(1, 20, 11);
    let mut first = info(2, 0, 12);
    let mut second = info(3, -100, 12);
    first.pv.clear();
    second.pv.clear();
    assert_eq!(select_worker_index(&[shallower, first, second], 0), 2);
}

#[test]
fn main_result_and_first_tie_avoid_the_highest_equal_depth_score() {
    let results = || vec![info(1, -100, 9), info(2, 60, 9), info(3, 10, 8)];
    let to = |r: SearchInfo| r.best_move.map(|m| m.to.index());
    // Default: the deepest, ties to the highest score.
    assert_eq!(to(select_worker_result(results(), 0)), Some(2));
    assert_eq!(to(select_worker_result(results(), LAZY_TIE_FIRST)), Some(1));
    assert_eq!(
        to(select_worker_result(results(), LAZY_MAIN_RESULT)),
        Some(1)
    );
    // A deeper later worker still wins with LAZY_TIE_FIRST.
    let deeper = vec![info(1, -100, 9), info(2, -150, 10)];
    assert_eq!(to(select_worker_result(deeper, LAZY_TIE_FIRST)), Some(2));
}

#[test]
fn isolated_tt_flag_keeps_the_default_policy_unchanged() {
    let shared = LazySmpSearcher::with_flags_and_hash_mb(Tt::new(1), 2, LAZY_DEFAULT_FLAGS, 1);
    let isolated = LazySmpSearcher::with_flags_and_hash_mb(
        Tt::new(1),
        2,
        LAZY_DEFAULT_FLAGS | LAZY_ISOLATED_TT,
        8,
    );

    assert!(shared.share_tt);
    assert!(!isolated.share_tt);
    assert_eq!(isolated.hash_mb, 4);
    assert_eq!(shared.persistent.len(), 2);
    assert_eq!(isolated.persistent.len(), 2);
}

#[test]
fn new_search_ages_shared_and_persistent_isolated_tables_once() {
    let shared_tt = Tt::new(1);
    let shared =
        LazySmpSearcher::with_flags_and_hash_mb(shared_tt.clone(), 2, LAZY_DEFAULT_FLAGS, 1);
    shared.new_search();
    assert_eq!(shared_tt.search_count(), 1);
    assert!(
        shared
            .persistent
            .iter()
            .all(|searcher| searcher.tt_search_count() == 1)
    );

    let unused_front_tt = Tt::new(1);
    let isolated = LazySmpSearcher::with_flags_and_hash_mb(
        unused_front_tt.clone(),
        2,
        LAZY_DEFAULT_FLAGS | LAZY_ISOLATED_TT,
        2,
    );
    isolated.new_search();
    assert_eq!(unused_front_tt.search_count(), 0);
    assert!(
        isolated
            .persistent
            .iter()
            .all(|searcher| searcher.tt_search_count() == 1)
    );
}

#[test]
fn vote_yields_to_a_found_mate() {
    let mate = crate::search::MATE_SCORE - 7;
    let picked = select_by_vote(vec![info(2, 100, 12), info(2, 101, 12), info(3, mate, 9)]);
    assert_eq!(picked.score, mate);
}

#[test]
fn proven_winning_mate_overrides_a_deeper_heuristic_result() {
    let mate = crate::search::MATE_SCORE - 7;
    let results = || vec![info(1, 120, 12), info(2, mate, 9), info(3, 80, 13)];
    let to = |result: SearchInfo| result.best_move.map(|mv| mv.to.index());

    assert_eq!(to(select_worker_result(results(), 0)), Some(2));
    assert_eq!(to(select_worker_result(results(), LAZY_TIE_FIRST)), Some(2));
    assert_eq!(to(select_worker_result(results(), LAZY_VOTE)), Some(2));
    assert_eq!(
        to(select_worker_result(results(), LAZY_DEPTH_CONSENSUS)),
        Some(2)
    );
    assert_eq!(to(select_by_depth_consensus(results())), Some(2));
    assert_eq!(
        to(select_worker_result(results(), LAZY_MAIN_RESULT)),
        Some(1)
    );
}

#[test]
fn unproven_mate_like_score_does_not_override_depth() {
    let mut unproven = info(2, crate::search::MATE_SCORE - 7, 9);
    unproven.completed_bound = SearchBound::Unknown;

    let picked = select_worker_result(vec![info(1, 120, 12), unproven], 0);
    assert_eq!(picked.best_move.map(|mv| mv.to.index()), Some(1));
}

#[test]
fn diagnostics_mark_exactly_one_selected_worker() {
    on_search_pool(2, || {
        let searcher = LazySmpSearcher::new(Tt::new(1), 2);
        let board = Board::startpos();
        let result = searcher.search(
            &board,
            SearchConfig {
                max_depth: 4,
                node_limit: Some(500),
                ..SearchConfig::default()
            },
        );

        assert_eq!(result.worker_results.len(), 2);
        assert_eq!(
            result
                .worker_results
                .iter()
                .filter(|worker| worker.selected)
                .count(),
            1
        );
        let selected = result
            .worker_results
            .iter()
            .find(|worker| worker.selected)
            .expect("one worker must be selected");
        assert_eq!(selected.best_move, result.result.best_move);
        assert_eq!(selected.score, result.result.score);
        assert_eq!(selected.depth, result.result.depth);
        assert_eq!(selected.nodes, result.result.nodes);
        assert_eq!(selected.elapsed, result.result.elapsed);
        assert_eq!(selected.aborted, result.result.aborted);
        assert_eq!(selected.abort_reason, result.result.abort_reason);
        assert_eq!(
            result.total_nodes,
            result
                .worker_results
                .iter()
                .map(|worker| worker.nodes)
                .sum::<u64>()
        );
        assert!(result.tt_writes.is_none());
        assert!(
            result
                .worker_results
                .iter()
                .all(|worker| worker.tt_probes == 0 && worker.tt_stores == 0)
        );
    });
}

#[test]
fn opt_in_diagnostics_report_worker_probes_and_shared_tt_writes() {
    on_search_pool(2, || {
        let searcher = LazySmpSearcher::diagnostic(2, LAZY_DEFAULT_FLAGS, 1);
        let result = searcher.search(
            &Board::startpos(),
            SearchConfig {
                max_depth: 5,
                node_limit: Some(2_000),
                ..SearchConfig::default()
            },
        );

        let writes = result
            .tt_writes
            .expect("shared diagnostic TT must report write topology");
        assert!(writes.attempted > 0);
        assert!(writes.committed > 0);
        assert!(
            result
                .worker_results
                .iter()
                .map(|worker| worker.tt_probes)
                .sum::<u64>()
                > 0
        );
        assert!(
            result
                .worker_results
                .iter()
                .map(|worker| worker.tt_stores)
                .sum::<u64>()
                > 0
        );
        let overlap = result
            .work_overlap
            .expect("opt-in diagnostics must report sampled work overlap");
        assert!(overlap.dropped <= overlap.sampled_visits);
    });
}
#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-wide cooperative tuning parameters"]
fn tuned_multi_cooperative_activation_preserves_fallbacks_and_group_census() {
    use crate::search::params as p;
    struct Restore(Vec<(&'static str, i32)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            for &(name, value) in &self.0 {
                let _ = p::set(name, value);
            }
        }
    }
    let _restore = Restore(vec![
        ("COOP_MULTI", p::COOP_MULTI()),
        ("COOP_PERSISTENT", p::COOP_PERSISTENT()),
    ]);
    for workers in [1, 2, 3, 4, 8] {
        for (multi, persistent, split, isolated) in [
            (0, 0, true, false),
            (1, 0, true, false),
            (1, 1, true, false),
            (0, 1, true, false),
            (1, 1, true, true),
            (1, 0, false, false),
            (1, 0, true, true),
        ] {
            assert!(p::set("COOP_MULTI", multi));
            assert!(p::set("COOP_PERSISTENT", persistent));
            let flags = LAZY_DEFAULT_FLAGS
                | if split { LAZY_ROOT_SPLIT } else { 0 }
                | if isolated { LAZY_ISOLATED_TT } else { 0 };
            let searcher = LazySmpSearcher::with_flags(Tt::new(1), workers, flags);
            let board = Board::startpos();
            let history = PositionHistory::initial(board.hash());
            let info = searcher.search_with_history(
                &board,
                SearchConfig {
                    max_depth: 2,
                    ..SearchConfig::default()
                },
                &history,
            );
            let active =
                split && !isolated && (workers == 2 || (multi == 1 && matches!(workers, 4 | 8)));
            assert_eq!(searcher.cooperative_root_stats().is_some(), active);
            assert_eq!(info.worker_results.len(), if active { 1 } else { workers });
            if active {
                let stats = searcher.cooperative_root_stats().unwrap();
                let wait = searcher.cooperative_root_wait_stats().unwrap();
                assert_eq!(wait.workers as usize, workers);
                assert_eq!(
                    stats.helpers_started + stats.spawn_failures,
                    stats.generations * (workers - 1) as u64
                );
                assert_eq!(
                    stats.physical_helper_threads_started,
                    stats.physical_helper_threads_joined
                );
                if persistent == 1 {
                    assert!(stats.physical_helper_threads_started <= (workers - 1) as u64);
                } else {
                    assert_eq!(stats.physical_helper_threads_started, stats.helpers_started);
                }
            }
            assert!(info.result.best_move.is_some());
        }
    }
}
#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-wide cooperative tuning parameters"]
fn tuned_prestart_activation_separates_observer_and_preserves_fallbacks() {
    use crate::search::params as p;
    struct Restore(Vec<(&'static str, i32)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            for &(name, value) in &self.0 {
                let _ = p::set(name, value);
            }
        }
    }
    let _restore = Restore(vec![
        ("COOP_MULTI", p::COOP_MULTI()),
        ("COOP_PERSISTENT", p::COOP_PERSISTENT()),
        ("COOP_PRESTART", p::COOP_PRESTART()),
        ("COOP_PRESTART_DIAG", p::COOP_PRESTART_DIAG()),
        ("COOP_DRAIN", p::COOP_DRAIN()),
        ("COOP_PRIORITY", p::COOP_PRIORITY()),
        ("COOP_HELPER_LMR", p::COOP_HELPER_LMR()),
        ("COOP_LATENCY", p::COOP_LATENCY()),
        ("SEARCH_V2", p::SEARCH_V2()),
    ]);
    for name in [
        "COOP_DRAIN",
        "COOP_PRIORITY",
        "COOP_HELPER_LMR",
        "COOP_LATENCY",
    ] {
        assert!(p::set(name, 0));
    }
    assert!(p::set("COOP_MULTI", 1));
    assert!(p::set("SEARCH_V2", 1));
    for workers in [1, 2, 4, 8] {
        for (enabled, observer, persistent, isolated, conflicting) in [
            (0, 0, 1, false, false),
            (1, 0, 1, false, false),
            (1, 1, 1, false, false),
            (1, 1, 0, false, false),
            (1, 1, 1, true, false),
            (1, 1, 1, false, true),
        ] {
            assert!(p::set("COOP_PRESTART", enabled));
            assert!(p::set("COOP_PRESTART_DIAG", observer));
            assert!(p::set("COOP_PERSISTENT", persistent));
            assert!(p::set("COOP_LATENCY", i32::from(conflicting)));
            let flags =
                LAZY_DEFAULT_FLAGS | LAZY_ROOT_SPLIT | if isolated { LAZY_ISOLATED_TT } else { 0 };
            let searcher = LazySmpSearcher::with_flags(Tt::new(1), workers, flags);
            let board = Board::startpos();
            let history = PositionHistory::initial(board.hash());
            let info = searcher.search_with_history(
                &board,
                SearchConfig {
                    max_depth: 6,
                    ..SearchConfig::default()
                },
                &history,
            );
            let prestart = searcher
                .cooperative_root_wait_stats()
                .and_then(|s| s.prestart);
            let eligible = enabled == 1
                && persistent == 1
                && matches!(workers, 4 | 8)
                && !isolated
                && !conflicting;
            assert_eq!(prestart.is_some(), eligible);
            if let Some(prestart) = prestart {
                assert!(prestart.passes > 0);
                assert_eq!(prestart.diagnostics.is_some(), observer == 1);
                let stats = searcher.cooperative_root_stats().unwrap();
                assert!(prestart.helper_nodes <= stats.helper_nodes);
                assert_eq!(stats.physical_helper_threads_started, (workers - 1) as u64);
                assert_eq!(
                    stats.physical_helper_threads_started,
                    stats.physical_helper_threads_joined
                );
                assert_eq!(
                    stats.helpers_started,
                    stats.generations * (workers - 1) as u64
                );
                assert_eq!(stats.spawn_failures, 0);
            }
            assert!(info.result.best_move.is_some());
        }
    }
}
#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-wide cooperative tuning parameters"]
fn tuned_prestart_cap_activation_preserves_fallbacks_and_census() {
    use crate::search::params as p;
    struct Restore(Vec<(&'static str, i32)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            for &(name, value) in &self.0 {
                let _ = p::set(name, value);
            }
        }
    }
    let _restore = Restore(vec![
        ("COOP_MULTI", p::COOP_MULTI()),
        ("COOP_PERSISTENT", p::COOP_PERSISTENT()),
        ("COOP_PRESTART", p::COOP_PRESTART()),
        ("COOP_PRESTART_CAP", p::COOP_PRESTART_CAP()),
        ("COOP_PRESTART_DIAG", p::COOP_PRESTART_DIAG()),
        ("COOP_DRAIN", p::COOP_DRAIN()),
        ("COOP_PRIORITY", p::COOP_PRIORITY()),
        ("COOP_HELPER_LMR", p::COOP_HELPER_LMR()),
        ("COOP_LATENCY", p::COOP_LATENCY()),
        ("SEARCH_V2", p::SEARCH_V2()),
    ]);
    for name in [
        "COOP_DRAIN",
        "COOP_PRIORITY",
        "COOP_HELPER_LMR",
        "COOP_LATENCY",
        "COOP_PRESTART_DIAG",
    ] {
        assert!(p::set(name, 0));
    }
    assert!(p::set("COOP_MULTI", 1));
    assert!(p::set("SEARCH_V2", 1));
    for workers in [1, 2, 4, 8] {
        for (cap, prestart, persistent, isolated, conflicting) in [
            (0, 1, 1, false, false),
            (1, 1, 1, false, false),
            (8, 1, 1, false, false),
            (1, 0, 1, false, false),
            (1, 1, 0, false, false),
            (1, 1, 1, true, false),
            (1, 1, 1, false, true),
        ] {
            assert!(p::set("COOP_PRESTART_CAP", cap));
            assert!(p::set("COOP_PRESTART", prestart));
            assert!(p::set("COOP_PERSISTENT", persistent));
            assert!(p::set("COOP_LATENCY", i32::from(conflicting)));
            let flags =
                LAZY_DEFAULT_FLAGS | LAZY_ROOT_SPLIT | if isolated { LAZY_ISOLATED_TT } else { 0 };
            let searcher = LazySmpSearcher::with_flags(Tt::new(1), workers, flags);
            let board = Board::startpos();
            let history = PositionHistory::initial(board.hash());
            let info = searcher.search_with_history(
                &board,
                SearchConfig {
                    max_depth: 6,
                    ..SearchConfig::default()
                },
                &history,
            );
            let prestart_stats = searcher
                .cooperative_root_wait_stats()
                .and_then(|s| s.prestart);
            let cap_stats = prestart_stats.and_then(|s| s.cap);
            let eligible = cap > 0
                && prestart == 1
                && persistent == 1
                && matches!(workers, 4 | 8)
                && !isolated
                && !conflicting;
            assert_eq!(cap_stats.is_some(), eligible);
            if let Some(cap_stats) = cap_stats {
                let prestart_stats = prestart_stats.unwrap();
                let stats = searcher.cooperative_root_stats().unwrap();
                assert_eq!(cap_stats.limit, cap as u64);
                assert!(cap_stats.passes > 0);
                assert_eq!(cap_stats.passes, prestart_stats.passes);
                assert!(cap_stats.initial_claims <= cap_stats.limit * cap_stats.passes);
                assert!(
                    cap_stats.park_calls >= cap_stats.resumed_helpers + cap_stats.cancelled_helpers
                );
                assert!(
                    cap_stats.resumed_helpers + cap_stats.cancelled_helpers
                        <= stats.helpers_started
                );
                assert_eq!(stats.physical_helper_threads_started, (workers - 1) as u64);
                assert_eq!(
                    stats.physical_helper_threads_started,
                    stats.physical_helper_threads_joined
                );
                assert_eq!(
                    stats.helpers_started,
                    stats.generations * (workers - 1) as u64
                );
                assert_eq!(stats.spawn_failures, 0);
            }
            assert!(info.result.best_move.is_some());
        }
    }
}

#[test]
fn one_node_limit_covers_every_lazy_smp_worker() {
    for workers in [1, 2, 4, 8] {
        on_search_pool(workers, move || {
            let mut board = Board::startpos();
            for flags in [LAZY_DEFAULT_FLAGS, LAZY_DEFAULT_FLAGS & !LAZY_PERSISTENT] {
                let searcher = LazySmpSearcher::with_flags(Tt::new(1), workers, flags);
                for limit in [0, 1, 7, 1024] {
                    searcher.reset_abort_flag();
                    searcher.new_search();
                    let result = searcher.search(
                        &board,
                        SearchConfig {
                            max_depth: 15,
                            node_limit: Some(limit),
                            ..SearchConfig::default()
                        },
                    );
                    assert_eq!(
                        result.total_nodes, limit,
                        "{workers} workers, flags {flags}"
                    );
                    assert_eq!(result.worker_results.len(), workers);
                    assert_eq!(
                        result
                            .worker_results
                            .iter()
                            .map(|worker| worker.nodes)
                            .sum::<u64>(),
                        limit,
                    );
                    assert_eq!(result.result.abort_reason, "budget");
                    assert!(
                        result
                            .result
                            .best_move
                            .is_some_and(|mv| crate::movegen::is_legal_move(&mut board, mv))
                    );
                }
            }
        });
    }
}
