use super::*;
use crate::movegen::{generate_legal_captures, generate_legal_moves};

#[test]
fn partial_sort_quiets_orders_the_good_moves_and_keeps_the_rest() {
    let m = generate_legal_moves(&mut Board::startpos())[0];
    let scores = [-9000, 5, -1, 700, -6000, 0, -2999, -3001];
    let mut list: Vec<Entry> = scores.iter().map(|&s| (s, m, 1, i32::MIN)).collect();
    partial_sort_quiets(&mut list, 1);
    let keys: Vec<i32> = list.iter().map(|e| e.0).collect();
    assert_eq!(keys[..5], [700, 5, 0, -1, -2999]);
    let mut rest = keys[5..].to_vec();
    rest.sort_unstable();
    assert_eq!(rest, [-9000, -6000, -3001]);
}

#[test]
fn see_floor_never_exceeds_the_exchange() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut checked = 0;
    for _ in 0..300 {
        let mut board = Board::startpos();
        for _ in 0..200 {
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            for &m in &moves {
                assert!(see_floor(&board, m) <= see2(&board, m), "{m:?}");
                checked += 1;
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            board.do_move(moves[(state % moves.len() as u64) as usize]);
        }
    }
    assert!(checked > 100_000);
}

#[test]
fn pawn_key_reuse_selects_cached_parent_or_recomputed_check_bucket() {
    let mut board = Board::startpos();
    let keys = CorrKeys::of(&board, Color::White);
    let cached = Some((keys, 123));
    let expected = HistoryTable::pawn_bucket(&board);
    assert_eq!(
        parent_pawn_history_bucket(&board, cached.as_ref()),
        expected
    );
    assert_eq!(parent_pawn_history_bucket(&board, None), expected);

    // A different board deliberately distinguishes the two branches.
    // Real search restores the parent before this lookup; this test
    // verifies that Some does not silently recompute from the board.
    board = Board::empty();
    assert_ne!(expected, HistoryTable::pawn_bucket(&board));
    assert_eq!(
        parent_pawn_history_bucket(&board, cached.as_ref()),
        expected
    );
    assert_eq!(parent_pawn_history_bucket(&board, None), 0);

    let board = Board::from_sfen_rules_only("4k4/9/9/9/4r4/9/9/9/4K4 b - 1").unwrap();
    assert!(is_in_check(&board, board.side_to_move));
    assert_eq!(
        parent_pawn_history_bucket(&board, None),
        HistoryTable::pawn_bucket(&board)
    );
}

#[test]
fn quiet_cont_rows_are_disabled_and_boolean_by_default() {
    let spec = p::ALL.iter().find(|s| s.name == "V2_CONT_ROWS").unwrap();
    assert_eq!((spec.default, spec.min, spec.max), (0, 0, 1));
}

#[test]
fn quiet_cont_rows_match_indexed_history_across_tables_and_boundaries() {
    let mut d = Data::new();
    let i = OFF + 6;
    let points = [0, 1, PT_NB / 2, PT_NB - 1];
    for split in [0, 1] {
        d.cont_split = split;
        d.cont
            .resize((if split == 0 { 1 } else { 4 }) * PT_NB * PT_NB, 0);
        for (slot, k) in [1, 2, 3, 4, 6].into_iter().enumerate() {
            d.ss[i - k] = Frame::EMPTY;
            d.ss[i - k].pt = (slot + 1) as u32;
            d.ss[i - k].in_check = slot & 2 != 0;
            d.ss[i - k].capture = slot & 1 != 0;
            for (column, pt) in points.into_iter().enumerate() {
                let index = d.cont_index(&d.ss[i - k], pt as u32);
                d.cont[index] = [i16::MIN, i16::MAX, -1, 1][(slot + column) % 4];
            }
        }
        for missing in [None, Some(1), Some(3), Some(6)] {
            let previous = missing.map(|k| (k, d.ss[i - k].pt));
            if let Some(k) = missing {
                d.ss[i - k].pt = NO_PT;
            }
            for short in [false, true] {
                let rows = d.cont_rows(i, short);
                for pt in points {
                    // Independent reference retains the original indexed
                    // lookup and explicitly selected addition order.
                    let distances: &[usize] = if short { &[1, 2] } else { &[1, 2, 3, 4, 6] };
                    let mut expected = 0;
                    for &k in distances {
                        let frame = &d.ss[i - k];
                        if frame.pt != NO_PT {
                            expected += i32::from(d.cont[d.cont_index(frame, pt as u32)]);
                        }
                    }
                    assert_eq!(
                        rows.score(pt as u32),
                        expected,
                        "split={split} short={short} missing={missing:?} pt={pt}"
                    );
                }
                if d.ss[i - 1].pt != NO_PT {
                    let start = d.cont_index(&d.ss[i - 1], 0);
                    assert_eq!(rows.0[0].unwrap().as_ptr(), d.cont[start..].as_ptr());
                }
            }
            if let Some((k, pt)) = previous {
                d.ss[i - k].pt = pt;
            }
        }
        let index = d.cont_index(&d.ss[i - 1], 0);
        let before = d.cont_rows(i, false).score(0);
        d.cont[index] += 1;
        assert_eq!(d.cont_rows(i, false).score(0), before + 1);
        // A later batch observes a changed predecessor, rather than a
        // descriptor retained across a history/frame update.
        d.ss[i - 1].pt = NO_PT;
        assert!(d.cont_rows(i, false).0[0].is_none());
    }
}

#[test]
fn short_cont_rows_do_not_read_unused_prior_frames() {
    let mut d = Data::new();
    d.ss[1].pt = 0;
    d.cont[0] = i16::MIN;
    let rows = d.cont_rows(2, true);
    assert_eq!(rows.score(0), i32::from(i16::MIN));
    assert!(rows.0[1..].iter().all(Option::is_none));
    // Reading a 3/4/6-ply predecessor here would underflow the frame index.
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-global tuning parameters and own synthetic evaluator"]
fn quiet_cont_rows_exercises_real_batch_and_restores_search() {
    use super::super::{SearchConfig, Searcher};
    use crate::halfkp::{self, HalfKpNetwork};
    use crate::tt::Tt;
    struct Restore([i32; 3]);
    impl Drop for Restore {
        fn drop(&mut self) {
            for (name, value) in ["V2_CONT_ROWS", "V2_DIAG", "V2_CONT_SPLIT"]
                .into_iter()
                .zip(self.0)
            {
                assert!(p::set(name, value));
            }
        }
    }
    let _restore = Restore([p::V2_CONT_ROWS(), p::V2_DIAG(), p::V2_CONT_SPLIT()]);
    assert_eq!(p::SEARCH_V2(), 1);
    assert_eq!(p::V2_QUIET_TT_STAGE(), 0);
    assert_eq!(p::V2_QUIET_LMP_SKIP(), 0);
    assert_eq!(p::V2_SEE_BOUND_CACHE(), 0);
    assert!(!halfkp::is_active(), "run this test in an isolated process");
    std::thread::Builder::new().stack_size(16 * 1024 * 1024).spawn(|| {
        halfkp::install_network(HalfKpNetwork::random(11)).unwrap();
        for (position, sfen) in [crate::sfen::STARTPOS_SFEN, "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2"].into_iter().enumerate() {
            let mut baseline = None;
            for enabled in [0, 1] {
                assert!(p::set("V2_CONT_ROWS", enabled));
                assert!(p::set("V2_DIAG", 0));
                assert!(p::set("V2_CONT_SPLIT", 0));
                let mut board = Board::from_sfen(sfen).unwrap();
                board.refresh_acc();
                let before = (crate::sfen::board_to_sfen(&board), board.hash(), board.acc.clone(), board.hkp.clone());
                let mut searcher = Searcher::new(Tt::new(4));
                searcher.set_ybw_split(false);
                searcher.clear_tt();
                CONT_ROW_BATCHES.with(|count| count.set(0));
                let result = searcher.search(&mut board, SearchConfig { max_depth: 8, ..SearchConfig::default() });
                let batches = CONT_ROW_BATCHES.with(|count| count.get());
                assert!(!result.aborted);
                assert_eq!(result.depth, 8);
                assert_eq!((crate::sfen::board_to_sfen(&board), board.hash(), board.acc.clone(), board.hkp.clone()), before);
                let signature = (result.best_move, result.score, result.pv, result.nodes, result.depth, result.bound, result.completed_bound);
                if enabled == 0 {
                    assert_eq!(batches, 0);
                    baseline = Some(signature);
                } else {
                    assert!(batches > 0, "quiet row batch never reached: {sfen}");
                    assert_eq!(baseline.as_ref().unwrap(), &signature);
                }
                eprintln!("quiet continuation rows actual own HalfKP random11 depth8 position={position} enabled={enabled} batches={batches}");
            }
        }
    }).unwrap().join().unwrap();
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: own synthetic evaluator and process-global tuning parameters"]
fn quiet_halfkp_qs_prefix_defers_tt_returns_and_restores_search() {
    use super::super::{Budget, quiet_halfkp_qs_tt_skips, reset_quiet_halfkp_qs_tt_skips};
    use crate::halfkp::{self, HalfKpNetwork};
    use crate::sfen::{PositionHistory, board_to_sfen, move_from_usi};
    use std::sync::atomic::AtomicBool;

    struct Restore([i32; 3]);
    impl Drop for Restore {
        fn drop(&mut self) {
            for (name, value) in ["V2_LAZY_QUIET_HKP", "V2_QS", "QS_TT"]
                .into_iter()
                .zip(self.0)
            {
                assert!(p::set(name, value));
            }
        }
    }
    #[derive(Clone, Copy, Debug)]
    enum Case {
        Tt { position: usize, bound: Bound },
        Research,
        Cap { in_check: bool, max_ply: bool },
        Abort,
        Evasion,
        MateDistance,
        Repetition,
    }
    struct Arm {
        scores: Vec<i32>,
        nodes: u64,
        aborted: bool,
        skips: [u64; 2],
        calls: usize,
    }
    fn assert_geometry(a: &Board, b: &Board) {
        assert_eq!(board_to_sfen(a), board_to_sfen(b));
        assert_eq!(a.hash(), b.hash());
        assert_eq!(a.ply, b.ply);
        assert_eq!(a.side_to_move, b.side_to_move);
        assert_eq!(a.acc, b.acc);
        assert_eq!(a.occ(), b.occ());
        for color in [Color::Black, Color::White] {
            assert_eq!(a.king_square(color), b.king_square(color));
        }
    }
    fn run_arm(qs_mode: i32, enabled: i32, case: Case) -> Arm {
        assert!(p::set("V2_QS", qs_mode));
        assert!(p::set("V2_LAZY_QUIET_HKP", enabled));
        assert!(p::set("QS_TT", 0));
        let checking = matches!(case, Case::Evasion | Case::Cap { in_check: true, .. });
        let sfen = if checking {
            "k8/9/9/9/1R7/9/9/9/8K b - 1"
        } else if matches!(case, Case::Repetition) {
            "k8/9/4g4/9/9/9/4G4/9/8K b - 1"
        } else if matches!(case, Case::Tt { position: 1, .. }) {
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2"
        } else {
            crate::sfen::STARTPOS_SFEN
        };
        let mut board = Board::from_sfen(sfen).unwrap();
        board.refresh_acc();
        let mut game = PositionHistory::initial(board.hash());
        if matches!(case, Case::Repetition) {
            // Eleven legal reversible gold moves precede the final quiet
            // move completing the fourth occurrence. The parent itself
            // has not yet reached fourfold repetition.
            for usi in ["5g5f", "5c5d", "5f5g", "5d5c"]
                .into_iter()
                .cycle()
                .take(11)
            {
                let m = move_from_usi(usi, &board).unwrap();
                let mover = board.side_to_move;
                let _ = board.do_move_for_search(m);
                game.push_after_move(board.hash(), mover, false);
            }
            assert!(game.outcome_at_current_position().is_none());
        }
        // Search moves update HalfKP lazily; compare applied values.
        board.materialize_hkp();
        let parent = board.clone();
        let usi = if checking {
            "8e9e"
        } else if matches!(case, Case::Repetition) {
            "5d5c"
        } else if matches!(case, Case::Tt { position: 1, .. }) {
            "3c3d"
        } else {
            "7g7f"
        };
        let m = move_from_usi(usi, &board).unwrap();
        let mut eager_child = parent.clone();
        let _ = eager_child.do_move_for_search(m);
        eager_child.materialize_hkp();
        let history = SearchHistory::root(&game);
        crate::board::reset_quiet_halfkp_counts();
        reset_quiet_halfkp_qs_tt_skips();
        let (mut token, in_check, child_history) = play_main(&mut board, m, &history);
        assert_eq!(in_check, checking);
        assert_geometry(&board, &eager_child);
        if enabled != 0 {
            assert!(matches!(&token, V2MoveToken::QuietHalfKp(_)));
            assert_eq!(board.hkp.values, parent.hkp.values);
            assert_eq!(board.hkp.dirty, [true; 2]);
        }
        let (mut state, diagnostics) = diagnostic_state();
        if matches!(case, Case::Abort) {
            Arc::get_mut(&mut state).unwrap().budget =
                Arc::new(Budget::new(None, Some(1), Arc::new(AtomicBool::new(false))));
        }
        let ply = if matches!(case, Case::Cap { max_ply: true, .. }) {
            MAX_PLY as u32
        } else {
            1
        };
        let mut d = Data::new();
        d.ss[OFF + ply as usize].in_check = in_check;
        d.ss[OFF + ply as usize - 1].mv = Some(m);
        d.ss[OFF + ply as usize - 1].pt = pt_key(parent.side_to_move, m);
        let calls = if matches!(case, Case::Research) { 3 } else { 1 };
        let mut scores = Vec::new();
        let mut should_materialize = false;
        for pass in 0..calls {
            let (alpha, beta, exact_return) = match case {
                Case::Tt { bound, .. } => {
                    let (score, alpha, beta) = match bound {
                        Bound::Exact => (321, 100, 101),
                        Bound::Lower => (1234, 1000, 1001),
                        Bound::Upper => (-1234, -1001, -1000),
                    };
                    state.tt.store(
                        board.hash(),
                        TtEntry {
                            score: score_to_tt(score, ply),
                            depth: 0,
                            bound,
                            mv: None,
                        },
                    );
                    (alpha, beta, Some(score))
                }
                Case::Research if pass == 0 => {
                    state.tt.store(
                        board.hash(),
                        TtEntry {
                            score: score_to_tt(321, ply),
                            depth: 0,
                            bound: Bound::Exact,
                            mv: None,
                        },
                    );
                    (100, 101, Some(321))
                }
                Case::MateDistance => (MATE_SCORE, INF, Some(MATE_SCORE)),
                _ => {
                    state.tt.clear();
                    (-INF, INF, None)
                }
            };
            let score = if let Case::Cap { max_ply, .. } = case {
                let qply = if max_ply {
                    0
                } else if qs_mode == 0 {
                    10
                } else {
                    16
                };
                if qs_mode == 0 {
                    quiescence_with_pending(
                        &state,
                        &mut board,
                        alpha,
                        beta,
                        ply,
                        qply,
                        Some(in_check),
                        &child_history,
                        token.pending(),
                    )
                } else {
                    qs2_with_pending(
                        &mut d,
                        &state,
                        &mut board,
                        alpha,
                        beta,
                        ply,
                        qply,
                        &child_history,
                        token.pending(),
                    )
                }
            } else {
                search_with_pending(
                    &mut d,
                    &state,
                    &mut board,
                    alpha,
                    beta,
                    0,
                    ply,
                    false,
                    beta - alpha > 1,
                    &child_history,
                    token.pending(),
                )
            };
            if let Some(expected) = exact_return {
                assert_eq!(score, expected, "{case:?} qs={qs_mode} pass={pass}");
            }
            should_materialize = match case {
                Case::Tt { .. } | Case::Abort | Case::MateDistance | Case::Repetition => false,
                Case::Research => pass != 0,
                Case::Cap { in_check, .. } => qs_mode == 0 || !in_check,
                Case::Evasion => true,
            };
            assert_geometry(&board, &eager_child);
            if enabled != 0 && !should_materialize {
                assert_eq!(board.hkp.values, parent.hkp.values);
                assert_eq!(board.hkp.king, parent.hkp.king);
                assert_eq!(board.hkp.dirty, [true; 2]);
            } else {
                // The eager arm may not have evaluated the child yet;
                // apply a copy so the search's board stays as it was.
                let mut applied = board.clone();
                applied.materialize_hkp();
                assert_eq!(applied.hkp, eager_child.hkp);
            }
            let counts = crate::board::quiet_halfkp_counts();
            assert_eq!(counts.made, u64::from(enabled != 0));
            assert_eq!(
                counts.materialized,
                u64::from(enabled != 0 && should_materialize)
            );
            if matches!(case, Case::Repetition) {
                let outcome = child_history.outcome_at_current_position().unwrap();
                assert_eq!(score, repetition_score(outcome, board.side_to_move, ply));
            }
            if matches!(case, Case::Abort) {
                assert_eq!(score, 0);
            }
            if matches!(case, Case::Cap { in_check: true, .. }) && qs_mode == 1 {
                assert_eq!(score, 0);
            }
            scores.push(score);
        }
        if matches!(case, Case::Evasion) {
            assert!(
                diagnostics.quiescence_calls.load(Ordering::Relaxed) > 1,
                "no eager evasion child was searched"
            );
        }
        assert_eq!(state.budget.should_abort(), matches!(case, Case::Abort));
        let skips = quiet_halfkp_qs_tt_skips();
        let expected_skip =
            u64::from(enabled != 0 && matches!(case, Case::Tt { .. } | Case::Research));
        assert_eq!(skips[qs_mode as usize], expected_skip);
        assert_eq!(skips[(1 - qs_mode) as usize], 0);
        token.undo(&mut board);
        assert_geometry(&board, &parent);
        assert_eq!(board.hkp, parent.hkp);
        let counts = crate::board::quiet_halfkp_counts();
        assert_eq!(
            counts.materialized,
            u64::from(enabled != 0 && should_materialize)
        );
        assert_eq!(counts.applied_undos, counts.materialized);
        assert_eq!(
            counts.unapplied_undos,
            u64::from(enabled != 0 && !should_materialize)
        );
        if let Case::Tt { position, bound } = case {
            eprintln!(
                "quiet halfkp QS TT actual own random11 qs={qs_mode} position={position} bound={bound:?} enabled={enabled} unapplied_tt_returns={} materialized={}",
                skips[qs_mode as usize], counts.materialized
            );
        }
        Arm {
            scores,
            nodes: state.budget.nodes(),
            aborted: state.budget.should_abort(),
            skips,
            calls,
        }
    }
    fn compare(qs_mode: i32, case: Case) -> (usize, [u64; 2]) {
        let a = run_arm(qs_mode, 0, case);
        let b = run_arm(qs_mode, 1, case);
        assert_eq!(
            (&a.scores, a.nodes, a.aborted, a.calls),
            (&b.scores, b.nodes, b.aborted, b.calls),
            "{case:?} qs={qs_mode}"
        );
        assert_eq!(a.skips, [0; 2]);
        (a.calls + b.calls, b.skips)
    }
    let _restore = Restore([p::V2_LAZY_QUIET_HKP(), p::V2_QS(), p::QS_TT()]);
    assert_eq!(p::SEARCH_V2(), 1);
    assert_eq!(p::V2_CONT_ROWS(), 0);
    assert_eq!(p::COOP_PRESTART_CAP(), 0);
    assert_eq!(p::V2_QUIET_TT_STAGE(), 0);
    assert_eq!(p::V2_QUIET_LMP_SKIP(), 0);
    assert_eq!(p::V2_SEE_BOUND_CACHE(), 0);
    assert!(!halfkp::is_active(), "fresh isolated process required");
    if cfg!(feature = "king_relative_b_small") {
        return;
    }
    std::thread::Builder::new().stack_size(16 * 1024 * 1024).spawn(|| {
        halfkp::install_network(HalfKpNetwork::random(11)).unwrap();
        let mut calls = 0;
        let mut returns = [0; 2];
        for qs_mode in [0, 1] {
            let mut cases = Vec::new();
            for position in [0, 1] {
                for bound in [Bound::Exact, Bound::Lower, Bound::Upper] {
                    cases.push(Case::Tt { position, bound });
                }
            }
            cases.push(Case::Research);
            for in_check in [false, true] { cases.push(Case::Cap { in_check, max_ply: false }); }
            if qs_mode == 1 {
                for in_check in [false, true] { cases.push(Case::Cap { in_check, max_ply: true }); }
            }
            cases.extend([Case::Abort, Case::Evasion, Case::MateDistance, Case::Repetition]);
            for case in cases {
                let (n, skipped) = compare(qs_mode, case);
                calls += n;
                for (total, value) in returns.iter_mut().zip(skipped) { *total += value; }
            }
        }
        assert_eq!(calls, 64);
        assert_eq!(returns, [7, 7]);
        eprintln!("quiet halfkp QS prefix total: {calls} completed calls; qs0_unapplied_tt_returns={} qs1_unapplied_tt_returns={}", returns[0], returns[1]);
    }).unwrap().join().unwrap();
}

#[test]
fn quiet_halfkp_edge_is_disabled_and_boolean_by_default() {
    let spec = p::ALL
        .iter()
        .find(|s| s.name == "V2_LAZY_QUIET_HKP")
        .unwrap();
    assert_eq!((spec.default, spec.min, spec.max), (0, 0, 1));
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-global tuning parameters and own synthetic evaluator"]
fn quiet_halfkp_edge_exercises_main_prefix_and_restores_search() {
    use super::super::{SearchConfig, Searcher};
    use crate::halfkp::{self, HalfKpNetwork};
    use crate::tt::Tt;
    struct Restore([i32; 2]);
    impl Drop for Restore {
        fn drop(&mut self) {
            for (name, value) in ["V2_LAZY_QUIET_HKP", "V2_QS"].into_iter().zip(self.0) {
                assert!(p::set(name, value));
            }
        }
    }
    let _restore = Restore([p::V2_LAZY_QUIET_HKP(), p::V2_QS()]);
    assert_eq!(p::SEARCH_V2(), 1);
    assert_eq!(p::V2_QUIET_TT_STAGE(), 0);
    assert_eq!(p::V2_QUIET_LMP_SKIP(), 0);
    assert_eq!(p::V2_SEE_BOUND_CACHE(), 0);
    assert!(!halfkp::is_active(), "run this test in an isolated process");
    std::thread::Builder::new().stack_size(16 * 1024 * 1024).spawn(|| {
        halfkp::install_network(HalfKpNetwork::random(11)).unwrap();
        let mut skipped = 0;
        for qs_mode in [0, 1] {
            assert!(p::set("V2_QS", qs_mode));
            for (position, sfen) in [crate::sfen::STARTPOS_SFEN, "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2"].into_iter().enumerate() {
                let mut baseline = None;
                for enabled in [0, 1] {
                    assert!(p::set("V2_LAZY_QUIET_HKP", enabled));
                    let mut board = Board::from_sfen(sfen).unwrap();
                    board.refresh_acc();
                    let before = (crate::sfen::board_to_sfen(&board), board.hash(), board.acc.clone(), board.hkp.clone());
                    let mut searcher = Searcher::new(Tt::new(4));
                    searcher.set_ybw_split(false);
                    searcher.clear_tt();
                    crate::board::reset_quiet_halfkp_counts();
                    let result = searcher.search(&mut board, SearchConfig { max_depth: if qs_mode == 0 { 8 } else { 6 }, ..SearchConfig::default() });
                    let counts = crate::board::quiet_halfkp_counts();
                    assert!(!result.aborted);
                    assert_eq!((crate::sfen::board_to_sfen(&board), board.hash(), board.acc.clone(), board.hkp.clone()), before);
                    let signature = (result.best_move, result.score, result.pv, result.nodes, result.depth, result.bound, result.completed_bound);
                    if enabled == 0 {
                        assert_eq!(counts.made, 0);
                        assert_eq!(counts.materialized, 0);
                        assert_eq!(counts.unapplied_undos, 0);
                        assert_eq!(counts.applied_undos, 0);
                        baseline = Some(signature);
                    } else {
                        assert!(counts.made > 0, "deferred quiet edge never reached");
                        assert_eq!(counts.made, counts.applied_undos + counts.unapplied_undos);
                        assert_eq!(counts.materialized, counts.applied_undos);
                        assert_eq!(baseline.as_ref().unwrap(), &signature);
                        skipped += counts.unapplied_undos;
                    }
                    eprintln!("quiet halfkp edge actual own HalfKP random11 qs={qs_mode} position={position} enabled={enabled} made={} materialized={} unapplied_undos={} applied_undos={}", counts.made, counts.materialized, counts.unapplied_undos, counts.applied_undos);
                }
            }
        }
        assert!(skipped > 0, "no real search prefix skipped the HalfKP update");
        assert!(p::set("V2_QS", 0));
        let mut baseline = None;
        for enabled in [0, 1] {
            assert!(p::set("V2_LAZY_QUIET_HKP", enabled));
            let mut board = Board::from_sfen(crate::sfen::STARTPOS_SFEN).unwrap();
            board.refresh_acc();
            let before = (crate::sfen::board_to_sfen(&board), board.hash(), board.acc.clone(), board.hkp.clone());
            let mut searcher = Searcher::new(Tt::new(4));
            searcher.set_ybw_split(false);
            searcher.clear_tt();
            crate::board::reset_quiet_halfkp_counts();
            let result = searcher.search(&mut board, SearchConfig { max_depth: 24, node_limit: Some(2000), ..SearchConfig::default() });
            let counts = crate::board::quiet_halfkp_counts();
            assert!(result.aborted);
            assert_eq!(counts.made, counts.applied_undos + counts.unapplied_undos);
            assert_eq!(counts.materialized, counts.applied_undos);
            assert_eq!((crate::sfen::board_to_sfen(&board), board.hash(), board.acc.clone(), board.hkp.clone()), before);
            let signature = (result.best_move, result.score, result.pv, result.nodes, result.depth, result.bound, result.completed_bound);
            if enabled == 0 { baseline = Some(signature); } else { assert!(counts.made > 0); assert_eq!(baseline.as_ref().unwrap(), &signature); }
            eprintln!("quiet halfkp edge abort own HalfKP random11 enabled={enabled} made={} unapplied_undos={}", counts.made, counts.unapplied_undos);
        }
    }).unwrap().join().unwrap();
}

#[test]
fn quiet_tt_stage_is_disabled_and_boolean_by_default() {
    let spec = p::ALL
        .iter()
        .find(|s| s.name == "V2_QUIET_TT_STAGE")
        .unwrap();
    assert_eq!((spec.default, spec.min, spec.max), (0, 0, 1));
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-global tuning parameters"]
fn quiet_tt_stage_selects_only_enabled_legal_quiet_hints() {
    use crate::square::Square;
    struct Restore([i32; 3]);
    impl Drop for Restore {
        fn drop(&mut self) {
            for (name, value) in ["V2_QUIET_TT_STAGE", "V2_STAGE_GEN", "SKIP_NONPROMO"]
                .into_iter()
                .zip(self.0)
            {
                assert!(p::set(name, value));
            }
        }
    }
    let _restore = Restore([
        p::V2_QUIET_TT_STAGE(),
        p::V2_STAGE_GEN(),
        p::SKIP_NONPROMO(),
    ]);
    for enabled in [0, 1] {
        assert!(p::set("V2_QUIET_TT_STAGE", enabled));
        for staged in [0, 1] {
            assert!(p::set("V2_STAGE_GEN", staged));
            for skip in [0, 1, 2] {
                assert!(p::set("SKIP_NONPROMO", skip));
                for (in_check, pv) in [(false, false), (false, true), (true, false), (true, true)] {
                    for (sfen, mv, allowed) in [
                        (
                            "k8/9/9/9/4P4/9/9/9/8K b - 1",
                            Move::normal(
                                Square::from_shogi(5, 5),
                                Square::from_shogi(5, 4),
                                PieceKind::Fu,
                                false,
                            ),
                            true,
                        ),
                        (
                            "k8/9/9/9/9/9/9/9/8K b - 1",
                            Move::normal(
                                Square::from_shogi(5, 5),
                                Square::from_shogi(5, 4),
                                PieceKind::Fu,
                                false,
                            ),
                            false,
                        ),
                        (
                            "k8/9/4P4/9/9/9/9/9/8K b - 1",
                            Move::normal(
                                Square::from_shogi(5, 3),
                                Square::from_shogi(5, 2),
                                PieceKind::Fu,
                                false,
                            ),
                            skip == 0,
                        ),
                        (
                            "k8/9/4P4/9/9/9/9/9/8K b - 1",
                            Move::normal(
                                Square::from_shogi(5, 3),
                                Square::from_shogi(5, 2),
                                PieceKind::Fu,
                                true,
                            ),
                            false,
                        ),
                        (
                            "k8/9/9/4p4/4P4/9/9/9/8K b - 1",
                            Move::normal(
                                Square::from_shogi(5, 5),
                                Square::from_shogi(5, 4),
                                PieceKind::Fu,
                                false,
                            ),
                            false,
                        ),
                        (
                            "k8/9/4L4/9/9/9/9/9/8K b - 1",
                            Move::normal(
                                Square::from_shogi(5, 3),
                                Square::from_shogi(5, 2),
                                PieceKind::Kyou,
                                false,
                            ),
                            skip < 2,
                        ),
                        (
                            "k8/9/9/4S4/9/9/9/9/8K b - 1",
                            Move::normal(
                                Square::from_shogi(5, 4),
                                Square::from_shogi(4, 3),
                                PieceKind::Gin,
                                true,
                            ),
                            true,
                        ),
                        (
                            "k8/9/9/9/4P4/9/9/9/8K b P 1",
                            Move::drop(Square::from_shogi(5, 4), PieceKind::Fu),
                            false,
                        ),
                        (
                            "k8/9/9/9/9/9/9/9/8K b P 1",
                            Move::drop(Square::from_shogi(5, 5), PieceKind::Fu),
                            true,
                        ),
                    ] {
                        let mut board = Board::from_sfen(sfen).unwrap();
                        let expected = (enabled != 0 && staged != 0 && !in_check && !pv && allowed)
                            .then_some(mv);
                        assert_eq!(
                            staged_quiet_tt(&mut board, Some(mv), in_check, pv),
                            expected,
                            "enabled={enabled} staged={staged} skip={skip} in_check={in_check} pv={pv} {sfen}"
                        );
                        assert_eq!(staged_quiet_tt(&mut board, None, in_check, pv), None);
                    }
                }
            }
        }
    }

    // The selector matrix above cannot prove that a real non-PV search
    // reaches the validated tactical generator. Count its cache hits in
    // this test thread only, with a fresh searcher/history for each arm.
    use super::super::{SearchConfig, Searcher};
    use crate::halfkp::{self, HalfKpNetwork};
    use crate::movegen::VALIDATED_TACTICAL_CACHE_HITS;
    use crate::tt::Tt;
    assert_eq!(p::SEARCH_V2(), 1);
    assert_eq!(p::V2_EAGER_LOSING_SORT(), 0);
    assert_eq!(p::V2_QUIET_LMP_SKIP(), 0);
    assert_eq!(p::V2_SEE_BOUND_CACHE(), 0);
    assert!(!halfkp::is_active(), "run this test in an isolated process");
    let original_skip = _restore.0[2];
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            halfkp::install_network(HalfKpNetwork::random(11)).unwrap();
            assert!(halfkp::is_active());
            for sfen in [
                crate::sfen::STARTPOS_SFEN,
                "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2",
            ] {
                let mut baseline = None;
                for enabled in [0, 1] {
                    assert!(p::set("V2_QUIET_TT_STAGE", enabled));
                    assert!(p::set("V2_STAGE_GEN", 1));
                    assert!(p::set("SKIP_NONPROMO", original_skip));
                    let mut board = Board::from_sfen(sfen).unwrap();
                    board.refresh_acc();
                    let before = (
                        crate::sfen::board_to_sfen(&board),
                        board.hash(),
                        board.acc.clone(),
                        board.hkp.clone(),
                    );
                    let mut searcher = Searcher::new(Tt::new(4));
                    searcher.set_ybw_split(false);
                    searcher.clear_tt();
                    VALIDATED_TACTICAL_CACHE_HITS.with(|hits| hits.set(0));
                    let result = searcher.search(
                        &mut board,
                        SearchConfig { max_depth: 8, ..SearchConfig::default() },
                    );
                    let hits = VALIDATED_TACTICAL_CACHE_HITS.with(|hits| hits.get());
                    assert!(!result.aborted, "{sfen} enabled={enabled}");
                    assert_eq!(result.depth, 8);
                    assert_eq!(
                        (crate::sfen::board_to_sfen(&board), board.hash(), board.acc.clone(), board.hkp.clone()),
                        before,
                        "root state changed for enabled={enabled} {sfen}",
                    );
                    let signature = (result.best_move, result.score, result.pv, result.nodes, result.depth);
                    if enabled == 0 {
                        assert_eq!(hits, 0, "disabled arm reused validated constraints");
                        baseline = Some(signature);
                    } else {
                        assert!(hits > 0, "real non-PV validated tactical cache path was not exercised: {sfen}");
                        assert_eq!(baseline.as_ref().unwrap(), &signature, "real search changed: {sfen}");
                    }
                    eprintln!("quiet TT actual own HalfKP depth8 enabled={enabled} cached_tactical_hits={hits}");
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// Independent allocating reference for the original eager split. The
// delayed implementation must compact in place without changing either
// sort input, the bad-list order, the cached exchange, or proof flags.
fn eager_pending_reference(
    board: &Board,
    saved: &[Entry],
    goodcap_div: i32,
    cache_see_bound: bool,
) -> (Vec<Entry>, Vec<Entry>) {
    let classified: Vec<_> = saved[1..]
        .iter()
        .map(|&(key, m, _, _)| {
            let fast = key >= 0 && captures_up(board, m);
            let exact = if fast { i32::MIN } else { see2(board, m) };
            let flags = 4 | if fast && cache_see_bound { 8 } else { 0 };
            (key, m, flags, exact)
        })
        .collect();
    let (mut good, bad): (Vec<_>, Vec<_>) = classified
        .into_iter()
        .partition(|e| e.3 == i32::MIN || e.3 >= -e.0 / goodcap_div.max(1));
    good.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
    good.insert(0, saved[0]);
    (good, bad)
}

#[test]
fn pending_tacticals_match_eager_order_and_see_states_at_boundaries() {
    let mut saw_zero = false;
    let mut saw_all_good = false;
    let mut saw_all_bad = false;
    let mut saw_mixed = false;
    let mut saw_tied_good = false;
    let mut saw_pawn_promotion = false;
    let mut saw_proven = false;
    let mut saw_exact = false;
    for sfen in [
        crate::sfen::STARTPOS_SFEN,
        // Rook captures lose to the gold; pawn captures include both
        // promotion choices and take up, supplying mixed good/bad ties.
        "4k4/3g1g3/3p1p3/3R1P3/9/9/9/9/4K4 b - 1",
        // A non-capturing pawn promotion still belongs to this list.
        "4k4/9/4P4/9/9/9/9/9/4K4 b - 1",
    ] {
        let mut board = Board::from_sfen(sfen).unwrap();
        let legal = generate_legal_moves(&mut board);
        let tt = *legal.iter().find(|&&m| !is_tactical(&board, m)).unwrap();
        let caps: Vec<_> = legal
            .into_iter()
            .filter(|&m| is_tactical(&board, m))
            .collect();
        saw_zero |= caps.is_empty();
        saw_pawn_promotion |= caps
            .iter()
            .any(|m| m.promote && m.piece_kind == PieceKind::Fu && board.piece_at(m.to).is_none());
        let before = (board.hash(), board.acc.clone(), board.hkp.clone());
        for key in [-1_000_000, 0, 1_000_000] {
            for divisor in [1, 16, 64] {
                for cache_bound in [false, true] {
                    let mut pending = vec![(i32::MAX, tt, 0, i32::MIN)];
                    pending.extend(caps.iter().enumerate().map(|(n, &m)| {
                        let varied_key = key
                            + if key == 1_000_000 {
                                (n % 3) as i32 * 100
                            } else {
                                0
                            };
                        (varied_key, m, 4, i32::MIN)
                    }));
                    let expected = eager_pending_reference(&board, &pending, divisor, cache_bound);
                    let mut bad = Vec::new();
                    finish_pending_tacticals(&board, &mut pending, &mut bad, divisor, cache_bound);
                    assert_eq!(
                        (&pending, &bad),
                        (&expected.0, &expected.1),
                        "{sfen} key={key} div={divisor} bound={cache_bound}"
                    );
                    assert_eq!(pending[0], (i32::MAX, tt, 0, i32::MIN));
                    assert_eq!(pending.len() - 1 + bad.len(), caps.len());
                    if !caps.is_empty() {
                        saw_all_good |= bad.is_empty();
                        saw_all_bad |= pending.len() == 1;
                        saw_mixed |= pending.len() > 1 && !bad.is_empty();
                    }
                    saw_tied_good |= pending[1..].windows(2).any(|w| w[0].0 == w[1].0);
                    saw_proven |= pending
                        .iter()
                        .chain(&bad)
                        .any(|e| e.2 & 8 != 0 && e.3 == i32::MIN);
                    saw_exact |= pending.iter().chain(&bad).any(|e| e.3 != i32::MIN);
                }
            }
        }
        assert_eq!((board.hash(), board.acc.clone(), board.hkp.clone()), before);
    }
    assert!(saw_zero && saw_all_good && saw_all_bad && saw_mixed && saw_tied_good);
    assert!(saw_pawn_promotion && saw_proven && saw_exact);
}

#[test]
fn pending_tacticals_keep_pre_child_keys_when_capture_history_changes() {
    let mut board = Board::from_sfen("4k4/3g1g3/3p1p3/3R1P3/9/9/9/9/4K4 b - 1").unwrap();
    let legal = generate_legal_moves(&mut board);
    let tt = *legal.iter().find(|&&m| !is_tactical(&board, m)).unwrap();
    let stm = board.side_to_move;
    let mut d = Data::new();
    d.capt.fill(128);
    let mut pending = vec![(i32::MAX, tt, 0, i32::MIN)];
    pending.extend(
        legal
            .into_iter()
            .filter(|&m| is_tactical(&board, m))
            .map(|m| {
                (
                    4 * victim_value(&board, m) + d.capt_score(&board, stm, m),
                    m,
                    4,
                    i32::MIN,
                )
            }),
    );
    assert!(pending.len() > 1);
    let saved = pending.clone();
    let expected = eager_pending_reference(&board, &saved, 16, true);
    // Model a TT child or same-ply singular search updating capture
    // history. Classification must use the already saved ordering keys;
    // later futility/LMR history consumers must still see this new value.
    d.capt.fill(-4096);
    for &(key, m, _, _) in &saved[1..] {
        assert_ne!(
            key,
            4 * victim_value(&board, m) + d.capt_score(&board, stm, m)
        );
        assert_eq!(d.capt_score(&board, stm, m), -4096);
    }
    let mut bad = Vec::new();
    finish_pending_tacticals(&board, &mut pending, &mut bad, 16, true);
    assert_eq!((pending, bad), expected);
    assert_eq!(d.capt_score(&board, stm, saved[1].1), -4096);
}

#[test]
fn dead_quiet_skip_is_disabled_and_boolean_by_default() {
    let spec = p::ALL
        .iter()
        .find(|s| s.name == "V2_QUIET_LMP_SKIP")
        .unwrap();
    assert_eq!((spec.default, spec.min, spec.max), (0, 0, 1));
}

#[test]
fn dead_quiet_skip_matches_consumed_picker_state() {
    // Use genuine legal quiet moves, then different ordering keys and a
    // checking tag. The reference consumes the ordinary sorted picker;
    // the shortcut must preserve counts used by the later bad tacticals.
    let mut board = Board::startpos();
    let moves = generate_legal_moves(&mut board);
    let quiets = &moves[..4];
    for excluded in [None, Some(quiets[0]), Some(quiets[3])] {
        for count in [0, 1, 4] {
            for limit in [0, count + 1, count + 2] {
                for best in [-MATE_BOUND - 1, -MATE_BOUND, -MATE_BOUND + 1, 0] {
                    for allowed in [false, true] {
                        let fast = dead_quiet_count(quiets, excluded, count, best, allowed, limit);
                        let mut entries: Vec<Entry> = quiets
                            .iter()
                            .enumerate()
                            .map(|(i, &m)| ((i % 2) as i32, m, 1 + u8::from(i == 1), 0))
                            .collect();
                        entries.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
                        let mut ordinary_count = count;
                        let mut ordinary_skip = false;
                        let mut searched = Vec::new();
                        for &(_, m, _, _) in &entries {
                            if Some(m) == excluded {
                                continue;
                            }
                            ordinary_count += 1;
                            if best > -MATE_BOUND {
                                if allowed && ordinary_count >= limit {
                                    ordinary_skip = true;
                                }
                                if ordinary_skip {
                                    continue;
                                }
                            }
                            searched.push(m);
                        }
                        if let Some(n) = fast {
                            assert!(searched.is_empty());
                            assert_eq!(ordinary_count, count + n);
                            assert_eq!(ordinary_skip, n != 0);
                        } else {
                            assert!(!searched.is_empty());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn dead_quiet_skip_empty_excluded_and_existing_skip_boundaries() {
    let mut board = Board::startpos();
    let moves = generate_legal_moves(&mut board);
    let m = moves[0];
    assert_eq!(dead_quiet_count(&[], None, 1, 0, true, 2), Some(0));
    assert_eq!(dead_quiet_count(&[m], Some(m), 1, 0, true, 2), Some(0));
    assert_eq!(dead_quiet_count(&[m], None, 0, 0, true, 2), None);
    assert_eq!(dead_quiet_count(&[m], None, 1, 0, true, 2), Some(1));
    // The optimization is nested in the existing !skip_quiets branch.
    // Already skipped stages must not generate or count missing quiets.
    for enabled in [false, true] {
        for preexisting_skip in [false, true] {
            let mut generated = false;
            let mut count = 1;
            let mut skip = preexisting_skip;
            if !skip {
                generated = true;
                if enabled
                    && let Some(n) = dead_quiet_count(&[m], None, count, 0, true, 2)
                    && n != 0
                {
                    count += n;
                    skip = true;
                }
            }
            assert_eq!(generated, !preexisting_skip);
            assert_eq!(count, if enabled && !preexisting_skip { 2 } else { 1 });
            assert_eq!(skip, preexisting_skip || enabled);
        }
    }
}

#[test]
fn lmr_stat_lazy_preserves_consumed_values_and_skips_unused_reads() {
    use std::cell::Cell;
    for depth in [i32::MIN, -1, 0, 1, 2, 3, i32::MAX] {
        for count in [0, 1, 2, 3, u32::MAX] {
            for value in [i32::MIN, -4500, 0, 3600, i32::MAX] {
                for lazy in [false, true] {
                    let calls = Cell::new(0);
                    let actual = reduction_stat(lazy, depth, count, || {
                        calls.set(calls.get() + 1);
                        value
                    });
                    let consumed = depth >= 2 && count > 1;
                    assert_eq!(calls.get(), usize::from(!lazy || consumed));
                    if !lazy || consumed {
                        assert_eq!(actual, value);
                    } else {
                        assert_eq!(actual, 0);
                    }
                }
            }
        }
    }
    // An unused calculation must not even touch board/history storage.
    for (depth, count) in [(1, 2), (2, 1)] {
        assert_eq!(
            reduction_stat(true, depth, count, || panic!("unused read")),
            0
        );
    }
}

#[cfg(all(feature = "tune", not(feature = "lmr_stat_lazy")))]
#[test]
#[ignore = "run alone: process-global tuning; material only"]
fn lmr_stat_lazy_search_reaches_skipped_and_consumed_paths() {
    use crate::search::{SearchConfig, Searcher};
    use crate::tt::Tt;
    struct Restore(i32);
    impl Drop for Restore {
        fn drop(&mut self) {
            assert!(p::set("V2_LMR_STAT_LAZY", self.0));
        }
    }
    let _restore = Restore(p::V2_LMR_STAT_LAZY());
    assert!(!crate::halfkp::is_active());
    assert!(!crate::nnue::weights_active());
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let mut totals = [[0_u64; 3]; 2];
            for sfen in [crate::sfen::STARTPOS_SFEN, SEE_CAPTURE_FIXTURES[0]] {
                for depth in [2, 3, 6] {
                    let mut results = Vec::new();
                    for enabled in [0, 1] {
                        assert!(p::set("V2_LMR_STAT_LAZY", enabled));
                        let mut board = Board::from_sfen(sfen).unwrap();
                        board.refresh_acc();
                        let before = (
                            crate::sfen::board_to_sfen(&board),
                            board.hash(),
                            board.acc.clone(),
                            board.hkp.clone(),
                        );
                        let searcher = Searcher::new(Tt::new(4));
                        searcher.clear_tt();
                        LMR_STAT_OBSERVER.with(|o| o.set(Some([0; 3])));
                        let value = searcher.search(
                            &mut board,
                            SearchConfig {
                                max_depth: depth,
                                ..SearchConfig::default()
                            },
                        );
                        let counts = LMR_STAT_OBSERVER.with(|o| o.replace(None).unwrap());
                        for (total, count) in totals[enabled as usize].iter_mut().zip(counts) {
                            *total += count;
                        }
                        assert!(!value.aborted);
                        assert_eq!(value.depth, depth);
                        assert_eq!(
                            (
                                crate::sfen::board_to_sfen(&board),
                                board.hash(),
                                board.acc.clone(),
                                board.hkp.clone()
                            ),
                            before
                        );
                        results.push(value);
                    }
                    let (a, b) = (&results[0], &results[1]);
                    assert_eq!(
                        (
                            a.best_move,
                            a.score,
                            &a.pv,
                            a.nodes,
                            a.depth,
                            a.bound,
                            a.completed_bound
                        ),
                        (
                            b.best_move,
                            b.score,
                            &b.pv,
                            b.nodes,
                            b.depth,
                            b.bound,
                            b.completed_bound
                        ),
                        "{sfen} depth={depth}"
                    );
                }
            }
            assert_eq!(totals[0][1..], [0, 0]);
            assert!(totals[1].iter().all(|n| *n > 0));
            assert_eq!(totals[0][0], totals[1].iter().sum::<u64>());
            eprintln!(
                "LMR stat mechanism: 12 completed searches OFF={:?} ON={:?}",
                totals[0], totals[1]
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

const SEE_CAPTURE_FIXTURES: [&str; 3] = [
    "4k4/4g4/4p4/4P4/9/9/9/9/4K4 b - 1",
    "4k4/9/9/9/9/4p4/4P4/9/4K4 w - 1",
    "4k4/4g4/4p4/4R4/9/9/9/9/4K4 b - 1",
];

// A Cargo feature fixes mode ON, so runtime OFF/ON identity belongs only
// to the separate tune process without that feature.
#[cfg(all(feature = "tune", not(feature = "probcut_see_bound")))]
#[test]
#[ignore = "run alone: process-global tuning; material only, no model"]
fn probcut_see_bound_preserves_material_search_and_reaches_comparator() {
    use crate::search::{SearchConfig, Searcher};
    use crate::tt::Tt;
    struct Restore(i32);
    impl Drop for Restore {
        fn drop(&mut self) {
            PC_SEE_OBSERVER.with(|observer| observer.set(None));
            assert!(p::set("V2_PC_SEE_BOUND", self.0));
        }
    }
    let _restore = Restore(p::V2_PC_SEE_BOUND());
    assert!(!crate::halfkp::is_active());
    assert!(!crate::nnue::weights_active());
    assert_eq!(p::V2_SEE_BOUND_CACHE(), 0);
    assert_eq!(p::SEARCH_V2(), 1);
    assert_eq!(p::V2_QS(), 0);
    let spec = p::ALL.iter().find(|s| s.name == "V2_PC_SEE_BOUND").unwrap();
    assert_eq!((spec.default, spec.min, spec.max), (0, 0, 1));
    fn compare() {
        let mut totals = [(0_u64, 0_u64); 2];
        for sfen in std::iter::once(crate::sfen::STARTPOS_SFEN).chain(SEE_CAPTURE_FIXTURES) {
            for depth in [6, 8, 10] {
                let mut results = Vec::new();
                for enabled in [0, 1] {
                    assert!(p::set("V2_PC_SEE_BOUND", enabled));
                    let mut board = Board::from_sfen(sfen).unwrap();
                    board.refresh_acc();
                    let before = (
                        crate::sfen::board_to_sfen(&board),
                        board.hash(),
                        board.acc.clone(),
                        board.hkp.clone(),
                    );
                    // Fixed TT size and no time/node cutoff: complete each
                    // depth, then require the visited node count itself exact.
                    let searcher = Searcher::new(Tt::new(4));
                    searcher.clear_tt();
                    PC_SEE_OBSERVER.with(|observer| observer.set(Some((0, 0))));
                    let result = searcher.search(
                        &mut board,
                        SearchConfig {
                            max_depth: depth,
                            ..SearchConfig::default()
                        },
                    );
                    let observed = PC_SEE_OBSERVER.with(|observer| observer.replace(None).unwrap());
                    totals[enabled as usize].0 += observed.0;
                    totals[enabled as usize].1 += observed.1;
                    assert!(!result.aborted);
                    assert_eq!(result.depth, depth);
                    assert_eq!(
                        (
                            crate::sfen::board_to_sfen(&board),
                            board.hash(),
                            board.acc.clone(),
                            board.hkp.clone()
                        ),
                        before
                    );
                    let mut replay = board.clone();
                    for &mv in &result.pv {
                        assert!(generate_legal_moves(&mut replay).contains(&mv));
                        let _ = replay.do_move(mv);
                    }
                    results.push(result);
                }
                let a = &results[0];
                let b = &results[1];
                assert_eq!(
                    (
                        a.best_move,
                        a.score,
                        a.depth,
                        a.nodes,
                        &a.pv,
                        a.bound,
                        a.completed_bound
                    ),
                    (
                        b.best_move,
                        b.score,
                        b.depth,
                        b.nodes,
                        &b.pv,
                        b.bound,
                        b.completed_bound
                    ),
                    "{sfen} depth={depth}"
                );
            }
        }
        assert!(totals[0].0 > 0 && totals[1].0 > 0);
        assert_eq!(totals[0].1, 0);
        assert_eq!(totals[0].0, totals[1].0);
        assert!(totals[1].1 > 0);
        // Require a natural opportunity, without changing search windows or margins.
        eprintln!(
            "ProbCut material identity: searches=24 depth=6,8,10 comparisons_off={} comparisons_on={} exact_skipped_on={}",
            totals[0].0, totals[1].0, totals[1].1
        );
    }
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(compare)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn probcut_see_bound_keeps_proof_and_exact_evaluation_lazy() {
    use std::cell::Cell;
    #[cfg(not(feature = "tune"))]
    assert_eq!(p::V2_PC_SEE_BOUND(), 0);
    for enabled in [false, true] {
        for threshold in [i32::MIN, -1, 0, 1, i32::MAX] {
            for (proven, exact_value) in [
                (false, -400),
                (false, 0),
                (false, 400),
                (true, 0),
                (true, 400),
            ] {
                let proof_calls = Cell::new(0);
                let exact_calls = Cell::new(0);
                let actual = probcut_see_below(
                    enabled,
                    threshold,
                    || {
                        proof_calls.set(proof_calls.get() + 1);
                        proven
                    },
                    || {
                        exact_calls.set(exact_calls.get() + 1);
                        exact_value
                    },
                );
                assert_eq!(actual, exact_value < threshold);
                assert_eq!(proof_calls.get(), usize::from(enabled && threshold <= 0));
                assert_eq!(
                    exact_calls.get(),
                    usize::from(!(enabled && threshold <= 0 && proven))
                );
            }
        }
    }
    // Both arguments also accept genuinely one-shot, owned closures.
    let proof_payload = Box::new(false);
    let exact_payload = Box::new(-3);
    assert!(probcut_see_below(
        true,
        0,
        move || {
            let proof = *proof_payload;
            drop(proof_payload);
            proof
        },
        move || {
            let exact = *exact_payload;
            drop(exact_payload);
            exact
        }
    ));
}

#[test]
fn probcut_see_bound_matches_exact_legal_captures_without_board_changes() {
    use std::cell::Cell;
    let (mut eliminated, mut promoted, mut zero_bound, mut losing_unknown) = (0, 0, 0, 0);
    for sfen in SEE_CAPTURE_FIXTURES {
        let mut board = Board::from_sfen(sfen).unwrap();
        let hash = board.hash();
        let accumulator = board.acc.clone();
        let hkp = board.hkp.clone();
        for m in generate_legal_captures(&mut board) {
            let exact = see2(&board, m);
            let proven = captures_up(&board, m);
            if proven {
                assert!(exact >= 0, "{m:?}");
                promoted += usize::from(m.promote);
                zero_bound += usize::from(exact == 0);
            } else {
                losing_unknown += usize::from(exact < 0);
            }
            for enabled in [false, true] {
                for threshold in [-2000, -1, 0, 1, 2000, exact - 1, exact, exact + 1] {
                    let proof_calls = Cell::new(0);
                    let exact_calls = Cell::new(0);
                    let actual = probcut_see_below(
                        enabled,
                        threshold,
                        || {
                            proof_calls.set(proof_calls.get() + 1);
                            captures_up(&board, m)
                        },
                        || {
                            exact_calls.set(exact_calls.get() + 1);
                            see2(&board, m)
                        },
                    );
                    assert_eq!(actual, exact < threshold, "{m:?} threshold={threshold}");
                    assert_eq!(proof_calls.get(), usize::from(enabled && threshold <= 0));
                    let skipped = enabled && threshold <= 0 && proven;
                    assert_eq!(exact_calls.get(), usize::from(!skipped));
                    eliminated += usize::from(skipped);
                }
            }
        }
        assert_eq!(board.hash(), hash);
        assert_eq!(board.acc, accumulator);
        assert_eq!(board.hkp, hkp);
    }
    assert!(eliminated > 0);
    assert!(promoted > 0);
    assert!(zero_bound > 0);
    assert!(losing_unknown > 0);
}

#[test]
fn probcut_see_bound_quiet_promotion_and_drop_keep_exact_fallback() {
    use crate::sfen::move_from_usi;
    use std::cell::Cell;
    for usi in ["5b5a+", "P*4e"] {
        let mut board = Board::from_sfen("k8/4P4/9/9/9/9/9/9/4K4 b P 1").unwrap();
        let m = move_from_usi(usi, &board).unwrap();
        assert!(generate_legal_moves(&mut board).contains(&m));
        assert!(!captures_up(&board, m));
        assert!(m.promote || m.from.is_none());
        let exact = see2(&board, m);
        for threshold in [-1, 0, 1, exact - 1, exact, exact + 1] {
            let exact_calls = Cell::new(0);
            let actual = probcut_see_below(
                true,
                threshold,
                || captures_up(&board, m),
                || {
                    exact_calls.set(exact_calls.get() + 1);
                    see2(&board, m)
                },
            );
            assert_eq!(actual, exact < threshold);
            assert_eq!(exact_calls.get(), 1);
        }
    }
}

#[test]
fn see_bound_keeps_unknown_exact_and_positive_thresholds_distinct() {
    use std::cell::Cell;
    for exact_value in [-400, 0, 400] {
        for threshold in [-500, -1, 0, 1, 500] {
            for (cached, proven) in [(i32::MIN, false), (exact_value, false), (exact_value, true)] {
                let calls = Cell::new(0);
                let result = see_below(cached, proven, threshold, || {
                    calls.set(calls.get() + 1);
                    exact_value
                });
                assert_eq!(result, exact_value < threshold);
                assert_eq!(calls.get(), usize::from(cached == i32::MIN));
            }
        }
    }
    // A non-negative lower bound is not zero: a positive threshold may
    // lie on either side of the exact exchange, so both must be queried.
    for exact_value in [0, 400] {
        for threshold in [-1, 0, 1, 500] {
            let calls = Cell::new(0);
            let result = see_below(i32::MIN, true, threshold, || {
                calls.set(calls.get() + 1);
                exact_value
            });
            assert_eq!(result, exact_value < threshold);
            assert_eq!(calls.get(), usize::from(threshold > 0));
        }
    }
}

#[test]
fn see_bound_matches_exact_legal_capture_corpus_and_eliminates_calls() {
    use std::cell::Cell;
    let mut eliminated = 0;
    let mut promoted = 0;
    let mut zero_bound = 0;
    let mut losing_unknown = 0;
    let mut check_position = |board: &mut Board| {
        let hash = board.hash();
        let accumulator = board.acc.clone();
        let hkp = board.hkp.clone();
        for m in generate_legal_captures(board) {
            let exact = see2(board, m);
            // A zero/non-negative ordering key exercises the same proof
            // precondition as fast tactical classification, promotions
            // included. Unknown/TT entries never carry this proof.
            let proven = captures_up(board, m);
            if proven {
                assert!(exact >= 0, "{m:?}");
                promoted += usize::from(m.promote);
                zero_bound += usize::from(exact == 0);
            } else {
                losing_unknown += usize::from(exact < 0);
            }
            for threshold in [-2000, -1, 0, 1, 2000, exact - 1, exact, exact + 1] {
                let calls = Cell::new(0);
                let actual = see_below(i32::MIN, proven, threshold, || {
                    calls.set(calls.get() + 1);
                    see2(board, m)
                });
                assert_eq!(actual, exact < threshold, "{m:?} threshold={threshold}");
                assert_eq!(calls.get(), usize::from(!proven || threshold > 0));
                eliminated += 1 - calls.get();
                // An already computed exact value is reused even if the
                // proof flag is present and the threshold is positive.
                assert_eq!(
                    see_below(exact, proven, threshold, || panic!("cached SEE recomputed")),
                    exact < threshold,
                );
            }
        }
        assert_eq!(board.hash(), hash);
        assert_eq!(board.acc, accumulator);
        assert_eq!(board.hkp, hkp);
    };
    for sfen in SEE_CAPTURE_FIXTURES {
        check_position(&mut Board::from_sfen(sfen).unwrap());
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..4 {
        let mut board = Board::startpos();
        for _ in 0..64 {
            check_position(&mut board);
            let moves = generate_legal_moves(&mut board);
            if moves.is_empty() {
                break;
            }
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let _ = board.do_move(moves[(seed as usize) % moves.len()]);
        }
    }
    assert!(eliminated > 0);
    assert!(promoted > 0);
    assert!(zero_bound > 0);
    assert!(losing_unknown > 0);
}

fn diagnostic_state() -> (Arc<SearchState>, Arc<super::super::SearchDiagnostics>) {
    use super::super::{Budget, CountermoveTable, KillerTable, PruningConfig, SearchDiagnostics};
    use crate::tt::Tt;
    use std::sync::atomic::AtomicBool;
    let diagnostics = Arc::new(SearchDiagnostics::counters_only());
    let state = Arc::new(SearchState {
        tt: Tt::new(4),
        budget: Arc::new(Budget::new(
            None,
            Some(10_000),
            Arc::new(AtomicBool::new(false)),
        )),
        killers: KillerTable::new(),
        history: Arc::new(HistoryTable::new()),
        countermoves: Arc::new(CountermoveTable::new()),
        diagnostics: Some(diagnostics.clone()),
        eval_cache: None,
        pruning: PruningConfig::default(),
        retirement: None,
    });
    (state, diagnostics)
}

#[test]
fn nmp_pv_tracking_resets_per_invocation_without_tt_aging() {
    let (first, _) = diagnostic_state();
    with_data(&first, |d| assert!(d.nmp_pv.remember(42, 10)));
    with_data(&first, |d| {
        assert_eq!(d.nmp_pv.positions.get(&42), Some(&10))
    });
    let (mut second, _) = diagnostic_state();
    let next = Arc::get_mut(&mut second).unwrap();
    next.history = first.history.clone();
    next.tt = first.tt.clone();
    assert_eq!(first.tt.search_count(), second.tt.search_count());
    with_data(&second, |d| assert_eq!(d.nmp_pv.pv_return(42), None));
}

fn forced_null_probe(ancestor_signal: bool) -> NmpSnapshot {
    forced_null_probe_with_pruning(ancestor_signal, super::super::PruningConfig::default())
}

fn forced_null_probe_with_pruning(
    ancestor_signal: bool,
    pruning: super::super::PruningConfig,
) -> NmpSnapshot {
    use crate::sfen::PositionHistory;
    let (mut state, diagnostics) = diagnostic_state();
    Arc::get_mut(&mut state).unwrap().pruning = pruning;
    let mut board = Board::startpos();
    let previous = generate_legal_moves(&mut board)[0];
    let _ = board.do_move(previous);
    let hash = board.hash();
    let accumulator = board.acc.clone();
    let history = PositionHistory::initial(hash);
    let mut d = Data::new();
    d.red = reduction_table(p::V2_RED_SCALE());
    let ply = 4;
    let i = OFF + ply as usize;
    d.ss[i - 1].mv = Some(previous);
    if ancestor_signal {
        d.ss[i - 2].nmp_hash = Some(123);
        d.ss[i - 2].prior_nmp_fail_high = 1;
    }
    // Depth bypasses reverse futility; this deliberately low beta forces
    // a usable null fail-high and the deep verified-NMP path.
    let score = search(
        &mut d,
        &state,
        &mut board,
        -10_001,
        -10_000,
        20,
        ply,
        true,
        false,
        &SearchHistory::root(&history),
    );
    assert!(score >= -10_000);
    assert_eq!(board.hash(), hash);
    assert_eq!(board.acc, accumulator);
    diagnostics.nmp_snapshot()
}

#[test]
fn v2_null_move_switch_controls_real_probe_with_lmr_on_and_off() {
    assert_eq!(p::SEARCH_V2(), 1);
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            for late_move_reduction in [true, false] {
                for null_move in [true, false] {
                    let nmp = forced_null_probe_with_pruning(
                        false,
                        super::super::PruningConfig {
                            null_move,
                            late_move_reduction,
                            ybw_split: false,
                        },
                    );
                    assert_eq!(nmp.attempts, u64::from(null_move));
                    assert_eq!(nmp.verification_attempts, u64::from(null_move));
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn v2_lmr_switch_controls_real_search_with_null_move_on_and_off() {
    assert_eq!(p::SEARCH_V2(), 1);
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            use super::super::Budget;
            use crate::sfen::PositionHistory;
            use std::sync::atomic::AtomicBool;
            for null_move in [true, false] {
                for late_move_reduction in [true, false] {
                    let (mut state, diagnostics) = diagnostic_state();
                    let inner = Arc::get_mut(&mut state).unwrap();
                    inner.pruning = super::super::PruningConfig {
                        null_move,
                        late_move_reduction,
                        ybw_split: false,
                    };
                    inner.budget = Arc::new(Budget::new(
                        None,
                        Some(100_000),
                        Arc::new(AtomicBool::new(false)),
                    ));
                    let mut board =
                        Board::from_sfen("4k4/9/ppppppppp/9/9/9/PPPPPPPPP/9/4K4 b - 1").unwrap();
                    let hash = board.hash();
                    let accumulator = board.acc.clone();
                    let hkp = board.hkp.clone();
                    let game = PositionHistory::initial(hash);
                    let mut d = Data::new();
                    d.red = reduction_table(p::V2_RED_SCALE());
                    FALLBACK_DEPTH_OBSERVER.with(|observer| observer.set(Some([0; 2])));
                    // A quiet material position searched above its score
                    // visits later moves at a cut node. A full-window PV
                    // probe can legitimately apply no LMR at this depth.
                    let score = search(
                        &mut d,
                        &state,
                        &mut board,
                        200,
                        201,
                        6,
                        1,
                        true,
                        false,
                        &SearchHistory::root(&game),
                    );
                    let fallback =
                        FALLBACK_DEPTH_OBSERVER.with(|observer| observer.replace(None).unwrap());
                    assert!(
                        !state.budget.should_abort(),
                        "fixture exceeded its node cap"
                    );
                    assert!(!is_decisive(score));
                    let reduced = diagnostics.research_counts()[0];
                    if late_move_reduction {
                        assert!(reduced > 0, "fixture must exercise V2 LMR");
                    } else {
                        assert_eq!(reduced, 0);
                        assert!(fallback[0] > 0, "fixture must enter fallback probes");
                        assert_eq!(fallback[1], 0, "fallback probes must keep full depth");
                    }
                    if !null_move {
                        assert_eq!(diagnostics.nmp_snapshot().attempts, 0);
                    }
                    // A null-window fail-low may store an upper bound with
                    // no move. Check an exact PV using a separate, fresh
                    // full-window search with the same pruning switches.
                    assert!(score <= 200);
                    let info =
                        super::super::Searcher::with_pruning(crate::tt::Tt::new(4), state.pruning)
                            .search(
                                &mut board,
                                super::super::SearchConfig {
                                    max_depth: 3,
                                    node_limit: Some(10_000),
                                    ..super::super::SearchConfig::default()
                                },
                            );
                    assert!(!info.aborted);
                    assert_eq!(info.depth, 3);
                    assert!(!info.pv.is_empty());
                    assert_eq!(info.best_move, info.pv.first().copied());
                    let mut replay = board.clone();
                    for mv in info.pv {
                        assert!(generate_legal_moves(&mut replay).contains(&mv));
                        let _ = replay.do_move(mv);
                    }
                    assert_eq!(board.hash(), hash);
                    assert_eq!(board.acc, accumulator);
                    assert_eq!(board.hkp, hkp);
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn nmp_null_and_verification_counters_follow_real_search() {
    let nmp = std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| forced_null_probe(false))
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(nmp.attempts, 1);
    assert_eq!(nmp.fail_high, 1);
    assert_eq!(nmp.verification_attempts, 1);
    assert_eq!(nmp.verification_successes, 1);
    assert_eq!(nmp.verification_overturns, 0);
    assert_eq!(nmp.prior_reductions, 0);
}

#[test]
fn nmp_observer_preserves_fixed_depth_search_and_root_board() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            use super::super::{SearchConfig, SearchDiagnostics, Searcher};
            use crate::tt::Tt;
            for sfen in [
                crate::sfen::STARTPOS_SFEN,
                "lnsgkgsnl/1r5b1/ppppppppp/9/4P4/9/PPPP1PPPP/1B5R1/LNSGKGSNL w - 2",
                "k8/9/4p4/4P4/4R4/9/9/9/8K b P 1",
            ] {
                let mut plain_board = Board::from_sfen(sfen).unwrap();
                let mut observed_board = plain_board.clone();
                let root_hash = plain_board.hash();
                let config = SearchConfig {
                    max_depth: 6,
                    ..SearchConfig::default()
                };
                let plain = Searcher::new(Tt::new(4)).search(&mut plain_board, config);
                let counters = Arc::new(SearchDiagnostics::counters_only());
                let observed = Searcher::with_diagnostics(Tt::new(4), counters.clone())
                    .search(&mut observed_board, config);
                assert_eq!(
                    (
                        plain.best_move,
                        plain.score,
                        plain.depth,
                        plain.nodes,
                        plain.pv
                    ),
                    (
                        observed.best_move,
                        observed.score,
                        observed.depth,
                        observed.nodes,
                        observed.pv
                    )
                );
                assert_eq!(plain_board.hash(), root_hash);
                assert_eq!(observed_board.hash(), root_hash);
                assert_eq!(plain_board.acc, observed_board.acc);
                let nmp = counters.nmp_snapshot();
                assert!(nmp.fail_high <= nmp.attempts);
                assert!(nmp.verification_attempts <= nmp.fail_high);
                assert_eq!(
                    nmp.verification_attempts,
                    nmp.verification_successes + nmp.verification_overturns
                );
                assert_eq!(nmp.prior_reductions, 0);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-wide tuning parameter"]
fn tuned_nmp_prior_restores_board_and_returns_legal_move() {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            assert!(p::set("V2_NMP_PRIOR", 0));
        }
    }
    let _restore = Restore;
    assert!(p::set("V2_NMP_PRIOR", 1));
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            use super::super::{SearchConfig, SearchDiagnostics, Searcher};
            use crate::tt::Tt;
            let mut board = Board::startpos();
            let root_hash = board.hash();
            let accumulator = board.acc.clone();
            let legal = generate_legal_moves(&mut board);
            let counters = Arc::new(SearchDiagnostics::counters_only());
            let result = Searcher::with_diagnostics(Tt::new(4), counters.clone()).search(
                &mut board,
                SearchConfig {
                    max_depth: 10,
                    node_limit: Some(100_000),
                    ..SearchConfig::default()
                },
            );
            assert!(legal.contains(&result.best_move.unwrap()));
            assert_eq!(board.hash(), root_hash);
            assert_eq!(board.acc, accumulator);
            let nmp = counters.nmp_snapshot();
            assert!(nmp.prior_reductions <= nmp.attempts);
            let forced = forced_null_probe(true);
            assert_eq!(forced.prior_reductions, 1);
            assert!(forced.fail_high > 0);
            assert!(forced.verification_successes > 0);
            eprintln!(
                "prior NMP attempts={} fail_high={} corrections={}",
                nmp.attempts, nmp.fail_high, nmp.prior_reductions
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn nmp_prior_is_bounded_and_rejects_sensitive_positions() {
    let board = Board::startpos();
    assert_eq!(prior_nmp_reduction(&board, false, 500, 100, 10, 3), 1);
    assert_eq!(prior_nmp_reduction(&board, false, 500, 100, 10, 0), 0);
    assert_eq!(prior_nmp_reduction(&board, true, 500, 100, 10, 3), 0);
    assert_eq!(
        prior_nmp_reduction(&board, false, MATE_BOUND, 100, 10, 3),
        0
    );
    assert_eq!(
        prior_nmp_reduction(&board, false, 500, -MATE_BOUND, 10, 3),
        0
    );
    assert_eq!(prior_nmp_reduction(&board, false, 500, 100, 5, 3), 0);
    let sparse = Board::from_sfen("k8/9/9/9/4p4/9/4R4/9/8K b - 1").unwrap();
    assert_eq!(prior_nmp_reduction(&sparse, false, 500, 100, 10, 3), 0);
    let pawn_only = Board::from_sfen("k8/ppppppppp/9/9/9/9/PPPPPPPPP/9/8K b - 1").unwrap();
    assert_eq!(prior_nmp_reduction(&pawn_only, false, 500, 100, 10, 3), 0);
    let mut frame = Frame::EMPTY;
    update_prior_nmp(&mut frame, 10);
    frame.prior_nmp_fail_high = 3;
    update_prior_nmp(&mut frame, 10);
    assert_eq!(frame.prior_nmp_fail_high, 3);
    update_prior_nmp(&mut frame, 11);
    assert_eq!(
        frame.prior_nmp_fail_high, 0,
        "another sibling loses the signal"
    );
}

#[test]
fn nmp_pv_tracking_is_exact_bounded_and_consumed_once() {
    let mut tracker = NmpPvTracker::default();
    assert!(tracker.remember(0, 6));
    assert_eq!(tracker.pv_return(1), None);
    assert_eq!(tracker.pv_return(0), Some(6));
    assert_eq!(tracker.pv_return(0), None);
    for hash in 0..NMP_PV_TRACK_CAPACITY as u64 {
        assert!(tracker.remember(hash, 6));
    }
    assert!(!tracker.remember(u64::MAX, 10));
    assert!(tracker.remember(0, 12));
    assert_eq!(tracker.pv_return(0), Some(12));
    assert!(tracker.remember(u64::MAX, 10));
    tracker.clear();
    assert_eq!(tracker.pv_return(u64::MAX), None);
}

#[test]
fn nmp_snapshot_totals_match_depth_counters() {
    let diagnostics = NmpDiagnostics::default();
    for event in [
        NmpEvent::Attempt,
        NmpEvent::FailHigh,
        NmpEvent::VerificationAttempt,
        NmpEvent::VerificationSuccess,
        NmpEvent::VerificationOverturn,
        NmpEvent::PvReturn,
        NmpEvent::TrackingOverflow,
    ] {
        diagnostics.record(6, event);
        diagnostics.record(64, event);
    }
    let snapshot = diagnostics.snapshot();
    assert_eq!(snapshot.by_depth[6], [1; 7]);
    assert_eq!(snapshot.by_depth[31], [1; 7]);
    assert_eq!(
        [
            snapshot.attempts,
            snapshot.fail_high,
            snapshot.verification_attempts,
            snapshot.verification_successes,
            snapshot.verification_overturns,
            snapshot.pv_returns,
            snapshot.tracking_overflow
        ],
        [2; 7]
    );
}

#[test]
fn reduction_and_history_helpers_cover_split_tables_and_aging() {
    let table = reduction_table(p::V2_RED_SCALE());
    assert!(base_reduction(&table, false, 100, 300) >= base_reduction(&table, true, 100, 300));
    assert_eq!(lmp_limit(2, false), lmp_limit(2, true) / 2);

    let mut data = Data::new();
    let i = OFF + 6;
    let pt = 3;
    data.cont_split = 1;
    data.cont.resize(4 * PT_NB * PT_NB, 0);
    data.ss[i - 1].pt = 1;
    data.ss[i - 1].in_check = true;
    data.ss[i - 1].capture = true;
    let split_index = data.cont_index(&data.ss[i - 1], pt);
    assert!(split_index >= 3 * PT_NB * PT_NB);
    data.cont[split_index] = 16;
    assert_eq!(data.cont_at(i, 1, pt), 16);
    assert_eq!(data.cont_at(i, 2, pt), 0);
    assert_eq!(data.cont_score(i, pt), 16);

    data.ss[i].in_check = true;
    data.update_cont(i, pt, 1_024);
    assert!(data.cont[split_index] > 16);

    let mut board = Board::startpos();
    let quiet = generate_legal_moves(&mut board)
        .into_iter()
        .find(|m| board.piece_at(m.to).is_none())
        .expect("start position has a quiet move");
    data.update_quiet(i, 0, board.side_to_move, quiet, 0, 512);
    assert_ne!(data.main[ft_key(board.side_to_move, quiet)], 0);
    assert_ne!(data.low[ft_key(board.side_to_move, quiet)], 0);

    let mut capture_board = Board::from_sfen("k8/9/9/9/4p4/9/4R4/9/8K b - 1").unwrap();
    let capture = generate_legal_captures(&mut capture_board)[0];
    assert_eq!(data.capt_score(&capture_board, Color::Black, capture), 0);
    data.update_capture(&capture_board, Color::Black, capture, 256);
    assert!(data.capt_score(&capture_board, Color::Black, capture) > 0);

    data.main[0] = 16;
    data.corr_cont[0] = 16;
    data.age(8);
    assert_eq!(data.main[0], 8);
    // Evaluation-correction history is deliberately cleared rather than
    // aged by `age`; `clear` must reset both families.
    data.clear();
    assert_eq!(data.main[0], 0);
    assert_eq!(data.corr_cont[0], 0);
}

#[test]
fn pv_quiet_protection_is_disabled_and_boolean_by_default() {
    let spec = p::ALL.iter().find(|spec| spec.name == "V2_PVQ").unwrap();
    assert_eq!((spec.default, spec.min, spec.max), (0, 0, 1));
}

#[cfg(feature = "tune")]
#[test]
fn pvq_shadow_reports_only_first_off_rejection() {
    use pvq_test_observer::{Rejection, first_rejection};
    assert_eq!(
        first_rejection(
            true,
            || panic!("history already rejected"),
            || panic!("history already rejected")
        ),
        Some(Rejection::History)
    );
    assert_eq!(
        first_rejection(false, || true, || panic!("futility already rejected")),
        Some(Rejection::Futility)
    );
    assert_eq!(
        first_rejection(false, || false, || true),
        Some(Rejection::See)
    );
    assert_eq!(first_rejection(false, || false, || false), None);
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-global tuning and cfg(test) PV quiet observations"]
fn tuned_pvq_exposure_isolated() {
    use crate::search::{SearchBound, SearchConfig, SearchInfo, Searcher};
    use crate::square::Square;
    use crate::tt::Tt;

    struct Restore {
        parameter: i32,
        observer: bool,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            assert!(p::set("V2_PVQ", self.parameter));
            pvq_test_observer::ACTIVE.store(self.observer, Ordering::Relaxed);
            pvq_test_observer::reset();
        }
    }
    fn check_restoration_and_pv(board: &mut Board, initial: &Board, info: &SearchInfo) {
        assert_eq!(board.hash(), initial.hash());
        assert_eq!(board.acc, initial.acc);
        assert_eq!(board.side_to_move, initial.side_to_move);
        assert_eq!(board.ply, initial.ply);
        for color in [Color::Black, Color::White] {
            assert_eq!(board.hand(color), initial.hand(color));
        }
        for index in 0..Square::NUM as u8 {
            let square = Square::from_index(index);
            assert_eq!(board.piece_at(square), initial.piece_at(square));
        }
        assert!(!info.aborted);
        assert_eq!(info.abort_reason, "none");
        assert_eq!(info.best_move, info.pv.first().copied());
        assert!(!info.pv.is_empty());
        let mut replay = initial.clone();
        for &mv in &info.pv {
            assert!(generate_legal_moves(&mut replay).contains(&mv));
            replay.do_move(mv);
        }
        assert!(generate_legal_moves(board).contains(&info.best_move.unwrap()));
    }
    type Signature = (
        Option<Move>,
        i32,
        u32,
        u64,
        SearchBound,
        SearchBound,
        bool,
        &'static str,
        Vec<Move>,
    );
    fn signature(info: &SearchInfo) -> Signature {
        (
            info.best_move,
            info.score,
            info.depth,
            info.nodes,
            info.bound,
            info.completed_bound,
            info.aborted,
            info.abort_reason,
            info.pv.clone(),
        )
    }

    assert!(
        !crate::halfkp::is_active() && !crate::nnue::weights_active(),
        "material-only isolated process required"
    );
    assert_eq!(p::V2_PVQ(), 0, "start from the declared default");
    assert_eq!(p::SEARCH_V2(), 1);
    assert_eq!(p::V2_ROOT(), 1);
    assert_eq!(p::V2_LMP_NODES(), 0);
    assert_eq!(p::V2_SHAPE(), 0);
    assert_eq!(p::V2_SORT(), 0);
    let _restore = Restore {
        parameter: p::V2_PVQ(),
        observer: pvq_test_observer::ACTIVE.swap(false, Ordering::Relaxed),
    };
    assert!(!_restore.observer, "one isolated observer owner required");
    let corpus: Vec<_> = include_str!("fixtures/fh_blend_diagnostic.sfen")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    assert_eq!(corpus.len(), 20, "retain the complete development corpus");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(super::super::RECURSIVE_SEARCH_STACK_BYTES)
        .build()
        .unwrap();
    let config = SearchConfig {
        max_depth: 6,
        ..SearchConfig::default()
    };
    let mut total = pvq_test_observer::Snapshot::default();
    let mut cases = 0;
    for (position, sfen) in corpus.iter().enumerate() {
        let mut controls = [None, None];
        for (enabled, observed) in [(0, false), (0, true), (1, false), (1, true)] {
            assert!(p::set("V2_PVQ", enabled));
            pvq_test_observer::ACTIVE.store(observed, Ordering::Relaxed);
            pvq_test_observer::reset();
            let mut board = Board::from_sfen(sfen).unwrap();
            let initial = board.clone();
            let info = pool.install(|| Searcher::new(Tt::new(64)).search(&mut board, config));
            let sample = pvq_test_observer::snapshot();
            check_restoration_and_pv(&mut board, &initial, &info);
            assert!(info.depth <= 6, "retain valid early completions");
            assert_eq!(sample.candidates, sample.rescued() + sample.retained);
            if !observed || enabled == 0 {
                assert_eq!(sample, pvq_test_observer::Snapshot::default());
            }
            if observed {
                assert_eq!(
                    controls[enabled as usize].as_ref().unwrap(),
                    &signature(&info),
                    "observer must preserve full signature at position {position}, enabled={enabled}"
                );
            } else {
                controls[enabled as usize] = Some(signature(&info));
            }
            if enabled != 0 && observed {
                total.candidates += sample.candidates;
                total.history += sample.history;
                total.futility += sample.futility;
                total.see += sample.see;
                total.retained += sample.retained;
            }
            eprintln!(
                "PVQ_TEST case threads=1 position={position} enabled={enabled} observed={observed} requested_depth=6 completed_depth={} nodes={} hash_mb=64 candidates={} history={} futility={} see={} rescued={} retained={}",
                info.depth,
                info.nodes,
                sample.candidates,
                sample.history,
                sample.futility,
                sample.see,
                sample.rescued(),
                sample.retained
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 80);
    assert!(
        total.candidates > 0,
        "ON must reach the actual PV quiet bypass"
    );
    assert!(
        total.rescued() > 0,
        "ON must retain actual candidates OFF would prune"
    );
    assert_eq!(total.candidates, total.rescued() + total.retained);
    eprintln!(
        "PVQ_TEST total threads=1 cases={cases} control_off_cases=20 observed_off_cases=20 control_on_cases=20 observed_on_cases=20 candidates={} history={} futility={} see={} rescued={} retained={}",
        total.candidates,
        total.history,
        total.futility,
        total.see,
        total.rescued(),
        total.retained
    );

    // Root mate-in-one bypasses ordinary interior pruning. This checks
    // the root result contract, not a general internal mate-score guard.
    let mut mate_results = Vec::new();
    for enabled in [0, 1] {
        assert!(p::set("V2_PVQ", enabled));
        pvq_test_observer::ACTIVE.store(true, Ordering::Relaxed);
        pvq_test_observer::reset();
        let mut board = Board::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
        let initial = board.clone();
        let info = pool.install(|| Searcher::new(Tt::new(64)).search(&mut board, config));
        let sample = pvq_test_observer::snapshot();
        check_restoration_and_pv(&mut board, &initial, &info);
        assert!(is_decisive(info.score));
        assert_eq!(sample, pvq_test_observer::Snapshot::default());
        eprintln!(
            "PVQ_TEST mate_bypass enabled={enabled} score={} depth={} candidates={}",
            info.score, info.depth, sample.candidates
        );
        mate_results.push(signature(&info));
    }
    assert_eq!(mate_results[0], mate_results[1]);
}

#[test]
fn fail_high_blend_is_disabled_and_boolean_by_default() {
    let spec = p::ALL
        .iter()
        .find(|spec| spec.name == "V2_FH_BLEND")
        .unwrap();
    assert_eq!((spec.default, spec.min, spec.max), (0, 0, 1));
}

#[cfg(feature = "tune")]
#[test]
#[ignore = "run alone: process-global tuning and cfg(test) fail-high observations"]
fn tuned_fail_high_blend_exercises_real_branch_and_restores_search() {
    use crate::lazy_smp::LazySmpSearcher;
    use crate::search::{SearchConfig, Searcher};
    use crate::tt::Tt;

    struct RestoreParams(Vec<(&'static str, i32)>);
    impl Drop for RestoreParams {
        fn drop(&mut self) {
            for &(name, value) in &self.0 {
                assert!(p::set(name, value));
            }
        }
    }
    struct RestoreObserver(bool);
    impl Drop for RestoreObserver {
        fn drop(&mut self) {
            fh_blend_test_observer::ACTIVE.store(self.0, Ordering::Relaxed);
            fh_blend_test_observer::reset();
        }
    }
    assert!(
        !crate::halfkp::is_active() && !crate::nnue::weights_active(),
        "material-only isolated process required"
    );
    let settings = [
        ("V2_FH_BLEND", p::V2_FH_BLEND(), 0),
        ("SEARCH_V2", p::SEARCH_V2(), 1),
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
    let previous_observer = fh_blend_test_observer::ACTIVE.swap(true, Ordering::Relaxed);
    let _restore_observer = RestoreObserver(previous_observer);
    assert!(!previous_observer, "one isolated observer owner required");

    let corpus: Vec<_> = include_str!("fixtures/fh_blend_diagnostic.sfen")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    assert_eq!(corpus.len(), 20, "retain the complete development corpus");
    let config = SearchConfig {
        max_depth: 6,
        ..SearchConfig::default()
    };
    let mut cases = 0;
    for workers in [1, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .stack_size(super::super::RECURSIVE_SEARCH_STACK_BYTES)
            .build()
            .unwrap();
        let mut applied = 0;
        let mut changed = 0;
        let mut negative_beta = 0;
        let mut negative_window = 0;
        let mut negative_changed = 0;
        let mut thread_cases = 0;
        for (position, sfen) in corpus.iter().enumerate() {
            for enabled in [0, 1] {
                assert!(p::set("V2_FH_BLEND", enabled));
                fh_blend_test_observer::reset();
                let mut board = Board::from_sfen(sfen).unwrap();
                let hash = board.hash();
                let accumulator = board.acc.clone();
                let root_moves = generate_legal_moves(&mut board);
                // This direct Lazy SMP entry never invokes speculative search
                // (SpecTopN=0); flags15 retain the existing baseline policy.
                let searcher =
                    LazySmpSearcher::with_flags_and_hash_mb(Tt::new(64), workers, 15, 64);
                let info = pool.install(|| searcher.search(&board, config));
                let sample = fh_blend_test_observer::snapshot();
                assert_eq!(info.workers, workers);
                assert_eq!(info.worker_results.len(), workers);
                // Keep legal early terminal/mate completions and rows
                // with no observed transform; max_depth is a request.
                assert!(info.worker_results[0].depth <= 6);
                assert!(info.result.depth <= 7);
                assert!(root_moves.contains(&info.result.best_move.unwrap()));
                assert_eq!(board.hash(), hash);
                assert_eq!(board.acc, accumulator);
                let mut replay = board.clone();
                for &mv in &info.result.pv {
                    assert!(
                        generate_legal_moves(&mut replay).contains(&mv),
                        "illegal PV: threads={workers} position={position} enabled={enabled}"
                    );
                    replay.do_move(mv);
                }
                assert!(!info.result.pv.is_empty());
                assert!(
                    info.worker_results
                        .iter()
                        .all(|worker| worker.best_move.is_none_or(|mv| root_moves.contains(&mv)))
                );
                assert!(sample.changed <= sample.applied && sample.applied == sample.eligible);
                assert!(
                    sample.negative_changed <= sample.negative_beta
                        && sample.negative_window <= sample.negative_beta
                );
                if enabled == 0 {
                    assert_eq!(sample, fh_blend_test_observer::Snapshot::default());
                } else {
                    applied += sample.applied;
                    changed += sample.changed;
                    negative_beta += sample.negative_beta;
                    negative_window += sample.negative_window;
                    negative_changed += sample.negative_changed;
                }
                eprintln!(
                    "FH_BLEND_TEST case threads={workers} position={position} enabled={enabled} requested_depth=6 completed_depth={} nodes={} participants={} hash_mb=64 lazy_flags=15 spec_top_n=0 samples={} eligible={} applied={} changed={} negative_beta={} negative_window={} negative_changed={} decisive_guard_rejections={}",
                    info.result.depth,
                    info.total_nodes,
                    info.workers,
                    sample.samples,
                    sample.eligible,
                    sample.applied,
                    sample.changed,
                    sample.negative_beta,
                    sample.negative_window,
                    sample.negative_changed,
                    sample.decisive_guard_rejections
                );
                cases += 1;
                thread_cases += 1;
            }
        }
        assert_eq!(thread_cases, 40, "include every zero-activity row");
        assert!(applied > 0, "ON must reach the actual branch at {workers}T");
        assert!(
            changed > 0,
            "ON must change actual returned scores at {workers}T"
        );
        eprintln!(
            "FH_BLEND_TEST total threads={workers} cases={thread_cases} off_cases=20 on_cases=20 applied={applied} changed={changed} negative_beta={negative_beta} negative_window={negative_window} negative_changed={negative_changed}"
        );
        if workers == 1 {
            // A mate-in-one root bypasses the ordinary V2 fail-high tail.
            // The opt-in must preserve its decisive score and legal PV.
            let mut mate_results = Vec::new();
            for enabled in [0, 1] {
                assert!(p::set("V2_FH_BLEND", enabled));
                fh_blend_test_observer::reset();
                let mut board = Board::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
                let hash = board.hash();
                let accumulator = board.acc.clone();
                let info = pool.install(|| Searcher::new(Tt::new(64)).search(&mut board, config));
                let sample = fh_blend_test_observer::snapshot();
                assert!(is_decisive(info.score));
                assert_eq!(sample.applied, 0);
                assert_eq!(sample.changed, 0);
                assert_eq!(board.hash(), hash);
                assert_eq!(board.acc, accumulator);
                let mut replay = board.clone();
                for &mv in &info.pv {
                    assert!(generate_legal_moves(&mut replay).contains(&mv));
                    replay.do_move(mv);
                }
                assert!(info.best_move.is_some() && !info.pv.is_empty());
                eprintln!(
                    "FH_BLEND_TEST mate_guard enabled={enabled} score={} depth={} samples={} applied={} changed={} decisive_guard_rejections={}",
                    info.score,
                    info.depth,
                    sample.samples,
                    sample.applied,
                    sample.changed,
                    sample.decisive_guard_rejections
                );
                mate_results.push((
                    info.best_move,
                    info.score,
                    info.depth,
                    info.bound,
                    info.completed_bound,
                    info.pv,
                ));
            }
            assert_eq!(mate_results[0], mate_results[1]);
        }
    }
    assert_eq!(
        cases, 160,
        "all requested corpus/thread/arm cases must participate"
    );
}
