//! Coverage for the counters that only search experiments read.

use std::rc::Rc;
use std::sync::Arc;

use super::{
    RootOrderStudy, SearchConfig, SearchDiagnostics, Searcher, params, set_root_order_study,
    set_soft_stop_study,
};
use crate::board::Board;
use crate::mv::Move;
use crate::sfen::parse_position_cmd_with_history;
use crate::tt::Tt;

#[test]
#[ignore = "sets process-wide tune parameters; run alone"]
fn tuned_research_observers_record_probcut_and_root_work() {
    assert!(params::set("V2_PROBCUT", 1));
    let openings = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/yardstick/gauge.sfen"
    ));
    let mut samples = Vec::new();
    let mut research = Vec::new();
    for line in openings.lines().filter(|line| !line.is_empty()).take(12) {
        let body = line.strip_prefix("position ").unwrap_or(line);
        let (mut board, history) = parse_position_cmd_with_history(body).expect("opening");
        let diagnostics = Arc::new(SearchDiagnostics::counters_only().with_probcut_samples(8, 8));
        Searcher::with_diagnostics(Tt::new(16), diagnostics.clone()).search_with_history(
            &mut board,
            SearchConfig {
                max_depth: 8,
                node_limit: Some(200_000),
                ..SearchConfig::default()
            },
            &history,
        );
        samples.extend(diagnostics.take_probcut_samples());
        assert!(diagnostics.take_probcut_samples().is_empty());
        research.push(diagnostics.v2_research());
    }
    assert!(!samples.is_empty());
    for sample in &samples {
        assert!(sample.threshold >= sample.beta);
        assert_eq!(
            sample.history.entries().last().map(|entry| entry.hash),
            Some(sample.board.hash())
        );
    }
    assert!(research.iter().all(|r| !r.root_move_nodes.is_empty()));
    assert!(research.iter().any(|r| r.probcut[0] > 0));
}

#[test]
#[ignore = "other tune tests set process-wide parameters; run alone"]
fn root_passes_record_the_order_and_leave_the_search_alone() {
    super::on_search_stack(|| {
        let config = SearchConfig {
            max_depth: 20,
            node_limit: Some(3_000),
            ..SearchConfig::default()
        };
        let (board, history) =
            parse_position_cmd_with_history("startpos moves 7g7f 3c3d 2g2f 4c4d")
                .expect("position");
        let search = |observer: SearchDiagnostics| {
            let observer = Arc::new(observer);
            let (info, trace) = Searcher::with_diagnostics(Tt::new(4), observer.clone())
                .search_with_history_trace(&mut board.clone(), config, &history);
            let signature = (info.best_move, info.score, info.depth, info.nodes, info.pv);
            (signature, trace, observer.root_passes())
        };
        let (plain, _, none) = search(SearchDiagnostics::counters_only());
        let (observed, trace, passes) =
            search(SearchDiagnostics::counters_only().with_root_passes());
        assert_eq!(plain, observed);
        assert!(none.is_empty());

        let mut legal = crate::movegen::generate_legal_moves(&mut board.clone());
        let mut ordered = passes[0].order.clone();
        legal.sort_unstable_by_key(|m| m.raw());
        ordered.sort_unstable_by_key(|m| m.raw());
        assert_eq!(ordered, legal);
        for iteration in &trace {
            let last = passes
                .iter()
                .rfind(|pass| pass.depth == iteration.depth)
                .expect("a pass of each iteration");
            assert_eq!(last.best_move, iteration.best_move);
            assert_eq!(last.nodes, iteration.nodes);
            assert_eq!((last.searched, last.aborted), (last.order.len(), false));
        }
        let cut = passes.last().expect("a pass");
        assert!(cut.aborted && cut.searched < cut.order.len());
    });
}

#[test]
#[ignore = "other tune tests change process-wide parameters; run alone"]
fn rfp_samples_are_bounded_seeded_replayable_and_leave_the_search_alone() {
    super::on_search_stack(check_rfp_samples);
}

fn check_rfp_samples() {
    let openings = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/experiments/probcut_see_bound_v0.4.4/own-speed32.sfen"
    ));
    let config = SearchConfig {
        max_depth: 10,
        node_limit: Some(200_000),
        ..SearchConfig::default()
    };
    let signature = |info: &super::SearchInfo| {
        (
            info.best_move,
            info.score,
            info.depth,
            info.nodes,
            info.pv.clone(),
        )
    };
    let (mut below_null_move, mut revisits, mut deep_events) = (0, 0, 0);
    let mut chosen_by_seed = [Vec::new(), Vec::new()];
    // The first and the seventh; the latter has cutoffs below null moves.
    for line in openings.lines().step_by(6).take(2) {
        let (root, history) = parse_position_cmd_with_history(&format!("sfen {line}")).unwrap();
        let plain =
            Searcher::new(Tt::new(16)).search_with_history(&mut root.clone(), config, &history);
        let observe = |seed| {
            let observer =
                Arc::new(SearchDiagnostics::counters_only().with_rfp_samples(3, 100, seed));
            let info = Searcher::with_diagnostics(Tt::new(16), observer.clone())
                .search_with_history(&mut root.clone(), config, &history);
            assert_eq!(signature(&plain), signature(&info));
            observer.rfp_samples()
        };
        let first = observe(7);
        let ids = |s: &super::RfpSamples| {
            s.samples
                .iter()
                .map(|s| (s.sfen.clone(), s.cut.depth, s.cut.beta, s.revisits))
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&first), ids(&observe(7)));
        chosen_by_seed[0].extend(ids(&first));
        chosen_by_seed[1].extend(ids(&observe(8)));
        for depth in 1..=3 {
            let kept = first.samples.iter().filter(|s| s.cut.depth == depth);
            assert!(kept.count() <= 100);
        }
        for sample in &first.samples {
            let cut = &sample.cut;
            assert!((1..=3).contains(&cut.depth));
            assert!(cut.eval - cut.margin >= cut.beta && cut.eval >= cut.beta);
            assert_eq!(cut.returned, cut.beta + (cut.eval - cut.beta) / 3);
            assert_eq!(cut.alpha + 1, cut.beta);
            // Not on the correction history alone.
            assert!(cut.raw_eval >= cut.beta || cut.eval != cut.corrected_eval);
            let mut board = root.clone();
            for mv in sample.replay_moves(&root).expect("replayable") {
                board.do_move(mv);
            }
            assert_eq!(cut.raw_eval, crate::eval::evaluate(&board));
            let mut elsewhere = sample.clone();
            elsewhere.sfen.push('0');
            assert!(elsewhere.replay_moves(&root).is_none());
            revisits += sample.revisits;
        }
        below_null_move += first.below_null_move;
        deep_events += first.events_by_depth[4..].iter().sum::<u64>();
    }
    assert_ne!(chosen_by_seed[0], chosen_by_seed[1]);
    assert!(
        below_null_move > 0 && revisits > 0 && deep_events > 0,
        "{below_null_move} {revisits} {deep_events}"
    );
    // Without sampling there is nothing to read.
    assert!(SearchDiagnostics::new().rfp_samples().samples.is_empty());
    let none = SearchDiagnostics::counters_only().with_rfp_samples(3, 100, 7);
    assert!(none.rfp_samples().samples.is_empty());
    assert_eq!(none.rfp_samples().events_by_depth.iter().sum::<u64>(), 0);
}

#[test]
#[ignore = "other tune tests set process-wide parameters; run alone"]
fn quiet_samples_are_bounded_repeatable_and_leave_the_search_alone() {
    super::on_search_stack(|| {
        let config = SearchConfig {
            max_depth: 9,
            node_limit: Some(100_000),
            ..SearchConfig::default()
        };
        let (board, history) =
            parse_position_cmd_with_history("startpos moves 7g7f 3c3d 2g2f 4c4d 2f2e 2b3c")
                .expect("position");
        let search = |observer: &Arc<SearchDiagnostics>| {
            let info = Searcher::with_diagnostics(Tt::new(4), observer.clone())
                .search_with_history(&mut board.clone(), config, &history);
            (info.best_move, info.score, info.nodes, info.pv)
        };
        let plain = Arc::new(SearchDiagnostics::counters_only());
        let observe = |seed| {
            let seen = SearchDiagnostics::counters_only().with_quiet_samples(6, 5, seed);
            let seen = Arc::new(seen);
            assert_eq!(search(&plain), search(&seen));
            seen.quiet_samples()
        };
        let samples = observe(7);
        let ids = |s: &[super::QuietSample]| -> Vec<(String, i32)> {
            s.iter().map(|s| (s.sfen.clone(), s.depth)).collect()
        };
        assert_eq!(ids(&samples), ids(&observe(7)));
        assert_ne!(ids(&samples), ids(&observe(8)));
        for depth in 1..=6 {
            let n = samples.iter().filter(|s| s.depth == depth).count();
            assert!((1..=5).contains(&n), "{n} samples at depth {depth}");
        }
        for sample in &samples {
            let mut board = crate::board::Board::from_sfen(&sample.sfen).unwrap();
            let legal = crate::movegen::generate_legal_moves(&mut board);
            assert!(sample.quiets.is_sorted_by(|a, b| a.1 >= b.1));
            for (m, _) in &sample.quiets {
                assert!(legal.contains(m) && Some(*m) != sample.tt_move);
                assert!(!super::v2::is_tactical(&board, *m));
            }
        }
        assert!(plain.quiet_samples().is_empty());
    });
}

#[test]
#[ignore = "other tune tests set process-wide parameters; run alone"]
fn a_root_order_study_moves_quiet_moves_only_and_ends_cleanly() {
    super::on_search_stack(|| {
        let config = SearchConfig {
            max_depth: 20,
            node_limit: Some(3_000),
            ..SearchConfig::default()
        };
        let (board, history) =
            parse_position_cmd_with_history("startpos moves 7g7f 3c3d 2g2f 4c4d 2f2e 2b3c")
                .expect("position");
        let search = || {
            let observer = Arc::new(SearchDiagnostics::counters_only().with_root_passes());
            let info = Searcher::with_diagnostics(Tt::new(4), observer.clone())
                .search_with_history(&mut board.clone(), config, &history);
            let order = observer.root_passes()[0].order.clone();
            ((info.best_move, info.score, info.nodes, info.pv), order)
        };
        let (plain, before) = search();
        let tactical = |order: &[Move]| -> Vec<Option<Move>> {
            let keep = |m: &Move| super::v2::is_tactical(&board, *m).then_some(*m);
            order.iter().map(keep).collect()
        };

        set_root_order_study(Some(Rc::new(|_: &Board, moves: &[Move]| {
            Some(moves.iter().rev().copied().collect())
        })));
        let (_, reversed) = search();
        assert_ne!(reversed, before);
        assert_eq!(tactical(&reversed), tactical(&before));
        let quiet = |order: &[Move]| -> Vec<Move> {
            let quiet = |m: &&Move| !super::v2::is_tactical(&board, **m);
            order.iter().filter(quiet).copied().collect()
        };
        let mut expected = quiet(&before);
        expected.reverse();
        assert_eq!(quiet(&reversed), expected);

        // A missing or repeated move, no proposal, and no study change nothing.
        let broken: [Rc<RootOrderStudy>; 3] = [
            Rc::new(|_, moves| Some(moves[1..].to_vec())),
            Rc::new(|_, moves| Some(vec![moves[0]; moves.len()])),
            Rc::new(|_, _| None),
        ];
        for study in broken {
            set_root_order_study(Some(study));
            assert_eq!(search(), (plain.clone(), before.clone()));
        }
        set_root_order_study(None);
        assert_eq!(search(), (plain, before));
    });
}

#[test]
#[ignore = "other tune tests set process-wide parameters; run alone"]
fn a_soft_stop_study_ends_the_search_after_an_iteration() {
    super::on_search_stack(|| {
        let config = SearchConfig {
            max_depth: 20,
            node_limit: Some(3_000),
            ..SearchConfig::default()
        };
        let (board, history) =
            parse_position_cmd_with_history("startpos moves 7g7f 3c3d").expect("position");
        let search = || {
            Searcher::new(Tt::new(4)).search_with_history_trace(
                &mut board.clone(),
                config,
                &history,
            )
        };
        let (_, all) = search();
        assert!(all.len() > 4);
        set_soft_stop_study(Some(Rc::new(|depth, _, _, _| depth == 4)));
        let (info, cut) = search();
        assert_eq!((info.depth, cut.len()), (4, 4));
        assert_eq!(
            (info.best_move, info.score),
            (all[3].best_move, all[3].score)
        );
        assert_eq!(info.nodes, all[3].nodes);
        set_soft_stop_study(None);
        assert_eq!(search().1.len(), all.len());
    });
}

#[test]
#[ignore = "other tune tests set process-wide parameters; run alone"]
fn prune_samples_are_bounded_repeatable_and_leave_the_search_alone() {
    super::on_search_stack(|| {
        let config = SearchConfig {
            max_depth: 10,
            node_limit: Some(200_000),
            ..SearchConfig::default()
        };
        let (board, history) =
            parse_position_cmd_with_history("startpos moves 7g7f 3c3d 2g2f 4c4d 2f2e 2b3c")
                .expect("position");
        let search = |observer: &Arc<SearchDiagnostics>| {
            let info = Searcher::with_diagnostics(Tt::new(16), observer.clone())
                .search_with_history(&mut board.clone(), config, &history);
            (info.best_move, info.score, info.nodes, info.pv)
        };
        let plain = search(&Arc::new(SearchDiagnostics::counters_only()));
        let observe = |seed| {
            let observer = Arc::new(SearchDiagnostics::counters_only().with_prune_samples(4, seed));
            assert_eq!(plain, search(&observer));
            observer.prune_samples()
        };
        let first = observe(1);
        let ids = |s: &super::PruneSamples| {
            s.samples
                .iter()
                .map(|s| (s.sfen.clone(), s.cut.kind.name(), s.mv, s.cut.depth))
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&first), ids(&observe(1)));
        assert_ne!(ids(&first), ids(&observe(2)));
        assert_eq!(first.events.len(), super::PruneKind::ALL.len());
        for kind in super::PruneKind::ALL {
            let kept = first.samples.iter().filter(|s| s.cut.kind == kind).count();
            assert!(kept <= 4 && kept as u64 <= first.events[kind as usize]);
        }
        assert!(first.samples.len() > 8);
        for sample in &first.samples {
            assert!(sample.replay_moves(&board).is_some());
        }
        assert!(SearchDiagnostics::new().prune_samples().samples.is_empty());
    });
}
