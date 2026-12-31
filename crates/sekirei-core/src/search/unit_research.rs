//! Coverage for the counters that only search experiments read.

use std::sync::Arc;

use super::{SearchConfig, SearchDiagnostics, Searcher, params};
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
