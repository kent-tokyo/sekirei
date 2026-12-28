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
