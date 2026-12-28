//! Search actual ProbCut candidates at both depths with a fresh table.

use std::path::Path;
use std::sync::Arc;

use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::halfkp;
use sekirei_core::mv::Move;
use sekirei_core::nnue::load_evaluator;
use sekirei_core::piece::PieceKind;
use sekirei_core::search::{
    MATE_SCORE, ProbCutOutcome, ProbCutSample, SearchBound, SearchConfig, SearchDiagnostics,
    Searcher, params,
};
use sekirei_core::sfen::{board_to_sfen, move_to_usi, parse_position_cmd_with_history};
use sekirei_core::tt::Tt;

const SEARCH_NODE_LIMIT: u64 = 250_000;

fn reference(
    board: &mut Board,
    sample: &ProbCutSample,
    depth: u32,
    root_move: Option<Move>,
) -> Option<i32> {
    let searcher = Searcher::new(Tt::new(64));
    let config = SearchConfig {
        max_depth: depth,
        node_limit: Some(SEARCH_NODE_LIMIT),
        ..SearchConfig::default()
    };
    let result = match root_move {
        Some(mv) => searcher.search_root_move_with_history(board, config, mv, &sample.history),
        None => {
            searcher.search_with_history_without_root_mate_safety(board, config, &sample.history)
        }
    };
    (!result.aborted
        && result.completed_bound == SearchBound::Exact
        && root_move.is_none_or(|mv| result.best_move == Some(mv))
        && (result.depth == depth || (result.depth > 0 && result.score.abs() >= MATE_SCORE - 1000)))
        .then_some(result.score)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        (2..=5).contains(&args.len()),
        "usage: probcut_study R6.bin positions.sfen [positions=32] [depth=12] [samples_per_depth=16]"
    );
    load_evaluator(Path::new(&args[0])).expect("load r6 evaluator");
    halfkp::set_fv_scale(24).expect("set r6 scale");
    let input = std::fs::read_to_string(&args[1]).expect("read positions");
    let count: usize = args
        .get(2)
        .map_or(Ok(32), |s| s.parse())
        .expect("positions");
    let depth: u8 = args.get(3).map_or(Ok(12), |s| s.parse()).expect("depth");
    let limit: u8 = args.get(4).map_or(Ok(16), |s| s.parse()).expect("samples");
    assert!(count > 0 && (6..=32).contains(&depth) && limit > 0);
    println!(
        "position\tdepth\tshallow_depth\tbeta\tthreshold\timproving\tmove_number\tmajor_in_hand\tmove\toutcome\tshallow_cp\tdeep_cp\tconfirm_cutoff\tsfen"
    );
    let mut total = 0;
    for (index, line) in input
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .take(count)
        .enumerate()
    {
        let body = line.strip_prefix("position ").unwrap_or(line);
        let sfen_arg;
        let body = if body.starts_with("sfen ") || body.starts_with("startpos") {
            body
        } else {
            sfen_arg = format!("sfen {body}");
            &sfen_arg
        };
        let (mut board, history) = parse_position_cmd_with_history(body).expect("parse position");
        assert!(params::set("V2_PROBCUT", 1));
        let diagnostics =
            Arc::new(SearchDiagnostics::counters_only().with_probcut_samples(depth, limit));
        Searcher::with_diagnostics(Tt::new(64), diagnostics.clone()).search_with_history(
            &mut board,
            SearchConfig {
                max_depth: u32::from(depth),
                node_limit: Some(SEARCH_NODE_LIMIT),
                ..SearchConfig::default()
            },
            &history,
        );
        let samples = diagnostics.take_probcut_samples();
        total += samples.len();
        assert!(params::set("V2_PROBCUT", 0));
        for sample in samples {
            let mut board = sample.board.clone();
            let shallow_depth = sample.depth - 3;
            let shallow = reference(&mut board, &sample, shallow_depth, Some(sample.mv));
            let deep = reference(&mut board, &sample, sample.depth, Some(sample.mv));
            let confirm = if matches!(sample.outcome, ProbCutOutcome::Cutoff) {
                if deep.is_some_and(|score| score >= sample.beta) {
                    "yes"
                } else {
                    match reference(&mut board, &sample, sample.depth, None) {
                        Some(score) if score >= sample.beta => "yes",
                        Some(_) => "no",
                        None => "unknown",
                    }
                }
            } else {
                ""
            };
            let sfen = board_to_sfen(&board);
            let move_number = sfen.split_whitespace().last().unwrap();
            let major_in_hand = [Color::Black, Color::White].into_iter().any(|side| {
                let hand = board.hand(side);
                hand.get(PieceKind::Hisha) > 0 || hand.get(PieceKind::Kaku) > 0
            });
            println!(
                "{}\t{}\t{shallow_depth}\t{}\t{}\t{}\t{move_number}\t{major_in_hand}\t{}\t{:?}\t{}\t{}\t{confirm}\t{sfen}",
                index + 1,
                sample.depth,
                sample.beta,
                sample.threshold,
                sample.improving,
                move_to_usi(sample.mv),
                sample.outcome,
                shallow.map_or(String::new(), |score| score.to_string()),
                deep.map_or(String::new(), |score| score.to_string()),
            );
        }
    }
    assert!(total > 0, "no eligible ProbCut trials sampled");
}
