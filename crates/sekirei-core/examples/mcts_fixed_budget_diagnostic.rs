//! Compare the MCTS pilots and optionally the solver and Alpha-Beta search.

use sekirei_core::board::Board;
use sekirei_core::mcts::{
    MaterialValue, SharedTreeMcts, SharedTreeMctsConfig, SolverMcts, SolverMctsConfig, TreeMcts,
    TreeMctsConfig, UniformPolicy,
};
use sekirei_core::search::{SearchConfig, Searcher};
use sekirei_core::sfen::{
    PositionHistory, board_to_sfen, move_to_usi, parse_position_cmd_with_history,
};
use sekirei_core::tt::Tt;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn main() {
    let mut simulations = 64;
    let mut max_depth = 4;
    let mut compare_solver = false;
    let mut alpha_beta_nodes = 10_000;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--simulations" => {
                simulations = args
                    .next()
                    .expect("missing simulations value")
                    .parse()
                    .expect("invalid simulations")
            }
            "--max-depth" => {
                max_depth = args
                    .next()
                    .expect("missing max-depth value")
                    .parse()
                    .expect("invalid max-depth")
            }
            "--compare-solver" => compare_solver = true,
            "--alpha-beta-nodes" => {
                alpha_beta_nodes = args
                    .next()
                    .expect("missing node budget")
                    .parse()
                    .expect("nodes")
            }
            "--weights" => {
                let path = args.next().expect("missing weight path");
                sekirei_core::nnue::load_evaluator(Path::new(&path)).expect("load evaluator");
                sekirei_core::halfkp::set_fv_scale(24).expect("set r6 scale");
            }
            _ => panic!("unknown argument: {arg}"),
        }
    }
    let tree_config = TreeMctsConfig {
        simulations,
        max_depth,
        ..TreeMctsConfig::default()
    };
    let shared_config = SharedTreeMctsConfig {
        simulations,
        max_depth,
        share_transpositions: true,
    };

    let mut boards = vec![
        ("startpos", Board::startpos()),
        (
            "commuted",
            sekirei_core::sfen::parse_position_cmd("startpos moves 7g7f 3c3d 2g2f 8c8d")
                .expect("natural diagnostic position must be legal"),
        ),
        (
            "developed",
            sekirei_core::sfen::parse_position_cmd(
                "startpos moves 7g7f 3c3d 2g2f 8c8d 2f2e 8d8e 2e2d 8e8f",
            )
            .expect("developed diagnostic position must be legal"),
        ),
    ];
    if compare_solver {
        boards.push((
            "mate-in-one",
            Board::from_sfen("k8/2K6/9/9/4R4/9/9/9/9 b - 1").unwrap(),
        ));
    }
    for repeat in 1..=3 {
        for (position, board) in &boards {
            let start = Instant::now();
            let tree =
                TreeMcts::default().search(board, tree_config, &UniformPolicy, &MaterialValue);
            let timing = timing_suffix(compare_solver, start);
            println!(
                "repeat={repeat} position={position} mode=TreeMcts simulations={} max_depth={} nodes={} score={} best_move={:?} value_cache_hits={}{timing}",
                tree.simulations,
                max_depth,
                tree.nodes,
                tree.score,
                tree.best_move,
                tree.value_cache_hits
            );
            let start = Instant::now();
            let shared = SharedTreeMcts::default().search(
                board,
                shared_config,
                &UniformPolicy,
                &MaterialValue,
            );
            let timing = timing_suffix(compare_solver, start);
            println!(
                "repeat={repeat} position={position} mode=SharedTreeMcts simulations={} max_depth={} nodes={} score={} best_move={:?} transposition_hits={}{timing}",
                shared.simulations,
                max_depth,
                shared.nodes,
                shared.score,
                shared.best_move,
                shared.transposition_hits
            );
            if compare_solver {
                compare_with_solver(board, tree_config, alpha_beta_nodes, repeat, position);
            }
        }
    }
}

fn timing_suffix(enabled: bool, start: Instant) -> String {
    if enabled {
        format!(" nanos={}", start.elapsed().as_nanos())
    } else {
        String::new()
    }
}

fn compare_with_solver(
    board: &Board,
    tree: TreeMctsConfig,
    alpha_beta_nodes: u64,
    repeat: u32,
    position: &str,
) {
    let history = PositionHistory::initial(board.hash());
    let mut solver = SolverMcts::new(board.clone(), history.clone(), UniformPolicy, MaterialValue)
        .expect("matching initial history");
    let abort = AtomicBool::new(false);
    let config = SolverMctsConfig {
        tree,
        ..SolverMctsConfig::default()
    };
    let start = Instant::now();
    let result = solver.search(config, &abort);
    let nanos = start.elapsed().as_nanos();
    let tree = result.tree;
    println!(
        "repeat={repeat} position={position} mode=SolverMcts simulations={} tree_nodes={} dfpn_nodes={} outcome={:?} score={} best_move={:?} nanos={nanos}",
        tree.simulations, tree.nodes, result.mate_nodes, result.outcome, tree.score, tree.best_move,
    );
    if result.outcome.is_none()
        && let Some(mv) = tree.best_move
    {
        let next = format!("sfen {} moves {}", board_to_sfen(board), move_to_usi(mv));
        let (next_board, next_history) =
            parse_position_cmd_with_history(&next).expect("solver move is legal");
        assert!(solver.advance(mv));
        let mut fresh = SolverMcts::new(next_board, next_history, UniformPolicy, MaterialValue)
            .expect("matching advanced history");
        for (mode, search) in [
            ("SolverMctsReused", &mut solver),
            ("SolverMctsFresh", &mut fresh),
        ] {
            let start = Instant::now();
            let result = search.search(config, &abort);
            let nanos = start.elapsed().as_nanos();
            println!(
                "repeat={repeat} position={position} mode={mode} previous_move={} reused_visits={} simulations={} tree_nodes={} dfpn_nodes={} outcome={:?} score={} best_move={:?} nanos={nanos}",
                move_to_usi(mv),
                result.reused_visits,
                result.tree.simulations,
                result.tree.nodes,
                result.mate_nodes,
                result.outcome,
                result.tree.score,
                result.tree.best_move,
            );
        }
    }
    let mut board = board.clone();
    let result = Searcher::new(Tt::new(64)).search_with_history(
        &mut board,
        SearchConfig {
            max_depth: 32,
            node_limit: Some(alpha_beta_nodes),
            ..SearchConfig::default()
        },
        &history,
    );
    println!(
        "repeat={repeat} position={position} mode=AlphaBeta nodes={} depth={} score={} best_move={:?} nanos={}",
        result.nodes,
        result.depth,
        result.score,
        result.best_move,
        result.elapsed.as_nanos(),
    );
}
