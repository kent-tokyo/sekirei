use super::*;
use crate::movegen::generate_legal_moves;

struct ZeroPolicy;

impl MctsPolicy for ZeroPolicy {
    fn prior(&self, _board: &Board, _mv: Move) -> f32 {
        0.0
    }
}

fn checkmated_board() -> Board {
    let board = Board::from_sfen("k8/2K6/9/9/4R4/9/9/9/9 b - 1").unwrap();
    let mut probe = board.clone();
    generate_legal_moves(&mut probe)
        .into_iter()
        .find_map(|mv| {
            let mut after = board.clone();
            after.do_move_for_search(mv);
            let mut replies = after.clone();
            (generate_legal_moves(&mut replies).is_empty()
                && is_in_check(&after, after.side_to_move))
            .then_some(after)
        })
        .expect("fixture must contain a mating move")
}

#[test]
fn root_pilot_is_deterministic_and_accounts_for_simulations() {
    let board = Board::startpos();
    let searcher = RootMcts::default();
    let first = searcher.search(
        &board,
        MctsConfig {
            simulations: 32,
            ..MctsConfig::default()
        },
        &UniformPolicy,
        &MaterialValue,
    );
    let second = searcher.search(
        &board,
        MctsConfig {
            simulations: 32,
            ..MctsConfig::default()
        },
        &UniformPolicy,
        &MaterialValue,
    );
    assert_eq!(first.best_move, second.best_move);
    assert_eq!(first.score, second.score);
    assert_eq!(first.simulations, 32);
    assert_eq!(first.root_children, 30);
    assert_eq!(first.expanded_root_children, 30);
}

#[test]
fn root_pilot_handles_terminal_positions_without_simulating() {
    let board = Board::from_sfen("9/9/9/9/9/9/9/9/9 b - 1").unwrap();
    let info = RootMcts::default().search(
        &board,
        MctsConfig {
            simulations: 16,
            ..MctsConfig::default()
        },
        &UniformPolicy,
        &MaterialValue,
    );
    assert_eq!(info.best_move, None);
    assert_eq!(info.simulations, 0);
}

#[test]
fn root_progressive_widening_is_bounded_and_deterministic() {
    let board = Board::startpos();
    let config = MctsConfig {
        simulations: 32,
        root_widening: Some(4),
        ..MctsConfig::default()
    };
    let first = RootMcts::default().search(&board, config, &UniformPolicy, &MaterialValue);
    let second = RootMcts::default().search(&board, config, &UniformPolicy, &MaterialValue);
    assert_eq!(first.best_move, second.best_move);
    assert_eq!(first.score, second.score);
    assert_eq!(first.expanded_root_children, 9);
    assert!(first.expanded_root_children < first.root_children);
}

#[test]
fn progressive_widening_starts_with_the_highest_prior_move() {
    struct DestinationPolicy;

    impl MctsPolicy for DestinationPolicy {
        fn prior(&self, _board: &Board, mv: Move) -> f32 {
            mv.to.index() as f32 + 1.0
        }
    }

    let board = Board::startpos();
    let mut legal = board.clone();
    let expected = generate_legal_moves(&mut legal)
        .into_iter()
        .max_by_key(|mv| mv.to.index())
        .unwrap();
    let info = RootMcts::default().search(
        &board,
        MctsConfig {
            simulations: 1,
            root_widening: Some(4),
            ..MctsConfig::default()
        },
        &DestinationPolicy,
        &MaterialValue,
    );
    assert_eq!(info.best_move, Some(expected));
    assert_eq!(info.expanded_root_children, 1);
}

#[test]
fn child_value_is_converted_to_the_root_perspective() {
    struct ConstantValue;

    impl MctsValue for ConstantValue {
        fn value(&self, _board: &Board) -> f32 {
            1.0
        }
    }

    let info = RootMcts::default().search(
        &Board::startpos(),
        MctsConfig {
            simulations: 1,
            ..MctsConfig::default()
        },
        &UniformPolicy,
        &ConstantValue,
    );
    assert_eq!(info.score, -1_000);
}

#[test]
fn invalid_policy_priors_are_safe_and_deterministic() {
    struct InvalidPolicy;

    impl MctsPolicy for InvalidPolicy {
        fn prior(&self, _board: &Board, mv: Move) -> f32 {
            match mv.to.index() % 3 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => -1.0,
            }
        }
    }

    let board = Board::startpos();
    let config = MctsConfig {
        simulations: 16,
        root_widening: Some(4),
        ..MctsConfig::default()
    };
    let first = RootMcts::default().search(&board, config, &InvalidPolicy, &MaterialValue);
    let second = RootMcts::default().search(&board, config, &InvalidPolicy, &MaterialValue);
    assert_eq!(first.best_move, second.best_move);
    assert_eq!(first.score, second.score);
    assert_eq!(first.expanded_root_children, second.expanded_root_children);
}

#[test]
fn direct_depth_zero_simulators_cover_expanded_nodes_and_value_cache_hits() {
    struct FixedValue;
    impl MctsValue for FixedValue {
        fn value(&self, _board: &Board) -> f32 {
            0.25
        }
    }

    let board = Board::startpos();
    let abort = AtomicBool::new(false);

    let mut value_cache = HashMap::new();
    let mut cache_hits = 0;
    let mut nodes = 1;
    let mut first_leaf = TreeNode::new();
    let mut first_board = board.clone();
    let mut first_context = TreeSimulationContext {
        exploration: std::f32::consts::SQRT_2,
        policy: &ZeroPolicy,
        value: &FixedValue,
        nodes: &mut nodes,
        cache_enabled: true,
        value_cache: &mut value_cache,
        value_cache_hits: &mut cache_hits,
        abort: &abort,
        proof_search: None,
    };
    assert!(
        tree_simulate(
            &mut first_board,
            &mut first_leaf,
            0,
            &mut first_context,
            None
        )
        .is_some()
    );

    let mut cached_leaf = TreeNode::new();
    let mut cached_board = board.clone();
    assert!(
        tree_simulate(
            &mut cached_board,
            &mut cached_leaf,
            0,
            &mut first_context,
            None
        )
        .is_some()
    );
    assert_eq!(*first_context.value_cache_hits, 1);

    let legal = MoveBuffer::legal(&mut board.clone());
    let mut expanded = TreeNode::new();
    expand_node(&board, &mut expanded, &ZeroPolicy, legal.as_slice());
    let mut expanded_board = board.clone();
    assert!(
        tree_simulate(
            &mut expanded_board,
            &mut expanded,
            0,
            &mut first_context,
            None
        )
        .is_some()
    );

    let mut arena = vec![SharedTreeNode {
        visits: 0,
        value_sum: 0.0,
        children: Vec::new(),
    }];
    let mut index = HashMap::new();
    let mut transposition_hits = 0;
    let mut shared_context = SharedSearchContext {
        policy: &ZeroPolicy,
        value: &FixedValue,
        arena: &mut arena,
        index: &mut index,
        transposition_hits: &mut transposition_hits,
        share_transpositions: false,
        abort: &abort,
    };
    shared_expand(&board, 0, 1, legal.as_slice(), &mut shared_context);
    let mut shared_board = board.clone();
    assert!(
        shared_simulate(
            &mut shared_board,
            0,
            0,
            std::f32::consts::SQRT_2,
            &mut shared_context,
        )
        .is_some()
    );
    assert_eq!(shared_context.arena[0].visits, 1);

    let mut uncached = TreeNode::new();
    expand_node(&board, &mut uncached, &ZeroPolicy, legal.as_slice());
    let mut uncached_board = board.clone();
    let mut uncached_nodes = 1;
    let mut uncached_values = HashMap::new();
    let mut uncached_hits = 0;
    let mut uncached_context = TreeSimulationContext {
        exploration: std::f32::consts::SQRT_2,
        policy: &ZeroPolicy,
        value: &FixedValue,
        nodes: &mut uncached_nodes,
        cache_enabled: false,
        value_cache: &mut uncached_values,
        value_cache_hits: &mut uncached_hits,
        abort: &abort,
        proof_search: None,
    };
    assert!(
        tree_simulate(
            &mut uncached_board,
            &mut uncached,
            0,
            &mut uncached_context,
            None
        )
        .is_some()
    );
}

#[test]
fn root_pilot_scores_a_mating_child_without_calling_the_value_provider() {
    struct MatingMovePolicy(Move);
    impl MctsPolicy for MatingMovePolicy {
        fn prior(&self, _board: &Board, mv: Move) -> f32 {
            if mv == self.0 { 1.0 } else { 0.0 }
        }
    }
    struct PanicValue;
    impl MctsValue for PanicValue {
        fn value(&self, _board: &Board) -> f32 {
            panic!("terminal child must bypass the value provider")
        }
    }

    let board = Board::from_sfen("k8/2K6/9/9/4R4/9/9/9/9 b - 1").unwrap();
    let mut probe = board.clone();
    let mating_move = generate_legal_moves(&mut probe)
        .into_iter()
        .find(|&mv| {
            let mut after = board.clone();
            after.do_move_for_search(mv);
            let mut replies = after.clone();
            generate_legal_moves(&mut replies).is_empty() && is_in_check(&after, after.side_to_move)
        })
        .expect("fixture must contain a mating move");
    for value_cache in [false, true] {
        let info = RootMcts::default().search(
            &board,
            MctsConfig {
                simulations: 1,
                value_cache,
                root_widening: Some(u32::MAX),
            },
            &MatingMovePolicy(mating_move),
            &PanicValue,
        );
        assert_eq!(info.score, 1_000);
        assert_eq!(info.best_move, Some(mating_move));
    }
}

#[test]
fn tree_expanders_replace_all_zero_priors_with_uniform_weights() {
    let board = Board::startpos();
    let mut probe = board.clone();
    let moves = MoveBuffer::legal(&mut probe);

    let mut root = TreeNode::new();
    expand_node(&board, &mut root, &ZeroPolicy, moves.as_slice());
    assert!(!root.children.is_empty());
    assert!(root.children.iter().all(|child| child.prior == 1.0));

    let mut arena = vec![SharedTreeNode {
        visits: 0,
        value_sum: 0.0,
        children: Vec::new(),
    }];
    let mut index = HashMap::new();
    let mut transposition_hits = 0;
    let abort = AtomicBool::new(false);
    let mut context = SharedSearchContext {
        policy: &ZeroPolicy,
        value: &MaterialValue,
        arena: &mut arena,
        index: &mut index,
        transposition_hits: &mut transposition_hits,
        share_transpositions: false,
        abort: &abort,
    };
    shared_expand(&board, 0, 2, moves.as_slice(), &mut context);
    assert!(
        context.arena[0]
            .children
            .iter()
            .all(|child| child.prior == 1.0)
    );
}

#[test]
fn deterministic_value_cache_reuses_root_child_evaluations() {
    let board = Board::startpos();
    let info = RootMcts::default().search(
        &board,
        MctsConfig {
            simulations: 16,
            root_widening: Some(4),
            value_cache: true,
        },
        &UniformPolicy,
        &MaterialValue,
    );
    assert!(info.value_cache_hits > 0);
    assert!(info.value_cache_hits < info.simulations);
}

#[test]
fn root_parallelism_matches_single_worker_for_deterministic_inputs() {
    let board = Board::startpos();
    let config = MctsConfig {
        simulations: 32,
        root_widening: Some(4),
        ..MctsConfig::default()
    };
    let single = RootMcts::default().search(&board, config, &UniformPolicy, &MaterialValue);
    let parallel =
        RootMcts::default().search_parallel(&board, config, &UniformPolicy, &MaterialValue, 3);
    assert_eq!(parallel.best_move, single.best_move);
    assert_eq!(parallel.score, single.score);
    assert_eq!(parallel.simulations, single.simulations);
    assert_eq!(
        parallel.expanded_root_children,
        single.expanded_root_children
    );
}

#[test]
#[ignore = "bounded concurrency stress; run explicitly before a parallel-search release"]
fn root_parallelism_remains_equivalent_across_repeated_scheduler_runs() {
    // Do not use sleeps to manufacture a race.  Repeatedly construct the
    // two- and four-worker schedules from the same immutable position and
    // require the public result to remain the sequential result.
    let board = Board::startpos();
    let config = MctsConfig {
        simulations: 64,
        root_widening: Some(8),
        ..MctsConfig::default()
    };
    let expected = RootMcts::default().search(&board, config, &UniformPolicy, &MaterialValue);
    for workers in [2, 4] {
        for _ in 0..1_000 {
            let actual = RootMcts::default().search_parallel(
                &board,
                config,
                &UniformPolicy,
                &MaterialValue,
                workers,
            );
            assert_eq!(actual.best_move, expected.best_move);
            assert_eq!(actual.score, expected.score);
            assert_eq!(actual.simulations, expected.simulations);
            assert_eq!(
                actual.expanded_root_children,
                expected.expanded_root_children
            );
        }
    }
}

#[test]
fn tree_pilot_is_deterministic_and_visits_below_the_root() {
    let board = Board::startpos();
    let config = TreeMctsConfig {
        simulations: 16,
        max_depth: 2,
        ..TreeMctsConfig::default()
    };
    let first = TreeMcts::default().search(&board, config, &UniformPolicy, &MaterialValue);
    let second = TreeMcts::default().search(&board, config, &UniformPolicy, &MaterialValue);
    assert_eq!(first.best_move, second.best_move);
    assert_eq!(first.score, second.score);
    assert_eq!(first.simulations, 16);
    assert_eq!(first.root_children, 30);
    assert!(first.nodes > first.root_children as u32);
}

#[test]
fn tree_pilot_handles_terminal_positions_without_simulating() {
    let board = Board::from_sfen("9/9/9/9/9/9/9/9/9 b - 1").unwrap();
    let info = TreeMcts::default().search(
        &board,
        TreeMctsConfig {
            simulations: 16,
            max_depth: 4,
            ..TreeMctsConfig::default()
        },
        &UniformPolicy,
        &MaterialValue,
    );
    assert_eq!(info.best_move, None);
    assert_eq!(info.simulations, 0);
    assert_eq!(info.nodes, 1);
}

#[test]
fn all_tree_pilots_score_checkmate_from_the_side_to_move() {
    let board = checkmated_board();
    let root = RootMcts::default().search(
        &board,
        MctsConfig::default(),
        &UniformPolicy,
        &MaterialValue,
    );
    let tree = TreeMcts::default().search(
        &board,
        TreeMctsConfig::default(),
        &UniformPolicy,
        &MaterialValue,
    );
    let shared = SharedTreeMcts::default().search(
        &board,
        SharedTreeMctsConfig::default(),
        &UniformPolicy,
        &MaterialValue,
    );
    assert_eq!(root.score, -1_000);
    assert_eq!(tree.score, -1_000);
    assert_eq!(shared.score, -1_000);
    assert_eq!(
        (root.simulations, tree.simulations, shared.simulations),
        (0, 0, 0)
    );
}

#[test]
fn recursive_tree_simulators_account_for_terminal_leaves() {
    let boards = [
        (Board::from_sfen("9/9/9/9/9/9/9/9/9 b - 1").unwrap(), 0.0),
        (checkmated_board(), -1.0),
    ];
    for (board, expected) in boards {
        for depth_left in [0, 2] {
            let abort = AtomicBool::new(false);
            let mut nodes = 1;
            let mut value_cache = HashMap::new();
            let mut value_cache_hits = 0;
            let mut root = TreeNode::new();
            let mut context = TreeSimulationContext {
                exploration: TreeMcts::default().exploration,
                policy: &UniformPolicy,
                value: &MaterialValue,
                nodes: &mut nodes,
                cache_enabled: true,
                value_cache: &mut value_cache,
                value_cache_hits: &mut value_cache_hits,
                abort: &abort,
                proof_search: None,
            };
            assert_eq!(
                tree_simulate(
                    &mut board.clone(),
                    &mut root,
                    depth_left,
                    &mut context,
                    None
                ),
                Some(expected)
            );
            assert_eq!((root.visits, root.value_sum), (1, expected));

            let mut arena = vec![SharedTreeNode {
                visits: 0,
                value_sum: 0.0,
                children: Vec::new(),
            }];
            let mut index = HashMap::new();
            let mut transposition_hits = 0;
            let mut shared_context = SharedSearchContext {
                policy: &UniformPolicy,
                value: &MaterialValue,
                arena: &mut arena,
                index: &mut index,
                transposition_hits: &mut transposition_hits,
                share_transpositions: true,
                abort: &abort,
            };
            assert_eq!(
                shared_simulate(
                    &mut board.clone(),
                    0,
                    depth_left,
                    SharedTreeMcts::default().exploration,
                    &mut shared_context,
                ),
                Some(expected)
            );
            assert_eq!(
                (
                    shared_context.arena[0].visits,
                    shared_context.arena[0].value_sum,
                ),
                (1, expected)
            );
        }
    }
}

#[test]
fn tree_value_cache_reuses_identical_leaf_evaluations() {
    let board = Board::startpos();
    let info = TreeMcts::default().search(
        &board,
        TreeMctsConfig {
            simulations: 32,
            max_depth: 0,
            value_cache: true,
        },
        &UniformPolicy,
        &MaterialValue,
    );
    assert!(info.value_cache_hits > 0);
    assert!(info.value_cache_hits < info.simulations);
}

#[test]
fn tree_pilot_honors_pre_set_abort_without_partial_simulation() {
    let abort = AtomicBool::new(true);
    let info = TreeMcts::default().search_with_abort(
        &Board::startpos(),
        TreeMctsConfig {
            simulations: 32,
            ..TreeMctsConfig::default()
        },
        &UniformPolicy,
        &MaterialValue,
        &abort,
    );
    assert_eq!(info.simulations, 0);
    assert_eq!(info.nodes, 1);
    assert_eq!(info.value_cache_hits, 0);
}

#[test]
fn tree_pilot_discards_a_simulation_aborted_during_leaf_evaluation() {
    struct AbortDuringValue<'a>(&'a AtomicBool);
    impl MctsValue for AbortDuringValue<'_> {
        fn value(&self, _board: &Board) -> f32 {
            self.0.store(true, Ordering::Relaxed);
            0.75
        }
    }

    let abort = AtomicBool::new(false);
    let info = TreeMcts::default().search_with_abort(
        &Board::startpos(),
        TreeMctsConfig {
            simulations: 16,
            max_depth: 1,
            ..TreeMctsConfig::default()
        },
        &UniformPolicy,
        &AbortDuringValue(&abort),
        &abort,
    );
    assert!(abort.load(Ordering::Relaxed));
    assert_eq!(info.simulations, 0, "the partial leaf must not count");
    assert_eq!(info.score, 0, "the partial leaf must not affect root value");
}

#[test]
fn shared_tree_pilot_is_deterministic_and_reports_arena_nodes() {
    let config = SharedTreeMctsConfig {
        simulations: 16,
        max_depth: 2,
        share_transpositions: true,
    };
    let first = SharedTreeMcts::default().search(
        &Board::startpos(),
        config,
        &UniformPolicy,
        &MaterialValue,
    );
    let second = SharedTreeMcts::default().search(
        &Board::startpos(),
        config,
        &UniformPolicy,
        &MaterialValue,
    );
    assert_eq!(first.best_move, second.best_move);
    assert_eq!(first.score, second.score);
    assert_eq!(first.simulations, 16);
    assert_eq!(first.nodes, second.nodes);
    assert_eq!(first.root_children, 30);
}

#[test]
fn shared_tree_pilot_handles_terminal_positions_without_simulating() {
    let board = Board::from_sfen("9/9/9/9/9/9/9/9/9 b - 1").unwrap();
    let info = SharedTreeMcts::default().search(
        &board,
        SharedTreeMctsConfig::default(),
        &UniformPolicy,
        &MaterialValue,
    );
    assert_eq!(info.best_move, None);
    assert_eq!(info.score, 0);
    assert_eq!(info.simulations, 0);
    assert_eq!(info.nodes, 1);
}

#[test]
fn shared_tree_pilot_honors_pre_set_abort() {
    let abort = AtomicBool::new(true);
    let info = SharedTreeMcts::default().search_with_abort(
        &Board::startpos(),
        SharedTreeMctsConfig {
            simulations: 16,
            ..SharedTreeMctsConfig::default()
        },
        &UniformPolicy,
        &MaterialValue,
        &abort,
    );
    assert_eq!(info.simulations, 0);
    assert_eq!(info.nodes, 31);
}

#[test]
fn shared_tree_discards_a_simulation_aborted_during_leaf_evaluation() {
    struct AbortDuringValue<'a>(&'a AtomicBool);
    impl MctsValue for AbortDuringValue<'_> {
        fn value(&self, _board: &Board) -> f32 {
            self.0.store(true, Ordering::Relaxed);
            -0.5
        }
    }

    let abort = AtomicBool::new(false);
    let info = SharedTreeMcts::default().search_with_abort(
        &Board::startpos(),
        SharedTreeMctsConfig {
            simulations: 16,
            max_depth: 1,
            ..SharedTreeMctsConfig::default()
        },
        &UniformPolicy,
        &AbortDuringValue(&abort),
        &abort,
    );
    assert!(abort.load(Ordering::Relaxed));
    assert_eq!(info.simulations, 0, "the partial leaf must not count");
    assert_eq!(info.score, 0, "the partial leaf must not affect root value");
}

#[test]
fn shared_tree_fixture_reuses_identical_position_links() {
    let board = Board::startpos();
    let mut legal = board.clone();
    let mv = generate_legal_moves(&mut legal).into_iter().next().unwrap();
    let mut arena = vec![SharedTreeNode {
        visits: 0,
        value_sum: 0.0,
        children: Vec::new(),
    }];
    let mut index = HashMap::new();
    let mut transposition_hits = 0;
    let abort = AtomicBool::new(false);
    let mut context = SharedSearchContext {
        policy: &UniformPolicy,
        value: &MaterialValue,
        arena: &mut arena,
        index: &mut index,
        transposition_hits: &mut transposition_hits,
        share_transpositions: true,
        abort: &abort,
    };
    shared_expand(&board, 0, 2, &[mv, mv], &mut context);
    assert_eq!(context.arena.len(), 2);
    assert_eq!(context.arena[0].children.len(), 2);
    assert_eq!(
        context.arena[0].children[0].node,
        context.arena[0].children[1].node
    );
    assert_eq!(*context.transposition_hits, 1);
}

#[test]
fn natural_move_order_fixture_reaches_the_same_position_hash() {
    let first = crate::sfen::parse_position_cmd("startpos moves 7g7f 3c3d 2g2f 8c8d").unwrap();
    let second = crate::sfen::parse_position_cmd("startpos moves 2g2f 8c8d 7g7f 3c3d").unwrap();
    assert_eq!(first.hash(), second.hash());
}

#[test]
fn natural_position_fixture_reuses_shared_child_node() {
    let first = crate::sfen::parse_position_cmd("startpos moves 7g7f 3c3d 2g2f 8c8d").unwrap();
    let second = crate::sfen::parse_position_cmd("startpos moves 2g2f 8c8d 7g7f 3c3d").unwrap();
    let mut legal = first.clone();
    let mv = generate_legal_moves(&mut legal).into_iter().next().unwrap();
    let mut arena = (0..2)
        .map(|_| SharedTreeNode {
            visits: 0,
            value_sum: 0.0,
            children: Vec::new(),
        })
        .collect::<Vec<_>>();
    let mut index = HashMap::new();
    let mut transposition_hits = 0;
    let abort = AtomicBool::new(false);
    let mut context = SharedSearchContext {
        policy: &UniformPolicy,
        value: &MaterialValue,
        arena: &mut arena,
        index: &mut index,
        transposition_hits: &mut transposition_hits,
        share_transpositions: true,
        abort: &abort,
    };
    shared_expand(&first, 0, 2, &[mv], &mut context);
    shared_expand(&second, 1, 2, &[mv], &mut context);
    assert_eq!(
        context.arena[0].children[0].node,
        context.arena[1].children[0].node
    );
    assert_eq!(*context.transposition_hits, 1);
}

#[test]
fn fixed_budget_tree_diagnostic_is_reproducible() {
    let board = Board::startpos();
    let tree_config = TreeMctsConfig {
        simulations: 8,
        max_depth: 2,
        ..TreeMctsConfig::default()
    };
    let shared_config = SharedTreeMctsConfig {
        simulations: 8,
        max_depth: 2,
        share_transpositions: true,
    };
    let tree_first =
        TreeMcts::default().search(&board, tree_config, &UniformPolicy, &MaterialValue);
    let tree_second =
        TreeMcts::default().search(&board, tree_config, &UniformPolicy, &MaterialValue);
    let shared_first =
        SharedTreeMcts::default().search(&board, shared_config, &UniformPolicy, &MaterialValue);
    let shared_second =
        SharedTreeMcts::default().search(&board, shared_config, &UniformPolicy, &MaterialValue);
    assert_eq!(
        (tree_first.best_move, tree_first.score, tree_first.nodes),
        (tree_second.best_move, tree_second.score, tree_second.nodes)
    );
    assert_eq!(
        (
            shared_first.best_move,
            shared_first.score,
            shared_first.nodes
        ),
        (
            shared_second.best_move,
            shared_second.score,
            shared_second.nodes
        )
    );
    assert_eq!(tree_first.simulations, 8);
    assert_eq!(shared_first.simulations, 8);
}

#[test]
fn shared_tree_cost_divergence_preserves_search_invariants() {
    let board = Board::startpos();
    let tree = TreeMcts::default().search(
        &board,
        TreeMctsConfig {
            simulations: 64,
            max_depth: 4,
            ..TreeMctsConfig::default()
        },
        &UniformPolicy,
        &MaterialValue,
    );
    let shared = SharedTreeMcts::default().search(
        &board,
        SharedTreeMctsConfig {
            simulations: 64,
            max_depth: 4,
            share_transpositions: true,
        },
        &UniformPolicy,
        &MaterialValue,
    );
    let mut legal_probe = board.clone();
    let legal_moves = generate_legal_moves(&mut legal_probe);
    assert!(shared.best_move.is_some_and(|mv| legal_moves.contains(&mv)));
    assert!(shared.nodes < tree.nodes);
    assert!(shared.transposition_hits > 0);
    assert!((-1_000..=1_000).contains(&shared.score));
}

#[test]
fn shared_tree_control_can_disable_transposition_reuse() {
    for board in [
        Board::startpos(),
        crate::sfen::parse_position_cmd("startpos moves 7g7f 3c3d 2g2f 8c8d").unwrap(),
        crate::sfen::parse_position_cmd("startpos moves 7g7f 3c3d 2g2f 8c8d 2f2e 8d8e 2e2d 8e8f")
            .unwrap(),
    ] {
        let shared = SharedTreeMcts::default().search(
            &board,
            SharedTreeMctsConfig {
                simulations: 64,
                max_depth: 4,
                share_transpositions: true,
            },
            &UniformPolicy,
            &MaterialValue,
        );
        let control = SharedTreeMcts::default().search(
            &board,
            SharedTreeMctsConfig {
                simulations: 64,
                max_depth: 4,
                share_transpositions: false,
            },
            &UniformPolicy,
            &MaterialValue,
        );
        assert!(shared.transposition_hits > 0);
        assert_eq!(control.transposition_hits, 0);
        assert!(shared.nodes < control.nodes);
    }
}

#[test]
fn nnue_value_isolated_provider_is_deterministic() {
    let board = Board::startpos();
    let value = NnueValue::default_lcg();
    let first = value.value(&board);
    let second = value.value(&board);
    assert_eq!(first, second);
    assert!((-1.0..=1.0).contains(&first));
}
