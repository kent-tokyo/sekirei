//! Compare ways of spending one node budget on the move right after the book
//! ends: the plain search, successive halving over root moves, and a beam of
//! opening lines. See docs/next-opening/beam-search.md.

#![forbid(unsafe_code)]

#[allow(dead_code)]
mod support;

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use sekirei_book::position_key;
use sekirei_core::board::Board;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::mv::Move;
use sekirei_core::search::{SearchConfig, SearchInfo, Searcher};
use sekirei_core::sfen::{
    PositionHistory, board_to_sfen, move_to_usi, parse_position_cmd_with_history,
};
use sekirei_core::tt::Tt;
use sekirei_next_opening::book::{BookPath, BookState, parse_decision};
use support::{load_weights, option, parallel, position};

const USAGE: &str = "usage: opening_beam WEIGHTS.bin GAMES_DIR OUT.tsv [--nodes 10000] \
[--games 40] [--skip-games 0] [--jobs 3] [--judge 320000]";
const HASH_MB: usize = 16;
const CLIP: i32 = 1000;

struct Root {
    id: String,
    game: String,
    moves: Vec<String>,
}

/// A position reached from the root, with its history.
struct Node {
    moves: Vec<String>,
}

impl Node {
    fn open(&self) -> (Board, PositionHistory) {
        position(&self.moves)
    }
    fn child(&self, mv: Move) -> Node {
        let mut moves = self.moves.clone();
        moves.push(move_to_usi(mv));
        Node { moves }
    }
    fn legal(&self) -> Vec<Move> {
        generate_legal_moves(&mut self.open().0)
    }
}

/// One searcher and table per method and position; `used` counts its nodes.
struct Budget {
    searcher: Searcher,
    used: u64,
}

impl Budget {
    fn new() -> Self {
        Self {
            searcher: Searcher::new(Tt::new(HASH_MB)),
            used: 0,
        }
    }
    fn whole(&mut self, node: &Node, nodes: u64) -> SearchInfo {
        let (mut board, history) = node.open();
        let info = self.searcher.search_with_history(
            &mut board,
            SearchConfig {
                max_depth: 64,
                node_limit: Some(nodes),
                ..SearchConfig::default()
            },
            &history,
        );
        self.used += info.nodes;
        info
    }
    fn one(&mut self, node: &Node, mv: Move, depth: u32, nodes: u64) -> SearchInfo {
        let (mut board, history) = node.open();
        let info = self.searcher.search_root_move_with_history(
            &mut board,
            SearchConfig {
                max_depth: depth,
                node_limit: Some(nodes.max(1)),
                ..SearchConfig::default()
            },
            mv,
            &history,
        );
        self.used += info.nodes;
        info
    }
    /// Every legal move at depth 1, best first for the side to move.
    fn screen(&mut self, node: &Node) -> Vec<(Move, i32)> {
        let mut scored: Vec<(Move, i32)> = node
            .legal()
            .into_iter()
            .map(|mv| (mv, self.one(node, mv, 1, u64::MAX).score))
            .collect();
        scored.sort_by_key(|&(_, s)| -s);
        scored
    }
}

/// The chosen move and the nodes it took.
type Pick = (Option<Move>, u64);

fn plain(root: &Node, nodes: u64) -> Pick {
    let mut budget = Budget::new();
    let best = budget.whole(root, nodes).best_move;
    (best, budget.used)
}

/// Screen all moves, then repeatedly give an equal share of the budget to the
/// surviving half. The move of a short plain search is always a candidate.
fn halving(root: &Node, nodes: u64, width: usize) -> Pick {
    let mut budget = Budget::new();
    let first = budget.whole(root, nodes / 5).best_move;
    let mut alive: Vec<Move> = first.into_iter().collect();
    for (mv, _) in budget.screen(root) {
        if alive.len() < width && !alive.contains(&mv) {
            alive.push(mv);
        }
    }
    let rounds = alive.len().next_power_of_two().trailing_zeros().max(1);
    for round in 0..rounds {
        let left = nodes.saturating_sub(budget.used);
        let share = left / u64::from(rounds - round) / alive.len().max(1) as u64;
        if share == 0 {
            break;
        }
        let mut scored: Vec<(Move, i32)> = alive
            .iter()
            .map(|&mv| (mv, budget.one(root, mv, 64, share)))
            .map(|(mv, info)| {
                (
                    mv,
                    if info.depth == 0 {
                        i32::MIN + 1
                    } else {
                        info.score
                    },
                )
            })
            .collect();
        scored.sort_by_key(|&(_, s)| -s);
        alive = scored
            .iter()
            .take(alive.len().div_ceil(2))
            .map(|&(m, _)| m)
            .collect();
    }
    (alive.first().copied(), budget.used)
}

/// Keep `width` root moves and `replies` answers to each, then `answers` of
/// ours; merge equal positions; search the leaves and back up by minimax.
fn beam(root: &Node, nodes: u64, width: usize, replies: usize) -> Pick {
    let mut budget = Budget::new();
    let first = budget.whole(root, nodes / 5).best_move;
    let mut kept: Vec<Move> = first.into_iter().collect();
    for (mv, _) in budget.screen(root) {
        if kept.len() < width && !kept.contains(&mv) {
            kept.push(mv);
        }
    }
    // Lines of (root move index, position after the reply).
    let mut leaves: Vec<Node> = Vec::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut lines: Vec<Vec<usize>> = Vec::new();
    let mut fixed: Vec<Option<i32>> = Vec::new();
    for &mv in &kept {
        let after = root.child(mv);
        let answers = budget.screen(&after);
        // No reply: the move mates.
        fixed.push(answers.is_empty().then_some(i32::MAX - 1));
        let mut line = Vec::new();
        for &(reply, _) in answers.iter().take(replies) {
            let leaf = after.child(reply);
            let key = position_key(&board_to_sfen(&leaf.open().0)).to_string();
            let index = *seen.entry(key).or_insert_with(|| {
                leaves.push(leaf);
                leaves.len() - 1
            });
            line.push(index);
        }
        lines.push(line);
    }
    let share = nodes.saturating_sub(budget.used) / leaves.len().max(1) as u64;
    let values: Vec<i32> = leaves
        .iter()
        .map(|leaf| {
            let info = budget.whole(leaf, share.max(1));
            if info.best_move.is_none() && info.depth == 0 {
                // Checkmated or no search: treat a position without moves as lost.
                if leaf.legal().is_empty() {
                    -(i32::MAX - 1)
                } else {
                    0
                }
            } else {
                info.score
            }
        })
        .collect();
    let value = |i: usize| fixed[i].or_else(|| lines[i].iter().map(|&l| values[l]).min());
    let best = (0..kept.len())
        .max_by_key(|&i| (value(i).unwrap_or(i32::MIN), std::cmp::Reverse(i)))
        .map(|i| kept[i]);
    (best, budget.used)
}

/// Score difference of `mv` over `base`, both searched alone from empty tables
/// to the depth that both completed within the budget.
fn gain(root: &Node, mv: Move, base: Move, nodes: u64) -> i32 {
    if mv == base {
        return 0;
    }
    let run = |m: Move, depth: u32| Budget::new().one(root, m, depth, nodes);
    let (a, b) = (run(mv, 64), run(base, 64));
    let depth = a.depth.min(b.depth);
    let pick = |m: Move, long: SearchInfo| {
        if long.depth == depth || long.score.abs() > 29_000 {
            long.score
        } else {
            run(m, depth).score
        }
    };
    let (a, b) = (pick(mv, a), pick(base, b));
    a.clamp(-CLIP, CLIP) - b.clamp(-CLIP, CLIP)
}

fn sample(input: &Path, skip: usize, wanted: usize) -> Vec<Root> {
    let mut states: BTreeMap<String, Vec<BookState>> = BTreeMap::new();
    let log = std::fs::read_to_string(input.join("decisions.jsonl")).expect("read decisions");
    for line in log.lines() {
        let decision = parse_decision(line, true).expect("book decision");
        states
            .entry(decision.game_id)
            .or_default()
            .push(decision.state);
    }
    let official: HashSet<String> = ["sprt.sfen", "gauge.sfen"]
        .iter()
        .flat_map(|name| {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../docs/yardstick")
                .join(name);
            let text = std::fs::read_to_string(path).expect("yardstick set");
            text.lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| {
                    let (board, _) = parse_position_cmd_with_history(l).expect("yardstick");
                    position_key(&board_to_sfen(&board)).to_string()
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let text = std::fs::read_to_string(input.join("games.tsv")).expect("read games");
    let games = text.lines().filter_map(|line| {
        let f: Vec<&str> = line.split('\t').collect();
        (f[1] == "held_out").then(|| {
            (
                f[0].to_string(),
                f[3].split_whitespace()
                    .map(str::to_string)
                    .collect::<Vec<_>>(),
            )
        })
    });
    let (mut exits, mut eligible, mut used) = (HashSet::new(), 0, 0);
    let mut roots = Vec::new();
    for ((id, moves), states) in games.zip(states.values()) {
        let Some(exit) = BookPath::new(states).exit else {
            continue;
        };
        let (board, _) = position(&moves[..exit]);
        if !exits.insert(position_key(&board_to_sfen(&board)).to_string()) {
            continue;
        }
        eligible += 1;
        if eligible <= skip || used == wanted {
            continue;
        }
        used += 1;
        for offset in [0, 1, 2, 4, 8] {
            let ply = exit + offset;
            if ply >= moves.len() || ply >= states.len() {
                continue;
            }
            let (mut board, history) = position(&moves[..ply]);
            if official.contains(position_key(&board_to_sfen(&board)))
                || history.outcome_at_current_position().is_some()
                || generate_legal_moves(&mut board).is_empty()
            {
                continue;
            }
            roots.push(Root {
                id: format!("{id}+{offset}"),
                game: id.clone(),
                moves: moves[..ply].to_vec(),
            });
        }
    }
    roots
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "{USAGE}");
    let nodes = option(&args, "--nodes", 10_000);
    let games = option(&args, "--games", 40) as usize;
    let skip = option(&args, "--skip-games", 0) as usize;
    let jobs = option(&args, "--jobs", 3) as usize;
    let judge = option(&args, "--judge", 320_000);
    load_weights(&args[0]);
    let roots = sample(Path::new(&args[1]), skip, games);
    type Method = (&'static str, fn(&Node, u64) -> Pick);
    // The first method is the baseline, the second a positive control.
    let methods: [Method; 7] = [
        ("plain", |r, n| plain(r, n)),
        ("plain2x", |r, n| plain(r, 2 * n)),
        ("plain8x", |r, n| plain(r, 8 * n)),
        ("half4", |r, n| halving(r, n, 4)),
        ("half8", |r, n| halving(r, n, 8)),
        ("beam3x3", |r, n| beam(r, n, 3, 3)),
        ("beam4x2", |r, n| beam(r, n, 4, 2)),
    ];
    let rows = parallel(roots.len(), jobs, |i| {
        let root = &roots[i];
        let node = Node {
            moves: root.moves.clone(),
        };
        let picks: Vec<(Move, u64)> = methods
            .iter()
            .map(|(_, f)| {
                let (mv, used) = f(&node, nodes);
                (mv.expect("a legal move"), used)
            })
            .collect();
        let mut row = format!("{}\t{}", root.id, root.game);
        for &(mv, used) in &picks {
            let delta = gain(&node, mv, picks[0].0, judge);
            row += &format!("\t{}:{delta}:{used}", move_to_usi(mv));
        }
        row
    });
    let header: Vec<&str> = methods.iter().map(|m| m.0).collect();
    let text = format!(
        "position\tgame\t{}\n{}\n",
        header.join("\t"),
        rows.join("\n")
    );
    std::fs::write(&args[2], text).expect("write");
    println!("{} positions", roots.len());
}
