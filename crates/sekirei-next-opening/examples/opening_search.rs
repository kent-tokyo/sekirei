//! Phase 7: spend part of a move on reading what a few plans propose.
//! `observe` compares the chosen moves on benchmark positions, `match` plays
//! paired games at the same number of nodes. See docs/next-opening/phase-7.md.

#![forbid(unsafe_code)]

#[path = "support/arena.rs"]
#[allow(dead_code)]
mod arena;
#[path = "support/games.rs"]
#[allow(dead_code)]
mod games;
mod support;

use std::collections::{BTreeMap, HashSet};

use arena::{Turn, limits, new_searcher};
use games::{read_games, yardstick_keys};
use sekirei_book::position_key;
use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::mv::Move;
use sekirei_core::search::Searcher;
use sekirei_core::sfen::{PositionHistory, board_to_sfen, move_to_usi};
use sekirei_next_opening::bench::{POSITION_SCHEMA, Position, read};
use sekirei_next_opening::features::Board as Features;
use sekirei_next_opening::model::Model;
use sekirei_next_opening::plan::{Groups, Seen, State, Stop, change, handmade};
use sekirei_next_opening::rank::order;
use sekirei_next_opening::split::order as shuffle;
use support::{load_weights, manifest, option, parallel, position, sha256};

const USAGE: &str = "\
usage: opening_search observe WEIGHTS.bin POLICY.bin POSITIONS.jsonl OUT.jsonl
         [--nodes 10000] [--split 0] [--limit N] [--jobs 1]
       opening_search match WEIGHTS.bin POLICY.bin OPENINGS_DIR OUT.tsv FIRST SECOND
         [--margin 60] [--shared 1] [--nodes 10000] [--pairs 10000] [--skip 0]
         [--jobs 1] [--minutes 0]
FIRST and SECOND: normal, policy, plan or random.
--split: 0 train, 1 tune.";
const OPENING_PLIES: usize = 40;
const JUDGE_NODES: u64 = 160_000;
const LIMIT_CP: i32 = 1_500;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Arm {
    Normal,
    Policy,
    Plan,
    Random,
}

impl Arm {
    fn read(name: &str) -> Self {
        match name {
            "normal" => Self::Normal,
            "policy" => Self::Policy,
            "plan" => Self::Plan,
            "random" => Self::Random,
            _ => panic!("{USAGE}"),
        }
    }
}

/// A move to look at and the plan that wants it.
type Proposal = (Move, Option<usize>);

/// The moves worth a look, without `main`. `Policy` and `Random` get as many as
/// `Plan` would.
fn proposals(policy: &Model, turn: &Turn, main: Move, arm: Arm) -> Vec<Proposal> {
    let legal = generate_legal_moves(&mut turn.board.clone());
    let sfen = board_to_sfen(turn.board);
    let here = Features::new(&sfen, turn.last, turn.ply as u32).expect("a position");
    let parse = |&m: &Move| here.parse(&move_to_usi(m)).expect("a move");
    let parsed: Vec<_> = legal.iter().map(parse).collect();
    let Ok(ranks) = order(policy, &here, &parsed) else {
        return Vec::new();
    };
    let mut place = vec![0; legal.len()];
    ranks.iter().enumerate().for_each(|(at, &i)| place[i] = at);
    let mut wanted: Vec<(usize, Vec<usize>)> = handmade()
        .iter()
        .filter(|plan| plan.fits(&here))
        .map(|plan| {
            let mut moves = plan.moves(&here, &parsed);
            moves.sort_by_key(|&i| place[i]);
            (plan.spec.id, moves)
        })
        .filter(|(_, moves)| !moves.is_empty())
        .collect();
    wanted.sort_by_key(|(_, moves)| place[moves[0]]);
    let mut found: Vec<Proposal> = Vec::new();
    for (id, moves) in wanted.iter().take(2) {
        for &i in moves.iter().take(2) {
            if legal[i] != main && found.iter().all(|f| f.0 != legal[i]) {
                found.push((legal[i], Some(*id)));
            }
        }
    }
    let free = legal[ranks[0]];
    if free != main && found.iter().all(|f| f.0 != free) {
        found.push((free, None));
    }
    let mut others: Vec<usize> = match arm {
        Arm::Plan | Arm::Normal => return found,
        Arm::Policy => ranks,
        Arm::Random => {
            let mut any = ranks;
            any.sort_by_key(|&i| shuffle(3, &format!("{sfen}{}", move_to_usi(legal[i]))));
            any
        }
    };
    others.retain(|&i| legal[i] != main);
    others.truncate(found.len());
    others.into_iter().map(|i| (legal[i], None)).collect()
}

/// The position after `mv`.
fn after(board: &Board, history: &PositionHistory, mv: Move) -> (Board, PositionHistory) {
    let (mut board, mut history) = (board.clone(), history.clone());
    let side = board.side_to_move;
    board.do_move(mv);
    history.push_after_move(board.hash(), side, is_in_check(&board, board.side_to_move));
    (board, history)
}

/// Own value of `mv`, the reply, and the nodes used.
fn value(searcher: &Searcher, turn: &Turn, mv: Move, nodes: u64) -> (i32, Option<Move>, u64) {
    let (mut board, history) = after(turn.board, turn.history, mv);
    let info = searcher.search_with_history(&mut board, limits(nodes), &history);
    (-info.score, info.best_move, info.nodes)
}

/// The best proposal after both rounds.
struct Finalist {
    mv: Move,
    plan: Option<usize>,
    /// Its value minus that of the main move, at the same nodes.
    gain: i32,
    /// Why its plan is given up after the reply.
    stop: Option<Stop>,
    nodes: u64,
}

fn survey(
    searcher: &Searcher,
    turn: &Turn,
    main: Move,
    list: &[Proposal],
    nodes: u64,
) -> Option<Finalist> {
    let mut used = 0;
    let mut best: Option<(i32, Proposal)> = None;
    for &proposal in list {
        let (now, _, spent) = value(searcher, turn, proposal.0, nodes / 2 / list.len() as u64);
        used += spent;
        if best.is_none_or(|b| now > b.0) {
            best = Some((now, proposal));
        }
    }
    let (_, (mv, plan)) = best?;
    let (old, _, spent) = value(searcher, turn, main, nodes / 4);
    let (new, reply, spent_too) = value(searcher, turn, mv, nodes / 4);
    let stop = plan.zip(reply).and_then(|(id, reply)| {
        let (board, history) = after(turn.board, turn.history, mv);
        let (board, _) = after(&board, &history, reply);
        let read =
            |board: &Board| Features::new(&board_to_sfen(board), None, 0).expect("a position");
        let seen = Seen {
            change: change(&read(turn.board), &read(&board)),
            plies: 2,
            check: is_in_check(&board, board.side_to_move),
            gain: new - old,
        };
        match handmade()[id].spec.follow(&seen, &Groups::plain()) {
            State::Stopped(stop) => Some(stop),
            _ => None,
        }
    });
    Some(Finalist {
        mv,
        plan,
        gain: new - old,
        stop,
        nodes: used + spent + spent_too,
    })
}

fn main_search(searcher: &Searcher, turn: &Turn, nodes: u64) -> (Option<Move>, i32) {
    searcher.new_search();
    let info = searcher.search_with_history(&mut turn.board.clone(), limits(nodes), turn.history);
    (info.best_move, info.score)
}

/// What an arm did in its games.
#[derive(Default)]
struct Counts {
    turns: u32,
    surveyed: u32,
    stopped: u32,
    changed: u32,
}

struct Player<'a> {
    arm: Arm,
    policy: &'a Model,
    margin: i32,
    shared: bool,
    nodes: u64,
}

impl Player<'_> {
    fn choose(&self, searcher: &Searcher, turn: &Turn, counts: &mut Counts) -> arena::Reply {
        if self.arm == Arm::Normal || turn.ply >= OPENING_PLIES {
            let (mv, score) = main_search(searcher, turn, self.nodes);
            return (mv, Some(score));
        }
        counts.turns += 1;
        let share = self.nodes * 15 / 100;
        let (mv, score) = main_search(searcher, turn, self.nodes - share);
        let Some(main) = mv.filter(|_| score.abs() < LIMIT_CP) else {
            return (mv, Some(score));
        };
        let list = proposals(self.policy, turn, main, self.arm);
        let other;
        let reader = if self.shared {
            searcher
        } else {
            other = new_searcher();
            &other
        };
        let Some(found) = survey(reader, turn, main, &list, share) else {
            return (mv, Some(score));
        };
        counts.surveyed += 1;
        counts.stopped += u32::from(found.stop.is_some());
        if found.stop.is_none() && found.gain >= self.margin {
            counts.changed += 1;
            return (Some(found.mv), Some(score));
        }
        (mv, Some(score))
    }
}

fn observe_one(policy: &Model, target: &Position, nodes: u64) -> String {
    let moves: Vec<String> = target
        .moves_usi
        .split_whitespace()
        .map(String::from)
        .collect();
    let (board, history) = position(&moves);
    let ply = moves.len();
    let turn = Turn {
        board: &board,
        history: &history,
        side: board.side_to_move,
        ply,
        last: moves.last().map(String::as_str),
    };
    // The same history as in a game.
    let warm = || {
        let searcher = new_searcher();
        for past in (ply % 2..ply).step_by(2) {
            let (mut board, history) = position(&moves[..past]);
            searcher.new_search();
            searcher.search_with_history(&mut board, limits(nodes), &history);
        }
        searcher
    };
    let share = nodes * 15 / 100;
    let normal = main_search(&warm(), &turn, nodes).0;
    let mut wanted: Vec<Move> = normal.into_iter().collect();
    let mut arms = Vec::new();
    let mut main = None;
    for arm in [Arm::Policy, Arm::Plan, Arm::Random] {
        let searcher = warm();
        main = main_search(&searcher, &turn, nodes - share).0;
        let Some(main) = main else { continue };
        let list = proposals(policy, &turn, main, arm);
        // The shared table changes, so it comes last.
        for shared in [false, true] {
            let fresh = new_searcher();
            let reader = if shared { &searcher } else { &fresh };
            let found = survey(reader, &turn, main, &list, share);
            wanted.extend(found.iter().map(|f| f.mv));
            arms.push(serde_json::json!({
                "arm": format!("{arm:?}"),
                "shared": shared,
                "proposals": list.len(),
                "move": found.as_ref().map(|f| move_to_usi(f.mv)),
                "plan": found.as_ref().and_then(|f| f.plan).map(|id| handmade()[id].name),
                "gain": found.as_ref().map(|f| f.gain),
                "stop": found.as_ref().and_then(|f| f.stop).map(|s| format!("{s:?}")),
                "nodes": found.as_ref().map(|f| f.nodes),
            }));
        }
    }
    wanted.extend(main);
    let mut values = BTreeMap::new();
    for mv in wanted {
        values.entry(move_to_usi(mv)).or_insert_with(|| {
            let now = value(&new_searcher(), &turn, mv, JUDGE_NODES).0;
            now.clamp(-LIMIT_CP, LIMIT_CP)
        });
    }
    serde_json::json!({
        "id": target.position_id,
        "group": target.group_id,
        "normal": normal.map(move_to_usi),
        "main": main.map(move_to_usi),
        "arms": arms,
        "values": values,
    })
    .to_string()
}

fn observe(args: &[String]) {
    let split = ["train", "tune"][option(args, "--split", 0) as usize];
    let nodes = option(args, "--nodes", 10_000);
    load_weights(&args[0]);
    let policy = load_policy(&args[1]);
    let text = std::fs::read_to_string(&args[2]).expect("read positions");
    let positions: Vec<Position> = read(&text, POSITION_SCHEMA).expect("positions");
    let chosen: Vec<&Position> = positions
        .iter()
        .filter(|p| serde_json::to_value(p.split).unwrap() == split)
        .take(option(args, "--limit", u64::MAX) as usize)
        .collect();
    let jobs = option(args, "--jobs", 1) as usize;
    let lines = parallel(chosen.len(), jobs, |i| {
        observe_one(&policy, chosen[i], nodes)
    });
    std::fs::write(&args[3], lines.join("\n") + "\n").expect("write");
    println!("{} positions", lines.len());
}

fn load_policy(path: &str) -> Model {
    Model::from_bytes(&std::fs::read(path).expect("read the policy")).expect("a policy")
}

fn run_match(args: &[String]) {
    let policy = load_policy(&args[1]);
    load_weights(&args[0]);
    let nodes = option(args, "--nodes", 10_000);
    let margin = option(args, "--margin", 60);
    let shared = option(args, "--shared", 1) == 1;
    let player = |name: &str| Player {
        arm: Arm::read(name),
        policy: &policy,
        margin: margin as i32,
        shared,
        nodes,
    };
    let (one, two) = (player(&args[4]), player(&args[5]));
    let used = yardstick_keys();
    let mut seen = HashSet::new();
    let starts: Vec<Vec<String>> = read_games(&std::path::Path::new(&args[2]).join("games.tsv"))
        .into_iter()
        .map(|game| game.moves)
        .filter(|moves| {
            let key = position_key(&board_to_sfen(&position(moves).0)).to_string();
            !used.contains(&key) && seen.insert(key)
        })
        .collect();
    let run = arena::run(args, &args[3], starts.len(), |id| {
        let mut counts = Counts::default();
        let mut game = |first: Color| {
            let searchers = [new_searcher(), new_searcher()];
            let (black, plies, _) = arena::play(&starts[id], |turn| {
                let searcher = &searchers[turn.side as usize];
                if turn.side == first {
                    one.choose(searcher, turn, &mut counts)
                } else {
                    two.choose(searcher, turn, &mut Counts::default())
                }
            });
            (if first == Color::Black { black } else { -black }, plies)
        };
        let (a, b) = (game(Color::Black), game(Color::White));
        let Counts {
            turns,
            surveyed,
            stopped,
            changed,
        } = counts;
        format!(
            "{}\t{}\t{}\t{}\t{turns}\t{surveyed}\t{stopped}\t{changed}",
            a.0, b.0, a.1, b.1
        )
    });
    let inputs = serde_json::json!({
        "weights_sha256": sha256(&args[0]),
        "policy_sha256": sha256(&args[1]),
        "first": args[4],
        "second": args[5],
        "margin": margin,
        "shared": shared,
        "nodes": nodes,
    });
    let mut run = run;
    let fields = inputs.as_object().unwrap().clone();
    run.as_object_mut().unwrap().extend(fields);
    println!("{}", serde_json::to_string_pretty(&manifest(run)).unwrap());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str);
    match command {
        Some("observe") if args.len() >= 5 => observe(&args[1..]),
        Some("match") if args.len() >= 7 => run_match(&args[1..]),
        _ => panic!("{USAGE}"),
    }
}
