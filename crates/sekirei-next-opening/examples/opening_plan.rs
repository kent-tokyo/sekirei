//! Phase 6: plans found in self-play games, and whether guessing one at the
//! start of a stretch says more about the next own moves than a policy that
//! looks at each move alone. See docs/next-opening/phase-6.md.

#![forbid(unsafe_code)]

#[allow(dead_code)]
mod support;

use std::cell::Cell;
use std::collections::BTreeMap;

use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::sfen::{board_to_sfen, move_from_usi, move_to_usi};
use sekirei_next_opening::bench::read;
use sekirei_next_opening::features::{Board, CLASSES, STAND};
use sekirei_next_opening::horizon::{ROW_SCHEMA, Row, splits};
use sekirei_next_opening::metrics::resampled_interval;
use sekirei_next_opening::model::Model;
use sekirei_next_opening::plan::{
    CLUES, Change, Groups, Seen, Softmax, State, StrategySpec, agreement, change, clues, explained,
    softmax,
};
use sekirei_next_opening::split::{Split, order};
use support::{option, parallel, position};

const USAGE: &str = "\
usage: opening_plan tune RUN_DIR POLICY.bin [--limit N] [--jobs 1]
       opening_plan test RUN_DIR POLICY.bin LENGTH GROUPS [--limit N] [--jobs 1]
RUN_DIR holds games.jsonl and rows.jsonl of opening_horizon. test is meant to
happen once.";
const STARTS: [usize; 3] = [12, 20, 28];
const EPOCHS: usize = 8;

/// One own move inside a stretch.
struct Decision {
    /// Score of the policy and class of every legal move.
    moves: Vec<(f64, usize)>,
    played: usize,
    /// Change of the setup without what this move did.
    rest: Change,
    /// Group of that change.
    rest_group: Cell<usize>,
}

struct Stretch {
    game: String,
    split: Split,
    sfen: String,
    line: String,
    clues: Vec<u32>,
    change: Change,
    /// Change of the other side.
    reply: Change,
    first: usize,
    band: usize,
    /// Own moves. The first only teaches and tells about the plan.
    decisions: Vec<Decision>,
    /// What a plan would see after each pair of plies.
    seen: Vec<Seen>,
}

/// The same position seen by the other side.
fn other(sfen: &str, ply: u32) -> Board {
    let mut fields: Vec<&str> = sfen.split(' ').collect();
    fields[1] = if fields[1] == "b" { "w" } else { "b" };
    let sfen = fields.join(" ");
    Board::new(&sfen, None, ply).expect("a position")
}

fn stretches(
    game: &serde_json::Value,
    split: Split,
    policy: &Model,
    length: usize,
) -> Vec<Stretch> {
    let words = |key: &str| -> Vec<String> {
        let text = game[key].as_str().expect("moves");
        text.split(' ').map(String::from).collect()
    };
    let id = game["game"].as_str().expect("a name").to_string();
    let start = words("start");
    let first = start.len();
    let scores = game["scores"].as_array().expect("scores");
    let moves: Vec<String> = start.into_iter().chain(words("moves")).collect();
    let shift = usize::from(order(7, &id) % 2 == 1);
    let mut found = Vec::new();
    for at in STARTS.map(|at| at + shift) {
        if at + length > moves.len() || moves[..at + length].iter().any(String::is_empty) {
            continue;
        }
        let sfen_at = |ply: usize| board_to_sfen(&position(&moves[..ply]).0);
        let sfen = sfen_at(at);
        let here = Board::new(&sfen, None, at as u32).expect("a position");
        let past = Board::new(&sfen_at(at - 8), None, at as u32 - 8).expect("a position");
        let end = sfen_at(at + length);
        let mut decisions = Vec::new();
        let mut seen = Vec::new();
        let mut first_class = 0;
        for step in (0..length).step_by(2) {
            let ply = at + step;
            let mut board = position(&moves[..ply]).0;
            let sfen = board_to_sfen(&board);
            let features =
                Board::new(&sfen, Some(&moves[ply - 1]), ply as u32).expect("a position");
            let read = |usi: &str| features.parse(usi).expect("a move");
            if step == 0 {
                first_class = read(&moves[ply]).class();
            }
            let legal: Vec<String> = generate_legal_moves(&mut board)
                .into_iter()
                .map(move_to_usi)
                .collect();
            let parsed: Vec<_> = legal.iter().map(|usi| read(usi)).collect();
            let values = policy.scores(&features, &parsed);
            let played = move_from_usi(&moves[ply], &board).expect("a move");
            let played = move_to_usi(played);
            let after = features.stand_after(read(&played));
            let now = features.stand();
            decisions.push(Decision {
                // Completed below, once the whole change is known.
                rest: std::array::from_fn(|i| after[i] - now[i]),
                rest_group: Cell::new(0),
                played: legal
                    .iter()
                    .position(|usi| *usi == played)
                    .expect("a legal move"),
                moves: values
                    .iter()
                    .zip(&parsed)
                    .map(|(&v, mv)| (f64::from(v), mv.class()))
                    .collect(),
            });
            if step == 0 {
                continue;
            }
            let score = |ply: usize| scores.get(ply - first).and_then(|s| s.as_i64());
            seen.push(Seen {
                change: change(&here, &features),
                plies: step as u32,
                check: is_in_check(&board, board.side_to_move),
                gain: score(ply)
                    .zip(score(at))
                    .map_or(0, |(now, then)| (now - then) as i32),
            });
        }
        let turned = |sfen: &str, ply: usize| other(sfen, ply as u32);
        let whole = change(&here, &Board::new(&end, None, 0).expect("a position"));
        for decision in &mut decisions {
            decision.rest = std::array::from_fn(|i| whole[i] - decision.rest[i]);
        }
        found.push(Stretch {
            game: id.clone(),
            split,
            line: moves[at..at + length].join(" "),
            clues: clues(&here, Some(&change(&past, &here)), at as u32),
            change: whole,
            reply: change(&turned(&sfen, at), &turned(&end, at + length)),
            sfen,
            first: first_class,
            band: at / 8 - 1,
            decisions,
            seen,
        });
    }
    found
}

/// Corrections of the policy: its weight, one for every class, and one for
/// every class within every group.
#[derive(Clone)]
struct Bias {
    scale: f64,
    shared: Vec<f64>,
    own: Vec<f64>,
}

impl Bias {
    fn chances(&self, decision: &Decision, group: usize) -> Vec<f64> {
        let own = &self.own[group * CLASSES..][..CLASSES];
        let score = |&(v, c): &(f64, usize)| self.scale * v + self.shared[c] + own[c];
        let mut scores: Vec<f64> = decision.moves.iter().map(score).collect();
        softmax(&mut scores);
        scores
    }
}

/// How the group of a stretch becomes known.
#[derive(Clone, Copy, PartialEq)]
enum Known {
    /// Guessed at the start.
    Guessed,
    /// Guessed at the start and corrected by every own move since.
    Updated,
    Given,
    /// Known from every move of the stretch but the one to be predicted.
    Rest,
}

/// Loss of every decision after the first, with its game.
fn losses<'a>(
    bias: &Bias,
    stretches: &[&'a Stretch],
    chances: &[Vec<f64>],
    known: Known,
) -> Vec<(&'a str, f64)> {
    let mut losses = Vec::new();
    for (stretch, chances) in stretches.iter().zip(chances) {
        let mut chances = chances.clone();
        for (nth, decision) in stretch.decisions.iter().enumerate() {
            if nth == 0 && known != Known::Updated {
                continue;
            }
            if known == Known::Rest {
                let group = decision.rest_group.get();
                let chance = bias.chances(decision, group)[decision.played];
                losses.push((stretch.game.as_str(), -chance.max(1e-12).ln()));
                continue;
            }
            let played = |(g, p): (usize, &f64)| {
                if *p > 1e-6 {
                    p * bias.chances(decision, g)[decision.played]
                } else {
                    0.0
                }
            };
            let joint: Vec<f64> = chances.iter().enumerate().map(played).collect();
            let sum = joint.iter().sum::<f64>().max(1e-12);
            if nth > 0 {
                losses.push((stretch.game.as_str(), -sum.ln()));
            }
            if known == Known::Updated {
                chances = joint.iter().map(|p| p / sum).collect();
            }
        }
    }
    losses
}

fn mean(losses: &[(&str, f64)]) -> f64 {
    losses.iter().map(|l| l.1).sum::<f64>() / losses.len() as f64
}

fn one_hot(group: usize, count: usize) -> Vec<f64> {
    (0..count)
        .map(|g| f64::from(u8::from(g == group)))
        .collect()
}

/// Learns ways of naming stretches. Every number of passes is chosen on `tune`.
struct Arm<'a> {
    train: &'a [&'a Stretch],
    tune: &'a [&'a Stretch],
}

struct Learned {
    bias: Bias,
    guess: Option<Softmax>,
    count: usize,
}

impl Learned {
    fn chances(&self, stretches: &[&Stretch], ids: &[usize]) -> Vec<Vec<f64>> {
        let each = stretches.iter().zip(ids);
        each.map(|(s, &id)| match &self.guess {
            Some(guess) => guess.chances(&s.clues),
            None => one_hot(id, self.count),
        })
        .collect()
    }
}

impl Arm<'_> {
    fn learn(&self, ids: [&[usize]; 2], count: usize, known: Known) -> Learned {
        let mut turns: Vec<usize> = (0..self.train.len()).collect();
        let shuffle = |turns: &mut Vec<usize>, epoch: usize| {
            turns.sort_by_key(|i| order(epoch as u64, &i.to_string()));
        };
        let mut guess = None;
        if matches!(known, Known::Guessed | Known::Updated) {
            let mut model = Softmax::new(count, CLUES);
            let mut best = f64::INFINITY;
            for epoch in 0..EPOCHS {
                shuffle(&mut turns, epoch);
                for &i in &turns {
                    model.learn(&self.train[i].clues, ids[0][i], 0.05);
                }
                let each = self.tune.iter().zip(ids[1]);
                let loss: f64 = each
                    .map(|(s, &id)| -model.chances(&s.clues)[id].max(1e-9).ln())
                    .sum();
                if loss < best {
                    best = loss;
                    guess = Some(model.clone());
                }
            }
        }
        let mut bias = Bias {
            scale: 1.0,
            shared: vec![0.0; CLASSES],
            own: vec![0.0; count * CLASSES],
        };
        let mut sums = (1.0, vec![1.0; CLASSES], vec![1.0; count * CLASSES]);
        let step = |weight: &mut f64, sum: &mut f64, slope: f64| {
            *sum += slope * slope;
            *weight -= 0.05 * slope / sum.sqrt();
        };
        let mut learned = Learned {
            bias: bias.clone(),
            guess,
            count,
        };
        let chances = learned.chances(self.tune, ids[1]);
        let mut best = f64::INFINITY;
        for epoch in 0..EPOCHS {
            shuffle(&mut turns, epoch + 100);
            for &i in &turns {
                // The first move would give away a name that is made from it.
                let first = usize::from(known != Known::Updated);
                for decision in &self.train[i].decisions[first..] {
                    let group = if known == Known::Rest {
                        decision.rest_group.get()
                    } else {
                        ids[0][i]
                    };
                    let now = bias.chances(decision, group);
                    let mut by_class: BTreeMap<usize, f64> = BTreeMap::new();
                    let mut slope = 0.0;
                    for (j, (&(v, c), p)) in decision.moves.iter().zip(&now).enumerate() {
                        let off = p - f64::from(u8::from(j == decision.played));
                        slope += off * v;
                        *by_class.entry(c).or_default() += off;
                    }
                    step(&mut bias.scale, &mut sums.0, slope);
                    for (c, off) in by_class {
                        step(&mut bias.shared[c], &mut sums.1[c], off);
                        if count > 1 {
                            let at = group * CLASSES + c;
                            step(&mut bias.own[at], &mut sums.2[at], off);
                        }
                    }
                }
            }
            let loss = mean(&losses(&bias, self.tune, &chances, known));
            if loss < best {
                best = loss;
                learned.bias = bias.clone();
            }
        }
        learned
    }
}

fn part(all: &[Stretch], split: Split) -> Vec<&Stretch> {
    all.iter().filter(|s| s.split == split).collect()
}

fn line(name: &str, one: &[(&str, f64)], now: &[(&str, f64)]) -> f64 {
    let saved = one.iter().zip(now).map(|(a, b)| (a.0, a.1 - b.1));
    let (low, high) = resampled_interval(saved).expect("losses");
    let share = 100.0 * (mean(one) - mean(now)) / mean(one);
    println!(
        "| {name} | {:.4} | {share:+.2}% | {low:+.4} to {high:+.4} |",
        mean(now)
    );
    mean(now)
}

/// The most frequent first moves, one number each, and one for the rest.
fn firsts(train: &[&Stretch], count: usize) -> impl Fn(&Stretch) -> usize {
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    train
        .iter()
        .for_each(|s| *counts.entry(s.first).or_default() += 1);
    let mut classes: Vec<(usize, usize)> = counts.into_iter().map(|(c, n)| (n, c)).collect();
    classes.sort_by(|a, b| b.cmp(a));
    let named: Vec<usize> = classes.iter().take(count - 1).map(|c| c.1).collect();
    move |s| {
        named
            .iter()
            .position(|&c| c == s.first)
            .unwrap_or(count - 1)
    }
}

fn compare(all: &[Stretch], count: usize, split: Split) {
    let (train, tune, check) = (
        part(all, Split::Train),
        part(all, Split::Tune),
        part(all, split),
    );
    let arm = Arm {
        train: &train,
        tune: &tune,
    };
    let changes: Vec<Change> = train.iter().map(|s| s.change).collect();
    let groups = Groups::fit(&changes, count, 1);
    let first = firsts(&train, count);
    let run = |name: &dyn Fn(&Stretch) -> usize, count: usize, known: Known| {
        let ids = |list: &[&Stretch]| -> Vec<usize> { list.iter().map(|s| name(s)).collect() };
        let learned = arm.learn([&ids(&train), &ids(&tune)], count, known);
        let chances = learned.chances(&check, &ids(&check));
        (losses(&learned.bias, &check, &chances, known), chances)
    };
    println!("\n{count} groups, {} stretches\n", check.len());
    println!("| naming | log loss | saved | 95% interval |\n|---|---:|---:|---:|");
    let one = run(&|_| 0, 1, Known::Given).0;
    line("one move at a time", &one, &one);
    let random = |s: &Stretch| (order(5, &format!("{}{}", s.game, s.sfen)) % count as u64) as usize;
    line("first move", &one, &run(&first, count, Known::Given).0);
    line(
        "move number",
        &one,
        &run(&|s| s.band.min(count - 1), count, Known::Given).0,
    );
    line("random", &one, &run(&random, count, Known::Guessed).0);
    let (plan, chances) = run(&|s| groups.of(&s.change), count, Known::Guessed);
    line("plan", &one, &plan);
    let updated = run(&|s| groups.of(&s.change), count, Known::Updated).0;
    line("plan, updated by own moves", &one, &updated);
    let real = |s: &Stretch| groups.of(&s.change);
    line(
        "real plan (upper bound)",
        &one,
        &run(&real, count, Known::Given).0,
    );
    for decision in all.iter().flat_map(|s| &s.decisions) {
        decision.rest_group.set(groups.of(&decision.rest));
    }
    line(
        "plan of the other moves",
        &one,
        &run(&real, count, Known::Rest).0,
    );
    let ids: Vec<usize> = check.iter().map(|s| real(s)).collect();
    guesses(
        &ids,
        &chances,
        &train.iter().map(|s| real(s)).collect::<Vec<_>>(),
        count,
    );
    describe(&check, &groups, &chances, count, &changes);
}

/// How often the guess at the start is right, and its log loss, next to always
/// guessing the most frequent plans.
fn guesses(ids: &[usize], chances: &[Vec<f64>], train: &[usize], count: usize) {
    let mut usual = vec![1.0; count];
    train.iter().for_each(|&id| usual[id] += 1.0);
    let sum: f64 = usual.iter().sum();
    usual.iter_mut().for_each(|n| *n /= sum);
    let score = |name: &str, chances: &dyn Fn(usize) -> Vec<f64>| {
        let (mut first, mut three, mut loss) = (0, 0, 0.0);
        for (i, &id) in ids.iter().enumerate() {
            let chances = chances(i);
            let better = chances.iter().filter(|&&p| p > chances[id]).count();
            first += usize::from(better == 0);
            three += usize::from(better < 3);
            loss -= chances[id].max(1e-9).ln();
        }
        let n = ids.len() as f64;
        println!(
            "{name}: right {:.1}%, among three {:.1}%, log loss {:.3}",
            100.0 * f64::from(first as u32) / n,
            100.0 * f64::from(three as u32) / n,
            loss / n
        );
    };
    println!();
    score("usual plans", &|_| usual.clone());
    score("guess", &|i| chances[i].clone());
}

fn describe(
    check: &[&Stretch],
    groups: &Groups,
    chances: &[Vec<f64>],
    count: usize,
    changes: &[Change],
) {
    let ids: Vec<usize> = check.iter().map(|s| groups.of(&s.change)).collect();
    let again = |seed| -> Vec<usize> {
        let other = Groups::fit(changes, count, seed);
        check.iter().map(|s| other.of(&s.change)).collect()
    };
    let same: Vec<String> = (2..=5)
        .map(|seed| format!("{:.2}", agreement(&ids, &again(seed))))
        .collect();
    let first: Vec<usize> = check.iter().map(|s| s.first).collect();
    println!(
        "\nagreement with other seeds {}, explained by the first move {:.2}",
        same.join(" "),
        explained(&first, &ids)
    );
    let goals = groups.goals();
    let plies = check[0].line.split(' ').count() as u32;
    let plans: Vec<StrategySpec> = goals
        .iter()
        .enumerate()
        .map(|(id, &goal)| StrategySpec {
            id,
            chance: 0.3,
            goal,
            plies,
            loss: 200,
        })
        .collect();
    let mut ends: BTreeMap<String, usize> = BTreeMap::new();
    let mut right = 0;
    for ((stretch, chances), &id) in check.iter().zip(chances).zip(&ids) {
        let Some(plan) = StrategySpec::choose(&plans, chances) else {
            *ends.entry("no plan likely enough".into()).or_default() += 1;
            continue;
        };
        right += usize::from(plan.id == id);
        let last = Seen {
            change: stretch.change,
            plies,
            check: false,
            gain: 0,
        };
        let states = stretch
            .seen
            .iter()
            .chain([&last])
            .map(|seen| plan.follow(seen, groups));
        let end = states.into_iter().find(|s| !matches!(s, State::Going(_)));
        *ends.entry(format!("{end:?}")).or_default() += 1;
    }
    println!("likely plan was the real one in {right}; ends {ends:?}\n");
    println!(
        "| plan | share | what changes most (own; other side) | nearest and oddest example |\n|---:|---:|---|---|"
    );
    for (id, goal) in goals.iter().enumerate() {
        let own: Vec<&&Stretch> = check
            .iter()
            .filter(|s| groups.of(&s.change) == id)
            .collect();
        if own.is_empty() {
            continue;
        }
        let top = |change: &Change| {
            let mut order: Vec<usize> = (0..STAND.len()).collect();
            let size = |i: usize| (change[i] / groups.spread()[i]).abs();
            order.sort_by(|&a, &b| size(b).total_cmp(&size(a)));
            let names = order
                .iter()
                .take(3)
                .map(|&i| format!("{} {:+.1}", STAND[i], change[i]));
            names.collect::<Vec<_>>().join(", ")
        };
        let reply =
            std::array::from_fn(|i| own.iter().map(|s| s.reply[i]).sum::<f64>() / own.len() as f64);
        let odd = |s: &&&&Stretch| groups.oddness(&s.change);
        let near = own
            .iter()
            .min_by(|a, b| odd(a).total_cmp(&odd(b)))
            .expect("one");
        let far = own
            .iter()
            .max_by(|a, b| odd(a).total_cmp(&odd(b)))
            .expect("one");
        println!(
            "| {id} | {:.1}% | {}; {} | `{}` {} / `{}` {} |",
            100.0 * own.len() as f64 / check.len() as f64,
            top(goal),
            top(&reply),
            near.sfen,
            near.line,
            far.sfen,
            far.line
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "{USAGE}");
    let text =
        |name: &str| std::fs::read_to_string(format!("{}/{name}", args[1])).expect("read the run");
    let rows: Vec<Row> = read(&text("rows.jsonl"), ROW_SCHEMA).expect("rows");
    let by_game: BTreeMap<String, Split> = rows
        .iter()
        .map(|r| r.game.clone())
        .zip(splits(&rows, 1))
        .collect();
    let limit = option(&args, "--limit", u64::MAX) as usize;
    let games: Vec<serde_json::Value> = text("games.jsonl")
        .lines()
        .take(limit)
        .map(|l| serde_json::from_str(l).expect("a game"))
        .collect();
    let policy = Model::from_bytes(&std::fs::read(&args[2]).expect("policy")).expect("policy");
    let jobs = option(&args, "--jobs", 1) as usize;
    let load = |length: usize| -> Vec<Stretch> {
        let found = parallel(games.len(), jobs, |i| {
            let split = by_game.get(games[i]["game"].as_str().expect("a name"));
            split.map_or(Vec::new(), |&split| {
                stretches(&games[i], split, &policy, length)
            })
        });
        let found: Vec<Stretch> = found.into_iter().flatten().collect();
        println!(
            "\n# {length} plies: {} stretches of {} games",
            found.len(),
            games.len()
        );
        found
    };
    match args[0].as_str() {
        "tune" => {
            let only = option(&args, "--length", 0) as usize;
            for length in [4, 8, 12].into_iter().filter(|l| only == 0 || only == *l) {
                let all = load(length);
                for count in [8, 16, 32] {
                    compare(&all, count, Split::Tune);
                }
            }
        }
        "test" => {
            let number = |i: usize| args[i].parse().expect("a number");
            compare(&load(number(3)), number(4), Split::Sealed);
        }
        _ => panic!("{USAGE}"),
    }
}
