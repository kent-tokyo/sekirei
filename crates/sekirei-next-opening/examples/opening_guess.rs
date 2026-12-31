//! Guessing at the start of a stretch which plan will follow, from the
//! position alone and with a short look ahead.
//! See docs/next-opening/phase-6b.md.

#![forbid(unsafe_code)]

#[path = "support/arena.rs"]
#[allow(dead_code)]
mod arena;
#[allow(dead_code)]
mod support;

use std::collections::HashSet;
use std::time::Instant;

use arena::{limits, new_searcher};
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::sfen::{board_to_sfen, move_to_usi, parse_position_cmd_with_history};
use sekirei_next_opening::features::{Board, CLASSES, STAND};
use sekirei_next_opening::guess::{Choice, Input, Mixture, Network, Score, loss, score};
use sekirei_next_opening::metrics::resampled_interval;
use sekirei_next_opening::model::Model;
use sekirei_next_opening::plan::{CLUES, Change, Groups, change, clues, softmax};
use sekirei_next_opening::split::order;
use serde::{Deserialize, Serialize};
use support::{load_weights, option, parallel, position};

const USAGE: &str = "\
usage: opening_guess look GAMES.jsonl POLICY.bin WEIGHTS.bin OUT.jsonl
         [--nodes 1000,1400,...] [--samples 16] [--skip N] [--limit N] [--jobs 1]
       opening_guess tune ROWS.jsonl [--plies 8] [--groups 32]
       opening_guess play ROWS.jsonl POLICY.bin [--fresh ROWS.jsonl] [--plies 8] [--groups 32]
ROWS.jsonl is the output of look. Without --fresh the stretches that chose the
numbers of passes are judged.";
const EPOCHS: usize = 12;
/// Plies of a stretch at which its change is noted.
const LENGTHS: [usize; 2] = [4, 8];
const PLIES: usize = 8;

/// A stretch: what can be known at its start, and what became of it.
#[derive(Serialize, Deserialize)]
struct Row {
    game: String,
    at: usize,
    sfen: String,
    /// The moves played: only a lesson.
    line: String,
    /// Changes of the own setup after [`LENGTHS`]: only a lesson.
    real: [Change; 2],
    clues: Vec<u32>,
    /// Setups of both sides, and how the other side came to its own.
    stands: Vec<f64>,
    /// Chance the policy gives to every class of moves, if not tiny.
    classes: Vec<(usize, f64)>,
    /// Moves and changes when the engine plays on with few nodes a move, once
    /// for every number of nodes.
    ahead_lines: Vec<String>,
    ahead: Vec<[Change; 2]>,
    /// Changes when the policy plays on by chance.
    samples: Vec<[Change; 2]>,
}

fn sfen_after(moves: &[String]) -> String {
    board_to_sfen(&position(moves).0)
}

fn seen(sfen: &str, ply: usize) -> Board {
    Board::new(sfen, None, ply as u32).expect("a position")
}

/// The same position with the other side to move.
fn turned(sfen: &str, ply: usize) -> Board {
    let mut fields: Vec<&str> = sfen.split(' ').collect();
    fields[1] = if fields[1] == "b" { "w" } else { "b" };
    seen(&fields.join(" "), ply)
}

/// Chances the policy gives to the legal moves after `moves`.
fn policy_chances(policy: &Model, moves: &[String]) -> Vec<(String, usize, f64)> {
    chances_at(policy, position(moves).0, moves.last(), moves.len())
}

fn chances_at(
    policy: &Model,
    mut board: sekirei_core::board::Board,
    last: Option<&String>,
    ply: usize,
) -> Vec<(String, usize, f64)> {
    let sfen = board_to_sfen(&board);
    let last = last.map(String::as_str);
    let features = Board::new(&sfen, last, ply as u32).expect("a position");
    let legal: Vec<String> = generate_legal_moves(&mut board)
        .into_iter()
        .map(move_to_usi)
        .collect();
    let parsed: Vec<_> = legal
        .iter()
        .map(|usi| features.parse(usi).expect("a move"))
        .collect();
    let scores = policy.scores(&features, &parsed);
    let mut chances: Vec<f64> = scores.into_iter().map(f64::from).collect();
    softmax(&mut chances);
    let each = legal.into_iter().zip(parsed).zip(chances);
    each.map(|((usi, mv), p)| (usi, mv.class(), p)).collect()
}

/// Changes of the setup when `choose` plays on. A game that ends keeps its
/// last position with the same side to move.
fn play_on(
    start: &[String],
    mut choose: impl FnMut(&[String]) -> Option<String>,
) -> ([Change; 2], Vec<String>) {
    let mut moves = start.to_vec();
    while moves.len() < start.len() + PLIES {
        let Some(mv) = choose(&moves) else { break };
        moves.push(mv);
    }
    let here = seen(&sfen_after(start), start.len());
    let done = moves.len() - start.len();
    let after = LENGTHS.map(|length| {
        let end = start.len() + length.min(done / 2 * 2);
        change(&here, &seen(&sfen_after(&moves[..end]), end))
    });
    (after, moves[start.len()..].to_vec())
}

fn look(game: &serde_json::Value, policy: &Model, nodes: &[u64], samples: usize) -> String {
    let words = |key: &str| -> Vec<String> {
        let text = game[key].as_str().expect("moves");
        text.split(' ').map(String::from).collect()
    };
    let id = game["game"].as_str().expect("a name").to_string();
    let moves: Vec<String> = words("start").into_iter().chain(words("moves")).collect();
    let searcher = new_searcher();
    let mut rows = String::new();
    let shift = usize::from(order(7, &id) % 2 == 1);
    for at in (12..=28).step_by(2).map(|at| at + shift) {
        if at + PLIES > moves.len() || moves[..at + PLIES].iter().any(String::is_empty) {
            continue;
        }
        let start = &moves[..at];
        let sfen = sfen_after(start);
        let (here, past) = (seen(&sfen, at), sfen_after(&moves[..at - 8]));
        let other = turned(&sfen, at);
        let mut stands = here.stand().to_vec();
        stands.extend(other.stand());
        stands.extend(change(&turned(&past, at - 8), &other));
        let mut classes = vec![0.0; CLASSES];
        for (_, class, p) in policy_chances(policy, start) {
            classes[class] += p;
        }
        let real = LENGTHS.map(|length| {
            let end = at + length;
            change(&here, &seen(&sfen_after(&moves[..end]), end))
        });
        let played = nodes.iter().map(|&nodes| {
            play_on(start, |moves| {
                let (mut board, history) = position(moves);
                searcher.new_search();
                let info = searcher.search_with_history(&mut board, limits(nodes), &history);
                info.best_move.map(move_to_usi)
            })
        });
        let (ahead, lines): (Vec<_>, Vec<_>) = played.unzip();
        let sample = |nth: usize| {
            let played = play_on(start, |moves| {
                let name = format!("{id} {at} {nth} {}", moves.len());
                let mut left = order(9, &name) as f64 / u64::MAX as f64;
                let chances = policy_chances(policy, moves);
                let found = chances.iter().find(|(_, _, p)| {
                    left -= p;
                    left < 0.0
                });
                found.or(chances.last()).map(|(usi, _, _)| usi.clone())
            });
            played.0
        };
        let row = Row {
            game: id.clone(),
            at,
            clues: clues(&here, Some(&change(&seen(&past, at - 8), &here)), at as u32),
            stands,
            classes: classes
                .into_iter()
                .enumerate()
                .filter(|(_, p)| *p > 0.001)
                .collect(),
            line: moves[at..at + PLIES].join(" "),
            real,
            ahead_lines: lines.iter().map(|l| l.join(" ")).collect(),
            ahead,
            samples: (0..samples).map(sample).collect(),
            sfen,
        };
        rows.push_str(&serde_json::to_string(&row).expect("a row"));
        rows.push('\n');
    }
    rows
}

/// What a guess may use.
#[derive(Clone, Copy)]
struct Uses {
    name: &'static str,
    /// Setups of both sides and the policy's chances for the next move.
    more: bool,
    /// Plans of the moves the policy would play by chance.
    samples: bool,
    /// How often the engine plays on with few nodes.
    ahead: usize,
    hidden: usize,
    /// Whether to learn from every stretch or only those of Phase 6.
    all: bool,
}

/// The stretches Phase 6 looked at.
fn old(row: &Row) -> bool {
    matches!(row.at / 2 * 2, 12 | 20 | 28)
}

/// Mean and spread of every number of the setups.
fn scale(rows: &[&Row]) -> Vec<(f64, f64)> {
    let n = rows.len() as f64;
    (0..rows[0].stands.len())
        .map(|i| {
            let mean = rows.iter().map(|r| r.stands[i]).sum::<f64>() / n;
            let square = rows.iter().map(|r| (r.stands[i] - mean).powi(2));
            (mean, (square.sum::<f64>() / n).sqrt().max(1e-3))
        })
        .collect()
}

/// Turns stretches into the inputs of a guess.
struct Reader {
    length: usize,
    count: usize,
    groups: Groups,
    scale: Vec<(f64, f64)>,
}

impl Reader {
    fn size(&self) -> usize {
        CLUES + self.scale.len() + CLASSES + 2 * self.count + 2 * STAND.len()
    }

    fn id(&self, row: &Row) -> usize {
        self.groups.of(&row.real[self.length])
    }

    fn inputs(&self, row: &Row, uses: Uses) -> Vec<Input> {
        let mut inputs: Vec<Input> = row.clues.iter().map(|&f| (f, 1.0)).collect();
        let mut at = CLUES;
        let mut add = |i: usize, value: f64| inputs.push(((at + i) as u32, value as f32));
        if uses.more {
            for (i, (v, (mean, spread))) in row.stands.iter().zip(&self.scale).enumerate() {
                add(i, ((v - mean) / spread).clamp(-4.0, 4.0));
            }
            for &(class, p) in &row.classes {
                add(self.scale.len() + class, p);
            }
        }
        at += self.scale.len() + CLASSES;
        let mut add = |i: usize, value: f64| inputs.push(((at + i) as u32, value as f32));
        let ahead = &row.ahead[..uses.ahead.min(row.ahead.len())];
        let samples: &[_] = if uses.samples { &row.samples } else { &[] };
        for (kind, changes) in [samples, ahead].into_iter().enumerate() {
            let n = changes.len() as f64;
            let mut counts = vec![0.0; self.count];
            for change in changes {
                counts[self.groups.of(&change[self.length])] += 1.0;
            }
            let base = kind * (self.count + STAND.len());
            for (i, c) in counts.into_iter().enumerate().filter(|(_, c)| *c > 0.0) {
                add(base + i, (1.0 + 32.0 * c / n).log2() / 5.0);
            }
            for (i, spread) in self.groups.spread().iter().enumerate().filter(|_| n > 0.0) {
                let sum: f64 = changes.iter().map(|s| s[self.length][i]).sum();
                add(base + self.count + i, sum / n / spread);
            }
        }
        inputs
    }

    /// A guess learned from `train`; `tune` chooses the number of passes.
    fn learn(&self, train: &[&Row], tune: &[&Row], uses: Uses, rate: f32) -> (Network, usize) {
        let taught: Vec<(Vec<Input>, usize)> = train
            .iter()
            .filter(|row| uses.all || old(row))
            .map(|row| (self.inputs(row, uses), self.id(row)))
            .collect();
        let mut turns: Vec<usize> = (0..taught.len()).collect();
        let mut network = Network::new(self.size(), uses.hidden, self.count, 1);
        let mut best = (f64::INFINITY, network.clone(), 0);
        for epoch in 0..EPOCHS {
            turns.sort_by_key(|i| order(epoch as u64, &i.to_string()));
            for &i in &turns {
                network.learn(&taught[i].0, taught[i].1, rate);
            }
            let loss = self.judge(&network, tune, uses).loss;
            if loss < best.0 {
                best = (loss, network.clone(), epoch + 1);
            } else if epoch > best.2 {
                break;
            }
        }
        (best.1, best.2)
    }

    fn judge(&self, network: &Network, rows: &[&Row], uses: Uses) -> Score {
        let guesses: Vec<(Vec<f64>, usize)> = rows
            .iter()
            .map(|row| (network.chances(&self.inputs(row, uses)), self.id(row)))
            .collect();
        score(
            guesses
                .iter()
                .map(|(chances, id)| (chances.as_slice(), *id)),
        )
    }
}

/// Split by game: seven tenths teach, the rest chooses.
fn teaches(row: &Row) -> bool {
    order(1, &row.game) % 10 < 7
}

fn read_rows(path: &str) -> Vec<Row> {
    let text = std::fs::read_to_string(path).expect("read the rows");
    let row = |line| serde_json::from_str(line).expect("a row");
    text.lines().map(row).collect()
}

fn reader(args: &[String], train: &[&Row]) -> Reader {
    let plies = option(args, "--plies", 8) as usize;
    let length = LENGTHS.iter().position(|&l| l == plies).expect("a length");
    let count = option(args, "--groups", 32) as usize;
    let taught = train.iter().filter(|r| old(r));
    let changes: Vec<Change> = taught.map(|r| r.real[length]).collect();
    Reader {
        length,
        count,
        groups: Groups::fit(&changes, count, 1),
        scale: scale(train),
    }
}

/// The later own decisions of a stretch.
fn choices(row: &Row, plies: usize, policy: &Model) -> Vec<Choice> {
    let words = |line: &str| -> Vec<String> { line.split(' ').map(String::from).collect() };
    let line = words(&row.line);
    let ahead: Vec<Vec<String>> = row.ahead_lines.iter().map(|l| words(l)).collect();
    let share = |usi: &str| {
        let has = |line: &&Vec<String>| line.iter().take(plies).step_by(2).any(|mv| mv == usi);
        let n = ahead.iter().filter(has).count() as f64 / ahead.len().max(1) as f64;
        (1.0 + 32.0 * n).log2() / 5.0
    };
    let choice = |step: usize| {
        let command = format!("sfen {} moves {}", row.sfen, line[..step].join(" "));
        let board = parse_position_cmd_with_history(&command).expect("a line").0;
        let moves = chances_at(policy, board, line.get(step - 1), row.at + step);
        Choice {
            played: moves.iter().position(|m| m.0 == line[step]).expect("legal"),
            moves: moves
                .iter()
                .map(|(usi, class, p)| (p.max(1e-9).ln(), *class, share(usi)))
                .collect(),
        }
    };
    (2..plies).step_by(2).map(choice).collect()
}

/// Loss of every choice, with its game.
type Losses<'a> = Vec<(&'a str, f64)>;

/// Stretches with their choices and the plans a guess expects.
struct Part<'a> {
    rows: &'a [&'a Row],
    choices: &'a [Vec<Choice>],
    plans: Vec<Vec<f64>>,
}

impl<'a> Part<'a> {
    fn losses(&self, mixture: &Mixture) -> Losses<'a> {
        let mut losses = Vec::new();
        for ((row, choices), plans) in self.rows.iter().zip(self.choices).zip(&self.plans) {
            for choice in choices {
                let chance = mixture.chance(choice, plans);
                losses.push((row.game.as_str(), -chance.max(1e-9).ln()));
            }
        }
        losses
    }
}

fn mean(losses: &[(&str, f64)]) -> f64 {
    losses.iter().map(|l| l.1).sum::<f64>() / losses.len() as f64
}

/// Learn from the first part, choose the passes on the second, judge the third.
fn follow<'a>(parts: &[Part<'a>; 3], hints: bool) -> Losses<'a> {
    let plans = parts[0].plans[0].len();
    let mut mixture = Mixture::new(CLASSES, plans);
    let mut turns: Vec<usize> = (0..parts[0].rows.len()).collect();
    let mut best = (f64::INFINITY, mixture.clone());
    for epoch in 0..EPOCHS {
        turns.sort_by_key(|i| order(epoch as u64 + 100, &i.to_string()));
        for &i in &turns {
            for choice in &parts[0].choices[i] {
                mixture.learn(choice, &parts[0].plans[i], hints, 0.05);
            }
        }
        let loss = mean(&parts[1].losses(&mixture));
        if loss >= best.0 {
            break;
        }
        best = (loss, mixture.clone());
    }
    parts[2].losses(&best.1)
}

/// `one` against `now`: mean of both, share saved, and 95% interval by game.
fn against(name: &str, one: &[(&str, f64)], now: &[(&str, f64)]) {
    let saved = one.iter().zip(now).map(|(a, b)| (a.0, a.1 - b.1));
    let (low, high) = resampled_interval(saved).expect("losses");
    println!(
        "| {name} | {:.4} | {:+.2}% | {low:+.4} to {high:+.4} |",
        mean(now),
        100.0 * (mean(one) - mean(now)) / mean(one)
    );
}

/// The guess of Phase 6, and the one that uses all it can.
fn guesses() -> [Uses; 2] {
    let plain = Uses {
        name: "guess of Phase 6",
        more: false,
        samples: false,
        ahead: 0,
        hidden: 0,
        all: false,
    };
    let full = Uses {
        name: "new guess",
        more: true,
        samples: true,
        ahead: 8,
        hidden: 0,
        all: true,
    };
    [plain, full]
}

/// Whether knowing the guess helps to predict the later moves.
fn play(args: &[String]) {
    let policy = Model::from_bytes(&std::fs::read(&args[2]).expect("policy")).expect("policy");
    let rows = read_rows(&args[1]);
    let fresh = args.iter().position(|a| a == "--fresh");
    let fresh = fresh.map(|i| read_rows(&args[i + 1])).unwrap_or_default();
    let (train, tune): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|r| teaches(r));
    let tune: Vec<&Row> = tune.into_iter().filter(|r| old(r)).collect();
    // A position that was already there to learn from is not a test.
    let place = |row: &Row| row.sfen.rsplit_once(' ').expect("a sfen").0.to_string();
    let known: HashSet<String> = rows.iter().map(place).collect();
    let check: Vec<&Row> = fresh
        .iter()
        .filter(|r| old(r) && !known.contains(&place(r)))
        .collect();
    let check = if fresh.is_empty() {
        tune.clone()
    } else {
        check
    };
    let reader = reader(args, &train);
    let jobs = option(args, "--jobs", 1) as usize;
    let taught: Vec<&Row> = train.iter().copied().filter(|r| old(r)).collect();
    println!(
        "{} plies, {} groups: {} stretches to learn from, {} to choose, {} to judge\n",
        LENGTHS[reader.length],
        reader.count,
        train.len(),
        tune.len(),
        check.len()
    );
    // A guess is used only on games it has not learned from, or it would look
    // better in the lessons than it is.
    let half = |row: &Row| (order(2, &row.game) % 2) as usize;
    let rate = |uses: Uses| if uses.more { 0.01 } else { 0.05 };
    let learned = parallel(6, jobs, |i| {
        let uses = guesses()[i / 3];
        let part: Vec<&Row> = train
            .iter()
            .copied()
            .filter(|r| i % 3 == 2 || half(r) != i % 3)
            .collect();
        reader.learn(&part, &tune, uses, rate(uses)).0
    });
    let guess = |rows: &[&Row], which: usize, crossed: bool| -> Vec<Vec<f64>> {
        parallel(rows.len(), jobs, |i| {
            let network = if crossed { half(rows[i]) } else { 2 };
            learned[3 * which + network].chances(&reader.inputs(rows[i], guesses()[which]))
        })
    };
    let sets: [&[&Row]; 3] = [&taught, &tune, &check];
    let mut usual = vec![1.0 / taught.len() as f64; reader.count];
    taught
        .iter()
        .for_each(|r| usual[reader.id(r)] += 1.0 / taught.len() as f64);
    let guessed: Vec<[Vec<Vec<f64>>; 3]> = (0..2)
        .map(|which| std::array::from_fn(|set| guess(sets[set], which, set == 0)))
        .collect();
    println!("| guess | log loss | right | among three | saved | 95% interval |");
    println!("|---|---:|---:|---:|---:|---:|");
    let ids: Vec<usize> = check.iter().map(|r| reader.id(r)).collect();
    let usual_plans = vec![usual.clone(); check.len()];
    let names = [guesses()[0].name, "usual plans", guesses()[1].name];
    let each = |plans: &[Vec<f64>]| -> Vec<f64> {
        plans.iter().zip(&ids).map(|(p, &id)| loss(p, id)).collect()
    };
    let old_losses = each(&guessed[0][2]);
    for (name, plans) in names
        .iter()
        .zip([&guessed[0][2], &usual_plans, &guessed[1][2]])
    {
        let score = score(plans.iter().map(Vec::as_slice).zip(ids.iter().copied()));
        let saved = old_losses.iter().zip(each(plans)).map(|(a, b)| a - b);
        let saved: Vec<(&str, f64)> = check.iter().map(|r| r.game.as_str()).zip(saved).collect();
        let (low, high) = resampled_interval(saved.iter().copied()).expect("stretches");
        println!(
            "| {name} | {:.3} | {:.1}% | {:.1}% | {:+.1}% | {low:+.3} to {high:+.3} |",
            score.loss,
            100.0 * score.first,
            100.0 * score.three,
            100.0 * mean(&saved) / (score.loss + mean(&saved))
        );
    }
    let made: Vec<Vec<Vec<Choice>>> = sets
        .iter()
        .map(|rows| {
            parallel(rows.len(), jobs, |i| {
                choices(rows[i], LENGTHS[reader.length], &policy)
            })
        })
        .collect();
    let part = |plans: &dyn Fn(usize) -> Vec<Vec<f64>>| -> [Part<'_>; 3] {
        std::array::from_fn(|set| Part {
            rows: sets[set],
            choices: &made[set],
            plans: plans(set),
        })
    };
    let same = |plans: Vec<f64>| part(&move |set| vec![plans.clone(); sets[set].len()]);
    let arms = [
        ("one move at a time", same(vec![1.0]), false),
        ("plans without a guess", same(usual), false),
        (
            "plan, guess of Phase 6",
            part(&|set| guessed[0][set].clone()),
            false,
        ),
        (
            "plan, new guess",
            part(&|set| guessed[1][set].clone()),
            false,
        ),
        (
            "one move, with the moves looked ahead",
            same(vec![1.0]),
            true,
        ),
        (
            "plan, new guess, with the moves looked ahead",
            part(&|set| guessed[1][set].clone()),
            true,
        ),
    ];
    let losses = parallel(arms.len(), jobs, |i| follow(&arms[i].1, arms[i].2));
    println!("\n| later own moves | log loss | saved | 95% interval |\n|---|---:|---:|---:|");
    for (arm, now) in arms.iter().zip(&losses) {
        against(arm.0, &losses[0], now);
    }
    println!("\nwith the moves looked ahead, against one move with them:");
    against("plan, new guess", &losses[4], &losses[5]);
}

fn tune(args: &[String]) {
    let rows = read_rows(&args[1]);
    let (train, rest): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|r| teaches(r));
    let tune: Vec<&Row> = rest.into_iter().filter(|r| old(r)).collect();
    let reader = reader(args, &train);
    let length = reader.length;
    println!(
        "{} plies, {} groups: {} to learn from, {} to judge",
        LENGTHS[length],
        reader.count,
        train.len(),
        tune.len()
    );
    let plain = Uses {
        name: "as in Phase 6",
        more: false,
        samples: false,
        ahead: 0,
        hidden: 0,
        all: false,
    };
    let more = Uses {
        name: "+ every stretch",
        all: true,
        ..plain
    };
    let here = Uses {
        name: "+ setups and policy",
        more: true,
        ..more
    };
    let samples = Uses {
        name: "+ policy samples",
        samples: true,
        ..here
    };
    let mut arms = vec![plain, more, here, samples];
    let most = rows[0].ahead.len();
    let played = [1, 2, 4, 6, 8, 12, 16];
    arms.extend(played.iter().filter(|&&n| n <= most).map(|&ahead| Uses {
        name: "+ look ahead",
        ahead,
        ..samples
    }));
    arms.push(Uses {
        name: "+ look ahead, hidden",
        ahead: most,
        hidden: 32,
        ..samples
    });
    arms.push(Uses {
        name: "+ look ahead, no samples",
        ahead: most,
        ..here
    });
    arms.push(Uses {
        name: "only position and look ahead",
        ahead: most,
        ..more
    });
    let jobs = option(args, "--jobs", 1) as usize;
    let rate = option(args, "--rate", 50) as f32 / 1000.0;
    let lines = parallel(arms.len(), jobs, |i| {
        let uses = arms[i];
        let (network, passes) = reader.learn(&train, &tune, uses, rate);
        let score = reader.judge(&network, &tune, uses);
        format!(
            "| {} {} | {:.3} | {:.1}% | {:.1}% | {passes} |",
            uses.name,
            uses.ahead,
            score.loss,
            100.0 * score.first,
            100.0 * score.three
        )
    });
    println!("{}", lines.join("\n"));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("look") if args.len() >= 5 => write_rows(&args),
        Some("tune") if args.len() >= 2 => tune(&args),
        Some("play") if args.len() >= 3 => play(&args),
        _ => panic!("{USAGE}"),
    }
}
fn write_rows(args: &[String]) {
    let policy = Model::from_bytes(&std::fs::read(&args[2]).expect("policy")).expect("policy");
    load_weights(&args[3]);
    let games: Vec<serde_json::Value> = std::fs::read_to_string(&args[1])
        .expect("read the games")
        .lines()
        .skip(option(args, "--skip", 0) as usize)
        .take(option(args, "--limit", u64::MAX) as usize)
        .map(|l| serde_json::from_str(l).expect("a game"))
        .collect();
    let nodes = args.iter().position(|a| a == "--nodes");
    let nodes = nodes.map_or("1000", |i| args[i + 1].as_str());
    let nodes: Vec<u64> = nodes
        .split(',')
        .map(|n| n.parse().expect("nodes"))
        .collect();
    let samples = option(args, "--samples", 16) as usize;
    let started = Instant::now();
    let jobs = option(args, "--jobs", 1) as usize;
    let rows = parallel(games.len(), jobs, |i| {
        look(&games[i], &policy, &nodes, samples)
    });
    std::fs::write(&args[4], rows.concat()).expect("write rows");
    println!("{} games, {} s", games.len(), started.elapsed().as_secs());
}
