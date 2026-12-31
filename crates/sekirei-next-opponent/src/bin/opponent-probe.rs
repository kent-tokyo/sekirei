//! Run the node ladder over a suite, or print the tables of a finished run.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Write;
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use sekirei_next_opponent::estimate::{self, Model};
use sekirei_next_opponent::record::{self, Position, Record, Role, SCHEMA_VERSION, Score};
use sekirei_next_opponent::summary;
use sekirei_next_opponent::usi::{Answer, Engine};

const USAGE: &str = "usage:
  opponent-probe run SUITE OUT.jsonl --engine PATH [--option NAME=VALUE]...
                 [--budgets N,N,...] [--repeats 3] [--verify N] [--jobs 1]
  opponent-probe report SUITE RECORDS.jsonl [--threshold 0.05]
  opponent-probe estimate SUITE MODEL.jsonl --opponent OPPONENT.jsonl [--trials 2000]
  (--verify 0 skips the verification searches)";

struct Args {
    engine: Option<String>,
    options: Vec<String>,
    budgets: Vec<u64>,
    repeats: u64,
    verify: u64,
    jobs: usize,
    threshold: f64,
    opponent: Option<String>,
    trials: usize,
}

fn number<T: std::str::FromStr>(text: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("not a number: {text}"))
}

fn parse(flags: &[String]) -> Result<Args, String> {
    let mut args = Args {
        engine: None,
        options: Vec::new(),
        budgets: vec![
            10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 20_000_000,
        ],
        repeats: 3,
        verify: 10_000_000,
        jobs: 1,
        threshold: 0.05,
        opponent: None,
        trials: 2000,
    };
    for pair in flags.chunks(2) {
        let [flag, value] = pair else {
            return Err(USAGE.into());
        };
        match flag.as_str() {
            "--engine" => args.engine = Some(value.clone()),
            "--option" => args.options.push(value.clone()),
            "--budgets" => {
                args.budgets = value.split(',').map(number).collect::<Result<_, _>>()?;
            }
            "--repeats" => args.repeats = number(value)?,
            "--verify" => args.verify = number(value)?,
            "--jobs" => args.jobs = number(value)?,
            "--threshold" => args.threshold = number(value)?,
            "--opponent" => args.opponent = Some(value.clone()),
            "--trials" => args.trials = number(value)?,
            _ => return Err(USAGE.into()),
        }
    }
    Ok(args)
}

fn record(p: &Position, role: Role, budget: u64, nodes: u64, mv: String, a: &Answer) -> Record {
    Record {
        schema_version: SCHEMA_VERSION,
        position_id: p.id.clone(),
        role,
        budget,
        nodes,
        mv,
        score: a.score,
        depth: a.depth,
    }
}

/// The ladder, then one search after each distinct chosen move and the trap.
fn probe(engine: &mut Engine, p: &Position, args: &Args) -> Result<Vec<Record>, String> {
    let io = |e: std::io::Error| format!("{}: {e}", p.id);
    let root = format!("position {}", p.position);
    let mut records = Vec::new();
    let mut moves: Vec<String> = p.trap.iter().cloned().collect();
    for &budget in &args.budgets {
        for repeat in 0..args.repeats {
            // About 3% more nodes per repeat: the same search would repeat itself.
            let nodes = budget + budget * repeat * 3 / 100;
            let a = engine.search(&root, nodes).map_err(io)?;
            if a.mv != "resign" && a.mv != "win" && !moves.contains(&a.mv) {
                moves.push(a.mv.clone());
            }
            records.push(record(p, Role::Ladder, budget, nodes, a.mv.clone(), &a));
        }
    }
    for mv in moves.into_iter().filter(|_| args.verify > 0) {
        let mut a = engine.search(&p.after(&mv), args.verify);
        // A mated reply has no search to report.
        if a.is_err() {
            *engine =
                Engine::launch(args.engine.as_deref().unwrap_or(""), &args.options).map_err(io)?;
            a = Ok(Answer {
                mv: "resign".into(),
                score: Score::Mate(false),
                depth: 0,
            });
        }
        let a = a.map_err(io)?;
        records.push(record(p, Role::Verify, args.verify, args.verify, mv, &a));
    }
    Ok(records)
}

fn run(suite: &[Position], out: &str, args: &Args) -> Result<(), String> {
    let path = args.engine.as_deref().ok_or(USAGE)?;
    // Never overwrite an earlier measurement.
    let file = File::create_new(out).map_err(|e| format!("{out}: {e}"))?;
    let file = Mutex::new(file);
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..args.jobs.max(1))
            .map(|_| {
                scope.spawn(|| -> Result<(), String> {
                    let mut engine =
                        Engine::launch(path, &args.options).map_err(|e| format!("{path}: {e}"))?;
                    while let Some(p) = suite.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let mut text = String::new();
                        for r in probe(&mut engine, p, args)? {
                            text += &serde_json::to_string(&r).map_err(|e| e.to_string())?;
                            text.push('\n');
                        }
                        let mut file = file.lock().map_err(|e| e.to_string())?;
                        file.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
                        eprintln!("done {}", p.id);
                    }
                    Ok(())
                })
            })
            .collect();
        workers
            .into_iter()
            .try_for_each(|w| w.join().map_err(|_| "worker panicked".to_string())?)
    })
}

fn read(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

fn main_inner(argv: &[String]) -> Result<(), String> {
    let [command, suite, file, flags @ ..] = argv else {
        return Err(USAGE.into());
    };
    let suite = record::parse_suite(&read(suite)?)?;
    let args = parse(flags)?;
    match command.as_str() {
        "run" => run(&suite, file, &args),
        "report" => {
            let records = record::parse_records(&read(file)?)?;
            print!("{}", summary::report(&suite, &records, args.threshold));
            Ok(())
        }
        "estimate" => {
            let model = Model::new(&record::parse_records(&read(file)?)?);
            let path = args.opponent.as_deref().ok_or(USAGE)?;
            let opponent = record::parse_records(&read(path)?)?;
            println!("budgets: {:?}\n", model.budgets());
            println!("| moves | exact | within one rung |\n|---:|---:|---:|");
            for moves in [1, 5, 10, 20, 40, 80] {
                let a = estimate::accuracy(&model, &opponent, moves, args.trials);
                println!("| {} | {:.3} | {:.3} |", a.moves, a.exact, a.near);
            }
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match main_inner(&argv) {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("{reason}");
            ExitCode::FAILURE
        }
    }
}
