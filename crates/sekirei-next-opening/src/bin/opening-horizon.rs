//! Compare predictions of the value 10, 20 and 40 plies later.

use std::process::ExitCode;

use sekirei_next_opening::bench::read;
use sekirei_next_opening::horizon::{
    Base, Gain, HORIZONS, OUTPUTS, Placed, Predict, ROW_SCHEMA, Row, Settings, Simple, calibration,
    check, coverage, errors, exchange, half_width, kind, mean, splits,
};
use sekirei_next_opening::split::Split;
use sekirei_next_opening::strategy::Opening;

const USAGE: &str = "\
usage: opening-horizon tune ROWS.jsonl [--epochs 8]
       opening-horizon test ROWS.jsonl HIDDEN RATE DECAY EPOCHS EVAL_VERSION OUT.jsonl
tune compares settings on the tuning games. test measures one of them on the
test games, which is meant to happen once, and writes its predictions.";
const SEED: u64 = 1;
const RATES: [f64; 2] = [0.005, 0.02];
const SHARE: f64 = 0.8;
const NAMES: [&str; OUTPUTS] = ["10", "20", "40", "points"];

struct Data {
    rows: Vec<Row>,
    splits: Vec<Split>,
}

impl Data {
    fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let rows: Vec<Row> = read(&text, ROW_SCHEMA)?;
        if let Some(problem) = check(&rows).first() {
            return Err(problem.clone());
        }
        let splits = splits(&rows, SEED);
        Ok(Self { rows, splits })
    }

    fn part(&self, split: Split) -> Vec<&Row> {
        let pairs = self.rows.iter().zip(&self.splits);
        pairs
            .filter(|(_, s)| **s == split)
            .map(|(r, _)| r)
            .collect()
    }
}

fn line(name: &str, model: &dyn Predict, base: &dyn Predict, rows: &[&Row]) {
    print!("| {name} |");
    for output in 0..OUTPUTS {
        let found = mean(&errors(model, rows, output));
        let digits = if output == OUTPUTS - 1 { 4 } else { 1 };
        print!(" {found:.digits$}");
        if let Some(gain) = Gain::of(base, model, rows, output) {
            let (low, high) = gain.interval;
            print!(
                " ({:+.1}%, {low:.digits$} to {high:.digits$})",
                100.0 * gain.share()
            );
        }
        print!(" |");
    }
    println!();
}

fn simple(rows: &[&Row]) -> [(&'static str, Simple); 3] {
    [("M", Base::Mean), ("S", Base::Static), ("B", Base::Search)]
        .map(|(name, base)| (name, Simple::fit(base, rows)))
}

fn head(rows: &[&Row]) {
    let known: Vec<String> = (0..HORIZONS.len())
        .map(|k| {
            rows.iter()
                .filter(|r| r.later[k].is_some())
                .count()
                .to_string()
        })
        .collect();
    println!("{} rows, with a value {}\n", rows.len(), known.join("/"));
    println!(
        "| model | {} |\n|---|---:|---:|---:|---:|",
        NAMES.join(" | ")
    );
}

fn tune(data: &Data, epochs: usize) {
    let (train, tune) = (data.part(Split::Train), data.part(Split::Tune));
    head(&tune);
    let simple = simple(&train);
    let base = &simple[2].1;
    for (name, model) in &simple {
        line(name, model, base, &tune);
    }
    for hidden in [0, 16] {
        for (rate, decay) in RATES
            .iter()
            .flat_map(|&r| [1e-3, 1e-2, 1e-1].map(|d| (r, d)))
        {
            let settings = Settings {
                hidden,
                epochs,
                rate,
                decay,
                seed: SEED,
            };
            let mut best: Option<(f64, usize, Placed)> = None;
            Placed::train(base, &train, &settings, |epoch, model| {
                let error = mean(&errors(model, &tune, 1));
                if best.as_ref().is_none_or(|b| error < b.0) {
                    best = Some((error, epoch, model.clone()));
                }
            });
            if let Some((_, epoch, model)) = best {
                line(
                    &format!("{hidden} {rate} {decay} {epoch}"),
                    &model,
                    base,
                    &tune,
                );
            }
        }
    }
}

fn placed(base: &Simple, rows: &[&Row], settings: &Settings) -> Placed {
    let mut last = None;
    Placed::train(base, rows, settings, |_, model| last = Some(model.clone()));
    last.expect("at least one pass")
}

fn test(data: &Data, settings: &Settings, version: &str, out: &str) -> Result<(), String> {
    let [train, tune, test] = [Split::Train, Split::Tune, Split::Sealed].map(|s| data.part(s));
    head(&test);
    let simple = simple(&train);
    let base = &simple[2].1;
    for (name, model) in &simple {
        line(name, model, base, &test);
    }
    let model = placed(base, &train, settings);
    line("chosen", &model, base, &test);
    let gain = Gain::of(base, &model, &test, 1).ok_or("no test rows")?;
    println!("\npreregistered test passed: {}", gain.passes());

    println!("\n| predicted points | real | rows |\n|---:|---:|---:|");
    for (now, real, n) in calibration(&model, &test) {
        println!("| {now:.3} | {real:.3} | {n} |");
    }

    // The same model without one type of opening.
    let ranging: Vec<&str> = data
        .rows
        .iter()
        .filter(|r| kind(r) == Opening::BothRanging)
        .map(|r| r.game.as_str())
        .collect();
    let without = |rows: &[&Row], keep: bool| -> Vec<Row> {
        let chosen = rows
            .iter()
            .filter(|r| ranging.contains(&r.game.as_str()) == keep);
        chosen.map(|r| (*r).clone()).collect()
    };
    let (seen, seen_tune) = (without(&train, false), without(&tune, false));
    let unseen = without(&test, true);
    let [seen, seen_tune, unseen] =
        [&seen, &seen_tune, &unseen].map(|v| v.iter().collect::<Vec<_>>());
    let narrow_base = Simple::fit(Base::Search, &seen);
    let narrow = placed(&narrow_base, &seen, settings);
    println!("\n| output | half width | coverage | half width, unseen type | coverage |");
    println!("|---|---:|---:|---:|---:|");
    let mut halves = [0.0; OUTPUTS];
    for output in 0..OUTPUTS {
        halves[output] = half_width(&model, &tune, output, SHARE).unwrap_or_default();
        let half = half_width(&narrow, &seen_tune, output, SHARE).unwrap_or_default();
        println!(
            "| {} | {:.3} | {:.1}% | {half:.3} | {:.1}% |",
            NAMES[output],
            halves[output],
            100.0 * coverage(&model, &test, output, halves[output]),
            100.0 * coverage(&narrow, &unseen, output, half)
        );
    }
    println!("\nunseen type, {} rows:", unseen.len());
    line("chosen", &narrow, &narrow_base, &unseen);
    let lines: Vec<String> = test
        .iter()
        .flat_map(|row| exchange(&model, row, version, &halves))
        .map(|e| serde_json::to_string(&e).expect("a JSON line"))
        .collect();
    std::fs::write(out, lines.join("\n") + "\n").map_err(|e| format!("{out}: {e}"))
}

fn run(args: &[&str]) -> Result<(), String> {
    let number = |text: &str| {
        text.parse::<f64>()
            .map_err(|_| format!("{text} is no number"))
    };
    match args {
        ["tune", rows] => tune(&Data::load(rows)?, 8),
        ["tune", rows, "--epochs", epochs] => tune(&Data::load(rows)?, number(epochs)? as usize),
        ["test", rows, hidden, rate, decay, epochs, version, out] => {
            let settings = Settings {
                hidden: number(hidden)? as usize,
                epochs: number(epochs)?.max(1.0) as usize,
                rate: number(rate)?,
                decay: number(decay)?,
                seed: SEED,
            };
            test(&Data::load(rows)?, &settings, version, out)?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
