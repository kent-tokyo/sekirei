//! `opening-bench check POSITIONS.jsonl` looks for leaks between the splits;
//! `opening-bench report POSITIONS.jsonl MEASUREMENTS.jsonl` prints the tables.

use std::process::ExitCode;

use sekirei_next_opening::bench::{
    MEASUREMENT_SCHEMA, Measurement, POSITION_SCHEMA, Position, check, read, report,
};
use sekirei_next_opening::split::Split;

fn load<T: serde::de::DeserializeOwned>(path: &str, schema: &str) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    read(&text, schema).map_err(|e| format!("{path}: {e}"))
}

fn run(args: &[&str]) -> Result<String, String> {
    match args {
        ["check", positions] => {
            let positions: Vec<Position> = load(positions, POSITION_SCHEMA)?;
            let problems = check(&positions);
            if problems.is_empty() {
                Ok(format!("{} positions, no overlap", positions.len()))
            } else {
                Err(problems.join("\n"))
            }
        }
        ["report", positions, measurements] => {
            let positions: Vec<Position> = load(positions, POSITION_SCHEMA)?;
            let measurements: Vec<Measurement> = load(measurements, MEASUREMENT_SCHEMA)?;
            Ok(Split::SHARES
                .map(|(split, _)| report(&positions, &measurements, split))
                .join("\n"))
        }
        _ => Err("usage: opening-bench check POSITIONS | report POSITIONS MEASUREMENTS".into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
