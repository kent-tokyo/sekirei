//! Print the overturn tables of one RFP observation file (JSON Lines).

#![forbid(unsafe_code)]

use std::process::ExitCode;

use sekirei_next_eval::{input, summary};

/// The report for the records at `path`, or why there is none.
pub fn run(path: Option<&str>) -> Result<String, String> {
    let path = path.ok_or("usage: analyze_rfp RECORDS.jsonl")?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let records = input::parse(&text).map_err(|e| format!("{path}: {e}"))?;
    Ok(summary::report(&records))
}

fn main() -> ExitCode {
    match run(std::env::args().nth(1).as_deref()) {
        Ok(report) => {
            print!("{report}");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("{reason}");
            ExitCode::FAILURE
        }
    }
}
