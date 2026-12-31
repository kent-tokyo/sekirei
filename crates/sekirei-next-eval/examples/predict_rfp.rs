//! Compare predictors of overturned RFP cutoffs on observation files.

#![forbid(unsafe_code)]

use std::process::ExitCode;

use sekirei_next_eval::{input, predict};

/// The comparison for `EXTRA_DEPTH RECORDS...`, or why there is none.
pub fn run(args: &[String]) -> Result<String, String> {
    let (extra, paths) = args
        .split_first()
        .filter(|(_, paths)| !paths.is_empty())
        .ok_or("usage: predict_rfp EXTRA_DEPTH RECORDS.jsonl...")?;
    let extra = extra.parse().map_err(|e| format!("{extra}: {e}"))?;
    let mut records = Vec::new();
    for path in paths {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        records.extend(input::parse(&text).map_err(|e| format!("{path}: {e}"))?);
    }
    predict::report(&records, extra)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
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
