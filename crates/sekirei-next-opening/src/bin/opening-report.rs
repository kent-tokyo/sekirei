//! `opening-report TRACE.jsonl...` prints the Phase 0 tables of each trace.

use std::process::ExitCode;

fn main() -> ExitCode {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: opening-report TRACE.jsonl...");
        return ExitCode::from(2);
    }
    for path in paths {
        let trace = std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|text| sekirei_next_opening::trace::read(&text).map_err(|e| e.to_string()));
        match trace {
            Ok(trace) => println!(
                "# {path}\n\n{}",
                sekirei_next_opening::metrics::report(&trace, 3)
            ),
            Err(error) => {
                eprintln!("{path}: {error}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}
