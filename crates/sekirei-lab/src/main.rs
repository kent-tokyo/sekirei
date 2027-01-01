//! `sekirei-lab`: see the crate documentation.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let env = sekirei_lab::cli::Env::from_process();
    ExitCode::from(sekirei_lab::cli::run(&args, &env, &mut std::io::stdout()))
}
