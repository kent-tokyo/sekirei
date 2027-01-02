use crate::*;

pub(crate) struct Args {
    pub(crate) engine1_path: String,
    pub(crate) engine2_path: String,
    pub(crate) args1: Vec<String>,
    pub(crate) args2: Vec<String>,
    pub(crate) games: usize,
    pub(crate) byoyomi_ms: u64,
    pub(crate) nodes_per_move: Option<u64>,
    /// Fischer clock: initial time per side and increment per move (ms).
    pub(crate) fischer: Option<(u64, u64)>,
    pub(crate) output_dir: Option<PathBuf>,
    pub(crate) csa_output_dir: Option<PathBuf>,
    pub(crate) max_moves: usize,
    pub(crate) positions_file: Option<PathBuf>,
    pub(crate) json_file: Option<PathBuf>,
    pub(crate) games_per_position: Option<usize>,
    pub(crate) engine_options1: Vec<String>,
    pub(crate) engine_options2: Vec<String>,
    pub(crate) transcript_file: Option<PathBuf>,
    pub(crate) entering_king_rule: EnteringKingRule,
}

pub(crate) fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut engine1 = None;
    let mut engine2 = None;
    let mut args1 = Vec::new();
    let mut args2 = Vec::new();
    let mut games = 100usize;
    let mut byoyomi: Option<u64> = None;
    let mut nodes_per_move = None;
    let mut time_ms: Option<u64> = None;
    let mut increment: Option<u64> = None;
    let mut output = None;
    let mut csa_output = None;
    let mut max_mv = 512usize;
    let mut positions_file = None;
    let mut json_file = None;
    let mut games_per_position = None;
    let mut engine_options1 = Vec::new();
    let mut engine_options2 = Vec::new();
    let mut transcript_file = None;
    let mut entering_king_rule = EnteringKingRule::NoEnteringKing;
    let mut i = 0;

    while i < argv.len() {
        match argv[i].as_str() {
            "--engine1" => {
                i += 1;
                engine1 = Some(get(&argv, i)?);
            }
            "--engine2" => {
                i += 1;
                engine2 = Some(get(&argv, i)?);
            }
            "--args1" => {
                i += 1;
                args1 = get(&argv, i)?
                    .split_whitespace()
                    .map(str::to_string)
                    .collect();
            }
            "--args2" => {
                i += 1;
                args2 = get(&argv, i)?
                    .split_whitespace()
                    .map(str::to_string)
                    .collect();
            }
            "--games" => {
                i += 1;
                games = get(&argv, i)?
                    .parse()
                    .map_err(|e| format!("--games: {e}"))?;
            }
            "--byoyomi" => {
                i += 1;
                byoyomi = Some(
                    get(&argv, i)?
                        .parse()
                        .map_err(|e| format!("--byoyomi: {e}"))?,
                );
            }
            "--nodes" => {
                i += 1;
                nodes_per_move = Some(
                    get(&argv, i)?
                        .parse::<u64>()
                        .map_err(|e| format!("--nodes: {e}"))?,
                );
            }
            "--time" => {
                i += 1;
                time_ms = Some(get(&argv, i)?.parse().map_err(|e| format!("--time: {e}"))?);
            }
            "--inc" => {
                i += 1;
                increment = Some(get(&argv, i)?.parse().map_err(|e| format!("--inc: {e}"))?);
            }
            "--output" => {
                i += 1;
                output = Some(PathBuf::from(get(&argv, i)?));
            }
            "--csa-output" => {
                i += 1;
                csa_output = Some(PathBuf::from(get(&argv, i)?));
            }
            "--max-moves" => {
                i += 1;
                max_mv = get(&argv, i)?
                    .parse()
                    .map_err(|e| format!("--max-moves: {e}"))?;
            }
            "--positions" => {
                i += 1;
                positions_file = Some(PathBuf::from(get(&argv, i)?));
            }
            "--json" => {
                i += 1;
                json_file = Some(PathBuf::from(get(&argv, i)?));
            }
            "--games-per-position" => {
                i += 1;
                games_per_position = get(&argv, i)?.parse().ok();
            }
            "--engine-option1" => {
                i += 1;
                engine_options1.push(get(&argv, i)?);
            }
            "--engine-option2" => {
                i += 1;
                engine_options2.push(get(&argv, i)?);
            }
            "--transcript" => {
                i += 1;
                transcript_file = Some(PathBuf::from(get(&argv, i)?));
            }
            "--entering-king-rule" => {
                i += 1;
                entering_king_rule = match get(&argv, i)?.as_str() {
                    "off" => EnteringKingRule::NoEnteringKing,
                    "csa27" => EnteringKingRule::CsaRule27,
                    value => {
                        return Err(format!(
                            "--entering-king-rule: invalid value {value:?}; expected off or csa27"
                        ));
                    }
                };
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    if let Some(nodes) = nodes_per_move {
        if nodes == 0 {
            return Err("--nodes requires a positive per-move limit".to_string());
        }
        if time_ms.is_some() || byoyomi.is_some() || increment.is_some() {
            return Err("--nodes cannot be combined with --time, --byoyomi or --inc".to_string());
        }
    }

    let inc_ms = increment.unwrap_or(0);
    if time_ms.is_some() && byoyomi.is_some() && inc_ms > 0 {
        return Err("--byoyomi cannot be combined with --inc".to_string());
    }

    Ok(Args {
        engine1_path: engine1.ok_or("--engine1 is required")?,
        engine2_path: engine2.ok_or("--engine2 is required")?,
        args1,
        args2,
        games,
        byoyomi_ms: byoyomi.unwrap_or(if time_ms.is_some() || nodes_per_move.is_some() {
            0
        } else {
            10_000
        }),
        nodes_per_move,
        fischer: time_ms.map(|t| (t, inc_ms)),
        output_dir: output,
        csa_output_dir: csa_output,
        max_moves: max_mv,
        positions_file,
        json_file,
        games_per_position,
        engine_options1,
        engine_options2,
        transcript_file,
        entering_king_rule,
    })
}

pub(crate) fn get(argv: &[String], i: usize) -> Result<String, String> {
    argv.get(i)
        .cloned()
        .ok_or_else(|| "missing argument value".to_string())
}

pub(crate) fn print_usage() {
    eprintln!("Usage: sekirei-match --engine1 <path> --engine2 <path> [OPTIONS]");
    eprintln!("       sekirei-match pairs --help   (parallel pairs with an SPRT)");
    eprintln!();
    eprintln!("  --engine1 <path>     first engine binary");
    eprintln!("  --engine2 <path>     second engine binary");
    eprintln!("  --args1 <str>        extra args for engine1 (e.g. \"weights.bin\")");
    eprintln!("  --args2 <str>        extra args for engine2");
    eprintln!("  --games <n>          number of games (default: 100)");
    eprintln!("  --byoyomi <ms>       byoyomi per move in ms (default: 10000)");
    eprintln!("  --nodes <n>          fixed node limit per move, without a game clock");
    eprintln!(
        "  --time <ms>          main time per side; Fischer, or byoyomi after it with --byoyomi"
    );
    eprintln!("  --inc <ms>           Fischer increment per move (with --time, default: 0)");
    eprintln!("  --output <dir>       write USI game records to this directory");
    eprintln!("  --csa-output <dir>   write replay-validated CSA games for training");
    eprintln!("  --max-moves <n>      max moves before declaring draw (default: 512)");
    eprintln!("  --entering-king-rule <off|csa27>  validate 27-point declarations (default: off)");
    eprintln!("  --positions <file>   startpos/raw SFEN lines with optional moves prefix");
    eprintln!(
        "  --games-per-position <n>  play N games per position (covers all; overrides --games)"
    );
    eprintln!("  --json <file>        write result summary and a .failures.jsonl sidecar");
    eprintln!(
        "  --engine-option1 <Name=Value>  USI setoption sent to engine1 after usiok, before isready (repeatable)"
    );
    eprintln!("  --engine-option2 <Name=Value>  same, for engine2 (repeatable)");
    eprintln!(
        "  --transcript <file>  append one JSON line per move (ts/pid/side/sfen/legal-moves/bestmove)"
    );
}

// ---- Game runner ----
