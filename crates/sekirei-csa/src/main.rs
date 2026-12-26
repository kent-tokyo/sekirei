//! Sekirei CSA client — connects to a floodgate server and plays games.
//!
//! Usage:
//!
//! ```text
//! sekirei-csa --user <name> --password <pass> [OPTIONS]
//!
//! Options:
//!   --server <host>    (default: wdoor.c.u-tokyo.ac.jp)
//!   --port <port>      (default: 4081)
//!   --game <id>        (default: floodgate-300-10F)
//!   --hash <MB>        hash table size (default: 256)
//!   --time-policy <standard|legacy>  per-move time policy (default: standard)
//!   --move-overhead <ms> transport allowance for the standard policy (default: 200)
//!   --fischer-time-policy <legacy|bank-reserve>  Fischer budget under the legacy policy
//!   --entering-king-rule <off|csa27>  opt-in 27-point declaration
//!   --weights <file>   NNUE weight file
//!   --fv-scale <n>     HalfKP output divisor (1..=128, default: 24)
//!   --record-dir <dir> local CSA record directory (default: data/floodgate)
//!   --analysis-dir <dir> optional per-game search JSONL directory
//!   --record-failure <abort|continue> on a record/analysis write failure,
//!                      abort the game (default) or keep playing (tournaments)
//!   --root-candidates <moves> comma-separated USI root moves for diagnostics
//!   --run-manifest <file> write active startup settings as JSON
//!   --status-file <file>  write atomic runtime state for a supervisor
//!   --status-journal <file> append runtime state transitions as JSONL
//!   --resign <cp>      resign threshold centipawns (default: 2000)
//!   --depth <n>        max search depth (default: 50)
//!   --loop             reconnect after each game for continuous play
//!   --max-games <n>    stop after n completed game attempts (requires --loop)
//!   --completed-attempts <n> resume a bounded batch from an earlier process
//!   --active-receive-deadline-seconds <n> override the per-response active-game silence bound
//!   --probe-link       while the opponent thinks, send an LF after 40 s of
//!                      silence; exit if a server that answered before stops
//! ```

mod moves;
mod protocol;

use std::time::Duration;

use protocol::{
    Config, CsaClient, EvaluationMode, FischerTimePolicy, LinkProbeTiming, ServerDialect,
    TimePolicy, write_reconnect_exhausted_progress, write_runtime_status_progress,
};
use sekirei_core::entering_king::EnteringKingRule;

const POST_GAME_RECONNECT_LIMIT: u32 = 3;

fn main() {
    let exit_code = run();
    if exit_code != 0 {
        std::process::exit(exit_code);
    }
}

fn run() -> i32 {
    let _ = dotenvy::dotenv();
    let config = parse_args().unwrap_or_else(|e| {
        sekirei_core::elog!("error: {e}");
        print_usage();
        std::process::exit(64);
    });

    // Parallel search runs on the Rayon workers, which need the same stack as
    // the recursive search assumes.
    let pool = rayon::ThreadPoolBuilder::new()
        .stack_size(sekirei_core::search::RECURSIVE_SEARCH_STACK_BYTES)
        .num_threads(config.threads.unwrap_or(0));
    if let Err(error) = pool.build_global() {
        sekirei_core::elog!("[csa] failed to configure Rayon workers: {error}");
        return 64;
    }
    sekirei_core::elog!("[csa] Rayon workers {}", rayon::current_num_threads());

    sekirei_core::halfkp::set_fv_scale(config.fv_scale).expect("FV_SCALE was validated");
    sekirei_core::elog!("[csa] FV_SCALE {}", sekirei_core::halfkp::fv_scale());
    if config.evaluation == EvaluationMode::Nnue {
        let path = config.weights_path.as_deref().expect("NNUE path validated");
        match sekirei_core::nnue::load_evaluator(path) {
            Ok(format) => sekirei_core::elog!(
                "[csa] NNUE weights loaded from {} ({})",
                path.display(),
                format.as_str()
            ),
            Err(error) => {
                sekirei_core::elog!("[csa] NNUE weight load failed before connect: {error}");
                std::process::exit(2);
            }
        }
    }
    if let Some(path) = config.run_manifest.as_deref()
        && let Err(error) = write_run_manifest(path, &config)
    {
        sekirei_core::elog!("[csa] run manifest unavailable: {error}");
        std::process::exit(3);
    }

    let mut attempts = 0u32;
    let mut post_game_reconnect_attempts = 0u32;
    let mut recovering_post_game_disconnect = false;
    let mut completed_attempts = config.initial_completed_attempts;
    loop {
        let completed_before_connection = completed_attempts;
        match CsaClient::connect_with_progress(config.clone(), completed_attempts) {
            Ok(mut client) => match client.run(&mut completed_attempts) {
                Ok(()) => {
                    if client.has_terminal_client_error() {
                        // Do not let the outer keep-alive loop reconnect after
                        // a permanent recording/configuration failure.
                        return 3;
                    }
                    if config
                        .max_games
                        .is_some_and(|limit| completed_attempts >= limit)
                    {
                        return 0;
                    }
                    attempts = 0;
                }
                Err(e) => {
                    if client.has_terminal_client_error() {
                        sekirei_core::elog!("[csa] terminal client error: {e}");
                        return 3;
                    }
                    // A REJECT is a clean game boundary: floodgate closes the
                    // socket after it, so reconnect as after a finished game.
                    let made_progress = completed_attempts > completed_before_connection
                        || client.saw_game_reject();
                    let retryable_boundary = client.can_reconnect_after_run_error(&e)
                        && (made_progress || recovering_post_game_disconnect)
                        && config
                            .max_games
                            .is_some_and(|limit| completed_attempts < limit);
                    if retryable_boundary {
                        if made_progress {
                            post_game_reconnect_attempts = 0;
                        }
                        if let Some(next_attempt) = next_post_game_reconnect_attempt(
                            post_game_reconnect_attempts,
                            POST_GAME_RECONNECT_LIMIT,
                        ) {
                            post_game_reconnect_attempts = next_attempt;
                            recovering_post_game_disconnect = true;
                            attempts = 0;
                            client.mark_reconnect_pending(completed_attempts);
                            sekirei_core::elog!(
                                "[csa] post-game connection error: {e}; reconnecting \
                                 ({post_game_reconnect_attempts}/{POST_GAME_RECONNECT_LIMIT})"
                            );
                            continue;
                        }
                        if let Err(status_error) =
                            client.mark_reconnect_exhausted(completed_attempts)
                        {
                            sekirei_core::elog!(
                                "[csa] reconnect terminal status unavailable: {status_error}"
                            );
                        }
                        sekirei_core::elog!(
                            "[csa] post-game reconnect exhausted after \
                             {POST_GAME_RECONNECT_LIMIT} attempts: {e}"
                        );
                        return 1;
                    }
                    client.mark_run_error(completed_attempts);
                    // A failure after authentication is terminal for this
                    // process generation.  Retrying inside `--loop` used to
                    // leave bounded one-shot runs alive indefinitely after
                    // their status had already become `client_error`.
                    // Supervisors may decide whether a new generation is
                    // appropriate; this process must exit non-zero now.
                    sekirei_core::elog!("[csa] run error: {e}");
                    return 1;
                }
            },
            Err(e) => {
                if e.kind() == std::io::ErrorKind::InvalidData {
                    write_runtime_status_progress(
                        &config,
                        "client_error",
                        Some("protocol_error"),
                        completed_attempts,
                        Some("invalid_server_line"),
                    );
                    sekirei_core::elog!("[csa] terminal protocol error during connect: {e}");
                    return 3;
                }
                attempts += 1;
                if recovering_post_game_disconnect {
                    if let Some(next_attempt) = next_post_game_reconnect_attempt(
                        post_game_reconnect_attempts,
                        POST_GAME_RECONNECT_LIMIT,
                    ) {
                        post_game_reconnect_attempts = next_attempt;
                        write_runtime_status_progress(
                            &config,
                            "reconnecting",
                            Some("connect_error"),
                            completed_attempts,
                            None,
                        );
                    } else {
                        if let Err(status_error) =
                            write_reconnect_exhausted_progress(&config, completed_attempts)
                        {
                            sekirei_core::elog!(
                                "[csa] reconnect terminal status unavailable: {status_error}"
                            );
                        }
                        sekirei_core::elog!(
                            "[csa] post-game reconnect exhausted after \
                             {POST_GAME_RECONNECT_LIMIT} attempts: {e}"
                        );
                        return 1;
                    }
                } else {
                    write_runtime_status_progress(
                        &config,
                        "connection_error",
                        Some("connect_error"),
                        completed_attempts,
                        None,
                    );
                }
                sekirei_core::elog!("[csa] connect failed (attempt {attempts}): {e}");
                if !config.keep_alive {
                    return 1;
                }
            }
        }

        if !config.keep_alive {
            return 0;
        }
        let wait = config.dialect.retry_wait_seconds(attempts);
        sekirei_core::elog!("[csa] retrying in {wait}s…");
        std::thread::sleep(Duration::from_secs(wait));
    }
}

fn next_post_game_reconnect_attempt(current: u32, limit: u32) -> Option<u32> {
    let next = current.saturating_add(1);
    (next <= limit).then_some(next)
}

fn parse_args() -> Result<Config, String> {
    parse_args_with_args(std::env::args().skip(1).collect())
}

fn parse_args_with_args(argv: Vec<String>) -> Result<Config, String> {
    let mut cfg = Config::default();
    let mut trip: Option<String> = None;
    let mut evaluation_explicit = false;
    let mut i = 0;

    while i < argv.len() {
        match argv[i].as_str() {
            "--server" => {
                i += 1;
                cfg.server = arg(&argv, i)?;
            }
            "--port" => {
                i += 1;
                cfg.port = arg(&argv, i)?.parse().map_err(|e| format!("--port: {e}"))?;
            }
            "--protocol" => {
                i += 1;
                cfg.dialect = match arg(&argv, i)?.as_str() {
                    "floodgate" => ServerDialect::Floodgate,
                    "csa" => ServerDialect::Csa,
                    value => return Err(format!("--protocol: unsupported mode {value}")),
                };
            }
            "--user" => {
                i += 1;
                cfg.user = arg(&argv, i)?;
            }
            "--password" => {
                i += 1;
                cfg.password = arg(&argv, i)?;
            }
            "--trip" => {
                i += 1;
                trip = Some(arg(&argv, i)?);
            }
            "--game" => {
                i += 1;
                cfg.game_id = arg(&argv, i)?;
            }
            "--hash" => {
                i += 1;
                cfg.hash_mb = arg(&argv, i)?.parse().map_err(|e| format!("--hash: {e}"))?;
            }
            "--time-policy" => {
                i += 1;
                cfg.time_policy = match arg(&argv, i)?.as_str() {
                    "standard" => TimePolicy::Standard,
                    "legacy" => TimePolicy::Legacy,
                    value => return Err(format!("--time-policy: unsupported mode {value}")),
                };
            }
            "--move-overhead" => {
                i += 1;
                cfg.move_overhead_ms = arg(&argv, i)?
                    .parse()
                    .ok()
                    .filter(|ms| *ms <= 10_000)
                    .ok_or_else(|| "--move-overhead must be in 0..=10000 ms".to_string())?;
            }
            "--fischer-time-policy" => {
                i += 1;
                cfg.fischer_time_policy = match arg(&argv, i)?.as_str() {
                    "legacy" => FischerTimePolicy::Legacy,
                    "bank-reserve" => FischerTimePolicy::BankReserve,
                    value => {
                        return Err(format!("--fischer-time-policy: unsupported mode {value}"));
                    }
                };
            }
            "--entering-king-rule" => {
                i += 1;
                cfg.entering_king_rule = match arg(&argv, i)?.as_str() {
                    "off" => EnteringKingRule::NoEnteringKing,
                    "csa27" => EnteringKingRule::CsaRule27,
                    value => return Err(format!("--entering-king-rule: unsupported mode {value}")),
                };
            }
            "--resign" => {
                i += 1;
                cfg.resign_score = -(arg(&argv, i)?
                    .parse::<i32>()
                    .map_err(|e| format!("--resign: {e}"))?);
            }
            "--depth" => {
                i += 1;
                cfg.max_depth = arg(&argv, i)?
                    .parse()
                    .map_err(|e| format!("--depth: {e}"))?;
            }
            "--weights" => {
                i += 1;
                let path = arg(&argv, i)?;
                if path.is_empty() {
                    return Err("--weights requires a non-empty path".into());
                }
                if evaluation_explicit && cfg.evaluation == EvaluationMode::Material {
                    return Err("--weights cannot be combined with --eval material".into());
                }
                cfg.weights_path = Some(path.into());
                cfg.evaluation = EvaluationMode::Nnue;
                evaluation_explicit = true;
            }
            "--fv-scale" => {
                i += 1;
                let scale = arg(&argv, i)?
                    .parse::<i32>()
                    .map_err(|_| "--fv-scale must be in 1..=128".to_string())?;
                if !(1..=128).contains(&scale) {
                    return Err("--fv-scale must be in 1..=128".into());
                }
                cfg.fv_scale = scale;
            }
            "--threads" => {
                i += 1;
                let threads = arg(&argv, i)?
                    .parse::<usize>()
                    .map_err(|_| "--threads must be in 1..=64".to_string())?;
                if !(1..=64).contains(&threads) {
                    return Err("--threads must be in 1..=64".into());
                }
                cfg.threads = Some(threads);
            }
            "--eval" => {
                i += 1;
                evaluation_explicit = true;
                cfg.evaluation = match arg(&argv, i)?.as_str() {
                    "material" => EvaluationMode::Material,
                    "nnue" => EvaluationMode::Nnue,
                    value => return Err(format!("--eval: unsupported mode {value}")),
                };
            }
            "--record-dir" => {
                i += 1;
                cfg.record_dir = arg(&argv, i)?.into();
            }
            "--analysis-dir" => {
                i += 1;
                cfg.analysis_dir = Some(arg(&argv, i)?.into());
            }
            "--record-failure" => {
                i += 1;
                cfg.record_best_effort = match arg(&argv, i)?.as_str() {
                    "abort" => false,
                    "continue" => true,
                    other => {
                        return Err(format!(
                            "--record-failure must be abort or continue, got {other}"
                        ));
                    }
                };
            }
            "--run-manifest" => {
                i += 1;
                cfg.run_manifest = Some(arg(&argv, i)?.into());
            }
            "--status-file" => {
                i += 1;
                cfg.status_file = Some(arg(&argv, i)?.into());
            }
            "--status-journal" => {
                i += 1;
                cfg.status_journal = Some(arg(&argv, i)?.into());
            }
            "--root-candidates" => {
                i += 1;
                let value = arg(&argv, i)?;
                cfg.root_candidates = value
                    .split(',')
                    .map(str::trim)
                    .filter(|move_usi| !move_usi.is_empty())
                    .map(str::to_owned)
                    .collect();
                if cfg.root_candidates.is_empty() {
                    return Err("--root-candidates requires at least one USI move".into());
                }
            }
            "--ponder" => {
                cfg.ponder = true;
            }
            "--loop" => {
                cfg.keep_alive = true;
            }
            "--max-games" => {
                i += 1;
                let value = arg(&argv, i)?
                    .parse::<u32>()
                    .map_err(|error| format!("--max-games: {error}"))?;
                if value == 0 {
                    return Err("--max-games must be at least 1".into());
                }
                cfg.max_games = Some(value);
            }
            "--completed-attempts" => {
                i += 1;
                cfg.initial_completed_attempts = arg(&argv, i)?
                    .parse::<u32>()
                    .map_err(|error| format!("--completed-attempts: {error}"))?;
            }
            "--probe-link" => {
                cfg.link_probe = Some(LinkProbeTiming::DEFAULT);
            }
            "--active-receive-deadline-seconds" => {
                i += 1;
                let seconds = arg(&argv, i)?
                    .parse::<u64>()
                    .map_err(|error| format!("--active-receive-deadline-seconds: {error}"))?;
                if !(1..=40 * 60).contains(&seconds) {
                    return Err("--active-receive-deadline-seconds must be 1..=2400".into());
                }
                cfg.active_receive_deadline_override = Some(Duration::from_secs(seconds));
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    if cfg.user == "anonymous"
        && let Ok(user) = std::env::var("FLOODGATE_ACCOUNT")
    {
        cfg.user = user;
    }
    // Build password from trip after all args parsed (so --game order doesn't matter)
    if let Some(t) = trip {
        cfg.password = format!("{},{}", cfg.game_id, t);
    } else if cfg.password == Config::default().password
        && let Ok(t) = std::env::var("FLOODGATE_TRIP")
    {
        cfg.password = format!("{},{}", cfg.game_id, t);
    }

    if cfg.user == "anonymous" {
        sekirei_core::elog!("warning: no --user specified, using 'anonymous'");
    }
    if cfg.keep_alive && !evaluation_explicit {
        return Err(
            "--loop requires explicit --eval material|nnue (and --weights for nnue)".into(),
        );
    }
    if cfg.max_games.is_some() && !cfg.keep_alive {
        return Err("--max-games requires --loop".into());
    }
    if cfg.initial_completed_attempts > 0 && !cfg.keep_alive {
        return Err("--completed-attempts requires --loop".into());
    }
    if cfg
        .max_games
        .is_some_and(|limit| cfg.initial_completed_attempts > limit)
    {
        return Err("--completed-attempts cannot exceed --max-games".into());
    }
    match cfg.evaluation {
        EvaluationMode::Material if cfg.weights_path.is_some() => {
            return Err("--weights cannot be combined with --eval material".into());
        }
        EvaluationMode::Nnue if cfg.weights_path.is_none() => {
            return Err("--eval nnue requires --weights <file>".into());
        }
        _ => {}
    }
    Ok(cfg)
}

struct RunManifest<'a> {
    config: &'a Config,
    binary: &'a std::path::Path,
    binary_bytes: u64,
    weights_active: bool,
    fv_scale: i32,
    threads: usize,
}

impl RunManifest<'_> {
    fn to_json(&self) -> serde_json::Value {
        let config = self.config;
        serde_json::json!({
            "schema": "sekirei.csa-run-manifest.v1",
            "status": "active",
            "engine": "sekirei",
            "engine_version": env!("CARGO_PKG_VERSION"),
            "source_revision": option_env!("GIT_COMMIT").unwrap_or("unknown"),
            "binary": {
                "path": self.binary,
                "bytes": self.binary_bytes,
                "sha256": "deferred_to_finalize_csa_run_manifest",
            },
            "evaluation": config.evaluation.as_str(),
            "fv_scale": self.fv_scale,
            "threads": self.threads,
            "weights": {
                "path": config.weights_path,
                "active": self.weights_active,
                "sha256": "deferred_to_finalize_csa_run_manifest",
            },
            "search_backend": "alpha_beta",
            "hash_mb": config.hash_mb,
            "time_policy": config.time_policy.as_str(),
            "move_overhead_ms": config.move_overhead_ms,
            "fischer_time_policy": config.fischer_time_policy.as_str(),
            "entering_king_rule": match config.entering_king_rule {
                EnteringKingRule::NoEnteringKing => "off",
                EnteringKingRule::CsaRule27 => "csa27",
            },
            "max_depth": config.max_depth,
            "resign_score_cp": config.resign_score,
            "ponder": if config.ponder { "enabled" } else { "disabled" },
            "analysis_record_schema": "sekirei.analysis-record.v3",
            "keep_alive": config.keep_alive,
            "max_games": config.max_games,
            "completed_attempts": config.initial_completed_attempts,
            "terminal_stop_reason": null,
            "game_id": config.game_id,
            "server": config.server,
            "protocol": config.dialect.as_str(),
            "port": config.port,
            "record_dir": config.record_dir,
            "analysis_dir": config.analysis_dir,
            "record_failure": if config.record_best_effort { "continue" } else { "abort" },
            "active_receive": {
                "poll_seconds": config.active_receive_poll.as_secs(),
                "deadline_override_seconds": config.active_receive_deadline_override.map(|value| value.as_secs()),
                "default_policy": "twice_opponent_remaining_plus_twice_period_plus_120s_clamped_300s_to_2400s;own_echo_120s",
            },
        })
    }
}

fn write_run_manifest(
    path: &std::path::Path,
    config: &Config,
) -> Result<(), Box<dyn std::error::Error>> {
    let binary = std::env::current_exe()?;
    let manifest = RunManifest {
        config,
        binary: &binary,
        binary_bytes: std::fs::metadata(&binary)?.len(),
        weights_active: sekirei_core::nnue::weights_active() || sekirei_core::halfkp::is_active(),
        fv_scale: sekirei_core::halfkp::fv_scale(),
        threads: rayon::current_num_threads(),
    };
    let document = manifest.to_json();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, serde_json::to_vec_pretty(&document)?)?;
    std::fs::rename(temporary, path)?;
    Ok(())
}

fn arg(argv: &[String], i: usize) -> Result<String, String> {
    argv.get(i)
        .cloned()
        .ok_or_else(|| "missing argument value".to_string())
}

fn print_usage() {
    sekirei_core::elog!(
        "Usage: sekirei-csa --user <name> [--trip <secret> | --password <pass>] [OPTIONS]"
    );
    sekirei_core::elog!();
    sekirei_core::elog!("  Account: set FLOODGATE_ACCOUNT env var or use --user <name>");
    sekirei_core::elog!("  Trip (recommended): set FLOODGATE_TRIP env var or use --trip <secret>");
    sekirei_core::elog!("  Password is built automatically as \"<game-id>,<trip>\"");
    sekirei_core::elog!();
    sekirei_core::elog!("  --server <host>    floodgate server (default: wdoor.c.u-tokyo.ac.jp)");
    sekirei_core::elog!("  --port <port>      TCP port (default: 4081)");
    sekirei_core::elog!(
        "  --protocol <floodgate|csa>  csa sends only CSA 1.2.1 commands, for tournament servers (default: floodgate)"
    );
    sekirei_core::elog!("  --game <id>        game ID (default: floodgate-300-10F)");
    sekirei_core::elog!("  --hash <MB>        hash table MB (default: 256)");
    sekirei_core::elog!(
        "  --time-policy <standard|legacy>  per-move time policy (default: standard)"
    );
    sekirei_core::elog!(
        "  --move-overhead <ms> transport allowance for --time-policy standard (default: 200)"
    );
    sekirei_core::elog!(
        "  --fischer-time-policy <legacy|bank-reserve>  Fischer budget under --time-policy legacy"
    );
    sekirei_core::elog!("  --entering-king-rule <off|csa27>  declaration rule (default: off)");
    sekirei_core::elog!("  --weights <file>   NNUE weight file");
    sekirei_core::elog!("  --fv-scale <n>     HalfKP output divisor (1..=128, default: 24)");
    sekirei_core::elog!("  --threads <n>      Rayon workers (1..=64, default: automatic)");
    sekirei_core::elog!("  --ponder           search on the opponent's time (default: off)");
    sekirei_core::elog!("  --eval <mode>      material or nnue (default: material)");
    sekirei_core::elog!(
        "  --record-dir <dir> local CSA record directory (default: data/floodgate)"
    );
    sekirei_core::elog!(
        "  --analysis-dir <dir> per-game search summary JSONL (disabled by default)"
    );
    sekirei_core::elog!(
        "  --record-failure <abort|continue> abort the game on a record write failure (default) or keep playing"
    );
    sekirei_core::elog!("  --root-candidates <moves> comma-separated USI diagnostic root moves");
    sekirei_core::elog!("  --run-manifest <file> active startup settings JSON");
    sekirei_core::elog!("  --status-file <file>  atomic runtime state for supervisor");
    sekirei_core::elog!("  --status-journal <file> append runtime state transitions as JSONL");
    sekirei_core::elog!("  --resign <cp>      resign threshold in centipawns (default: 2000)");
    sekirei_core::elog!("  --depth <n>        max search depth (default: 50)");
    sekirei_core::elog!("  --loop             reconnect after each game");
    sekirei_core::elog!("  --max-games <n>    stop after n game attempts (requires --loop)");
    sekirei_core::elog!("  --completed-attempts <n> resume a bounded batch (requires --loop)");
    sekirei_core::elog!(
        "  --active-receive-deadline-seconds <n> active-game response deadline override (1..=2400)\n\
         \x20 --probe-link       send an LF to a silent server while the opponent thinks"
    );
}

#[cfg(test)]
mod tests {
    use super::{
        Config, EvaluationMode, FischerTimePolicy, next_post_game_reconnect_attempt,
        write_run_manifest,
    };
    use std::fs;

    #[test]
    fn record_failure_policy_parses_and_defaults_to_abort() {
        assert!(!parse_args_from([]).unwrap().record_best_effort);
        assert!(
            parse_args_from(["--record-failure", "continue"])
                .unwrap()
                .record_best_effort
        );
        assert!(
            !parse_args_from(["--record-failure", "abort"])
                .unwrap()
                .record_best_effort
        );
        assert!(parse_args_from(["--record-failure", "ignore"]).is_err());
    }

    #[test]
    fn run_manifest_contains_active_contract_without_credentials() {
        let path = std::env::temp_dir().join(format!(
            "sekirei-csa-run-manifest-{}.json",
            std::process::id()
        ));
        let config = Config {
            evaluation: EvaluationMode::Material,
            hash_mb: 64,
            max_depth: 7,
            resign_score: -1234,
            password: "must-not-be-recorded".into(),
            ..Config::default()
        };
        write_run_manifest(&path, &config).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("sekirei.csa-run-manifest.v1"));
        assert!(text.contains("\"status\": \"active\""));
        assert!(text.contains("\"hash_mb\": 64"));
        assert!(text.contains("\"fischer_time_policy\": \"legacy\""));
        assert!(text.contains("\"max_depth\": 7"));
        assert!(text.contains("\"resign_score_cp\": -1234"));
        assert!(text.contains("\"fv_scale\": 24"));
        assert!(text.contains(&format!("\"threads\": {}", rayon::current_num_threads())));
        assert!(text.contains("\"active\": false"));
        assert!(text.contains("\"analysis_record_schema\": \"sekirei.analysis-record.v3\""));
        assert!(text.contains("\"keep_alive\": false"));
        assert!(text.contains("\"record_dir\": \"data/floodgate\""));
        assert!(text.contains("deferred_to_finalize_csa_run_manifest"));
        assert!(!text.contains("must-not-be-recorded"));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn protocol_option_selects_the_server_dialect() {
        use super::ServerDialect;
        assert_eq!(
            parse_args_from(["--user", "a"]).unwrap().dialect,
            ServerDialect::Floodgate
        );
        assert_eq!(
            parse_args_from(["--protocol", "csa"]).unwrap().dialect,
            ServerDialect::Csa
        );
        assert!(parse_args_from(["--protocol", "other"]).is_err());
        let waits = |dialect: ServerDialect| [0, 1, 9].map(|n| dialect.retry_wait_seconds(n));
        assert_eq!(waits(ServerDialect::Floodgate), [0, 30, 120]);
        assert_eq!(waits(ServerDialect::Csa), [0, 1, 5]);
    }

    #[test]
    fn post_game_reconnect_budget_is_bounded() {
        assert_eq!(next_post_game_reconnect_attempt(0, 3), Some(1));
        assert_eq!(next_post_game_reconnect_attempt(1, 3), Some(2));
        assert_eq!(next_post_game_reconnect_attempt(2, 3), Some(3));
        assert_eq!(next_post_game_reconnect_attempt(3, 3), None);
        assert_eq!(next_post_game_reconnect_attempt(u32::MAX, 3), None);
    }

    #[test]
    fn unattended_loop_requires_explicit_evaluation_mode() {
        let error = parse_args_from(["--loop"]);
        assert!(error.is_err());
        assert!(matches!(error, Err(message) if message.contains("explicit --eval")));
    }

    #[test]
    fn unattended_loop_accepts_explicit_material_mode() {
        let config = parse_args_from(["--loop", "--eval", "material"]).unwrap();
        assert!(config.keep_alive);
        assert_eq!(config.evaluation, EvaluationMode::Material);
    }

    #[test]
    fn fischer_budget_policy_is_explicit_and_validated() {
        assert_eq!(
            Config::default().fischer_time_policy,
            FischerTimePolicy::Legacy
        );
        let selected = parse_args_from(["--fischer-time-policy", "bank-reserve"]).unwrap();
        assert_eq!(selected.fischer_time_policy, FischerTimePolicy::BankReserve);
        assert!(parse_args_from(["--fischer-time-policy", "other"]).is_err());
    }

    #[test]
    fn entering_king_rule_is_explicit_and_validated() {
        use sekirei_core::entering_king::EnteringKingRule;
        assert_eq!(
            Config::default().entering_king_rule,
            EnteringKingRule::NoEnteringKing
        );
        let selected = parse_args_from(["--entering-king-rule", "csa27"]).unwrap();
        assert_eq!(selected.entering_king_rule, EnteringKingRule::CsaRule27);
        assert!(parse_args_from(["--entering-king-rule", "other"]).is_err());
    }

    #[test]
    fn bounded_loop_requires_a_positive_limit_and_explicit_loop() {
        let config = parse_args_from(["--loop", "--max-games", "5", "--eval", "material"]).unwrap();
        assert_eq!(config.max_games, Some(5));

        let zero = parse_args_from(["--loop", "--max-games", "0", "--eval", "material"]);
        assert!(matches!(zero, Err(message) if message.contains("at least 1")));

        let missing_loop = parse_args_from(["--max-games", "5"]);
        assert!(matches!(missing_loop, Err(message) if message.contains("requires --loop")));

        let resumed = parse_args_from([
            "--loop",
            "--max-games",
            "14",
            "--completed-attempts",
            "7",
            "--eval",
            "material",
        ])
        .unwrap();
        assert_eq!(resumed.initial_completed_attempts, 7);

        let without_loop = parse_args_from(["--completed-attempts", "7"]);
        assert!(matches!(without_loop, Err(message) if message.contains("requires --loop")));

        let past_limit = parse_args_from([
            "--loop",
            "--max-games",
            "7",
            "--completed-attempts",
            "8",
            "--eval",
            "material",
        ]);
        assert!(matches!(past_limit, Err(message) if message.contains("cannot exceed")));
    }

    #[test]
    fn active_receive_deadline_override_is_bounded() {
        use std::time::Duration;
        let config = parse_args_from(["--active-receive-deadline-seconds", "90"]).unwrap();
        assert_eq!(
            config.active_receive_deadline_override,
            Some(Duration::from_secs(90))
        );
        for value in ["0", "2401", "invalid"] {
            assert!(parse_args_from(["--active-receive-deadline-seconds", value]).is_err());
        }
    }

    #[test]
    fn status_file_is_parsed_without_affecting_run_contract() {
        let config = parse_args_from([
            "--status-file",
            "/tmp/sekirei-status.json",
            "--status-journal",
            "/tmp/sekirei-status.jsonl",
        ])
        .unwrap();
        assert_eq!(
            config.status_file.as_deref(),
            Some(std::path::Path::new("/tmp/sekirei-status.json"))
        );
        assert_eq!(
            config.status_journal.as_deref(),
            Some(std::path::Path::new("/tmp/sekirei-status.jsonl"))
        );
        assert_eq!(config.evaluation, EvaluationMode::Material);
    }

    #[test]
    fn evaluator_configuration_rejects_missing_or_conflicting_weights() {
        let missing = parse_args_from(["--eval", "nnue"]);
        assert!(matches!(missing, Err(message) if message.contains("requires --weights")));

        let empty = parse_args_from(["--weights", ""]);
        assert!(matches!(empty, Err(message) if message.contains("non-empty path")));

        let conflicting = parse_args_from(["--eval", "material", "--weights", "weights.bin"]);
        assert!(matches!(conflicting, Err(message) if message.contains("cannot be combined")));
    }

    #[test]
    fn halfkp_fv_scale_defaults_to_24_and_accepts_usi_range() {
        assert_eq!(parse_args_from([]).unwrap().fv_scale, 24);
        for value in ["1", "24", "128"] {
            let config = parse_args_from(["--fv-scale", value]).unwrap();
            assert_eq!(config.fv_scale.to_string(), value);
        }
        for value in ["0", "129", "-1", "invalid", "2147483648"] {
            let error = parse_args_from(["--fv-scale", value]);
            assert!(matches!(error, Err(message) if message.contains("1..=128")));
        }
        assert!(parse_args_from(["--fv-scale"]).is_err());
    }

    #[test]
    fn pondering_is_off_by_default() {
        assert!(!parse_args_from([]).unwrap().ponder);
        assert!(parse_args_from(["--ponder"]).unwrap().ponder);
    }

    #[test]
    fn explicit_csa_threads_are_bounded() {
        assert_eq!(parse_args_from([]).unwrap().threads, None);
        assert_eq!(
            parse_args_from(["--threads", "4"]).unwrap().threads,
            Some(4)
        );
        for value in ["0", "65", "invalid"] {
            assert!(parse_args_from(["--threads", value]).is_err());
        }
    }

    #[test]
    fn root_candidates_are_an_explicit_diagnostic_option() {
        let config = parse_args_from(["--root-candidates", "7g7f, 2g2f"]).unwrap();
        assert_eq!(config.root_candidates, ["7g7f", "2g2f"]);
        let empty = parse_args_from(["--root-candidates", ","]);
        assert!(matches!(empty, Err(message) if message.contains("at least one USI move")));
    }

    fn parse_args_from<const N: usize>(args: [&str; N]) -> Result<Config, String> {
        super::parse_args_with_args(args.iter().map(|value| (*value).to_owned()).collect())
    }
}
