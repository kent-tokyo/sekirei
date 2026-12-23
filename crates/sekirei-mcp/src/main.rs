//! `sekirei-mcp`: a Model Context Protocol server for the Sekirei shogi engine.
//!
//! It speaks MCP (JSON-RPC 2.0, one message per line) on stdin/stdout and
//! drives a USI engine, `sekirei` by default, as a child process. See
//! `docs/mcp.md` for client setup.

mod position;
mod server;
mod usi;

use std::io::{BufRead, Write};
use std::path::PathBuf;

use serde_json::{Value, json};

use crate::server::{Server, ServerConfig};
use crate::usi::EngineConfig;

const USAGE: &str = "\
Usage: sekirei-mcp [--engine PATH] [--option NAME=VALUE]... [--max-time-ms MS]

MCP server (stdio) for the Sekirei shogi engine.

  --engine PATH          USI engine to run (default: $SEKIREI_ENGINE, else the
                         `sekirei` binary next to this one, else `sekirei` on PATH)
  --option NAME=VALUE    USI option sent once at start-up, e.g. EvalFile=/path/nn.bin
                         or Threads=4 (repeatable)
  --max-time-ms MS       Longest single search a client may request (default 60000)
  -h, --help             Show this help
  -V, --version          Show the version";

fn default_engine_path() -> PathBuf {
    if let Some(path) = std::env::var_os("SEKIREI_ENGINE") {
        return PathBuf::from(path);
    }
    let name = format!("sekirei{}", std::env::consts::EXE_SUFFIX);
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
    {
        let sibling = dir.join(&name);
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from(name)
}

fn parse_args() -> Result<ServerConfig, String> {
    let mut engine = None;
    let mut options = Vec::new();
    let mut max_time_ms = 60_000;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or(format!("{flag} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("sekirei-mcp {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--engine" => engine = Some(PathBuf::from(value("--engine")?)),
            "--option" => {
                let raw = value("--option")?;
                let (name, val) = raw
                    .split_once('=')
                    .ok_or(format!("--option expects NAME=VALUE, got {raw:?}"))?;
                if raw.contains(['\n', '\r']) || name.trim().is_empty() {
                    return Err(format!("invalid --option {raw:?}"));
                }
                options.push((name.trim().to_string(), val.to_string()));
            }
            "--max-time-ms" => {
                max_time_ms = value("--max-time-ms")?
                    .parse::<u64>()
                    .ok()
                    .filter(|&v| v > 0)
                    .ok_or("--max-time-ms needs a positive integer")?;
            }
            other => return Err(format!("unknown argument {other:?}\n\n{USAGE}")),
        }
    }
    Ok(ServerConfig {
        engine: EngineConfig {
            path: engine.unwrap_or_else(default_engine_path),
            options,
        },
        max_time_ms,
    })
}

fn main() {
    let config = match parse_args() {
        Ok(config) => config,
        Err(message) => {
            eprintln!("sekirei-mcp: {message}");
            std::process::exit(2);
        }
    };
    let mut server = Server::new(config);
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(Value::Array(_)) => Some(json!({"jsonrpc": "2.0", "id": null,
                "error": {"code": -32600, "message": "batch requests are not supported"}})),
            Ok(message) => server.handle(&message),
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null,
                "error": {"code": -32700, "message": format!("parse error: {e}")}})),
        };
        if let Some(reply) = reply
            && writeln!(stdout, "{reply}")
                .and_then(|_| stdout.flush())
                .is_err()
        {
            break;
        }
    }
}
