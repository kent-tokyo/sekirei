//! MCP (Model Context Protocol) request handling over JSON-RPC 2.0.

use std::time::Duration;

use serde_json::{Value, json};

use crate::position::{self, side_name};
use crate::usi::{Engine, EngineConfig, MateResult, SEARCH_GRACE};

/// Protocol revisions this server speaks, newest first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// Largest MultiPV a client may ask for.
pub const MAX_MULTIPV: u64 = 16;
/// Search time used when a request names no limit.
pub const DEFAULT_MOVETIME_MS: u64 = 1_000;
/// Mate-search time used when a request names none.
pub const DEFAULT_MATE_TIME_MS: u64 = 5_000;

/// Server settings from the command line.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub engine: EngineConfig,
    /// Upper bound on any one search, in milliseconds.
    pub max_time_ms: u64,
}

/// Server state: the configuration and the engine, started on first use.
pub struct Server {
    config: ServerConfig,
    engine: Option<Engine>,
}

/// A JSON-RPC error.
struct RpcError {
    code: i64,
    message: String,
}

impl RpcError {
    fn invalid_params(message: impl Into<String>) -> Self {
        RpcError {
            code: -32602,
            message: message.into(),
        }
    }
}

impl Server {
    pub fn new(config: ServerConfig) -> Self {
        Server {
            config,
            engine: None,
        }
    }

    /// Handle one JSON-RPC message. Returns the response, or `None` for
    /// notifications and responses from the client.
    pub fn handle(&mut self, message: &Value) -> Option<Value> {
        let id = message.get("id").cloned();
        let Some(method) = message.get("method").and_then(Value::as_str) else {
            // A response to a request we never send, or garbage with an id.
            return id
                .filter(|_| message.get("result").is_none() && message.get("error").is_none())
                .map(|id| error_response(id, -32600, "invalid request"));
        };
        let id = id?; // notifications get no answer
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let result = match method {
            "initialize" => Ok(initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => self.call_tool(&params),
            _ => Err(RpcError {
                code: -32601,
                message: format!("method not found: {method}"),
            }),
        };
        Some(match result {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(e) => error_response(id, e.code, &e.message),
        })
    }

    fn call_tool(&mut self, params: &Value) -> Result<Value, RpcError> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_params("tools/call needs a tool name"))?;
        let args = params.get("arguments").cloned().unwrap_or(json!({}));
        if !args.is_object() {
            return Err(RpcError::invalid_params("tool arguments must be an object"));
        }
        let outcome = match name {
            "legal_moves" => legal_moves(&args),
            "analyze_position" => self.analyze_position(&args),
            "solve_mate" => self.solve_mate(&args),
            "engine_info" => self.engine_info(),
            _ => return Err(RpcError::invalid_params(format!("unknown tool: {name}"))),
        };
        Ok(match outcome {
            Ok(value) => tool_result(value, false),
            Err(message) => tool_result(json!({ "error": message }), true),
        })
    }

    /// The running engine, started (or restarted after a crash) as needed.
    fn engine(&mut self) -> Result<&mut Engine, String> {
        if self.engine.as_mut().is_some_and(|e| !e.is_alive()) {
            self.engine = None;
        }
        if self.engine.is_none() {
            self.engine = Some(Engine::start(&self.config.engine)?);
        }
        Ok(self.engine.as_mut().expect("engine was just started"))
    }

    /// Run `f` on the engine; a failed engine is dropped so the next call restarts it.
    fn with_engine<T>(
        &mut self,
        f: impl FnOnce(&mut Engine) -> Result<T, String>,
    ) -> Result<T, String> {
        let result = f(self.engine()?);
        if result.is_err() {
            self.engine = None;
        }
        result
    }

    fn analyze_position(&mut self, args: &Value) -> Result<Value, String> {
        let mut pos = position::from_args(args)?;
        let max = self.config.max_time_ms;
        let movetime = opt_u64(args, "movetime_ms")?;
        let depth = opt_u64(args, "depth")?;
        let nodes = opt_u64(args, "nodes")?;
        let multipv = opt_u64(args, "multipv")?.unwrap_or(1);
        if !(1..=MAX_MULTIPV).contains(&multipv) {
            return Err(format!("multipv must be between 1 and {MAX_MULTIPV}"));
        }
        if depth == Some(0) || nodes == Some(0) || movetime == Some(0) {
            return Err("limits must be positive".into());
        }
        let mut go = Vec::new();
        let movetime = match (movetime, depth, nodes) {
            (None, None, None) => Some(DEFAULT_MOVETIME_MS.min(max)),
            (m, _, _) => m.map(|m| m.min(max)),
        };
        if let Some(m) = movetime {
            go.push(format!("movetime {m}"));
        }
        if let Some(d) = depth {
            go.push(format!("depth {d}"));
        }
        if let Some(n) = nodes {
            go.push(format!("nodes {n}"));
        }
        let summary = position::legal_moves_json(&mut pos);
        if summary["legal_move_count"] == 0 {
            return Ok(json!({
                "position": pos.usi_body,
                "sfen": summary["sfen"],
                "side_to_move": summary["side_to_move"],
                "bestmove": "resign",
                "terminal": if summary["in_check"] == true { "checkmated" } else { "no_legal_moves" },
                "lines": [],
            }));
        }
        // A timed search gets a grace period; a depth or node search is
        // stopped at the server's time cap.
        let stop_after = match movetime {
            Some(m) => Duration::from_millis(m) + SEARCH_GRACE,
            None => Duration::from_millis(max),
        };
        let body = pos.usi_body.clone();
        let go_args = go.join(" ");
        let result = self.with_engine(|e| e.search(&body, &go_args, multipv as u32, stop_after))?;
        Ok(json!({
            "position": pos.usi_body,
            "sfen": summary["sfen"],
            "side_to_move": summary["side_to_move"],
            "score_perspective": "side_to_move",
            "go": go_args,
            "bestmove": result.bestmove,
            "ponder": result.ponder,
            "stopped_at_time_limit": result.stopped_by_server,
            "lines": result.lines.iter().map(|l| l.to_json()).collect::<Vec<_>>(),
        }))
    }

    fn solve_mate(&mut self, args: &Value) -> Result<Value, String> {
        let pos = position::from_args(args)?;
        let time_ms = opt_u64(args, "time_ms")?
            .unwrap_or(DEFAULT_MATE_TIME_MS)
            .clamp(1, self.config.max_time_ms);
        let body = pos.usi_body.clone();
        let outcome = self.with_engine(|e| e.mate(&body, time_ms))?;
        let (status, moves) = match outcome {
            MateResult::Mate(moves) => ("mate", moves),
            MateResult::NoMate => ("no_mate", Vec::new()),
            MateResult::Timeout => ("unknown", Vec::new()),
            MateResult::NotImplemented => ("not_implemented", Vec::new()),
        };
        Ok(json!({
            "position": pos.usi_body,
            "side_to_move": side_name(pos.board.side_to_move),
            "result": status,
            "plies": moves.len(),
            "moves": moves,
            "time_ms": time_ms,
        }))
    }

    fn engine_info(&mut self) -> Result<Value, String> {
        let path = self.config.engine.path.display().to_string();
        let configured: Vec<Value> = self
            .config
            .engine
            .options
            .iter()
            .map(|(n, v)| json!({"name": n, "value": v}))
            .collect();
        let max = self.config.max_time_ms;
        let engine = self.engine()?;
        Ok(json!({
            "engine_path": path,
            "id": engine.id,
            "configured_options": configured,
            "evaluator": engine.evaluator(),
            "startup_messages": engine.startup_messages,
            "usi_options": engine.options,
            "server": {
                "name": env!("CARGO_PKG_NAME"),
                "version": env!("CARGO_PKG_VERSION"),
                "max_time_ms": max,
            },
        }))
    }
}

fn legal_moves(args: &Value) -> Result<Value, String> {
    let mut pos = position::from_args(args)?;
    let mut out = position::legal_moves_json(&mut pos);
    out["position"] = Value::String(pos.usi_body);
    Ok(out)
}

fn opt_u64(args: &Value, key: &str) -> Result<Option<u64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a non-negative integer")),
    }
}

fn tool_result(value: Value, is_error: bool) -> Value {
    let text = serde_json::to_string_pretty(&value).unwrap_or_default();
    let mut result = json!({
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    });
    if !is_error {
        result["structuredContent"] = value;
    }
    result
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn initialize(params: &Value) -> Value {
    let requested = params.get("protocolVersion").and_then(Value::as_str);
    let version = requested
        .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
        .unwrap_or(SUPPORTED_PROTOCOL_VERSIONS[0]);
    json!({
        "protocolVersion": version,
        "capabilities": { "tools": { "listChanged": false } },
        "serverInfo": {
            "name": "sekirei",
            "title": "Sekirei shogi engine",
            "version": env!("CARGO_PKG_VERSION"),
        },
        "instructions": "Shogi analysis with the Sekirei engine. Positions are USI: \
            `startpos` or an SFEN string, plus a list of USI moves (e.g. 7g7f, P*5e, 8h2b+). \
            Scores are in centipawns from the side to move's point of view.",
    })
}

fn position_properties() -> Value {
    json!({
        "position": {
            "type": "string",
            "description": "`startpos` (default) or an SFEN such as \
                `lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1` \
                (a leading `sfen ` is optional)."
        },
        "moves": {
            "type": "array",
            "items": {"type": "string"},
            "description": "USI moves played from `position`, e.g. [\"7g7f\", \"3c3d\"]."
        }
    })
}

fn tool_definitions() -> Value {
    let with = |extra: Value| {
        let mut props = position_properties();
        if let (Some(p), Some(e)) = (props.as_object_mut(), extra.as_object()) {
            p.extend(e.clone());
        }
        json!({"type": "object", "properties": props, "additionalProperties": false})
    };
    json!([
        {
            "name": "analyze_position",
            "title": "Analyze a shogi position",
            "description": "Search a position with the Sekirei engine and return the best move, \
                evaluation (centipawns or mate, side to move's view) and principal variation(s). \
                Without limits the search runs for 1 second.",
            "inputSchema": with(json!({
                "movetime_ms": {"type": "integer", "minimum": 1, "description": "Search time in milliseconds."},
                "depth": {"type": "integer", "minimum": 1, "description": "Depth limit in plies."},
                "nodes": {"type": "integer", "minimum": 1, "description": "Node limit."},
                "multipv": {"type": "integer", "minimum": 1, "maximum": MAX_MULTIPV, "description": "Number of candidate moves to report (default 1)."}
            })),
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "solve_mate",
            "title": "Solve a tsume (mate) problem",
            "description": "Look for a forced checkmate by the side to move (USI `go mate`). \
                Result is `mate` with the moves, `no_mate` when proven impossible, or `unknown` \
                when the time ran out.",
            "inputSchema": with(json!({
                "time_ms": {"type": "integer", "minimum": 1, "description": "Time limit in milliseconds (default 5000)."}
            })),
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "legal_moves",
            "title": "List legal moves",
            "description": "Validate a position and list its legal moves in USI notation, with its \
                SFEN, side to move and whether that side is in check. Does not search.",
            "inputSchema": with(json!({})),
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "engine_info",
            "title": "Engine information",
            "description": "Name, version and USI options of the engine behind this server.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn server() -> Server {
        Server::new(ServerConfig {
            engine: EngineConfig {
                path: PathBuf::from("/nonexistent/sekirei"),
                options: Vec::new(),
            },
            max_time_ms: 10_000,
        })
    }

    #[test]
    fn initialize_negotiates_version() {
        let mut s = server();
        let r = s
            .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}}}))
            .unwrap();
        assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
        let r = s
            .handle(&json!({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                "params": {"protocolVersion": "1999-01-01"}}))
            .unwrap();
        assert_eq!(
            r["result"]["protocolVersion"],
            SUPPORTED_PROTOCOL_VERSIONS[0]
        );
    }

    #[test]
    fn notifications_get_no_reply_and_unknown_methods_error() {
        let mut s = server();
        assert!(
            s.handle(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
                .is_none()
        );
        let r = s
            .handle(&json!({"jsonrpc": "2.0", "id": 3, "method": "nope"}))
            .unwrap();
        assert_eq!(r["error"]["code"], -32601);
    }

    #[test]
    fn tools_list_names_every_tool() {
        let mut s = server();
        let r = s
            .handle(&json!({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}))
            .unwrap();
        let names: Vec<&str> = r["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "analyze_position",
                "solve_mate",
                "legal_moves",
                "engine_info"
            ]
        );
    }

    #[test]
    fn legal_moves_needs_no_engine() {
        let mut s = server();
        let r = s
            .handle(&json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {"name": "legal_moves", "arguments": {"moves": ["7g7f"]}}}))
            .unwrap();
        assert_eq!(r["result"]["isError"], false);
        assert_eq!(r["result"]["structuredContent"]["side_to_move"], "gote");
        assert_eq!(r["result"]["structuredContent"]["legal_move_count"], 30);
    }

    #[test]
    fn tool_errors_are_reported_in_the_result() {
        let mut s = server();
        let r = s
            .handle(&json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": {"name": "legal_moves", "arguments": {"moves": ["1a1b"]}}}))
            .unwrap();
        assert_eq!(r["result"]["isError"], true);
        let r = s
            .handle(&json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                "params": {"name": "analyze_position", "arguments": {}}}))
            .unwrap();
        assert_eq!(
            r["result"]["isError"], true,
            "missing engine is a tool error"
        );
        let r = s
            .handle(&json!({"jsonrpc": "2.0", "id": 8, "method": "tools/call",
                "params": {"name": "no_such_tool"}}))
            .unwrap();
        assert_eq!(r["error"]["code"], -32602);
    }
}
