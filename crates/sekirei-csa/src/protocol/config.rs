use super::*;

#[derive(Clone)]
pub struct Config {
    pub server: String,
    pub port: u16,
    /// Commands the server understands (Floodgate by default).
    pub dialect: ServerDialect,
    pub user: String,
    pub password: String,
    pub game_id: String,
    pub hash_mb: usize,
    /// Per-move time policy (hard + soft limit, or the historical budget).
    pub time_policy: TimePolicy,
    /// Transport allowance subtracted from the standard policy's limits.
    pub move_overhead_ms: u64,
    /// Clock policy for Fischer games under `TimePolicy::Legacy`.
    pub fischer_time_policy: FischerTimePolicy,
    /// Entering-king declaration rule for this connection (off by default).
    pub entering_king_rule: EnteringKingRule,
    pub resign_score: i32, // centipawns (negative threshold)
    pub keep_alive: bool,  // reconnect after each game
    /// Optional process-wide ceiling for completed game attempts.
    pub max_games: Option<u32>,
    pub max_depth: u32,
    pub record_dir: PathBuf,
    /// Optional directory for one JSONL search summary per game.
    pub analysis_dir: Option<PathBuf>,
    /// Keep playing when the local game record or analysis log cannot be
    /// written (for example on a full disk). The default aborts the game so
    /// that data-collection runs never keep an incomplete record.
    pub record_best_effort: bool,
    /// Evaluation mode selected before connecting to the server.
    pub evaluation: EvaluationMode,
    /// Validated NNUE checkpoint, when `evaluation` is `Nnue`.
    pub weights_path: Option<PathBuf>,
    /// HalfKP output divisor, validated against the USI `FV_SCALE` range.
    pub fv_scale: i32,
    /// Explicit Rayon worker count for a reproducible CSA search profile.
    pub threads: Option<usize>,
    /// Search on the opponent's time (off by default).
    pub ponder: bool,
    /// Optional startup manifest containing the active run contract.
    pub run_manifest: Option<PathBuf>,
    /// Optional atomic runtime status snapshot for an external supervisor.
    pub status_file: Option<PathBuf>,
    /// Optional append-only JSONL journal of every runtime status transition.
    pub status_journal: Option<PathBuf>,
    /// Number of attempts completed by an earlier process in the same batch.
    pub initial_completed_attempts: u32,
    /// Explicit USI root moves to include in opt-in diagnostic records.
    pub root_candidates: Vec<String>,
    /// Optional explicit hard deadline for each active-game server response.
    pub active_receive_deadline_override: Option<Duration>,
    /// Soft diagnostic interval while an active-game read is pending.
    pub active_receive_poll: Duration,
    /// Probe a silent connection while the opponent thinks (off by default).
    pub link_probe: Option<LinkProbeTiming>,
}

/// When to probe a silent connection, and how long to wait for the reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkProbeTiming {
    pub silence: Duration,
    pub reply: Duration,
}

impl LinkProbeTiming {
    /// CSA 1.2.1 3.4 forbids an LF within 30 s of the last line the server
    /// received from us; the margin covers the network delay.
    pub const DEFAULT: Self = Self {
        silence: Duration::from_secs(40),
        reply: Duration::from_secs(30),
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationMode {
    Material,
    Nnue,
}

/// Which server commands the client may send.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ServerDialect {
    /// Floodgate's extended mode: `%%GAME` asks for each game.
    #[default]
    Floodgate,
    /// Only the CSA server protocol 1.2.1. After login the client waits for
    /// the server to announce a game. The WCSC forfeits a program that sends
    /// anything outside the protocol.
    Csa,
}

impl ServerDialect {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Floodgate => "floodgate",
            Self::Csa => "csa",
        }
    }

    /// The reply that accepts a game. The protocol writes `AGREE <GameID>`;
    /// Floodgate has always been sent the colon form.
    pub(crate) fn agree(self, game_id: &str) -> String {
        match self {
            Self::Floodgate => format!("AGREE:{game_id}"),
            Self::Csa if game_id.is_empty() => "AGREE".into(),
            Self::Csa => format!("AGREE {game_id}"),
        }
    }

    /// Seconds to wait before connection attempt `attempts + 1`. A lost
    /// connection costs clock time in a tournament game, so retry quickly.
    pub fn retry_wait_seconds(self, attempts: u32) -> u64 {
        match self {
            Self::Floodgate => u64::from(30 * attempts.min(4)),
            Self::Csa => u64::from(attempts.min(5)),
        }
    }
}

/// Default transport allowance for the standard time policy. It matches the
/// legacy policy's 200 ms Fischer reserve.
pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 200;

/// Per-move time policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimePolicy {
    /// The USI engine's policy: a hard limit and a soft limit after which
    /// the search stops once the best move is stable.
    #[default]
    Standard,
    /// The historical CSA budget, spent in full on every move.
    Legacy,
}

impl TimePolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Legacy => "legacy",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FischerTimePolicy {
    #[default]
    Legacy,
    BankReserve,
}

impl FischerTimePolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::BankReserve => "bank-reserve",
        }
    }
}

impl EvaluationMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Material => "material",
            Self::Nnue => "nnue",
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Config {
            server: "wdoor.c.u-tokyo.ac.jp".into(),
            port: 4081,
            dialect: ServerDialect::Floodgate,
            user: "anonymous".into(),
            password: "anonymous".into(),
            game_id: "floodgate-300-10F".into(),
            hash_mb: 256,
            time_policy: TimePolicy::Standard,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            fischer_time_policy: FischerTimePolicy::Legacy,
            entering_king_rule: EnteringKingRule::NoEnteringKing,
            resign_score: -2000,
            keep_alive: false,
            max_games: None,
            max_depth: 50,
            record_dir: PathBuf::from("data/floodgate"),
            analysis_dir: None,
            record_best_effort: false,
            evaluation: EvaluationMode::Material,
            weights_path: None,
            fv_scale: sekirei_core::halfkp::DEFAULT_FV_SCALE,
            threads: None,
            ponder: false,
            run_manifest: None,
            status_file: None,
            status_journal: None,
            initial_completed_attempts: 0,
            root_candidates: Vec::new(),
            active_receive_deadline_override: None,
            active_receive_poll: DEFAULT_ACTIVE_READ_POLL,
            link_probe: None,
        }
    }
}

// ---- Game result ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameResult {
    Win,
    Lose,
    Draw,
    Aborted,
}

pub(crate) fn game_result_name(result: GameResult) -> &'static str {
    match result {
        GameResult::Win => "win",
        GameResult::Lose => "lose",
        GameResult::Draw => "draw",
        GameResult::Aborted => "aborted",
    }
}
