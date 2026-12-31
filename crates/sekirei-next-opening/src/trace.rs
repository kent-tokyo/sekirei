//! The versioned JSONL records that a study run writes.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::book::BookState;

/// Schema written into every line.
pub const SCHEMA: &str = "sekirei-next-opening-trace-v1";

/// One line of a trace.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub enum Record {
    /// The book states of one replayed game.
    Replay(Replay),
    /// A position to search.
    Position(Position),
    /// One search of a position.
    Search(Search),
}

/// The book states along one game.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Replay {
    /// Always [`SCHEMA`].
    pub schema: String,
    /// Run that wrote the record.
    pub run_id: String,
    /// The game.
    pub game_id: String,
    /// State before each move, starting with the initial position.
    pub states: Vec<BookState>,
}

/// Side to move.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    /// Sente.
    Black,
    /// Gote.
    White,
}

/// A sampled position.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Position {
    /// Always [`SCHEMA`].
    pub schema: String,
    /// Run that wrote the record.
    pub run_id: String,
    /// The game it was taken from.
    pub game_id: String,
    /// Unique within the run.
    pub position_id: String,
    /// Where the game started, as in a USI `position` command.
    pub start_sfen: String,
    /// Moves from there, space separated.
    pub moves_usi: String,
    /// Number of those moves.
    pub ply: u32,
    /// Side to move; every score is from this side.
    pub side: Side,
    /// Whether the moves are the whole game, so repetitions can be judged.
    pub history_known: bool,
    /// What the book offered here.
    pub book_state: BookState,
    /// Plies since the first position without a book move.
    pub exit_offset: u32,
}

/// Why a position was searched.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// The ordinary budget.
    Short,
    /// The long search it is compared with.
    Reference,
    /// A longer search still, to see whether the reference holds.
    Confirm,
    /// One root move only, with the reference budget. Both compared moves are
    /// read at the depth that both finish.
    Loss,
    /// One root move only, at the depth the short search completed.
    SameDepth,
}

/// What a score means.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreKind {
    /// Centipawns.
    Cp,
    /// Signed plies to mate; positive when the side to move mates.
    Mate,
}

/// What a score proves.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreBound {
    /// The value itself.
    Exact,
    /// At least the value.
    Lower,
    /// At most the value.
    Upper,
}

/// A score of the side to move at the root.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Score {
    /// Unit of `value`.
    pub kind: ScoreKind,
    /// What it proves.
    pub bound: ScoreBound,
    /// The value.
    pub value: i32,
}

/// Why a search ended.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The node limit.
    NodeLimit,
    /// The depth limit.
    MaxDepth,
    /// A forced mate was found.
    Mate,
    /// Stopped from outside.
    External,
}

/// One iteration of a search.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Iteration {
    /// Its depth.
    pub depth: u32,
    /// `false` for the last iteration when the budget ran out inside it.
    pub completed: bool,
    /// Its best move so far.
    pub bestmove: Option<String>,
    /// Score, for a completed iteration.
    pub score: Option<Score>,
    /// Nodes of the whole search at its end.
    pub nodes: u64,
    /// Time of the whole search at its end.
    pub elapsed_us: u64,
}

/// One search.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    /// Always [`SCHEMA`].
    pub schema: String,
    /// Run that wrote the record.
    pub run_id: String,
    /// The position searched.
    pub position_id: String,
    /// Why it was searched.
    pub role: Role,
    /// Node limit.
    pub node_limit: u64,
    /// The only root move searched, for [`Role::Loss`] and [`Role::SameDepth`].
    pub root_move: Option<String>,
    /// Root moves in the order of the first iteration, after the safety check.
    pub initial_order: Vec<String>,
    /// Every iteration in order.
    pub iterations: Vec<Iteration>,
    /// Root moves whose search finished in the interrupted iteration.
    pub interrupted_moves: Vec<String>,
    /// The move returned.
    pub bestmove: Option<String>,
    /// Score of the last completed iteration.
    pub score: Option<Score>,
    /// Depth of the last completed iteration.
    pub depth: u32,
    /// Nodes actually used.
    pub nodes: u64,
    /// Time used.
    pub elapsed_us: u64,
    /// Why it ended.
    pub stop_reason: StopReason,
}

/// A rejected line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TraceError {
    /// One-based line number.
    pub line: usize,
    /// What is wrong with it.
    pub reason: String,
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.reason)
    }
}

impl std::error::Error for TraceError {}

/// A position with its searches.
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    /// The position.
    pub position: Position,
    /// Its searches, in file order.
    pub searches: Vec<Search>,
}

impl Case {
    /// The search of a role that has one search per position.
    pub fn search(&self, role: Role) -> Option<&Search> {
        self.searches.iter().find(|search| search.role == role)
    }

    /// The search of `role` restricted to `root_move`.
    pub fn forced(&self, role: Role, root_move: &str) -> Option<&Search> {
        self.searches
            .iter()
            .find(|s| s.role == role && s.root_move.as_deref() == Some(root_move))
    }
}

/// A whole trace.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    /// Replayed games.
    pub replays: Vec<Replay>,
    /// Positions in file order.
    pub cases: Vec<Case>,
}

fn check_search(search: &Search) -> Result<(), &'static str> {
    if search.root_move.is_some() != matches!(search.role, Role::Loss | Role::SameDepth) {
        return Err("root_move belongs to the loss and same_depth searches only");
    }
    let mut last = 0;
    for (index, iteration) in search.iterations.iter().enumerate() {
        if iteration.depth <= last {
            return Err("iterations must deepen");
        }
        if !iteration.completed && index + 1 != search.iterations.len() {
            return Err("only the last iteration can be incomplete");
        }
        last = iteration.depth;
    }
    let completed = search.iterations.iter().rfind(|it| it.completed);
    if search.depth != completed.map_or(0, |it| it.depth) {
        return Err("depth is not the last completed iteration");
    }
    Ok(())
}

/// Read a trace. Any line that is broken, of another schema, repeated or
/// without its position is an error.
pub fn read(text: &str) -> Result<Trace, TraceError> {
    let mut trace = Trace::default();
    let mut index = BTreeMap::new();
    for (number, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fail = |reason: String| TraceError {
            line: number + 1,
            reason,
        };
        let record: Record = serde_json::from_str(line).map_err(|e| fail(e.to_string()))?;
        let schema = match &record {
            Record::Replay(r) => &r.schema,
            Record::Position(p) => &p.schema,
            Record::Search(s) => &s.schema,
        };
        if schema != SCHEMA {
            return Err(fail(format!("unknown schema {schema}")));
        }
        match record {
            Record::Replay(replay) => trace.replays.push(replay),
            Record::Position(position) => {
                let key = (position.run_id.clone(), position.position_id.clone());
                if index.insert(key, trace.cases.len()).is_some() {
                    return Err(fail(format!("repeated position {}", position.position_id)));
                }
                trace.cases.push(Case {
                    position,
                    searches: Vec::new(),
                });
            }
            Record::Search(search) => {
                check_search(&search).map_err(|e| fail(e.to_string()))?;
                let key = (search.run_id.clone(), search.position_id.clone());
                let Some(&at) = index.get(&key) else {
                    return Err(fail(format!("search of unknown {}", search.position_id)));
                };
                let searches = &mut trace.cases[at].searches;
                if searches
                    .iter()
                    .any(|s| s.role == search.role && s.root_move == search.root_move)
                {
                    return Err(fail(format!("repeated search of {}", search.position_id)));
                }
                searches.push(search);
            }
        }
    }
    Ok(trace)
}
