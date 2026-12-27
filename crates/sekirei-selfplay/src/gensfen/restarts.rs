//! Reuse a recorded game prefix as a history-aware self-play start.

use std::collections::HashSet;

use sekirei_core::board::Board;
use sekirei_core::mv::Move;
use sekirei_core::search::{SearchBound, SearchConfig, Searcher};
use sekirei_core::sfen::{PositionHistory, move_to_usi, parse_position_cmd_with_history};
use sekirei_core::tt::Tt;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{Rng, source_game_id};

#[derive(Deserialize)]
struct SourceGame {
    source_game_id: String,
    moves: Vec<String>,
}

pub(super) struct RestartPool {
    games: Vec<SourceGame>,
    middle: Vec<(usize, std::ops::Range<usize>)>,
    late: Vec<(usize, std::ops::Range<usize>)>,
    pub(super) sha256: String,
}

#[derive(Clone, Copy)]
pub(super) struct Restart<'a> {
    source: &'a SourceGame,
    pub(super) ply: usize,
}

impl RestartPool {
    pub(super) fn read(
        path: &str,
        max_ply: u32,
        random_plies: u32,
        seed: u64,
    ) -> Result<Self, String> {
        let input = std::fs::read_to_string(path).map_err(|err| err.to_string())?;
        let mut pool = Self {
            games: Vec::new(),
            middle: Vec::new(),
            late: Vec::new(),
            sha256: format!("{:x}", Sha256::digest(&input)),
        };
        let mut ids = HashSet::new();
        let own_prefix = source_game_id(seed, 0);
        for (index, line) in input.lines().enumerate() {
            let game: SourceGame =
                serde_json::from_str(line).map_err(|err| format!("line {}: {err}", index + 1))?;
            if game.source_game_id.is_empty()
                || game.source_game_id.starts_with(&own_prefix[..17])
                || !ids.insert(game.source_game_id.clone())
            {
                return Err(format!(
                    "line {}: invalid, duplicate or reused source game ID",
                    index + 1
                ));
            }
            if game
                .moves
                .iter()
                .any(|m| m.split_whitespace().count() != 1 || m.trim() != m)
            {
                return Err(format!("{}: malformed USI move", game.source_game_id));
            }
            parse_position_cmd_with_history(&format!("startpos moves {}", game.moves.join(" ")))
                .map_err(|err| format!("{}: {err}", game.source_game_id))?;
            let end = game.moves.len().min(max_ply as usize);
            let middle = (random_plies as usize).max(40)..end.min(100);
            let late = (random_plies as usize).max(100)..end;
            let slot = pool.games.len();
            if !middle.is_empty() {
                pool.middle.push((slot, middle));
            }
            if !late.is_empty() {
                pool.late.push((slot, late));
            }
            pool.games.push(game);
        }
        if pool.middle.is_empty() || pool.late.is_empty() {
            return Err(
                "both middle (40–99) and late (100+) restart pools must contain a game".into(),
            );
        }
        Ok(pool)
    }

    pub(super) fn choose(&self, rng: &mut Rng) -> Option<Restart<'_>> {
        let class = match rng.below(100) {
            0..50 => return None,
            50..80 => &self.middle,
            _ => &self.late,
        };
        let (game, plies) = &class[rng.below(class.len())];
        Some(Restart {
            source: &self.games[*game],
            ply: plies.start + rng.below(plies.len()),
        })
    }
}

impl Restart<'_> {
    pub(super) fn parent_id(&self) -> &str {
        &self.source.source_game_id
    }

    pub(super) fn prefix(&self) -> &[String] {
        &self.source.moves[..self.ply]
    }

    pub(super) fn replay(&self) -> (Board, PositionHistory) {
        parse_position_cmd_with_history(&format!("startpos moves {}", self.prefix().join(" ")))
            .expect("validated restart prefix")
    }

    pub(super) fn branch_move(
        &self,
        board: &mut Board,
        history: &PositionHistory,
        config: SearchConfig,
        teacher_move: Move,
        rng: &mut Rng,
    ) -> Move {
        let searcher = Searcher::new(Tt::new(1));
        let (_, trace) = searcher.search_multi_pv_with_history_trace(
            board,
            SearchConfig {
                multi_pv: 3,
                ..config
            },
            history,
        );
        let Some(iteration) = trace.last() else {
            return teacher_move;
        };
        let original = &self.source.moves[self.ply];
        let options: Vec<_> = iteration
            .candidates
            .iter()
            .filter(|candidate| {
                candidate.bound == SearchBound::Exact
                    && &move_to_usi(candidate.root_move) != original
            })
            .collect();
        if options.is_empty() {
            teacher_move
        } else {
            options[rng.below(options.len())].root_move
        }
    }
}
