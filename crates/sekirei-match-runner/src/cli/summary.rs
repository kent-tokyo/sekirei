use crate::*;

/// Both engines are typically the same binary (e.g. "Sekirei") compared with
/// different weight files via CLI args; USI `id name` doesn't vary by weight
/// file, so a plain name is ambiguous in logs/JSON. Append the last arg's
/// file stem (usually the weight file) when present.
pub(crate) fn engine_display_label(name: &str, args: &[String]) -> String {
    match args.last() {
        Some(a) => {
            let stem = std::path::Path::new(a)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(a);
            format!("{name}({stem})")
        }
        None => name.to_string(),
    }
}

/// Renders `["Threads=1", "MoveOverhead=100"]` as a JSON object so a result
/// file records exactly what search conditions produced it -- without this,
/// there's no way to later tell which Elo numbers were measured under
/// oversubscribed CPU contention and which weren't (see tasks/lessons.md).
/// Entries with no `=` are skipped, matching `setoption_commands` in
/// `engine.rs` (a typo'd option silently drops instead of corrupting the JSON).
pub(crate) fn options_json(options: &[String]) -> String {
    let pairs: Vec<String> = options
        .iter()
        .filter_map(|opt| opt.split_once('='))
        .map(|(k, v)| format!("{k:?}:{v:?}"))
        .collect();
    format!("{{{}}}", pairs.join(","))
}

/// JSON has no spelling for IEEE-754 NaN or infinity.  A match with only
/// draws has an unbounded Elo confidence interval, so serialise that fact as
/// `null` instead of emitting invalid JSON (`inf`) and making the complete
/// record unreadable.
pub(crate) fn json_number_or_null(value: f64, places: usize) -> String {
    if value.is_finite() {
        format!("{value:.places$}")
    } else {
        "null".to_string()
    }
}

pub(crate) fn json_string_or_null(value: Option<&str>) -> String {
    value.map_or_else(
        || "null".to_string(),
        |text| serde_json::to_string(text).expect("string serialization cannot fail"),
    )
}

/// How much of a match's outcome is genuinely independent trials, versus a
/// small number of games replayed over and over. A `startpos`-only (or
/// narrow-opening) match between deterministic engines can produce a
/// handful of distinct games repeated hundreds of times -- confirmed
/// directly this session (see tasks/lessons.md): "38 moves, White loses"
/// recurred 19 times in one 350-game batch. Elo/CI computed from that looks
/// far more confident than the data supports, since it isn't 350
/// independent samples.
pub(crate) struct DiversityStats {
    pub(crate) unique_prefix10: usize,
    pub(crate) unique_prefix20: usize,
    pub(crate) top_prefix20_count: usize,
    pub(crate) diversity_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DuplicateStats {
    pub(crate) unique_games: usize,
    pub(crate) duplicate_games: usize,
    pub(crate) top_game_count: usize,
    pub(crate) duplicate_ratio: f64,
}

pub(crate) fn diversity_stats(game_moves: &[Vec<String>]) -> DiversityStats {
    fn prefix(moves: &[String], n: usize) -> String {
        moves.iter().take(n).cloned().collect::<Vec<_>>().join(" ")
    }
    let prefix10s: Vec<String> = game_moves.iter().map(|m| prefix(m, 10)).collect();
    let prefix20s: Vec<String> = game_moves.iter().map(|m| prefix(m, 20)).collect();

    let unique_prefix10 = prefix10s.iter().collect::<HashSet<_>>().len();
    let unique_prefix20 = prefix20s.iter().collect::<HashSet<_>>().len();

    let mut counts: HashMap<&String, usize> = HashMap::new();
    for p in &prefix20s {
        *counts.entry(p).or_insert(0) += 1;
    }
    let top_prefix20_count = counts.values().copied().max().unwrap_or(0);

    let diversity_ratio = if game_moves.is_empty() {
        0.0
    } else {
        unique_prefix20 as f64 / game_moves.len() as f64
    };

    DiversityStats {
        unique_prefix10,
        unique_prefix20,
        top_prefix20_count,
        diversity_ratio,
    }
}

pub(crate) fn duplicate_stats(game_keys: &[String]) -> DuplicateStats {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for key in game_keys {
        *counts.entry(key).or_insert(0) += 1;
    }
    let unique_games = counts.len();
    let duplicate_games = game_keys.len().saturating_sub(unique_games);
    let duplicate_ratio = if game_keys.is_empty() {
        0.0
    } else {
        duplicate_games as f64 / game_keys.len() as f64
    };
    DuplicateStats {
        unique_games,
        duplicate_games,
        top_game_count: counts.values().copied().max().unwrap_or(0),
        duplicate_ratio,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn result_summary_text(
    args: &Args,
    e1_label: &str,
    e2_label: &str,
    e1_eval_file_ack: Option<&str>,
    e2_eval_file_ack: Option<&str>,
    e1_wins: u32,
    draws: u32,
    e2_wins: u32,
    game_moves: &[Vec<String>],
    game_keys: &[String],
    artifact_write_failures: &[String],
    invalid_games: &[String],
    status: &str,
) -> String {
    let total = e1_wins + e2_wins + draws;
    let e1_score = if total > 0 {
        (e1_wins as f64 + draws as f64 * 0.5) / total as f64
    } else {
        0.0
    };
    let elo = elo::elo_diff(e1_wins, draws, e2_wins);
    let ci = elo::elo_ci(e1_wins, draws, e2_wins);
    let los = elo::los(e1_wins, draws, e2_wins);
    let diversity = diversity_stats(game_moves);
    let duplicates = duplicate_stats(game_keys);
    let node_limit = args.nodes_per_move.map_or_else(String::new, |nodes| {
        format!("  \"nodes_per_move\": {nodes},\n")
    });
    let entering_rule = match args.entering_king_rule {
        EnteringKingRule::NoEnteringKing => "off",
        EnteringKingRule::CsaRule27 => "csa27",
    };
    format!(
        r#"{{
  "status": {status:?},
{node_limit}  "entering_king_rule": {entering_rule:?},
  "engine1": {e1_label:?},
  "engine1_command": {:?},
  "engine1_args": {:?},
  "engine1_options": {},
  "engine1_eval_file_acknowledgement": {},
  "engine2": {e2_label:?},
  "engine2_command": {:?},
  "engine2_args": {:?},
  "engine2_options": {},
  "engine2_eval_file_acknowledgement": {},
  "games": {total},
  "engine1_wins": {e1_wins},
  "draws": {draws},
  "engine2_wins": {e2_wins},
  "engine1_score": {e1_score:.4},
  "elo_diff": {},
  "elo_ci_95": {},
  "elo_ci_low": {},
  "elo_ci_high": {},
  "los": {},
  "unique_prefix10": {},
  "unique_prefix20": {},
  "top_prefix20_count": {},
  "diversity_ratio": {:.4},
  "unique_games": {},
  "duplicate_games": {},
  "top_exact_game_count": {},
  "duplicate_ratio": {:.4},
  "artifact_files_expected": {total},
  "artifact_write_failures": {:?},
  "invalid_games": {:?}
}}
"#,
        args.engine1_path,
        args.args1.join(" "),
        options_json(&args.engine_options1),
        json_string_or_null(e1_eval_file_ack),
        args.engine2_path,
        args.args2.join(" "),
        options_json(&args.engine_options2),
        json_string_or_null(e2_eval_file_ack),
        json_number_or_null(elo, 2),
        json_number_or_null(ci, 2),
        json_number_or_null(elo - ci, 2),
        json_number_or_null(elo + ci, 2),
        json_number_or_null(los, 4),
        diversity.unique_prefix10,
        diversity.unique_prefix20,
        diversity.top_prefix20_count,
        diversity.diversity_ratio,
        duplicates.unique_games,
        duplicates.duplicate_games,
        duplicates.top_game_count,
        duplicates.duplicate_ratio,
        artifact_write_failures,
        invalid_games,
    )
}
