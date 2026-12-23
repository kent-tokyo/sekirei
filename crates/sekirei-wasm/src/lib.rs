//! Browser-safe, stateless bindings for Sekirei's rules and bounded search.
//!
//! The exported API accepts complete SFEN strings and returns either ordinary
//! JavaScript values or an error object with `code` and `message` fields. It
//! deliberately exposes no filesystem. Browser-supplied evaluator bytes are
//! validated completely before one immutable process-wide evaluator is
//! activated. Browser
//! search is currently fixed to one worker; callers can inspect that contract
//! through [`search_capabilities`] and each [`ComputerMove`] result.

#[cfg(target_arch = "wasm32")]
use js_sys::Array;
use js_sys::{Object, Reflect};
use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::mate::{
    MateAnalysisAbortReason, MateDistanceRule, MateInOneInvalidReason, MatePositionPolicy,
    analyze_mate_in_one_with_policy as analyze_core_mate_in_one_with_policy,
    analyze_mate_with_policy as analyze_core_mate_with_policy,
};
use sekirei_core::movegen::{generate_legal_moves, is_in_check};
use sekirei_core::piece::PieceKind;
use sekirei_core::search::{MATE_SCORE, MultiPvCandidate, SearchConfig, Searcher};
use sekirei_core::sfen::{PositionHistory, STARTPOS_SFEN, move_to_usi};
#[cfg(any(test, target_arch = "wasm32"))]
use sekirei_core::sfen::{board_to_sfen, move_from_usi};
use sekirei_core::tt::Tt;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;
use wasm_bindgen::prelude::*;

mod js_types;
pub use js_types::*;

const MAX_SFEN_BYTES: usize = 512;
#[cfg(any(test, target_arch = "wasm32"))]
const MAX_MOVE_BYTES: usize = 8;
const MAX_SEARCH_DEPTH: u32 = 8;
const MAX_SEARCH_NODES: u32 = 100_000;
const MAX_MATE_PLY: u32 = 15;
const MAX_MATE_NODES: u32 = 1_000_000;
const SEARCH_TT_MIB: usize = 4;
const BROWSER_SEARCH_WORKERS: u32 = 1;
const BROWSER_MAX_CANDIDATE_LINES: u32 = 4;
const API_VERSION: u32 = 4;
const MAX_EVALUATOR_BYTES: usize = sekirei_core::halfkp::MAX_FILE_BYTES;
#[cfg(test)]
const ALREADY_CHECKED_MATE_SFEN: &str = "4k4/2S3S2/3S1S3/4R4/9/9/9/9/4K4 b - 1";
#[cfg(test)]
const VALID_MATE_SFEN: &str = "4k4/2S3S2/2SGpGS2/9/4R4/9/9/9/4K4 b - 1";
#[cfg(test)]
const SHORTEST_THREE_SFEN: &str = "4k4/9/2G3S2/5R3/2GG5/9/9/9/4K4 b - 1";
#[cfg(test)]
const UNIQUE_FIVE_SFEN: &str =
    "lnS1k2nl/3sr1G2/2p+Pb3p/p3Sp1p1/PpP2P1P1/5Gp2/LPN2gP1P/2+p+pr1G1L/Kb2S2N1 w P 110";
#[cfg(test)]
const SINGLE_KING_SEVEN_SFEN: &str = "6p1p/5g3/6kBR/9/6Ns1/9/9/9/9 b rb3g3s3n4l16p 1";
#[cfg(test)]
const FUTILE_INTERPOSITION_NINE_SFEN: &str = "9/6p1k/7P1/6nB1/5R3/7L1/9/9/K8 b rb4g4s3n3l16p 1";

#[derive(Clone, Debug, Eq, PartialEq)]
struct ApiError {
    code: &'static str,
    message: String,
}

impl ApiError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn into_js(self) -> JsValue {
        let error = Object::new();
        let _ = Reflect::set(
            &error,
            &JsValue::from_str("code"),
            &JsValue::from_str(self.code),
        );
        let _ = Reflect::set(
            &error,
            &JsValue::from_str("message"),
            &JsValue::from_str(&self.message),
        );
        error.into()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct SearchResult {
    best_move: String,
    score: i32,
    depth: u32,
    nodes: u32,
    used_fallback: bool,
    evaluator: EvaluatorMetadata,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PositionResult {
    kind: &'static str,
    score_cp: Option<i32>,
    mate_plies: Option<u32>,
    winner: Option<&'static str>,
    side_to_move: &'static str,
    depth: u32,
    nodes: u32,
    bound: &'static str,
    aborted: bool,
    abort_reason: Option<&'static str>,
    used_fallback: bool,
    best_move: Option<String>,
    principal_variation: Vec<String>,
    terminal_reason: Option<&'static str>,
    in_check: bool,
    evaluator: EvaluatorMetadata,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MultiPvCandidateResult {
    rank: u32,
    root_move: String,
    kind: &'static str,
    score_cp: Option<i32>,
    mate_plies: Option<u32>,
    winner: Option<&'static str>,
    side_to_move: &'static str,
    depth: u32,
    nodes: u32,
    bound: &'static str,
    principal_variation: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MultiPvPositionResult {
    side_to_move: &'static str,
    depth: u32,
    nodes: u32,
    completed_nodes: u32,
    aborted: bool,
    abort_reason: Option<&'static str>,
    used_fallback: bool,
    terminal_reason: Option<&'static str>,
    in_check: bool,
    candidates: Vec<MultiPvCandidateResult>,
    evaluator: EvaluatorMetadata,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct EvaluatorMetadata {
    id: &'static str,
    version: &'static str,
    weight_sha256: Option<String>,
}

impl EvaluatorMetadata {
    const fn material() -> Self {
        Self {
            id: "material",
            version: "material-v1",
            weight_sha256: None,
        }
    }

    fn loaded(format: sekirei_core::nnue::EvalFileFormat, weight_sha256: String) -> Self {
        let (id, version) = match format {
            sekirei_core::nnue::EvalFileFormat::Sekirei => ("sekirei-nnue", "SEKIRW01"),
            sekirei_core::nnue::EvalFileFormat::HalfKp => {
                ("halfkp", "HalfKP-256x2-32-32-v0x7af32f16")
            }
        };
        Self {
            id,
            version,
            weight_sha256: Some(weight_sha256),
        }
    }
}

static EVALUATOR_METADATA: OnceLock<EvaluatorMetadata> = OnceLock::new();

fn valid_commit(commit: &str) -> bool {
    commit.len() == 40
        && commit
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn package_identity() -> (&'static str, Option<&'static str>, Option<&'static str>) {
    let (Some(source), Some(build)) = (
        option_env!("SEKIREI_WASM_SOURCE_COMMIT"),
        option_env!("SEKIREI_WASM_BUILD_COMMIT"),
    ) else {
        return ("local", None, None);
    };
    if !valid_commit(source) || !valid_commit(build) {
        return ("local", None, None);
    }
    match option_env!("SEKIREI_WASM_BUILD_PROVENANCE") {
        Some("release") => ("release", Some(source), Some(build)),
        Some("candidate") if source == build => ("candidate", Some(source), Some(build)),
        _ => ("local", None, None),
    }
}

fn source_commit() -> Option<&'static str> {
    package_identity().1
}

fn build_commit() -> Option<&'static str> {
    package_identity().2
}

fn build_provenance() -> &'static str {
    package_identity().0
}

fn evaluator_metadata() -> EvaluatorMetadata {
    EVALUATOR_METADATA
        .get()
        .cloned()
        .unwrap_or_else(EvaluatorMetadata::material)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct EvaluatorLoadMetadata {
    format: &'static str,
    byte_count: u32,
    evaluator: EvaluatorMetadata,
}

fn load_evaluator_bytes_impl(bytes: &[u8]) -> Result<EvaluatorLoadMetadata, ApiError> {
    if bytes.len() > MAX_EVALUATOR_BYTES {
        return Err(ApiError::new(
            "evaluator_too_large",
            format!("evaluator must be at most {MAX_EVALUATOR_BYTES} bytes"),
        ));
    }
    if EVALUATOR_METADATA.get().is_some() {
        return Err(ApiError::new(
            "evaluator_already_loaded",
            "an evaluator is already loaded; recreate the Web Worker to reset it",
        ));
    }
    let hash = sha256_hex(bytes);
    let format = sekirei_core::nnue::load_evaluator_bytes(bytes).map_err(|error| {
        let code = if error.kind() == std::io::ErrorKind::AlreadyExists {
            "evaluator_already_loaded"
        } else {
            "invalid_evaluator"
        };
        ApiError::new(code, error.to_string())
    })?;
    let evaluator = EvaluatorMetadata::loaded(format, hash);
    EVALUATOR_METADATA.set(evaluator.clone()).map_err(|_| {
        ApiError::new(
            "evaluator_already_loaded",
            "an evaluator is already loaded; recreate the Web Worker to reset it",
        )
    })?;
    Ok(EvaluatorLoadMetadata {
        format: format.as_str(),
        byte_count: bytes.len() as u32,
        evaluator,
    })
}

fn side_name(side: Color) -> &'static str {
    match side {
        Color::Black => "b",
        Color::White => "w",
    }
}

fn score_fields(
    score: i32,
    side: Color,
) -> (&'static str, Option<i32>, Option<u32>, Option<&'static str>) {
    if score.abs() >= MATE_SCORE - 1000 {
        (
            "mate",
            None,
            Some((MATE_SCORE - score.abs()).max(0) as u32),
            Some(side_name(if score > 0 { side } else { side.flip() })),
        )
    } else {
        ("cp", Some(score), None, None)
    }
}

fn classify_score(result: &mut PositionResult, score: i32, side: Color) {
    let (kind, score_cp, mate_plies, winner) = score_fields(score, side);
    result.kind = kind;
    result.score_cp = score_cp;
    result.mate_plies = mate_plies;
    result.winner = winner;
}

fn validate_analysis_inventory(sfen: &str) -> Result<(), ApiError> {
    if sfen.len() > MAX_SFEN_BYTES {
        return Err(ApiError::new(
            "input_too_large",
            format!("SFEN must be at most {MAX_SFEN_BYTES} bytes"),
        ));
    }
    let mut fields = sfen.split_whitespace();
    let (Some(board), Some(_side), Some(hand)) = (fields.next(), fields.next(), fields.next())
    else {
        // Keep the existing SFEN parser's malformed-input diagnostics.
        return Ok(());
    };
    let index = |piece: char| match piece.to_ascii_uppercase() {
        'P' => Some(0),
        'L' => Some(1),
        'N' => Some(2),
        'S' => Some(3),
        'G' => Some(4),
        'B' => Some(5),
        'R' => Some(6),
        'K' => Some(7),
        _ => None,
    };
    let mut total = [0u32; 8];
    let limit = [18, 4, 4, 4, 4, 2, 2, 2];
    let inventory_error = || {
        ApiError::new(
            "invalid_position",
            "piece inventory exceeds standard shogi limits",
        )
    };
    // Count promoted pieces as their base kind, across both colors. Missing
    // pieces are allowed (handicaps and composed problems), extras are not.
    for piece in board.chars().filter_map(index) {
        total[piece] += 1;
        if total[piece] > limit[piece] {
            return Err(inventory_error());
        }
    }
    if hand != "-" {
        let mut count = 0u32;
        for token in hand.chars() {
            if let Some(digit) = token.to_digit(10) {
                count = count
                    .checked_mul(10)
                    .and_then(|n| n.checked_add(digit))
                    .ok_or_else(inventory_error)?;
            } else {
                let piece = index(token)
                    .filter(|&kind| kind != 7)
                    .ok_or_else(|| ApiError::new("invalid_sfen", "invalid hand piece"))?;
                total[piece] = total[piece]
                    .checked_add(count.max(1))
                    .ok_or_else(inventory_error)?;
                if total[piece] > limit[piece] {
                    return Err(inventory_error());
                }
                count = 0;
            }
        }
    }
    // This must run before Board::from_sfen: its packed Hand representation
    // assumes a physical inventory, and oversized counts can panic while
    // recomputing the hash. Combined inventory also protects later captures.
    Ok(())
}

fn analyze_position_impl(
    sfen: &str,
    max_depth: u32,
    max_nodes: u32,
) -> Result<PositionResult, ApiError> {
    validate_search_limits(max_depth, max_nodes)?;
    validate_analysis_inventory(sfen)?;
    let mut board = parse_board(sfen)?;
    // Rules APIs retain their original permissive parsing contract. Analysis
    // requires kings so a malformed setup is not mistaken for a finite score.
    if [Color::Black, Color::White]
        .iter()
        .any(|&side| board.pieces(side, PieceKind::Ou).popcount() != 1)
        || is_in_check(&board, board.side_to_move.flip())
    {
        return Err(ApiError::new(
            "invalid_position",
            "analysis requires one king per side and the non-moving king not in check",
        ));
    }
    let side = board.side_to_move;
    let in_check = is_in_check(&board, side);
    let mut result = PositionResult {
        kind: "unknown",
        score_cp: None,
        mate_plies: None,
        winner: None,
        side_to_move: side_name(side),
        depth: 0,
        nodes: 0,
        bound: "unknown",
        aborted: false,
        abort_reason: None,
        used_fallback: false,
        best_move: None,
        principal_variation: Vec::new(),
        terminal_reason: None,
        in_check,
        evaluator: evaluator_metadata(),
    };
    if generate_legal_moves(&mut board).is_empty() {
        result.kind = "terminal";
        result.bound = "exact";
        result.terminal_reason = Some(if in_check { "checkmate" } else { "no_moves" });
        // In shogi, having no legal move is a loss, not a chess stalemate.
        result.winner = Some(side_name(side.flip()));
        return Ok(result);
    }
    let mut searcher = Searcher::new(Tt::new_for_evaluation(SEARCH_TT_MIB, false));
    searcher.set_ybw_split(false);
    let history = PositionHistory::initial(board.hash());
    let (info, iterations) = searcher.search_with_history_trace(
        &mut board,
        SearchConfig {
            max_depth,
            node_limit: Some(u64::from(max_nodes)),
            time_limit: None,
            soft_limit: None,
            multi_pv: 1,
        },
        &history,
    );
    result.nodes = info.nodes.min(u64::from(u32::MAX)) as u32;
    result.aborted = info.aborted;
    result.abort_reason = info.aborted.then_some("node_limit");
    // The core may select a move from a partially completed deeper pass.
    // Keep score, bound, depth, and bestMove together from the same completed
    // pass instead. An initial fallback is useful for play, not graph data.
    if let Some(completed) = iterations.last() {
        result.depth = completed.depth;
        result.bound = completed.bound.as_str();
        result.best_move = completed.best_move.map(move_to_usi);
        result.principal_variation = completed.pv.iter().copied().map(move_to_usi).collect();
        if completed.bound.as_str() != "unknown" {
            classify_score(&mut result, completed.score, side);
        }
    } else {
        result.used_fallback = info.best_move.is_some();
        result.best_move = info.best_move.map(move_to_usi);
    }
    Ok(result)
}

fn multi_pv_candidate_result(
    candidate: &MultiPvCandidate,
    depth: u32,
    nodes: u64,
    side: Color,
) -> MultiPvCandidateResult {
    let (kind, score_cp, mate_plies, winner) = score_fields(candidate.score, side);
    MultiPvCandidateResult {
        rank: candidate.rank,
        root_move: move_to_usi(candidate.root_move),
        kind,
        score_cp,
        mate_plies,
        winner,
        side_to_move: side_name(side),
        depth,
        nodes: nodes.min(u64::from(u32::MAX)) as u32,
        bound: candidate.bound.as_str(),
        principal_variation: candidate.pv.iter().copied().map(move_to_usi).collect(),
    }
}

fn analyze_position_multi_pv_impl(
    sfen: &str,
    max_depth: u32,
    max_nodes: u32,
    candidate_lines: u32,
) -> Result<MultiPvPositionResult, ApiError> {
    validate_search_limits(max_depth, max_nodes)?;
    if !(1..=BROWSER_MAX_CANDIDATE_LINES).contains(&candidate_lines) {
        return Err(ApiError::new(
            "invalid_candidate_lines",
            format!("candidateLines must be in 1..={BROWSER_MAX_CANDIDATE_LINES}"),
        ));
    }
    validate_analysis_inventory(sfen)?;
    let mut board = parse_board(sfen)?;
    if [Color::Black, Color::White]
        .iter()
        .any(|&side| board.pieces(side, PieceKind::Ou).popcount() != 1)
        || is_in_check(&board, board.side_to_move.flip())
    {
        return Err(ApiError::new(
            "invalid_position",
            "analysis requires one king per side and the non-moving king not in check",
        ));
    }
    let side = board.side_to_move;
    let in_check = is_in_check(&board, side);
    let evaluator = evaluator_metadata();
    if generate_legal_moves(&mut board).is_empty() {
        return Ok(MultiPvPositionResult {
            side_to_move: side_name(side),
            depth: 0,
            nodes: 0,
            completed_nodes: 0,
            aborted: false,
            abort_reason: None,
            used_fallback: false,
            terminal_reason: Some(if in_check { "checkmate" } else { "no_moves" }),
            in_check,
            candidates: Vec::new(),
            evaluator,
        });
    }

    let mut searcher = Searcher::new(Tt::new_for_evaluation(SEARCH_TT_MIB, false));
    searcher.set_ybw_split(false);
    let history = PositionHistory::initial(board.hash());
    let (info, iterations) = searcher.search_multi_pv_with_history_trace(
        &mut board,
        SearchConfig {
            max_depth,
            node_limit: Some(u64::from(max_nodes)),
            time_limit: None,
            soft_limit: None,
            multi_pv: candidate_lines,
        },
        &history,
    );
    let completed = iterations.last();
    let candidates = completed
        .map(|iteration| {
            iteration
                .candidates
                .iter()
                .map(|candidate| {
                    multi_pv_candidate_result(candidate, iteration.depth, iteration.nodes, side)
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(MultiPvPositionResult {
        side_to_move: side_name(side),
        depth: completed.map_or(0, |iteration| iteration.depth),
        nodes: info.nodes.min(u64::from(u32::MAX)) as u32,
        completed_nodes: completed.map_or(0, |iteration| {
            iteration.nodes.min(u64::from(u32::MAX)) as u32
        }),
        aborted: info.aborted,
        abort_reason: info.aborted.then_some("node_limit"),
        used_fallback: completed.is_none() && info.best_move.is_some(),
        terminal_reason: None,
        in_check,
        candidates,
        evaluator,
    })
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MateInOneResult {
    valid_position: bool,
    position_policy: &'static str,
    defender_already_in_check: bool,
    invalid_reason: Option<&'static str>,
    solutions: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MateResult {
    valid_position: bool,
    position_policy: &'static str,
    distance_rule: &'static str,
    outcome: &'static str,
    shortest_mate_ply: Option<u32>,
    solutions: Vec<String>,
    unique_solution: bool,
    nodes: u32,
    aborted: bool,
    reason: Option<&'static str>,
}

fn parse_board(sfen: &str) -> Result<Board, ApiError> {
    if sfen.len() > MAX_SFEN_BYTES {
        return Err(ApiError::new(
            "input_too_large",
            format!("SFEN must be at most {MAX_SFEN_BYTES} bytes"),
        ));
    }
    Board::from_sfen(sfen).map_err(|message| ApiError::new("invalid_sfen", message))
}

#[cfg(any(test, target_arch = "wasm32"))]
fn legal_move_strings(sfen: &str) -> Result<Vec<String>, ApiError> {
    let mut board = parse_board(sfen)?;
    let mut moves = generate_legal_moves(&mut board)
        .into_iter()
        .map(move_to_usi)
        .collect::<Vec<_>>();
    moves.sort_unstable();
    Ok(moves)
}

fn analyze_mate_in_one_impl(sfen: &str) -> Result<MateInOneResult, ApiError> {
    analyze_mate_in_one_with_policy_impl(sfen, MatePositionPolicy::RequireBothKings)
}

fn analyze_mate_in_one_with_policy_impl(
    sfen: &str,
    position_policy: MatePositionPolicy,
) -> Result<MateInOneResult, ApiError> {
    let board = parse_board(sfen)?;
    let analysis = analyze_core_mate_in_one_with_policy(&board, position_policy);
    let valid_position = analysis.valid_position();
    let defender_already_in_check = analysis.defender_already_in_check();
    let invalid_reason = analysis.invalid_reason.map(MateInOneInvalidReason::code);
    let mut solutions = analysis
        .solutions
        .into_iter()
        .map(move_to_usi)
        .collect::<Vec<_>>();
    solutions.sort_unstable();
    Ok(MateInOneResult {
        valid_position,
        position_policy: position_policy.code(),
        defender_already_in_check,
        invalid_reason,
        solutions,
    })
}

fn validate_mate_limits(max_ply: u32, node_limit: u32) -> Result<(), ApiError> {
    if !(1..=MAX_MATE_PLY).contains(&max_ply) {
        return Err(ApiError::new(
            "invalid_mate_limit",
            format!("maxPly must be in 1..={MAX_MATE_PLY}"),
        ));
    }
    if !(1..=MAX_MATE_NODES).contains(&node_limit) {
        return Err(ApiError::new(
            "invalid_mate_limit",
            format!("nodeLimit must be in 1..={MAX_MATE_NODES}"),
        ));
    }
    Ok(())
}

fn analyze_mate_impl(sfen: &str, max_ply: u32, node_limit: u32) -> Result<MateResult, ApiError> {
    analyze_mate_with_policy_impl(
        sfen,
        max_ply,
        node_limit,
        MatePositionPolicy::RequireBothKings,
    )
}

fn analyze_mate_with_policy_impl(
    sfen: &str,
    max_ply: u32,
    node_limit: u32,
    position_policy: MatePositionPolicy,
) -> Result<MateResult, ApiError> {
    validate_mate_limits(max_ply, node_limit)?;
    let board = parse_board(sfen)?;
    let analysis =
        analyze_core_mate_with_policy(&board, max_ply, u64::from(node_limit), position_policy);
    let valid_position = analysis.valid_position();
    let outcome = analysis.outcome.code();
    let shortest_mate_ply = analysis.shortest_mate_ply;
    let unique_solution = analysis.unique_solution();
    let mut solutions = analysis
        .solutions
        .into_iter()
        .map(move_to_usi)
        .collect::<Vec<_>>();
    solutions.sort_unstable();
    let reason = analysis
        .invalid_reason
        .map(MateInOneInvalidReason::code)
        .or_else(|| analysis.abort_reason.map(MateAnalysisAbortReason::code));
    Ok(MateResult {
        valid_position,
        position_policy: position_policy.code(),
        distance_rule: MateDistanceRule::AllLegalDefenderReplies.code(),
        outcome,
        shortest_mate_ply,
        solutions,
        unique_solution,
        nodes: analysis.nodes.min(u64::from(u32::MAX)) as u32,
        aborted: analysis.aborted,
        reason,
    })
}

#[cfg(any(test, target_arch = "wasm32"))]
fn apply_move_impl(sfen: &str, usi_move: &str) -> Result<String, ApiError> {
    if usi_move.len() > MAX_MOVE_BYTES {
        return Err(ApiError::new(
            "input_too_large",
            format!("USI move must be at most {MAX_MOVE_BYTES} bytes"),
        ));
    }
    let mut board = parse_board(sfen)?;
    let mv = move_from_usi(usi_move, &board)
        .map_err(|message| ApiError::new("invalid_move", message))?;
    board.do_move(mv);
    Ok(board_to_sfen(&board))
}

fn validate_search_limits(max_depth: u32, max_nodes: u32) -> Result<(), ApiError> {
    if !(1..=MAX_SEARCH_DEPTH).contains(&max_depth) {
        return Err(ApiError::new(
            "invalid_search_limit",
            format!("maxDepth must be in 1..={MAX_SEARCH_DEPTH}"),
        ));
    }
    if !(1..=MAX_SEARCH_NODES).contains(&max_nodes) {
        return Err(ApiError::new(
            "invalid_search_limit",
            format!("maxNodes must be in 1..={MAX_SEARCH_NODES}"),
        ));
    }
    Ok(())
}

/// Evaluator chosen for one search call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SearchEvaluator {
    /// Whatever is loaded in this instance: material until `loadEvaluator`
    /// succeeds, then that network.
    Active,
    /// The built-in material evaluator, even when a network is loaded.
    Material,
}

impl SearchEvaluator {
    fn parse(value: &str) -> Result<Self, ApiError> {
        match value {
            "active" => Ok(Self::Active),
            "material" => Ok(Self::Material),
            _ => Err(ApiError::new(
                "invalid_evaluator_choice",
                "evaluator must be \"active\" or \"material\"",
            )),
        }
    }
}

fn computer_move_impl(
    sfen: &str,
    max_depth: u32,
    max_nodes: u32,
) -> Result<SearchResult, ApiError> {
    computer_move_with_evaluator_impl(sfen, max_depth, max_nodes, SearchEvaluator::Active)
}

fn computer_move_with_evaluator_impl(
    sfen: &str,
    max_depth: u32,
    max_nodes: u32,
    evaluator: SearchEvaluator,
) -> Result<SearchResult, ApiError> {
    validate_search_limits(max_depth, max_nodes)?;
    // The material choice switches the process-wide evaluator off until the
    // guard drops at the end of this call. Every board and searcher below is
    // built inside that window, and WASM runs one search at a time.
    let (_suspension, metadata) = match evaluator {
        SearchEvaluator::Active => (None, evaluator_metadata()),
        SearchEvaluator::Material => (
            Some(sekirei_core::nnue::suspend_loaded_evaluator()),
            EvaluatorMetadata::material(),
        ),
    };
    let mut board = parse_board(sfen)?;
    let mut legal = generate_legal_moves(&mut board);
    if legal.is_empty() {
        return Err(ApiError::new(
            "terminal_position",
            "the position has no legal moves",
        ));
    }
    legal.sort_unstable_by_key(|mv| move_to_usi(*mv));

    let mut searcher = Searcher::new(Tt::new_for_evaluation(SEARCH_TT_MIB, false));
    searcher.set_ybw_split(false);
    let info = searcher.search(
        &mut board,
        SearchConfig {
            max_depth,
            node_limit: Some(u64::from(max_nodes)),
            time_limit: None,
            soft_limit: None,
            multi_pv: 1,
        },
    );
    let (best_move, used_fallback) = match info.best_move {
        Some(best_move) => (best_move, false),
        None => (legal[0], true),
    };
    Ok(SearchResult {
        best_move: move_to_usi(best_move),
        score: info.score,
        depth: info.depth,
        nodes: info.nodes.min(u64::from(u32::MAX)) as u32,
        used_fallback,
        evaluator: metadata,
    })
}

/// Return the fixed browser-search worker contract for this package build.
#[wasm_bindgen(js_name = searchCapabilities)]
pub fn search_capabilities() -> SearchCapabilities {
    SearchCapabilities
}

/// Return package provenance before creating a board or loading an evaluator.
#[wasm_bindgen(js_name = packageInfo)]
pub fn package_info() -> PackageInfo {
    PackageInfo
}

/// Validate and activate one evaluator supplied by the browser as bytes.
///
/// Loading is fail-closed and one-shot. A rejected image leaves material
/// evaluation active. After a successful load, recreate the Web Worker (and
/// therefore this WebAssembly instance) to use another evaluator.
#[wasm_bindgen(js_name = loadEvaluator)]
pub fn load_evaluator(bytes: &[u8]) -> Result<EvaluatorLoadResult, JsValue> {
    load_evaluator_bytes_impl(bytes)
        .map(|metadata| EvaluatorLoadResult { metadata })
        .map_err(ApiError::into_js)
}

/// Return the standard shogi starting position as SFEN.
#[wasm_bindgen(js_name = startSfen)]
pub fn start_sfen() -> String {
    STARTPOS_SFEN.to_owned()
}

/// Return every legal move for `sfen`, sorted in USI notation.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = legalMoves)]
pub fn legal_moves(sfen: &str) -> Result<Array, JsValue> {
    let array = Array::new();
    for mv in legal_move_strings(sfen).map_err(ApiError::into_js)? {
        array.push(&JsValue::from_str(&mv));
    }
    Ok(array)
}

/// Validate a mate-in-one problem and return all complete legal solutions.
///
/// The SFEN side to move is the attacker. A malformed SFEN is returned as an
/// `invalid_sfen` error; a structurally invalid problem position is represented
/// by `validPosition = false` and `invalidReason` in the result.
#[wasm_bindgen(js_name = analyzeMateInOne)]
pub fn analyze_mate_in_one(sfen: &str) -> Result<MateInOneAnalysis, JsValue> {
    analyze_mate_in_one_impl(sfen)
        .map(|result| MateInOneAnalysis { result })
        .map_err(ApiError::into_js)
}

/// Analyze a mate-in-one tsume diagram that may omit the attacking king.
///
/// The defending king remains mandatory and unique. If the attacking king is
/// present, ordinary self-check and countercheck legality is still enforced.
#[wasm_bindgen(js_name = analyzeSingleKingMateInOne)]
pub fn analyze_single_king_mate_in_one(sfen: &str) -> Result<MateInOneAnalysis, JsValue> {
    analyze_mate_in_one_with_policy_impl(sfen, MatePositionPolicy::AllowMissingAttackerKing)
        .map(|result| MateInOneAnalysis { result })
        .map_err(ApiError::into_js)
}

/// Find the shortest forced mate up to `maxPly` and return all first moves.
///
/// The attacker may play checking moves only; the defender may play every
/// legal reply. `maxPly` must be in `1..=15` and `nodeLimit` in
/// `1..=1000000`. An exhausted node budget returns `outcome = "unknown"`
/// with no partial solutions.
#[wasm_bindgen(js_name = analyzeMate)]
pub fn analyze_mate(sfen: &str, max_ply: u32, node_limit: u32) -> Result<MateAnalysis, JsValue> {
    analyze_mate_impl(sfen, max_ply, node_limit)
        .map(|result| MateAnalysis { result })
        .map_err(ApiError::into_js)
}

/// Analyze a bounded tsume diagram that may omit the attacking king.
///
/// `shortestProofPly` counts every legal defending reply, including futile
/// interpositions. It is therefore not necessarily the move count printed by
/// a tsume-shogi problem source that omits such interpositions.
#[wasm_bindgen(js_name = analyzeSingleKingMate)]
pub fn analyze_single_king_mate(
    sfen: &str,
    max_ply: u32,
    node_limit: u32,
) -> Result<MateAnalysis, JsValue> {
    analyze_mate_with_policy_impl(
        sfen,
        max_ply,
        node_limit,
        MatePositionPolicy::AllowMissingAttackerKing,
    )
    .map(|result| MateAnalysis { result })
    .map_err(ApiError::into_js)
}

/// Validate and apply one USI move, returning the resulting SFEN.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = applyMove)]
pub fn apply_move(sfen: &str, usi_move: &str) -> Result<String, JsValue> {
    apply_move_impl(sfen, usi_move).map_err(ApiError::into_js)
}

/// Select one legal move using the active evaluator and bounded sequential search.
///
/// `max_depth` must be in `1..=8`; `max_nodes` must be in `1..=100000`.
/// Evaluator bytes may be loaded once through [`load_evaluator`]; no filesystem
/// access is exposed. Search is fixed to one worker; inspect
/// [`search_capabilities`] before presenting any worker-count UI and read
/// `effectiveWorkers` from the returned result.
#[wasm_bindgen(js_name = computerMove)]
pub fn computer_move(sfen: &str, max_depth: u32, max_nodes: u32) -> Result<ComputerMove, JsValue> {
    computer_move_impl(sfen, max_depth, max_nodes)
        .map(|result| ComputerMove { result })
        .map_err(ApiError::into_js)
}

/// Select one legal move like [`computer_move`], choosing the evaluator for
/// this search only.
///
/// `evaluator` is `"active"` (same as [`computer_move`]) or `"material"`.
/// `"material"` uses the built-in material evaluator even after
/// [`load_evaluator`] succeeded, without unloading or re-reading the network;
/// later `"active"` searches use the loaded network again. The result's
/// `evaluatorId`, `evaluatorVersion` and `evaluatorWeightSha256` describe the
/// evaluator this search actually used; material has no hash. Any other value
/// throws `invalid_evaluator_choice`.
#[wasm_bindgen(js_name = computerMoveWithEvaluator)]
pub fn computer_move_with_evaluator(
    sfen: &str,
    max_depth: u32,
    max_nodes: u32,
    #[wasm_bindgen(unchecked_param_type = "'active' | 'material'")] evaluator: &str,
) -> Result<ComputerMove, JsValue> {
    SearchEvaluator::parse(evaluator)
        .and_then(|choice| computer_move_with_evaluator_impl(sfen, max_depth, max_nodes, choice))
        .map(|result| ComputerMove { result })
        .map_err(ApiError::into_js)
}

/// Analyze a position without applying a move. Score, bound, and depth always
/// refer to the same fully completed iteration. An initial node-limit fallback
/// returns `unknown`, never a fabricated zero. Limits match [`computer_move`].
#[wasm_bindgen(js_name = analyzePosition)]
pub fn analyze_position(
    sfen: &str,
    max_depth: u32,
    max_nodes: u32,
) -> Result<PositionAnalysis, JsValue> {
    analyze_position_impl(sfen, max_depth, max_nodes)
        .map(|result| PositionAnalysis { result })
        .map_err(ApiError::into_js)
}

/// Analyze up to `candidateLines` unique root moves under one global budget.
///
/// Only complete candidate sets from a fully completed iteration are exposed.
/// A partially searched deeper set is discarded, while `nodes`, `aborted`,
/// and `abortReason` still describe the whole request. Search is sequential
/// and bounded by the same depth/node limits as [`analyze_position`].
#[wasm_bindgen(js_name = analyzePositionMultiPv)]
pub fn analyze_position_multi_pv(
    sfen: &str,
    max_depth: u32,
    max_nodes: u32,
    candidate_lines: u32,
) -> Result<MultiPvPositionAnalysis, JsValue> {
    analyze_position_multi_pv_impl(sfen, max_depth, max_nodes, candidate_lines)
        .map(|result| MultiPvPositionAnalysis { result })
        .map_err(ApiError::into_js)
}

// Not named `tests.rs`: cargo-llvm-cov drops such files from the coverage gate.
#[cfg(test)]
#[path = "unit.rs"]
mod tests;

#[cfg(all(test, target_arch = "wasm32"))]
mod browser_tests;
