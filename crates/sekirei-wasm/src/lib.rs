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

/// Result returned by [`computer_move`].
#[wasm_bindgen]
pub struct ComputerMove {
    result: SearchResult,
}

/// Typed evaluation of one position, separate from the move-selection API.
#[wasm_bindgen]
pub struct PositionAnalysis {
    result: PositionResult,
}

/// One ranked candidate from a fully completed MultiPV iteration.
#[wasm_bindgen]
pub struct MultiPvCandidateAnalysis {
    result: MultiPvCandidateResult,
}

#[wasm_bindgen]
impl MultiPvCandidateAnalysis {
    /// One-based rank within the completed candidate set.
    #[wasm_bindgen(getter)]
    pub fn rank(&self) -> u32 {
        self.result.rank
    }

    /// Unique legal root move represented by this line.
    #[wasm_bindgen(getter, js_name = rootMove)]
    pub fn root_move(&self) -> String {
        self.result.root_move.clone()
    }

    /// `cp` or `mate`; unknown and terminal candidates are never fabricated.
    #[wasm_bindgen(getter, unchecked_return_type = "'cp' | 'mate'")]
    pub fn kind(&self) -> String {
        self.result.kind.to_owned()
    }

    /// Completed normal evaluation in centipawns from the moving side.
    #[wasm_bindgen(getter, js_name = scoreCp)]
    pub fn score_cp(&self) -> Option<i32> {
        self.result.score_cp
    }

    /// Absolute mate distance in plies, when this is a mate score.
    #[wasm_bindgen(getter, js_name = matePlies)]
    pub fn mate_plies(&self) -> Option<u32> {
        self.result.mate_plies
    }

    /// Winning side for a mate score, when known.
    #[wasm_bindgen(getter, unchecked_return_type = "'b' | 'w' | undefined")]
    pub fn winner(&self) -> Option<String> {
        self.result.winner.map(str::to_owned)
    }

    /// `b` means Black/Sente; `w` means White/Gote.
    #[wasm_bindgen(getter, js_name = sideToMove, unchecked_return_type = "'b' | 'w'")]
    pub fn side_to_move(&self) -> String {
        self.result.side_to_move.to_owned()
    }

    /// Perspective of normal scores and bound inequalities.
    #[wasm_bindgen(getter, js_name = scorePerspective, unchecked_return_type = "'sideToMove'")]
    pub fn score_perspective(&self) -> String {
        "sideToMove".to_owned()
    }

    /// Unit used only by `scoreCp`.
    #[wasm_bindgen(getter, js_name = scoreUnit, unchecked_return_type = "'cp'")]
    pub fn score_unit(&self) -> String {
        "cp".to_owned()
    }

    /// Shared completed root depth for this candidate set.
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.result.depth
    }

    /// Cumulative request nodes through this completed candidate set.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Proof status returned by this candidate's root search.
    #[wasm_bindgen(getter, unchecked_return_type = "'exact' | 'lower' | 'upper'")]
    pub fn bound(&self) -> String {
        self.result.bound.to_owned()
    }

    /// Candidates are published only after the complete set finishes.
    #[wasm_bindgen(getter, js_name = cutoffState, unchecked_return_type = "'completed_iteration'")]
    pub fn cutoff_state(&self) -> String {
        "completed_iteration".to_owned()
    }

    /// Legal PV from the same completed iteration as score and depth.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = principalVariation, unchecked_return_type = "string[]")]
    pub fn principal_variation(&self) -> Array {
        let array = Array::new();
        for mv in &self.result.principal_variation {
            array.push(&JsValue::from_str(mv));
        }
        array
    }

    /// Distinguishes a root-only completed line from a longer PV.
    #[wasm_bindgen(getter, js_name = pvSource, unchecked_return_type = "'root_only' | 'completed_iteration'")]
    pub fn pv_source(&self) -> String {
        if self.result.principal_variation.len() == 1 {
            "root_only"
        } else {
            "completed_iteration"
        }
        .to_owned()
    }
}

/// Bounded sequential MultiPV analysis for one browser-supplied position.
#[wasm_bindgen]
pub struct MultiPvPositionAnalysis {
    result: MultiPvPositionResult,
}

#[wasm_bindgen]
impl MultiPvPositionAnalysis {
    /// `b` means Black/Sente; `w` means White/Gote.
    #[wasm_bindgen(getter, js_name = sideToMove, unchecked_return_type = "'b' | 'w'")]
    pub fn side_to_move(&self) -> String {
        self.result.side_to_move.to_owned()
    }

    /// Perspective of every candidate score and bound.
    #[wasm_bindgen(getter, js_name = scorePerspective, unchecked_return_type = "'sideToMove'")]
    pub fn score_perspective(&self) -> String {
        "sideToMove".to_owned()
    }

    /// Deepest iteration whose complete candidate set was published.
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.result.depth
    }

    /// Total request nodes, including an interrupted deeper candidate set.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Nodes consumed through the published completed candidate set.
    #[wasm_bindgen(getter, js_name = completedNodes)]
    pub fn completed_nodes(&self) -> u32 {
        self.result.completed_nodes
    }

    /// Whether a later iteration or candidate set hit the global node budget.
    #[wasm_bindgen(getter)]
    pub fn aborted(&self) -> bool {
        self.result.aborted
    }

    /// Stable stop reason; absent if the requested search completed.
    #[wasm_bindgen(getter, js_name = abortReason, unchecked_return_type = "'node_limit' | undefined")]
    pub fn abort_reason(&self) -> Option<String> {
        self.result.abort_reason.map(str::to_owned)
    }

    /// Search found a legal fallback, but no candidate set completed.
    #[wasm_bindgen(getter, js_name = usedFallback)]
    pub fn used_fallback(&self) -> bool {
        self.result.used_fallback
    }

    /// Reason for terminal (no-legal-moves) results only.
    #[wasm_bindgen(getter, js_name = terminalReason, unchecked_return_type = "'checkmate' | 'no_moves' | undefined")]
    pub fn terminal_reason(&self) -> Option<String> {
        self.result.terminal_reason.map(str::to_owned)
    }

    /// Whether the king of the moving side is currently in check.
    #[wasm_bindgen(getter, js_name = inCheck)]
    pub fn in_check(&self) -> bool {
        self.result.in_check
    }

    /// Number of complete, unique candidates available through [`Self::candidate`].
    #[wasm_bindgen(getter, js_name = candidateCount)]
    pub fn candidate_count(&self) -> u32 {
        self.result.candidates.len() as u32
    }

    /// Return one owned candidate object. Call `free()` after reading it.
    #[wasm_bindgen(js_name = candidate)]
    pub fn candidate(&self, index: u32) -> Option<MultiPvCandidateAnalysis> {
        self.result
            .candidates
            .get(index as usize)
            .cloned()
            .map(|result| MultiPvCandidateAnalysis { result })
    }

    /// Evaluator that produced this candidate set.
    #[wasm_bindgen(getter, js_name = evaluatorId)]
    pub fn evaluator_id(&self) -> String {
        self.result.evaluator.id.to_owned()
    }

    /// Stable evaluator format/version label.
    #[wasm_bindgen(getter, js_name = evaluatorVersion)]
    pub fn evaluator_version(&self) -> String {
        self.result.evaluator.version.to_owned()
    }

    /// SHA-256 of the exact loaded weight bytes, absent for material.
    #[wasm_bindgen(getter, js_name = evaluatorWeightSha256)]
    pub fn evaluator_weight_sha256(&self) -> Option<String> {
        self.result.evaluator.weight_sha256.clone()
    }

    /// Cargo package version.
    #[wasm_bindgen(getter, js_name = engineVersion)]
    pub fn engine_version(&self) -> String {
        env!("CARGO_PKG_VERSION").to_owned()
    }

    /// Contract schema version, separate from engine and evaluator versions.
    #[wasm_bindgen(getter, js_name = apiVersion)]
    pub fn api_version(&self) -> u32 {
        API_VERSION
    }
}

#[wasm_bindgen]
impl PositionAnalysis {
    /// `cp`, `mate`, `terminal`, or `unknown`; unknown has no numeric score.
    #[wasm_bindgen(
        getter,
        unchecked_return_type = "'cp' | 'mate' | 'terminal' | 'unknown'"
    )]
    pub fn kind(&self) -> String {
        self.result.kind.to_owned()
    }

    /// Completed normal evaluation, in centipawns from the moving side.
    #[wasm_bindgen(getter, js_name = scoreCp)]
    pub fn score_cp(&self) -> Option<i32> {
        self.result.score_cp
    }

    /// Absolute mate distance in plies, as found by search (not shortest-mate proof).
    #[wasm_bindgen(getter, js_name = matePlies)]
    pub fn mate_plies(&self) -> Option<u32> {
        self.result.mate_plies
    }

    /// Winning side for a mate score or terminal position, when known.
    #[wasm_bindgen(getter, unchecked_return_type = "'b' | 'w' | undefined")]
    pub fn winner(&self) -> Option<String> {
        self.result.winner.map(str::to_owned)
    }

    /// `b` means Black/Sente; `w` means White/Gote.
    #[wasm_bindgen(getter, js_name = sideToMove, unchecked_return_type = "'b' | 'w'")]
    pub fn side_to_move(&self) -> String {
        self.result.side_to_move.to_owned()
    }

    /// Perspective of normal scores and bound inequalities.
    #[wasm_bindgen(getter, js_name = scorePerspective, unchecked_return_type = "'sideToMove'")]
    pub fn score_perspective(&self) -> String {
        "sideToMove".to_owned()
    }

    /// Unit used only by `scoreCp`; mate and terminal are not centipawns.
    #[wasm_bindgen(getter, js_name = scoreUnit, unchecked_return_type = "'cp'")]
    pub fn score_unit(&self) -> String {
        "cp".to_owned()
    }

    /// Completed iteration depth corresponding to this score (zero for none).
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.result.depth
    }

    /// Total search nodes, including an interrupted deeper pass.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Bound of the returned completed score, not the interrupted pass.
    #[wasm_bindgen(
        getter,
        unchecked_return_type = "'exact' | 'lower' | 'upper' | 'unknown'"
    )]
    pub fn bound(&self) -> String {
        self.result.bound.to_owned()
    }

    /// Whether a later pass was interrupted by the node budget.
    #[wasm_bindgen(getter)]
    pub fn aborted(&self) -> bool {
        self.result.aborted
    }

    /// Stable stop reason; absent if the requested search completed.
    #[wasm_bindgen(getter, js_name = abortReason, unchecked_return_type = "'node_limit' | undefined")]
    pub fn abort_reason(&self) -> Option<String> {
        self.result.abort_reason.map(str::to_owned)
    }

    /// A legal fallback was selected without completing any iteration.
    #[wasm_bindgen(getter, js_name = usedFallback)]
    pub fn used_fallback(&self) -> bool {
        self.result.used_fallback
    }

    /// Move from the completed iteration, or a legal fallback for unknown.
    #[wasm_bindgen(getter, js_name = bestMove)]
    pub fn best_move(&self) -> Option<String> {
        self.result.best_move.clone()
    }

    /// Legal primary PV from the same completed iteration as score and depth.
    /// A fallback move is deliberately not represented as a completed line.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = principalVariation, unchecked_return_type = "string[]")]
    pub fn principal_variation(&self) -> Array {
        let array = Array::new();
        for mv in &self.result.principal_variation {
            array.push(&JsValue::from_str(mv));
        }
        array
    }

    /// Provenance of `principalVariation`.
    #[wasm_bindgen(getter, js_name = pvSource, unchecked_return_type = "'completed_iteration' | 'none'")]
    pub fn pv_source(&self) -> String {
        if self.result.principal_variation.is_empty() {
            "none"
        } else {
            "completed_iteration"
        }
        .to_owned()
    }

    /// Number of candidate lines represented by this result (zero or one).
    #[wasm_bindgen(getter, js_name = candidateLineCount)]
    pub fn candidate_line_count(&self) -> u32 {
        u32::from(!self.result.principal_variation.is_empty())
    }

    /// Reason for terminal (no-legal-moves) results only.
    #[wasm_bindgen(getter, js_name = terminalReason, unchecked_return_type = "'checkmate' | 'no_moves' | undefined")]
    pub fn terminal_reason(&self) -> Option<String> {
        self.result.terminal_reason.map(str::to_owned)
    }

    /// Whether the king of the moving side is currently in check.
    #[wasm_bindgen(getter, js_name = inCheck)]
    pub fn in_check(&self) -> bool {
        self.result.in_check
    }

    /// Evaluator that produced this result.
    #[wasm_bindgen(getter, js_name = evaluatorId)]
    pub fn evaluator_id(&self) -> String {
        self.result.evaluator.id.to_owned()
    }

    /// Stable evaluator format/version label.
    #[wasm_bindgen(getter, js_name = evaluatorVersion)]
    pub fn evaluator_version(&self) -> String {
        self.result.evaluator.version.to_owned()
    }

    /// SHA-256 of the exact loaded weight bytes, absent for material.
    #[wasm_bindgen(getter, js_name = evaluatorWeightSha256)]
    pub fn evaluator_weight_sha256(&self) -> Option<String> {
        self.result.evaluator.weight_sha256.clone()
    }

    /// Cargo package version (candidate builds also need source provenance).
    #[wasm_bindgen(getter, js_name = engineVersion)]
    pub fn engine_version(&self) -> String {
        env!("CARGO_PKG_VERSION").to_owned()
    }

    /// Contract schema version, separate from engine and evaluator versions.
    #[wasm_bindgen(getter, js_name = apiVersion)]
    pub fn api_version(&self) -> u32 {
        API_VERSION
    }
}

#[wasm_bindgen]
impl ComputerMove {
    /// Legal USI move selected by the bounded search.
    #[wasm_bindgen(getter, js_name = bestMove)]
    pub fn best_move(&self) -> String {
        self.result.best_move.clone()
    }

    /// Search score from the current side's perspective.
    #[wasm_bindgen(getter)]
    pub fn score(&self) -> i32 {
        self.result.score
    }

    /// Deepest completed iterative-deepening depth.
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.result.depth
    }

    /// Nodes observed by the bounded search.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Whether the node budget expired before search produced a move.
    #[wasm_bindgen(getter, js_name = usedFallback)]
    pub fn used_fallback(&self) -> bool {
        self.result.used_fallback
    }

    /// Workers that actually participated in this search.
    ///
    /// Browser search is currently deterministic and sequential, so this is
    /// always one even when the host has more logical processors.
    #[wasm_bindgen(getter, js_name = effectiveWorkers)]
    pub fn effective_workers(&self) -> u32 {
        BROWSER_SEARCH_WORKERS
    }

    /// Evaluator that produced this move and score.
    #[wasm_bindgen(getter, js_name = evaluatorId)]
    pub fn evaluator_id(&self) -> String {
        self.result.evaluator.id.to_owned()
    }

    /// Stable evaluator format/version label.
    #[wasm_bindgen(getter, js_name = evaluatorVersion)]
    pub fn evaluator_version(&self) -> String {
        self.result.evaluator.version.to_owned()
    }

    /// SHA-256 of the exact loaded weight bytes, absent for material.
    #[wasm_bindgen(getter, js_name = evaluatorWeightSha256)]
    pub fn evaluator_weight_sha256(&self) -> Option<String> {
        self.result.evaluator.weight_sha256.clone()
    }
}

/// Metadata returned after one evaluator image has been validated and loaded.
#[wasm_bindgen]
pub struct EvaluatorLoadResult {
    metadata: EvaluatorLoadMetadata,
}

#[wasm_bindgen]
impl EvaluatorLoadResult {
    /// Parsed evaluator format.
    #[wasm_bindgen(getter)]
    pub fn format(&self) -> String {
        self.metadata.format.to_owned()
    }

    /// Number of bytes hashed, validated, and activated.
    #[wasm_bindgen(getter, js_name = byteCount)]
    pub fn byte_count(&self) -> u32 {
        self.metadata.byte_count
    }

    /// SHA-256 of the exact input bytes.
    #[wasm_bindgen(getter, js_name = weightSha256)]
    pub fn weight_sha256(&self) -> String {
        self.metadata
            .evaluator
            .weight_sha256
            .clone()
            .expect("loaded evaluators always have a hash")
    }

    /// Stable evaluator identifier used by search results.
    #[wasm_bindgen(getter, js_name = evaluatorId)]
    pub fn evaluator_id(&self) -> String {
        self.metadata.evaluator.id.to_owned()
    }

    /// Stable evaluator format/version label used by search results.
    #[wasm_bindgen(getter, js_name = evaluatorVersion)]
    pub fn evaluator_version(&self) -> String {
        self.metadata.evaluator.version.to_owned()
    }
}

/// Browser-search worker capabilities for this package build.
///
/// The current implementation intentionally has no worker-thread or
/// `SharedArrayBuffer` dependency. Clients must use these values instead of
/// inferring usable cores from `navigator.hardwareConcurrency`.
#[wasm_bindgen]
pub struct SearchCapabilities;

#[wasm_bindgen]
impl SearchCapabilities {
    /// Maximum worker count accepted by browser search.
    #[wasm_bindgen(getter, js_name = maxWorkers)]
    pub fn max_workers(&self) -> u32 {
        BROWSER_SEARCH_WORKERS
    }

    /// Worker count that browser search will actually use.
    #[wasm_bindgen(getter, js_name = effectiveWorkers)]
    pub fn effective_workers(&self) -> u32 {
        BROWSER_SEARCH_WORKERS
    }

    /// Whether this package can start additional browser worker threads.
    #[wasm_bindgen(getter, js_name = workerThreadsSupported)]
    pub fn worker_threads_supported(&self) -> bool {
        false
    }

    /// Whether browser search requires `SharedArrayBuffer`.
    #[wasm_bindgen(getter, js_name = sharedArrayBufferRequired)]
    pub fn shared_array_buffer_required(&self) -> bool {
        false
    }

    /// Maximum number of independently ranked PV lines exposed by analysis.
    #[wasm_bindgen(getter, js_name = maxCandidateLines)]
    pub fn max_candidate_lines(&self) -> u32 {
        BROWSER_MAX_CANDIDATE_LINES
    }

    /// Whether bounded browser MultiPV analysis is available.
    #[wasm_bindgen(getter, js_name = multiPvSupported)]
    pub fn multi_pv_supported(&self) -> bool {
        true
    }

    /// Largest evaluator byte image accepted before format validation.
    #[wasm_bindgen(getter, js_name = maxEvaluatorBytes)]
    pub fn max_evaluator_bytes(&self) -> u32 {
        MAX_EVALUATOR_BYTES as u32
    }

    /// Evaluator formats accepted by [`load_evaluator`].
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = supportedEvaluatorFormats, unchecked_return_type = "string[]")]
    pub fn supported_evaluator_formats(&self) -> Array {
        let formats = Array::new();
        formats.push(&JsValue::from_str("SEKIRW01"));
        formats.push(&JsValue::from_str("HalfKP 256x2-32-32"));
        formats
    }

    /// Evaluators are immutable for the life of one WebAssembly instance.
    #[wasm_bindgen(getter, js_name = evaluatorReloadSupported)]
    pub fn evaluator_reload_supported(&self) -> bool {
        false
    }

    /// Values accepted by [`computer_move_with_evaluator`].
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = searchEvaluatorChoices, unchecked_return_type = "string[]")]
    pub fn search_evaluator_choices(&self) -> Array {
        let choices = Array::new();
        choices.push(&JsValue::from_str("active"));
        choices.push(&JsValue::from_str("material"));
        choices
    }
}

/// Complete mate-in-one analysis for a browser-supplied SFEN position.
#[wasm_bindgen]
pub struct MateInOneAnalysis {
    result: MateInOneResult,
}

/// Complete shortest-mate analysis for a browser-supplied SFEN position.
#[wasm_bindgen]
pub struct MateAnalysis {
    result: MateResult,
}

#[wasm_bindgen]
impl MateAnalysis {
    /// Whether the initial position satisfies the mate-problem contract.
    #[wasm_bindgen(getter, js_name = validPosition)]
    pub fn valid_position(&self) -> bool {
        self.result.valid_position
    }

    /// King-presence policy used to validate the initial position.
    #[wasm_bindgen(getter, js_name = positionPolicy)]
    pub fn position_policy(&self) -> String {
        self.result.position_policy.to_owned()
    }

    /// Rule used to count the returned proof distance.
    #[wasm_bindgen(getter, js_name = distanceRule)]
    pub fn distance_rule(&self) -> String {
        self.result.distance_rule.to_owned()
    }

    /// `mate`, `no_mate`, or `unknown`.
    #[wasm_bindgen(getter)]
    pub fn outcome(&self) -> String {
        self.result.outcome.to_owned()
    }

    /// Shortest proven mate length in plies, when `outcome` is `mate`.
    #[wasm_bindgen(getter, js_name = shortestMatePly)]
    pub fn shortest_mate_ply(&self) -> Option<u32> {
        self.result.shortest_mate_ply
    }

    /// Explicit alias for the all-legal-reply proof distance.
    #[wasm_bindgen(getter, js_name = shortestProofPly)]
    pub fn shortest_proof_ply(&self) -> Option<u32> {
        self.result.shortest_mate_ply
    }

    /// Every first move that forces mate at the shortest proven length.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, unchecked_return_type = "string[]")]
    pub fn solutions(&self) -> Array {
        let array = Array::new();
        for solution in &self.result.solutions {
            array.push(&JsValue::from_str(solution));
        }
        array
    }

    /// Whether the completed shortest-depth search found exactly one first move.
    #[wasm_bindgen(getter, js_name = uniqueSolution)]
    pub fn unique_solution(&self) -> bool {
        self.result.unique_solution
    }

    /// Positions visited across all completed and partial depth passes.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Whether the node budget stopped the complete search.
    #[wasm_bindgen(getter)]
    pub fn aborted(&self) -> bool {
        self.result.aborted
    }

    /// Stable invalid-position or abort reason code.
    #[wasm_bindgen(getter)]
    pub fn reason(&self) -> Option<String> {
        self.result.reason.map(str::to_owned)
    }
}

#[wasm_bindgen]
impl MateInOneAnalysis {
    /// Whether the initial position satisfies the mate-problem contract.
    #[wasm_bindgen(getter, js_name = validPosition)]
    pub fn valid_position(&self) -> bool {
        self.result.valid_position
    }

    /// King-presence policy used to validate the initial position.
    #[wasm_bindgen(getter, js_name = positionPolicy)]
    pub fn position_policy(&self) -> String {
        self.result.position_policy.to_owned()
    }

    /// Whether the defending king was already in check in the initial position.
    #[wasm_bindgen(getter, js_name = defenderAlreadyInCheck)]
    pub fn defender_already_in_check(&self) -> bool {
        self.result.defender_already_in_check
    }

    /// Stable reason code when `validPosition` is false.
    #[wasm_bindgen(getter, js_name = invalidReason)]
    pub fn invalid_reason(&self) -> Option<String> {
        self.result.invalid_reason.map(str::to_owned)
    }

    /// Every legal mate-in-one move, sorted in USI notation.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, unchecked_return_type = "string[]")]
    pub fn solutions(&self) -> Array {
        let array = Array::new();
        for solution in &self.result.solutions {
            array.push(&JsValue::from_str(solution));
        }
        array
    }

    /// Whether exactly one solution exists.
    #[wasm_bindgen(getter, js_name = uniqueSolution)]
    pub fn unique_solution(&self) -> bool {
        self.result.solutions.len() == 1
    }
}

/// Return the fixed browser-search worker contract for this package build.
#[wasm_bindgen(js_name = searchCapabilities)]
pub fn search_capabilities() -> SearchCapabilities {
    SearchCapabilities
}

/// Immutable package identity, available immediately after WebAssembly initialization.
#[wasm_bindgen]
pub struct PackageInfo;

#[wasm_bindgen]
impl PackageInfo {
    /// Position-analysis contract schema version.
    #[wasm_bindgen(getter, js_name = apiVersion)]
    pub fn api_version(&self) -> u32 {
        API_VERSION
    }

    /// Cargo package version; this does not identify distributed bytes.
    #[wasm_bindgen(getter, js_name = engineVersion)]
    pub fn engine_version(&self) -> String {
        env!("CARGO_PKG_VERSION").to_owned()
    }

    /// Manifest's frozen source baseline for releases; the build commit for candidates.
    #[wasm_bindgen(getter, js_name = sourceCommit)]
    pub fn source_commit(&self) -> Option<String> {
        source_commit().map(str::to_owned)
    }

    /// Git commit actually checked out when the package was built, if verified.
    #[wasm_bindgen(getter, js_name = buildCommit)]
    pub fn build_commit(&self) -> Option<String> {
        build_commit().map(str::to_owned)
    }

    /// Explicit unknown state for a build without a verified source commit.
    #[wasm_bindgen(getter, js_name = sourceCommitStatus, unchecked_return_type = "'known' | 'unknown'")]
    pub fn source_commit_status(&self) -> String {
        if source_commit().is_some() {
            "known"
        } else {
            "unknown"
        }
        .to_owned()
    }

    /// Release tag, committed candidate, or unverified local build.
    #[wasm_bindgen(getter, unchecked_return_type = "'release' | 'candidate' | 'local'")]
    pub fn provenance(&self) -> String {
        build_provenance().to_owned()
    }

    /// Evaluator active immediately after initialization.
    #[wasm_bindgen(getter, js_name = initialEvaluatorId, unchecked_return_type = "'material'")]
    pub fn initial_evaluator_id(&self) -> String {
        "material".to_owned()
    }

    /// Version of the built-in material evaluator.
    #[wasm_bindgen(getter, js_name = initialEvaluatorVersion, unchecked_return_type = "'material-v1'")]
    pub fn initial_evaluator_version(&self) -> String {
        "material-v1".to_owned()
    }

    /// Built-in material evaluation has no weight image or hash.
    #[wasm_bindgen(getter, js_name = initialEvaluatorWeightSha256)]
    pub fn initial_evaluator_weight_sha256(&self) -> Option<String> {
        None
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_evaluator_choice_is_strict() {
        assert_eq!(
            SearchEvaluator::parse("active").unwrap(),
            SearchEvaluator::Active
        );
        assert_eq!(
            SearchEvaluator::parse("material").unwrap(),
            SearchEvaluator::Material
        );
        for bad in ["", "nnue", "Material", "material "] {
            assert_eq!(
                SearchEvaluator::parse(bad).unwrap_err().code,
                "invalid_evaluator_choice"
            );
        }
        // Without a loaded network both choices run the same material search.
        let active =
            computer_move_with_evaluator_impl(STARTPOS_SFEN, 2, 10_000, SearchEvaluator::Active)
                .unwrap();
        let material =
            computer_move_with_evaluator_impl(STARTPOS_SFEN, 2, 10_000, SearchEvaluator::Material)
                .unwrap();
        assert_eq!(active, material);
        assert_eq!(material.evaluator, EvaluatorMetadata::material());
    }

    const ASYMMETRIC_BLACK: &str = "4k4/9/9/9/9/9/9/9/4K4 b P 1";
    const ASYMMETRIC_WHITE: &str = "4k4/9/9/9/9/9/9/9/4K4 w P 1";

    #[test]
    fn release_contract_accepts_only_lowercase_full_commit_ids() {
        let valid = "0123456789abcdef0123456789abcdef01234567";
        assert!(valid_commit(valid));
        assert!(!valid_commit(&valid[..39]));
        assert!(!valid_commit(&format!("{valid}0")));
        assert!(!valid_commit(&valid.replace('a', "A")));
        assert!(!valid_commit(&valid.replace('a', "g")));
    }

    #[test]
    fn release_contract_multi_pv_rejects_missing_or_checked_nonmoving_king() {
        for sfen in ["9/9/9/9/9/9/9/9/4K4 b - 1", ALREADY_CHECKED_MATE_SFEN] {
            let error = analyze_position_multi_pv_impl(sfen, 1, 1000, 2).unwrap_err();
            assert_eq!(error.code, "invalid_position");
            assert!(error.message.contains("non-moving king"));
        }
    }

    #[test]
    fn release_contract_single_king_mate_in_one_exposes_policy() {
        let strict = analyze_mate_in_one(SINGLE_KING_SEVEN_SFEN).unwrap();
        assert!(!strict.valid_position());
        assert_eq!(
            strict.invalid_reason().as_deref(),
            Some("missing_attacker_king")
        );

        let single = analyze_single_king_mate_in_one(SINGLE_KING_SEVEN_SFEN).unwrap();
        assert!(single.valid_position());
        assert_eq!(single.position_policy(), "attacker_king_optional");
        assert_eq!(single.invalid_reason(), None);
        assert!(!single.defender_already_in_check());

        let ordinary = analyze_single_king_mate_in_one(VALID_MATE_SFEN).unwrap();
        let ordinary_strict = analyze_mate_in_one(VALID_MATE_SFEN).unwrap();
        assert!(ordinary.valid_position());
        assert_eq!(ordinary.position_policy(), "attacker_king_optional");
        assert!(!ordinary.result.solutions.is_empty());
        assert_eq!(ordinary.result.solutions, ordinary_strict.result.solutions);
    }

    #[test]
    fn package_provenance_is_available_without_board_or_evaluator() {
        let info = package_info();
        assert_eq!(info.api_version(), 4);
        assert_eq!(info.engine_version(), env!("CARGO_PKG_VERSION"));
        assert_eq!(info.initial_evaluator_id(), "material");
        assert_eq!(info.initial_evaluator_version(), "material-v1");
        assert_eq!(info.initial_evaluator_weight_sha256(), None);
        match info.source_commit_status().as_str() {
            "known" => {
                assert!(valid_commit(info.source_commit().as_deref().unwrap()));
                assert!(valid_commit(info.build_commit().as_deref().unwrap()));
                assert!(matches!(
                    info.provenance().as_str(),
                    "release" | "candidate"
                ));
            }
            "unknown" => {
                assert_eq!(info.source_commit(), None);
                assert_eq!(info.build_commit(), None);
                assert_eq!(info.provenance(), "local");
            }
            other => panic!("invalid source commit status: {other}"),
        }
    }

    fn assert_legal_line(mut sfen: String, line: &[String]) {
        for mv in line {
            assert!(
                legal_move_strings(&sfen).unwrap().contains(mv),
                "illegal PV move {mv} from {sfen}"
            );
            sfen = apply_move_impl(&sfen, mv).unwrap();
        }
    }

    #[test]
    fn evaluator_byte_validation_rejects_oversized_and_malformed_images() {
        let oversized = vec![0; MAX_EVALUATOR_BYTES + 1];
        let error = load_evaluator_bytes_impl(&oversized).unwrap_err();
        assert_eq!(error.code, "evaluator_too_large");
        assert!(error.message.contains("at most"));

        let error = load_evaluator_bytes_impl(b"not an evaluator").unwrap_err();
        assert_eq!(error.code, "invalid_evaluator");
        assert!(!error.message.is_empty());
        assert!(EVALUATOR_METADATA.get().is_none());
    }

    #[test]
    fn analysis_rejects_oversized_inventory_before_board_parsing() {
        for hand in [
            "255r255b255g255s255n255l255p",
            "2R2R",
            "2Rr",
            "19P",
            "99999999999999999999999999999999999P",
        ] {
            let sfen = format!("4k4/9/9/9/9/9/9/9/4K4 b {hand} 1");
            assert_eq!(
                analyze_position_impl(&sfen, 1, 1000).unwrap_err().code,
                "invalid_position"
            );
        }
        for sfen in [
            "4k4/9/9/9/4R4/9/9/9/4K4 b 2R 1",
            "4k4/9/9/9/2+R+R+R4/9/9/9/4K4 b - 1",
        ] {
            assert_eq!(
                analyze_position_impl(sfen, 1, 1000).unwrap_err().code,
                "invalid_position"
            );
        }
        let legal =
            analyze_position_impl("4k4/9/9/9/9/9/9/9/4K4 b 18P4L4N4S4G2B2R 1", 1, 1).unwrap();
        assert_eq!(legal.kind, "unknown");
        assert_eq!(legal.score_cp, None);
    }

    #[test]
    fn position_analysis_matches_core_score_and_side_to_move() {
        for (sfen, side, sign) in [(ASYMMETRIC_BLACK, "b", 1), (ASYMMETRIC_WHITE, "w", -1)] {
            let result = analyze_position_impl(sfen, 1, 10_000).unwrap();
            let core = computer_move_impl(sfen, 1, 10_000).unwrap();
            assert_eq!(result.kind, "cp");
            assert_eq!(result.side_to_move, side);
            assert_eq!(result.score_cp, Some(core.score));
            assert_eq!(result.score_cp.unwrap().signum(), sign);
            assert_eq!(result.depth, core.depth);
            assert_eq!(result.bound, "exact");
            assert!(!result.aborted);
            assert!(result.mate_plies.is_none());
            assert_eq!(
                result.principal_variation.first(),
                result.best_move.as_ref()
            );
            assert_legal_line(sfen.to_owned(), &result.principal_variation);
        }
    }

    #[test]
    fn completed_analysis_exposes_only_a_legal_primary_pv() {
        let result = analyze_position_impl(STARTPOS_SFEN, 3, MAX_SEARCH_NODES).unwrap();
        assert!(!result.principal_variation.is_empty());
        assert!(result.principal_variation.len() <= result.depth as usize);
        assert_eq!(
            result.principal_variation.first(),
            result.best_move.as_ref()
        );
        assert_legal_line(STARTPOS_SFEN.to_owned(), &result.principal_variation);

        // The same replay path accepts the two USI forms that are easiest for
        // browser clients to mishandle: drops and promotions.
        assert_legal_line(
            "4k4/9/9/9/9/9/9/9/4K4 b P 1".to_owned(),
            &["P*5e".to_owned()],
        );
        assert_legal_line(VALID_MATE_SFEN.to_owned(), &["5e5c+".to_owned()]);
    }

    #[test]
    fn multi_pv_returns_unique_ranked_legal_lines_under_one_budget() {
        let result = analyze_position_multi_pv_impl(STARTPOS_SFEN, 2, MAX_SEARCH_NODES, 3).unwrap();
        assert_eq!(result.depth, 2);
        assert_eq!(result.candidates.len(), 3);
        assert!(result.completed_nodes <= result.nodes);
        let mut roots = std::collections::HashSet::new();
        for (index, candidate) in result.candidates.iter().enumerate() {
            assert_eq!(candidate.rank, index as u32 + 1);
            assert_eq!(candidate.side_to_move, "b");
            assert_eq!(candidate.depth, result.depth);
            assert_eq!(candidate.nodes, result.completed_nodes);
            assert_eq!(
                candidate.principal_variation.first(),
                Some(&candidate.root_move)
            );
            assert!(roots.insert(candidate.root_move.clone()));
            assert_legal_line(STARTPOS_SFEN.to_owned(), &candidate.principal_variation);
        }
    }

    #[test]
    fn one_line_multi_pv_matches_position_analysis_primary() {
        let single = analyze_position_impl(ASYMMETRIC_BLACK, 2, MAX_SEARCH_NODES).unwrap();
        let multi =
            analyze_position_multi_pv_impl(ASYMMETRIC_BLACK, 2, MAX_SEARCH_NODES, 1).unwrap();
        assert_eq!(multi.candidates.len(), 1);
        let primary = &multi.candidates[0];
        assert_eq!(primary.root_move, single.best_move.unwrap());
        assert_eq!(primary.kind, single.kind);
        assert_eq!(primary.score_cp, single.score_cp);
        assert_eq!(primary.mate_plies, single.mate_plies);
        assert_eq!(primary.winner, single.winner);
        assert_eq!(primary.depth, single.depth);
        assert_eq!(primary.bound, single.bound);
        assert_eq!(primary.principal_variation, single.principal_variation);
    }

    #[test]
    fn multi_pv_never_fabricates_partial_or_terminal_candidates() {
        let cutoff = analyze_position_multi_pv_impl(STARTPOS_SFEN, 8, 1, 4).unwrap();
        assert!(cutoff.aborted && cutoff.used_fallback);
        assert_eq!(cutoff.abort_reason, Some("node_limit"));
        assert_eq!(cutoff.depth, 0);
        assert!(cutoff.candidates.is_empty());

        let terminal = apply_move_impl(VALID_MATE_SFEN, "5e5c+").unwrap();
        let terminal = analyze_position_multi_pv_impl(&terminal, 1, 1000, 4).unwrap();
        assert_eq!(terminal.terminal_reason, Some("checkmate"));
        assert!(terminal.candidates.is_empty());
        assert!(!terminal.aborted && !terminal.used_fallback);

        assert_eq!(
            analyze_position_multi_pv_impl(STARTPOS_SFEN, 1, 1000, 0)
                .unwrap_err()
                .code,
            "invalid_candidate_lines"
        );
        assert_eq!(
            analyze_position_multi_pv_impl(STARTPOS_SFEN, 1, 1000, 5)
                .unwrap_err()
                .code,
            "invalid_candidate_lines"
        );
    }

    #[test]
    fn initial_cutoff_has_no_score_and_marks_fallback() {
        let result = analyze_position_impl(STARTPOS_SFEN, 8, 1).unwrap();
        assert_eq!(result.kind, "unknown");
        assert_eq!(result.score_cp, None);
        assert_eq!(result.mate_plies, None);
        assert_eq!(result.depth, 0);
        assert_eq!(result.bound, "unknown");
        assert!(result.aborted && result.used_fallback);
        assert_eq!(result.abort_reason, Some("node_limit"));
        assert!(
            legal_move_strings(STARTPOS_SFEN)
                .unwrap()
                .contains(&result.best_move.unwrap())
        );
        assert!(result.principal_variation.is_empty());
    }

    #[test]
    fn later_cutoff_retains_the_exact_completed_iteration() {
        let first = analyze_position_impl(STARTPOS_SFEN, 1, MAX_SEARCH_NODES).unwrap();
        let later = analyze_position_impl(STARTPOS_SFEN, 8, first.nodes + 1).unwrap();
        assert!(later.aborted);
        assert!(!later.used_fallback);
        assert_eq!(later.abort_reason, Some("node_limit"));
        assert_eq!(later.kind, first.kind);
        assert_eq!(later.score_cp, first.score_cp);
        assert_eq!(later.depth, first.depth);
        assert_eq!(later.bound, first.bound);
        assert_eq!(later.best_move, first.best_move);
        assert_eq!(later.principal_variation, first.principal_variation);
        assert_eq!(later.depth, 1);
    }

    #[test]
    fn mate_score_classification_handles_both_signs_without_cp() {
        for (side, sign, winner) in [
            (Color::Black, 1, "b"),
            (Color::Black, -1, "w"),
            (Color::White, 1, "w"),
            (Color::White, -1, "b"),
        ] {
            let mut result = analyze_position_impl(STARTPOS_SFEN, 8, 1).unwrap();
            classify_score(&mut result, sign * (MATE_SCORE - 5), side);
            assert_eq!(result.kind, "mate");
            assert_eq!(result.score_cp, None);
            assert_eq!(result.mate_plies, Some(5));
            assert_eq!(result.winner, Some(winner));
        }
        let mate = analyze_position_impl(VALID_MATE_SFEN, 3, MAX_SEARCH_NODES).unwrap();
        assert_eq!(mate.kind, "mate");
        assert_eq!(mate.mate_plies, Some(1));
        assert_eq!(mate.winner, Some("b"));
        assert!(mate.score_cp.is_none());
        let forcing = analyze_mate_impl(SHORTEST_THREE_SFEN, 3, MAX_MATE_NODES).unwrap();
        let defending = apply_move_impl(SHORTEST_THREE_SFEN, &forcing.solutions[0]).unwrap();
        let loss = analyze_position_impl(&defending, 3, MAX_SEARCH_NODES).unwrap();
        assert_eq!(loss.kind, "mate");
        assert_eq!(loss.side_to_move, "w");
        assert_eq!(loss.winner, Some("b"));
        assert_eq!(loss.mate_plies, Some(2));
        assert!(loss.score_cp.is_none());
    }

    #[test]
    fn terminal_and_invalid_positions_are_not_cp() {
        let terminal = apply_move_impl(VALID_MATE_SFEN, "5e5c+").unwrap();
        let result = analyze_position_impl(&terminal, 1, 1000).unwrap();
        assert_eq!(result.kind, "terminal");
        assert_eq!(result.terminal_reason, Some("checkmate"));
        assert_eq!(result.winner, Some("b"));
        assert!(result.in_check);
        assert_eq!(result.bound, "exact");
        assert!(result.score_cp.is_none() && result.mate_plies.is_none());
        assert!(!result.aborted && !result.used_fallback);
        assert_eq!(result.nodes, 0);
        assert!(result.principal_variation.is_empty());
        let no_moves = analyze_position_impl("3PKP3/3PPP3/9/9/9/9/9/9/4k4 b - 1", 1, 1000).unwrap();
        assert_eq!(no_moves.kind, "terminal");
        assert_eq!(no_moves.terminal_reason, Some("no_moves"));
        assert!(!no_moves.in_check);
        assert_eq!(no_moves.winner, Some("w"));
        assert_eq!(
            analyze_position_impl("not sfen", 1, 1000).unwrap_err().code,
            "invalid_sfen"
        );
        assert_eq!(
            analyze_position_impl("9/9/9/9/9/9/9/9/9 b - 1", 1, 1000)
                .unwrap_err()
                .code,
            "invalid_position"
        );
        assert_eq!(
            analyze_position_impl(ALREADY_CHECKED_MATE_SFEN, 1, 1000)
                .unwrap_err()
                .code,
            "invalid_position"
        );
        assert_eq!(
            analyze_position_impl(STARTPOS_SFEN, 0, 1).unwrap_err().code,
            "invalid_search_limit"
        );
    }

    #[test]
    fn start_position_has_thirty_legal_moves() {
        let moves = legal_move_strings(STARTPOS_SFEN).unwrap();
        assert_eq!(moves.len(), 30);
        assert!(moves.contains(&"7g7f".to_owned()));
    }

    #[test]
    fn apply_move_round_trips_through_sfen_and_usi() {
        let next = apply_move_impl(STARTPOS_SFEN, "7g7f").unwrap();
        let reparsed = parse_board(&next).unwrap();
        assert_eq!(board_to_sfen(&reparsed), next);
        assert!(
            legal_move_strings(&next)
                .unwrap()
                .contains(&"3c3d".to_owned())
        );
    }

    #[test]
    fn malformed_inputs_are_structured_errors() {
        let sfen_error = legal_move_strings("not sfen").unwrap_err();
        assert_eq!(sfen_error.code, "invalid_sfen");

        let move_error = apply_move_impl(STARTPOS_SFEN, "7g7z").unwrap_err();
        assert_eq!(move_error.code, "invalid_move");

        let oversized_sfen = "x".repeat(MAX_SFEN_BYTES + 1);
        assert_eq!(
            parse_board(&oversized_sfen).err().unwrap().code,
            "input_too_large"
        );
        assert_eq!(
            validate_analysis_inventory(&oversized_sfen)
                .unwrap_err()
                .code,
            "input_too_large"
        );
        assert_eq!(
            apply_move_impl(STARTPOS_SFEN, &"7".repeat(MAX_MOVE_BYTES + 1))
                .unwrap_err()
                .code,
            "input_too_large"
        );
    }

    #[test]
    fn search_limits_are_enforced() {
        assert_eq!(
            computer_move_impl(STARTPOS_SFEN, 0, 1_000)
                .unwrap_err()
                .code,
            "invalid_search_limit"
        );
        assert_eq!(
            computer_move_impl(STARTPOS_SFEN, 1, MAX_SEARCH_NODES + 1)
                .unwrap_err()
                .code,
            "invalid_search_limit"
        );
    }

    #[test]
    fn bounded_search_returns_a_legal_move() {
        let result = computer_move_impl(STARTPOS_SFEN, 1, 10_000).unwrap();
        assert!(
            legal_move_strings(STARTPOS_SFEN)
                .unwrap()
                .contains(&result.best_move)
        );
        assert!(result.nodes <= 10_000);

        let node_limited = computer_move_impl(STARTPOS_SFEN, MAX_SEARCH_DEPTH, 1).unwrap();
        assert!(
            legal_move_strings(STARTPOS_SFEN)
                .unwrap()
                .contains(&node_limited.best_move)
        );

        let terminal = apply_move_impl(VALID_MATE_SFEN, "5e5c+").unwrap();
        let error = computer_move_impl(&terminal, 1, 1_000).unwrap_err();
        assert_eq!(error.code, "terminal_position");
    }

    #[test]
    fn browser_worker_contract_is_single_threaded_and_shared_memory_free() {
        let capabilities = search_capabilities();
        assert_eq!(capabilities.max_workers(), 1);
        assert_eq!(capabilities.effective_workers(), 1);
        assert!(!capabilities.worker_threads_supported());
        assert!(!capabilities.shared_array_buffer_required());
        assert_eq!(capabilities.max_candidate_lines(), 4);
        assert!(capabilities.multi_pv_supported());
        assert_eq!(
            capabilities.max_evaluator_bytes(),
            MAX_EVALUATOR_BYTES as u32
        );
        assert!(!capabilities.evaluator_reload_supported());

        let result = computer_move(STARTPOS_SFEN, 1, 10_000).unwrap();
        let repeated = computer_move(STARTPOS_SFEN, 1, 10_000).unwrap();
        assert_eq!(result.effective_workers(), 1);
        assert_eq!(result.best_move(), repeated.best_move());
        assert_eq!(result.score(), repeated.score());
        assert_eq!(result.depth(), repeated.depth());
        assert_eq!(result.nodes(), repeated.nodes());
    }

    #[test]
    fn exported_analysis_getters_match_the_native_results() {
        assert_eq!(start_sfen(), STARTPOS_SFEN);

        let analysis = analyze_position(ASYMMETRIC_BLACK, 1, 10_000).unwrap();
        assert_eq!(analysis.kind(), "cp");
        assert!(analysis.score_cp().is_some());
        assert_eq!(analysis.mate_plies(), None);
        assert_eq!(analysis.winner(), None);
        assert_eq!(analysis.side_to_move(), "b");
        assert_eq!(analysis.score_perspective(), "sideToMove");
        assert_eq!(analysis.score_unit(), "cp");
        assert_eq!(analysis.depth(), 1);
        assert!(analysis.nodes() > 0);
        assert_eq!(analysis.bound(), "exact");
        assert!(!analysis.aborted());
        assert_eq!(analysis.abort_reason(), None);
        assert!(!analysis.used_fallback());
        assert!(analysis.best_move().is_some());
        assert_eq!(analysis.pv_source(), "completed_iteration");
        assert_eq!(analysis.candidate_line_count(), 1);
        assert_eq!(analysis.terminal_reason(), None);
        assert!(!analysis.in_check());
        assert_eq!(analysis.evaluator_id(), "material");
        assert_eq!(analysis.evaluator_version(), "material-v1");
        assert_eq!(analysis.evaluator_weight_sha256(), None);
        assert_eq!(analysis.engine_version(), env!("CARGO_PKG_VERSION"));
        assert_eq!(analysis.api_version(), 4);

        let multi = analyze_position_multi_pv(ASYMMETRIC_BLACK, 2, 10_000, 2).unwrap();
        assert_eq!(multi.side_to_move(), "b");
        assert_eq!(multi.score_perspective(), "sideToMove");
        assert_eq!(multi.depth(), 2);
        assert!(multi.nodes() >= multi.completed_nodes());
        assert!(!multi.aborted());
        assert_eq!(multi.abort_reason(), None);
        assert!(!multi.used_fallback());
        assert_eq!(multi.terminal_reason(), None);
        assert!(!multi.in_check());
        assert_eq!(multi.candidate_count(), 2);
        assert_eq!(multi.evaluator_id(), "material");
        assert_eq!(multi.evaluator_version(), "material-v1");
        assert_eq!(multi.evaluator_weight_sha256(), None);
        assert_eq!(multi.engine_version(), env!("CARGO_PKG_VERSION"));
        assert_eq!(multi.api_version(), 4);
        assert!(multi.candidate(2).is_none());
        let candidate = multi.candidate(0).unwrap();
        assert_eq!(candidate.rank(), 1);
        assert!(!candidate.root_move().is_empty());
        assert!(matches!(candidate.kind().as_str(), "cp" | "mate"));
        assert!(candidate.score_cp().is_some() || candidate.mate_plies().is_some());
        assert_eq!(candidate.winner(), None);
        assert_eq!(candidate.side_to_move(), "b");
        assert_eq!(candidate.score_perspective(), "sideToMove");
        assert_eq!(candidate.score_unit(), "cp");
        assert_eq!(candidate.depth(), multi.depth());
        assert_eq!(candidate.nodes(), multi.completed_nodes());
        assert!(matches!(
            candidate.bound().as_str(),
            "exact" | "lower" | "upper"
        ));
        assert_eq!(candidate.cutoff_state(), "completed_iteration");
        assert!(matches!(
            candidate.pv_source().as_str(),
            "root_only" | "completed_iteration"
        ));

        let unknown = analyze_position(STARTPOS_SFEN, 8, 1).unwrap();
        assert_eq!(unknown.pv_source(), "none");

        let bounded = computer_move(STARTPOS_SFEN, 8, 1).unwrap();
        let bounded_native = computer_move_impl(STARTPOS_SFEN, 8, 1).unwrap();
        assert_eq!(bounded.used_fallback(), bounded_native.used_fallback);
        assert_eq!(bounded.best_move(), bounded_native.best_move);
        assert_eq!(bounded.score(), bounded_native.score);
        assert_eq!(bounded.depth(), bounded_native.depth);
        assert_eq!(bounded.nodes(), bounded_native.nodes);
        assert_eq!(bounded.evaluator_id(), "material");
        assert_eq!(bounded.evaluator_version(), "material-v1");
        assert_eq!(bounded.evaluator_weight_sha256(), None);

        let mate_in_one = analyze_mate_in_one(VALID_MATE_SFEN).unwrap();
        let mate_in_one_native = analyze_mate_in_one_impl(VALID_MATE_SFEN).unwrap();
        assert!(mate_in_one.valid_position());
        assert!(!mate_in_one.defender_already_in_check());
        assert_eq!(mate_in_one.invalid_reason(), None);
        assert_eq!(
            mate_in_one.unique_solution(),
            mate_in_one_native.solutions.len() == 1
        );

        let invalid = analyze_mate_in_one(ALREADY_CHECKED_MATE_SFEN).unwrap();
        assert!(!invalid.valid_position());
        assert!(invalid.defender_already_in_check());
        assert_eq!(
            invalid.invalid_reason().as_deref(),
            Some("defender_already_in_check")
        );
        assert!(!invalid.unique_solution());

        let mate = analyze_mate(SHORTEST_THREE_SFEN, 3, MAX_MATE_NODES).unwrap();
        let mate_native = analyze_mate_impl(SHORTEST_THREE_SFEN, 3, MAX_MATE_NODES).unwrap();
        assert!(mate.valid_position());
        assert_eq!(mate.outcome(), "mate");
        assert_eq!(mate.shortest_mate_ply(), Some(3));
        assert_eq!(mate.unique_solution(), mate_native.unique_solution);
        assert!(mate.nodes() > 0);
        assert!(!mate.aborted());
        assert_eq!(mate.reason(), None);
    }

    #[test]
    fn mate_in_one_adapter_matches_the_core_analysis() {
        let invalid = analyze_mate_in_one_impl(ALREADY_CHECKED_MATE_SFEN).unwrap();
        assert!(!invalid.valid_position);
        assert!(invalid.defender_already_in_check);
        assert_eq!(invalid.invalid_reason, Some("defender_already_in_check"));
        assert!(invalid.solutions.is_empty());

        let result = analyze_mate_in_one_impl(VALID_MATE_SFEN).unwrap();
        let board = Board::from_sfen(VALID_MATE_SFEN).unwrap();
        let mut expected =
            analyze_core_mate_in_one_with_policy(&board, MatePositionPolicy::RequireBothKings)
                .solutions
                .into_iter()
                .map(move_to_usi)
                .collect::<Vec<_>>();
        expected.sort_unstable();
        assert_eq!(result.solutions, expected);
        assert!(result.solutions.contains(&"5e5c".to_owned()));

        assert_eq!(
            analyze_mate_in_one_impl("not sfen").unwrap_err().code,
            "invalid_sfen"
        );
    }

    #[test]
    fn bounded_mate_adapter_reports_shortest_unique_and_unknown_results() {
        let multiple = analyze_mate_impl(VALID_MATE_SFEN, 5, MAX_MATE_NODES).unwrap();
        assert_eq!(multiple.position_policy, "both_kings_required");
        assert_eq!(multiple.distance_rule, "all_legal_defender_replies");
        assert_eq!(multiple.outcome, "mate");
        assert_eq!(multiple.shortest_mate_ply, Some(1));
        assert!(!multiple.unique_solution);
        assert!(multiple.solutions.contains(&"5e5c".to_owned()));
        assert!(multiple.solutions.contains(&"5e5c+".to_owned()));

        let shorter = analyze_mate_impl(SHORTEST_THREE_SFEN, 5, MAX_MATE_NODES).unwrap();
        assert_eq!(shorter.outcome, "mate");
        assert_eq!(shorter.shortest_mate_ply, Some(3));

        let no_mate = analyze_mate_impl(STARTPOS_SFEN, 5, MAX_MATE_NODES).unwrap();
        assert_eq!(no_mate.outcome, "no_mate");
        assert!(no_mate.shortest_mate_ply.is_none());
        assert!(no_mate.solutions.is_empty());
        assert!(!no_mate.aborted);

        let unique = analyze_mate_impl(UNIQUE_FIVE_SFEN, 5, MAX_MATE_NODES).unwrap();
        assert_eq!(unique.outcome, "mate");
        assert_eq!(unique.shortest_mate_ply, Some(5));
        assert_eq!(unique.solutions, vec!["7h8h"]);
        assert!(unique.unique_solution);

        let cutoff = analyze_mate_impl(UNIQUE_FIVE_SFEN, 5, 1).unwrap();
        assert_eq!(cutoff.outcome, "unknown");
        assert!(cutoff.shortest_mate_ply.is_none());
        assert!(cutoff.solutions.is_empty());
        assert!(!cutoff.unique_solution);
        assert!(cutoff.aborted);
        assert_eq!(cutoff.reason, Some("node_limit"));
    }

    #[test]
    fn single_king_adapter_is_explicit_and_uses_all_legal_reply_distance() {
        let strict = analyze_mate_impl(SINGLE_KING_SEVEN_SFEN, 13, MAX_MATE_NODES).unwrap();
        assert!(!strict.valid_position);
        assert_eq!(strict.reason, Some("missing_attacker_king"));
        assert_eq!(strict.position_policy, "both_kings_required");

        let single = analyze_mate_with_policy_impl(
            SINGLE_KING_SEVEN_SFEN,
            13,
            MAX_MATE_NODES,
            MatePositionPolicy::AllowMissingAttackerKing,
        )
        .unwrap();
        assert!(single.valid_position);
        assert_eq!(single.position_policy, "attacker_king_optional");
        assert_eq!(single.distance_rule, "all_legal_defender_replies");
        assert_eq!(single.outcome, "mate");
        assert_eq!(single.shortest_mate_ply, Some(7));
        assert!(!single.solutions.is_empty());

        let public = analyze_single_king_mate(SINGLE_KING_SEVEN_SFEN, 13, MAX_MATE_NODES).unwrap();
        assert!(public.valid_position());
        assert_eq!(public.position_policy(), "attacker_king_optional");
        assert_eq!(public.distance_rule(), "all_legal_defender_replies");
        assert_eq!(public.shortest_proof_ply(), Some(7));
        assert_eq!(public.shortest_mate_ply(), public.shortest_proof_ply());

        let cutoff = analyze_mate_with_policy_impl(
            SINGLE_KING_SEVEN_SFEN,
            13,
            1,
            MatePositionPolicy::AllowMissingAttackerKing,
        )
        .unwrap();
        assert_eq!(cutoff.outcome, "unknown");
        assert!(cutoff.shortest_mate_ply.is_none());
        assert!(cutoff.aborted);
    }

    #[test]
    fn wasm_distance_rule_does_not_label_futile_interpositions_as_seven_ply() {
        let bounded = analyze_mate_impl(FUTILE_INTERPOSITION_NINE_SFEN, 7, MAX_MATE_NODES).unwrap();
        assert_eq!(bounded.outcome, "no_mate");
        assert!(bounded.shortest_mate_ply.is_none());
        assert!(!bounded.aborted);

        let proof = analyze_mate_impl(FUTILE_INTERPOSITION_NINE_SFEN, 9, MAX_MATE_NODES).unwrap();
        assert_eq!(proof.outcome, "mate");
        assert_eq!(proof.shortest_mate_ply, Some(9));
        assert_eq!(proof.distance_rule, "all_legal_defender_replies");
    }

    #[test]
    fn bounded_mate_limits_are_enforced() {
        assert_eq!(
            analyze_mate_impl(VALID_MATE_SFEN, 0, 1_000)
                .unwrap_err()
                .code,
            "invalid_mate_limit"
        );
        assert_eq!(
            analyze_mate_impl(VALID_MATE_SFEN, 5, MAX_MATE_NODES + 1)
                .unwrap_err()
                .code,
            "invalid_mate_limit"
        );
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
mod browser_tests {
    use super::*;
    use wasm_bindgen_test::*;

    wasm_bindgen_test_configure!(run_in_browser);

    #[wasm_bindgen_test]
    fn position_analysis_contract_in_browser() {
        let oversized = match analyze_position(
            "4k4/9/9/9/9/9/9/9/4K4 b 255r255b255g255s255n255l255p 1",
            1,
            1000,
        ) {
            Ok(_) => panic!("oversized hand must fail without trapping"),
            Err(error) => error,
        };
        assert_eq!(
            Reflect::get(&oversized, &JsValue::from_str("code"))
                .unwrap()
                .as_string()
                .as_deref(),
            Some("invalid_position")
        );
        for (side, sign) in [("b", 1), ("w", -1)] {
            let sfen = format!("4k4/9/9/9/9/9/9/9/4K4 {side} P 1");
            let result = analyze_position(&sfen, 1, 10_000).unwrap();
            let core = computer_move_impl(&sfen, 1, 10_000).unwrap();
            assert_eq!(result.kind(), "cp");
            assert_eq!(result.score_cp(), Some(core.score));
            assert_eq!(result.score_cp().unwrap().signum(), sign);
            assert_eq!(result.side_to_move(), side);
            assert_eq!(result.score_perspective(), "sideToMove");
            assert_eq!(result.score_unit(), "cp");
            assert_eq!(result.evaluator_id(), "material");
            assert_eq!(result.evaluator_version(), "material-v1");
            assert_eq!(result.evaluator_weight_sha256(), None);
            assert_eq!(result.engine_version(), env!("CARGO_PKG_VERSION"));
            assert_eq!(result.api_version(), 4);
            assert_eq!(result.bound(), "exact");
            assert_eq!(result.pv_source(), "completed_iteration");
            assert_eq!(result.candidate_line_count(), 1);
            assert_eq!(result.principal_variation().length(), 1);
        }
        let initial = analyze_position(STARTPOS_SFEN, 8, 1).unwrap();
        assert_eq!(initial.kind(), "unknown");
        assert_eq!(initial.score_cp(), None);
        assert_eq!(initial.mate_plies(), None);
        assert_eq!(initial.bound(), "unknown");
        assert!(initial.aborted() && initial.used_fallback());
        assert_eq!(initial.abort_reason().as_deref(), Some("node_limit"));
        assert_eq!(initial.pv_source(), "none");
        assert_eq!(initial.candidate_line_count(), 0);
        assert_eq!(initial.principal_variation().length(), 0);
        let completed = analyze_position(STARTPOS_SFEN, 1, MAX_SEARCH_NODES).unwrap();
        let partial = analyze_position(STARTPOS_SFEN, 8, completed.nodes() + 1).unwrap();
        assert!(partial.aborted());
        assert!(!partial.used_fallback());
        assert_eq!(partial.score_cp(), completed.score_cp());
        assert_eq!(partial.depth(), completed.depth());
        assert_eq!(partial.bound(), completed.bound());
        assert_eq!(partial.best_move(), completed.best_move());
        let partial_pv = partial.principal_variation();
        let completed_pv = completed.principal_variation();
        assert_eq!(partial_pv.length(), completed_pv.length());
        for index in 0..partial_pv.length() {
            assert_eq!(partial_pv.get(index), completed_pv.get(index));
        }
        let mate = analyze_position(VALID_MATE_SFEN, 3, MAX_SEARCH_NODES).unwrap();
        assert_eq!(mate.kind(), "mate");
        assert_eq!(mate.score_cp(), None);
        assert_eq!(mate.mate_plies(), Some(1));
        assert_eq!(mate.winner().as_deref(), Some("b"));
        let forcing = analyze_mate_impl(SHORTEST_THREE_SFEN, 3, MAX_MATE_NODES).unwrap();
        let defending = apply_move_impl(SHORTEST_THREE_SFEN, &forcing.solutions[0]).unwrap();
        let loss = analyze_position(&defending, 3, MAX_SEARCH_NODES).unwrap();
        assert_eq!(loss.kind(), "mate");
        assert_eq!(loss.side_to_move(), "w");
        assert_eq!(loss.winner().as_deref(), Some("b"));
        assert_eq!(loss.mate_plies(), Some(2));
        assert_eq!(loss.score_cp(), None);
        let terminal = apply_move_impl(VALID_MATE_SFEN, "5e5c+").unwrap();
        let result = analyze_position(&terminal, 1, 1000).unwrap();
        assert_eq!(result.kind(), "terminal");
        assert_eq!(result.terminal_reason().as_deref(), Some("checkmate"));
        assert!(result.in_check());
        assert_eq!(result.score_cp(), None);
        assert_eq!(result.principal_variation().length(), 0);
        let error = match analyze_position("not sfen", 1, 1000) {
            Ok(_) => panic!("malformed SFEN must fail"),
            Err(error) => error,
        };
        assert_eq!(
            Reflect::get(&error, &JsValue::from_str("code"))
                .unwrap()
                .as_string()
                .as_deref(),
            Some("invalid_sfen")
        );
    }

    #[wasm_bindgen_test]
    fn legal_moves_and_sfen_round_trip_in_browser() {
        let moves = legal_moves(&start_sfen()).expect("start position must be valid");
        assert_eq!(moves.length(), 30);
        let next = apply_move(&start_sfen(), "7g7f").expect("7g7f must be legal");
        let replies = legal_moves(&next).expect("resulting position must be valid");
        let reply = computer_move(&next, 1, 10_000).expect("bounded search must succeed");
        assert!(
            replies
                .iter()
                .any(|candidate| candidate.as_string().as_deref() == Some(&reply.best_move()))
        );
        assert!(reply.nodes() <= 10_000);
        assert_eq!(reply.effective_workers(), 1);

        let capabilities = search_capabilities();
        assert_eq!(capabilities.max_workers(), 1);
        assert_eq!(capabilities.effective_workers(), 1);
        assert!(!capabilities.worker_threads_supported());
        assert!(!capabilities.shared_array_buffer_required());
        assert_eq!(capabilities.max_candidate_lines(), 4);
        assert!(capabilities.multi_pv_supported());
        assert_eq!(
            capabilities.max_evaluator_bytes(),
            MAX_EVALUATOR_BYTES as u32
        );
        assert!(!capabilities.evaluator_reload_supported());

        let invalid = analyze_mate_in_one(ALREADY_CHECKED_MATE_SFEN)
            .expect("parseable invalid problem must return an analysis");
        assert!(!invalid.valid_position());
        assert!(invalid.defender_already_in_check());
        assert_eq!(
            invalid.invalid_reason().as_deref(),
            Some("defender_already_in_check")
        );
        assert_eq!(invalid.solutions().length(), 0);

        let mate = analyze_mate_in_one(VALID_MATE_SFEN).expect("mate fixture must be valid");
        assert!(mate.valid_position());
        assert_eq!(mate.position_policy(), "both_kings_required");
        assert!(
            mate.solutions()
                .iter()
                .any(|solution| solution.as_string().as_deref() == Some("5e5c"))
        );

        let shortest = analyze_mate(SHORTEST_THREE_SFEN, 5, MAX_MATE_NODES)
            .expect("bounded mate fixture must be valid");
        assert_eq!(shortest.outcome(), "mate");
        assert_eq!(shortest.shortest_mate_ply(), Some(3));
        assert_eq!(shortest.shortest_proof_ply(), Some(3));
        assert_eq!(shortest.distance_rule(), "all_legal_defender_replies");
        assert_eq!(shortest.position_policy(), "both_kings_required");
        assert!(!shortest.aborted());

        let single = analyze_single_king_mate(SINGLE_KING_SEVEN_SFEN, 13, MAX_MATE_NODES)
            .expect("single-king tsume fixture must be accepted explicitly");
        assert!(single.valid_position());
        assert_eq!(single.position_policy(), "attacker_king_optional");
        assert_eq!(single.distance_rule(), "all_legal_defender_replies");
        assert_eq!(single.shortest_proof_ply(), Some(7));

        let unique = analyze_mate(UNIQUE_FIVE_SFEN, 5, MAX_MATE_NODES)
            .expect("unique mate-in-five fixture must be valid");
        assert_eq!(unique.shortest_mate_ply(), Some(5));
        assert!(unique.unique_solution());
        assert_eq!(unique.solutions().length(), 1);

        let cutoff = analyze_mate(UNIQUE_FIVE_SFEN, 5, 1)
            .expect("resource exhaustion must be represented in the result");
        assert_eq!(cutoff.outcome(), "unknown");
        assert!(cutoff.shortest_mate_ply().is_none());
        assert_eq!(cutoff.solutions().length(), 0);
        assert!(!cutoff.unique_solution());
        assert!(cutoff.aborted());
        assert_eq!(cutoff.reason().as_deref(), Some("node_limit"));

        let error = legal_moves("not sfen").expect_err("malformed SFEN must fail");
        assert_eq!(
            Reflect::get(&error, &JsValue::from_str("code"))
                .expect("error must expose code")
                .as_string()
                .as_deref(),
            Some("invalid_sfen")
        );

        let mate_error = match analyze_mate_in_one("not sfen") {
            Ok(_) => panic!("malformed mate SFEN must fail"),
            Err(error) => error,
        };
        assert_eq!(
            Reflect::get(&mate_error, &JsValue::from_str("code"))
                .expect("error must expose code")
                .as_string()
                .as_deref(),
            Some("invalid_sfen")
        );
    }
}
