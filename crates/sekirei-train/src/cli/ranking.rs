use crate::*;

/// Strict, diagnostic-only input format for pairwise root-ranking training.
/// The corresponding `ranking_audit` binary checks the same reconstruction
/// contract independently; this loader repeats the security/correctness
/// boundary because a trainer must never trust a prior audit report alone.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RankingPairsFile {
    pub(crate) schema: String,
    pub(crate) diagnostic_only: bool,
    pub(crate) strength_claim: String,
    pub(crate) source_contract: RankingSourceContract,
    pub(crate) source_teacher: RankingSourceTeacher,
    #[serde(default = "default_ranking_pair_selection")]
    pub(crate) pair_selection: String,
    pub(crate) pairs: Vec<RankingPairRecord>,
}

pub(crate) fn default_ranking_pair_selection() -> String {
    "all".to_owned()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RankingSourceContract {
    pub(crate) depth: u32,
    pub(crate) threads: u32,
    pub(crate) spec_top_n: u32,
    pub(crate) root_candidate_mode: String,
    pub(crate) root_candidate_limit: u32,
    pub(crate) complete_legal_root_set: bool,
    #[serde(default)]
    pub(crate) candidate_source_sha256: Option<String>,
    pub(crate) per_category_unique_positions: u32,
    pub(crate) normal_score_abs_max_cp: i32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RankingSourceTeacher {
    pub(crate) binary: String,
    pub(crate) binary_sha256: String,
    pub(crate) weights: String,
    pub(crate) weights_sha256: String,
    pub(crate) nnue_output: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RankingPairRecord {
    pub(crate) parent_id: String,
    pub(crate) category: String,
    pub(crate) initial_sfen: String,
    pub(crate) history_before_usi: Vec<String>,
    pub(crate) parent_sfen: String,
    /// Replay provenance is retained by the Python splitter for group-level
    /// isolation.  Training does not interpret it, but strict decoding must
    /// accept the audited artifact rather than forcing provenance to be lost.
    #[serde(default)]
    pub(crate) source: Option<serde_json::Value>,
    pub(crate) higher_move_usi: String,
    pub(crate) lower_move_usi: String,
    /// Centipawn gaps are meaningful only for `centipawn` labels. A mate
    /// result must never be encoded as an invented centipawn value.
    #[serde(default)]
    pub(crate) teacher_score_gap_cp: Option<i32>,
    #[serde(default = "default_ranking_label_kind")]
    pub(crate) label_kind: RankingLabelKind,
    /// Strict ordinal margin for a mate-derived pair; it has no cp unit.
    #[serde(default)]
    pub(crate) teacher_order_margin: Option<u8>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RankingLabelKind {
    Centipawn,
    MateOrdinal,
    TerminalOrdinal,
}

pub(crate) fn default_ranking_label_kind() -> RankingLabelKind {
    RankingLabelKind::Centipawn
}

pub(crate) type LoadedRankingPair = (
    String,
    Board,
    sekirei_core::mv::Move,
    sekirei_core::mv::Move,
    i32,
    RankingLabelKind,
);
pub(crate) type ParentRankingPair = (
    Board,
    sekirei_core::mv::Move,
    sekirei_core::mv::Move,
    i32,
    RankingLabelKind,
);

pub(crate) fn load_ranking_pairs(path: &Path) -> Result<Vec<LoadedRankingPair>, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("cannot read ranking pairs {path:?}: {error}"))?;
    let input: RankingPairsFile = serde_json::from_str(&text)
        .map_err(|error| format!("invalid ranking pairs {path:?}: {error}"))?;
    if input.schema != "sekirei.root-rank-pairs.v1"
        || !input.diagnostic_only
        || input.strength_claim != "not_permitted"
        || input.pairs.is_empty()
    {
        return Err(
            "ranking pairs must use non-empty diagnostic-only sekirei.root-rank-pairs.v1"
                .to_owned(),
        );
    }
    if !matches!(
        input.pair_selection.as_str(),
        "all" | "adjacent" | "top-vs-rest"
    ) {
        return Err("ranking pairs have an unsupported pair selection".to_owned());
    }
    let source = &input.source_contract;
    let source_scope_valid = match source.root_candidate_mode.as_str() {
        "complete_legal_set" => {
            source.complete_legal_root_set && source.candidate_source_sha256.is_none()
        }
        "preregistered_candidate_union" => {
            !source.complete_legal_root_set
                && source
                    .candidate_source_sha256
                    .as_ref()
                    .is_some_and(|digest| {
                        digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
        }
        _ => false,
    };
    if source.depth == 0
        || source.threads != 1
        || source.spec_top_n != 0
        || source.root_candidate_limit == 0
        || source.per_category_unique_positions == 0
        || source.normal_score_abs_max_cp <= 0
        || !source_scope_valid
    {
        return Err("ranking pairs have an unsupported source contract".to_owned());
    }
    let teacher = &input.source_teacher;
    if teacher.binary.is_empty()
        || teacher.weights.is_empty()
        || teacher.binary_sha256.len() != 64
        || teacher.weights_sha256.len() != 64
        || !matches!(
            teacher.nnue_output.as_str(),
            "absolute" | "residual-material"
        )
    {
        return Err("ranking pairs have an incomplete source teacher identity".to_owned());
    }
    input
        .pairs
        .into_iter()
        .enumerate()
        .map(|(index, pair)| {
            let label = format!("ranking pair {index} ({})", pair.parent_id);
            let _source = &pair.source;
            if pair.category.is_empty() || pair.parent_id.is_empty() {
                return Err(format!("{label}: non-strict or incomplete pair"));
            }
            let margin = match pair.label_kind {
                RankingLabelKind::Centipawn => {
                    let Some(gap) = pair.teacher_score_gap_cp else {
                        return Err(format!("{label}: centipawn label lacks a cp gap"));
                    };
                    if gap <= 0
                        || gap
                            > input
                                .source_contract
                                .normal_score_abs_max_cp
                                .saturating_mul(2)
                        || pair.teacher_order_margin.is_some()
                    {
                        return Err(format!("{label}: invalid centipawn label"));
                    }
                    gap
                }
                RankingLabelKind::MateOrdinal | RankingLabelKind::TerminalOrdinal => {
                    if pair.teacher_score_gap_cp.is_some() || pair.teacher_order_margin != Some(1) {
                        return Err(format!("{label}: invalid mate ordinal label"));
                    }
                    1
                }
            };
            let mut board = Board::from_sfen(&pair.initial_sfen)
                .map_err(|error| format!("{label}: invalid initial SFEN: {error}"))?;
            for move_usi in &pair.history_before_usi {
                let mv = move_from_usi(move_usi, &board)
                    .map_err(|error| format!("{label}: invalid history {move_usi:?}: {error}"))?;
                board.do_move(mv);
            }
            if board_to_sfen(&board) != pair.parent_sfen {
                return Err(format!("{label}: history does not reconstruct parent SFEN"));
            }
            let high = move_from_usi(&pair.higher_move_usi, &board)
                .map_err(|error| format!("{label}: invalid preferred move: {error}"))?;
            let low = move_from_usi(&pair.lower_move_usi, &board)
                .map_err(|error| format!("{label}: invalid lower move: {error}"))?;
            if high == low {
                return Err(format!("{label}: moves must be distinct"));
            }
            Ok((pair.parent_id, board, high, low, margin, pair.label_kind))
        })
        .collect()
}

pub(crate) fn listwise_choices(
    pairs: &[ParentRankingPair],
) -> Result<(Board, Vec<(sekirei_core::mv::Move, f32)>), String> {
    let (first_board, _, _, _, _) = pairs
        .first()
        .ok_or_else(|| "listwise parent has no pairs".to_string())?;
    let expected_sfen = board_to_sfen(first_board);
    let mut choices: Vec<(sekirei_core::mv::Move, i32)> = Vec::new();
    let mut insert = |mv, score| -> Result<(), String> {
        if let Some((_, previous)) = choices.iter().find(|(known, _)| *known == mv) {
            if *previous != score {
                return Err("listwise move has inconsistent teacher score".to_string());
            }
        } else {
            choices.push((mv, score));
        }
        Ok(())
    };
    for (board, higher, lower, gap, label_kind) in pairs {
        if *label_kind != RankingLabelKind::Centipawn {
            return Err("listwise parent cannot use mate ordinal labels".to_string());
        }
        if board_to_sfen(board) != expected_sfen {
            return Err("listwise parent group contains different boards".to_string());
        }
        insert(*higher, 0)?;
        insert(*lower, -*gap)?;
    }
    if choices.len() < 2 {
        return Err("listwise parent has fewer than two unique moves".to_string());
    }
    choices.sort_by_key(|(mv, _)| move_to_usi(*mv));
    Ok((
        first_board.clone(),
        choices
            .into_iter()
            .map(|(mv, score)| (mv, score as f32))
            .collect(),
    ))
}
