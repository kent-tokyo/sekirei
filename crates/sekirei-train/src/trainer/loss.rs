use super::*;

/// The sampled position's own game-result signal, on the same ±600
/// centipawn scale as a clamped eval teacher (loss=-600, draw=0, win=+600),
/// from `stm`'s perspective. `None` for `GameResult::Unknown` -- there is no
/// win/draw/loss signal to give for an aborted/timed-out/illegal-move game,
/// and guessing one (e.g. treating it as a draw) would add noise instead of
/// signal (see `csa.rs`'s `GameResult` doc).
/// `scale` (default `1200.0`, giving `±600` -- see `--wdl-target-scale`)
/// is the only place `wdl_target`'s native range lives. Investigated as a
/// lever after `docs/experiments/cp_wdl_target_residual_trace.md` found
/// this fixed-per-game-result value structurally dominates the blended
/// gradient over the fine-grained per-position `eval_teacher`, regardless
/// of `--wdl-lambda`'s weighting.
pub(crate) fn wdl_target_cp(result: GameResult, stm: Color, scale: f32) -> Option<f32> {
    let wdl = match result {
        GameResult::BlackWin => {
            if stm == Color::Black {
                1.0
            } else {
                0.0
            }
        }
        GameResult::WhiteWin => {
            if stm == Color::White {
                1.0
            } else {
                0.0
            }
        }
        GameResult::Draw => 0.5,
        GameResult::Unknown => return None,
    };
    Some((wdl - 0.5) * scale)
}

// ---- Learning-rate schedule ----

#[inline]
pub(crate) fn blend_search_target(search_weight: f32, searched: f32, static_teacher: f32) -> f32 {
    search_weight * searched + (1.0 - search_weight) * static_teacher
}

/// Accept only a completed exact iteration as a bounded training label.
///
/// A node/time budget can end a search before its first iterative-deepening
/// pass completes. Its fallback score is suitable for returning a responsive
/// interactive move, but not for a reproducible supervised target. Failing
/// before cache mutation keeps an incomplete label out of later epochs and
/// separate runs which reuse the on-disk cache.
pub(crate) fn completed_teacher_score(info: SearchInfo, sfen: &str) -> i32 {
    assert!(
        info.depth > 0 && info.completed_bound == SearchBound::Exact,
        "teacher label search did not complete an exact iteration for {sfen}: depth={} completed_bound={} nodes={} abort_reason={}",
        info.depth,
        info.completed_bound.as_str(),
        info.nodes,
        info.abort_reason,
    );
    info.score
}

/// Convert a child evaluation (whose positive direction is the child side to
/// move) into its parent's side-to-move direction after a legal move.
#[inline]
pub(crate) fn parent_score_from_child(child_score: f32) -> f32 {
    -child_score
}

/// Convert the trainable NNUE output into the same child score used by
/// inference before orienting it to the parent. In residual mode material is
/// constant with respect to network parameters, but differs between child
/// moves and therefore belongs in the pair-ordering objective.
#[inline]
pub(crate) fn ranking_parent_score(
    child_nnue_score: f32,
    child_material_score: i32,
    output_mode: NnueOutputMode,
) -> f32 {
    let child_score = match output_mode {
        NnueOutputMode::Absolute => child_nnue_score,
        NnueOutputMode::ResidualMaterial => child_nnue_score + child_material_score as f32,
    };
    parent_score_from_child(child_score)
}

/// Pairwise logistic ranking objective for a teacher-labelled strict pair.
///
/// `higher_parent_score` must be the model score of the child reached by the
/// teacher-preferred move after [`parent_score_from_child`] normalization;
/// `lower_parent_score` is the corresponding non-preferred child.  The
/// returned derivatives are with respect to those two parent-oriented scores.
/// It is deliberately independent of `Trainer` state so fixtures can verify
/// its sign and numerical stability before it is connected to Adam updates.
#[inline]
pub(crate) fn pairwise_logistic_loss_and_gradient(
    higher_parent_score: f32,
    lower_parent_score: f32,
) -> (f32, f32, f32) {
    let margin = higher_parent_score - lower_parent_score;
    let loss = if margin >= 0.0 {
        (-margin).exp().ln_1p()
    } else {
        -margin + margin.exp().ln_1p()
    };
    let probability_reversed = if margin >= 0.0 {
        let exp_neg_margin = (-margin).exp();
        exp_neg_margin / (1.0 + exp_neg_margin)
    } else {
        1.0 / (1.0 + margin.exp())
    };
    (loss, -probability_reversed, probability_reversed)
}

/// Listwise distillation objective over every audited root move of one parent.
///
/// Both teacher and model scores are parent-oriented centipawns.  Temperature
/// is therefore expressed in centipawns as well.  The returned gradient is
/// with respect to each model score, and sums to zero up to rounding.
pub(crate) fn listwise_softmax_loss_and_gradient(
    model_scores: &[f32],
    teacher_scores: &[f32],
    temperature_cp: f32,
) -> (f32, Vec<f32>) {
    assert_eq!(model_scores.len(), teacher_scores.len());
    assert!(
        model_scores.len() >= 2,
        "listwise parent needs at least two moves"
    );
    assert!(temperature_cp.is_finite() && temperature_cp > 0.0);

    fn probabilities(scores: &[f32], temperature_cp: f32) -> Vec<f32> {
        let max_logit = scores
            .iter()
            .map(|score| *score / temperature_cp)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut values: Vec<f32> = scores
            .iter()
            .map(|score| (*score / temperature_cp - max_logit).exp())
            .collect();
        let sum: f32 = values.iter().sum();
        assert!(sum.is_finite() && sum > 0.0);
        for value in &mut values {
            *value /= sum;
        }
        values
    }

    let model = probabilities(model_scores, temperature_cp);
    let teacher = probabilities(teacher_scores, temperature_cp);
    let loss = teacher
        .iter()
        .zip(&model)
        .map(|(&target, &prediction)| -target * prediction.max(f32::MIN_POSITIVE).ln())
        .sum();
    let gradient = model
        .iter()
        .zip(&teacher)
        .map(|(&prediction, &target)| (prediction - target) / temperature_cp)
        .collect();
    (loss, gradient)
}

/// Deterministic Fisher-Yates shuffle of `0..n`, for `--shuffle-seed`.
/// Reuses the same `Lcg` weight-init already uses -- no new PRNG needed.
pub fn shuffled_order(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = Lcg(seed ^ 0xD1B5_4A32_D192_ED03);
    for i in (1..n).rev() {
        // `next_u64() % (i+1)` has a small modulo bias, negligible at
        // dataset-shuffle scale (not a cryptographic or statistical-test
        // use) and consistent with `Lcg::uniform`'s own bias tradeoff.
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

// ---- Training weight container ----
