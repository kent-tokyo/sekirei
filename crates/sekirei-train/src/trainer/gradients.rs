use super::*;

pub(crate) fn active_features(board: &Board, perspective: Color) -> Vec<usize> {
    const ALL_KINDS: [PieceKind; 14] = [
        PieceKind::Fu,
        PieceKind::Kyou,
        PieceKind::Kei,
        PieceKind::Gin,
        PieceKind::Kin,
        PieceKind::Kaku,
        PieceKind::Hisha,
        PieceKind::Ou,
        PieceKind::Tokin,
        PieceKind::Narikyo,
        PieceKind::Narikei,
        PieceKind::Narigin,
        PieceKind::Uma,
        PieceKind::Ryu,
    ];
    const HAND_KINDS: [PieceKind; 7] = [
        PieceKind::Fu,
        PieceKind::Kyou,
        PieceKind::Kei,
        PieceKind::Gin,
        PieceKind::Kin,
        PieceKind::Kaku,
        PieceKind::Hisha,
    ];

    let mut features = Vec::with_capacity(60);
    let own_king_sq = board
        .king_square(perspective)
        .expect("a trainable position must contain both kings");
    // Board features
    for &kind in &ALL_KINDS {
        for color in [Color::Black, Color::White] {
            let mut bb = board.pieces(color, kind);
            while let Some(sq) = bb.pop_lsb() {
                features.push(feature_index_with_king(
                    sq,
                    kind,
                    color,
                    perspective,
                    own_king_sq,
                ));
            }
        }
    }
    // Hand features: "≥ N pieces of kind K in hand" threshold features
    for &kind in &HAND_KINDS {
        for color in [Color::Black, Color::White] {
            let count = board.hand(color).get(kind);
            for n in 1..=count {
                features.push(hand_feature_index(kind, n, color, perspective));
            }
        }
    }
    features
}

// ---- Adam helpers ----

/// Returns the sum of squared per-parameter deltas actually applied --
/// Result of `diagnostic_backward`: the per-neuron and whole-layer
/// gradients L2/FT/output *would* have if `err` were the sole error term.
pub(crate) struct DiagnosticGrad {
    /// Per-neuron L2 gradient (`d_l2_acc[o]` in `train_position`'s own
    /// backward pass) -- the direct "which wall is neuron o being pushed
    /// toward" signal, for this `err` alone.
    pub(crate) d_l2_acc: [f32; L2],
    /// Per-neuron FT gradient (`d_bias[j]`'s counterpart), summed across
    /// both perspectives, for this `err` alone.
    pub(crate) d_ft_acc: Vec<f32>,
    pub(crate) l2_grad_norm: f64,
    pub(crate) ft_grad_norm: f64,
    pub(crate) out_grad_norm: f64,
    /// `d_output` (gradient of the loss w.r.t. the network's scalar
    /// output) for this `err` alone -- the quantity everything else in
    /// this struct backpropagates from.
    pub(crate) d_output: f32,
}

/// Complete gradient for one scalar NNUE score.  Unlike [`DiagnosticGrad`],
/// this owns every parameter derivative because a ranking pair must combine
/// two child gradients before Adam advances once.
pub(crate) struct FullGradient {
    pub(crate) ft: Vec<f32>,
    pub(crate) ft_bias: Vec<f32>,
    pub(crate) l2: Vec<f32>,
    pub(crate) l2_bias: Vec<f32>,
    pub(crate) out: Vec<f32>,
    pub(crate) out_bias: f32,
}

impl FullGradient {
    pub(crate) fn zero() -> Self {
        Self {
            ft: vec![0.0; INPUT * L1],
            ft_bias: vec![0.0; L1],
            l2: vec![0.0; 2 * L1 * L2],
            l2_bias: vec![0.0; L2],
            out: vec![0.0; L2],
            out_bias: 0.0,
        }
    }

    pub(crate) fn scale(&mut self, factor: f32) {
        for values in [
            &mut self.ft,
            &mut self.ft_bias,
            &mut self.l2,
            &mut self.l2_bias,
            &mut self.out,
        ] {
            for value in values {
                *value *= factor;
            }
        }
        self.out_bias *= factor;
    }
}

/// Reusable forward cache for a single position.  Pairwise ranking evaluates
/// two legal child positions with the same pre-update weights, then combines
/// their derivatives.  Keeping this distinct from `train_position` preserves
/// its established scalar-regression path byte-for-byte.
pub(crate) struct ForwardCache {
    pub(crate) active_us: Vec<usize>,
    pub(crate) active_them: Vec<usize>,
    pub(crate) acc_us: Vec<f32>,
    pub(crate) acc_them: Vec<f32>,
    pub(crate) relu_us: Vec<f32>,
    pub(crate) relu_them: Vec<f32>,
    pub(crate) l2_acc: Vec<f32>,
    pub(crate) relu_l2: Vec<f32>,
    pub(crate) score: f32,
}

pub(crate) fn forward_cache(w: &TrainWeights, board: &Board) -> ForwardCache {
    let stm = board.side_to_move;
    let active_us = active_features(board, stm);
    let active_them = active_features(board, stm.flip());
    let mut acc_us = w.ft_bias.clone();
    let mut acc_them = acc_us.clone();
    for feat in &active_us {
        let base = feat * L1;
        for j in 0..L1 {
            acc_us[j] += w.ft[base + j];
        }
    }
    for feat in &active_them {
        let base = feat * L1;
        for j in 0..L1 {
            acc_them[j] += w.ft[base + j];
        }
    }
    let relu_us: Vec<f32> = acc_us.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
    let relu_them: Vec<f32> = acc_them.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
    let mut l2_acc = w.l2_bias.clone();
    for j in 0..L1 {
        let base_us = j * L2;
        let base_them = (L1 + j) * L2;
        for o in 0..L2 {
            l2_acc[o] += relu_us[j] * w.l2[base_us + o];
            l2_acc[o] += relu_them[j] * w.l2[base_them + o];
        }
    }
    let relu_l2: Vec<f32> = l2_acc.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
    let output = w.out_bias
        + relu_l2
            .iter()
            .zip(&w.out)
            .map(|(&activation, &weight)| activation * weight)
            .sum::<f32>();
    ForwardCache {
        active_us,
        active_them,
        acc_us,
        acc_them,
        relu_us,
        relu_them,
        l2_acc,
        relu_l2,
        score: output / 64.0,
    }
}

/// Backpropagate a derivative with respect to `ForwardCache::score`.
///
/// This is used only by the explicit pairwise-ranking path.  It deliberately
/// keeps the `score / 64` scaling at the boundary so the caller can express
/// parent-oriented ranking derivatives in centipawn units.
pub(crate) fn accumulate_full_backward(
    w: &TrainWeights,
    cache: &ForwardCache,
    d_score: f32,
    grad: &mut FullGradient,
) {
    let d_output = d_score / 64.0;
    for o in 0..L2 {
        grad.out[o] += d_output * cache.relu_l2[o];
    }
    grad.out_bias += d_output;

    let mut d_l2_acc = [0.0; L2];
    for o in 0..L2 {
        if cache.l2_acc[o] > 0.0 && cache.l2_acc[o] < 127.0 {
            d_l2_acc[o] = d_output * w.out[o];
        }
    }
    let mut d_relu_us = vec![0.0; L1];
    let mut d_relu_them = vec![0.0; L1];
    for j in 0..L1 {
        let base_us = j * L2;
        let base_them = (L1 + j) * L2;
        for o in 0..L2 {
            let g = d_l2_acc[o];
            grad.l2[base_us + o] += g * cache.relu_us[j];
            grad.l2[base_them + o] += g * cache.relu_them[j];
            d_relu_us[j] += g * w.l2[base_us + o];
            d_relu_them[j] += g * w.l2[base_them + o];
            grad.l2_bias[o] += d_l2_acc[o];
        }
    }
    for j in 0..L1 {
        let d_acc_us = if cache.acc_us[j] > 0.0 && cache.acc_us[j] < 127.0 {
            d_relu_us[j]
        } else {
            0.0
        };
        let d_acc_them = if cache.acc_them[j] > 0.0 && cache.acc_them[j] < 127.0 {
            d_relu_them[j]
        } else {
            0.0
        };
        grad.ft_bias[j] += d_acc_us + d_acc_them;
        for &feature in &cache.active_us {
            grad.ft[feature * L1 + j] += d_acc_us;
        }
        for &feature in &cache.active_them {
            grad.ft[feature * L1 + j] += d_acc_them;
        }
    }
}

/// Diagnostic-only: recomputes the backward pass `train_position` already
/// ran, but for a single-term `err` (CP-only or WDL-only) instead of the
/// blended one -- decomposing `--cp-wdl-grad-trace`'s gradient into its two
/// contributions. Structurally identical to `train_position`'s own
/// backward pass (same formulas, same shortcuts, e.g. `ft_grad_sq`'s
/// active-feature-count trick), deliberately not refactored to share code
/// with it, so this is trivially auditable against the tested main path
/// rather than introducing a new derivation to trust. Reads `w` and the
/// forward-pass state already computed for this position; never touches
/// `self.weights`, `self.weights.step`, or any Adam moment -- purely a
/// side computation, discarded after its stats are accumulated.
#[allow(clippy::too_many_arguments)]
pub(crate) fn diagnostic_backward(
    w: &TrainWeights,
    l2_acc: &[f32],
    relu_l2: &[f32],
    acc_us: &[f32],
    acc_them: &[f32],
    relu_us: &[f32],
    relu_them: &[f32],
    active_us: &[usize],
    active_them: &[usize],
    err: f32,
    weight: f32,
) -> DiagnosticGrad {
    let d_score = weight * 2.0 * err;
    let d_output = d_score / 64.0;

    let d_out: Vec<f32> = relu_l2.iter().map(|&r| d_output * r).collect();
    let d_out_bias = d_output;

    let mut d_l2_acc = [0.0f32; L2];
    for o in 0..L2 {
        if l2_acc[o] > 0.0 && l2_acc[o] < 127.0 {
            d_l2_acc[o] = d_output * w.out[o];
        }
    }

    let mut d_l2 = vec![0.0f32; 2 * L1 * L2];
    let mut d_l2_bias = [0.0f32; L2];
    let mut d_relu_us = vec![0.0f32; L1];
    let mut d_relu_them = vec![0.0f32; L1];
    for j in 0..L1 {
        let base_us = j * L2;
        let base_them = (L1 + j) * L2;
        for o in 0..L2 {
            let g = d_l2_acc[o];
            d_l2[base_us + o] += g * relu_us[j];
            d_l2[base_them + o] += g * relu_them[j];
            d_relu_us[j] += g * w.l2[base_us + o];
            d_relu_them[j] += g * w.l2[base_them + o];
        }
    }
    d_l2_bias[..L2].copy_from_slice(&d_l2_acc[..L2]);

    let mut d_acc_us = vec![0.0f32; L1];
    let mut d_acc_them = vec![0.0f32; L1];
    for j in 0..L1 {
        if acc_us[j] > 0.0 && acc_us[j] < 127.0 {
            d_acc_us[j] = d_relu_us[j];
        }
        if acc_them[j] > 0.0 && acc_them[j] < 127.0 {
            d_acc_them[j] = d_relu_them[j];
        }
    }
    let mut d_ft_acc = vec![0.0f32; L1];
    for j in 0..L1 {
        d_ft_acc[j] = d_acc_us[j] + d_acc_them[j];
    }

    // Same shortcut `train_position`'s own `ft_grad_sq` uses (see its
    // comment) -- avoids a second materialization of the full
    // `INPUT*L1`-length FT weight-gradient array.
    let d_acc_us_sq: f64 = d_acc_us.iter().map(|&x| (x as f64).powi(2)).sum();
    let d_acc_them_sq: f64 = d_acc_them.iter().map(|&x| (x as f64).powi(2)).sum();
    let d_bias_sq: f64 = d_ft_acc.iter().map(|&x| (x as f64).powi(2)).sum();
    let ft_grad_sq =
        d_acc_us_sq * active_us.len() as f64 + d_acc_them_sq * active_them.len() as f64 + d_bias_sq;
    let l2_grad_sq: f64 = d_l2.iter().map(|&x| (x as f64).powi(2)).sum::<f64>()
        + d_l2_bias.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
    let out_grad_sq: f64 =
        d_out.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() + (d_out_bias as f64).powi(2);

    DiagnosticGrad {
        d_l2_acc,
        d_ft_acc,
        l2_grad_norm: l2_grad_sq.sqrt(),
        ft_grad_norm: ft_grad_sq.sqrt(),
        out_grad_norm: out_grad_sq.sqrt(),
        d_output,
    }
}

// ---- B5-limited one-step shadow trace ----
// (`Trainer::diagnostic_shadow_trace_from_position`'s doc comment has the
// full mechanism description.) The functions below are deliberately not
// shared with `diagnostic_backward`/`train_position`'s own backward pass,
// same rationale as `diagnostic_backward`'s own doc comment: trivially
// auditable against the tested main path rather than a shared derivation
// everything has to trust at once.

/// One component's (CP-only or WDL-only) full weight-space FT+L2 gradient
/// for a single position, already scaled by its own blend coefficient
/// (`weight` should be `real_weight*λ` for CP, `real_weight*(1-λ)` for
/// WDL) -- so `d_score_cp + d_score_wdl` is exactly `weight*2*(score -
/// (λ*eval_teacher + (1-λ)*wdl_target))`, algebraically identical to the
/// real blended `d_score`. Because backprop is linear in `d_score`, this
/// means `d_ft_cp + d_ft_wdl == d_ft_blend` exactly, elementwise, by
/// construction -- any gap between `Δθ_cp + Δθ_wdl` and `Δθ_blend` after
/// `apply_shadow_adam` is entirely attributable to Adam's own nonlinear
/// `m`/`v`/`√v̂` transform, not to anything upstream of it. Reads `w`
/// (the anchor, pre-update weights) and the forward-pass state
/// `train_position` already computed for this position; never mutates
/// anything.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shadow_component_grad(
    w: &TrainWeights,
    l2_acc: &[f32],
    relu_us: &[f32],
    relu_them: &[f32],
    acc_us: &[f32],
    acc_them: &[f32],
    active_us: &[usize],
    active_them: &[usize],
    score: f32,
    target: f32,
    weight: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let d_score = weight * 2.0 * (score - target);
    let d_output = d_score / 64.0;

    let mut d_l2_acc = [0.0f32; L2];
    for o in 0..L2 {
        if l2_acc[o] > 0.0 && l2_acc[o] < 127.0 {
            d_l2_acc[o] = d_output * w.out[o];
        }
    }

    let mut d_l2 = vec![0.0f32; 2 * L1 * L2];
    let mut d_l2_bias = vec![0.0f32; L2];
    let mut d_relu_us = vec![0.0f32; L1];
    let mut d_relu_them = vec![0.0f32; L1];
    for j in 0..L1 {
        let base_us = j * L2;
        let base_them = (L1 + j) * L2;
        for o in 0..L2 {
            let g = d_l2_acc[o];
            d_l2[base_us + o] += g * relu_us[j];
            d_l2[base_them + o] += g * relu_them[j];
            d_relu_us[j] += g * w.l2[base_us + o];
            d_relu_them[j] += g * w.l2[base_them + o];
        }
    }
    d_l2_bias.copy_from_slice(&d_l2_acc);

    let mut d_acc_us = vec![0.0f32; L1];
    let mut d_acc_them = vec![0.0f32; L1];
    for j in 0..L1 {
        if acc_us[j] > 0.0 && acc_us[j] < 127.0 {
            d_acc_us[j] = d_relu_us[j];
        }
        if acc_them[j] > 0.0 && acc_them[j] < 127.0 {
            d_acc_them[j] = d_relu_them[j];
        }
    }

    let mut d_ft = vec![0.0f32; INPUT * L1];
    let mut d_bias = vec![0.0f32; L1];
    for &feat in active_us {
        let base = feat * L1;
        for j in 0..L1 {
            d_ft[base + j] += d_acc_us[j];
        }
    }
    for &feat in active_them {
        let base = feat * L1;
        for j in 0..L1 {
            d_ft[base + j] += d_acc_them[j];
        }
    }
    for j in 0..L1 {
        d_bias[j] = d_acc_us[j] + d_acc_them[j];
    }

    (d_ft, d_bias, d_l2, d_l2_bias)
}

/// Applies one Adam step to a *clone* of `w`'s FT+L2 params/moments,
/// returning the resulting `(ft, ft_bias, l2, l2_bias)` -- never touches
/// `w` or any real trainer state (the output layer is deliberately not
/// shadow-updated: neither FT nor L2 dead/alive state depends on `out`,
/// which is only read, not written, by `shadow_component_grad` above).
/// `d_ft`/`d_bias`/`d_l2`/`d_l2_bias` are overwritten in place with their
/// applied per-parameter delta (same convention as `adam_update_slice`) --
/// callers that still need the pre-Adam gradient (e.g. for `cos_g_cp_wdl`)
/// must read it before calling this.
pub(crate) fn apply_shadow_adam(
    w: &TrainWeights,
    d_ft: &mut [f32],
    d_bias: &mut [f32],
    d_l2: &mut [f32],
    d_l2_bias: &mut [f32],
    lr: f32,
    t: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut ft = w.ft.clone();
    let mut ft_m = w.ft_m.clone();
    let mut ft_v = w.ft_v.clone();
    adam_update_slice(&mut ft, &mut ft_m, &mut ft_v, d_ft, lr, t);

    let mut ft_bias = w.ft_bias.clone();
    let mut bias_m = w.bias_m.clone();
    let mut bias_v = w.bias_v.clone();
    adam_update_slice(&mut ft_bias, &mut bias_m, &mut bias_v, d_bias, lr, t);

    let mut l2 = w.l2.clone();
    let mut l2_m = w.l2_m.clone();
    let mut l2_v = w.l2_v.clone();
    adam_update_slice(&mut l2, &mut l2_m, &mut l2_v, d_l2, lr, t);

    let mut l2_bias = w.l2_bias.clone();
    let mut l2bias_m = w.l2bias_m.clone();
    let mut l2bias_v = w.l2bias_v.clone();
    adam_update_slice(&mut l2_bias, &mut l2bias_m, &mut l2bias_v, d_l2_bias, lr, t);

    (ft, ft_bias, l2, l2_bias)
}

/// FT-output dead mask (`== 0.0` after ClippedReLU) for one probe board
/// under a given FT weight set -- `2*L1` entries, `us` perspective first
/// then `them`, matching `l2_alignment_formation_probe.rs`'s
/// `dead_units` convention. Pure forward pass, no Adam moments involved.
pub(crate) fn ft_dead_mask(ft: &[f32], ft_bias: &[f32], board: &Board) -> Vec<bool> {
    let stm = board.side_to_move;
    let active_us = active_features(board, stm);
    let active_them = active_features(board, stm.flip());
    let mut acc_us = ft_bias.to_vec();
    let mut acc_them = acc_us.clone();
    for &feat in &active_us {
        let base = feat * L1;
        for j in 0..L1 {
            acc_us[j] += ft[base + j];
        }
    }
    for &feat in &active_them {
        let base = feat * L1;
        for j in 0..L1 {
            acc_them[j] += ft[base + j];
        }
    }
    acc_us
        .iter()
        .chain(acc_them.iter())
        .map(|&x| x.clamp(0.0, 127.0) == 0.0)
        .collect()
}

/// FT dead-unit count (`== 0.0`, `2*L1` total) for one board -- same
/// computation as `ft_dead_mask` but returns just the count, for callers
/// (`--diagnostic-conflict-mask`'s "new dead" tracking) that don't need
/// the per-unit breakdown.
pub(crate) fn ft_dead_count(ft: &[f32], ft_bias: &[f32], board: &Board) -> u64 {
    ft_dead_mask(ft, ft_bias, board)
        .iter()
        .filter(|&&d| d)
        .count() as u64
}

/// L2 dead-neuron count and weighted-input sum for one probe board, under
/// a given branch's own shadow FT+L2 weights (L2's forward pass is fed by
/// that same branch's FT output, not the anchor's). Returns `(dead_count,
/// weighted_input_sum)` over the 32 L2 neurons.
pub(crate) fn l2_state_for_board(
    ft: &[f32],
    ft_bias: &[f32],
    l2: &[f32],
    l2_bias: &[f32],
    board: &Board,
) -> (u32, f64) {
    let stm = board.side_to_move;
    let active_us = active_features(board, stm);
    let active_them = active_features(board, stm.flip());
    let mut acc_us = ft_bias.to_vec();
    let mut acc_them = acc_us.clone();
    for &feat in &active_us {
        let base = feat * L1;
        for j in 0..L1 {
            acc_us[j] += ft[base + j];
        }
    }
    for &feat in &active_them {
        let base = feat * L1;
        for j in 0..L1 {
            acc_them[j] += ft[base + j];
        }
    }
    let relu_us: Vec<f32> = acc_us.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
    let relu_them: Vec<f32> = acc_them.iter().map(|&x| x.clamp(0.0, 127.0)).collect();

    let mut l2_acc = l2_bias.to_vec();
    for j in 0..L1 {
        let a = relu_us[j];
        let b = relu_them[j];
        let base_us = j * L2;
        let base_them = (L1 + j) * L2;
        for o in 0..L2 {
            l2_acc[o] += a * l2[base_us + o];
            l2_acc[o] += b * l2[base_them + o];
        }
    }
    let mut dead = 0u32;
    let mut weighted_input_sum = 0.0f64;
    for o in 0..L2 {
        if l2_acc[o] <= 0.0 {
            dead += 1;
        }
        weighted_input_sum += (l2_acc[o] - l2_bias[o]) as f64;
    }
    (dead, weighted_input_sum)
}

pub(crate) fn vec_norm_f64(parts: &[&[f32]]) -> f64 {
    parts
        .iter()
        .flat_map(|p| p.iter())
        .map(|&x| (x as f64).powi(2))
        .sum::<f64>()
        .sqrt()
}

pub(crate) fn vec_dot_f64(a_parts: &[&[f32]], b_parts: &[&[f32]]) -> f64 {
    a_parts
        .iter()
        .zip(b_parts.iter())
        .map(|(a, b)| {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x as f64) * (y as f64))
                .sum::<f64>()
        })
        .sum()
}

/// Everything `compute_shadow_trace` computed except the correctness-guard
/// fields, which `train_position` can only fill in after the real Adam
/// update actually runs -- `shadow_blend_*` are kept around for exactly
/// that comparison, then dropped.
pub(crate) struct ShadowTracePending {
    pub(crate) record: diagnostics::ShadowTraceRecord,
    pub(crate) shadow_blend_ft: Vec<f32>,
    pub(crate) shadow_blend_ft_bias: Vec<f32>,
    pub(crate) shadow_blend_l2: Vec<f32>,
    pub(crate) shadow_blend_l2_bias: Vec<f32>,
}

/// Builds one position's full shadow trace: CP-only/WDL-only/Blended
/// one-step counterfactual FT+L2 updates from the identical pre-update
/// anchor `w`, each evaluated on `probe_boards`, plus the linear-prediction
/// branch (`anchor + Δcp + Δwdl`, no Adam) used to isolate Adam's own
/// nonlinearity. `real_d_ft`/`real_d_bias`/`real_d_l2`/`real_d_l2_bias` are
/// the REAL (already clip-adjusted) blended gradient about to be applied
/// for real by the caller -- copied here, never mutated, so the real
/// update proceeds on its own untouched buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_shadow_trace(
    w: &TrainWeights,
    l2_acc: &[f32],
    relu_us: &[f32],
    relu_them: &[f32],
    acc_us: &[f32],
    acc_them: &[f32],
    active_us: &[usize],
    active_them: &[usize],
    score: f32,
    eval_teacher: f32,
    wdl_target: f32,
    weight: f32,
    lambda: f32,
    lr: f32,
    t: u64,
    real_d_ft: &[f32],
    real_d_bias: &[f32],
    real_d_l2: &[f32],
    real_d_l2_bias: &[f32],
    probe_boards: &[Board],
    position_index: u64,
) -> ShadowTracePending {
    let (mut d_ft_cp, mut d_bias_cp, mut d_l2_cp, mut d_l2_bias_cp) = shadow_component_grad(
        w,
        l2_acc,
        relu_us,
        relu_them,
        acc_us,
        acc_them,
        active_us,
        active_them,
        score,
        eval_teacher,
        weight * lambda,
    );
    let (mut d_ft_wdl, mut d_bias_wdl, mut d_l2_wdl, mut d_l2_bias_wdl) = shadow_component_grad(
        w,
        l2_acc,
        relu_us,
        relu_them,
        acc_us,
        acc_them,
        active_us,
        active_them,
        score,
        wdl_target,
        weight * (1.0 - lambda),
    );

    let g_cp_norm = vec_norm_f64(&[&d_ft_cp, &d_bias_cp, &d_l2_cp, &d_l2_bias_cp]);
    let g_wdl_norm = vec_norm_f64(&[&d_ft_wdl, &d_bias_wdl, &d_l2_wdl, &d_l2_bias_wdl]);
    let g_dot = vec_dot_f64(
        &[&d_ft_cp, &d_bias_cp, &d_l2_cp, &d_l2_bias_cp],
        &[&d_ft_wdl, &d_bias_wdl, &d_l2_wdl, &d_l2_bias_wdl],
    );
    let cos_g_cp_wdl = if g_cp_norm > 0.0 && g_wdl_norm > 0.0 {
        g_dot / (g_cp_norm * g_wdl_norm)
    } else {
        0.0
    };

    let (cp_ft, cp_ft_bias, cp_l2, cp_l2_bias) = apply_shadow_adam(
        w,
        &mut d_ft_cp,
        &mut d_bias_cp,
        &mut d_l2_cp,
        &mut d_l2_bias_cp,
        lr,
        t,
    );
    let (wdl_ft, wdl_ft_bias, wdl_l2, wdl_l2_bias) = apply_shadow_adam(
        w,
        &mut d_ft_wdl,
        &mut d_bias_wdl,
        &mut d_l2_wdl,
        &mut d_l2_bias_wdl,
        lr,
        t,
    );
    // `d_ft_cp`/`d_bias_cp`/... now hold the *applied deltas* (Adam's own
    // convention, see `adam_update_slice`'s doc comment), not the
    // pre-Adam gradient anymore -- exactly what `delta_*_norm`/linpred need.
    let delta_cp_norm = vec_norm_f64(&[&d_ft_cp, &d_bias_cp]);
    let delta_wdl_norm = vec_norm_f64(&[&d_ft_wdl, &d_bias_wdl]);
    let delta_dot = vec_dot_f64(&[&d_ft_cp, &d_bias_cp], &[&d_ft_wdl, &d_bias_wdl]);
    let cos_delta_cp_wdl = if delta_cp_norm > 0.0 && delta_wdl_norm > 0.0 {
        delta_dot / (delta_cp_norm * delta_wdl_norm)
    } else {
        0.0
    };

    let mut d_ft_blend = real_d_ft.to_vec();
    let mut d_bias_blend = real_d_bias.to_vec();
    let mut d_l2_blend = real_d_l2.to_vec();
    let mut d_l2_bias_blend = real_d_l2_bias.to_vec();
    let (blend_ft, blend_ft_bias, blend_l2, blend_l2_bias) = apply_shadow_adam(
        w,
        &mut d_ft_blend,
        &mut d_bias_blend,
        &mut d_l2_blend,
        &mut d_l2_bias_blend,
        lr,
        t,
    );
    let delta_blend_norm = vec_norm_f64(&[&d_ft_blend, &d_bias_blend]);

    let linpred_ft: Vec<f32> =
        w.ft.iter()
            .zip(d_ft_cp.iter())
            .zip(d_ft_wdl.iter())
            .map(|((&a, &dc), &dw)| a + dc + dw)
            .collect();
    let linpred_ft_bias: Vec<f32> = w
        .ft_bias
        .iter()
        .zip(d_bias_cp.iter())
        .zip(d_bias_wdl.iter())
        .map(|((&a, &dc), &dw)| a + dc + dw)
        .collect();

    let mut contingency = [0u64; 8];
    let mut blend_dead_linpred_alive = 0u64;
    let mut blend_dead_linpred_dead = 0u64;
    let mut blend_alive_linpred_dead = 0u64;
    let mut blend_alive_linpred_alive = 0u64;
    let mut n_alive_at_anchor = 0u64;

    let mut l2_dead_cp = 0u32;
    let mut l2_dead_wdl = 0u32;
    let mut l2_dead_blend = 0u32;
    let mut l2_wsum_cp = 0.0f64;
    let mut l2_wsum_wdl = 0.0f64;
    let mut l2_wsum_blend = 0.0f64;

    for board in probe_boards {
        let anchor_mask = ft_dead_mask(&w.ft, &w.ft_bias, board);
        let cp_mask = ft_dead_mask(&cp_ft, &cp_ft_bias, board);
        let wdl_mask = ft_dead_mask(&wdl_ft, &wdl_ft_bias, board);
        let blend_mask = ft_dead_mask(&blend_ft, &blend_ft_bias, board);
        let linpred_mask = ft_dead_mask(&linpred_ft, &linpred_ft_bias, board);
        for u in 0..2 * L1 {
            if anchor_mask[u] {
                continue;
            }
            n_alive_at_anchor += 1;
            let idx =
                (cp_mask[u] as usize) * 4 + (wdl_mask[u] as usize) * 2 + (blend_mask[u] as usize);
            contingency[idx] += 1;
            match (blend_mask[u], linpred_mask[u]) {
                (true, false) => blend_dead_linpred_alive += 1,
                (true, true) => blend_dead_linpred_dead += 1,
                (false, true) => blend_alive_linpred_dead += 1,
                (false, false) => blend_alive_linpred_alive += 1,
            }
        }

        let (dead, wsum) = l2_state_for_board(&cp_ft, &cp_ft_bias, &cp_l2, &cp_l2_bias, board);
        l2_dead_cp += dead;
        l2_wsum_cp += wsum;
        let (dead, wsum) = l2_state_for_board(&wdl_ft, &wdl_ft_bias, &wdl_l2, &wdl_l2_bias, board);
        l2_dead_wdl += dead;
        l2_wsum_wdl += wsum;
        let (dead, wsum) =
            l2_state_for_board(&blend_ft, &blend_ft_bias, &blend_l2, &blend_l2_bias, board);
        l2_dead_blend += dead;
        l2_wsum_blend += wsum;
    }

    let l2_total = (probe_boards.len() * L2) as f64;
    let record = diagnostics::ShadowTraceRecord {
        position_index,
        g_cp_norm,
        g_wdl_norm,
        cos_g_cp_wdl,
        delta_cp_norm,
        delta_wdl_norm,
        delta_blend_norm,
        cos_delta_cp_wdl,
        contingency_cp_wdl_blend: contingency,
        blend_dead_linpred_alive,
        blend_dead_linpred_dead,
        blend_alive_linpred_dead,
        blend_alive_linpred_alive,
        n_alive_at_anchor,
        l2_dead_frac_cp: l2_dead_cp as f64 / l2_total,
        l2_dead_frac_wdl: l2_dead_wdl as f64 / l2_total,
        l2_dead_frac_blend: l2_dead_blend as f64 / l2_total,
        l2_weighted_input_mean_cp: l2_wsum_cp / l2_total,
        l2_weighted_input_mean_wdl: l2_wsum_wdl / l2_total,
        l2_weighted_input_mean_blend: l2_wsum_blend / l2_total,
        blend_matches_real_ft: false,
        blend_matches_real_l2: false,
    };

    ShadowTracePending {
        record,
        shadow_blend_ft: blend_ft,
        shadow_blend_ft_bias: blend_ft_bias,
        shadow_blend_l2: blend_l2,
        shadow_blend_l2_bias: blend_l2_bias,
    }
}

/// Adam's moment decay means every parameter in `params` gets a (possibly
/// tiny) nonzero update even where `grads[i] == 0`, so this is the true
/// applied-update norm for the slice, not just an approximation over the
/// nonzero-gradient subset. Used for per-layer update-norm diagnostics
/// (distinct from *gradient* norm -- Adam's √v̂ normalization means a
/// smaller gradient doesn't necessarily mean a smaller applied step).
/// `grads` is overwritten in place with each element's applied delta (zero
/// extra allocation) -- callers that need a per-element breakdown (the
/// `--trace-positions` per-neuron update norm; see `Trainer::l2_bias_update_sq_sum`)
/// read it back after the call instead of only getting the whole-slice
/// `delta_sq_sum` this still returns. Callers that don't need per-element
/// deltas just let the (about to be dropped) buffer be repurposed, same as
/// today.
pub(crate) fn adam_update_slice(
    params: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grads: &mut [f32],
    lr: f32,
    t: u64,
) -> f64 {
    let mut delta_sq_sum = 0.0f64;
    for i in 0..params.len() {
        let delta = adam_update_scalar(&mut params[i], &mut m[i], &mut v[i], grads[i], lr, t);
        delta_sq_sum += (delta as f64) * (delta as f64);
        grads[i] = delta;
    }
    delta_sq_sum
}

#[inline]
pub(crate) fn adam_update_scalar(
    param: &mut f32,
    m: &mut f32,
    v: &mut f32,
    grad: f32,
    lr: f32,
    t: u64,
) -> f32 {
    const B1: f32 = 0.9;
    const B2: f32 = 0.999;
    const EPS: f32 = 1e-8;

    *m = B1 * *m + (1.0 - B1) * grad;
    *v = B2 * *v + (1.0 - B2) * grad * grad;

    // For either beta, powers this large are already zero in f32. Clamp
    // before converting so an overflowing checkpoint step cannot wrap into
    // a negative exponent and corrupt bias correction.
    let exponent = t.min(i32::MAX as u64) as i32;
    let m_hat = *m / (1.0 - B1.powi(exponent));
    let v_hat = *v / (1.0 - B2.powi(exponent));

    let delta = -lr * m_hat / (v_hat.sqrt() + EPS);
    *param += delta;
    delta
}
