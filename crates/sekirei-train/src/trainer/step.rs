//! The stages of one training step: forward pass, loss statistics, backward
//! pass, gradient clipping and masking, and the Adam update.

use super::*;

/// Activations of one position, kept for the backward pass.
pub(super) struct Forward {
    pub(super) active_us: Vec<usize>,
    pub(super) active_them: Vec<usize>,
    acc_us: Vec<f32>,
    acc_them: Vec<f32>,
    relu_us: Vec<f32>,
    relu_them: Vec<f32>,
    l2_acc: Vec<f32>,
    relu_l2: Vec<f32>,
    pub(super) score: f32,
}

/// Gradients of one position.
pub(super) struct Gradients {
    ft: Vec<f32>,
    ft_bias: Vec<f32>,
    l2: Vec<f32>,
    l2_bias: Vec<f32>,
    out: Vec<f32>,
    out_bias: f32,
    /// Gradients of the two FT accumulators, for the gradient-norm diagnostics.
    acc_us: Vec<f32>,
    acc_them: Vec<f32>,
}

/// Per-layer gradient norms before clipping.
pub(super) struct GradientNorms {
    ft: f64,
    l2: f64,
}

impl Trainer {
    /// Forward pass, recording the activation statistics of this position.
    pub(super) fn forward_recording(&mut self, board: &Board) -> Forward {
        let stm = board.side_to_move;
        let w = &self.weights;

        // ── Forward pass ──────────────────────────────────────────────────────

        // FT accumulation
        let mut acc_us = w.ft_bias.clone();
        let mut acc_them = acc_us.clone();

        let active_us = active_features(board, stm);
        let active_them = active_features(board, stm.flip());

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

        // FT ClippedReLU [0, 127]
        let relu_us: Vec<f32> = acc_us.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        let relu_them: Vec<f32> = acc_them.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        for &x in relu_us.iter().chain(relu_them.iter()) {
            self.ft_output_sum += x as f64;
            self.ft_output_sum_sq += (x as f64) * (x as f64);
        }
        self.ft_output_count += 2 * L1 as u64;
        for j in 0..L1 {
            if relu_us[j] > 0.0 || relu_them[j] > 0.0 {
                self.ft_ever_active[j] = true;
            }
            if relu_us[j] >= 127.0 || relu_them[j] >= 127.0 {
                self.ft_ever_saturated[j] = true;
            }
            // Frequency-based counterparts of the ever-flags above (see
            // `Trainer::ft_zero_count`'s doc comment): "dead" is the
            // logical complement of `ft_ever_active`'s OR (neither
            // perspective fires this position), "saturated" mirrors
            // `ft_ever_saturated`'s OR directly (either perspective
            // saturates).
            if acc_us[j] <= 0.0 && acc_them[j] <= 0.0 {
                self.ft_zero_count[j] += 1;
            }
            if acc_us[j] >= 127.0 || acc_them[j] >= 127.0 {
                self.ft_sat_count[j] += 1;
            }
        }

        // L2 accumulation
        let mut l2_acc = w.l2_bias.clone(); // Vec<f32> len=L2
        for j in 0..L1 {
            let a = relu_us[j];
            let b = relu_them[j];
            let base_us = j * L2;
            let base_them = (L1 + j) * L2;
            for o in 0..L2 {
                l2_acc[o] += a * w.l2[base_us + o];
                l2_acc[o] += b * w.l2[base_them + o];
            }
        }

        // L2 ClippedReLU [0, 127]
        let relu_l2: Vec<f32> = l2_acc.iter().map(|&x| x.clamp(0.0, 127.0)).collect();
        for o in 0..L2 {
            if relu_l2[o] > 0.0 {
                self.l2_ever_active[o] = true;
            }
            if relu_l2[o] >= 127.0 {
                self.l2_ever_saturated[o] = true;
            }
            let pre = l2_acc[o];
            if pre <= 0.0 {
                self.l2_zero_count[o] += 1;
            }
            if pre >= 127.0 {
                self.l2_sat_count[o] += 1;
            }
            self.l2_values[o].push(pre);
            // `pre` is `weighted_input + l2_bias[o]` (see the accumulation
            // loop above, which starts from `w.l2_bias.clone()`) -- the
            // weighted-input term alone, for `--trace-positions`'s
            // bias-vs-weight-input split.
            self.l2_weighted_input_values[o].push(pre - w.l2_bias[o]);
        }
        self.l2_sample_count += 1;
        let l2_input_norm_sq: f64 = relu_us
            .iter()
            .chain(relu_them.iter())
            .map(|&x| (x as f64).powi(2))
            .sum();
        self.l2_input_norm_sum += l2_input_norm_sq.sqrt();
        self.l2_input_norm_sq_sum += l2_input_norm_sq;

        // Output
        let mut output = w.out_bias;
        for o in 0..L2 {
            output += relu_l2[o] * w.out[o];
        }
        let score = output / 64.0;
        self.output_sum += score as f64;
        self.output_sum_sq += (score as f64) * (score as f64);

        Forward {
            active_us,
            active_them,
            acc_us,
            acc_them,
            relu_us,
            relu_them,
            l2_acc,
            relu_l2,
            score,
        }
    }

    /// Loss and target/prediction statistics; none of this feeds the gradient.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_loss(
        &mut self,
        fwd: &Forward,
        teacher: f32,
        weight: f32,
        eval_teacher: f32,
        wdl_target: Option<f32>,
    ) {
        let score = fwd.score;
        let err = score - teacher;
        // ── Loss ──────────────────────────────────────────────────────────────

        self.total_loss += (weight as f64) * (err * err) as f64;
        self.total_count += 1;
        self.total_weight += weight as f64;

        // Diagnostic-only: target/prediction distribution and their
        // relationship, and the loss split into its CP/WDL components --
        // none of this feeds the gradient below, which is still computed
        // from `err` (score - blended teacher) exactly as before.
        self.target_sum += teacher as f64;
        self.target_sum_sq += (teacher as f64) * (teacher as f64);
        self.eval_teacher_sum += eval_teacher as f64;
        self.eval_teacher_sum_sq += (eval_teacher as f64) * (eval_teacher as f64);
        self.pred_eval_prod_sum += (score as f64) * (eval_teacher as f64);
        let cp_err = (score - eval_teacher) as f64;
        self.cp_component_sum += cp_err * cp_err;
        if let Some(wdl_target) = wdl_target {
            let wdl_err = (score - wdl_target) as f64;
            self.wdl_component_sum += wdl_err * wdl_err;
            self.wdl_component_count += 1;

            // `--cp-wdl-grad-trace`: two extra, diagnostic-only backward
            // passes -- one with `eval_teacher` as the sole teacher, one
            // with `wdl_target` -- decomposing the blended gradient below
            // into its two contributions. Never applied to `self.weights`;
            // see `diagnostic_backward`'s doc comment.
            if self.cp_wdl_grad_trace {
                self.trace_cp_wdl_gradients(fwd, weight, eval_teacher, wdl_target, cp_err, wdl_err);
            }
        }
    }

    /// `--cp-wdl-grad-trace`: two extra, diagnostic-only backward passes, one
    /// with each teacher. Never applied to the weights.
    #[allow(clippy::too_many_arguments)]
    fn trace_cp_wdl_gradients(
        &mut self,
        fwd: &Forward,
        weight: f32,
        eval_teacher: f32,
        wdl_target: f32,
        cp_err: f64,
        wdl_err: f64,
    ) {
        let active_us = &fwd.active_us;
        let active_them = &fwd.active_them;
        let acc_us = &fwd.acc_us;
        let acc_them = &fwd.acc_them;
        let relu_us = &fwd.relu_us;
        let relu_them = &fwd.relu_them;
        let l2_acc = &fwd.l2_acc;
        let relu_l2 = &fwd.relu_l2;
        let score = fwd.score;
        let cp = diagnostic_backward(
            &self.weights,
            l2_acc,
            relu_l2,
            acc_us,
            acc_them,
            relu_us,
            relu_them,
            active_us,
            active_them,
            score - eval_teacher,
            weight,
        );
        let wdl = diagnostic_backward(
            &self.weights,
            l2_acc,
            relu_l2,
            acc_us,
            acc_them,
            relu_us,
            relu_them,
            active_us,
            active_them,
            score - wdl_target,
            weight,
        );
        for o in 0..L2 {
            let gc = cp.d_l2_acc[o] as f64;
            let gw = wdl.d_l2_acc[o] as f64;
            self.l2_cp_dacc_sum[o] += gc;
            self.l2_cp_dacc_sq_sum[o] += gc * gc;
            self.l2_wdl_dacc_sum[o] += gw;
            self.l2_wdl_dacc_sq_sum[o] += gw * gw;
            self.l2_cp_wdl_dot_sum[o] += gc * gw;
            if gc > 0.0 {
                self.l2_cp_dacc_pos_count[o] += 1;
            } else if gc < 0.0 {
                self.l2_cp_dacc_neg_count[o] += 1;
            }
            if gw > 0.0 {
                self.l2_wdl_dacc_pos_count[o] += 1;
            } else if gw < 0.0 {
                self.l2_wdl_dacc_neg_count[o] += 1;
            }
        }
        for j in 0..L1 {
            let gc = cp.d_ft_acc[j] as f64;
            let gw = wdl.d_ft_acc[j] as f64;
            self.ft_cp_dacc_sum[j] += gc;
            self.ft_cp_dacc_sq_sum[j] += gc * gc;
            self.ft_wdl_dacc_sum[j] += gw;
            self.ft_wdl_dacc_sq_sum[j] += gw * gw;
            self.ft_cp_wdl_dot_sum[j] += gc * gw;
            if gc > 0.0 {
                self.ft_cp_dacc_pos_count[j] += 1;
            } else if gc < 0.0 {
                self.ft_cp_dacc_neg_count[j] += 1;
            }
            if gw > 0.0 {
                self.ft_wdl_dacc_pos_count[j] += 1;
            } else if gw < 0.0 {
                self.ft_wdl_dacc_neg_count[j] += 1;
            }
        }
        self.cp_ft_grad_norm_sum += cp.ft_grad_norm;
        self.cp_ft_grad_norm_sum_sq += cp.ft_grad_norm * cp.ft_grad_norm;
        self.wdl_ft_grad_norm_sum += wdl.ft_grad_norm;
        self.wdl_ft_grad_norm_sum_sq += wdl.ft_grad_norm * wdl.ft_grad_norm;
        self.cp_l2_grad_norm_sum += cp.l2_grad_norm;
        self.cp_l2_grad_norm_sum_sq += cp.l2_grad_norm * cp.l2_grad_norm;
        self.wdl_l2_grad_norm_sum += wdl.l2_grad_norm;
        self.wdl_l2_grad_norm_sum_sq += wdl.l2_grad_norm * wdl.l2_grad_norm;
        self.cp_out_grad_norm_sum += cp.out_grad_norm;
        self.cp_out_grad_norm_sum_sq += cp.out_grad_norm * cp.out_grad_norm;
        self.wdl_out_grad_norm_sum += wdl.out_grad_norm;
        self.wdl_out_grad_norm_sum_sq += wdl.out_grad_norm * wdl.out_grad_norm;

        // Target/prediction/residual/dL-dOutput distributions --
        // explains *why* the gradient-scale fields above differ,
        // not just that they do. Scoped to this same wdl-having
        // subset (not the epoch-wide `eval_teacher_sum`/
        // `output_sum`), so every field is a fair comparison over
        // the identical position set.
        let eval_teacher_f64 = eval_teacher as f64;
        let wdl_target_f64 = wdl_target as f64;
        let score_f64 = score as f64;
        self.cp_target_sum += eval_teacher_f64;
        self.cp_target_sum_sq += eval_teacher_f64 * eval_teacher_f64;
        self.wdl_target_sum += wdl_target_f64;
        self.wdl_target_sum_sq += wdl_target_f64 * wdl_target_f64;
        self.prediction_sum += score_f64;
        self.prediction_sum_sq += score_f64 * score_f64;
        self.cp_residual_sum += cp_err;
        self.cp_residual_sum_sq += cp_err * cp_err;
        self.wdl_residual_sum += wdl_err;
        self.wdl_residual_sum_sq += wdl_err * wdl_err;
        let cp_d_output = cp.d_output as f64;
        let wdl_d_output = wdl.d_output as f64;
        self.cp_d_output_sum += cp_d_output;
        self.cp_d_output_sum_sq += cp_d_output * cp_d_output;
        self.wdl_d_output_sum += wdl_d_output;
        self.wdl_d_output_sum_sq += wdl_d_output * wdl_d_output;
    }

    /// Backward pass through the current weights.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward(
        &mut self,
        fwd: &Forward,
        err: f32,
        weight: f32,
        eval_teacher: f32,
        wdl_target: Option<f32>,
        game_id: u64,
        game_result: GameResult,
    ) -> Gradients {
        let active_us = &fwd.active_us;
        let active_them = &fwd.active_them;
        let acc_us = &fwd.acc_us;
        let acc_them = &fwd.acc_them;
        let relu_us = &fwd.relu_us;
        let relu_them = &fwd.relu_them;
        let l2_acc = &fwd.l2_acc;
        let relu_l2 = &fwd.relu_l2;
        let score = fwd.score;
        // ── Backward pass ─────────────────────────────────────────────────────

        let d_score = weight * 2.0 * err;
        let d_output = d_score / 64.0;

        // Output layer gradients
        let mut d_out = vec![0.0f32; L2];
        for o in 0..L2 {
            d_out[o] = d_output * relu_l2[o];
        }
        let d_out_bias = d_output;

        // Backprop through L2 ClippedReLU
        let mut d_l2_acc = [0.0f32; L2];
        for o in 0..L2 {
            if l2_acc[o] > 0.0 && l2_acc[o] < 127.0 {
                d_l2_acc[o] = d_output * self.weights.out[o];
            }
        }
        // `d_l2_acc[o]` is the gradient of the loss w.r.t. neuron o's own
        // pre-activation -- the per-neuron trace's most direct "which wall
        // is this neuron being pushed toward" signal (see
        // `Trainer::l2_dacc_sum`'s doc comment).
        for o in 0..L2 {
            let g = d_l2_acc[o] as f64;
            self.l2_dacc_sum[o] += g;
            self.l2_dacc_sq_sum[o] += g * g;
            if g > 0.0 {
                self.l2_dacc_pos_count[o] += 1;
            } else if g < 0.0 {
                self.l2_dacc_neg_count[o] += 1;
            }
        }

        // `--sample-grad-trace`: one record per position, up to the
        // requested limit, from the real blended `d_l2_acc` above -- never
        // reorders or otherwise changes what training does, purely reads
        // already-computed forward/backward state (see
        // `Trainer::sample_grad_trace_limit`'s doc comment).
        if self.sample_grad_trace_limit > 0 && self.l2_sample_count <= self.sample_grad_trace_limit
        {
            let cp_d_output = weight * 2.0 * (score - eval_teacher) / 64.0;
            let wdl_d_output = wdl_target.map(|t| weight * 2.0 * (score - t) / 64.0);
            let l2_grad_norm = (d_l2_acc.iter().map(|&x| (x as f64).powi(2)).sum::<f64>()).sqrt();
            let cosine_prev = self
                .sample_grad_prev_d_l2_acc
                .as_ref()
                .map(|prev| diagnostics::vector_cosine_similarity(prev, &d_l2_acc));
            let cosine_running_mean = if self.sample_grad_running_count > 0 {
                Some(diagnostics::vector_cosine_similarity(
                    &self.sample_grad_running_mean_d_l2_acc,
                    &d_l2_acc,
                ))
            } else {
                None
            };
            let l2_gate: Vec<i8> = l2_acc
                .iter()
                .map(|&x| {
                    if x <= 0.0 {
                        -1
                    } else if x >= 127.0 {
                        1
                    } else {
                        0
                    }
                })
                .collect();
            self.sample_grad_records
                .push(diagnostics::SampleGradRecord {
                    game_id,
                    game_result: format!("{game_result:?}"),
                    position_index: self.l2_sample_count,
                    prediction: score,
                    cp_target: eval_teacher,
                    wdl_target,
                    cp_d_output,
                    wdl_d_output,
                    l2_grad_vector: d_l2_acc.to_vec(),
                    l2_grad_norm,
                    cosine_prev,
                    cosine_running_mean,
                    l2_gate,
                });
            self.sample_grad_prev_d_l2_acc = Some(d_l2_acc);
            self.sample_grad_running_count += 1;
            let n = self.sample_grad_running_count as f32;
            for o in 0..L2 {
                self.sample_grad_running_mean_d_l2_acc[o] +=
                    (d_l2_acc[o] - self.sample_grad_running_mean_d_l2_acc[o]) / n;
            }
        }

        // L2 weight gradients and propagate to FT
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
                d_relu_us[j] += g * self.weights.l2[base_us + o];
                d_relu_them[j] += g * self.weights.l2[base_them + o];
            }
        }
        d_l2_bias[..L2].copy_from_slice(&d_l2_acc[..L2]);

        // Backprop through FT ClippedReLU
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

        // FT weight gradients (sparse)
        let mut d_ft = vec![0.0f32; INPUT * L1];
        let mut d_bias = vec![0.0f32; L1];

        for feat in active_us {
            let base = feat * L1;
            for j in 0..L1 {
                d_ft[base + j] += d_acc_us[j];
            }
        }
        for feat in active_them {
            let base = feat * L1;
            for j in 0..L1 {
                d_ft[base + j] += d_acc_them[j];
            }
        }
        for j in 0..L1 {
            d_bias[j] = d_acc_us[j] + d_acc_them[j];
        }
        // `d_bias[j]` (the FT bias gradient) is exactly the gradient of the
        // loss w.r.t. neuron j's own pre-activation, summed across both
        // perspectives -- FT's direct counterpart to `d_l2_acc` above.
        for j in 0..L1 {
            let g = d_bias[j] as f64;
            self.ft_dacc_sum[j] += g;
            self.ft_dacc_sq_sum[j] += g * g;
            if g > 0.0 {
                self.ft_dacc_pos_count[j] += 1;
            } else if g < 0.0 {
                self.ft_dacc_neg_count[j] += 1;
            }
        }

        Gradients {
            ft: d_ft,
            ft_bias: d_bias,
            l2: d_l2,
            l2_bias: d_l2_bias,
            out: d_out,
            out_bias: d_out_bias,
            acc_us: d_acc_us,
            acc_them: d_acc_them,
        }
    }

    /// Records gradient norms and applies the per-layer and global clipping.
    pub(super) fn clip_gradients(
        &mut self,
        grads: &mut Gradients,
        active_us: usize,
        active_them: usize,
    ) -> GradientNorms {
        let Gradients {
            ft: d_ft,
            ft_bias: d_bias,
            l2: d_l2,
            l2_bias: d_l2_bias,
            out: d_out,
            out_bias: d_out_bias,
            acc_us: d_acc_us,
            acc_them: d_acc_them,
        } = grads;
        // ── Gradient-norm diagnostics ────────────────────────────────────────
        // Diagnostic-only, computed from the gradients above without altering
        // them. `d_ft`'s only nonzero entries are the rows touched by
        // `active_us`/`active_them`, and `d_ft[base+j] == d_acc_us[j]` (or
        // `d_acc_them[j]`) for every touched row of that side -- so its
        // squared-norm contribution is exactly `active_us * Σ
        // d_acc_us[j]²` plus the `active_them` term, without a second pass
        // over the full `INPUT*L1`-length array.
        //
        // ponytail: this slightly over-counts in the (architecture-rare)
        // case where the same feature index appears in both `active_us` and
        // `active_them`, since that row's true `d_ft` value is their sum,
        // not two independent entries -- acceptable for a monitoring metric.
        let d_acc_us_sq: f64 = d_acc_us.iter().map(|&x| (x as f64).powi(2)).sum();
        let d_acc_them_sq: f64 = d_acc_them.iter().map(|&x| (x as f64).powi(2)).sum();
        let d_bias_sq: f64 = d_bias.iter().map(|&x| (x as f64).powi(2)).sum();
        let ft_grad_sq =
            d_acc_us_sq * active_us as f64 + d_acc_them_sq * active_them as f64 + d_bias_sq;
        let l2_grad_sq: f64 = d_l2.iter().map(|&x| (x as f64).powi(2)).sum::<f64>()
            + d_l2_bias.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
        let out_grad_sq: f64 =
            d_out.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() + (*d_out_bias as f64).powi(2);

        let ft_grad_norm = ft_grad_sq.sqrt();
        let l2_grad_norm = l2_grad_sq.sqrt();
        let out_grad_norm = out_grad_sq.sqrt();
        self.ft_grad_norm_sum += ft_grad_norm;
        self.ft_grad_norm_sum_sq += ft_grad_norm * ft_grad_norm;
        self.l2_grad_norm_sum += l2_grad_norm;
        self.l2_grad_norm_sum_sq += l2_grad_norm * l2_grad_norm;
        self.out_grad_norm_sum += out_grad_norm;
        self.out_grad_norm_sum_sq += out_grad_norm * out_grad_norm;
        self.out_grad_norm_values.push(out_grad_norm as f32);
        let global_grad_norm = (ft_grad_sq + l2_grad_sq + out_grad_sq).sqrt();
        self.global_grad_norm_values.push(global_grad_norm as f32);

        // ── Per-layer gradient clipping (optional) ───────────────────────────
        // Each layer's gradient is compared against *its own* norm and *its
        // own* threshold, independent of the other layers -- unlike the
        // global-norm clipping below, setting only `out_clip_norm` leaves
        // FT/L2 completely untouched (a real single-variable change). Applied
        // before the diagnostics-vs-clip ordering matters the same way as
        // global clipping: the sums/percentiles above already captured the
        // unclipped norms, so this can't retroactively change what a
        // threshold-selection read from this run's own output.
        if let Some(clip_norm) = self.ft_clip_norm {
            let clip_norm = clip_norm as f64;
            if ft_grad_norm > clip_norm {
                self.ft_clip_count += 1;
                let scale = (clip_norm / ft_grad_norm) as f32;
                d_ft.iter_mut().for_each(|x| *x *= scale);
                d_bias.iter_mut().for_each(|x| *x *= scale);
            }
        }
        if let Some(clip_norm) = self.l2_clip_norm {
            let clip_norm = clip_norm as f64;
            if l2_grad_norm > clip_norm {
                self.l2_clip_count += 1;
                let scale = (clip_norm / l2_grad_norm) as f32;
                d_l2.iter_mut().for_each(|x| *x *= scale);
                d_l2_bias.iter_mut().for_each(|x| *x *= scale);
            }
        }
        let mut out_grad_norm_after = out_grad_norm;
        if let Some(clip_norm) = self.out_clip_norm {
            let clip_norm = clip_norm as f64;
            if out_grad_norm > clip_norm {
                self.out_clip_count += 1;
                let scale = (clip_norm / out_grad_norm) as f32;
                d_out.iter_mut().for_each(|x| *x *= scale);
                *d_out_bias *= scale;
                out_grad_norm_after = clip_norm;
            }
        }
        self.out_grad_norm_after_sum += out_grad_norm_after;
        self.out_grad_norm_after_sum_sq += out_grad_norm_after * out_grad_norm_after;

        // ── Global gradient clipping (optional) ──────────────────────────────
        // Global-norm clipping: if the whole-network gradient norm exceeds
        // `grad_clip_norm`, scale every layer's gradient down by the same
        // factor (direction preserved, only magnitude reduced). Applied
        // after the diagnostics above capture the unclipped norm, so
        // `global_grad_norm_p95`/`p99` always describe the natural
        // distribution a threshold should be chosen from, not a value
        // that's already been clamped by whatever threshold is active.
        // Independent of the per-layer clipping above -- if both are set,
        // this acts on whatever the per-layer step already produced (an
        // untested combination; the 2026-07 experiments use exactly one
        // clipping mechanism at a time).
        if let Some(clip_norm) = self.grad_clip_norm {
            let clip_norm = clip_norm as f64;
            if global_grad_norm > clip_norm {
                self.grad_clip_count += 1;
                let scale = (clip_norm / global_grad_norm) as f32;
                d_ft.iter_mut().for_each(|x| *x *= scale);
                d_bias.iter_mut().for_each(|x| *x *= scale);
                d_l2.iter_mut().for_each(|x| *x *= scale);
                d_l2_bias.iter_mut().for_each(|x| *x *= scale);
                d_out.iter_mut().for_each(|x| *x *= scale);
                *d_out_bias *= scale;
            }
        }

        GradientNorms {
            ft: ft_grad_norm,
            l2: l2_grad_norm,
        }
    }

    /// `--diagnostic-conflict-mask` and the rate-matched control: drop this
    /// position's update for the targeted layers, and track both groups.
    pub(super) fn mask_conflicting_position(
        &mut self,
        fwd: &Forward,
        grads: &mut Gradients,
        eval_teacher: f32,
        wdl_target: Option<f32>,
        norms: &GradientNorms,
    ) {
        let acc_us = &fwd.acc_us;
        let acc_them = &fwd.acc_them;
        let l2_acc = &fwd.l2_acc;
        let score = fwd.score;
        let Gradients {
            ft: d_ft,
            ft_bias: d_bias,
            l2: d_l2,
            l2_bias: d_l2_bias,
            ..
        } = grads;
        let ft_grad_norm = norms.ft;
        let l2_grad_norm = norms.l2;
        // `--diagnostic-conflict-mask`/`--diagnostic-rate-matched-mask-*`:
        // stop the targeted layer(s)' update for this position only, either
        // because the prediction sits between the two teachers (real
        // signal) or because a seeded, conflict-independent draw selected
        // this position (rate-matched control) -- see `ConflictMaskLayer`'s
        // and `Trainer::rate_matched_should_mask`'s doc comments. Tracked
        // per group (conflict / non-conflict) regardless of which
        // mechanism (if any) is actually active this run, so the analysis
        // can confirm the masked positions are the dangerous ones -- not
        // just wherever the RNG happened to land.
        let eligible = wdl_target.is_some();
        if eligible {
            let wdl_target = wdl_target.expect("eligible checked wdl_target.is_some()");
            let cp_residual = (score - eval_teacher) as f64;
            let wdl_residual = (score - wdl_target) as f64;
            let is_conflict = cp_residual * wdl_residual < 0.0;

            let (mask_ft, mask_l2) = match self.diagnostic_conflict_mask {
                Some(ConflictMaskLayer::Ft) => (is_conflict, false),
                Some(ConflictMaskLayer::FtAndL2) => (is_conflict, is_conflict),
                None if self.diagnostic_rate_matched_mask_count > 0 => {
                    (self.rate_matched_should_mask(), false)
                }
                None => (false, false),
            };

            let dead_before_ft = acc_us
                .iter()
                .chain(acc_them.iter())
                .filter(|&&x| x.clamp(0.0, 127.0) == 0.0)
                .count() as u64;
            let dead_before_l2 = l2_acc.iter().filter(|&&x| x <= 0.0).count() as u64;

            let group = if is_conflict {
                &mut self.conflict_group
            } else {
                &mut self.nonconflict_group
            };
            group.count += 1;
            group.cp_residual_abs_sum += cp_residual.abs();
            group.cp_residual_abs_sq_sum += cp_residual * cp_residual;
            group.wdl_residual_abs_sum += wdl_residual.abs();
            group.wdl_residual_abs_sq_sum += wdl_residual * wdl_residual;
            group.ft_grad_norm_sum += ft_grad_norm;
            group.ft_grad_norm_sq_sum += ft_grad_norm * ft_grad_norm;
            group.l2_grad_norm_sum += l2_grad_norm;
            group.l2_grad_norm_sq_sum += l2_grad_norm * l2_grad_norm;

            if mask_ft {
                d_ft.iter_mut().for_each(|x| *x = 0.0);
                d_bias.iter_mut().for_each(|x| *x = 0.0);
            }
            if mask_l2 {
                d_l2.iter_mut().for_each(|x| *x = 0.0);
                d_l2_bias.iter_mut().for_each(|x| *x = 0.0);
            }
            if mask_ft || mask_l2 {
                self.masked_position_count += 1;
            }
            self.pending_conflict_dead_before = Some((is_conflict, dead_before_ft, dead_before_l2));
        } else {
            self.pending_conflict_dead_before = None;
        }
    }

    /// Adam update of the unfrozen layers, with the shadow trace and the
    /// diagnostics that compare the weights before and after it.
    pub(super) fn apply_update(
        &mut self,
        board: &Board,
        fwd: &Forward,
        grads: Gradients,
        weight: f32,
        eval_teacher: f32,
        wdl_target: Option<f32>,
    ) {
        let active_us = &fwd.active_us;
        let active_them = &fwd.active_them;
        let acc_us = &fwd.acc_us;
        let acc_them = &fwd.acc_them;
        let relu_us = &fwd.relu_us;
        let relu_them = &fwd.relu_them;
        let l2_acc = &fwd.l2_acc;
        let score = fwd.score;
        let Gradients {
            ft: mut d_ft,
            ft_bias: mut d_bias,
            l2: mut d_l2,
            l2_bias: mut d_l2_bias,
            out: mut d_out,
            out_bias: d_out_bias,
            ..
        } = grads;
        // ── Adam update ───────────────────────────────────────────────────────

        self.weights.step += 1;
        let t = self.weights.step;
        let lr = self.lr;

        // `--diagnostic-shadow-trace-from-position`/`-until-position`:
        // branch CP-only/WDL-only/Blended one-step counterfactual FT+L2
        // updates from this exact pre-update anchor (`self.weights`, read
        // here before any Adam call below mutates it), evaluate each on the
        // fixed probe set, and stash the result to finalize once the real
        // update below has actually run (see `ShadowTracePending`'s doc
        // comment). `d_ft`/`d_bias`/`d_l2`/`d_l2_bias` (the real,
        // already clip-adjusted gradient) are read by value/copy only --
        // the real Adam calls below still consume their own untouched
        // buffers, this never perturbs training.
        let shadow_trace_active = !self.diagnostic_shadow_trace_probe_boards.is_empty()
            && self.l2_sample_count >= self.diagnostic_shadow_trace_from_position
            && self.l2_sample_count <= self.diagnostic_shadow_trace_until_position
            && wdl_target.is_some();
        let shadow_pending = shadow_trace_active.then(|| {
            compute_shadow_trace(
                &self.weights,
                l2_acc,
                relu_us,
                relu_them,
                acc_us,
                acc_them,
                active_us,
                active_them,
                score,
                eval_teacher,
                wdl_target.expect("shadow_trace_active checked wdl_target.is_some()"),
                weight,
                self.diagnostic_shadow_trace_wdl_lambda,
                lr,
                t,
                &d_ft,
                &d_bias,
                &d_l2,
                &d_l2_bias,
                &self.diagnostic_shadow_trace_probe_boards,
                self.l2_sample_count,
            )
        });

        // Freeze gates (diagnostic only, `--diagnostic-freeze-layer`). A
        // frozen layer's params *and* Adam `m`/`v` are left completely
        // untouched this position -- the gradients above (`d_ft`/`d_l2`/
        // `d_out` etc.) were already fully computed through this layer's
        // *current* (frozen) weight values by the ordinary backward pass,
        // so this only discards that layer's own parameter update; it does
        // not cut the gradient path to upstream/downstream layers (see
        // `diagnostic_freeze_layer`'s doc comment -- this is deliberately
        // not stop-gradient).
        let freeze_active = self.diagnostic_freeze_layer.is_some()
            && self.l2_sample_count >= self.diagnostic_freeze_from_position
            && self.l2_sample_count <= self.diagnostic_freeze_until_position;
        let ft_targeted = freeze_active && self.diagnostic_freeze_layer == Some(FreezeLayer::Ft);
        let ft_frozen = ft_targeted && !self.ft_periodic_active_phase() && !self.ft_reactivated();
        let l2_frozen = freeze_active && self.diagnostic_freeze_layer == Some(FreezeLayer::L2);
        let out_frozen = freeze_active && self.diagnostic_freeze_layer == Some(FreezeLayer::Out);

        let (ft_update_sq, ft_bias_update_sq) = if ft_frozen {
            d_bias.iter_mut().for_each(|x| *x = 0.0);
            (0.0, 0.0)
        } else {
            let ft_update_sq = adam_update_slice(
                &mut self.weights.ft,
                &mut self.weights.ft_m,
                &mut self.weights.ft_v,
                &mut d_ft,
                lr,
                t,
            );
            let ft_bias_update_sq = adam_update_slice(
                &mut self.weights.ft_bias,
                &mut self.weights.bias_m,
                &mut self.weights.bias_v,
                &mut d_bias,
                lr,
                t,
            );
            (ft_update_sq, ft_bias_update_sq)
        };
        // `d_bias` now holds each FT neuron's own applied bias delta (see
        // `adam_update_slice`'s doc comment) -- exactly the per-neuron
        // trace's update-norm signal (`Trainer::ft_bias_update_sq_sum`).
        // Zeroed above when frozen, so this correctly records "no update
        // applied" rather than the discarded raw gradient.
        for j in 0..L1 {
            self.ft_bias_update_sq_sum[j] += (d_bias[j] as f64).powi(2);
        }
        let (l2_update_sq, l2_bias_update_sq) = if l2_frozen {
            d_l2_bias.iter_mut().for_each(|x| *x = 0.0);
            (0.0, 0.0)
        } else {
            let l2_update_sq = adam_update_slice(
                &mut self.weights.l2,
                &mut self.weights.l2_m,
                &mut self.weights.l2_v,
                &mut d_l2,
                lr,
                t,
            );
            let l2_bias_update_sq = adam_update_slice(
                &mut self.weights.l2_bias,
                &mut self.weights.l2bias_m,
                &mut self.weights.l2bias_v,
                &mut d_l2_bias,
                lr,
                t,
            );
            (l2_update_sq, l2_bias_update_sq)
        };
        for o in 0..L2 {
            self.l2_bias_update_sq_sum[o] += (d_l2_bias[o] as f64).powi(2);
        }

        // Finalize the shadow trace's correctness guard now that the real
        // FT+L2 Adam updates above have actually run: the Blend branch was
        // built from a clone of the same pre-update anchor plus a copy of
        // this exact position's real gradient, so it must reproduce
        // `self.weights.ft`/`l2` bit-for-bit. A mismatch means the shadow
        // mechanism itself is broken (wrong scaling, wrong `t`, or a stale
        // anchor) -- not a finding about CP/WDL interaction -- so this
        // panics rather than silently recording a bad sample.
        if let Some(mut pending) = shadow_pending {
            pending.record.blend_matches_real_ft = self.weights.ft == pending.shadow_blend_ft
                && self.weights.ft_bias == pending.shadow_blend_ft_bias;
            pending.record.blend_matches_real_l2 = self.weights.l2 == pending.shadow_blend_l2
                && self.weights.l2_bias == pending.shadow_blend_l2_bias;
            assert!(
                pending.record.blend_matches_real_ft && pending.record.blend_matches_real_l2,
                "shadow trace: Blend branch diverged from the real applied update at position {}",
                pending.record.position_index
            );
            self.shadow_trace_records.push(pending.record);
        }

        // Finalize `--diagnostic-conflict-mask`'s "new dead" tracking now
        // that the real FT+L2 Adam updates above have actually run (masked
        // or not): re-evaluate this same board's own dead-unit state under
        // the post-update weights and compare against the pre-update state
        // captured earlier this call.
        if let Some((is_conflict, dead_before_ft, dead_before_l2)) =
            self.pending_conflict_dead_before.take()
        {
            let dead_after_ft = ft_dead_count(&self.weights.ft, &self.weights.ft_bias, board);
            let dead_after_l2 = l2_state_for_board(
                &self.weights.ft,
                &self.weights.ft_bias,
                &self.weights.l2,
                &self.weights.l2_bias,
                board,
            )
            .0 as u64;
            let group = if is_conflict {
                &mut self.conflict_group
            } else {
                &mut self.nonconflict_group
            };
            group.new_dead_ft_sum += dead_after_ft.saturating_sub(dead_before_ft);
            group.new_dead_l2_sum += dead_after_l2.saturating_sub(dead_before_l2);
        }

        let (out_update_sq, out_bias_delta) = if out_frozen {
            (0.0, 0.0f32)
        } else {
            let out_update_sq = adam_update_slice(
                &mut self.weights.out,
                &mut self.weights.out_m,
                &mut self.weights.out_v,
                &mut d_out,
                lr,
                t,
            );
            let out_bias_delta = adam_update_scalar(
                &mut self.weights.out_bias,
                &mut self.weights.obias_m,
                &mut self.weights.obias_v,
                d_out_bias,
                lr,
                t,
            );
            (out_update_sq, out_bias_delta)
        };

        // Diagnostic-only: the applied update norm per layer, as opposed to
        // the gradient norm captured above -- see the `Trainer` field docs
        // for why these can diverge under Adam.
        let ft_update_norm = (ft_update_sq + ft_bias_update_sq).sqrt();
        let l2_update_norm = (l2_update_sq + l2_bias_update_sq).sqrt();
        let out_update_norm = (out_update_sq + (out_bias_delta as f64).powi(2)).sqrt();
        self.ft_update_norm_sum += ft_update_norm;
        self.ft_update_norm_sum_sq += ft_update_norm * ft_update_norm;
        self.l2_update_norm_sum += l2_update_norm;
        self.l2_update_norm_sum_sq += l2_update_norm * l2_update_norm;
        self.out_update_norm_sum += out_update_norm;
        self.out_update_norm_sum_sq += out_update_norm * out_update_norm;
    }
}
