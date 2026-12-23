/// Number of win-probability buckets used for validation calibration.
pub const CALIBRATION_BUCKETS: usize = 10;

/// Per-game validation accumulator returned by `Trainer::eval_game`,
/// folded across a validation set's games. `cp_mse_sum`/`wdl_loss_sum` are
/// computed against the raw teacher components regardless of the run's own
/// `wdl_lambda` -- the common yardstick that makes `valid_cp_mse` (mean of
/// `cp_mse_sum/count`) comparable across runs trained at different λ,
/// unlike `loss_sum/count` which is only comparable within one λ.
#[derive(Debug, Clone, Copy)]
pub struct ValidStats {
    pub loss_sum: f64,
    pub count: u64,
    pub cp_mse_sum: f64,
    pub wdl_loss_sum: f64,
    pub wdl_count: u64,
    pub output_sum: f64,
    pub output_sum_sq: f64,
    // `mean_std`'s variance formula (sum_sq/n - mean^2) hits catastrophic
    // cancellation near-constant output and its `max(0.0)` guard can round
    // a genuinely non-zero std down to an exact 0.000 -- min/max/range are
    // computed directly with no cancellation, so `range == 0.0` means truly
    // constant output and a small nonzero range means "collapsed but not
    // literally frozen." Identity element for `Add`/fold is (+inf, -inf),
    // not (0.0, 0.0) -- see `Default` below.
    pub output_min: f32,
    pub output_max: f32,
    /// Validation calibration is bucketed by the model's predicted WDL
    /// probability using the same linear mapping as `wdl_target_cp`.
    pub calibration_bucket_count: [u64; CALIBRATION_BUCKETS],
    pub calibration_bucket_predicted_sum: [f64; CALIBRATION_BUCKETS],
    pub calibration_bucket_actual_sum: [f64; CALIBRATION_BUCKETS],
}

impl Default for ValidStats {
    fn default() -> Self {
        ValidStats {
            loss_sum: 0.0,
            count: 0,
            cp_mse_sum: 0.0,
            wdl_loss_sum: 0.0,
            wdl_count: 0,
            output_sum: 0.0,
            output_sum_sq: 0.0,
            output_min: f32::INFINITY,
            output_max: f32::NEG_INFINITY,
            calibration_bucket_count: [0; CALIBRATION_BUCKETS],
            calibration_bucket_predicted_sum: [0.0; CALIBRATION_BUCKETS],
            calibration_bucket_actual_sum: [0.0; CALIBRATION_BUCKETS],
        }
    }
}

impl std::ops::Add for ValidStats {
    type Output = ValidStats;
    fn add(self, other: ValidStats) -> ValidStats {
        let mut calibration_bucket_count = self.calibration_bucket_count;
        let mut calibration_bucket_predicted_sum = self.calibration_bucket_predicted_sum;
        let mut calibration_bucket_actual_sum = self.calibration_bucket_actual_sum;
        for index in 0..CALIBRATION_BUCKETS {
            calibration_bucket_count[index] += other.calibration_bucket_count[index];
            calibration_bucket_predicted_sum[index] +=
                other.calibration_bucket_predicted_sum[index];
            calibration_bucket_actual_sum[index] += other.calibration_bucket_actual_sum[index];
        }
        ValidStats {
            loss_sum: self.loss_sum + other.loss_sum,
            count: self.count + other.count,
            cp_mse_sum: self.cp_mse_sum + other.cp_mse_sum,
            wdl_loss_sum: self.wdl_loss_sum + other.wdl_loss_sum,
            wdl_count: self.wdl_count + other.wdl_count,
            output_sum: self.output_sum + other.output_sum,
            output_sum_sq: self.output_sum_sq + other.output_sum_sq,
            output_min: self.output_min.min(other.output_min),
            output_max: self.output_max.max(other.output_max),
            calibration_bucket_count,
            calibration_bucket_predicted_sum,
            calibration_bucket_actual_sum,
        }
    }
}
