/// Per-epoch learning-rate schedule. `StepHalf` is today's original (and
/// default) behaviour, exposed as a named option instead of a hardcoded
/// formula so it can be compared against alternatives without editing
/// source -- the schedule itself became a suspect once a gated candidate
/// turned out to have been promoted from only 3 of 20 scheduled epochs,
/// at a point `StepHalf` had already decayed the LR to 1/4 of its start
/// (see `tasks/lessons.md`, 2026-07-13 Gate B entry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LrSchedule {
    /// Fixed at `base_lr` (after warmup) for the whole run.
    Constant,
    /// `base_lr * 0.5^(epoch-1)` -- halves every epoch. Matches every
    /// training run before this flag existed.
    StepHalf,
    /// Cosine decay from `base_lr` down to `min_lr`, reaching `min_lr`
    /// exactly at the final epoch.
    Cosine,
}

impl LrSchedule {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "constant" => Some(LrSchedule::Constant),
            "step-half" => Some(LrSchedule::StepHalf),
            "cosine" => Some(LrSchedule::Cosine),
            _ => None,
        }
    }
}

/// Which layer's own Adam update to skip under `--diagnostic-freeze-layer`
/// (see `Trainer::diagnostic_freeze_layer`'s doc comment) -- a causal probe
/// for `docs/experiments/l2_saturation_mechanism_p0.md`'s correlated FT+L2
/// finding, not a training feature. Only one layer at a time is supported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreezeLayer {
    Ft,
    L2,
    Out,
}

impl FreezeLayer {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "ft" => Some(FreezeLayer::Ft),
            "l2" => Some(FreezeLayer::L2),
            "out" => Some(FreezeLayer::Out),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            FreezeLayer::Ft => "ft",
            FreezeLayer::L2 => "l2",
            FreezeLayer::Out => "out",
        }
    }
}

/// Which single component of the blended teacher to replay alone under
/// `--diagnostic-replay-component` (see `Trainer::diagnostic_replay_component`'s
/// doc comment) -- a counterfactual-replay probe for
/// `l2_b5_ft_unit_collapse.md`'s CP/WDL causal decomposition, not a
/// training feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayComponent {
    Cp,
    Wdl,
}

impl ReplayComponent {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "cp" => Some(ReplayComponent::Cp),
            "wdl" => Some(ReplayComponent::Wdl),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ReplayComponent::Cp => "cp",
            ReplayComponent::Wdl => "wdl",
        }
    }
}

/// Which layer(s) `--diagnostic-conflict-mask` stops updating at a
/// teacher-conflict position (see `Trainer::diagnostic_conflict_mask`'s doc
/// comment). Deliberately NOT called "PCGrad" or "projection": the shadow
/// trace (`l2_b5_shadow_trace.md`) already proved `cos(g_cp, g_wdl) ≡ ±1`
/// at every single position (CP and WDL share the whole forward pass and
/// differ only by a scalar residual, so their gradients are always exact
/// scalar multiples of the same vector) -- feeding two collinear vectors
/// into PCGrad's projection formula doesn't trim an orthogonal component,
/// it deletes both to exactly zero. This mechanism computes that same
/// all-or-nothing outcome directly, via the equivalent and far cheaper
/// sign check `(score - eval_teacher) * (score - wdl_target) < 0`, instead
/// of materializing and projecting full gradient vectors that would
/// algebraically cancel anyway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictMaskLayer {
    Ft,
    FtAndL2,
}

impl ConflictMaskLayer {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "ft" => Some(ConflictMaskLayer::Ft),
            "ft-l2" => Some(ConflictMaskLayer::FtAndL2),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ConflictMaskLayer::Ft => "ft",
            ConflictMaskLayer::FtAndL2 => "ft-l2",
        }
    }
}

/// Running sums for one group (teacher-conflict positions, or
/// non-conflict positions) of `--diagnostic-conflict-mask`'s per-position
/// breakdown -- lets the analysis confirm the masked positions are
/// actually the dangerous ones, not an arbitrary subset. `ft_grad_norm`/
/// `l2_grad_norm` are the *pre-mask* gradient norm (what would have been
/// applied absent masking) -- the group's *actual* applied update is
/// already covered by the existing `Trainer::ft_update_norm_sum` (zero at
/// masked positions by construction). `new_dead_ft`/`new_dead_l2` count
/// this position's *own* board crossing into the dead zone from this
/// position's own update, not a fixed external probe set.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConflictGroupStats {
    pub count: u64,
    pub cp_residual_abs_sum: f64,
    pub cp_residual_abs_sq_sum: f64,
    pub wdl_residual_abs_sum: f64,
    pub wdl_residual_abs_sq_sum: f64,
    pub ft_grad_norm_sum: f64,
    pub ft_grad_norm_sq_sum: f64,
    pub l2_grad_norm_sum: f64,
    pub l2_grad_norm_sq_sum: f64,
    pub new_dead_ft_sum: u64,
    pub new_dead_l2_sum: u64,
}

/// Computes the learning rate for `epoch` (1-indexed) against a schedule
/// shaped for `total_epochs`. `total_epochs` is the schedule's *horizon* --
/// how long a run the curve is shaped for -- not necessarily how many
/// epochs the caller actually runs (see `resolve_schedule_epochs`, which
/// callers should use to derive this value from `--epochs`/
/// `--lr-schedule-epochs`). Because this function is pure and never sees
/// "how many epochs will actually run," a short run and a long run that
/// pass the same `total_epochs` always agree epoch-for-epoch on every
/// epoch they share -- there is no way for them to diverge before the
/// point where `total_epochs` itself would have been exceeded.
///
/// The first `warmup_epochs` epochs ramp linearly from 0 to `base_lr`
/// (epoch `warmup_epochs` itself lands exactly on `base_lr`); the chosen
/// `schedule` then governs decay over the remaining epochs. `min_lr` is a
/// floor applied to every schedule, not just `Cosine` -- without it,
/// `StepHalf` decays toward zero forever on a long run (by epoch 20 it's
/// already ~2e-9), which is itself part of what made an early-stopped
/// `StepHalf` checkpoint hard to interpret: was the recipe undertrained,
/// or had the schedule already made epoch 4+ pointless?
pub fn compute_lr(
    schedule: LrSchedule,
    base_lr: f32,
    min_lr: f32,
    epoch: u32,
    total_epochs: u32,
    warmup_epochs: u32,
) -> f32 {
    if warmup_epochs > 0 && epoch <= warmup_epochs {
        return (base_lr * epoch as f32 / warmup_epochs as f32).max(min_lr);
    }
    let e = epoch.saturating_sub(warmup_epochs).max(1);
    let post_total = total_epochs.saturating_sub(warmup_epochs).max(1);
    let lr = match schedule {
        LrSchedule::Constant => base_lr,
        LrSchedule::StepHalf => {
            let exponent = e.saturating_sub(1).min(i32::MAX as u32) as i32;
            base_lr * 0.5_f32.powi(exponent)
        }
        LrSchedule::Cosine => {
            // Denominator is (post_total - 1), not post_total, so the last
            // epoch's progress is exactly 1.0 -- cos(pi) = -1 -> lr = min_lr
            // precisely on the final epoch, not asymptotically close to it.
            let denom = post_total.saturating_sub(1).max(1) as f32;
            let progress = ((e - 1) as f32 / denom).min(1.0);
            min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
        }
    };
    lr.max(min_lr)
}

/// Resolves `--lr-schedule-epochs` against `--epochs`, for reproducing the
/// first N epochs of a longer schedule (e.g. `--epochs 3
/// --lr-schedule-epochs 20` shapes the LR curve for a 20-epoch run but only
/// executes epochs 1-3 of it) without changing today's default behavior.
///
/// `requested = None` means the flag was omitted -- defaults to `epochs`,
/// reproducing the pre-existing behavior exactly (schedule horizon ==
/// actual run length). `epochs == 0` (the `--epochs 0` trick for dumping an
/// untrained checkpoint) is passed straight through with no validation --
/// the epoch loop never runs and `compute_lr` is never called, so no
/// schedule value can be wrong. Otherwise errors rather than silently
/// clamping on:
/// - `schedule_epochs == 0` (a zero-length schedule is meaningless)
/// - `warmup_epochs > schedule_epochs` (warmup would never complete)
/// - `schedule_epochs < epochs` (the run would run past the schedule's
///   horizon, hitting undefined "continue past the end" behavior --
///   `compute_lr` currently just holds at the final epoch's value, but
///   that's almost never the intent, so surface the mistake instead of
///   quietly clamping the run length or the horizon)
pub fn resolve_schedule_epochs(
    epochs: u32,
    requested: Option<u32>,
    warmup_epochs: u32,
) -> Result<u32, String> {
    if epochs == 0 {
        return Ok(requested.unwrap_or(0));
    }
    let schedule_epochs = requested.unwrap_or(epochs);
    if schedule_epochs == 0 {
        return Err("--lr-schedule-epochs must be greater than 0".to_string());
    }
    if warmup_epochs > schedule_epochs {
        return Err(format!(
            "--warmup-epochs ({warmup_epochs}) cannot exceed --lr-schedule-epochs ({schedule_epochs})"
        ));
    }
    if schedule_epochs < epochs {
        return Err(format!(
            "--lr-schedule-epochs ({schedule_epochs}) cannot be less than --epochs ({epochs}) -- \
             use a schedule horizon at least as long as the run, or omit the flag to default it to --epochs"
        ));
    }
    Ok(schedule_epochs)
}

// ---- Deterministic PRNG for weight init (same LCG constants as
// sekirei-match-runner's `Lcg` -- Knuth MMIX) ----
