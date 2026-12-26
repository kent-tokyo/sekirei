/-
The time budgets of `crates/sekirei-core/src/time_budget.rs`, in milliseconds.
`u64` saturating arithmetic is modelled on `Nat` capped at `u64::MAX`.
-/
namespace Sekirei.Time

def cap (n : Nat) : Nat := min n (2 ^ 64 - 1)
def satAdd (a b : Nat) : Nat := cap (a + b)
def satMul (a b : Nat) : Nat := cap (a * b)

structure Limits where
  hard : Nat
  soft : Option Nat
  deriving DecidableEq, Repr

/-- `clock_limits`. -/
def clockLimits (time inc byo : Nat) (movesToGo : Option Nat) (overhead percent : Nat) :
    Limits :=
  let effective := satAdd time inc
  let movesLeft := max (movesToGo.getD 30) 1
  let fromMain :=
    if percent > 0 then satAdd (time / movesLeft) (satMul inc percent / 100)
    else effective / movesLeft
  let fromByo := satMul byo 13 / 20
  let panic := decide (time < 5000 ∧ byo > 0)
  let mainThenByo := decide (byo > 0 ∧ time > 0) && !panic
  let base := if panic then byo
    else if mainThenByo then satAdd fromMain byo
    else max fromMain fromByo
  let base := max (base - overhead) 50
  let byoSafe := max (byo - overhead) 50
  let limit := if mainThenByo then satAdd time byo - overhead else byoSafe
  let hard := max (if byo > 0 then min (satMul base 3 / 2) limit else satMul base 3 / 2) 50
  let hard := if percent > 0 ∧ byo = 0 then min hard (max (effective - overhead) 20) else hard
  let soft := satMul base 4 / 5
  let soft := if mainThenByo then min (max soft byoSafe) hard else soft
  { hard, soft := if panic then none else some soft }

/-- `csa_legacy_budget_ms`. -/
def csaLegacy (main period : Nat) (fischer : Bool) : Nat :=
  let floor := if period > 0 then satMul period 4 / 5 else 500
  let allot := if main > 1000 then min (main / 30) (max (satMul period 3) floor) else 0
  let requested := max (satAdd floor allot) 100
  if fischer then
    let available := satAdd main period
    min requested (available - min (available / 5) 200)
  else requested

/-- `csa_fischer_bank_reserve_budget_ms`. -/
def csaBankReserve (main inc : Nat) : Nat :=
  if inc = 0 then csaLegacy main inc true else
  let available := satAdd main inc
  let reserve := min (max (inc / 5) 200) available
  min (satAdd (inc - reserve) ((main - 60000) / 20)) (available - reserve)

/-- With the default increment share and no byoyomi, the hard limit leaves the
transport overhead on the clock (or is the 20 ms floor). -/
theorem hard_within_fischer_balance (time inc overhead percent : Nat) (mtg : Option Nat)
    (hp : percent > 0) :
    (clockLimits time inc 0 mtg overhead percent).hard ≤
      max (satAdd time inc - overhead) 20 := by
  simp only [clockLimits, hp, true_and, if_true]
  exact Nat.min_le_right _ _

/-- In byoyomi the hard limit stays inside the main time plus one period (or is
the 50 ms floor). -/
theorem hard_within_byoyomi (time inc byo overhead percent : Nat) (mtg : Option Nat)
    (hb : byo > 0) :
    (clockLimits time inc byo mtg overhead percent).hard ≤
      max (max (satAdd time byo - overhead) (byo - overhead)) 50 := by
  have h0 : byo ≠ 0 := by omega
  simp only [clockLimits, hb, h0, and_false, if_false, if_true]
  generalize satMul _ 3 / 2 = x
  split <;> omega

/-- With `IncrementUsePercent` 0 and no byoyomi, the 50 ms floor can exceed
the whole balance. -/
theorem percent_zero_can_exceed_balance :
    (clockLimits 10 0 0 none 0 0).hard = 75 := by decide

/-- With byoyomi, the soft limit is never past the hard one. -/
theorem soft_within_hard_in_byoyomi (time inc byo overhead percent : Nat) (mtg : Option Nat)
    (hb : byo > 0) (s : Nat)
    (hs : (clockLimits time inc byo mtg overhead percent).soft = some s) :
    s ≤ (clockLimits time inc byo mtg overhead percent).hard := by
  simp only [clockLimits] at hs ⊢
  by_cases hp : time < 5000
  · simp [hp, hb] at hs
  · have ht : time > 0 := by omega
    simp only [hp, hb, ht, and_true, gt_iff_lt, decide_true, decide_false,
      Bool.not_false, Bool.and_true, Bool.false_eq_true, if_false, if_true,
      Option.some.injEq] at hs ⊢
    subst hs
    exact Nat.min_le_right _ _

theorem csaLegacy_fischer_within_balance (main period : Nat) :
    csaLegacy main period true ≤ satAdd main period := by
  simp only [csaLegacy, if_true]
  omega

theorem csaBankReserve_within_balance (main inc : Nat) :
    csaBankReserve main inc ≤ satAdd main inc := by
  unfold csaBankReserve
  split
  · next h => subst h; exact csaLegacy_fischer_within_balance main 0
  · simp only []
    omega

/-! ## A whole game

`lag` is what a move costs beyond its hard limit: search overshoot, transport
and the server's rounding up of the consumed time. -/

/-- A Fischer game from our side: `time` is the main time before the increment
of the move about to be played, as in `clock_after_echo`. -/
inductive Fischer (inc overhead percent lag : Nat) : Nat → List Nat → Prop
  | done (time) : Fischer inc overhead percent lag time []
  | move (time used rest) (mtg : Option Nat)
      (within : used ≤ (clockLimits time inc 0 mtg overhead percent).hard + lag)
      (next : Fischer inc overhead percent lag (time + inc - used) rest) :
      Fischer inc overhead percent lag time (used :: rest)

/-- Every move was made within the balance it had. -/
def neverFlags (inc : Nat) : Nat → List Nat → Prop
  | _, [] => True
  | time, used :: rest => used ≤ time + inc ∧ neverFlags inc (time + inc - used) rest

theorem fischer_move (time inc overhead percent lag used : Nat) (mtg : Option Nat)
    (hp : percent > 0) (hlag : lag ≤ overhead) (hinc : lag + 20 ≤ inc)
    (start : overhead + 20 ≤ time + inc)
    (within : used ≤ (clockLimits time inc 0 mtg overhead percent).hard + lag) :
    used ≤ time + inc ∧ overhead + 20 ≤ time + inc - used + inc := by
  have h := hard_within_fischer_balance time inc overhead percent mtg hp
  have hs : satAdd time inc ≤ time + inc := by
    unfold satAdd cap; omega
  omega

/-- With an increment of at least `lag + 20` ms and `lag` covered by the
overhead, a game of any length never runs out of time. -/
theorem fischer_never_flags (inc overhead percent lag : Nat) (hp : percent > 0)
    (hlag : lag ≤ overhead) (hinc : lag + 20 ≤ inc) (time : Nat) (moves : List Nat)
    (start : overhead + 20 ≤ time + inc)
    (game : Fischer inc overhead percent lag time moves) :
    neverFlags inc time moves := by
  induction game with
  | done _ => trivial
  | move time used rest mtg within _ ih =>
    have h := fischer_move time inc overhead percent lag used mtg hp hlag hinc start within
    exact ⟨h.1, ih h.2⟩

/-- In byoyomi every single move fits, whatever main time is left, once the
period covers the overhead plus the 50 ms floor. -/
theorem byoyomi_never_flags (time inc byo overhead percent lag used : Nat)
    (mtg : Option Nat) (hb : overhead + 50 ≤ byo) (hu : byo ≤ 2 ^ 64 - 1)
    (hlag : lag ≤ overhead)
    (within : used ≤ (clockLimits time inc byo mtg overhead percent).hard + lag) :
    used ≤ time + byo := by
  have h := hard_within_byoyomi time inc byo overhead percent mtg (by omega)
  have hs : byo ≤ satAdd time byo ∧ satAdd time byo ≤ time + byo := by
    unfold satAdd cap; omega
  omega

/-- Without an increment no such guarantee exists: the 20 ms floor spends
what is left. -/
theorem sudden_death_can_flag :
    (clockLimits 10 0 0 none 200 75).hard = 20 := by decide

end Sekirei.Time
