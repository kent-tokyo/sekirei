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
  let base := if panic then byo else max fromMain fromByo
  let base := max (base - overhead) 50
  let byoSafe := max (byo - overhead) 50
  let hard := max (if byo > 0 then min (satMul base 3 / 2) byoSafe else satMul base 3 / 2) 50
  let hard := if percent > 0 ∧ byo = 0 then min hard (max (effective - overhead) 20) else hard
  { hard, soft := if panic then none else some (satMul base 4 / 5) }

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

/-- In byoyomi the hard limit stays inside the period (or is the 50 ms floor). -/
theorem hard_within_byoyomi (time inc byo overhead percent : Nat) (mtg : Option Nat)
    (hb : byo > 0) :
    (clockLimits time inc byo mtg overhead percent).hard ≤ max (byo - overhead) 50 := by
  have h0 : byo ≠ 0 := by omega
  simp only [clockLimits, hb, h0, and_false, if_false, if_true]
  omega

/-- With `IncrementUsePercent` 0 and no byoyomi, the 50 ms floor can exceed
the whole balance. -/
theorem percent_zero_can_exceed_balance :
    (clockLimits 10 0 0 none 0 0).hard = 75 := by decide

/-- With main time left and byoyomi, the soft limit can be past the hard one. -/
theorem soft_can_exceed_hard_in_byoyomi :
    clockLimits 600000 0 10000 none 0 75 = ⟨10000, some 16000⟩ := by decide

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

end Sekirei.Time
