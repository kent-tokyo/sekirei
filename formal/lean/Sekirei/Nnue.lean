/-
The integer arithmetic of `crates/sekirei-nnue/src/halfkp.rs`.
-/
import Std.Tactic.BVDecide

namespace Sekirei.Nnue

/-! ## Accumulator updates

`i16` with wrapping addition is `BitVec 16`; a lane of each column is one value. -/

/-- `capture_piece`: one pass for the two removals and two additions. -/
def capture (a old cap held new : BitVec 16) : BitVec 16 := a - old - cap + held + new

/-- `undo_capture_piece`, with the columns named as `capture` used them. -/
def undoCapture (a old cap held new : BitVec 16) : BitVec 16 := a - new + old + cap - held

/-- Undoing a capture restores the lane exactly, whatever overflowed. -/
theorem undo_capture (a old cap held new : BitVec 16) :
    undoCapture (capture a old cap held new) old cap held new = a := by
  unfold undoCapture capture; bv_decide

/-- The fused pass equals the four separate updates. -/
theorem capture_is_four_updates (a old cap held new : BitVec 16) :
    capture a old cap held new = (((a - old) - cap) + held) + new := by
  unfold capture; rfl

/-- `move_piece` and its reverse. -/
theorem undo_move (a old new : BitVec 16) : ((a - old + new) - new) + old = a := by
  bv_decide

/-! ## Dense layers

A layer's output is `bias + Σ w * x` with `w` an `i8` and `x` clipped to
`0..=127`, over at most `inputs` terms. -/

/-- `MAX_BIAS` for a transformer of `halfDims` outputs. -/
def maxBias (halfDims : Nat) : Nat := 2 ^ 31 - 1 - 128 * 127 * 2 * halfDims

structure Term where
  w : Int
  x : Int
  hw : -128 ≤ w ∧ w ≤ 127
  hx : 0 ≤ x ∧ x ≤ 127

def total (terms : List Term) : Int := (terms.map fun t => t.w * t.x).sum

theorem term_bound (t : Term) : -(128 * 127) ≤ t.w * t.x ∧ t.w * t.x ≤ 128 * 127 := by
  obtain ⟨w, x, ⟨hw₁, hw₂⟩, ⟨hx₁, hx₂⟩⟩ := t
  have hi : w * x ≤ 127 * x := Int.mul_le_mul_of_nonneg_right hw₂ hx₁
  have lo : -128 * x ≤ w * x := Int.mul_le_mul_of_nonneg_right hw₁ hx₁
  constructor <;> simp only <;> omega

theorem total_bound (terms : List Term) :
    -(128 * 127 * (terms.length : Int)) ≤ total terms ∧
      total terms ≤ 128 * 127 * (terms.length : Int) := by
  induction terms with
  | nil => simp [total]
  | cons t rest ih =>
    have h := term_bound t
    simp only [total, List.map_cons, List.sum_cons, List.length_cons] at ih ⊢
    omega

/-- With an accepted bias, the sum of any selection of a layer's terms (so
every partial sum, in any order) is a valid `i32`. -/
theorem layer_sum_fits (halfDims : Nat) (hd : halfDims ≤ 512) (bias : Int)
    (hb : -(maxBias halfDims : Int) ≤ bias ∧ bias ≤ maxBias halfDims)
    (terms : List Term) (hn : terms.length ≤ 2 * halfDims) :
    -(2 ^ 31 : Int) ≤ bias + total terms ∧ bias + total terms ≤ 2 ^ 31 - 1 := by
  have h := total_bound terms
  have hm : (maxBias halfDims : Int) = 2 ^ 31 - 1 - 128 * 127 * 2 * (halfDims : Int) := by
    unfold maxBias; omega
  omega

/-! ## Static score

`evaluate_halfkp` divides the raw output by `FV_SCALE` and clamps it. -/

def score (raw : Int) (scale : Int) : Int := max (-30000) (min (raw.tdiv scale) 30000)

/-- No network output reaches the mate range (`MATE_SCORE - 1000`). -/
theorem score_is_never_a_mate (raw scale : Int) :
    -(900000 - 1000) < score raw scale ∧ score raw scale < 900000 - 1000 := by
  unfold score; omega

end Sekirei.Nnue
