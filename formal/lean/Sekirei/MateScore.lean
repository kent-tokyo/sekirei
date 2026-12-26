/-
Mate scores in the transposition table (`score_to_tt` and `score_from_tt` in
`crates/sekirei-core/src/search.rs`).
-/
namespace Sekirei.MateScore

def mate : Int := 900000
def win (s : Int) : Prop := s > mate - 1000
def loss (s : Int) : Prop := s < -mate + 1000

instance (s : Int) : Decidable (win s) := inferInstanceAs (Decidable (_ > _))
instance (s : Int) : Decidable (loss s) := inferInstanceAs (Decidable (_ < _))

def toTt (score : Int) (ply : Nat) : Int :=
  if win score then score + ply else if loss score then score - ply else score

def fromTt (stored : Int) (ply : Nat) : Int :=
  if win stored then stored - ply else if loss stored then stored + ply else stored

theorem round_trip (s : Int) (ply : Nat) : fromTt (toTt s ply) ply = s := by
  unfold fromTt toTt win loss mate
  repeat' split
  all_goals omega

/-- A win stored at ply `p` and read at ply `q` is re-based to the reader. -/
theorem win_is_rebased (s : Int) (p q : Nat) (h : win s) :
    fromTt (toTt s p) q = s + p - q := by
  unfold win at h
  unfold fromTt toTt
  have hw : win s := h
  have hs : win (s + p) := by unfold win; omega
  simp [hw, hs]

theorem loss_is_rebased (s : Int) (p q : Nat) (h : loss s) :
    fromTt (toTt s p) q = s - p + q := by
  have hw : ¬ win s := by unfold loss win mate at *; omega
  have hn : ¬ win (s - p) := by unfold loss win mate at *; omega
  have hs : loss (s - p) := by unfold loss at *; omega
  simp [fromTt, toTt, hw, h, hn, hs]

theorem ordinary_is_unchanged (s : Int) (p q : Nat) (hw : ¬ win s) (hl : ¬ loss s) :
    fromTt (toTt s p) q = s := by
  simp [fromTt, toTt, hw, hl]

end Sekirei.MateScore
