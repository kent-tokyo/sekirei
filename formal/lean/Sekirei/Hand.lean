/-
The packed piece counts of `crates/sekirei-core/src/hand.rs`.
-/
import Std.Tactic.BVDecide

namespace Sekirei.Hand

/-- Fu, Kyou, Kei, Gin, Kin, Kaku, Hisha. -/
def shift : Fin 7 → Nat
  | 0 => 0 | 1 => 8 | 2 => 12 | 3 => 16 | 4 => 20 | 5 => 24 | 6 => 28

def mask : Fin 7 → BitVec 32
  | 0 => 0x1f | 1 => 0x7 | 2 => 0x7 | 3 => 0x7 | 4 => 0x7 | 5 => 0x3 | 6 => 0x3

/-- Pieces of each kind in a whole game. -/
def total : Fin 7 → Nat
  | 0 => 18 | 1 => 4 | 2 => 4 | 3 => 4 | 4 => 4 | 5 => 2 | 6 => 2

def get (c : BitVec 32) (k : Fin 7) : BitVec 32 := (c >>> shift k) &&& mask k
def add (c : BitVec 32) (k : Fin 7) : BitVec 32 := c + (1 <<< shift k)
def remove (c : BitVec 32) (k : Fin 7) : BitVec 32 := c - (1 <<< shift k)

/-- Every count that can occur in a game fits its field. -/
theorem totals_fit (k : Fin 7) : total k ≤ (mask k).toNat := by
  revert k; decide

/-- Adding a piece below the field maximum changes that count only. -/
theorem add_changes_one_field (c : BitVec 32) (k j : Fin 7) (room : get c k < mask k) :
    get (add c k) j = if j = k then get c j + 1 else get c j := by
  match k, j with
  | 0, 0 | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5 | 0, 6
  | 1, 0 | 1, 1 | 1, 2 | 1, 3 | 1, 4 | 1, 5 | 1, 6
  | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4 | 2, 5 | 2, 6
  | 3, 0 | 3, 1 | 3, 2 | 3, 3 | 3, 4 | 3, 5 | 3, 6
  | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 4 | 4, 5 | 4, 6
  | 5, 0 | 5, 1 | 5, 2 | 5, 3 | 5, 4 | 5, 5 | 5, 6
  | 6, 0 | 6, 1 | 6, 2 | 6, 3 | 6, 4 | 6, 5 | 6, 6 =>
    simp [get, add, shift, mask] at room ⊢ <;> bv_decide

/-- Removing a held piece changes that count only. -/
theorem remove_changes_one_field (c : BitVec 32) (k j : Fin 7) (held : get c k ≠ 0) :
    get (remove c k) j = if j = k then get c j - 1 else get c j := by
  match k, j with
  | 0, 0 | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5 | 0, 6
  | 1, 0 | 1, 1 | 1, 2 | 1, 3 | 1, 4 | 1, 5 | 1, 6
  | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4 | 2, 5 | 2, 6
  | 3, 0 | 3, 1 | 3, 2 | 3, 3 | 3, 4 | 3, 5 | 3, 6
  | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 4 | 4, 5 | 4, 6
  | 5, 0 | 5, 1 | 5, 2 | 5, 3 | 5, 4 | 5, 5 | 5, 6
  | 6, 0 | 6, 1 | 6, 2 | 6, 3 | 6, 4 | 6, 5 | 6, 6 =>
    simp [get, remove, shift, mask] at held ⊢ <;> bv_decide

/-- Undo restores the word exactly. -/
theorem remove_add (c : BitVec 32) (k : Fin 7) : remove (add c k) k = c := by
  unfold remove add; exact BitVec.add_sub_cancel _ _

theorem add_remove (c : BitVec 32) (k : Fin 7) : add (remove c k) k = c := by
  unfold remove add; exact BitVec.sub_add_cancel _ _

end Sekirei.Hand
