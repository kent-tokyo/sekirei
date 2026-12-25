/-
The transposition-table data word of `crates/sekirei-core/src/tt.rs`.
-/
import Std.Tactic.BVDecide

namespace Sekirei.Tt

/-- A move as `pack` sees it. `from` is 0..80 on the board, 81 for a drop. -/
structure Move where
  to : BitVec 7
  from_ : BitVec 7
  promote : BitVec 1
  kind : BitVec 4
  deriving DecidableEq, Repr

def fromDrop : BitVec 7 := 81

def moveWord (to from_ : BitVec 7) (promote : BitVec 1) (kind : BitVec 4) : BitVec 64 :=
  (to.zeroExtend 64 <<< 16) ||| (from_.zeroExtend 64 <<< 9) |||
  (promote.zeroExtend 64 <<< 8) ||| (kind.zeroExtend 64 <<< 4)

/-- `pack`. `score` is the `i32` as bits; only its low 31 bits are stored. -/
def pack (score : BitVec 32) (depth : BitVec 7) (bound : BitVec 2)
    (to from_ : BitVec 7) (promote : BitVec 1) (kind : BitVec 4) : BitVec 64 :=
  ((score &&& 0x7FFFFFFF).zeroExtend 64 <<< 32) ||| (depth.zeroExtend 64 <<< 25) |||
  (bound.zeroExtend 64 <<< 23) ||| moveWord to from_ promote kind

/-- The score field of `unpack`: shift the PV flag out, then sign-extend. -/
def score (d : BitVec 64) : BitVec 32 :=
  ((d >>> 32).truncate 32 <<< 1).sshiftRight 1

def depth (d : BitVec 64) : BitVec 7 := (d >>> 25).truncate 7
def bound (d : BitVec 64) : BitVec 2 := (d >>> 23).truncate 2
def toSq (d : BitVec 64) : BitVec 7 := (d >>> 16).truncate 7
def fromSq (d : BitVec 64) : BitVec 7 := (d >>> 9).truncate 7
def promote (d : BitVec 64) : BitVec 1 := (d >>> 8).truncate 1
def kind (d : BitVec 64) : BitVec 4 := (d >>> 4).truncate 4

def pvBit : BitVec 64 := 0x8000000000000000
def genMask : BitVec 64 := 0xF
def moveBits : BitVec 64 := 0x7FFFF0

/-- Scores that fit the 31-bit signed field. -/
def ScoreFits (s : BitVec 32) : Prop :=
  s.sshiftRight 30 = 0 ∨ s.sshiftRight 30 = -1

/-- Every field comes back, whatever PV flag and generation are added. -/
theorem fields_round_trip (s : BitVec 32) (dp : BitVec 7) (b : BitVec 2)
    (t f : BitVec 7) (p : BitVec 1) (k : BitVec 4) (pv gen : BitVec 64)
    (hs : ScoreFits s) (hpv : pv = 0 ∨ pv = pvBit) (hgen : gen &&& ~~~genMask = 0) :
    let d := pack s dp b t f p k ||| pv ||| gen
    score d = s ∧ depth d = dp ∧ bound d = b ∧
    toSq d = t ∧ fromSq d = f ∧ promote d = p ∧ kind d = k := by
  simp only [ScoreFits, pvBit, genMask, pack, moveWord, score, depth, bound, toSq,
    fromSq, promote, kind] at *
  bv_decide

/-- `MOVE_BITS` covers exactly the move: keeping them keeps the old move. -/
theorem move_bits_are_the_move (s : BitVec 32) (dp : BitVec 7) (b : BitVec 2)
    (t f : BitVec 7) (p : BitVec 1) (k : BitVec 4) :
    pack s dp b t f p k &&& moveBits = moveWord t f p k := by
  simp only [moveBits, pack, moveWord]
  bv_decide

/-- The word `pack` writes when there is no move. -/
def noMove : BitVec 64 := moveWord 0 fromDrop 0 0

/-- `unpack`'s test for "no move". -/
def readsAsNoMove (d : BitVec 64) : Prop :=
  fromSq d = fromDrop ∧ toSq d = 0 ∧ kind d = 0

/-- A pawn drop on square 0 (9a) is written as the same bits as "no move". -/
theorem pawn_drop_on_9a_is_no_move : moveWord 0 fromDrop 0 0 = noMove := rfl

/-- That drop is the only move (with `promote = false` for drops) that is lost. -/
theorem only_pawn_drop_on_9a_is_lost (m : Move)
    (drop_not_promoted : m.from_ = fromDrop → m.promote = 0) :
    readsAsNoMove (moveWord m.to m.from_ m.promote m.kind) ↔
      m = ⟨0, fromDrop, 0, 0⟩ := by
  obtain ⟨t, f, p, k⟩ := m
  simp only [readsAsNoMove, moveWord, fromSq, toSq, kind, fromDrop, Move.mk.injEq] at *
  constructor
  · intro h
    have hf : f = 81 := by bv_decide
    have hp := drop_not_promoted hf
    refine ⟨by bv_decide, hf, hp, by bv_decide⟩
  · rintro ⟨rfl, rfl, rfl, rfl⟩
    decide

/-- The XOR check: a reader that pairs the key of one write with the data of
another write of the same position rejects the entry unless the data is equal.
Writes of different positions can still match by 64-bit coincidence. -/
theorem torn_read_of_same_position (hash d₁ d₂ : BitVec 64)
    (accepted : (hash ^^^ d₁) ^^^ d₂ = hash) : d₁ = d₂ := by
  bv_decide

end Sekirei.Tt
