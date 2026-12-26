/-
Writes inputs and the model's outputs to the files the Rust tests compare with:
`lake exe vectors <directory>`.
-/
import Sekirei.TtPack
import Sekirei.Hand
import Sekirei.TimeBudget
import Sekirei.Nnue
import Sekirei.MateScore

open Sekirei

/-- A fixed linear congruential generator, so the files are reproducible. -/
def next (s : UInt64) : UInt64 := s * 6364136223846793005 + 1442695040888963407

def draw (bound : Nat) : StateM UInt64 Nat := do
  let s ← modifyGet fun s => (next s, next s)
  pure ((s >>> 32).toNat % bound)

def pick (xs : List Nat) (bound : Nat) : StateM UInt64 Nat := do
  if (← draw 2) = 0 then pure (xs.getD (← draw xs.length) 0) else draw bound

/-- `score depth bound to from promote kind word`; `from` 81 is a drop. -/
def ttLine : StateM UInt64 String := do
  let score : Int := (← pick [0, 1, 1000, 900000] 1000000) * (if (← draw 2) = 0 then 1 else -1)
  let depth ← draw 128
  let bound ← draw 3
  let to_ ← pick [0, 80] 81
  let from_ ← pick [0, 80, 81] 82
  let promote ← if from_ = 81 then pure 0 else draw 2
  let kind ← if from_ = 81 then draw 7 else draw 14
  let word := Tt.pack (BitVec.ofInt 32 score) (BitVec.ofNat 7 depth) (BitVec.ofNat 2 bound)
    (BitVec.ofNat 7 to_) (BitVec.ofNat 7 from_) (BitVec.ofNat 1 promote) (BitVec.ofNat 4 kind)
  pure s!"{score} {depth} {bound} {to_} {from_} {promote} {kind} {word.toNat}"

/-- A walk of adds and removes within a game's piece totals:
`op kind word`, `op` 0 = add, 1 = remove, 2 = start an empty hand. -/
def handLines (n : Nat) : StateM UInt64 (List String) := do
  let mut word : BitVec 32 := 0
  let mut out := ["2 0 0"]
  for _ in [0:n] do
    let k : Fin 7 := Fin.ofNat 7 (← pick [0] 7)
    let held := (Hand.get word k).toNat
    let remove := held = Hand.total k || (held > 0 && (← draw 3) = 0)
    word := if remove then Hand.remove word k else Hand.add word k
    out := s!"{if remove then 1 else 0} {k.val} {word.toNat}" :: out
  pure out.reverse

def clockMs : StateM UInt64 Nat :=
  pick [0, 1, 49, 50, 1000, 4999, 5000, 60000, 600000] 2000000

def periodMs : StateM UInt64 Nat := pick [0, 1, 100, 1000, 5000, 10000, 60000] 100000

/-- `clock time inc byo movesToGo overhead percent hard soft` (0 = absent),
`legacy main period fischer budget`, `reserve main inc budget`. -/
def timeLines : StateM UInt64 (List String) := do
  let time ← clockMs
  let inc ← periodMs
  let byo ← periodMs
  let mtg ← pick [0, 1, 30] 80
  let overhead ← pick [0, 200, 1000] 2000
  let percent ← pick [0, 75, 100] 101
  let l := Time.clockLimits time inc byo (if mtg = 0 then none else some mtg) overhead percent
  let fischer ← draw 2
  pure [
    s!"clock {time} {inc} {byo} {mtg} {overhead} {percent} {l.hard} {l.soft.getD 0}",
    s!"legacy {time} {inc} {fischer} {Time.csaLegacy time inc (fischer = 1)}",
    s!"reserve {time} {inc} {Time.csaBankReserve time inc}"]

/-- `score storePly readPly stored read`, over both mate ranges and their edges. -/
def mateLines : List String := Id.run do
  let mut out := []
  for s in [0, 1, 30000, 898999, 899000, 899001, 899995, 900000] do
    for score in [(s : Int), -(s : Int)] do
      for p in [0, 1, 7, 100] do
        for q in [0, 3, 90] do
          let stored := MateScore.toTt score p
          out := s!"{score} {p} {q} {stored} {MateScore.fromTt stored q}" :: out
  pure out.reverse

def main (args : List String) : IO Unit := do
  let dir := args.headD "."
  let write (name : String) (lines : List String) :=
    IO.FS.writeFile s!"{dir}/{name}" (String.intercalate "\n" lines ++ "\n")
  write "tt.txt" ((List.range 400).mapM (fun _ => ttLine) |>.run' 1)
  write "hand.txt" (handLines 600 |>.run' 2)
  write "nnue.txt" [s!"{Nnue.maxBias 256}", s!"{Nnue.maxBias 512}"]
  write "mate.txt" mateLines
  write "time.txt" (((List.range 300).mapM (fun _ => timeLines) |>.run' 3).flatten)
