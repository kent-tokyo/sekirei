---------------------------- MODULE LazySmpAbort ----------------------------
(* The stop flag and invocation lock of LazySmpSearcher                      *)
(* (crates/sekirei-core/src/lazy_smp.rs), driven like the CSA client         *)
(* (crates/sekirei-csa/src/protocol.rs, protocol/ponder.rs): ponder on the   *)
(* opponent's time, stop it, then search our own move on the same searcher.  *)
EXTENDS Naturals

CONSTANTS Rounds,        \* number of our moves to play
          ResetForMove   \* FALSE drops the reset before our search (PR #346)

VARIABLES abort,    \* external_abort
          active,   \* search_active: "none", "ponder" or "move"
          main,     \* program counter of the CSA thread
          ponder,   \* program counter of the ponder thread
          round, stopped \* stopped: TRUE if our search was cut by a stale flag

vars == <<abort, active, main, ponder, round, stopped>>

Init == /\ abort = FALSE /\ active = "none" /\ main = "startPonder"
        /\ ponder = "none" /\ round = 0 /\ stopped = FALSE

\* reset_abort_flag(): while a search owns the lock, request a stop and wait.
\* Taking the lock and storing FALSE is one step: nobody else can observe the
\* lock in between (only the same thread takes it for a lifecycle mutation).
ResetFlag(next) ==
    IF active = "none"
    THEN /\ abort' = FALSE /\ main' = next /\ UNCHANGED active
    ELSE /\ abort' = TRUE /\ UNCHANGED <<active, main>>

StartPonder ==
    /\ main = "startPonder" /\ ResetFlag("spawnPonder")
    /\ UNCHANGED <<ponder, round, stopped>>

SpawnPonder ==
    /\ main = "spawnPonder" /\ ponder' = "waiting" /\ main' = "opponent"
    /\ UNCHANGED <<abort, active, round, stopped>>

\* The opponent moves; Drop for Ponder sets the flag and joins.
DropPonder ==
    /\ main = "opponent" /\ abort' = TRUE /\ main' = "joinPonder"
    /\ UNCHANGED <<active, ponder, round, stopped>>

JoinPonder ==
    /\ main = "joinPonder" /\ ponder = "done" /\ ponder' = "none"
    /\ main' = IF ResetForMove THEN "resetMove" ELSE "lockMove"
    /\ UNCHANGED <<abort, active, round, stopped>>

ResetMove ==
    /\ main = "resetMove" /\ ResetFlag("lockMove")
    /\ UNCHANGED <<ponder, round, stopped>>

LockMove ==
    /\ main = "lockMove" /\ active = "none" /\ active' = "move"
    /\ main' = "searching" /\ stopped' = abort
    /\ UNCHANGED <<abort, ponder, round>>

\* The main worker finishes on its own time budget, or sees the flag; with
\* LAZY_MAIN_STOPS it leaves the flag set for the helpers.
FinishMove ==
    /\ main = "searching" /\ abort' = TRUE /\ active' = "none"
    /\ round' = round + 1
    /\ main' = IF round' < Rounds THEN "startPonder" ELSE "over"
    /\ UNCHANGED <<ponder, stopped>>

PonderLock ==
    /\ ponder = "waiting" /\ active = "none" /\ active' = "ponder"
    /\ ponder' = "searching" /\ UNCHANGED <<abort, main, round, stopped>>

\* A ponder search has no time limit: it ends only on the stop flag.
PonderFinish ==
    /\ ponder = "searching" /\ abort /\ active' = "none" /\ ponder' = "done"
    /\ UNCHANGED <<abort, main, round, stopped>>

Over == main = "over" /\ UNCHANGED vars

Next == StartPonder \/ SpawnPonder \/ DropPonder \/ JoinPonder \/ ResetMove
        \/ LockMove \/ FinishMove \/ PonderLock \/ PonderFinish \/ Over

Spec == Init /\ [][Next]_vars /\ WF_vars(Next) /\ WF_vars(PonderLock)
        /\ WF_vars(PonderFinish)

\* Our own search never starts with a stop left over from the previous one.
NoStaleStop == ~stopped
\* Two searches never run on the searcher at once.
Exclusive == ~(main = "searching" /\ ponder = "searching")
\* A dropped ponder always stops, and the game always finishes.
PonderStops == (main = "joinPonder") ~> (ponder = "none")
GameEnds == <>(main = "over")
=============================================================================
