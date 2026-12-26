----------------------------- MODULE UsiSession -----------------------------
(* The go / stop / ponderhit / position handling of the USI command loop     *)
(* (crates/sekirei-usi/src/engine.rs and session.rs). One "question" is one    *)
(* `go`; the engine owes it at most one `bestmove`.                          *)
EXTENDS Naturals, FiniteSets

CONSTANTS MaxCommands,      \* commands the GUI may send
          AbortOnGameover,  \* whether `gameover` stops the running search
          CheckGeneration   \* FALSE drops the worker's generation check

NoWorker == [state |-> "none", q |-> 0, ponder |-> FALSE, gen |-> 0]

VARIABLES worker,    \* the single search thread
          abort, gen,
          pc,        \* "idle", or the command waiting for the join
          ponderMode,\* active_ponder
          stored,    \* ponder_result: question it answers, or 0
          q,         \* number of the newest question
          sent,      \* bestmoves sent per question
          owed,      \* questions the GUI is waiting on
          early,     \* a bestmove was sent while pondering or after `position`
          lastCmd, cmds

vars == <<worker, abort, gen, pc, ponderMode, stored, q, sent, owed, early,
          lastCmd, cmds>>

Questions == 1..MaxCommands

Init == /\ worker = NoWorker /\ abort = FALSE /\ gen = 0 /\ pc = "idle"
        /\ ponderMode = FALSE /\ stored = 0 /\ q = 0
        /\ sent = [i \in Questions |-> 0] /\ owed = {} /\ early = FALSE
        /\ lastCmd = "none" /\ cmds = 0

Send(i) == sent' = [sent EXCEPT ![i] = @ + 1]

\* A command is read. Every command that joins does so before acting, so the
\* loop is busy ("join") until the worker has ended.
Read(c) ==
    /\ pc = "idle" /\ cmds < MaxCommands
    /\ cmds' = cmds + 1 /\ lastCmd' = c

Spawn(question, ponder, g) ==
    worker' = [state |-> "running", q |-> question, ponder |-> ponder, gen |-> g]

\* `go` and `go ponder`: abort and join the old search first.
Go(c) ==
    /\ c \in {"go", "goponder"} /\ Read(c)
    /\ pc' = c /\ abort' = TRUE
    /\ UNCHANGED <<worker, gen, ponderMode, stored, q, sent, owed, early>>

\* `position` (and `usinewgame`): invalidate, then abort and join.
Position ==
    /\ Read("position") /\ pc' = "position" /\ abort' = TRUE
    /\ gen' = gen + 1 /\ ponderMode' = FALSE /\ owed' = {}
    /\ UNCHANGED <<worker, stored, q, sent, early>>

Stop ==
    /\ Read("stop") /\ abort' = TRUE
    /\ pc' = IF ponderMode THEN "stopPonder" ELSE "stop"
    /\ owed' = IF ponderMode THEN owed \cup {q} ELSE owed
    /\ UNCHANGED <<worker, gen, ponderMode, stored, q, sent, early>>

PonderHit ==
    /\ ponderMode /\ Read("ponderhit") /\ abort' = TRUE
    /\ pc' = IF worker.state = "done" THEN "hitDone" ELSE "hit"
    /\ owed' = owed \cup {q}
    /\ UNCHANGED <<worker, gen, ponderMode, stored, q, sent, early>>

GameOver ==
    /\ Read("gameover") /\ ponderMode' = FALSE /\ owed' = {}
    /\ IF AbortOnGameover
       THEN /\ abort' = TRUE /\ gen' = gen + 1 /\ pc' = "gameover"
       ELSE UNCHANGED <<abort, gen, pc>>
    /\ UNCHANGED <<worker, stored, q, sent, early>>

\* The join has returned: run the rest of the command.
Joined == pc # "idle" /\ worker.state # "running"

FinishGo ==
    /\ Joined /\ pc \in {"go", "goponder"}
    /\ q' = q + 1 /\ pc' = "idle" /\ stored' = 0 /\ abort' = FALSE
    /\ ponderMode' = (pc = "goponder")
    /\ gen' = gen + 1
    /\ Spawn(q + 1, pc = "goponder", gen + 1)
    /\ owed' = IF pc = "go" THEN owed \cup {q + 1} ELSE owed
    /\ UNCHANGED <<sent, early, lastCmd, cmds>>

FinishStop ==
    /\ Joined /\ pc \in {"stop", "position", "gameover"}
    /\ pc' = "idle" /\ worker' = NoWorker
    /\ ponderMode' = FALSE
    /\ stored' = IF pc = "position" THEN 0 ELSE stored
    /\ UNCHANGED <<abort, gen, q, sent, owed, early, lastCmd, cmds>>

FinishStopPonder ==
    /\ Joined /\ pc = "stopPonder" /\ pc' = "idle" /\ worker' = NoWorker
    /\ ponderMode' = FALSE /\ stored' = 0
    /\ IF stored # 0 THEN Send(stored) ELSE UNCHANGED sent
    /\ UNCHANGED <<abort, gen, q, owed, early, lastCmd, cmds>>

\* ponderhit: use the finished result, otherwise search the same question.
FinishHit ==
    /\ Joined /\ pc \in {"hit", "hitDone"} /\ pc' = "idle"
    /\ ponderMode' = FALSE /\ stored' = 0
    /\ IF pc = "hitDone" /\ stored # 0
       THEN /\ Send(stored) /\ worker' = NoWorker
            /\ UNCHANGED <<abort, gen>>
       ELSE /\ abort' = FALSE /\ gen' = gen + 1
            /\ Spawn(q, FALSE, gen + 1) /\ UNCHANGED sent
    /\ UNCHANGED <<q, owed, early, lastCmd, cmds>>

\* A normal search ends by its own limits or on abort. A ponder search has no
\* limits: it ends on abort, or by itself when it finds a forced result.
Publish ==
    /\ worker.state = "running"
    /\ worker' = [worker EXCEPT !.state = "done"]
    /\ IF CheckGeneration /\ worker.gen # gen
       THEN UNCHANGED <<sent, stored, early>>
       ELSE IF worker.ponder
       THEN /\ stored' = worker.q /\ UNCHANGED <<sent, early>>
       ELSE /\ Send(worker.q) /\ UNCHANGED stored
            /\ early' = (early \/ ponderMode \/ pc = "position")
    /\ UNCHANGED <<abort, gen, pc, ponderMode, q, owed, lastCmd, cmds>>

Next == \/ \E c \in {"go", "goponder"} : Go(c)
        \/ Position \/ Stop \/ PonderHit \/ GameOver
        \/ FinishGo \/ FinishStop \/ FinishStopPonder \/ FinishHit \/ Publish

Spec == Init /\ [][Next]_vars

AtMostOneBestmove == \A i \in Questions : sent[i] <= 1
NothingEarlyOrStale == ~early
\* Once the loop is idle and no normal search is still running, every
\* question the GUI is waiting on has been answered.
Answered ==
    (pc = "idle" /\ (worker.state # "running" \/ worker.ponder))
        => \A i \in owed : sent[i] = 1
GameOverStopsSearch ==
    (pc = "idle" /\ lastCmd = "gameover") => worker.state # "running"
=============================================================================
