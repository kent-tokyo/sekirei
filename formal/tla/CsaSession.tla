----------------------------- MODULE CsaSession -----------------------------
(* The CSA client's view of one connection: the wait between games and the   *)
(* two halves of the move loop (crates/sekirei-csa/src/protocol/game.rs).    *)
(* The server may add keep-alive LFs anywhere, and may end the game at any   *)
(* time. It starts with the delayed result of an aborted game still due.     *)
EXTENDS Naturals, Sequences

CONSTANTS MaxPlies,      \* moves in the game
          MaxLf,         \* keep-alive LFs the server may add
          SkipEchoLf,    \* FALSE takes an LF as the echo of our move
          SkipHeaderLf   \* FALSE lets an LF start the next game header

VARIABLES first,   \* who moves first: "us" or "them" (in the Game_Summary)
          s2c,     \* lines on the way to the client
          pc,      \* "between", "think", "echo", "wait" or "over"
          toMove,  \* the server's side to move: "us" or "them"
          ended,   \* the server has sent the result
          late,    \* the delayed result is still to be sent
          summary, \* the next Game_Summary has been sent
          started, \* the client has seen part of the next header
          aborted, \* the client still expects the delayed result
          plies, lfs,
          bad      \* the client misread a line

vars == <<first, s2c, pc, toMove, ended, late, summary, started, aborted, plies,
          lfs, bad>>

Init == /\ first \in {"us", "them"} /\ toMove = first
        /\ s2c = <<>> /\ pc = "between"
        /\ ended = FALSE /\ late = TRUE /\ summary = FALSE
        /\ started = FALSE /\ aborted = TRUE
        /\ plies = 0 /\ lfs = 0 /\ bad = FALSE

Put(line) == s2c' = Append(s2c, line)
Get == s2c' = Tail(s2c)

(* ---- Server ---- *)

KeepAlive == /\ lfs < MaxLf /\ lfs' = lfs + 1 /\ Put("lf")
             /\ UNCHANGED <<first, pc, toMove, ended, late, summary, started, aborted,
                            plies, bad>>

LateResult == /\ late /\ late' = FALSE /\ Put("late")
              /\ UNCHANGED <<first, pc, toMove, ended, summary, started, aborted,
                             plies, lfs, bad>>

Summary == /\ ~late /\ ~summary /\ summary' = TRUE /\ Put("summary")
           /\ UNCHANGED <<first, pc, toMove, ended, late, started, aborted, plies,
                          lfs, bad>>

OpponentMove ==
    /\ summary /\ ~ended /\ toMove = "them" /\ plies < MaxPlies
    /\ plies' = plies + 1 /\ toMove' = "us" /\ Put("move")
    /\ UNCHANGED <<first, pc, ended, late, summary, started, aborted, lfs, bad>>

(* Time up, resignation, disconnection, or the move limit. *)
End == /\ summary /\ ~ended /\ ended' = TRUE /\ Put("result")
       /\ UNCHANGED <<first, pc, toMove, late, summary, started, aborted, plies, lfs,
                      bad>>

(* ---- Client ---- *)

Between ==
    /\ pc = "between" /\ s2c # <<>> /\ Get
    /\ LET line == Head(s2c) IN
       /\ started' = (started \/ (line = "lf" /\ ~SkipHeaderLf)
                              \/ line = "summary")
       /\ aborted' = (aborted /\ line = "lf" /\ SkipHeaderLf)
       \* A result here is consumed only before the next header begins.
       /\ bad' = (bad \/ (line = "late" /\ (started \/ ~aborted)))
       /\ pc' = IF line = "summary"
                THEN IF first = "us" THEN "think" ELSE "wait"
                ELSE pc
    /\ UNCHANGED <<first, toMove, ended, late, summary, plies, lfs>>

(* The search ends and the move is sent. The server echoes it with its time
   unless the game is already over. *)
Think ==
    /\ pc = "think" /\ pc' = "echo"
    /\ IF ended
       THEN UNCHANGED <<s2c, toMove, plies>>
       ELSE /\ Put("echo") /\ toMove' = "them" /\ plies' = plies + 1
    /\ UNCHANGED <<first, ended, late, summary, started, aborted, lfs, bad>>

ReadEcho ==
    /\ pc = "echo" /\ s2c # <<>> /\ Get
    /\ LET line == Head(s2c) IN
       /\ pc' = CASE line = "result" -> "over"
                  [] line = "lf" /\ SkipEchoLf -> "echo"
                  [] OTHER -> "wait"
       /\ bad' = (bad \/ line = "move")
    /\ UNCHANGED <<first, toMove, ended, late, summary, started, aborted, plies, lfs>>

ReadOpponent ==
    /\ pc = "wait" /\ s2c # <<>> /\ Get
    /\ LET line == Head(s2c) IN
       /\ pc' = CASE line = "result" -> "over"
                  [] line \in {"move", "echo"} -> "think"
                  [] OTHER -> "wait"
       \* Our own echo read as the opponent's move.
       /\ bad' = (bad \/ line = "echo")
    /\ UNCHANGED <<first, toMove, ended, late, summary, started, aborted, plies, lfs>>

Client == Between \/ Think \/ ReadEcho \/ ReadOpponent

Next == \/ KeepAlive \/ LateResult \/ Summary \/ OpponentMove \/ End \/ Client
        \/ (pc = "over" /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars /\ WF_vars(Client) /\ WF_vars(LateResult)
        /\ WF_vars(Summary)

(* No line is taken for something else. *)
NoMisread == ~bad

(* When the client searches, it really is our turn (or the game is over). *)
TurnsAgree == pc = "think" => toMove = "us" \/ ended

(* Once the server has ended the game, the client gets there too. *)
GameEnds == ended ~> pc = "over"
=============================================================================
