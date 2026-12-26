------------------------------ MODULE CsaLink -------------------------------
(* One wait for the opponent's move on a link that can fail without a word   *)
(* (crates/sekirei-csa/src/protocol/game.rs). Time is counted in ticks.      *)
(* A "blip" heals by itself and TCP then delivers what was held back. A      *)
(* "dead" link never does, but a new connection works.                       *)
EXTENDS Naturals

CONSTANTS Budget,   \* ticks our clock can run before we lose on time
          Detect,   \* silent ticks after which the client drops the link
          BlipMax,  \* longest outage that heals by itself
          Resume    \* the server lets a new login resume the game

VARIABLES link,     \* "up", "blip" or "dead"
          down,     \* ticks the link has been blipping
          silent,   \* ticks since the client last heard from the server
          moved,    \* the opponent has moved: our clock runs
          used,     \* ticks our clock has run
          state     \* "wait", "got", "flagged" or "forfeit"

vars == <<link, down, silent, moved, used, state>>

Init == /\ link = "up" /\ down = 0 /\ silent = 0
        /\ moved = FALSE /\ used = 0 /\ state = "wait"

(* At most one outage per wait: no rule helps against an endless series.     *)
(* down stays above zero once an outage has cost a tick.                     *)
Blip == /\ state = "wait" /\ link = "up" /\ down = 0 /\ link' = "blip"
        /\ UNCHANGED <<down, silent, moved, used, state>>

Die == /\ state = "wait" /\ link = "up" /\ down = 0 /\ link' = "dead"
       /\ down' = 1 /\ UNCHANGED <<silent, moved, used, state>>

Heal == /\ state = "wait" /\ link = "blip" /\ link' = "up" /\ silent' = 0
        /\ UNCHANGED <<down, moved, used, state>>

OpponentMoves == /\ state = "wait" /\ ~moved /\ moved' = TRUE
                 /\ UNCHANGED <<link, down, silent, used, state>>

(* The move reaches us over a working link. *)
Receive == /\ state = "wait" /\ moved /\ link = "up" /\ state' = "got"
           /\ UNCHANGED <<link, down, silent, moved, used>>

(* One tick. On a working link a probe is answered, so silence stays zero. *)
Tick ==
    /\ state = "wait" /\ (moved \/ link # "up")
    /\ silent < Detect  \* at Detect the client reconnects at once
    /\ ~(moved /\ link = "up")  \* a working link delivers the move at once
    /\ link = "blip" => down < BlipMax
    /\ down' = IF link = "blip" THEN down + 1 ELSE down
    /\ silent' = IF link = "up" THEN 0 ELSE silent + 1
    /\ used' = IF moved THEN used + 1 ELSE used
    /\ state' = IF moved /\ used + 1 >= Budget THEN "flagged" ELSE state
    /\ UNCHANGED <<link, moved>>

(* The client gives up on a silent link and logs in again. *)
Reconnect ==
    /\ state = "wait" /\ silent >= Detect
    /\ IF Resume
       THEN /\ link' = "up" /\ silent' = 0 /\ UNCHANGED state
       ELSE /\ state' = "forfeit" /\ UNCHANGED <<link, silent>>
    /\ UNCHANGED <<down, moved, used>>

Next == \/ Blip \/ Die \/ Heal \/ OpponentMoves \/ Receive \/ Tick \/ Reconnect
        \/ (state # "wait" /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

(* We never lose on time while waiting. *)
NeverFlags == state # "flagged"

(* Dropping the link never loses a game. *)
NeverForfeits == state # "forfeit"
=============================================================================
