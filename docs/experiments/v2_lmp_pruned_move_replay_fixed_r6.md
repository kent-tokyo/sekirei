# Replay of quiet moves skipped by V2 late-move pruning

## Conditions

This pilot measures individual quiet moves skipped by late-move pruning (LMP) in an ordinary search. It uses the first four sampled openings at zero-based rows 0, 125, 250, and 375 of [sprt.sfen](../yardstick/sprt.sfen), SHA-256 `baa6dc51cce1e6fa778c1a94c0b9832d607beca5bae2b944c21223d7312b1452`.

The search baseline was `748d764` with fixed HalfKP r6, SHA-256 `634bdf527e7306045c8278df1d5311777561dfb09c1ebe6829ff3f4d883cc469`. The searches used one thread, a 64 MB TT, `FV_SCALE=24`, and the ordinary V2 LMP settings. Both observer and replay executables used unoptimized native core builds. Timing was outside the scope of this experiment.

## Sample selection and replay

Search each opening to at most depth 9 and 100,000 nodes. Use a temporary observer at the scored-quiet rejection in the V2 move loop, when LMP has set `skip_quiets`. Record up to 12 events in each opening at search ply 4 or earlier and at remaining depth 2 or greater. Each record has the legal root-to-node path, node SFEN, the original alpha/beta window, and the rejected move. Require a move in each path frame. Bulk skips and singular-search exclusions were outside the sample.

Deduplicate by node SFEN and rejected move within each opening. There were 47 distinct records across the four openings. Replay three records per opening by encounter order, accepting only legal replays with the expected SFEN, a completed exact-bound search, and a non-mate score. Run the uninstrumented diagnostic from the recorded node with that first move forced, the original remaining depth, and a 25,000-node cap. The replay uses a fresh TT and a full root window.

## Results

Two of the 12 forced moves scored above the original node's alpha. They came from different nodes in opening 250. For those two nodes, the follow-up also ran unrestricted searches, then repeated both searches two and four plies deeper.

| Rejected move | Original alpha | Depth | Forced r6 score | Unrestricted best move and score |
| --- | ---: | ---: | ---: | --- |
| `7g7f` | -93 | 2 | -66 | `7g7f`, -66 |
| `7g7f` | -93 | 4 | -75 | `7g7f`, -89 |
| `7g7f` | -93 | 6 | -175 | `7g7f`, -191 |
| `8i7g` | -117 | 2 | -75 | `7h7g`, -67 |
| `8i7g` | -117 | 4 | -131 | `7h7g`, -162 |
| `8i7g` | -117 | 6 | -178 | `8i7g`, -214 |

Both forced scores fell below their original alpha by depth 6, even though each move was selected by the unrestricted search at that depth. The unrestricted search and the forced search can reach different trees, as the different scores for the same move show. The original internal node also had different history tables, depth reductions, and a narrow window. These selected replays show that two shallow forced scores can cross the original search threshold. Estimating the frequency and playing-strength impact requires broader samples.

The local replay receipt SHA-256 is `503e0a9c83fdd44987a0d6501ed0e440b961b5c6be4fe67f9430abc9d530cccd`. The deeper replay receipt SHA-256 is `95bfdc7deb688c4d4d14f0ffc7db83bae295d4d6f3137ea6dc3f854cdd6f39c3`.
