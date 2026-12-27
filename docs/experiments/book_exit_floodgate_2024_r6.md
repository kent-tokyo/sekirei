# Opening-book exit evaluation on 2024 Floodgate games

## Games and books

This pilot uses the `floodgate-300-10F` games from the local 2024 CSA archive in which the two player labels are `gikou2_1c` and `AobaZero_w<digits>_n_p800`, in either color order. The corresponding projects are [Gikou 2](https://github.com/gikou-official/Gikou/releases) and [AobaZero](https://github.com/kobanium/aobazero). Each selected filename agreed with its CSA player and event headers. The archive SHA-256 was `7b6f1967442df394b78439e10777007c98b34fed0ec514f20ec90612058e7b8b`.

The split uses the timestamp in the Floodgate identifier and places July 1, 2024 and later in holdout. The 539 earlier games and 167 holdout games were disjoint by SHA-256. The production CSA parser and a known-result requirement left 531 and 165 games, respectively. All generation inputs were from the earlier period.

Both books collect the first 30 plies, require 20 plays for an action, and use the ordinary ranker. The pooled book used all 531 games and retained 146 positions. The book with a 250-point maximum rating gap ([#427](https://github.com/kent-tokyo/sekirei/pull/427)) used 460 games and retained 137 positions. Applying the additional within-matchup outcome filter with a 20-game minimum ([#445](https://github.com/kent-tokyo/sekirei/pull/445) at `69b07df`) rejected zero actions. Its output was byte-identical to the book with the rating-gap filter alone.

| Book | SHA-256 |
| --- | --- |
| Pooled | `9ecdd01e6214a823a9d7aef56a06b9883f7b6a2c9ce3ef0bc8ab2ad086d3742e` |
| Rating gap, and rating gap with outcome filter | `9c170e2e34b66c1193bcdf879685b8f5846d4f308e1ebd59ed6c0452aa1c1a3e` |

## Replay and evaluation

Replay each holdout game once for each color and each book. Keep the recorded opponent moves. On the chosen color's turns, use the USI book policy of taking the first legal action in rank order with confidence at least 0.20 and with fewer than 30 plies played. If that action differs from the recording, stop and count a divergence. After at least one matching book move, record the first turn with no book move as an exit. Replay starts from the standard initial position, and the evaluator receives the full move history to the exit.

Evaluate the union of the 11 distinct exit histories with Sekirei at `2cdaf63`, with `Threads=1`, `USI_Hash=64` and `FV_SCALE=24`. The engine confirmed loading r6 at `isready`. The engine SHA-256 was `0aa994c5eee09458401fc7efe1afa7efb86ae7e363a259eca7cf6f2cb1d0da03` and the r6 SHA-256 was `634bdf527e7306045c8278df1d5311777561dfb09c1ebe6829ff3f4d883cc469`. Search each history at budgets of 100,000 and 400,000 nodes and read the final primary-PV score from the replayed side's perspective.

## Results

| Book | Side | Exits | Distinct exits | Divergences | Median cp at 100k | Median cp at 400k |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | Black | 90 | 5 | 75 | -117 | -65 |
| Rating gap | Black | 92 | 5 | 73 | -117 | -65 |
| Pooled | White | 43 | 5 | 122 | -101 | +30 |
| Rating gap | White | 43 | 5 | 122 | -101 | +30 |

Medians in the table weight each replay equally. At 400,000 nodes, the medians over distinct histories were -65 and -98 cp for Black and +30 cp for both White arms. Of the 90 Black and 43 White same-game exits available in both arms, one Black exit changed. The rating-gap book left the book two plies earlier in that game. The resulting two exit positions scored +58 and -98 cp under the pooled and rating-gap books, respectively, at 400,000 nodes. Two more Black games reached an exit under the rating-gap book where the pooled book diverged from the recorded moves.

This comparison covers exits reached by following the held-out games. In each arm, 63 Black replays left on one history and 22 on another, both after 22 plies. Diverging moves require engine play to determine their continuation. A paired match with book enabled under tournament clocks is still needed to judge playing strength.
