# Lazy SMP work overlap with fixed r6 on Apple M4

This diagnostic extends the [earlier work-overlap measurement](lazy_smp_work_overlap_v0.3.72/README.md) to the fixed r6 evaluator and the current opening corpus. It leaves the search policy at its default settings.

## Conditions

- Apple M4, 10 physical cores. Sekirei at `2cdaf63`, binary SHA-256 `0aa994c5eee09458401fc7efe1afa7efb86ae7e363a259eca7cf6f2cb1d0da03`.
- HalfKP r6, SHA-256 `634bdf527e7306045c8278df1d5311777561dfb09c1ebe6829ff3f4d883cc469`. The engine acknowledged loading HalfKP and the requested file. `FV_SCALE=24`, `USI_Hash=64`, `SearchMode=LazySMP`, `LazyFlags=15`, book disabled.
- First 20 positions in [the gauge corpus](../yardstick/gauge.sfen), effective position SHA-256 `5949395e76eda8e14d268450f9048d3ee060bc1dd93f6e25c13588c451d72442`. One search per position and worker count.
- Complete `LazyDiagnostics` records were required. The work sampler selects approximately 1 in 256 position hashes. No samples were reported dropped in this measurement.
- Standard Lazy SMP applies the requested node limit per worker on this build. An initial pass with 50,000 nodes per worker confirmed that the aggregate work increased as workers were added. For the table below the requested cap was therefore `200000 / workers`. Helpers can stop early, so observed aggregate node counts differ.

## Results

| Workers | Cap per worker | Median total nodes | Median completed depth | Cross-worker sampled visits | Foreign-worker TT hits | TT collision overwrites per store attempt |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200,000 | 200,000 | 16 | 0 / 15,627 | 0.0% | 0.00004% |
| 2 | 100,000 | 200,000 | 14.5 | 2,412 / 15,822 (15.2%) | 30.5% | 0.00009% |
| 4 | 50,000 | 192,739.5 | 13 | 4,254 / 14,847 (28.7%) | 53.2% | 0.00621% |
| 8 | 25,000 | 177,288 | 12 | 5,977 / 14,261 (41.9%) | 69.5% | 0.01025% |

A cross-worker visit means the sampled hash already appeared in another worker's search. The counter does not identify which visits could be eliminated. The foreign-worker share uses sampled TT hits with a known writer as its denominator. A replacement collision counts an overwrite involving a different hash and does not measure atomic contention or time spent waiting on cache coherence.

As workers were added in this sample, more visits saw other workers' positions and more known-origin TT hits read entries published by another worker. Median completed depth fell under the matched aggregate caps. Comparing speed or strength needs a separate run with fixed wall time and counters disabled. Other Mac work was allowed during these short diagnostics.

## Reproduction

Run this command for each value of `workers` in `1 2 4 8`:

```sh
python3 -B scripts/nps_threads.py "$ENGINE" \
  --evalfile "$R6" --require-evaluator-load --require-normal-shutdown \
  --strict-options --threads "$workers" --positions docs/yardstick/gauge.sfen \
  --count 20 --nodes "$((200000 / workers))" \
  --option SearchMode=LazySMP --lazy-diagnostics --require-lazy-diagnostics \
  --json "$output/rows-$workers.jsonl" --summary-json "$output/summary-$workers.json"
```
