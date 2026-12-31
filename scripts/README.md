# Script index

Use the Cargo binaries for normal play. This directory contains development,
measurement, and release tools. Run commands from the repository root; inspect
`--help` and choose a fresh ignored output directory before starting a run.

This index describes available tools, not work to resume. Strength changes
are judged with the [standard strength test](../docs/strength_testing.md);
working rules are in [AGENTS.md](../AGENTS.md).

## Documentation and release checks

For documentation edits:

```bash
python3 scripts/check_documentation_references.py
python3 scripts/check_public_surface.py
```

The reference checker covers the two public READMEs; check links in other
edited files separately. For version or release-record edits, also run:

```bash
python3 scripts/check_release_metadata.py
python3 scripts/check_release_manifest_layout.py
```

| Purpose | Tools |
|---|---|
| Rust coverage and public contracts | `check_rust_coverage.sh`, `test_public_contracts.sh` |
| Release manifest validation | `validate_release_manifest.py` |
| Published crates and release assets | `verify_release_publication.py` |
| WASM package and npm parity | `check_wasm_package_metadata.py`, `check_wasm_npm_distribution.py` |
| Record verified WASM distribution | `finalize_wasm_release_manifest.py`, `record_wasm_npm_status.py` |
| MCP Bundle (`.mcpb`) staging | `build_mcpb.py` (see [MCP server](../docs/mcp.md)) |
| MCP Registry entry (`server.json`) | `build_server_json.py` |
| NNUE release/candidate identity | `validate_nnue_release_artifact.py`, `validate_nnue_candidate_card.py` |

See [release records](../docs/releases/README.md),
[npm distribution](../docs/releases/npm_wasm.md), and
[NNUE weights](../docs/nnue_weights.md) for the applicable contracts.

## Measurements and diagnostics

Start with the [benchmark guide](../docs/benchmarks.md). NPS, elapsed time,
move quality, and playing strength require different evidence.

| Question | Tools |
|---|---|
| Does a search change alter deterministic results or timing? | `paired_search_diagnostics.py`, `run_fixed_depth_ab.py` |
| Is a speed-up search-identical and faster? | `compare_engine_speed.py` |
| How does search scale across threads? | `nps_threads.py` |
| How does a pinned YaneuraOu build compare? | `compare_yaneura_speed.py`, `run_ab_match.py` |
| Which component costs time? | `run_component_benchmark.py`, `component_benchmark_preflight.py`, `run_component_aa_batch.py`, `compare_component_benchmarks.py` |
| Is a move or PV legal? | `preflight_speed_corpus.py`, `compare_cshogi_oracle.py`, `validate_paired_pv.py` |
| Do mate verdicts agree with cshogi 1.3.3? | `compare_cshogi_mate.py`; [WCSC readiness](../docs/wcsc_readiness.md) |
| Does the check-only tsume solver agree with cshogi 1.3.3 on a fixed hold-out? | `compare_cshogi_mate_oracle.py`, `build_tsume_holdout.py` ([hold-out](fixtures/tsume_gen_v5_holdout_v1.md)) |
| How do selected NNUE moves compare? | `compare_selected_nnue_moves.py`, `classify_selected_move_outcomes.py`, `nnue_screen_robustness.py` |
| What happens along a tactical line? | `run_tactical_line_diagnostic.py` |
| Where does search spend work? | `run_q26_search_profile.py`, `q21_same_time_profile.py`, `q21_residual_ablation.py` |
| Do LMR parameters change reduced searches at equal node budgets? | `cut_profile` example with `--nodes=N`, an r6 evaluator and a `tune` build |
| Can a source-identical PGO build help? | `build_pgo_lane.py` |
| Build faster engines for match play (PGO + fat LTO) | `build_pgo.py` |

The [former detailed reference](archive/script-index-before-2026-11-16.md)
retains plan schemas, sampling limits, and diagnostic interpretation rules.
It is a historical reference; verify the selected tool's current interface
before defining a new experiment. Frozen runs continue to use their pinned code.

### Waiting for a quiet host before timing

`paired_search_diagnostics.py` supports bounded admission for counter-free
movetime measurements: `--idle-wait-seconds 300 --idle-poll-seconds 10
--idle-stable-samples 3`. Add `--idle-min-free-mib 1024` for a disk-space floor.
These options cannot be combined with `--allow-busy`, fixed depth/nodes, or
counters. A timeout records a blocked result with zero searches; it does not
authorize a retry or reopen an old trial.

## Training data and NNUE

`train --help` describes the native trainer; `train_halfkp.py --help` describes
packed HalfKP training. Keep data and unpublished weights outside Git. Split
training and validation by whole game, and preserve hold-outs and input hashes.
Lower validation loss alone does not qualify a weight.

| Purpose | Tools |
|---|---|
| New diagnostic positions | `generate_search_diagnostic.py` |
| Whole-game dataset split | `split_gensfen_by_game.py` |
| Self-play diagnostics by ply, check and move type | `summarize_gensfen_diagnostics.py` |
| Frozen opening corpora | `freeze_yardstick_openings.py` (standard test), `freeze_material_gate_openings.py`, `freeze_balanced_gate_openings.py` |
| Reserved-root exclusions | `export_opening_identity_exclusions.py`, `stream_opening_exclusions.py` |
| Training and bounded pilot | `train_halfkp.py`, `run_halfkp_pilot.py` |
| Checkpoint lineage | `record_resume_run.py`, `attach_resume_manifest.py` |
| Integer parameters and reference scores | `compare_halfkp_parameters.py`, `check_halfkp_oracle.py` |
| Raw gate evidence | `export_nnue_gate_evidence.py` |
| Completed paired-match analysis | `analyze_paired_openings.py` |

For an r9 diagnostic pilot, provide the weight explicitly, use a new output
file, and choose a sampling interval. The six-column training rows retain
their usual format.

```sh
target/release/gensfen --out /path/to/pilot.tsv --games 1000 \
  --eval "$R9" --fv-scale 24 --depth 8 --nodes 12000 --random-plies 8 \
  --max-ply 256 --hash-mb 16 --diagnostics-every 4
python3 scripts/summarize_gensfen_diagnostics.py /path/to/pilot.tsv.diagnostics.jsonl
```

The sidecar reports scores from the current player's perspective. The
quiescence probe starts with fresh search tables and has its own 12,000-node
limit. A probe that stops at the limit yields a null score. The summary
uses exact completed iterations for score and best-move comparisons.
It counts duplicate positions ignoring the move number in SFEN.

Run the pilot with `--record-games` to replay sampled positions with history.
Compare the top tenth of the static-to-search or static-to-quiescence gaps
with a random control matched by phase, check, drop and retention. Each
report counts only pairs in which both searches complete a deeper iteration.

```sh
python3 scripts/recheck_gensfen_diagnostics.py /path/to/pilot.tsv.diagnostics.jsonl \
  --metric search --engine target/release/sekirei --eval-file "$R9" > search-gaps.json
python3 scripts/recheck_gensfen_diagnostics.py /path/to/pilot.tsv.diagnostics.jsonl \
  --metric quiescence --engine target/release/sekirei --eval-file "$R9" > quiescence-gaps.json
```


For the restart experiment, add `--record-games` to the pilot. This saves the
legal move prefix for each sampled position. Supply the resulting sidecar
through `gensfen --restart-pool` to generate the randomized restart arm.
To prepare the regret-ranked and matched random pools, pass plain or
`.zst` sidecars to the selection script:

```sh
python3 scripts/select_gensfen_restarts.py /path/to/pilot.tsv.diagnostics.jsonl \
  --engine target/release/sekirei --eval-file "$R9" --out-dir /path/to/restart-pools
```

Use the same `--restart-pool` in both arms. Pass the corresponding
`priority.jsonl` or `control.jsonl` to `--focus-pool`. The selected pool
supplies 6% middle-game and 4% late-game starts in each arm. Pass the child
sidecars to the split script through repeated `--lineage` options. For large
inputs, pass `--spill-dir /path/to/scratch` to store the shared-position index
in SQLite. The splitter streams rows in both modes and preserves whole
game and parent groups.

For large runs, the splitter reads and writes `.zst` files if `zstd` is on
`PATH`. This keeps the split files compressed on disk. Stream a partition
into the HalfKP packer and publish its packed file only once both programs
finish successfully:

```sh
set -o pipefail
(zstd -dc train.tsv.zst | target/release/halfkp_pack pack train.bin.partial -) &&
  mv train.bin.partial train.bin
```

For a space-constrained HalfKP training run, use `pack-compact` in place of
`pack`. The 82-byte records use 48% less space than the 158-byte records.
`train_halfkp.py` recognizes both formats and reconstructs the same two
perspectives per batch. Existing packed data can be used in the same run.


For the variable-budget comparison, run the same generator and teacher twice
with `--nodes 12000`. Use `--record-games` in the fixed arm and
`--variable-nodes` in the other. Both write the per-game budget totals. The
variable arm requests 2,000, 12,000 or 36,000 nodes with probabilities 70%,
20% and 10%, respectively, and emits labels from the two deeper tiers.
The report's node counts cover the primary move search.

Record user plus system CPU time for each arm, then run
`summarize_gensfen_diagnostics.py DATA.diagnostics.jsonl --training-rows DATA --cpu-seconds SECONDS`.
The report includes actual and requested nodes, depth cap completion, starts
by phase and selection method, distinct restart parents, and distinct
training rows per CPU second. Include the cost of generating the restart
pool and rechecking candidates when calculating CPU seconds for a restart
arm. For large training inputs, pass `--spill-dir /path/to/scratch` to keep
the position index on disk. It uses the same 128-bit position digests as the
game splitter. When running on a disk with little free space, pass the total
number of input rows as `--training-row-count N` instead. This uses NumPy to
sort the same digests in 16 bytes of RAM per row plus a bounded comparison
buffer. It checks the supplied row count and requires no scratch database.
Compare weights trained using equal
generation CPU budgets and the same training recipe before adopting the
schedule.

`run_gensfen_cpu_budget.py` makes one arm of a CPU-matched comparison. Use
the same `--cpu-seconds` budget, evaluator, seed and search settings for each
arm. Pass the earlier source-generation or recheck measurement JSON through
`--charge` whenever its `cpu_seconds` belongs to that arm. The script uses a
bounded number of games per chunk and records the actual CPU spent, including
compression. The last chunk can exceed the requested budget. Compare actual
`total_cpu_seconds` from `summary.json` along with the training outcomes.

```sh
python3 scripts/run_gensfen_cpu_budget.py --generator target/release/gensfen \
  --eval-file "$R9" --seed 1200001 --cpu-seconds "$CPU_SECONDS" --output fixed
```

Add `--restart-pool` and `--focus-pool` for restart arms, or
`--variable-nodes` for the variable-budget arm. Each completed `chunk-*`
directory supplies compressed `rows.tsv.zst` and `games.jsonl.zst` files
for the splitter. With the same settings, `--resume` continues after a
completed chunk and verifies its saved files. Use `--stop-file` for a
cooperative stop. If generation stops after a chunk's receipt was written,
resume verifies and commits that chunk without playing its games again.
When an observed failure leaves a CPU receipt, resume preserves the attempt
and charges the spent CPU time before continuing. A pending chunk without
either receipt requires inspection because its CPU cost is unknown.



For JSONL ingestion without training:

```bash
cargo run --release -p sekirei-train -- --positions /path/to/positions.jsonl \
  --positions-storage disk --positions-audit-only \
  --positions-manifest data/runs/ingest/audit.json
```

`disk` storage retains an O(N) row-offset index and a temporary row file.
Optional `positions-gzip,positions-zstd` features enable compressed input.
Ingest errors fail the run; physical-file hashes govern resume, so recompression
requires a new run. See the retained [ingestion](../docs/experiments/positions_ingestion_v0.4.1/README.md)
and [compression](../docs/experiments/positions_compression_v0.4.1/README.md) records.

## Experimental HalfKP king-zone residual

The `king-zone` feature adds an optional integer table for geometric attack
counts around both kings. The table shares the same weights across sides and
adds a bounded correction to the loaded HalfKP score. Fit the table using
own-engine exact deeper labels, with separate games for training and validation.

```sh
cargo build --locked --release -p sekirei-core --features king-zone --example king_zone_samples --example halfkp_bench
target/release/examples/king_zone_samples "$R9" train-positions.tsv > train-zone.tsv
target/release/examples/king_zone_samples "$R9" validation-positions.tsv > validation-zone.tsv
python3 scripts/train_king_zone.py --train train-zone.tsv \
  --validation validation-zone.tsv --out king-zone.txt
cargo build --locked --release -p sekirei --features king-zone
```

```sh
python3 scripts/profile_king_zone.py --binary target/release/examples/halfkp_bench \
  --eval-file "$R9" --model king-zone.txt
```

This checks the published r9 weights and runs the same position and move
workload with the residual enabled and disabled. The report includes inference
time, make/unmake time, and peak resident memory. For timed paired testing,
supply the table through
`--option1 KingZoneFile=/path/to/king-zone.txt` and use the same `EvalFile` on
both arms. The validation error is diagnostic. Apply the standard SPRT before
adopting the evaluator.

## Matches and process supervision

| Purpose | Tools |
|---|---|
| Paired local A/B or SPRT ([standard test](../docs/strength_testing.md)) | `run_ab_match.py` |
| Parallel colour-reversed pairs, SPRT or fixed-count Elo | `run_parallel_sprt.py` |
| One SPRT over several runners | `judge_sprt_shards.py` |
| Offline self-play and replay audit | `run_local_selfplay.py`, `build_selfplay_ledger.py`, `profile_nnue_transcript.py` |
| Search-parameter tuning (SPSA or BSPSA; `--baseline nnue --eval-file <r6>`, resumable through `--state`) | `spsa.py` |
| One-shot process observation | `run_observed_process.py` |
| Host/capacity admission | `nnue_gate_host.py`, `gate_resource_preflight.py`, `guard_halfkp_capacity.py` |
| Bounded Floodgate operation | `launch_floodgate_once.py`, `floodgate_supervisor.py` |
| CSA identity and terminal records | `record_floodgate_manifest.py`, `finalize_csa_run_manifest.py` |
| Offline CSA recovery rehearsal | `run_denryu_rehearsal.py`; [instructions](DENRYU_REHEARSAL.md) |
| Play a tournament (WCSC) with automatic restart | `run_tournament_client.sh`; [WCSC readiness](../docs/wcsc_readiness.md) |
| WCSC-style soak and resume test (10 min + 5 s, `--total 60` for the final) | `local_csa_server.py`; [WCSC readiness](../docs/wcsc_readiness.md) |

### Compare SPSA and BSPSA

Build `sekirei` with `--features tune,opening-book` and build the workspace
`sekirei-match` binary. Run one command at a time with the same r6 weights,
seed, openings, and worker count. Adjust `--workers` to the machine's allowed
match concurrency. Use a separate state file for each method.

```sh
python3 scripts/spsa.py --method spsa --engine target/release/sekirei \
  --match target/release/sekirei-match --baseline nnue --eval-file "$R6" \
  --params scripts/tuning/v2_lmr.txt --openings docs/yardstick/sprt.sfen \
  --games 20000 --byoyomi 100 --workers 3 --seed 1 --state spsa-lmr.json
```

Run the same command with `--method bspsa --state bspsa-lmr.json` for the
second arm. The shared seed gives both methods the same opening at each pair
number. With multiple workers, completed pairs update the estimate in
completion order. The BSPSA state records the prior, estimate, and posterior
covariance in parameter-file order. See `--help` for the optional prior
settings and pair noise. To pause a run, create its stop file and let
in-flight pairs finish. Remove the stop file before resuming with the same
command. The optimizer's displayed W/D/L describes its perturbation pairs.
Test the resulting settings using the [standard SPRT](../docs/strength_testing.md).

After both tuning runs finish, the comparison driver runs that standard
SPRT for each distinct proposal against the engine defaults. If both distinct
proposals pass, it runs a third standard test with BSPSA against SPSA. It
writes the decision to `comparison.json` and leaves all defaults untouched.

```sh
python3 scripts/judge_spsa_candidates.py --bspsa bspsa-lmr.json --spsa spsa-lmr.json \
  --engine target/release/sekirei --match target/release/sekirei-match \
  --eval-file "$R6" --concurrency 3 --out-dir /path/to/lmr-sprt
```

Restart with the same command for a cut-off run. The driver reuses completed
verdicts under unchanged conditions and resumes interrupted stages through
the existing SPRT runner.



Set the CSA client's cumulative limit with `--loop --max-games N` and retain
its manifest, status journal, CSA files, and terminal receipt. Pass the weight's
declared `--fv-scale` (`nn_r9`, `nn_r8`, `nn_r7` and `nn_r6`: 24, the client default since
v0.5.7; v0.5.6 and earlier clients default to 16). Supply credentials only
at runtime; never put `FLOODGATE_TRIP` in Git, commands, manifests, or logs.

Observers record what happened and do not retry terminal failures. Verify the
owned child has stopped before considering any new attempt; preserve incomplete
records and distinguish unknown causes from observed signals. Recovered capacity
does not reopen a rejected statistical trial. Historical recovery details are in
the [former reference](archive/script-index-before-2026-11-16.md).

## Maintenance

Most Python tools use the standard library and have `test_<tool>.py` tests.
Run focused tests for changed behavior. Shared hashing and atomic JSON writes
live in `sekirei_tools.artifacts`.

`cleanup_runs.sh` is dry-run by default; deletion requires `APPLY=1`. Confirm
active users and retained references first. The protection scan includes
[archived scripts](archive/README.md). Preserve scripts pinned by historical
evidence even when they are no longer normal entry points.
