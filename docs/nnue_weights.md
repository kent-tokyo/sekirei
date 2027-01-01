# NNUE weights

From v0.5.7, Sekirei loads the recommended weight (r9 from v0.5.9)
from fixed paths without `EvalFile` when it is installed there, and
otherwise uses material evaluation. v0.5.6 and earlier need an
explicit `EvalFile` and `FV_SCALE=24`. Weight
files are separate from the MIT OR Apache-2.0 source. Each needs its own license,
checksum, provenance, and evidence. Private data and unpublished weights stay
outside Git.

Sekirei's own networks are trained only on its own self-play; external teachers
and game records are not used ([policy and lineage](nnue_lineage.md)).

## Available weights

| Artifact | Format and setting | Evidence and use |
|---|---|---|
| `sekirei-halfkp-r9-v0.5.9.bin` (`nn_r9`, candidate G) | HalfKP(Friend) 256x2-32-32, `FV_SCALE=24` | Recommended v0.5.9 asset; standard SPRT vs r8 H1 (+47.4±22.0). [Card](../weights/sekirei-halfkp-r9-v0.5.9.json). |
| `sekirei-halfkp-r8-v0.5.8.bin` (`nn_r8`, candidate F) | HalfKP(Friend) 256x2-32-32, `FV_SCALE=24` | Previous v0.5.8 asset; standard SPRT vs r7 H1 (+33.9±17.9). [Card](../weights/sekirei-halfkp-r8-v0.5.8.json). |
| `sekirei-halfkp-r7-v0.5.6.bin` (`nn_r7`, candidate A) | HalfKP(Friend) 256x2-32-32, `FV_SCALE=24` | Previous v0.5.6 asset; standard SPRT vs r6 H1 (+35.4±13.3), YaneuraOu gauge +200.2±56.9. [Card](../weights/sekirei-halfkp-r7-v0.5.6.json). |
| `sekirei-halfkp-r6-v0.5.0.bin` (`nn_r6`) | HalfKP(Friend) 256x2-32-32, `FV_SCALE=24` | Previous v0.5.0 asset and teacher of r7; independent 1T/4T gates against material evaluation on a pinned native build. |
| `sekirei-nnue-v0.3.38.bin` | Flat `SEKIRW01`, `NnueOutput=absolute` | Historical optional artifact for compatibility and experiments; [not covered by the self-play-only policy](nnue_lineage.md#historical-flat-weight-v0338). |
| `nn_r3` | HalfKP 256x2-32-32, `FV_SCALE=24` | Historical local candidate; binary not distributed in Git. |

Use [weights/README.md](../weights/README.md) for downloads, checksums, and
loading commands. The teacher lineage of every network is in
[nnue_lineage.md](nnue_lineage.md). All distributed weights are CC BY 4.0. The r6
[qualification record](../weights/releases/README.md) gives exact source,
settings, and results. Its material gates do not establish an external rating,
a default-selection decision, or WASM/mobile qualification.

The flat weight's [model card](../weights/sekirei-nnue-v0.3.38.json) records a
2026-09-21 diagnostic: 1 win in 32 games at one second per move and 2 wins in
32 at five seconds against material evaluation. These separate historical
settings are not measurements of the current checkout. The
[r3 card](../weights/candidates/sekirei-halfkp-r3.json) and
[gate record](experiments/nnue_r3_material_gate_v0.3.68/README.md) likewise
apply only to their recorded builds and conditions.

## Loading and compatibility

Set an absolute `EvalFile` path before `isready`, or pass the path as the first
command-line argument. Without either, the first `isready` searches
`SEKIREI_EVAL_FILE`, the executable's directory and the user data directory for
`sekirei-halfkp-r9-v0.5.9.bin`, then for r8 ([search order](../weights/README.md#halfkp-r9-recommended));
`EvalFile none` or `SEKIREI_EVAL_FILE=none` keeps material evaluation. Confirm
the load acknowledgement. An initial load
failure leaves material evaluation active; changing an already loaded file
requires a new engine process.

| Build family | Header | Required layout |
|---|---|---|
| Default flat | `SEKIRW01`, legacy `JANOSW03` | 2420 inputs, L1 256, L2 32 |
| Experimental `king_relative_b_small` | `SEKIRW02` | 20564 inputs, L1 256, L2 32; no released weight |
| Experimental flat widths | `SEKIRW01` | Exact selected `nnue_l1_128` / `nnue_l1_384` and `nnue_l2_16` / `nnue_l2_64` dimensions |
| Experimental `halfkp_l1_512` | HalfKP `0x7AF32F16`, file hash `0x3E5AA02E` | HalfKP 512x2-32-32; no released weight. Train with `train_halfkp.py --half 512` |

The loader checks the header and exact length. `JANOSW02` is unsupported;
feature-layout and width changes require a matching trained file.
The trainer exports feature-transformer parameters as i16 at scale 64, rounded
halfway away from zero and clamped to ±32767; L2/output parameters remain f32.
Record the training commit when comparing exports.

## External HalfKP networks

`EvalFile` also accepts HalfKP(Friend) 256x2-32-32. The version word
`0x7AF32F16`, structural hashes, and exact length must match. `FV_SCALE`
divides the integer output (default 24, Sekirei's own scale; range 1–128; networks trained for 16 must set it), then scores are clamped
to ±30,000. `NnueOutput` does not affect HalfKP; it always supplies a full score.
Only one evaluator can be active per process.

External files retain their own licenses and are not bundled. Sekirei uses them
only to measure strength or check compatibility, never as training teachers. Record measurement
provenance with [validate_external_eval_manifest.py](../scripts/validate_external_eval_manifest.py).
The `halfkp_oracle` example generates deterministic random test networks and
checks incremental accumulators against full recomputation; compare its output
with a separate reference using [check_halfkp_oracle.py](../scripts/check_halfkp_oracle.py).
This checks interoperability, not strength.

## Release evidence

A HalfKP release bundle uses a `sekirei.nnue-model-card.v2` card with artifact
hash, license, training and whole-game hold-out manifests, exact engine identity,
and raw 1T/4T gate records. Validate the assembled bundle against its source:

```bash
python3 scripts/validate_nnue_release_artifact.py model-card.json \
  --root /path/to/release-bundle \
  --expected-engine-commit <full-40-hex-commit>
```

The validator checks schema, references, hashes, and declared results. It does
not replay SPRT, prove source-to-binary identity, or authorize adoption. Keep
raw match data, frozen openings, and terminal receipts; use
[export_nnue_gate_evidence.py](../scripts/export_nnue_gate_evidence.py) to derive
summaries. A gate must meet its original paired decision rule. An experimental
release with missing conditions requires an explicit record of those gaps and
remains optional; distribution requires separate authorization.

## Retained data status

The original r6 private manifest has SHA-256
`e916768450de96e6562a691e08cb4a5278de76ec1b8ab38d0bf243ec4e0661a6` and names
32 raw shards. The 2026-11-14 [recovery audit](https://github.com/kent-tokyo/sekirei/issues/284#issuecomment-6872041961)
found no verified Mac/SSD copy or usable locator for the old cloud workspace.
This records unavailable inputs, not deletion, and does not change the completed
r6 qualification. Regenerated data cannot inherit those shard identities.

The reserved `sekirei-selfplay-teacher-20261114-v1` corpus was not generated.
Its proposed work is closed by the 2026-11-16 plan reset. Any future corpus needs
its own recipe, hashes, independent split, and tested restoration receipt or an
explicit `not retained` status. The
[architecture note](design/nnue_architecture_next_candidate.md) is historical.
