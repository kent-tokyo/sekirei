# NNUE downloads and loading

Weights are separate from the executable. From v0.5.7,
when `EvalFile` is not set, the engine looks for the recommended file in fixed places (below) and loads it;
if none is there it uses material evaluation. Run the commands below from the repository
root. The recommended networks learn only from Sekirei's own self-play
([policy and lineage](../docs/nnue_lineage.md)). Format and release-evidence rules are in [NNUE weights](../docs/nnue_weights.md).

## HalfKP r9 (recommended)

`nn_r9` is the recommended weight from v0.5.9. During development it was called
candidate G. Download the [compressed weight](https://github.com/kent-tokyo/sekirei/releases/download/v0.5.9/sekirei-halfkp-r9-v0.5.9.bin.xz)
and verify it against the [release card](sekirei-halfkp-r9-v0.5.9.json):

| File | SHA-256 |
|---|---|
| `.bin.xz` | `e71e73ff632ffa1786b13039cce4768dd6883c5c342defaa9c79484e55eea456` |
| Decompressed `.bin` | `ce48381b0c09b8cc22ac0099c6882a71a337c1b6e4c81be37a0cdd7e1f39f83f` |

The quickest setup downloads, verifies and installs it where the engine finds
it without any option:

```bash
scripts/install_default_weights.sh            # ~/.local/share/sekirei/ (or $XDG_DATA_HOME/sekirei/)
scripts/install_default_weights.sh "$(dirname "$(command -v sekirei)")"   # next to the executable
```

With no `EvalFile` (an empty value counts as none), the first `isready` loads
the first file found among:

1. `SEKIREI_EVAL_FILE=<path>` if set (`SEKIREI_EVAL_FILE=none` keeps material evaluation)
2. `<executable dir>/sekirei-halfkp-r9-v0.5.9.bin`, then `<executable dir>/eval/nn.bin`
3. `$XDG_DATA_HOME/sekirei/sekirei-halfkp-r9-v0.5.9.bin`, else `~/.local/share/sekirei/…`;
   on Windows also `%LOCALAPPDATA%\sekirei\…`
4. The previous weight, `sekirei-halfkp-r8-v0.5.8.bin`, in the same directories

The engine reports `info string default EvalFile <path>` and the usual load
acknowledgement. `FV_SCALE` defaults to 24, r9's scale (v0.5.6 and earlier default to 16).
`setoption name EvalFile value none` selects material evaluation explicitly.
`sekirei-match` sets `SEKIREI_EVAL_FILE=none` for the engines it starts, so
matches use only the evaluator named on their command line.

To point at the file yourself:

```text
usi
setoption name EvalFile value /absolute/path/sekirei-halfkp-r9-v0.5.9.bin
setoption name FV_SCALE value 24
isready
```

For the CSA client, pass `--eval nnue --weights /absolute/path/sekirei-halfkp-r9-v0.5.9.bin --fv-scale 24`.
It uses the same HalfKP 256x2-32-32 format as r6 to r8, so any v0.5.x engine loads it.
It beat r8 in the [standard SPRT](../docs/strength_testing.md) (+47.4±22.0 Elo,
H1 after 487 pairs) and, in v0.5.9, scored 86.0% against the fixed
[YaneuraOu gauge](../docs/benchmarks.md#yaneuraouゲージの推移). Its teacher
data is new Sekirei self-play with r7, with half of the training positions
mirrored left to right; see [NNUE lineage](../docs/nnue_lineage.md).
The weight (64 MB) is not embedded in the executables or crates, because the
crates.io package limit is 10 MB; install it once as above. The CSA client does
not search default paths: tournament runs name the weight explicitly so the run
manifest records it.

## HalfKP r8 (previous)

`nn_r8` was the recommended weight of v0.5.8. Download the [compressed weight](https://github.com/kent-tokyo/sekirei/releases/download/v0.5.8/sekirei-halfkp-r8-v0.5.8.bin.xz)
and verify it against the [release card](sekirei-halfkp-r8-v0.5.8.json):

| File | SHA-256 |
|---|---|
| `.bin.xz` | `651f86c90202a0e4e04d7a45eb7014d712c7035388d6e084404c1ea0f8753811` |
| Decompressed `.bin` | `7fec7bc92b3d11c05f57468f544c959ed0feda0d6ecb7fb8c2dc615aa173f98b` |

It beat r7 in the standard SPRT (+33.9±17.9 Elo, H1). Load it as described for r9.

## HalfKP r7 (previous)

`nn_r7` was the recommended weight of v0.5.6 and v0.5.7, and v0.5.7 finds only
this file by itself. Download the [compressed weight](https://github.com/kent-tokyo/sekirei/releases/download/v0.5.6/sekirei-halfkp-r7-v0.5.6.bin.xz)
and verify it against the [release card](sekirei-halfkp-r7-v0.5.6.json):

| File | SHA-256 |
|---|---|
| `.bin.xz` | `ee749c9b4abd02b2cf0e39dedff1408850e9a74f53999d4d4b0500f159c950cd` |
| Decompressed `.bin` | `fcecc63b64f2ca64bc0af1a99e2bb9cefd1dccfe49d2b8edaca0afbe42c4e84f` |

It beat r6 in the standard SPRT (+35.4±13.3 Elo, H1) and scored +200.2±56.9
against the fixed YaneuraOu gauge (r6: +79.5±49.7). Load it as described for r9.

## HalfKP r6 (older)


Download the v0.5.0 [compressed weight](https://github.com/kent-tokyo/sekirei/releases/download/v0.5.0/sekirei-halfkp-r6-v0.5.0.bin.xz)
and [evidence bundle](https://github.com/kent-tokyo/sekirei/releases/download/v0.5.0/sekirei-halfkp-r6-v0.5.0-bundle.tar.xz).
Verify both against the [release card](sekirei-halfkp-r6-v0.5.0.json):

| File | SHA-256 |
|---|---|
| `.bin.xz` | `01623e1146293a3aa30a299d250865750d7b166a416cc46f2d1b8db3a48cbb8f` |
| Decompressed `.bin` | `634bdf527e7306045c8278df1d5311777561dfb09c1ebe6829ff3f4d883cc469` |
| `-bundle.tar.xz` | `b9e8c05a5a277e52c742a0461d26714a276c5d23b03ca264072aa3f6855a026c` |

Configure the USI GUI with the decompressed file's absolute path and
`FV_SCALE=24`. The equivalent commands to send to a fresh engine are:

```text
usi
setoption name EvalFile value /absolute/path/sekirei-halfkp-r6-v0.5.0.bin
setoption name FV_SCALE value 24
isready
```

Confirm the weight-load acknowledgement and `info string FV_SCALE 24`.
`NnueOutput` does not change HalfKP scores. The [qualification record](releases/README.md)
applies to its pinned 1T/4T native builds and conditions. r7, r8 and then r9
replaced r6 as the recommended weight; r6 has no general external-rating or WASM/mobile qualification.

## Historical flat weight

The repository contains [sekirei-nnue-v0.3.38.bin](sekirei-nnue-v0.3.38.bin)
and its [model card](sekirei-nnue-v0.3.38.json):

```bash
shasum -a 256 weights/sekirei-nnue-v0.3.38.bin
# 154ad1e4c8335b5e51a87af946d50a6789fbaf2d2568af58e85c6431e9d3797a
sekirei weights/sekirei-nnue-v0.3.38.bin
```

For a GUI, set `EvalFile` to the absolute path and `NnueOutput=absolute`
before `isready`. This artifact is retained for compatibility and experiments;
its historical results do not make it a recommended current weight, and the
self-play-only policy does not cover its teacher
([details](../docs/nnue_lineage.md#historical-flat-weight-v0338)).

An initial load failure reports an error and leaves material evaluation active.
To switch an already loaded weight, restart the engine. It never automatically
selects a different checkpoint.

## Licensing and historical candidates

All distributed weights are [CC BY 4.0](../NNUE-LICENSE.md), separate from the
MIT OR Apache-2.0 source. Preserve each model card's attribution when
redistributing or adapting its artifact.

The local `nn_r3` binary is not distributed in Git. Its
[candidate card](candidates/sekirei-halfkp-r3.json) and
[historical gate](../docs/experiments/nnue_r3_material_gate_v0.3.68/README.md)
retain its identity and limited evidence; they do not authorize a new trial,
distribution, or default adoption.
