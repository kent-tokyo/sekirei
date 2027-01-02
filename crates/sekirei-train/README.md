# sekirei-train

NNUE training for shogi. The main binary is `train`; run it with `--help` for the options.

The trainer can read CSA game records, but Sekirei's recommended networks learn
only from its own self-play
([lineage](https://github.com/kent-tokyo/sekirei/blob/main/docs/nnue_lineage.md)).

`train-halfkp` trains the HalfKP networks the engine ships with from
`halfkp_pack` records, on the CPU and without Python. It is a port of
[`train_halfkp.py`](https://github.com/kent-tokyo/sekirei/blob/main/scripts/train_halfkp.py),
which trained every released weight so far; see the
[comparison](https://github.com/kent-tokyo/sekirei/blob/main/docs/experiments/halfkp_rust_trainer.md).
Build it with `RUSTFLAGS="-C target-cpu=native"`, and with
`--features positions-zstd` to read `.zst` files.

将棋用NNUEの学習パイプラインです。`train-halfkp`は、配布している重みと同じHalfKPネットをPythonなしで学習します。

Part of [Sekirei](https://github.com/kent-tokyo/sekirei), a shogi (Japanese
chess) engine written in safe Rust. [Website](https://sekirei.org/) ·
[API documentation](https://docs.rs/sekirei-train) ·
[Source](https://github.com/kent-tokyo/sekirei)

License: MIT OR Apache-2.0.
