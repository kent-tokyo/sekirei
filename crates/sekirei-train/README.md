# sekirei-train

NNUE training for shogi. The main binary is `train`; run it with `--help` for the options.

The trainer can read CSA game records, but Sekirei's recommended networks learn
only from its own self-play
([lineage](https://github.com/kent-tokyo/sekirei/blob/main/docs/nnue_lineage.md)).

将棋用NNUEの学習パイプラインです。

Part of [Sekirei](https://github.com/kent-tokyo/sekirei), a shogi (Japanese
chess) engine written in safe Rust. [Website](https://sekirei.org/) ·
[API documentation](https://docs.rs/sekirei-train) ·
[Source](https://github.com/kent-tokyo/sekirei)

License: MIT OR Apache-2.0.
