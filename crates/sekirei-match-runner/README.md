# sekirei-match-runner

Plays matches between USI shogi engines and judges them with a paired SPRT.
The binary is `sekirei-match`.

```bash
cargo install sekirei-match-runner
```

`sekirei-match pairs` plays many colour-reversed pairs at once and stops at the
SPRT verdict:

```bash
sekirei-match pairs --engine1 new --engine2 old --positions openings.sfen \
  --byoyomi 200 --pairs 10000 --concurrency 3 --sprt 0,10 --out-dir result
```

It writes `summary.json` and `pairs.jsonl`; `--resume` continues a run that was
cut off. `sekirei-match pairs --help` lists the options.

USIエンジン同士を対局させ、paired SPRTで判定するツールです。

Part of [Sekirei](https://github.com/kent-tokyo/sekirei), a shogi (Japanese
chess) engine written in safe Rust. [Website](https://sekirei.org/) ·
[API documentation](https://docs.rs/sekirei-match-runner) ·
[Source](https://github.com/kent-tokyo/sekirei)

License: MIT OR Apache-2.0.
