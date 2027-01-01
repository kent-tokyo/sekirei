# sekirei-stats

Elo estimates with error bars and the paired sequential probability ratio test (SPRT) for engine-versus-engine matches.

対局結果からEloとpaired SPRTを計算します。

`sekirei-stats rank FILE` ranks openings or settings from lines of
`name wins draws losses`: score, a 95% interval that holds for all lines at
once, the probability of being the best, and which one to play next.

Part of [Sekirei](https://github.com/kent-tokyo/sekirei), a shogi (Japanese
chess) engine written in safe Rust. [Website](https://sekirei.org/) ·
[API documentation](https://docs.rs/sekirei-stats) ·
[Source](https://github.com/kent-tokyo/sekirei)

License: MIT OR Apache-2.0.
