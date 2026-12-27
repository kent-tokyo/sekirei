# v0.5.8のr6固定探索計測

2026-12-27、Apple M4で測定。探索の速度、枝刈り、詰みの再現を個別に記録した。
探索変更の棋力判定は[標準SPRT](../strength_testing.md)のr6同士、0対+10、
最大20,000局で行う。同じ固定ノード探索を再現する高速化は同文書の速度比較で判定する。

## 固定時間・固定ノード

v0.5.8（`c2d7799`）のarm64リリースビルドと公開r6
（SHA-256 `634bdf527e7306045c8278df1d5311777561dfb09c1ebe6829ff3f4d883cc469`）を使用。
両条件とも`FV_SCALE=24`、1スレッド、Hash 64 MB、定跡なし、`SpecTopN=0`。
[`gauge.sfen`](../yardstick/gauge.sfen)の10・30・50・70・90番目を3巡し、
最初に1,000ノードでウォームアップした。各測定の前に`usinewgame`と`isready`を送った。

| USIコマンド | 最終`info`の深さ | 最終`info`のノード数 | 最終`info`のNPS | `go`から`bestmove`まで |
|---|---:|---:|---:|---:|
| `go byoyomi 200` | 16 | 245,760 | 1,638,400 | 151.4 ms |
| `go nodes 1000000` | 19 | 1,000,000 | 1,589,825 | 629.5 ms |

各列は15検索の中央値。秒読み200 msは指定した持ち時間で、探索が使った時間は151.4 msだった。
[既存のv0.5.8の速度測定](../benchmarks.md)
はr8を使い、1手5秒で測った。

## M4のサンプリング

同じバイナリと設定で10・50・90番目の局面を`go infinite`で読み、
`/usr/bin/sample PID 3 1`で局面ごとに3秒間サンプリングした。
`sekirei-search`スレッドの合計7,658サンプルを分母に、スタック先頭の関数ごとに集計した。

| 関数 | サンプル数 | 比率 |
|---|---:|---:|
| V2通常探索の`node` | 1,366 | 17.8% |
| `HalfKpNetwork::forward` | 1,251 | 16.3% |
| `HalfKpAcc::refresh_perspective` | 604 | 7.9% |
| `mate_in_one` | 583 | 7.6% |
| `Board::materialize_hkp` | 500 | 6.5% |
| V2指し手ソートの`quicksort` | 464 | 6.1% |
| `quiescence_with_pending` | 308 | 4.0% |
| `attackers_to_square` | 292 | 3.8% |
| `push_promotable_targets_fast` | 275 | 3.6% |
| `is_attacked_with_occupancy` | 174 | 2.3% |
| `see_exchange` | 144 | 1.9% |
| `V2MoveToken::undo`、`play_main` | 256 | 3.3% |
| `Tt::probe_pv`、`Tt::store_flags` | 180 | 2.4% |

インライン化された処理は呼び出し元に含まれ、出現が少ない関数は`sample`の一覧から省かれる。
v0.5.8以降のmainには、部分ソート（[#379](https://github.com/kent-tokyo/sekirei/pull/379)）、
玉移動時のHalfKP差分計算（[`493f6dd`](https://github.com/kent-tokyo/sekirei/commit/493f6dd)）、
SEEの閾値による早期終了（[`cbb4c3e`](https://github.com/kent-tokyo/sekirei/commit/cbb4c3e)）が入った。
次の高速化を比較するときは、その変更の直前のmainを基準にする。

## 最新mainでの枝刈りと探索順序

`2cdaf63`上の`cut_profile`を使い、同じr6と尺度24、1スレッド、Hash 64 MBで
`gauge.sfen`の1番目から5局面おきに20局面を深さ12まで読んだ。

```sh
awk 'NF && !/^#/ {n++; if(n % 5 == 1) print "position " $0}' docs/yardstick/gauge.sfen > /tmp/sekirei-cut-positions.sfen
cargo build --release --locked -p sekirei-core --example cut_profile
target/release/examples/cut_profile "$R6" /tmp/sekirei-cut-positions.sfen 20 12 24 --json
```

| 既存カウンターの集計 | 件数 |
|---|---:|
| ノード数（全20局面） | 590,827 |
| 通常探索の呼び出し | 376,805 |
| 通常探索の早期終了：逆フゥティリティ | 162,462 |
| 同：TT | 18,121 |
| 同：ProbCut | 7,784 |
| 同：Null Move | 6,672 |
| 同：Razoring | 822 |
| LMPで静かな手の段階を省略したノード | 2,668 |
| LMRの短縮探索 / 全深さでの再探索 | 174,226 / 5,924（3.4%） |
| 最初の手でのβカット / 全βカット | 91,069 / 99,777（91.3%） |
| 静止探索の呼び出し / TT / stand-pat / delta | 211,710 / 30,751 / 76,752 / 0 |

静かな手の段階を省略した件数はノード単位。LMP・履歴・SEEで除外された個々の手は
この集計から数えられない。#280の読み筋を追う際は個別の除外理由も計測する。

## Issue #280の再現

[#280](https://github.com/kent-tokyo/sekirei/issues/280)の公開Floodgate由来のSFENをそのまま使用。
新規局面としてロードし、r6の通常USI探索で`go nodes 1000000`、詰み専用探索で`go mate 3000`を送った。

| 局面 | v0.5.8の通常探索 | `2cdaf63`の通常探索 | 両版の`go mate` |
|---|---|---|---|
| 2023-01-18 | `3e2d`、cp +480、深さ15、1,000,000ノード | `3e2d`、cp +470、深さ16、1,000,000ノード | `2b2a+`、詰み、134ノード |
| 2017-10-30 | `G*8c`、mate 13、深さ11、153,600ノード | `G*8c`、mate 13、深さ9、17,812ノード | `G*8c`、詰み、22ノード |

`go mate`が返した読み筋はどちらも7手で、#280の旧詰みAPIが報告した手数とは測定対象が異なる。
2023年局面では、`2cdaf63`の`sekirei-search-diagnostic --root-move 2b2a+`でも
100万ノードで通常探索は詰みスコアを返さなかった（cp +208）。`--disable-lmr`を加えた場合も
同じノード上限で詰みスコアは出なかった（cp +659）。この条件では、詰み初手をルートで優先するだけでも、
LMRを止めるだけでも解消しない。両局面は原因分析用で、対局での改善幅は標準SPRTで測る。
