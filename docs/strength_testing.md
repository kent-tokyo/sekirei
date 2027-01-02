# 標準の棋力テスト

棋力に影響しうる変更は、この文書の手順だけで採否を決めます（2026-11-27にユーザー承認）。
実験ごとの事前契約、ハッシュ固定の計画書、独立確認集合、ホスト負荷待ちのゲートは不要です。
ルールの要約は[AGENTS.md](../AGENTS.md)にあります。

## 共通の条件

| 項目 | 値 |
|---|---|
| 評価関数 | 両者ともr6（`sekirei-halfkp-r6-v0.5.0.bin`、`FV_SCALE=24`）。入手は[weights/README.md](../weights/README.md) |
| スレッド | 各エンジン1（`--threads-a 1 --threads-b 1`） |
| Hash | 64 MB（既定値） |
| 開始局面 | [固定の開始局面](yardstick/README.md)。SPRTは`docs/yardstick/sprt.sfen`（500局面）、ゲージは`docs/yardstick/gauge.sfen`（100局面） |
| ビルド | `cargo build --release`。比較する2つのバイナリは同じビルド設定で作る |

対局には`scripts/run_parallel_sprt.py`を使います。色を入れ替えた2局を1組として、
複数の組を同時に指します。同時対局数の既定値は「性能コア数 − 1」です（`--concurrency`で変更可）。
`run_ab_match.py`でも同じSPRTを実行できますが、1局ずつなので時間がかかります。

## 1. 変更の採否：SPRT（Sekirei同士）

ベースライン（変更前のmain）と変更後のバイナリを対局させます。

```bash
R6=/absolute/path/sekirei-halfkp-r6-v0.5.0.bin
python3 scripts/run_parallel_sprt.py \
  --engine1 target/candidate/sekirei --engine2 target/baseline/sekirei \
  --option-both EvalFile="$R6" --option-both FV_SCALE=24 \
  --positions docs/yardstick/sprt.sfen --byoyomi 200 \
  --sprt 0,10 --pairs 10000 --out-dir target/sprt/<変更名>
```

- **H1採択**：マージしてよい。
- **H0採択、または10,000組（20,000局）で未決着**：不採用。同じ変更を再実行して合格を狙わない。修正した変更は新しいテストとして最初から実行する。
- 結果（LLR、勝敗分、対局数、両バイナリのコミット）をPRの説明に貼る。

結果は`summary.json`（判定、LLR、勝敗、両バイナリのSHA-256）と`pairs.jsonl`に残ります。

### 中断した実行の再開

再起動などで切れた実行は、同じコマンドに`--resume`を付けて続きから指します
（2026-12-22にユーザー承認）。バイナリ、対局ランナー、開始局面、オプション（重みは
中身のSHA-256）、持ち時間、SPRT設定、組数上限、同時対局数、CPUがすべて同じで、
判定がまだ出ていない場合だけ再開できます。指し終えた組は引き継ぎ、指している
途中だった組は最初から指し直します。判定が出るまで再開を続け、途中の成績を見て
最初からやり直すことはしません。マシンが過負荷だった場合や、再開が拒否された
場合は、新しいテストとして最初から実行します。

再開には`summary.json`、`pairs.jsonl`と、**同じバイナリそのもの**が必要です
（再ビルドするとハッシュが変わることがあります）。クラウドで実行する場合は、
3つとも再起動で消えない場所に控えます。

評価関数の候補を比べるときは、両者を同じバイナリにして`--option1 EvalFile=<候補>`・
`--option2 EvalFile=<現行の推奨重み>`のように評価関数だけを変えます（r7はこの方法でr6に勝ちました）。
探索の変更は上のとおり両者r6で測ります。

### GitHub Actionsで実行する

`SPRT`ワークフロー（`.github/workflows/sprt.yml`、手動起動）でも実行できます。
ベースと候補のコミット、`sprt`（`0,10`または`-10,0`）、持ち時間`clock`
（既定は`--byoyomi 200`）を指定します。ビルドは両者とも`x86-64-v3`です。

`lane`（`a`か`b`、既定は`a`）が違う実行は同時に進みます。同じレーンは順番待ちで、
待てるのは1件だけです。1レーンが同時に使うランナーは4台までなので
（`sprt-round.yml`の`max-parallel`）、2レーンでもアカウント共通の20台の枠のうち
8台に収まり、残りをほかのCIが使えます。

8つのシャードがそれぞれ別の組を1時間指します（`--only`、同時3局）。4つずつ
進むので1ラウンドは約2時間で、ラウンドごとに
`scripts/judge_sprt_shards.py`が全部の組を組の番号順に合算して判定します。
境界に達するか10,000組になるまで、最大4ラウンド続けます。1組の2局は同じ
ランナーで指すので、CPUがランナーごとに違っても両者の条件は同じです。
判定は各`judge`ジョブのサマリーに出ます。結果は`sprt-shard-*`、バイナリは
`sprt-binaries`アーティファクトに残ります。各シャードの成果物には、指し手をあとから調べられるよう、
対局の棋譜（CSA）をまとめた`pairs.zipdata`も30日間残ります。学習に使う場合は、品質を別に確かめます。

### 強さを変えない変更（非退行テスト）

リファクタリング・単純化・高速化など、強くなることを狙わない変更は
`--sprt=-10,0`（`=`が必要）で実行し、H1採択ならマージします。

### 探索結果が一致する高速化（SPRT不要）

同じノード数の探索が変更前と完全に一致する高速化は、SPRTなしで採用できます。

```bash
python3 scripts/compare_engine_speed.py \
  --baseline target/baseline/sekirei --candidate target/candidate/sekirei --evalfile "$R6"
```

- 全局面で`info`行（深さ、ノード数、評価値、読み筋）と最善手が一致し、速度向上の
  95%区間が0より上なら採用します（終了コード0）。
- 大会で使う機種（現在はApple M4）で測ります。他の対局や学習は止めておきます。
- 一致しない変更、または速くなったと示せない変更には使えません。非退行テストに回します。
- 結果の出力と両バイナリのコミットをPRの説明に貼ります。

ローカルで重い処理が途中から始まる場合は、同じコマンドに
`--idle-only --checkpoint target/speed-check.json`を加えます。対局・学習用の
バイナリやビルドが動き始めたら計測を止め、両版を交互に4回読ませ終えた
比較だけを保存します。同じMacで、両バイナリ・r6・局面と測定設定が
一致する場合は、同じコマンドに`--resume`を加えて続きから測れます。
途中で探索結果が一致しなかった比較は再開できません。

### 判定幅と上限の根拠

2026-12-24にユーザー承認で、`0,5`・`-5,0`・上限5,000組から現在の値に変えました。
`--sprt`の値はBayesEloで、組の引き分け率が約63%だと、通常のEloではその約0.6倍です
（10 → 約6 Elo）。以前の設定では、強くなる変更も上限で落ちていました。
#355の引き分け率を使ったシミュレーションでのH1採択率です（各2,000〜4,000回）。

| 本当のElo差 | `0,5`・5,000組 | `0,10`・10,000組 | `-5,0`・5,000組 | `-10,0`・10,000組 |
|---:|---:|---:|---:|---:|
| −5 | — | — | 1%未満 | 8% |
| 0 | 1%未満 | 3% | 1% | 75% |
| +5 | 5% | 60% | 25% | ほぼ100% |
| +10 | 49% | 99% | 83% | — |

以前の設定で出た判定はそのまま残し、新しい設定で判定し直しません。

## 2. 版ごとの進捗：YaneuraOuゲージ

リリースや大きな変更のあとに、固定した相手との成績でEloを追跡します。

```bash
python3 scripts/run_parallel_sprt.py \
  --engine1 target/release/sekirei \
  --option1 EvalFile="$R6" --option1 FV_SCALE=24 \
  --engine2 /path/to/YaneuraOu \
  --option2 EvalDir=/path/to/r6-evaldir --option2 FV_SCALE=24 --option2 USI_Hash=64 \
  --option2 NodesLimit=160000 --option2 USI_OwnBook=false --option2 BookFile=no_book \
  --option2 NetworkDelay=0 --option2 NetworkDelay2=0 --option2 MinimumThinkingTime=1 \
  --positions docs/yardstick/gauge.sfen --pairs 100 --byoyomi 1000 \
  --out-dir target/gauge/<版>
```

- YaneuraOuのバイナリと`--nodes-limit`は一度決めたら変えません（初回に勝率が50%前後になる値を選ぶ）。
  変えた場合は過去の値と比較しません。
- 結果（勝率、Elo差と95%区間、版、コミット）は版ごとに[ベンチマーク](benchmarks.md)へ1行追記します。
- ゲージは進捗の記録用です。変更の採否には使いません。

同じゲージで測った2版の差は、開始局面を対応させて計算できます。

```bash
python3 scripts/compare_yaneuraou_gauges.py target/gauge/<基準版> target/gauge/<比較版>
```

同じ開始局面の先後2局をまとめ、基準版と比較版で同じ組を再抽出して95%区間を求めます。
Elo差は固定のやねうら王に対する成績の差です。片方が全勝または全敗になる再抽出がある場合は、
得点率差の区間を使います。
標準SPRTを通過した探索パラメータや補助モデルをUSIオプションで指定して測る場合は、
比較コマンドに変更ごとの `--candidate-option NAME=VALUE` を加えます。
宣言は比較版に記録された設定値やファイルのハッシュと照合し、対戦相手、持ち時間、開始局面、
対局の並列度などは引き続き一致を求めます。


| 固定値 | 値 |
|---|---|
| YaneuraOu binary SHA-256 | `83ed10ca6708eda4dd7984096ebdd0adebcee115f4085eb0c003d169a4e5f26c` |
| `NodesLimit` | 160000 |
| `EvalDir` | r6を`nn.bin`という名前で置いたディレクトリ |

`NodesLimit`は、gauge.sfenで各20組（1手1秒、Apple M4・3並列）を試して選びました。
Sekireiの得点率は10000で97.5%、20000で95.0%、40000で97.5%、80000で70.0%、
160000で60.0%でした。35〜65%に入った最初の値です。

## 判定の記録

この手順で判定した変更です。詳細は各PRの説明・コメントにあります。

| 日付 | 変更 | 判定 | 組数 | Elo | 記録 |
|---|---|---|---|---|---|
| 2026-12-01 | 候補A（HalfKP 256x2、r6の自己対局で学習）vs r6 | H1採択 → `nn_r7`としてv0.5.6で公開 | 1,315 | +35.4±13.3 | [NNUEの系譜](nnue_lineage.md) |
| 2026-12-03 | 候補B（HalfKP 512x2、同じデータ）vs 候補A | 上限到達（LLR +2.42）→ 不採用 | 5,000 | +8.6±6.8 | [NNUEの系譜](nnue_lineage.md) |
| 2026-12-04 | rootの短手数詰み探索 | 上限到達（LLR −0.69）→ 不採用 | 5,000 | −0.1±6.8 | [#314](https://github.com/kent-tokyo/sekirei/pull/314) |
| 2026-12-08 | 探索内部での3手詰め判定 | H0採択 → 不採用 | 842 | −50.3±16.8 | [#322](https://github.com/kent-tokyo/sekirei/pull/322) |
| 2026-12-23 | 枝刈り・削減の探索パラメータ14個をSPSAで再調整（r6、100 ms、2万局） | H1採択（LLR +2.95） → 採用 | 4,025 | +12.7±7.6 | [#333](https://github.com/kent-tokyo/sekirei/pull/333)（`66b06e1` vs `3127f36`、クラウドで`--resume`を使い実行） |
| 2026-12-23 | `sekirei-csa`の時間管理をUSIと共通化し、`Max_Moves`を読む（`TimePolicy` Standard vs CsaLegacy、r6、フィッシャー9秒+0.05秒＝180:1） | H1採択（LLR +2.97） → 採用 | 2,356 | +19.7±9.9 | [#323](https://github.com/kent-tokyo/sekirei/pull/323)（`715c950`、クラウドで`--resume`を使い最初から実行。過去に中断した3回は合算していない） |
| 2026-12-23 | 4スレッドのLazy SMP vs `Searcher`単体（`sekirei-csa`の従来の探索。両者USI、`Threads=4`、200 ms、同時1組。1スレッドの標準テストでは測れないための特例） | H1採択（LLR +2.96） → `sekirei-csa`をLazy SMPへ | 205 | +246±41 | `f002e46`のバイナリ、クラウド4 vCPU |
| 2026-12-24 | 候補D（HalfKP 256x2、r7と同じデータで教師に勝敗を20%混ぜて学習、`--lam 0.8`）vs r7 | H0採択（LLR −2.95） → 不採用 | 694 | −63.0±18.6 | [NNUEの系譜](nnue_lineage.md) |
| 2026-12-24 | 未調整の探索パラメータ16個（削減量、ProbCut、捕獲のfutility、history）をSPSAで調整（r6、100 ms、2万局） | H1採択（LLR +2.95） → 採用 | 2,073 | +22.7±10.6 | [#356](https://github.com/kent-tokyo/sekirei/pull/356)（`84e754b` vs `a66620e`、GitHub Actions run 51507119444） |
| 2026-12-24 | 探索で手を戻すとき、HalfKPアキュムレータを再計算せず書き戻す高速化（r6、非退行`-5,0`。固定ノード探索の結果は一致、M4で+1.4% NPS） | 上限到達（LLR +1.12） → 規則上は不採用。ユーザー判断で今回だけ採用 | 5,000 | +1.8±6.8 | [#355](https://github.com/kent-tokyo/sekirei/pull/355)（`2cea932` vs `a66620e`、GitHub Actions run 51481586707 → 51587575328 → 51643182825） |
| 2026-12-25 | 持ち時間＋秒読みの対局で持ち時間を使うようにする（r6、持ち時間15秒＋秒読み0.2秒。秒読みだけの標準条件では差が出ないための特例） | H1採択（LLR +2.95） → 採用 | 136 | +179.1±47.3 | `0a9748a` vs `08afbe7`、クラウドで`--resume`を使い実行 |
| 2026-12-26 | 候補F（r7と同じデータと手順で、学習局面の半分を左右反転、`--mirror`）vs r7 | H1採択（LLR +2.99） → `nn_r8`としてv0.5.8で公開 | 731 | +33.9±17.9 | [NNUEの系譜](nnue_lineage.md)（両者`023208f`、クラウドで`--resume`を使い実行） |
| 2026-12-26 | quiet手を深さに応じた点数以上だけ並べ替える高速化（r6、非退行`-10,0`、M4で+4.0±1.4% NPS） | H1採択（LLR +2.96） → 採用 | 1,297 | +13.7±13.4 | [#379](https://github.com/kent-tokyo/sekirei/pull/379)（`3969784` vs `b2876a6`、GitHub Actionsの実行51818515977） |
| 2026-12-26 | USIとcoreのsearch.rs・movegen.rsのファイル分割（非退行`-10,0`。固定ノード探索の結果は一致） | 上限時間で未決着（LLR +1.03）。再開は実行機のCPU不一致で失敗 → ユーザー判断で今回だけSPRTなしで採用 | 2,131 | +0.6±10.4 | [#374](https://github.com/kent-tokyo/sekirei/pull/374)（`9e396e2` vs `17b3cf4`、GitHub Actions run 51776336459） |
| 2026-12-27 | SEARCH_V2のquiet手の並べ替えに、安い駒の利きを使う（取られるマスへの手を後回し、当たりの駒を逃がす手を先に。r6） | H1採択（LLR +2.98） → 採用 | 1,489 | +18.9±12.5 | [#407](https://github.com/kent-tokyo/sekirei/pull/407)（`3fdc149` vs `6beba95`、クラウドで`--resume`を使い実行） |
| 2026-12-27 | 既定オフだった探索の設定4個をまとめて有効化（`QS_TT` 3、`QS_FUT_MARGIN` 200、`V2_SHAPE` 4、`V2_FH_BLEND` 1。24個をまとめて比べた予備対局で選定。r6） | H1採択（LLR +2.99） → 採用 | 641 | +37.5±19.1 | [#409](https://github.com/kent-tokyo/sekirei/pull/409)（`21cacb0` vs `2e1d054`、クラウドで実行） |
| 2026-12-26 | 新しい対局で探索スタックを消し、前局の記録が残らないようにする（r6、非退行`-10,0`） | H1採択（LLR +2.95） → 採用 | 7,511 | -0.2±5.5 | [#375](https://github.com/kent-tokyo/sekirei/pull/375)（`0bc4ee7` vs `fd4464d`、GitHub Actions run 51929505998） |
| 2026-12-27 | 持ち時間のある対局で、最善手の安定度と評価値の下降に応じてsoft limitを伸縮する（`TM_MODE` 1、r6、持ち時間9秒＋加算0.05秒） | H1採択（LLR +2.95） → 採用 | 2,574 | +10.7±9.5 | [#406](https://github.com/kent-tokyo/sekirei/pull/406)（`1cc1124` vs `6beba95`、GitHub Actions run 51931731220） |
| 2026-12-27 | SEARCH_V2から静止探索へ直前の手を渡す（取り返しの手が`QS_FUT_MARGIN`で誤って省かれる不具合の修正。#409はこの不具合を含んだ状態で測定。r6、非退行`-10,0`） | H1採択（LLR +2.97） → 採用 | 3,829 | +3.0±7.8 | [#410](https://github.com/kent-tokyo/sekirei/pull/410)（`6b607db` vs `01066b8`、GitHub Actions run 52000453784） |
| 2026-12-27 | 候補G（r7の新しい自己対局約6,080万局面で学習、`--fact --mirror --lam 1.0`）vs `nn_r8` | H1採択（LLR +2.95） → `nn_r9`としてv0.5.9で公開 | 487 | +47.4±22.0 | [NNUEの系譜](nnue_lineage.md)（両者`e04e1da`、クラウドで実行） |
| 2026-12-28 | 拘束された玉への接触王手打ちのLMR削減を制限（r6） | H1採択（LLR +2.95） → 採用 | 8,853 | +5.5±5.1 | [#421](https://github.com/kent-tokyo/sekirei/pull/421)（`bdde089` vs `748d764`、GitHub Actions run 52121693373） |
| 2026-12-28 | ProbCutのmarginを深さに応じて変える（r6） | H0採択（LLR −2.94） → 不採用 | 1,265 | −14.2±13.5 | [#428](https://github.com/kent-tokyo/sekirei/pull/428)（`c25dada` vs `748d764`、GitHub Actions run 52145338671） |
| 2026-12-28 | ルートでの詰み証明の一連の変更（r6） | H0採択（LLR −2.99） → 不採用 | 2,835 | −4.6±9.0 | [#499](https://github.com/kent-tokyo/sekirei/pull/499)（#437 #485 #489 #496を含む。`099cb01` vs `0758e8a`、GitHub Actions run 52202544451） |
| 2026-12-29 | SEARCH_V2のLMR 6項目をSPSAで調整（r6、100 ms、2万局、シード1） | H0採択（LLR −2.95） → 不採用 | 3,220 | −3.7±8.5 | `RED_SCALE` 428、`RED_BASE` 1033、`RED_NONIMP` 199、`TTPV_R` 2891、`CUT_R` 2959、`STAT_R` 1110。両者`81a4093`、M4で3組並列 |
| 2026-12-29 | 同じ6項目をBSPSAで調整（同じ条件） | H0採択（LLR −2.96） → 不採用 | 2,085 | −7.1±10.5 | `RED_SCALE` 361、`RED_BASE` 964、`RED_NONIMP` 351、`TTPV_R` 2403、`CUT_R` 2503、`STAT_R` 975。両者`81a4093`、M4で3組並列。両候補とも不採用のため直接対局はなし |
| 2026-12-28 | 短い持ち時間で期限の確認を細かくし、1手の上限を残り時間に抑える（非退行`-10,0`） | H0採択（LLR −2.95） → 不採用 | 1,394 | −18.5±12.9 | [#478](https://github.com/kent-tokyo/sekirei/pull/478)（#474を含む）（`0688988` vs `37d3065`、GitHub Actions run 52222308770） |
| 2026-12-28 | 次の反復が持ち時間に収まるかを予測して打ち切る | H0採択（LLR −2.95） → 不採用 | 1,936 | −8.5±10.9 | [#424](https://github.com/kent-tokyo/sekirei/pull/424)（`f0e4e33` vs `748d764`、GitHub Actions run 52237183320） |
| 2026-12-28 | 静止探索だけで済むnull moveがちょうどbetaを返したら、実手も読む（r6） | H0採択（LLR −2.96） → 不採用 | 5,480 | −1.5±6.5 | [#468](https://github.com/kent-tokyo/sekirei/pull/468)（`50fb195` vs `748d764`、GitHub Actions run 52261468117） |
| 2026-12-28 | 最善手が占めるノード数の割合でsoft limitを伸縮する（r6） | 上限10,000組で未決着（LLR −0.86） → 不採用 | 10,000 | +2.5±4.8 | [#435](https://github.com/kent-tokyo/sekirei/pull/435)（`c4e8546` vs `748d764`、GitHub Actions run 52245503613） |
| 2026-12-29 | 相手玉に隣接する損のない王手打ちを、手数による枝刈りから除く（r6） | H0採択（LLR −2.94） → 不採用 | 3,072 | −3.9±8.7 | [#466](https://github.com/kent-tokyo/sekirei/pull/466)（`d7cafaf` vs `f929302`、GitHub Actions run 52312732760） |
| 2026-12-29 | 唯一の王手回避を、1つの読み筋で1回だけ延長する（r6） | 上限10,000組で未決着（LLR +0.74） → 不採用 | 10,000 | +3.6±4.8 | [#460](https://github.com/kent-tokyo/sekirei/pull/460)（`1239af3` vs `748d764`、GitHub Actions run 52295573138） |
| 2026-12-29 | 玉からの相対位置で引くquiet打ちの履歴を加える（r6） | H0採択（LLR −2.99） → 不採用 | 2,373 | −6.1±9.9 | [#439](https://github.com/kent-tokyo/sekirei/pull/439)（`a22f7da` vs `748d764`、GitHub Actions run 52345506848） |
| 2026-12-29 | 深さ8以上で子局面の置換表を先に引いて打ち切る（r6） | H0採択（LLR −2.95） → 不採用 | 2,511 | −5.1±9.6 | [#433](https://github.com/kent-tokyo/sekirei/pull/433)（`9b40885` vs `748d764`、GitHub Actions run 52380835626） |
| 2026-12-29 | 静止探索の王手回避で、安全な逆王手を先に読む（r6） | H0採択（LLR −2.95） → 不採用 | 3,720 | −2.1±7.9 | [#449](https://github.com/kent-tokyo/sekirei/pull/449)（`b07750c` vs `748d764`、GitHub Actions run 52380815979） |
| 2026-12-29 | 持ち時間の調整: ルートの最善手の差が小さいときにsoft limitを延ばす（#474を除いて載せ直し） | H0採択（LLR −2.97） → 不採用 | 5,437 | −1.2±6.5 | [#475](https://github.com/kent-tokyo/sekirei/pull/475)（`a2d04ff` vs `2f972fa`、GitHub Actions run 52400245283） |
| 2026-12-29 | 持ち時間のある対局で、合法手が1つなら探索せずに指す（非退行`-10,0`） | 上限10,000組で未決着（LLR +1.24） → 不採用 | 10,000 | −1.9±4.8 | [#479](https://github.com/kent-tokyo/sekirei/pull/479)（`17d0d04` vs `37d3065`、GitHub Actions run 52408976729） |
| 2026-12-31 | 履歴補正だけで評価値がβに届いた局面はRFPで打ち切らない（r6） | H1採択（LLR +2.96） → 採用可 | 1,339 | +19.5±13.2 | [#557](https://github.com/kent-tokyo/sekirei/pull/557)（`46daa14` vs `e0ea506`、クラウドのコンテナ） |
| 2027-01-01 | 学習した小型MLPの順位を、残り深さ4以上で静かな手の点数に足す（r6） | H0採択（LLR −2.96） → 不採用 | 1,068 | −18.1±14.7 | [next-eval T4の記録](experiments/next_eval_t4_sprt.md)（両者`81f00a6`、候補だけに試作を追加、クラウドのコンテナ） |
| 2027-01-01 | 履歴補正だけで評価値がβに届いた局面はRFPで打ち切らない（採用済みの変更を**r9**で確認） | H1採択（LLR +2.97） | 532 | +43.0±21.0 | [r9での記録](experiments/next_eval_phase2_r9.md)（`46daa14` vs `e0ea506`、クラウドのコンテナ） |
| 2027-01-01 | ルートの手への相手の応手（ply 1）だけ、後回しにした手の削減を弱める（r6） | 上限10,000組で未決着（LLR −1.50） → 不採用 | 10,000 | +1.7±4.8 | [記録](experiments/next_opponent_reply_depth.md)（`c64e217` vs `3f39cfa`、GitHub Actions run 53046815456） |
| 2027-01-01 | 履歴補正だけで評価値がβに届いた局面ではnull moveを打たない（r6） | 上限10,000組で未決着（LLR +1.01） → 不採用 | 10,000 | +3.7±4.8 | [枝刈りの誤判定調査](experiments/prune_study.md)（`a070b40` vs `db7e7eb`、GitHub Actions run 53118860984） |
| 2027-01-01 | cutノードでrazoringしない（r6） | H0採択（LLR −2.94） → 不採用 | 7,985 | +0.2±5.4 | [枝刈りの誤判定調査](experiments/prune_study.md)（`49f6b75` vs `db7e7eb`、GitHub Actions run 53118863054） |
| 2027-01-01 | cutノードで駒取りのfutilityをしない（r6） | H0採択（LLR −2.99） → 不採用 | 2,377 | −6.0±9.9 | [枝刈りの誤判定調査](experiments/prune_study.md)（`9cf1672` vs `db7e7eb`、GitHub Actions run 53118897467） |
| 2027-01-02 | 同じ対局の後の評価値でならした教師ラベルで学習した評価関数（候補S）をr9と比べる | H0採択（LLR −2.95） → 不採用 | 952 | −18.8±15.5 | [記録](experiments/label_quality.md)（両者`f33fb19f`、クラウドのコンテナ） |

## 未決定の項目

なし。ゲージの固定値は2026-11-28に上の表のとおり決めました。

決まったらこの文書を更新し、[AGENTS.md](../AGENTS.md)は変えずに済むようにします。
