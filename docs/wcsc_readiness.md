# WCSC参加準備

世界コンピュータ将棋選手権（WCSC）に出場するための機能・試験・届出の確認表です。
目標の電竜戦も同じCSAプロトコルで、ここの機能・試験の多くがそのまま当てはまります。電竜戦の公式ルール（持ち時間・最大手数など）は2026-12-09時点でクラウド環境から取得できず未確認です。
WCSC37の規定は2026-12-03時点で未公表なので、[第36回の参加者募集](https://www.computer-shogi.org/wcsc36/cfp.html)
と大会ルール（`rule.pdf`）を基準にしています。37回の規定が出たら差分を確認し直します。

## 第36回の主な条件

| 項目 | 第36回 | Sekireiでの扱い |
|---|---|---|
| 接続 | CSAサーバプロトコル | `sekirei-csa` |
| 持ち時間 | 15分＋1手5秒（フィッシャー） | `Total_Time`/`Increment`をGame_Summaryから読む |
| 日程 | 一次8局、二次9局、決勝7局 | 1日最大9局。下の連続稼働試験で確認 |
| 申込 | 1月31日締切、参加費1万円 | 37回の告知待ち |
| 届出 | 3月31日までに使用機材と、他者のプログラム・データの利用を説明するアピール文書 | 下の「依存物と評価データ」を元に作る |
| 保存義務 | 対戦に使った全版の実行ファイル・データと、思考部のソース全体を決勝翌日から1年保存（第30条第1項） | 下の「大会版の保存」 |
| 決勝 | 主要開発者1名以上の現地参加が必須 | 運用で対応 |
| 持ち込み機材 | 複数PC、1000W超、70dB超は事前申請 | Mac 1台なら不要 |

## 対局プログラムに求められる機能

| 機能 | 対応 | 方法 |
|---|---|---|
| 任意の局面・手番から開始 | 済 | CSA: サーバの`BEGIN Position`（P1〜P9・PI・駒打ち・手番・指し手列）を読む。USI: `position sfen ... moves ...` |
| 残り時間を指定して再開 | 済 | CSA: `BEGIN Position`の各手の`,T<秒>`を両者の持ち時間から差し引く（[#307](https://github.com/kent-tokyo/sekirei/pull/307)）。USI: `go btime wtime binc winc` |
| 対局の中断 | 済 | CSA: `%CHUDAN`・`#CHUDAN`を受けて終了し、`--loop`で再接続。サーバが`REJECT`の後に接続を切っても再接続して次の対局を待つ（Floodgateの挙動、[#324](https://github.com/kent-tokyo/sekirei/pull/324)、v0.5.7から）。USI: `stop`、`gameover` |
| 局面と残り時間の表示 | 済 | `sekirei-csa`が開始時と毎手、局面図（CSA形式）と先後の残り時間を標準エラーへ出す（#307）。手入力時はGUIが表示 |
| 指し手と消費時間の記録 | 済 | `--record-dir`のCSA棋譜に`+7776FU,T3`の形で各手の消費時間を残す（#307） |
| ログ・棋譜の書き込み失敗 | 済 | 標準エラーへの書き込み失敗（ディスク満杯など）では止まらず、失った行数を復旧後に1行で報告する。大会では`--record-failure continue`を付け、棋譜の書き込み失敗でも対局を続ける（失敗は1回だけ報告し、以降その局の棋譜は書かない）。既定の`abort`は学習データ収集用 |
| 手入力対局 | 済 | USIエンジン`sekirei`をShogiHome・将棋所などのGUIに登録し、相手の手を人が入力する。任意局面・残り時間もGUIで設定する |
| 入玉宣言 | 済 | `--entering-king-rule csa27`（27点法）。**既定は無効なので、大会の起動時に必ず指定する**。サーバの`Declaration:Jishogi 1.1`は点数の方式を示さないため自動では有効にしない。37回の規定で方式を確認する |
| 時間管理 | 済 | `sekirei-csa`はUSIと同じ時間管理（ハードリミットと、最善手が安定したら早く指すソフトリミット）を使う。以前は毎手固定の時間を使い切っていた（15分＋5秒で約19秒）。`--time-policy legacy`で戻せる。標準SPRT（180:1）でH1採択、+19.7±9.9 Elo（[#323](https://github.com/kent-tokyo/sekirei/pull/323)、2026-12-23）。実際の15分＋5秒の対局での確認は未実施 |
| 並列探索 | 済 | `sekirei-csa`はRayonのworker（`--threads`、既定は全コア）が2以上ならLazy SMPで指し手を読む。以前は実質1スレッドだった。4スレッドの対局で+246±41 Elo（2026-12-23、USIの2方式の比較であり、CSAクライアントの対局ではない）。CSA側は最初の実装で停止フラグが戻らず、2手目以降がほぼ探索されなかった（2026-12-24に修正、リリースには未収録）。CSAでの通し対局の確認は未実施。大会機のスレッド数・Hashでの連続稼働確認は未実施 |
| 相手番の先読み | 実装済（既定オフ） | `sekirei-csa --ponder`で相手番に予想応手の局面を読み、置換表に残す。棋力の効果は未測定のため既定はオフ |
| 最大手数 | 済 | Game_Summaryの`Max_Moves`を読み、残り手数が30手を切ると持ち時間をその手数で配分する（`--time-policy standard`）。512手の内部上限は安全装置として残す。37回の手数制限を確認する |

## 試験

### 再開と通信断のリハーサル

[`scripts/local_csa_server.py`](../scripts/local_csa_server.py)は、2つのクライアントに
15分＋5秒で対局させる手元用のCSAサーバです。`--resume-game G --resume-ply P`で、G局目のP手目
の後に両方の接続を切り、再接続したクライアントへ指し手と消費時間つきのGame_Summaryを送って
同じ対局を続けます。合否判定にcshogiを使います（`pip install cshogi==1.3.3`、開発用のみ）。

```bash
cargo build --release -p sekirei-csa
OUT=data/wcsc-soak/RUN_ID
python3 scripts/local_csa_server.py --port 4081 --games 24 \
  --resume-game 2 --resume-ply 60 --output "$OUT/server" > server.log 2>&1 &
SERVER=$!
for user in sekirei-a sekirei-b; do
  # 対局中に切断されたクライアントは終了するので、大会と同じく起動し直す。
  ( while kill -0 "$SERVER" 2>/dev/null; do
      target/release/sekirei-csa --server 127.0.0.1 --port 4081 \
        --user "$user" --password local --game wcsc-soak \
        --eval nnue --weights /path/to/eval.bin --fv-scale 24 --threads 1 \
        --entering-king-rule csa27 \
        --loop --max-games 100 --record-dir "$OUT/$user" --record-failure continue \
        2>> "$OUT/$user.log"
      sleep 1
    done ) &
done
wait "$SERVER"
```

合格条件は、`summary.json`の`failures`が0（時間切れ・反則・切断なし）で、再開した局の
クライアントログに`resumed after N moves`が出ていることです。`sekirei-csa`は対局中の切断で
終了する（再接続するのは対局の間だけ）ので、大会でも切断後は運営の指示でクライアントを
起動し直します。サーバは本当の残り時間で
時間切れを判定するので、再開時の時間計算が誤っていれば時間切れか過剰な消費として現れます。

### 連続稼働試験

上と同じ手順で、大会と同じ設定（評価関数・スレッド数・Hash）で24局続けて動かします。
1局は最長で約50分、24局で十数時間かかります。棋力測定や学習と同時に実行しません
（[AGENTS.md](../AGENTS.md)の「Machine resources」）。

2026-12-06の結果（M4 Mac、`origin/main` 5d5c9d06、候補A HalfKP 256、SHA-256 `fcecc63b…`、
`--fv-scale 24 --threads 1 --hash 256`、15分＋5秒）:

| 試験 | 結果 |
|---|---|
| 連続稼働 | 15局（予定24局）。先手6勝・後手5勝・千日手4。決着は全局投了で、時間切れ・反則・異常終了は0。残り時間の最小は59秒（256手と283手の千日手）。1局あたり7〜54分 |
| 中断の原因 | 15:45に他プロジェクトのビルドでディスクが満杯になり、16局目の途中で停止。試験の出力は約2MB。ユーザー判断で15局を合格とした |
| 再開 | 20手目で両クライアントを切断して再接続。両者とも`resumed after 20 moves`、残り時間は900秒→760秒と正しく復元され、130手で終局。失敗0 |

ディスク満杯時、`sekirei-csa`は標準エラーへの書き込みに失敗してpanicで終了しました。
大会機では空き容量を十分に確保し、ログは別ディスクに出さないようにします。

2026-12-08の対応: 標準エラーへの出力をすべて失敗しても止まらない書き込みに替えました
（`sekirei_core::elog!`、USIエンジン`sekirei`も同じ）。また`--record-failure continue`で、
棋譜・解析ログの書き込み失敗でも対局を続けます（既定の`abort`は従来どおり対局を中断）。
`2>/dev/full`で起動した`sekirei-csa`は、修正前はpanic（終了コード101）、修正後は通常の
終了をすることを確認しました。満杯のディスクでの24局試験はまだ行っていません。

### 詰み探索とcshogiの比較

[`scripts/compare_cshogi_mate.py`](../scripts/compare_cshogi_mate.py)は、cshogi 1.3.3の
DfPn（MATE / NO_MATE / UNKNOWN）とSekireiの判定を局面ごとに比べます。cshogiは王手だけを
読む詰将棋、Sekireiの`SearchMode Dfpn`は攻め方の全手を読む有限深さ探索なので、矛盾として
扱うのは「cshogiが深さ内の詰みを示したのにSekireiが不詰とした」場合だけです。
`--mode default`では対局用の探索が`score mate +N`を出すかを調べます。

2026-12-03の確認（無作為局面、20万ノード、材料評価）:

| 対象 | 結果 |
|---|---|
| `SearchMode Dfpn`、深さ5、200局面 | 矛盾0。cshogiが詰みとした52局面のうち、詰みを示せたのは2局面だけ（1手詰5局面も「不明」） |
| 対局用探索、同じ52局面 | 7手以内の詰み28局面はすべて`score mate +N`。9手以上は24局面中9局面 |

対局では対局用探索を使うので、短い詰みの見逃しは確認されませんでした。`SearchMode Dfpn`
は王手に絞らず、詰みを見つけても他の手を読み続けるため、詰将棋用には弱いです。
大量の詰将棋（Generated Tsume-Shogi v5など）を回帰試験に使う場合は、手数・合駒・持駒で
層化した少数の局面を固定してから使います。

`go mate`（王手だけを読む詰将棋ソルバー`solve_mate_report`）は、固定したhold-out
1,308問（[`tsume_gen_v5_holdout_v1.md`](../scripts/fixtures/tsume_gen_v5_holdout_v1.md)、
31手・200万ノード上限）で確認します。このソルバーは対局用探索からは呼ばれません。

| 日付 | 詰み / 不明 | 1問あたり中央値 | 全問合計 | cshogiとの矛盾 |
|---|---|---|---|---|
| 2026-12-03（#308） | 1,297 / 11（23〜31手でノード上限） | 0.56 ms | 88.7 s | 0 |
| 2026-12-03（本変更） | 1,308 / 0 | 0.25 ms | 60.8 s | 0 |

同じ環境のcshogi 1.3.3は中央値0.08 ms、合計44.8 sです（クラウドのx86コンテナ、1スレッド）。
高速化の中身は、王手の子局面に応手数をpnの初期値として与えるdf-pn+、同じ升への合駒の
pnを合算しないこと、王手だけの生成、評価関数の差分更新の省略、展開結果のキャッシュ、
未確定のpn/dnを深さをまたいで共有することです。詰み・不詰の結論の扱いは変えていません
（詰みは全応手を再生して検証し、不詰はどの上限にも当たらなかった場合だけ）。

## 依存物と評価データ

大会で使う2つの実行ファイルは、Pure Rustで書かれた次のクレートだけに依存します
（`cargo tree -e normal`、2026-12-22）。

| 実行ファイル | 依存クレート | ライセンス |
|---|---|---|
| `sekirei`（USI） | `sekirei-core`、rayon（rayon-core、crossbeam-deque/epoch/utils、either）、web-time | MIT OR Apache-2.0 |
| `sekirei-csa` | 上記に加えて dotenvy、serde_json（itoa、memchr、serde_core、zmij） | dotenvy・zmijはMIT、memchrはUnlicense OR MIT、他はMIT OR Apache-2.0 |

解析用のMCPサーバー`sekirei-mcp`（[MCP](mcp.md)）は大会では使いません。依存は`sekirei-core`とserde_jsonだけで、上の表に新しいクレートは増えません。

ソースはMIT OR Apache-2.0、Sekireiが作った評価関数はCC BY 4.0です（[NNUE-LICENSE.md](../NNUE-LICENSE.md)）。
外部のエンジン・評価関数・定跡は使いません。Suisho5などの他者の成果物は測定以外に使いません。

評価関数の出所（詳細は[NNUEの系譜](nnue_lineage.md)）:

| 候補 | 教師データ | 状態 |
|---|---|---|
| r6（HalfKP 256） | 1,980万局面の自前学習。系譜は駒得評価の自己対局（gen0）から自前ネットのみで連続（[系譜](nnue_lineage.md)）。原データ32shardは所在不明（[#284](https://github.com/kent-tokyo/sekirei/issues/284)） | 出所は記録で説明できる。nn_gen0の初期値など一部は未記録 |
| r7（HalfKP 256、開発名 候補A） | r6を使ったSekirei同士の自己対局6,038万局面（2026-11-28〜30、`gensfen`、深さ8・1.2万ノード） | v0.5.6で公開した前の推奨重み（CC BY 4.0、[カード](../weights/sekirei-halfkp-r7-v0.5.6.json)）。教師データの生成条件は記録済み。原データはMacから失われ、学習用に変換したデータが外付けSSDにある（[系譜](nnue_lineage.md)）。標準SPRTでr6に勝ち（+35.4±13.3）、上の連続稼働試験もこの重みで実施 |
| 候補C（HalfKP 256） | r7を使ったSekirei同士の自己対局（2026-12-08〜、[系譜](nnue_lineage.md)） | **消失**。2026-12-22に、データ・重み・対局記録ともMacから失われているのを確認（原因不明）。判定は出ておらず、大会では使わない |
| r8（HalfKP 256、開発名 候補F） | r7と同じ学習データ。学習局面の半分を左右反転（[系譜](nnue_lineage.md)） | **大会用の重み**。r8としてv0.5.8で公開（CC BY 4.0、[カード](../weights/sekirei-halfkp-r8-v0.5.8.json)）。標準SPRTでr7に勝ち（+33.9±17.9）。r7と同じ形式だが、上の連続稼働試験はこの重みではまだ行っていない |

USIエンジン`sekirei`は`EvalFile`がなければr8（なければr7）を既定の場所（実行ファイルと同じフォルダ、
`~/.local/share/sekirei/`、環境変数`SEKIREI_EVAL_FILE`）から読み込み、読んだパスを`info string`で出します。
`FV_SCALE`の既定値は24です。大会用の`sekirei-csa`は既定パスを探さないので、
従来どおり`--eval nnue --weights <r8のパス> --fv-scale 24`を明示し、run manifestに残します。

アピール文書には、教師データがSekirei自身の自己対局であること、r6がその種であること、
外部の評価関数や他者の棋譜を学習に使っていないことを書きます。

## 大会版の保存

大会で使う版ごとに、次をまとめて外付けSSD（`/Volumes/ESD-EPA/Projects/sekirei_data`）へ
保存し、SHA-256を記録します。決勝の翌日から1年間は削除しません。

- Gitのタグとコミット（思考部のソース全体）と、大会で実際に使う実行ファイル。対局用は
  [`scripts/build_pgo.py`](../scripts/build_pgo.py)で作る（M4で通常の`cargo build --release`より
  約6%速く、探索結果は同じ。手順は[開発ガイド](development.md)の「対局用の高速ビルド」）
- 評価関数ファイルと`FV_SCALE`、起動設定（`--run-manifest`の出力）
- 教師データ（圧縮済みのgensfen出力）と学習ログ。r7は原データと学習ログが失われたため、変換済みの学習データを保存する
- 大会中の棋譜・クライアントログ
