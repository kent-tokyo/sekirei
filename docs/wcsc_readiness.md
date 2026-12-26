# WCSC参加準備

世界コンピュータ将棋選手権（WCSC）に出場するための機能・試験・届出の確認表です。
目標の電竜戦も同じCSAプロトコルで、ここの機能・試験の多くがそのまま当てはまります。電竜戦の公式ルール（持ち時間・最大手数など）は2026-12-09時点でクラウド環境から取得できず未確認です。
WCSC37の[参加者募集](https://www.computer-shogi.org/wcsc37/cfp.html)と[大会ルール](https://www.computer-shogi.org/wcsc37/rule.pdf)
（2026-12-12改訂）を2026-12-26に読み、この文書を37回の条件に合わせました。通信は
[CSAサーバプロトコル1.2.1](https://www.computer-shogi.org/protocol/tcp_ip_server_121.html)です。出場するかどうかは未定です。

## 第37回の主な条件

| 項目 | 第37回 | Sekireiでの扱い |
|---|---|---|
| 日程 | 2027-05-03 一次予選8局、05-04 二次予選10局、05-05 決勝14局 | 初参加は一次予選から。上位10が二次へ、上位8が決勝へ |
| 予選の持ち時間 | **10分＋1手5秒**（第36回は15分＋5秒） | `Total_Time`/`Increment`をGame_Summaryから読む |
| 決勝の持ち時間 | **1分＋1手5秒**。同じ相手と先後2局を休みなしで続ける | 同上。下の試験で確認 |
| 時間切れ | 累積消費時間が「持ち時間＋5秒×手番の回数」**以上**で負け。1手ごとに秒未満切り捨て。通信の遅延も含む（第24条） | `--move-overhead`（既定200 ms）を残す。会場外から参加するときは往復遅延を測って決める |
| 手数 | 320手で引き分け（第27条第3項） | `Max_Moves`を読む |
| 千日手 | 指し直しなしの引き分け。連続王手は負け | 済 |
| 入玉宣言 | 先手28点・後手27点、敵陣に玉以外10枚以上（第25条） | `--entering-king-rule csa27`と同じ条件 |
| 規定外の通信 | CSAプロトコルにない通信をすると**負け**（第27条第1項六） | `--protocol csa`が必須（下記） |
| 停止・切断 | 5手目以降にプログラムの終了などで指し手を入出力できなくなると負け。通信・電源の事故による中断は審判が扱いを決める（第27条第1項七・第4項） | `scripts/run_tournament_client.sh`が落ちたら1秒で起動し直す |
| 再開 | 審判が指定した局面・手番・消費時間からスムーズに再開できないと負け（第27条第1項八） | 下の再開試験で確認 |
| 順位 | 勝数、ソルコフ、シード順 | - |

### 期限

| 期限 | すること |
|---|---|
| 2027-01-31（日） | [申込用サイト](https://www.apply.computer-shogi.org/wcsc37/)で申込。参加費1万円は後日のメールの期日までに送金し、辞退しても返金されない。主要な開発者と参加代表者の氏名は公表される（第10条） |
| 2027-03-31（水） | 使用機材（プロセッサ・メモリ）の届出と、第6条第5項の工夫を説明するアピール文書の提出。会場に複数PC、1000W超、70dB超の機材を持ち込むなら申請 |
| 2027-05-05（水） | 決勝に進んだら主要な開発者1名以上が会場（川崎市産業振興会館）に来ることが必須。予選はオンラインで参加できる |
| 2027-05-19（水） | 決勝進出者のみ、A4で2ページの文書 |
| 決勝翌日から1年 | 対戦に使った全版の実行ファイル・データと思考部のソースを保存（第30条第1項）。下の「大会版の保存」 |

「フロムスクラッチ申告者」（思考部に大きな影響を与える他者のプログラム・データを使っていないと
自己申告するチーム）の上位5チームには賞状があります。Sekireiは下の「依存物と評価データ」の
とおり自前の探索・自己対局データ・重みだけなので、申告できる見込みです。申告するかは参加者が決めます。

## 起動方法

```bash
CSA_PASSWORD=... scripts/run_tournament_client.sh ~/wcsc37/RUN_ID \
  --server SERVER --port 4081 --user NAME --weights /path/to/eval.bin \
  --threads 4 --hash 1024
```

`--protocol csa`、`--eval nnue`、`--fv-scale 24`、`--entering-king-rule csa27`、`--loop`、
`--record-failure continue`はスクリプトが付けます。`--protocol csa`では、Floodgate用の拡張命令
`%%GAME`を送らず、対局の合意も規定どおり`AGREE <GameID>`と送ります。既定の`floodgate`のままでは
大会サーバに規定外の`%%GAME`を送ってしまいます。スレッド数とHashは大会機で決めます。

## 対局プログラムに求められる機能

| 機能 | 対応 | 方法 |
|---|---|---|
| 任意の局面・手番から開始 | 済 | CSA: サーバの`BEGIN Position`（P1〜P9・PI・駒打ち・手番・指し手列）を読む。USI: `position sfen ... moves ...` |
| 残り時間を指定して再開 | 済 | CSA: `BEGIN Position`の各手の`,T<秒>`を両者の持ち時間から差し引く（[#307](https://github.com/kent-tokyo/sekirei/pull/307)）。USI: `go btime wtime binc winc` |
| 対局の中断 | 済 | CSA: `%CHUDAN`・`#CHUDAN`を受けて終了し、`--loop`で再接続。サーバが`REJECT`の後に接続を切っても再接続して次の対局を待つ（Floodgateの挙動、[#324](https://github.com/kent-tokyo/sekirei/pull/324)、v0.5.7から）。USI: `stop`、`gameover` |
| 局面・残り時間・累計消費時間の表示 | 済 | `sekirei-csa`が開始時と毎手、局面図（CSA形式）と先後の残り時間・累計消費時間（第8条四）を標準エラーへ出す。手入力時はGUIが表示 |
| 指し手と消費時間の記録 | 済 | `--record-dir`のCSA棋譜に`+7776FU,T3`の形で各手の消費時間を残す（#307） |
| ログ・棋譜の書き込み失敗 | 済 | 標準エラーへの書き込み失敗（ディスク満杯など）では止まらず、失った行数を復旧後に1行で報告する。大会では`--record-failure continue`を付け、棋譜の書き込み失敗でも対局を続ける（失敗は1回だけ報告し、以降その局の棋譜は書かない）。既定の`abort`は学習データ収集用 |
| 手入力対局 | 済 | USIエンジン`sekirei`をShogiHome・将棋所などのGUIに登録し、相手の手を人が入力する。任意局面・残り時間もGUIで設定する |
| 入玉宣言 | 済 | `--entering-king-rule csa27`（27点法）。**既定は無効なので、大会の起動時に必ず指定する**。サーバの`Declaration:Jishogi 1.1`は点数の方式を示さないため自動では有効にしない。第37回の条件（第25条）と一致することを確認済み。宣言時は`%KACHI`の送信が画面に出る |
| 時間管理 | 済 | `sekirei-csa`はUSIと同じ時間管理（ハードリミットと、最善手が安定したら早く指すソフトリミット）を使う。以前は毎手固定の時間を使い切っていた（15分＋5秒で約19秒）。`--time-policy legacy`で戻せる。標準SPRT（180:1）でH1採択、+19.7±9.9 Elo（[#323](https://github.com/kent-tokyo/sekirei/pull/323)、2026-12-23） |
| 並列探索 | 済 | `sekirei-csa`はRayonのworker（`--threads`、既定は全コア）が2以上ならLazy SMPで指し手を読む。以前は実質1スレッドだった。4スレッドの対局で+246±41 Elo（2026-12-23、USIの2方式の比較であり、CSAクライアントの対局ではない）。CSA側は最初の実装で停止フラグが戻らず、2手目以降がほぼ探索されなかった（2026-12-24に修正、リリースには未収録）。大会機のスレッド数・Hashでの連続稼働確認は未実施 |
| 相手番の先読み | 実装済（既定オフ） | `sekirei-csa --ponder`で相手番に予想応手の局面を読み、置換表に残す。棋力の効果は未測定のため既定はオフ |
| 最大手数 | 済 | Game_Summaryの`Max_Moves`を読み、残り手数が30手を切ると持ち時間をその手数で配分する（`--time-policy standard`）。512手の内部上限は安全装置として残す。第37回は320手 |

## 試験

### 再開と通信断のリハーサル

[`scripts/local_csa_server.py`](../scripts/local_csa_server.py)は、2つのクライアントに
対局させる手元用のCSAサーバです。既定は予選の10分＋5秒で、`--total 60`が決勝の1分＋5秒です。`--resume-game G --resume-ply P`で、G局目のP手目
の後に両方の接続を切り、再接続したクライアントへ指し手と消費時間つきのGame_Summaryを送って
同じ対局を続けます。合否判定にcshogiを使います（`pip install cshogi==1.3.3`、開発用のみ）。

```bash
cargo build --release -p sekirei-csa
OUT=data/wcsc-soak/RUN_ID
python3 scripts/local_csa_server.py --port 4081 --games 14 --total 60 \
  --resume-game 2 --resume-ply 60 --output "$OUT/server" > server.log 2>&1 &
SERVER=$!
for user in sekirei-a sekirei-b; do
  CSA_PASSWORD=local scripts/run_tournament_client.sh "$OUT/$user" \
    --server 127.0.0.1 --port 4081 --user "$user" \
    --weights /path/to/eval.bin --threads 1 --hash 256 &
done
wait "$SERVER"
kill $(jobs -p)  # クライアントは次の対局を待ち続けるので止める
```

合格条件は、`summary.json`の`failures`が0（時間切れ・反則・切断・規定外の通信なし）で、再開した局の
クライアントログ（`client.log`）に`resumed after N moves`が出ていることです。`sekirei-csa`は対局中の
切断で終了し、起動スクリプトが1秒後に起動し直します。サーバは本当の残り時間で
時間切れを判定するので、再開時の時間計算が誤っていれば時間切れか過剰な消費として現れます。

### 連続稼働試験

上と同じ手順で、大会で使う最終ビルドを大会機で、大会と同じ設定（評価関数・スレッド数・Hash）で
予選10局（10分＋5秒）と決勝14局（1分＋5秒）を続けて動かします。棋力測定や学習と同時に実行しません
（[AGENTS.md](../AGENTS.md)の「Machine resources」）。

第36回の条件（15分＋5秒）での2026-12-06の結果（M4 Mac、`origin/main` 5d5c9d06、候補A HalfKP 256、SHA-256 `fcecc63b…`、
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
| r7（HalfKP 256、開発名 候補A） | r6を使ったSekirei同士の自己対局6,038万局面（2026-11-28〜30、`gensfen`、深さ8・1.2万ノード） | **大会用の重み**。v0.5.6で公開（CC BY 4.0、[カード](../weights/sekirei-halfkp-r7-v0.5.6.json)）。教師データの生成条件は記録済み。原データはMacから失われ、学習用に変換したデータが外付けSSDにある（[系譜](nnue_lineage.md)）。標準SPRTでr6に勝ち（+35.4±13.3）、上の連続稼働試験もこの重みで実施 |
| 候補C（HalfKP 256） | r7を使ったSekirei同士の自己対局（2026-12-08〜、[系譜](nnue_lineage.md)） | **消失**。2026-12-22に、データ・重み・対局記録ともMacから失われているのを確認（原因不明）。判定は出ておらず、大会では使わない |
| 候補F（HalfKP 256） | r7と同じ学習データ。学習局面の半分を左右反転（[系譜](nnue_lineage.md)） | 標準SPRTでr7に勝ち（+33.9±17.9）。**未公開**で、大会用の重みは公開の承認が出るまでr7のまま |

USIエンジン`sekirei`は`EvalFile`がなければr7を既定の場所（実行ファイルと同じフォルダ、
`~/.local/share/sekirei/`、環境変数`SEKIREI_EVAL_FILE`）から読み込み、読んだパスを`info string`で出します。
`FV_SCALE`の既定値は24です。大会用の`sekirei-csa`は既定パスを探さないので、
従来どおり`--eval nnue --weights <r7のパス> --fv-scale 24`を明示し、run manifestに残します。

アピール文書には、教師データがSekirei自身の自己対局であること、r6がその種であること、
外部の評価関数や他者の棋譜を学習に使っていないことを書きます。

## 大会版の保存

大会で使う版ごとに、次をまとめて外付けSSD（`/Volumes/ESD-EPA/Projects/sekirei_data`）へ
保存し、SHA-256を記録します。決勝の翌日から1年間は削除しません。

- Gitのタグとコミット（思考部のソース全体）と、`cargo build --release`の実行ファイル
- 評価関数ファイルと`FV_SCALE`、起動設定（`--run-manifest`の出力）
- 教師データ（圧縮済みのgensfen出力）と学習ログ。r7は原データと学習ログが失われたため、変換済みの学習データを保存する
- 大会中の棋譜・クライアントログ
