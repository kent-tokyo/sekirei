# 序盤専用ベンチマーク

Phase 1で固定した1,000局面の台帳、分割、検査用の小さな例です。測定条件と結果は
[記録](../../docs/next-opening/phase-1.md)にあります。

| ファイル | 内容 |
|---|---|
| `split.tsv` | 局面ID、群ID、分割、戦型、定跡の状態、局面キー（盤面・手番・持駒）のSHA-256の先頭16桁 |
| `fixture/games.tsv` | 平穏な駒組み、早い仕掛け、角交換、端歩、手順前後、対抗形、相振り飛車、定跡への再合流の9局 |
| `fixture/decisions.jsonl` | 上の9局に対するUSIエンジンの定跡判定 |
| `fixture/positions.jsonl` | 上の9局から選んだ局面と分割 |

局面IDは`<棋譜の出所>-<棋譜>+<手数>`です。棋譜までの手順を含むので、同じ局面でも履歴の違いを区別できます。
局面の本体（`positions.jsonl`）と棋譜は大きいのでGitに入れません。下の手順で作り直せます。

## 棋譜の台帳

| 出所 | 局数 | 利用条件 | 扱い |
|---|---:|---|---|
| `r6`、`r7`、`r8`、`r9`：公開重みの自己対局、seed 101〜104 | 各200（重複を除き計797） | このリポジトリで生成 | 採用 |
| `r9-ranging1`、`r9-ranging2`：同、両者に飛車を振らせたもの、seed 105、106 | 各60 | 同上 | 採用。相振り飛車が41局しかなかったため追加 |
| `fixture`：手で書いた8局と、`r8-g0001`の冒頭5手（再合流） | 9 | 同上 | 検査だけに使う |
| Phase 0の自己対局（seed 1） | 1,100 | 同上 | 除外。1,000局は開発用定跡の材料、100局は測定に使用済み |
| Gikou 2との対局 | — | — | 除外。標準の開始局面集から始めており、`docs/yardstick`を学習・調整に使わない規則に触れる |
| Floodgate、WCSC、電竜戦の棋譜 | — | 再配布と学習利用の条件を確認していない | 除外 |
| Suisho5に由来するもの | — | AGENTS.mdで使用禁止 | 除外 |

自己対局だけなので、人の将棋や他のソフトが選ぶ序盤を代表しません。

## 分割の使い方

- `train`：モデルの学習と、原因の調査に使う
- `tune`：設定の選択に使う
- `sealed`：採用候補が決まった後の最終確認に1回だけ使う。`opening_bench search`は`sealed`を受け付けず、
  `opening-bench report`も局面数しか出さない。開いたときは、日付、目的、候補を下の表に残す。
  その結果で候補を直したら、次の確認には新しい棋譜から別の封印集合を作る

| 開いた日 | 目的 | 候補 |
|---|---|---|
| まだない | | |

## 作り直す手順

`$ENGINE`は`opening-book`付きの`sekirei`、`$BOOK`はPhase 0の開発用定跡（`book.jsonl`）です。
作り方は[クレートのREADME](../../crates/sekirei-next-opening/README.md)にあります。

```bash
cargo build --release --locked -p sekirei-next-opening --features study --examples --bins
cd runs/next-opening/p1
seed=101
for w in r6 r7 r8 r9; do
  ../../../target/release/examples/opening_games $w.bin "$ENGINE" $w \
    --games 200 --held-out 200 --seed $seed --ranging 40 --book "$BOOK"
  seed=$((seed + 1))
done
for k in 1 2; do
  ../../../target/release/examples/opening_games r9.bin "$ENGINE" r9-ranging$k \
    --games 60 --held-out 60 --seed $((104 + k)) --ranging 100 --book "$BOOK"
done
../../../target/release/examples/opening_bench select set r6 r7 r8 r9 r9-ranging1 r9-ranging2
../../../target/release/opening-bench check set/positions.jsonl

# 測定と集計
../../../target/release/examples/opening_bench search r6.bin set/positions.jsonl r6-tune --split tune --jobs 4
../../../target/release/opening-bench report set/positions.jsonl r6-tune/measurements.jsonl
```

`positions.jsonl`のSHA-256は`69571e4e32193445aac14b24ea7704918bdb3c61af0162ec7dfc3c7e7516f422`です。
