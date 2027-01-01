# 弱点局面は固まっているか、何が原因か（2027-01-01）

状態は**診断済み。探索も学習も変えていない**。論文「Discovery of Adversarial Endgame Chess
Positions」（arXiv:2612.31237、要旨だけ確認）の「弱点の近くに弱点が集まる」が、将棋の序中盤でも
成り立つかを調べた。

## 条件

- エンジン：main相当の`sekirei`、r9、`FV_SCALE=24`、1スレッド、Hash 128 MB、クラウドの4 vCPU
- 局面：`docs/yardstick/sprt.sfen`から始めた350局の自己対局（1手3万ノード）から600局面
- 判定する局面：10万ノードの評価値が±300以内
- 弱点（測定前に固定）：10万ノードを3回読んで2回以上選ぶ手が、300万ノードの手より勝率で0.05以上
  損をし、2,000万ノードでも0.05以上損をする
- 続行の条件（測定前に固定）：弱点の近傍の発生率が、弱点でない局面の近傍の2倍以上で、95%区間の
  下限が1を超える
- 近傍：1、3、5手前の1手を別の合法手に差し替え、後の手が合法なら残す

## A1：固まっているか

| 局面 | 弱点 / 互角の局面 | 割合 |
|---|---:|---:|
| 無作為 | 21 / 506 | 4.2% |
| 弱点21局面の近傍 | 12 / 160 | 7.5% |
| 弱点でない25局面の近傍 | 3 / 214 | 1.4% |

比は5.35（元の局面単位の再標本化で95%区間1.34〜∞）で、続行の条件は満たした。ただし次の理由で、
**近傍探索は計算の節約にならない**。

- 無作為の局面と比べると1.8倍にすぎない。
- 近傍は互角でなくなる局面が半分ほどある。判定した局面あたりの発見は、弱点の近傍が12/336（3.6%）、
  無作為が21/600（3.5%）で変わらない。
- 近傍の弱点12のうち6は、元の局面と同じ手を誤る、ほぼ同じ局面。

弱点の数が少なく、区間は広い。自動探索（A2）は作らない。

## A3：原因

弱点36局面（無作為21、近傍15）を、設定を変えて約10万ノードで3回ずつ読んだ。数字は、弱点の手を
選んだ割合と、2,000万ノードの手を選んだ割合。

| 設定 | 弱点の手 | 深い読みの手 |
|---|---:|---:|
| ノード数だけ約10%変える（対照） | 87% | 10% |
| ノード数3倍 | 39% | 42% |
| 枝刈り・削減を弱める9種類 | 19〜36% | 33〜51% |
| 静止探索のfutilityを弱める | 36% | 42% |
| razoringを弱める | 55% | 21% |
| **逆に強める4種類**（対照） | 22〜31% | 41〜47% |

枝刈りを強めても同じだけ弱点の手が消えるので、**特定の枝刈りが原因とは言えない**。弱点の多くは、
木の形が少し変わると手が変わる、不安定な選択だった。SPRTにかける探索の変更案は出さない。

## 弱点データでの再学習（A4）

弱点は4%で、600局面の判定にクラウド4コアで約1時間かかった。学習に使える数（数千以上）を
集めるには数十時間かかるため、この方法で集めることは勧めない。

## 再現

```bash
python3 crates/sekirei-next-opponent/examples/mine_weaknesses.py games ENGINE r9.bin \
  docs/yardstick/sprt.sfen seeds.jsonl --games 350
python3 crates/sekirei-next-opponent/examples/mine_weaknesses.py judge ENGINE r9.bin seeds.jsonl \
  seeds_judged.jsonl --limit 600
cargo run --release -p sekirei-next-opening --example neighbors -- nseeds.jsonl near.jsonl 16
python3 crates/sekirei-next-opponent/examples/mine_weaknesses.py report seeds_judged.jsonl near_judged.jsonl
cargo build --release -p sekirei --features tune
python3 crates/sekirei-next-opponent/examples/weakness_causes.py target/release/sekirei r9.bin \
  seeds_judged.jsonl near_judged.jsonl > causes.jsonl
```

`nseeds.jsonl`は弱点の全局面と、弱点でない互角の局面25個（seed 2で抽出）。生の記録は共有フォルダの
`weakness-20270101/`にある。弱点の記録は診断用で、学習には使っていない。

## C：学習で見ていない戦型（next-openingの指し手モデル）

Phase 2の線形モデル（特徴63、40万バイト）を、戦型を1つ除いて学習した場合と、同じ件数を全戦型から
取って学習した場合で比べた。指標は、64万ノードの参照手が3位以内に入る割合（train+tune。sealedは
読まない）。学習は8周、1 seed。

| 除いた戦型 | 局面 | 除いて学習 | 全戦型で学習 | 差（95%） |
|---|---:|---:|---:|---:|
| 相居飛車 | 104 | 54.8% | 62.5% | −7.7±5.8 |
| 相振り飛車 | 160 | 48.1% | 48.8% | −0.6±5.3 |
| 対抗形 | 85 | 51.8% | 54.1% | −2.4±5.6 |

見ていなくても相振り飛車と対抗形はほぼ落ちないが、相居飛車は下がる。戦型は局面の飛車の位置で
分類した。戦型を除くと学習件数が減るため、対照も同じ件数にそろえた。

```bash
cargo run --release -p sekirei-next-opening --example holdout -- \
  lessons.jsonl positions.jsonl measurements.jsonl
```

入力は`next-opening/phase1-20261231/`と`phase2-20261231/`の記録。
