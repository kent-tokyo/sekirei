# r6探索で測ったProbCutの評価値差

2026-12-27に、mainの`748d764`に計測を加え、公開r6・尺度24・Hash 64 MB・
1スレッドで48局面を深さ12まで探索しました。[32局面](probcut_see_bound_v0.4.4/own-speed32.sfen)
に、[コンパイラ計測用の駒得評価由来の局面](pgo_native_v0.4.1/compiler-profile-training.sfen)から
SFENの手数が80以上の16局面を足しました。各局面から、捕獲ProbCutが検討した手を
残り深さごとに最大16件採りました。

```bash
awk 'NF >= 4 && $4 ~ /^[0-9]+$/ && $4 >= 80' \
  docs/experiments/pgo_native_v0.4.1/compiler-profile-training.sfen > /tmp/probcut-late.sfen
cat docs/experiments/probcut_see_bound_v0.4.4/own-speed32.sfen /tmp/probcut-late.sfen > /tmp/probcut-roots.sfen
cargo run --release --locked -p sekirei-core --features tune --example probcut_study -- \
  "$R6" /tmp/probcut-roots.sfen 48 12 16 > /tmp/probcut-trials.tsv
python3 scripts/analyze_probcut_study.py /tmp/probcut-trials.tsv
```

3,841件を採取し、通常の評価値で浅深の差を比較できたのは3,719件でした。詰み等の決着値は
121件、参照探索が完了しなかったものは1件でした。実際のProbCutが成立した706件のうち、
同じ手か他の候補手で深い参照探索でも元のβ以上になったものは698件、β未満は8件（1.13%）でした。
これは抽出した局面に対する、ProbCutを無効にした深い探索との不一致率です。

| 深さ | improvingでないときの差の95百分位 | improvingのときの差の95百分位 |
|---|---:|---:|
| 5–6 | 193 cp（743件） | 226 cp（761件） |
| 7–8 | 220 cp（799件） | 209 cp（470件） |
| 9以上 | 180 cp（583件） | 167 cp（363件） |

入力局面を一つずつ学習から外してマージンを計算し、読み直した浅い値が仮のカット基準を
超えた件数を比較しました。

| マージン | 仮のカット | 同じ手の深い値がβ未満 |
|---|---:|---:|
| 現行の固定マージン101／161 | 788 | 22 |
| 深さとimprovingで分類 | 598 | 11 |
| 深さとimprovingに手数・大駒の持ち駒を追加 | 606 | 12 |

深さとimprovingで分類した候補は、仮のカットを24%減らし、深い値との不一致を半減させました。
この入力では手数と大駒の持ち駒を追加した効果は確認できませんでした。実戦の候補選択と
探索時間を含む採否は[r6の標準SPRT](../strength_testing.md)で決めます。
