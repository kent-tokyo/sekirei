# DFPNの詰み証明を使うMCTS試作

`SolverMcts`は、既存の全手展開MCTSに勝敗の伝播を加えた試作用APIです。
探索する局面に王手候補があるときは、ノード上限を設けたDFPNを呼びます。
DFPNの詰み証明は攻め方の勝ちとして反映します。不詰みと未解決の場合は通常の評価を続けます。
合法な一手で子局面の手番側が負けると証明できれば、親局面は勝ちです。
親の負けや引き分けは全合法手の証明結果が揃ったときに確定します。

各分岐には対局履歴と探索中の手順を渡し、千日手と連続王手を判定します。
対局で指した手を`advance`に渡すと、該当する子を次のルートとして使い、別の手順の部分木を破棄します。
入玉宣言のある対局はこの試作の適用範囲外です。
構想上の参照実装は[OpenSpielのMCTS Solver](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/algorithms/mcts.cc)と
[KataGoのルート更新](https://github.com/lightvector/KataGo/blob/master/cpp/search/search.cpp)です。

```bash
cargo run --release --locked -p sekirei-core --example mcts_fixed_budget_diagnostic -- \
  --compare-solver --weights "$R6" --simulations 64 --max-depth 4 --alpha-beta-nodes 10000
```

公開r6と尺度24を使用します。通常のMCTS、DFPNを併用するMCTS、Alpha-Betaの
指し手、経過時間と仕事量を表示します。MCTSの木のノード数、DFPNの訪問数、Alpha-Betaの
訪問数は別々に記録します。
未決着の局面では、ソルバーが選んだ一手を指し、部分木を引き継いだ探索と
新しい木で始めた探索を同じ設定で実行します。引き継いだルートの訪問数と、
各探索が実行したシミュレーション数を確認できます。
