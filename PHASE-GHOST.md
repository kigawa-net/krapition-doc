# PHASE-GHOST 作業記録 — 速度収束閾値＋ghost差分抑制 (v0.3-1)

ブランチ: `wt/ghost-delta`（main `4b06359` から分岐）

## 背景

§15-1 は速度・回転の収束閾値を未定としていた。`converged()`（位置1cm）に
呼び出し元がなく、値だけ決めても仕様の置き場所がなかった。
そこで閾値に実 consumer（ghost差分抑制）を付けて実装した。

## 変更

- `krapition-physics/src/lib.rs`
  - `CONVERGENCE_MPS = 0.01`（1cm/s）: 根拠は「速度誤差×1sの滞留 ≦ 位置許容1cm」。
    stale ghost の位置誤差は速度誤差×滞留時間で増えるため、1cm/s なら
    1s ホライズンで位置許容内に収まる
  - `converged_vel([f32;3])`: max-norm 比較（ghost/World の速度は f32）
  - 回転の閾値は定義しない: World が角速度状態を持たず（回転は恒等固定）、
    比較対象が存在しないため。角状態の導入時に再検討
  - 単体テスト 1 件
- `krapition-region/src/ghosts.rs`
  - `ghosts_unchanged(prev, next)`: 同一 id 集合・順序、位置1cm・速度1cm/s 以内、
    静的属性一致で true。`time` は意図的に無視（時計は毎ラウンド進む）
  - 単体テスト 1 件（時計無視・閾値内外・id/静的属性の変化）
- `krapition-cluster/src/{node,boundary}.rs`
  - `Node::ghost_baseline`: (自chunk, 隣chunk) ごとの最終送信セット
  - `sync_round`: 変化なしなら GhostBatch を送らない。受信側は置換セマンティクスの
   まま正しい（抑制されるのは同一内容の再送だけ）。初回は必ず送信
  - クラスタテスト 1 件: 静止境界で 2 回目 `ghosts_sent == 0`、時計進行だけでは
    再送なし、移動再開で再送
- `docs/v0.2-design.md` §15-1 を解決済みに更新

## 検証（2026-12-10）

- `cargo test --workspace --exclude krapition-viewer`: 全緑
  （physics 19 / cluster 25 / region 7 件含む）
- `cargo clippy --all-targets`: 警告ゼロ
  （テストの `&[x.clone()]` は `slice::from_ref` に修正）
- `krapition-demo`: 保全則 OK（entities 2000、handoffs 614、border active）。
  壁時間 185s・ack timeout 37 件は高負荷マシン由来（前回切り分け済み）で、
  抑制ロジックの影響ではない（ドリフト粒子は毎ステップ変化し送信継続）

## 残課題（将来）

- 間引き率の動的制御（§15-5、§10 帯域試算）は未着手。今回は静止境界の
  全抑制のみで、遠方粗・近傍密などの段階的間引きは将来課題
- 角速度状態の導入時に回転閾値を定義する
