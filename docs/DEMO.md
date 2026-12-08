# Krapition デモ・提出ランbook（Phase 6）

## 1. ヘッドレスデモ（GPU不要・CI実行可）

2ノード・2チャンク・2000粒子の境界通過デモ。全パイプライン（物理・境界同期・移譲・計測）を実行し、保全則を検証する。

```bash
cargo run --release -p krapition-demo
```

期待結果（目安）:

- `entities: 2000 (started 2000)` — 保全則成立
- `handoffs A->B: 600前後` — 境界通過が発生
- `wall time: <1s`、`throughput: 1千万 entity-steps/s級`
- Prometheus exposition が出力される

`unrouted: {"no owner": N}` は遠方壁外に漂う粒子（所有者なし・保持）の件数であり、異常ではない。

## 2. ビューア（GPU・画面が必要）

```bash
cargo run --release -p krapition-viewer
```

- 2万粒子の描画＋eguiオーバーレイ（entities / fps / sim time / step ms / contacts / 表示モード）
- 表示モード: Speed（速度ヒート）/ Uniform / Depth
- 操作: ウィンドウを閉じると終了。カメラは固定（オービット操作は未実装）

## 3. テスト・計測

```bash
cargo test --workspace --exclude krapition-viewer   # 全テスト（GPU不要）
cargo clippy --all-targets                          # 警告ゼロを維持
cargo run --release -p krapition-physics --example perf  # ブロードフェーズ比較
```

## 4. 動画撮影の段取り（GPU機）

1. ビューアを起動し、ウィンドウを録画開始
2. egui パネルで fps / contacts / step ms が動いていることを見せる
3. 表示モードを Speed → Uniform → Depth に切替えて見せる
4. 別端末で `krapition-demo` を実行し、handoff ログと Prometheus 出力を見せる
5. 構成図（`docs/chunk-flow.html` の図A〜D）をスライドに使う

## 5. 提出前チェックリスト

- [ ] `cargo test --workspace` が全緑
- [ ] `cargo clippy --all-targets` が警告ゼロ
- [ ] `cargo run --release -p krapition-demo` で保全則 OK
- [ ] ブランチ `wt/phase6` を main にマージ（下記）
- [ ] 動画・スライドに数値（entity-steps/s、handoff数、テスト数）を反映

## 6. main への統合

```bash
git -C /home/kigawa/dev/kigawa-net/krapition checkout main
git -C /home/kigawa/dev/kigawa-net/krapition merge wt/phase6 --no-ff -m "Phase 0-6: 分散物理シミュレーション基盤"
```

統合内容: 10 crates + viewer + demo + 設計ドキュメント一式（`docs/v0.2-design.md` が正本）。
旧ドキュメント（architecture.md 等）は v0.1 時点の記録として残し、README から v0.2 への移行を案内する。
