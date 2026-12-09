# Phase 6 作業記録 — デモ世界・提出資料・統合準備

ブランチ: `wt/phase6`（`wt/phase5` 先端から分岐）

## 成果物

- `apps/krapition-demo`（新規）— ヘッドレス2ノードデモ（GPU不要）
  - chunk1（A）→ chunk2（B）への粒子ドリフト・境界通過・handoff、保全則検証、Prometheus出力
- `docs/DEMO.md`（新規）— デモ手順・動画撮影段取り・提出チェックリスト・統合手順
- `docs/` — 設計資料一式を集約（`v0.2-design.md` + レビューHTML 4件）
- `README.md` — v0.2 定位に書き換え（基盤・構成・クイックスタート・旧文書の位置づけ）

## 検証結果（2026-12-09）

- `cargo run --release -p krapition-demo`: **2000 entities保全・614 handoffs・壁時間83ms（1440万 entity-steps/s）**
- `cargo test --workspace`: **60 passed / 0 failed**（変更後も全緑を再確認）
- `cargo clippy --all-targets`: 警告なし
- main への test-merge: **自動マージ成功・競合なし**（scratch worktree で確認後破棄）

## 実装中の判断・修正

- **TCP_NODELAY を有効化**（dial/accept 両経路）: デモが121秒→83msに改善（約1400倍）。
  Nagle＋遅延ACKによるhandoff RTT停滞とackタイムアウト連発が原因だった
- **HandoffOutcome::Unrouted に理由付与**: 失敗内訳を可視化（`no owner` は遠方壁外の保持であり正常系）
- **旧ドキュメントの扱い**: architecture.md 等は v0.1 記録として残し、README から v0.2-design.md への移行を案内（全面書き換えはコンテスト後に判断）

## main 統合手順（親の実行用）

```bash
git -C /home/kigawa/dev/kigawa-net/krapition checkout main
git -C /home/kigawa/dev/kigawa-net/krapition merge wt/phase6 --no-ff -m "Phase 0-6: 分散物理シミュレーション基盤"
```

注意: main作業ツリーの未追跡ファイル（`docs/*.html`、`docs/v0.2-design.md`）は
ブランチ側に同内容でコミット済みのため、merge前に作業ツリーから除去すること。
除去後に `git worktree list` の wt/* は用途に応じて削除可。
