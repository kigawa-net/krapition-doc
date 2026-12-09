# Phase 5 作業記録 — 性能計測・可視化

ブランチ: `wt/phase5`（`wt/phase3` 先端から分岐）/ 対応設計: `docs/v0.2-design.md` §10・§14
※ Phase 4（動的負荷分散）はコンテスト版スコープ外として据置（v0.2 §13）

## 成果物

- `crates/krapition-metrics`（新規・stdのみ）— counter/gauge/histogram レジストリ、snapshot分離、Prometheus互換テキスト出力（`_total`/`_bucket{le}`/`_sum`/`_count`）
- `krapition-cluster` — メッセージ送受信カウンタ（MsgType別12種）+ `message_stats()`
- `krapition-renderer/gpu` — egui-wgpu バックエンド統合（`EguiFrame` 経由でシーンパス＋UIパスを同一エンコーダで描画）
- `apps/krapition-viewer` — egui オーバーレイ（entities/fps/sim time/step ms/contacts/instances、表示モード Speed/Uniform/Depth、タイトルバー統計）

## 検証結果（2026-12-09）

- `cargo test --workspace`: **60 passed / 0 failed**（metrics 5 含む全緑）
- `cargo clippy --all-targets`: 警告なし
- viewer は `cargo check --all-targets` 通過（実行は GPU・画面が必要なため未検証）

## 実装中の判断・修正

- **egui版の選定**: egui-wgpu 0.38 は wgpu 30 要求のため、wgpu 24 対応の **egui 0.31 系に固定**（ソースでAPI署名を確認してから実装）
- **UI借用競合の回避**: redraw 内の数値をローカルに退避してから egui クロージャに渡す
- **ヒストグラム意味論**: Prometheus式（最初の該当バケットのみ加算・出力時に累積）に統一。実装とテスト期待値の二重累積を修正
- **egui-wgpu 0.31 API**: `Renderer::new(device, format, None, 1, false)`、UIパスは `forget_lifetime()` で取得

## 既知の範囲外（Phase 6 以降）

- 実機での viewer 実行確認、Region表示・ノード別色分け・負荷ヒートマップ（v0.1 §11 の表示モードフルセット）
- Prometheus サーバー連携（現状はインメモリ＋テキスト出力のみ）、分散メトリクス収集
- 動的負荷分散（Phase 4、コンテスト版では対象外）
