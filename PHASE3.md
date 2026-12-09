# Phase 3 作業記録 — 境界同期・Entity移譲

ブランチ: `wt/phase3`（`wt/phase2` 先端から分岐）/ 対応設計: `docs/v0.2-design.md` §4・§5

## 成果物

- `crates/krapition-region`（新規）— 純粋関数群
  - `Bounds`（半開区間・境界マージン）
  - `exiting`（範囲外Entity・ID順決定的）、`export_ghosts`（境界margin内・ID順決定的）
  - `entity_state`（移譲用スナップショット）、`resolve_with_ghosts`（ローカル両側＋片側ゴースト）
- `krapition-ecs` — `World::resolve_vs_external`（片側インパルス、法線はlocal→ghost）
- `krapition-protocol` — `GhostEntity` / `EntityState` / `GhostBatch` / `EntityHandoff` / `EntityHandoffAck`（MsgType 9〜11）
- `krapition-cluster` — `boundary.rs`（Node統合）
  - bounds/adjacency/ghost-store、単一ディスパッチャ経由の受信（GhostBatch蓄積・Handoff生成＋ack・Ack完了）
  - `sync_round`（ghost送信→exit検出→経路解決）、`route_exit`（ローカル直接 / リモートack付き / 所有者不明は保持）
  - 受信側の時刻追従（`at_time` まで前進してからspawn）
  - `step_with_ghosts`、`step_chunk_until`（汎用駆動）

## 検証結果（2026-12-07）

- `cargo test --workspace`: **55 passed / 0 failed**（cluster 13 + region 6 ほか全緑）
  - ノード跨ぎhandoff（状態一致・exactly-once・継続積分）
  - 境界越し衝突の対称反転（両側片側計算で速度交換）
  - 同一ノード内ローカル移譲、所有者不明exitの保持、重複handoffの冪等受容
- `cargo clippy --all-targets`: 警告なし

## 実装中の判断・修正

- **片方向mesh待ちの競合**: dialer側は相手の初heartbeatまで未登録。テストのmesh待ちを双方向化（実装自体は正しく、heartbeat到着で解消される）
- **受信側の時刻追従**: spawn前に `at_time` まで前進。遅延handoffは skew を文書化して受容
- **handoff消失ポリシー**: 送信時削除＋ackタイムアウト時respawn（at-least-once＋受信側dedup）。ack喪失時の重複可能性を既知制限として記録
- **法線規約**: local→ghost向きで統一（two-sided と同一式で対称性を確認）
- **単一Standby/Chunkの仮定を維持**（複数Standby時の勝者決定は Phase 4 以降）

## 既知の範囲外（Phase 4 以降）

- 動的 Chunk 分割・統合、複数Standby、Ghost staleness の定量化、高速Entityの境界トンネリング対策
- TLS、 Viewer との接続（Phase 5）
