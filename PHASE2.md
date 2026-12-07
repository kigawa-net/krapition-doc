# Phase 2 作業記録 — 空間分割・複数ノード通信

ブランチ: `wt/phase2`（`wt/phase1` 先端から分岐）/ 対応設計: `docs/v0.2-design.md` §4・§8・§9・§11・§12

## 成果物

- `crates/krapition-protocol`（新規）— 64Bヘッダ（MAGIC/version/type/source/epoch/seq/len/flags）+ postcardペイロード
  - 8種メッセージ: Heartbeat / LogBatch / LogAck / SnapshotRequest / Data / OwnershipClaim / Ack / Freeze
  - `FLAG_TLS_REQUIRED` 受信拒否（平文TCPの明示、TLSは後続フェーズ）
- `crates/krapition-cluster`（新規）
  - `NodeId`（32B乱数、 ordering 付き）、`Membership`（heartbeat+gossip、gossipは知識のみ伝播・livenessは直接受信のみ）
  - `transport`（長さprefixフレームTCP）
  - `Node`: accept/dial、単一ディスパッチャ、heartbeatラウンド（id順片側ダイヤル）、LogBatch複製（連続性検証・gap時snapshot要求・tip時刻同期）、timeout-failover（Standby昇格+Claim放送）、自発移譲（freeze→SnapshotData→Claim→Ack→削除）
- `krapition-ecs` / `krapition-physics` — serde derive 追加（postcard用）、`Snapshot` に gravity 追加（移譲先での再現用）

## 検証結果（2026-12-07）

- `cargo test --workspace`: **44 passed / 0 failed**
  - 2ノード相互認識、3ノードGossipメッシュ、ログ複製のビット一致＋ack、所有者kill後のStandby昇格（epoch+1）、自発移譲の状態一致＋writer交代
- `cargo clippy --all-targets`: 警告なし
- すべて localhost TCP 上の実通信で検証（heartbeat 20ms / dead 200ms）

## 実装中の判断・修正

- **単一ディスパッチャ方式**: 接続タスクは受信→inbox転送のみ。handle→dial→register→handle の未来型循環でコンパイル不能になったため、中央ディスパッチャタスクに分離して解消
- **同一epoch Claim の冪等受容**: SnapshotDataがepochを先上げするため `cur >= epoch` 拒否では移譲が成立しない。`cur > epoch` 拒否＋等epoch冪等化に変更（単一Standby/Chunkを前提に明記）
- **Standby の時刻追従**: LogBatch に `tip_time` を追加し、適用後に active 先端時刻まで進める（でないと複製先が永遠に遅れる）
- **TLSは後続に分離**: ヘッダに要求フラグのみ用意。rustls導入は別タスク（C toolchain依存の確認が必要なため）

## 既知の範囲外（Phase 3 以降）

- 動的 Chunk 分割・統合、複数Standby（failoverの勝者決定）、TLS、Raft等の合意形成（現状は heartbeat+epoch のみ）
- Viewer との接続（描画配信は Phase 5）
- 依存追加: tokio / serde / postcard（いずれも crates.io 到達可を確認済み）
