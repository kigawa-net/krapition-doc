# PHASE-RESUME 作業記録 — TLS セッション再開の評価

ブランチ: `wt/resumption`（main `3b0fb3e` から分岐）

## 背景

security-v0.2 §1 は「セッション再開・0-RTT の可否判断（現行は既定のまま）」を
未実装としていた。可否を判断するには既定動作の測定が必要だった。

## 測定

- rustls 0.23 のソース確認: `ServerConfig::builder()` の既定は
  ticketer なし（`NeverProducesTickets`）・`max_tls13_tickets = 0`。
  チケットを発行しないため TLS 1.3 再開は起きない構成
- テスト `handshakes_are_full_without_ticket_producer`:
  同一クライアント connector で 2 回 dial し、両方
  `HandshakeKind::Full` であることを固定。将来の依存更新で
  既定が変わったらここで検知する

## 判断: 無効のままにする

- 再接続は障害・再起動・membership 変化時のみで頻度が低い。
  フルハンドシェイクのコスト（1-RTT 程度）は failover の秒単位の
  タイムアウト（dead 500ms、ack 5s）に埋もれる
- 有効化にはチケット暗号鍵という新たなメモリ内秘密の管理が要る。
  再起動をまたぐ保持には persistent secret が要り、鍵管理の面が増える
- 0-RTT はリプレイリスクのため対象外（`max_early_data_size = 0` の既定を維持）

## 変更

- `krapition-cluster/src/tls.rs`: 測定テスト 1 件
- `docs/security-v0.2.md`: §1 の未実装項目を測定済みの判断に更新
  （「可否判断」→「無効維持」と根拠）

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: 測定テストが緑
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）
