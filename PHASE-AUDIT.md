# PHASE-AUDIT 作業記録 — TLS handshake 失敗カウンタ

ブランチ: `wt/audit-counters`（main `6b6e8bb` から分岐）

## 背景

security-v0.2 §3 は監査対象イベントの筆頭に「TLS handshake 失敗」を挙げ、
§6 チェックリストも「handshake 失敗カウンタから着手が安い」としていた。
最小実装として送受とは独立した失敗カウンタを追加した。

## 変更

- `krapition-cluster/src/node.rs`
  - `TlsFailures { accept, dial }`（送受カウンタと独立。平文ノードは不変）
  - `Node::tls_failure_stats()` アクセサ
  - `dial`: TLS connect 失敗で `dial += 1`
  - `handle_accept`: TLS accept 失敗で `accept += 1`
  - テスト 2 件: 不正 CA で両側カウンタが進むこと、
    正常 TLS mesh・平文ではゼロのままであること
- `krapition-cluster/src/lib.rs`: `TlsFailures` を再エクスポート。
  ついでに陳腐化していたクレートドキュメント
  （「TLS は later phases」→ 相互 TLS 実装済みに修正）
- `docs/security-v0.2.md`: §3 に観測手段を追記、§6 チェックリスト 1 件目を
  解決済みに更新

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: **26 passed / 0 failed**（+1）
- `cargo clippy`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- 失敗内容の内訳（期限切れ・SAN 不一致・未知 CA の区別）はない。
  rustls エラーを分類して保持すれば対応可能
- §6 残り: 所有権変更・failover・migration・分断検出の監査イベント、
  集約・改ざん検知・保持期間
