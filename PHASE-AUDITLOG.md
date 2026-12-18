# PHASE-AUDITLOG 作業記録 — 監査ログの永続化＋改ざん検知

ブランチ: `wt/audit-log`（main `0076a29` から分岐）

## 背景

security-v0.2 §3 は監査カウンタ（揮発メモリ）まで実装済みで、
「集約・改ざん検知・保持期間」が残っていた。改ざん検知までを実装した。

## 変更

- `krapition-cluster/src/audit.rs`（新規）
  - `AuditEntry`: JSONL 1 行 `(ts_ms, node, kind, chunk, epoch, detail,
    prev, hash)`
  - `hash = sha256(prev || canonical)`。チェーンにより改ざん・削除・
    リンク破損を検出（`ChainError::{Tampered, BrokenLink, Unparseable}`）
  - `AuditLog::open` は既存ファイルから last hash を復元（再起動後も
    チェーンが継続）。末尾の破損行は復元から除外
  - `verify_chain(path)` で全行を検証
  - **記録失敗は握りつぶす**: ディスク障害でノードを止めない
    （可用性優先。後から verify で確認する方針）
- `krapition-cluster/src/node.rs`
  - `audit: Mutex<Option<AuditLog>>`、`set_audit_log(path)` で実行時有効化
  - 5 確定点に `audit_event` 呼び出し: `claim_accepted/rejected`、
    `failover_promotion`、`migration_completed`、`peers_dead`、
    `tls_dial/accept_failure`（カウンタと併走）
  - テスト: stale claim 拒否がログに出て、チェーンが verify されること
- 依存: `sha2 0.11`、`serde_json`、`serde`
- `docs/security-v0.2.md`: §3 を「永続ログ実装済み」に更新、
  イベント 5 種の kind 名を明記、§6 チェックリスト更新

## 検証（2026-12-19）

- `cargo test -p krapition-cluster`: **56 passed / 0 failed**（+5:
  audit 4 + node 統合 1）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- 集約・保持期間（日次ローテーション、容量上限）は運用側
- 失敗内訳の分類（期限・SAN・未知 CA の区別）は未着手
