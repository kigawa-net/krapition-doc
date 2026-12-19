# PHASE-AUDITROT 作業記録 — 監査ログの保持期間（ローテーション）

ブランチ: `wt/audit-rotation`（main `a88513a` から分岐）

## 背景

PHASE-AUDITLOG で監査ログの永続化と改ざん検知を入れたが、
「保持期間（ローテーション）」が運用側のまま残っていた。
容量制御に必要な行数ベースのローテーションを実装した。

## 変更

- `krapition-cluster/src/audit.rs`
  - `RetentionPolicy { max_lines_per_file, keep_files }` と
    `AuditLog::open_with(path, policy)`
  - 行数上限でローテート: current → `{path}.1`（最新アーカイブ）、
    既存アーカイブは番号を繰り下げ、`keep_files` 超過分を削除
  - チェーンはファイル境界を跨いで継続する（chain hash は
    `ChainState` に保持し、アーカイブ末尾 hash = current の先頭 prev）
  - `verify_chain_from(path, genesis)`: ジェネシス指定の検証を追加
    （ローテート後の current は GENESIS から始まらないため）
  - テスト 2 件: ローテート＋prune の行数確認、チェーン境界跨ぎの
    prev 一致
- `lib.rs`: `RetentionPolicy` を再エクスポート
- `docs/security-v0.2.md`: §3 に保持期間を追記、§6 更新

## 検証（2026-12-19）

- `cargo test -p krapition-cluster audit`: **7 passed / 0 failed**（+2）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- 時間基準ローテーション（日次）は運用側 cron が番号付きアーカイブに対して
- 失効 CRL/OCSP、§5-3 検証つき宣言（Byzantine、長期）
