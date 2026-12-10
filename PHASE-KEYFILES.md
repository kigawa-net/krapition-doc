# PHASE-KEYFILES 作業記録 — TLS identity のファイル読込＋鍵権限検査

ブランチ: `wt/key-files`（main `9ea8ebd` から分岐）

## 背景

security-v0.2 §2 は `TlsConfig` を「本番 CA 運用に差し替え可能な形状」と
したが、実際にはコード内構築しか手段がなく、秘密鍵の保管要件（§6:
権限・マウント）も未着手だった。ファイル読込＋権限検査を最小実装した。

## 変更

- `krapition-cluster/src/tls.rs`
  - `TlsConfig::load_from_files(ca, cert, key)`: DER 読込＋即時検証
    （server/client 両 config を構築し、不良バイトはここで落とす）。
    失敗は `LoadError::{Io, KeyPermissions, InvalidIdentity}`
  - 秘密鍵は owner-only を要求（Unix: `mode & 0o077 != 0` なら拒否、
    `chmod 600` を促す文面）。非 Unix は検査不可のため素通し＋文書警告
  - CA・leaf は 0644 で可（秘密を含まない）
  - テスト 3 件: 正常 roundtrip（0600 鍵）・0640 鍵の拒否・
    欠損ファイルと破損バイト列の拒否
- `docs/security-v0.2.md`: §2 に読込手段と権限規則を追記、
  §6「秘密鍵の保管要件」を部分解決に更新

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: **29 passed / 0 failed**（+3）
- `cargo clippy`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- メモリ保持（mlock/zeroize）、マウント（tmpfs/secret store）運用は文書のまま
- 非 Unix での権限検査（現行は素通し）
- 失効・ローテーション（§6 残り）は未着手
