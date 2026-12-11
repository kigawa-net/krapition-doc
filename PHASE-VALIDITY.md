# PHASE-VALIDITY 作業記録 — 証明書の有効期限検証

ブランチ: `wt/validity`（main `1ad6cdb` から分岐）

## 背景

security-v0.2 §2 は「有効期限ポリシー（現行のテスト CA/leaf に期限方針なし）」を
未実装としていた。期限切れ証明書は handshake 失敗という分かりにくい形でしか
検出できなかったため、読込時に失敗させる検証を入れた。

## 変更

- `krapition-cluster/Cargo.toml`: `x509-parser 0.18` を追加（DER 解析用）
- `krapition-cluster/src/tls.rs`
  - `LoadError::OutsideValidity { which, not_before, not_after }` を追加
    （`which` は `"ca"` / `"leaf"`）
  - `load_from_files`: CA・leaf の validity window を現在時刻と照合。
    範囲外は読込時に拒否（handshake まで持ち越さない）
  - テスト 3 件: 期限切れ leaf の拒否・未発効 leaf の拒否・
    有効な identity の受理（rcgen で期限を振った証明書を発行）
- `[dev-dependencies] time 0.3`: テストの時刻生成用
- `docs/security-v0.2.md`: §2 の有効期限方針を実装済みに更新、
  §6 チェックリストの該当項目を解決済みに更新

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: **33 passed / 0 failed**（+3）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- 失効（CRL/OCSP）、ローテーション手順（§6 残り）
- 有効期限の監視・更新アラート（検証は読込時のみ。長期運用の定期検査なし）
