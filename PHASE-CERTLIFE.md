# PHASE-CERTLIFE 作業記録 — 期限監視フック＋ローテーション手順

ブランチ: `wt/cert-lifecycle`（main `b5d8ee9` から分岐）

## 背景

PHASE-VALIDITY で読込時の期限検証を入れたが、期限の監視（将来期限切れの
予告）と leaf 更新手順は残っていた。監視はコードのフックまで、手順は
既存 API の組み合わせとして文書化し、残りは運用に委ねた。

## 変更

- `krapition-cluster/src/tls.rs`
  - `CertExpiry { which, not_after, days_left }` と
    `TlsConfig::expiry_status()` を追加。CA・leaf の残日数を返す
    （負数 = 期限切れ）。ポーリングして自前の更新リードタイムを
    下回ったらアラートする使い方を想定
  - テスト 3 件: 残日数の報告（10 日 window で 9〜10 日）、
    期限切れ leaf の負数報告、解析不能バイト列の拒否
  - テスト用 leaf 発行を `mint_leaf` に共通化（ファイル系と共用）
- `docs/security-v0.2.md`: §2 に監視フックとローテーション手順書を追加、
  §6 チェックリストを更新（期限の監視・ローテーション手順を部分解決に）
- 依存追加: `x509-parser 0.18`（本体）、`time 0.3`（dev、テスト時刻生成）

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: **36 passed / 0 failed**（+3）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- 失効（CRL/OCSP。CA 差し替え＝全ノード再発行が現行手段のまま）
- SAN 運用ルール、秘密鍵のメモリ保持・マウント、検証つきログ
