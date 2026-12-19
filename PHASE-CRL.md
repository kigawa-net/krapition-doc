# PHASE-CRL 作業記録 — 証明書失効（CRL）検証

ブランチ: `wt/crl`（main `e2a858f` から分岐）

## 背景

security-v0.2 §2 の「失効手段（CRL/OCSP）」が未対応だった。
rustls 0.23 はサーバー・クライアント双方に `with_crls` を持つため、
相互 TLS の両方向で CRL 検証を有効化した。

## 変更

- `krapition-cluster/src/tls.rs`
  - `TlsConfig.crls: Vec<Vec<u8>>`（DER）。空 = 従来どおり非検査
  - `server_config`: `WebPkiClientVerifier::builder().with_crls(...)`
  - `client_config`: `WebPkiServerVerifier::builder_with_provider().with_crls(...)`
    （`ensure_provider` が ring プロバイダを返す形に変更）
  - `generate_cluster_ca` に `KeyUsagePurpose::CrlSign` 追加
    （rcgen は CrlSign なしの CA で CRL 署名を拒否する）
  - `load_from_files_with_crls(ca, cert, key, crl_paths)`: CRL 読込＋
    即時 config 検証（不良 CRL は読込時に落ちる）
  - テスト 3 件: 失効 client 証明書の拒否、失効 server 証明書の
    クライアント側拒否、CRL 設定下での未失証受理
  - テスト用 CRL 発行ヘルパー（`make_crl`）と serial 抽出
    （`leaf_serial`。leaf serial は 20 バイト乱数で u64 に収まらない
    ためバイト列で比較し、rcgen の `write_bigint_bytes` が
    最小 DER に正規化する点を利用）
- `docs/security-v0.2.md`: §1/§2 に CRL 方針、§6 を解決済みに更新

## 検証（2026-12-19）

- `cargo test -p krapition-cluster`: **61 passed / 0 failed**（+3）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- OCSP（CRL で代替。低頻度の失効なら十分）
- CRL の再発行・配布は運用側（CA キーで署名して配り直す）
