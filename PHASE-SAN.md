# PHASE-SAN 作業記録 — SAN カバレッジ検証ヘルパー

ブランチ: `wt/san-check`（main `461b744` から分岐）

## 背景

security-v0.2 は「本番 leaf の SAN は dial 可能アドレスと一致させること」を
運用ルールとしたが、検証手段がなかった（不一致は handshake 失敗としてしか
現れない）。x509-parser が依存に入った（PHASE-VALIDITY）ので、
検証ヘルパーを実装した。

## 変更

- `krapition-cluster/src/tls.rs`
  - `SanError::{Parse, Uncovered}` と `check_san_coverage(cert_der, addrs)` を追加。
    IP リテラルは IP SAN に、それ以外は DNS SAN に完全一致で照合する
    （DNS は WebPKI 同様の大文字小文字無視。ワイルドカード非対応）。
    SAN 拡張自体がない証明書は何もカバーしない
  - テスト 2 件: 発行 SAN（localhost + 127.0.0.1）の受理・大文字 DNS の受理・
    空リストの自明受理、未収録 IP・SAN なし CA・破損バイト列の拒否
- `docs/security-v0.2.md`: §2 に検証手段を追記、§6「本番 SAN 運用ルール」を
  部分解決に更新（ルール定義＋検証ヘルパー。ロールアウト監査は将来）

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: **38 passed / 0 failed**（+2）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 利用法（デプロイ/CI フック）

```rust
// ロールアウト前に本番 dial アドレス群で検証する
krapition_cluster::tls::check_san_coverage(&leaf_der, &["node-1.internal", "10.0.0.11"])?;
```

`tls` モジュールは既に public のため追加の export は不要。

## 残課題（将来）

- SAN 変更時の検証自動化（CI ゲート化は運用側）
- 失効（CRL/OCSP）、秘密鍵のメモリ保持・マウント、検証つきログ
