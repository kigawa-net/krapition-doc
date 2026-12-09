# PHASE-TLS 作業記録 — クラスタ mTLS 化

ブランチ: `wt/tls`（main `180f7c8` から分岐）

## 方針

- TCP 先行・TLS 後付け（パケットヘッダ予約済み）。今回は相互 TLS を追加し、平文は `Node::start` に残す
- cluster-CA 方式: 同一 CA 署名の leaf 証明書を両端が提示し、rustls 標準 WebPKI 検証で検証（独自 fingerprint なし）
- `TlsConfig { ca_der, cert_der, key_der }` — 本番は正式な CA 運用に差し替え可能な形状

## 変更

- `crates/krapition-cluster/Cargo.toml` — tokio-rustls 0.26 / rustls 0.23 (ring) / rcgen 0.13
- `src/tls.rs` (新規) — CA 生成・leaf 発行・server/client config・`TlsState`・単体テスト 4 件
  （echo / 不正 CA 拒否 / config 構築 / CA・leaf 識別子相違）
- `src/transport.rs` — `IoStream` trait + `BoxStream` 型消去で平文/TLS 共通フレーミング
- `src/node.rs` — `start_tls` / `start_inner` / `handle_accept` / `dial` の TLS 対応、
  `register_boxed` に一般化、`Self::tls_server_name` で SNI 解決、TCP_NODELAY 維持
- `src/node.rs` tests — TLS 3 件追加: mesh 形成・log 複製一致・不正 CA 隔離

## 検証（2026-12-09）

- `cargo test -p krapition-cluster`: **20 passed / 0 failed**
- `cargo test --workspace --exclude krapition-viewer --exclude krapition-demo`: 全緑
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo check -p krapition-viewer`: 成功（GPU 不要で検証）

## 注意

- rustls の process-level CryptoProvider は ring を `install_default`（一度だけ）。
  aws-lc と ring の両方が有効になると自動判定できないため明示している
- SNI は dial 先 addr の host 部を使用（127.0.0.1 / localhost の SAN を leaf に付与）
- 平文 `Node::start` はデモ・既存テスト用に維持。TLS が既定ではない
