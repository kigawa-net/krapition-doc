# Krapition セキュリティ章（v0.2）

対象: 分散物理シミュレーション基盤（ゲームそのものではない）。
正本は `v0.2-design.md`。v0.1 の `security-requirements.md` は記録として残し、
本章が現行の判断を示す（継承関係は §5）。

## 0. 前提: 認証の主体はノードである

基盤にユーザー・パスワード・セッションの概念はない。物理計算・複製・移譲の
すべてはノード間通信であり、認証の主体はノード証明書である。
したがって v0.1 が想定した利用者認証（§2）は基盤の責務外とし、実装しない。
利用者認証が必要な面（viewer 接続・管理 API）は将来の面ごとに設計する。

## 1. 認証: cluster CA による相互 TLS（実装済み）

- 実装: `crates/krapition-cluster/src/tls.rs`（記録は `PHASE-TLS.md`）
- 方式: cluster CA が各ノードに leaf 証明書を発行（serverAuth + clientAuth）。
  両端が証明書を提示し、同一 CA に対する rustls 標準 WebPKI 検証で検証する。
  独自 fingerprint 比較はしない
- 検証済み性質（テスト）:
  - 正常系: TLS 上でフレームメッセージが往復する（`tls_echo_carries_framed_messages`）
  - ノード間: TLS mesh 形成と TLS 上のログ複製が一致する
   （`tls_mesh_forms`、`tls_log_replication_matches_state`）
  - 攻撃系: 別 CA の rogue ノードは handshake が必ず失敗し、mesh に入れない
   （`wrong_ca_is_rejected`、`tls_wrong_ca_cannot_mesh`）。スプリットブレインを
    作らない停止側の設計（v0.2 §9）と整合する
- 暗号: rustls 0.23 + ring。TLS 1.3 優先・1.2 許容（`tls12` 機能）。
  平文 `Node::start` はデモ・既存テスト用に残すが、本番経路は `start_tls` とする
- セッション再開・0-RTT: **無効のままにする（測定済みの判断）**。
  rustls 0.23 の既定はサーバ ticketer なし・`max_tls13_tickets = 0` で、
  再接続も毎回フルハンドシェイクになることをテスト
  （`handshakes_are_full_without_ticket_producer`）で固定した。
  有効化しない理由: 再接続は障害・再起動時のみで頻度が低く、
  フルハンドシェイクのコスト（1-RTT 程度）は failover の秒単位の
  タイムアウトに埋もれる。一方で有効化にはチケット暗号鍵という
  新たなメモリ内秘密の管理が要り、再起動をまたぐ保持には
  persistent secret が要る。0-RTT はリプレイリスクのため対象外
- 失効: `TlsConfig.crls`（DER CRL）で検証。`server_config` は
  `WebPkiClientVerifier::with_crls`、`client_config` は
  `WebPkiServerVerifier::builder_with_provider().with_crls` を使い、
  **両方向**で peer 証明書の serial を CRL と照合する（空なら従来どおり
  非検査）。`load_from_files_with_crls` で CRL ファイルを読込。
  CA は `KeyUsagePurpose::CrlSign` 必須（rcgen が CRL 署名を拒否するため）。
  失効 leaf の拒否・未失効の受理を相互方向でテスト。
  CRL の再発行・配布は運用（CA キーで CRL を署名して配り直す）。
  OCSP は未対応（CRL で代替。低頻度の失効なら十分）
- SAN 運用ルール（leaf は dial 可能アドレスと一致させること。
  検証は `check_san_coverage` で行う。ロールアウト時の CI ゲート化は将来）

## 2. 鍵管理

- 形状: `TlsConfig { ca_der, cert_der, key_der }`（いずれも DER バイト列）。
  本番は正式な CA 運用（外部 PKI・HSM・ファイル権限）に差し替え可能な形状に
  してある。テスト・ローカル用に `generate_cluster_ca` / `issue_node_cert`
  （rcgen）を提供するが、本番 CA として使わないこと
- 読込: `TlsConfig::load_from_files(ca, cert, key)`（DER）。両 config を
  即時構築するため不良バイトは読込時に落ちる（初回 dial まで持ち越さない）
- 権限: 秘密鍵ファイルは owner-only を要求（Unix: `mode & 0o077 != 0` を拒否）。
  CA・leaf（秘密を含まない）は 0644 可。非 Unix は mode 検査不可のため素通し
  （運用側で担保すること）
- 有効期限: `load_from_files` が CA・leaf の validity window を現在時刻と照合し、
  範囲外は読込時に `LoadError::OutsideValidity` で拒否する
  （期限切れ証明書が謎の handshake 失敗になることを防ぐ）
- 期限の監視: `TlsConfig::expiry_status()` が CA・leaf の残日数
  （`CertExpiry { which, not_after, days_left }`、負数 = 期限切れ）を返す。
  ポーリングして自前の更新リードタイムを下回ったらアラートすること。
  検証はポーリング時のみ（常駐監視スレッドは持たない）
- ローテーション手順（無停止。既存 API の組み合わせ）:
  1. 更新対象ノードの各 Active chunk を `migrate_chunk_to(chunk, peer)` で
     peer に移譲する（freeze + snapshot + claim + ack。epoch は引継がれる）
  2. 空になったノードを停止する（役割なしのため failover 対象もない）
  3. 新 leaf（同一 CA）で `start_tls` し直し、bootstrap addr から再参加する。
     NodeId は起動ごとに採番されるため、新旧の取り違えは起きない
  4. 必要なら chunk を移し戻す（通常の voluntary migration）
  注意: CA 自体の差し替えは全ノード再発行が必要（失効基盤なしの代償。
  CA 期限は leaf より十分長く取っておくこと）
- 未実装（将来）:
  - ローテーション手順（leaf 更新時の無停止切り替え、 epoch との整合）
  - 秘密鍵の保管残件（メモリ保持・マウント。ファイル権限は実装済み）

## 3. 監査

- 永続ログ: `AuditLog`（append-only JSONL、sha256 ハッシュチェーンで
  改ざん検知。`Node::set_audit_log(path)` で有効化。PHASE-AUDITLOG）。
  記録失敗は握りつぶす（ディスク障害でノードを止めない方針）。
- 保持期間: `RetentionPolicy { max_lines_per_file, keep_files }` で
  `open_with`。行数上限で `{path}.1`（最新）…`{path}.N` にローテートし、
  超過分は削除。チェーンはファイル境界を跨ぐ
  （`verify_chain(archive)` → `verify_chain_from(current, 前hash)`）。
  日次ローテーション等の時間基準は運用側の cron が番号付きアーカイブに
  対して行う
- 観測可能なカウンタは以下
  - ノードのメッセージ種別送受信カウンタ（`Node::message_stats`、全種。
    配列は `MsgType::COUNT` 連動で、新種追加時の脱落・panic をテストで検知）
  - TLS handshake 失敗カウンタ（`Node::tls_failure_stats` → `TlsFailures { accept, dial }`。
    不正 CA の dial 側・accept 側双方で進むことをテスト済み。失敗内訳の分類は将来）
  - 所有権・liveness イベントカウンタ（`Node::role_event_stats` →
    `RoleEvents { claims_accepted, claims_rejected, failover_promotions,
    migrations_completed, partitions_observed }`。failover・migration・
    stale claim 拒否の計数をテスト済み）
  - インメモリ計測レジストリの Prometheus 出力（`krapition-metrics`）
- 監査イベント（全 5 種を `AuditLog` に記録、カウンタと併走）:
  1. TLS handshake 失敗（`tls_dial_failure` / `tls_accept_failure`）
  2. 所有権変更（`claim_accepted` / `claim_rejected`、epoch 付き）
  3. failover 昇格（`failover_promotion`、chunk・epoch・dead 一覧）
  4. voluntary migration（`migration_completed`、chunk・epoch・移設先）
  5. 分断検出（`peers_dead`、dead ノード一覧）
- エントリは `(時刻, ノードID, 種別, chunk, epoch, detail)` の 1 行 JSON。
  `prev`/`hash`（sha256）でチェーンを組み、`AuditLog::verify_chain` が
  改ざん・削除・リンク破損を検出する（テストで 3 種を検出確認）。
  集約・保持期間は将来課題

## 4. 脅威モデル（v0.2 版）

- 対象資産: チャンクの計算ログ・スナップショット、所有権（epoch）、
  クラスタ membership。利用者データは基盤に存在しない
- 想定する攻撃者:
  - ネットワーク盗聴・改ざん・なりすまし → 相互 TLS で防御（実装済み）
  - 不正ノードの混入 → 同一 CA 署名が必須のため、CA 漏洩時のみ成立。
    CA 漏洩時は全鍵再発行（失効基盤なしの代償）
  - Byzantine ノード（正しい証明書で嘘の宣言・ログを送る）: **Ed25519
    署名つき宣言**（`OwnershipClaim` / `LogBatch` / `SnapshotData`）と
    **矛盾証拠**（同じスロットの別宣言 2 つ）の検証・ゴシップ・証拠ベース
    追放を実装（`docs/byzantine.md`、PHASE-BYZANTINE、protocol v8）。
    完全な BFT 合意（quorum による裁定）・Sybil/鍵漏洩・署名のない
    heartbeat/ghost 層は対象外として残る
- 対象外（v0.1 の縮小）: DDoS 対策、利用者認証・認可、URI 暗号化、
  異常検知・レート制限。これらは面（viewer・管理 API・運用層）の責務とし、
  基盤では扱わない

## 5. v0.1 `security-requirements.md` からの継承表

| v0.1 章 | 扱い | 理由 |
|---|---|---|
| §1 原則（最小権限・多層防御・ゼロトラスト等） | 方針として継承 | 抽象原則であり v0.2 でも有効。「数兆規模」表現は長期目標として維持 |
| §2 利用者認証・認可・セッション（password/JWT/RBAC） | 破棄 | 基盤に利用者概念なし（§0）。将来の面ごとに設計 |
| §3.1 TLS（相互証明書・CA 検証） | 継承・実装済み | 本章 §1。`require_client_certificate` 相当は常時必須 |
| §3.2/3.3 メッセージ暗号化・署名（AES/RSA/HMAC 等） | 縮小（宣言署名を追加） | 通信の暗号化は TLS に一本化。主要宣言（OwnershipClaim/LogHead）に Ed25519 署名を追加（PHASE-BYZANTINE）。全メッセージ署名はしない |
| §4 URI 検証・暗号化・マルチホスト認証 | 破棄 | URI は論理識別子で保存先ホストを含まない（v0.2 §10）。ホスト認証は §1 に統合済み |
| §5 数兆 anomaly 検出・レート制限 | 破棄（将来） | 運用層の責務。コンテスト版の対象外 |
| §6 監査ログ | 縮小継承 | 対象をノードイベント 5 種に限定（本章 §3）。利用者・user_agent 等の概念は持たない |

## 6. 残課題チェックリスト

- [x] handshake 失敗カウンタ（`TlsFailures`、PHASE-AUDIT。失敗内訳の分類は将来）
- [x] 失効手段（CRL: `TlsConfig.crls` で両方向検証、
  `load_from_files_with_crls`。PHASE-CRL。OCSP は未対応・CRL で代替。
  CRL の再発行配布は運用）
- [x] 本番 SAN 運用ルールと検証ヘルパー（`check_san_coverage`、完全一致＋
  DNS 大文字小文字無視。PHASE-SAN。CI ゲート化は将来）
- [ ] leaf ローテーションの無停止手順と epoch との整合
- [x] §3 の監査イベントの実装: handshake 失敗（PHASE-AUDIT）、
  所有権受理/拒否・failover・migration・分断検出（PHASE-ROLE-AUDIT）
- [x] 監査ログの永続化と改ざん検知（`AuditLog` ハッシュチェーン、
  `verify_chain`。PHASE-AUDITLOG）
- [x] 保持期間のローテーション（`RetentionPolicy` 行数上限＋アーカイブ
  保持。チェーンは `verify_chain_from` で境界跨ぎ。PHASE-AUDITROT）。
  時間基準ローテーションは運用側（cron）
- [x] 秘密鍵のファイル権限検査（`load_from_files`、owner-only 要求。PHASE-KEYFILES。
  メモリ保持・マウントは将来）
- [x] 有効期限の検証と監視フック（`load_from_files` が CA・leaf の window を照合。
  期限切れ・未発効を `OutsideValidity` で拒否。残日数は `expiry_status()` で
  ポーリング。PHASE-VALIDITY / PHASE-CERTLIFE）
- [x] leaf ローテーションの手順書（migrate による drain＋再参加。PHASE-CERTLIFE。
  無停止切替の自動化・CA 差し替えは将来）
- [x] 検証つき宣言・矛盾証拠・証拠ベース追放（PHASE-BYZANTINE、`docs/byzantine.md`）。
  完全な BFT 合意・追放後の Standby 自動再複製・CRL 自動反映は将来課題
