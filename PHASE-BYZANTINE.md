# PHASE-BYZANTINE 作業記録 — ノード間 Byzantine 耐性

ブランチ: `wt/byzantine`（main `27def25` から分岐）

## 背景

`PHASE-BYZANTINE-NOTE.md` の骨子（長期課題）を実装に移す。crash-stop
前提の現行設計では、正しいクラスタ証明書を持つノードが嘘の所有宣言・
ログ・スナップショットを送っても検出できなかった。中央の裁定者なしで
**暗号学的証拠により Byzantine ノードを特定・追放・再構成**できるようにする。

## 実装

### identity と署名（`byzantine.rs` 新設、ring 0.17）

- `NodeIdentity`: Ed25519 鍵対。**NodeId = SHA-256("krapition-node-id-v1"
  || public_key)**。ノードは起動時に鍵を生成し、`Node::my_id()` はその
  導出値（従来の `NodeId::random` は使わない）
- `Statement`（protocol）: `LogHead { chunk, epoch, seq, time, state_hash,
  history_hash }` / `Ownership { chunk, epoch, from_seq }`。
  `signing_bytes()` は固定幅の正準エンコード
- `SignedStatementPayload { signer, statement, signature }`
  （signature は serde 配列上限のため `Vec<u8>`、検証時に長さ 64）
- `verify_signed_statement` / `verify_equivocation_proof` / `proof_digest`

### 署名つき宣言（protocol v8）

- `OwnershipClaimPayload.signed`（`Statement::Ownership`）
- `LogBatchPayload { epoch, head, .. }`（`Statement::LogHead`）
- `SnapshotDataPayload.head`（`Statement::LogHead`。chunk/epoch/seq/time と
  スナップショットから再計算した `state_hash`/`history_hash` の一致を要求）
- 新メッセージ `EquivocationProof`（MsgType 20、`MsgType::COUNT = 21`）
- 受信側は署名者導出 NodeId == source を必須にし、受信した有効宣言を
  `(signer, slot)` の観測表へ記録。不正な claim は `OwnershipAck(false)`・
  `claims_rejected`・`claim_rejected` 監査。不正な log/snapshot は捨てる

### 矛盾検出・証拠・追放（node.rs）

- スロット: LogHead は `(chunk, epoch)` の最新 seq のみ保持し同じ seq の
  別内容を矛盾と判定（seq 増加は上書き、減少は stale 無視）。Ownership は
  `(chunk, epoch)` ごとに 1 つ
- 矛盾 → `EquivocationProofPayload`。`observe_evidence` が署名・同一スロット・
  別内容・同一 accused を検証し、digest で重複抑止のうえ保存・追放・
  ピアへ broadcast
- 追放: `expelled` 集合へ恒久追加、membership/RTT 削除、送信チャネル切断、
  受信メッセージ無視、再接続拒否、dial/gossip から除外、監査
  `node_expelled`。`on_peers_dead` を呼び owner が追放された Standby を
  epoch+1 で昇格させ署名つき `OwnershipClaim` を broadcast
- 通常経路の自動検出: `admit_statement` が観測表の矛盾を見つけたら
  `observe_evidence` を呼ぶ（メッセージは適用しない）
- 構造操作（split/merge）は状態をイベントなしで変えるため対象の epoch を
  +1（同じ署名スロットで別 log head を署名して自己矛盾扱いされるのを防ぐ）。
  split の子チャンクは epoch 1
- heartbeat の `owned` gossip は `owner == source` のヒントだけ採用
  （第三者の所有を騙る gossip を無視）

## 判断

- **追放に quorum は置かない**: 証拠（同じ鍵による同スロットの別宣言 2 つ）は
  誰でも独立に検証できるため、中央の裁定や投票は不要。受け取った順序は
  ノードごとに違ってよい（追放は単調・恒久、証拠のゴシップで収束）。完全な
  BFT コンセンサス（Raft/PBFT）の再発明はしない
- **NodeId を公開鍵から導出**: 正しい証明書を持つノードが別ノードの ID を
  騙るのを防ぐ自己証明 ID。TLS 証明書はトランスポート認証のまま（役割分離）
- **署名は宣言と log head に限定**: 全メッセージ署名は帯域・遅延コストが
  大きい（PHASE-BYZANTINE-NOTE §4 の方針どおり）。heartbeat・ghost・
  handoff は未署名で、状態の正しさは検証可能配信のリプレイ/照合で補う
- **スナップショットは再計算ハッシュ一致を要求**: 署名だけでは「署名者は
  そう言った」だけで状態差し替えを防げないため、payload のスナップショット
  から `state_hash`/`history_hash` を再計算して head と照合する
- **追放の効果は恒久故障と同じ**: `on_peers_dead` を再利用して昇格させる。
  追放ノードの Standby 再複製・CRL 自動反映は将来課題として docs に明記

## 検証

- `byzantine` ユニット 2 件: identity と署名/なりすまし、矛盾証拠の受理条件
  （同一スロット・別 seq 拒否・framing 拒否・Ownership 矛盾・digest）
- protocol 9 件: v8 往復・MsgType 整合・既存検証
- node 新規 3 件:
  - `equivocation_proof_expels_owner_propagates_and_fails_over`
  - `conflicting_signed_head_is_auto_detected_and_expels_owner`
  - `forged_signatures_and_framed_evidence_are_rejected`
- `cargo test -p krapition-cluster`: 116 件成功（既存テスト含む）
- workspace 全体と clippy はこの後確認

## 参照

- `docs/byzantine.md`（設計）
- `PHASE-BYZANTINE-NOTE.md`（元の骨子）
- `docs/verifiable-delivery.md`（状態そのものの検証）
