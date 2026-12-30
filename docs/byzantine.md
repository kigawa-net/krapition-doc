# ノード間 Byzantine 耐性

## 1. 目的と脅威モデル

現行の Active/Standby・epoch ガード・停止ルール（`docs/v0.2-design.md` §9）は
**crash-stop 故障**を前提にしてきた。しかしクラスタは相互 TLS で守られて
いても、**正しい証明書を持つノードが嘘の宣言やログを送る**（Byzantine
故障）場合、従来はそれを検出できなかった。

本機能の目標は、**単一の Byzantine ノードを暗号学的証拠で特定し、
中央の裁定者なしで追放・再構成できる**こと。対象とする攻撃と対策:

| 攻撃 | 対策 |
|---|---|
| 別ノードになりすまして所有権を主張 | Ed25519 署名つき `OwnershipClaim`（NodeId は公開鍵から導出） |
| 同じ `(chunk, epoch, seq)` で別の履歴・状態を主張（equivocation） | 署名つき log head を記録し、同じスロットの別内容を**矛盾証拠**として検証 |
| 署名のない・改ざんしたスナップショットで状態を差し替える | `SnapshotData.head` の署名と `state_hash`/`history_hash` の再計算一致を必須化 |
| 追放したノードのメッセージ・再接続・gossip | `expelled` 集合で恒久拒否（受信・接続受付・dial・gossip から除外） |
| 追放ノードが所有していたチャンクの停止 | 既存の `on_peers_dead` → Standby が epoch+1 で昇格（署名つき `OwnershipClaim`） |
| 第三者の所有を gossip で騙る | heartbeat の `owned` は `owner == 送信者` のヒントだけ採用（権威ある遷移は署名つき claim） |

### 対象外・残る前提

- **完全な BFT 合意（quorum/Raft/PBFT の再発明）はしない**。証拠は誰でも
  独立に検証できるので「追放の判断」に中央の合意は要らない。ただし
  **同じ証拠を受け取るタイミング**はノードごとに異なってよい（追放は
  単調・恒久で、証拠のゴシップで収束する）
- **証拠のない故障（沈黙・遅延）は従来どおり crash-stop の timeout/failover**
- **計算結果そのものの正しさは署名では保証しない**。署名は「誰がその
  宣言をしたか」を示すだけ。状態の正しさは検証可能配信（決定論リプレイ・
  独立ノード照合、`docs/verifiable-delivery.md`）で検証する
- **Sybil / 鍵漏洩**: クラスタ CA が発行する証明書と Ed25519 識別鍵は
  別管理。CA を信頼する前提は TLS と同じ。失効は CRL（既存）で行う。
  追放はメモリ上の恒久集合なので、恒久的な排除には CRL への反映が要る
- **検閲（イベント欠落）**: 証拠にならないため検出は複数ノードの
  `seq`/`history_hash` 照合（検証可能配信）に頼る
- **heartbeat 自体は未署名**: 生存・RTT・gossip は従来どおり。gossip の
  `owned` は採用を送信者自身の所有に限定した**ヒント**で、権威ある所有は
  署名つき `OwnershipClaim`。悪意あるノードが自分の所有を偽る（実在しない
  チャンクの epoch を高く主張する）ことは gossip 単体では防げないが、
  実所有者の応答・claim・検証可能配信の照合で不整合になる
- **物理状態の完全な Byzantine 検証**は `docs/verifiable-delivery.md` の
  範囲（複数ノード照合・リプレイ証明）と組み合わせる

## 2. ノード identity と署名

- `crates/krapition-cluster/src/byzantine.rs` の `NodeIdentity` が
  Ed25519 鍵対（ring）を生成する。ノード起動時に 1 つ作り、
  **NodeId = SHA-256("krapition-node-id-v1" || public_key)** とする
  （`node_id_from_public_key`）。したがって公開鍵から導出される NodeId を
  詐称するには対応する秘密鍵が必要
- `Statement`（`krapition-protocol`）は署名対象の宣言:
  - `LogHead { chunk, epoch, seq, time, state_hash, history_hash }`
  - `Ownership { chunk, epoch, from_seq }`
- 署名バイト列は `"krapition-statement-v1"` + 種別タグ + 各フィールドの
  固定幅エンコード（整数 BE、浮動小数はビットパターン）。Ed25519 署名は
  64 バイト（serde の配列上限のため `SignedStatementPayload.signature` は
  `Vec<u8>`、検証時に長さ 64 を要求）
- `verify_signed_statement` は署名検証と signer 公開鍵からの NodeId 導出を行う。
  受信メッセージでは**導出 NodeId == メッセージの source** を必ず要求する
  （`ByzantineError::SignerMismatch`）

## 3. 署名対象と受信時検証（protocol v8）

- `OwnershipClaimPayload.signed: SignedStatementPayload`
  - `Statement::Ownership { chunk, epoch, from_seq }` が payload の
    各フィールドと一致し、署名者が source であることを検証
  - 不正なら claim を適用せず `OwnershipAck { accepted: false }`・
    `claims_rejected` 加算・`claim_rejected` 監査
- `LogBatchPayload { epoch, head, .. }`
  - `head` は `Statement::LogHead` で、`chunk`、`epoch`、`seq`（最後の
    イベントの seq）、`time`（`tip_time`）が batch と一致することを検証。
    不正なら batch を捨てる
- `SnapshotDataPayload { head, .. }`
  - `head` の `chunk`、`epoch`、`seq`/`time`、および
    `state_hash(world, time, seq, gravity)` と `history_hash` を
    スナップショットから再計算して一致を要求。**署名・ハッシュが合わない
    スナップショットは復元しない**（状態差し替え攻撃の防止）
- 受信した有効な署名つき宣言は、送信者ごとの観測表に記録し、
  同じスロットの矛盾を検出する（§4）
- `HeartbeatPayload.owned`: `owner == source` のヒントだけを
  `note_ownership` に渡す（第三者の所有を騙る gossip を無視）

## 4. 矛盾証拠（equivocation evidence）

- **スロット**:
  - `LogHead` は `(chunk, epoch)` をキーに最新 `seq` のみ保持。
    同じ `seq` で署名内容が異なれば矛盾（`seq` が進めば上書き、古い
    `seq` は無視）。正しいノードは同じスロットで別内容に署名しない
  - `Ownership` は `(chunk, epoch)` ごとに 1 つ。`from_seq` が違う 2 署名は矛盾
- 矛盾を検出すると
  `EquivocationProofPayload { accused, first, second }` を作る。
  `verify_equivocation_proof` は次をすべて満たすときだけ受理する:
  1. 両署名が有効で、両方の導出 NodeId が `accused` と一致する
  2. 2 つのステートメントが同じスロット（LogHead は同じ `seq`、
     Ownership は同じ chunk/epoch）
  3. 署名対象バイト列が異なる（同一文の再送は証拠にならない）
- 証拠は**誰でも検証できる自己完結データ**。受理したノードは:
  1. `proof_digest`（順序非依存の SHA-256）で重複を抑止しつつ保存
     （`Node::equivocation_proofs`）
  2. `observe_evidence` を呼んだノードを追放
  3. `Message::EquivocationProof`（MsgType 20）で接続中ピアへゴシップ
     （受信側も検証して追放・再ゴシップ。重複は digest で停止）
- 追放の自動化: `admit_statement` が受信宣言の矛盾を検出した場合、
  その場で `observe_evidence` を呼び、以降の同じメッセージを適用しない

## 5. 追放と再構成

`Node::observe_evidence` → 内部的に追放:

- `expelled: HashSet<NodeId>` に追加（ノードの生存中は恒久）
- membership と RTT サンプルから削除（`Membership::remove_peer`）、
  接続送信チャネルを落とす。`handle_message` は source が追放済みなら
  全メッセージを無視、`register_boxed` は再接続を拒否、heartbeat の
  gossip/redial からも除外
- 監査ログに `node_expelled`（accused、chunk、epoch）を記録
- 検証済み証拠を残りピアへゴシップ
- 所有権の扱い: `on_peers_dead(vec![accused])` を呼び、**owner が追放
  ノードの Standby を epoch+1 で Active に昇格**し、署名つき
  `OwnershipClaim` を broadcast する。追放は恒久故障として扱う
- 構造操作（split / merge）はイベントではなく状態を変えるため、
  対象チャンクの epoch を +1 して署名スロットを変える（正しいノードが
  同じスロットで別の log head を署名して誤って自己矛盾扱いされるのを防ぐ。
  split の子チャンクは epoch 1 で開始）

### 追放後の残課題（将来）

- 追放で失われた Standby の**自動再複製**は実装済み
  （`Node::set_auto_standby(true)`、`docs/wide-area.md` §4-4。追放は
  `on_peers_dead` を経由するため自動配置の対象になる）
- 恒久的な排除のための **CRL 反映の自動化**（現在は運用者が CA で失効）
- 追放ノードの資産（未確認の証拠・未決の claim）の追加処分・slashing

## 6. 検証（テスト）

- `byzantine::tests`:
  - `identity_binds_node_id_to_public_key_and_verifies_signature`:
    NodeId 導出、署名検証、改ざん・別宣言の拒否、別鍵のなりすまし不可
  - `equivocation_proof_requires_same_slot_different_content_same_signer`:
    同一スロットの矛盾受理、同一文・別 seq・別署名者（framing）の拒否、
    digest の順序非依存、Ownership スロットの矛盾
- protocol: v8 フレーム往復（`OwnershipClaimPayload`、`LogBatchPayload`、
  `SnapshotDataPayload`、`EquivocationProof`）、`MsgType::COUNT` 整合
- node:
  - `equivocation_proof_expels_owner_propagates_and_fails_over`:
    3 ノード mesh。Active A の矛盾証拠（A 自身の鍵で署名した 2 つの
    log head）をクライアント経由で B に渡すと、B が A を追放・B の
    Standby が epoch 2 で昇格（`failover_promotions == 1`）・証拠が
    C へゴシップされて C も追放。証拠は再検証可能
  - `conflicting_signed_head_is_auto_detected_and_expels_owner`:
    通常の複製経路で観測した log head と矛盾する署名つき head を
    受信すると自動検出・追放・昇格
  - `forged_signatures_and_framed_evidence_are_rejected`:
    フィールドと一致しない署名つき claim は拒否（`claims_rejected`、epoch 不変）、
    署名破損の証拠は `BadSignature`、別署名者による framing は
    `WrongAccused` で追放しない
- 既存 113 テスト（署名つき claim/log/snapshot への移行後も含む）は全緑
