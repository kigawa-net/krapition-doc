# PHASE-VERIFY 作業記録 — 検証可能配信（中央サーバーなし・トラストレス）

ブランチ: `wt/verifiable`（main `e833ddf` から分岐）

## 背景

ユーザー要望「サーバーのトラストレス対応」→ 方式として「中央サーバーなしの
検証可能配信」を選択。Krapition はマスターレスで、チャンクは Active/Standby
として別ノードに複製され、クライアント配信も任意のノードが担う。しかし
クライアントは配信元の値をそのまま信頼するしかなかった（`ClientSnapshot` に
検証材料がない）。単一サーバーを信頼せず状態を検証できる仕組みを入れる。

## 方針（3 層検証）

1. **内容コミット**: `ClientSnapshot` に SHA-256 の commit と
   `epoch`/`seq`/`state_hash`/`history_hash` を載せ、クライアントが
   全フィールドから再計算して改ざんを検出する
2. **独立ノード照合**: `CommitRequest` → `ChunkCommit` を Active / Standby /
   Frozen のどの複製でも応答。同じ最高 `seq` でハッシュが食い違えば
   乖離証拠（`Diverged`）。低い `seq` は遅延として無視
3. **決定論リプレイ**: `ProofRequest` → `ProofData`（基準スナップショット +
   適用イベント列 + 先端コミット）。`verify_replay` が物理を再実行し、
   先端の `seq`/`state_hash`/`history_hash` を再現することを確認する

## 実装

- `krapition-ecs`: `World::write_canonical`（生存エンティティを ID 順、
  dead スロット除外、静的箱・ボンドをソート、浮動小数はビットパターン）
- `krapition-physics`（`sha2` 追加、`commit.rs` 新設）:
  - `state_hash(world, time, seq, gravity)`
  - `Chunk::state_hash()` / `Chunk::history_hash()`
  - `history_hash` を `Chunk` と `Snapshot` に追加（イベントごとに連鎖、
    genesis は状態込み、split は親履歴＋子状態のマーカー、restore で復元）
  - `replay_applied(base, events, tip_time) -> Result<Chunk, ReplayError>`、
    `verify_replay(...)`（seq ギャップ・時間逆行・ハッシュ不一致を拒否）
  - `Chunk::apply_event` を `pub(crate)` 化（apply を replay と共有）
- `krapition-protocol`（protocol v7、`sha2` 追加）:
  - `ClientSnapshotPayload` に `epoch`, `seq`, `state_hash`, `history_hash`,
    `commit` を追加。`client_snapshot_commit` / `recompute_commit` /
    `verify_commit`
  - 新メッセージ: `CommitRequest`(16) / `ChunkCommit`(17) /
    `ProofRequest`(18) / `ProofData`(19)、`MsgType::COUNT = 20`
  - `PROTOCOL_VERSION = 7`
- `krapition-cluster`:
  - `proof_bases: Mutex<HashMap<ChunkId, Snapshot>>`（Active の基準
    スナップショット）。`add_active_chunk` で seq 0 を基準化、
    `step_chunk_until` の定期スナップショットで**前回の `snap_cache` を
    新しい基準**にし、ログをその seq+1 以降に合わせて compact、
    `flush_chunk_to` のスナップショット送信時も基準更新、split/merge は
    新しいスナップショットを基準に再設定
  - `Node::chunk_commit(chunk)`（Active/Standby/Frozen の複製値）と
    `Node::chunk_proof(chunk)`（Active。基準がログと連続しないときは
    base == 現スナップショット・イベント空のチェックポイント証明へ
    フォールバック）
  - 配信 `deliver_client_snapshots` が commit / state_hash / history_hash /
    seq / epoch を計算して `ClientSnapshot` に詰める
  - `Message::CommitRequest` / `ProofRequest` のハンドラ（応答のみ）
  - 新モジュール `verification.rs`: `verify_client_snapshot`,
    `verify_proof`, `NodeCommitment`, `check_commitments` → `Agreement`
    （`NoData` / `Single` / `Agreed` / `Diverged`）
- `apps/krapition-client-demo`: 受信スナップショットの `verify_commit` を
  全件確認し `verified snapshots (SHA-256 content commit): N` を出力
- docs: `docs/verifiable-delivery.md` 新設、README（方針・索引・構成）、
  本ファイル

## 判断

- **3 層に分けた理由**: 内容コミットだけではサーバー自身が作った嘘の
  ハッシュも一致してしまう。独立ノード照合で単一の嘘を、リプレイ証明で
  計算の正しさ（イベントとの整合）を補う。照合とリプレイは用途が違うため
  別メッセージ（軽量なコミット照会と重い証明取得）にした
- **リプレイ証明の基準を「前回の定期スナップショット」にした**:
  現在のスナップショット + 適用ログでは過去を再構成できない。定期
  スナップショット時に旧キャッシュを基準へ移し、ログをその seq+1 以降に
  揃えることで、追加の記憶域をスナップショット 1 個に抑えて連続リプレイ
  窓を維持する（通常の compact keep は従来の 1000 と同じ）
- **構造操作・failover はチェックポイント基点にリセット**:
  split/merge はイベントではない物理構造変更、failover/migration では
  ログと基準の連続性が保証できないため、チェックポイントのみの証明を
  返す。クライアントは複数ノード合意やピン留めでアンカーする（設計に明記）
- **`Diverged` の比較は最高 seq のみ**: 遅れて同期中のレプリカを
  「嘘」と誤判定しないため。同じ seq でハッシュが異なる場合だけを
  矛盾証拠とする
- **浮動小数はビット厳密**: 1cm 収束の許容はコミット照合に使わない
  （1 ULP でも不一致は失敗側）。クロスアーキテクチャの許容幅は将来課題
- **署名は今回入れない**: 送信者認証は TLS/将来の Byzantine 対応
  （`PHASE-BYZANTINE-NOTE.md`）の領分。ここではデータ検証に限定

## 検証

- `cargo test -p krapition-ecs -p krapition-physics -p krapition-protocol`:
  正準エンコード、状態/履歴ハッシュ、リプレイ、commit 改ざん検出、
  v7 フレーム往復、MsgType 整合
- `cargo test -p krapition-cluster`: 111 件成功。新規 3 テスト
  - `client_snapshot_is_verifiable_and_matches_chunk_commit`
  - `independent_replicas_agree_and_divergence_is_detected`
  - `proof_replays_to_tip_across_compaction`
  - 既存テストの競合修正: `site_outage_fails_over_to_surviving_site` が
    `t1` の拠点学習を待たずに候補を assert していたため wait_for を追加
- `cargo run --release -p krapition-client-demo`: 全スナップショット検証
- workspace 全体と clippy はこの後確認
