# 検証可能配信（中央サーバーなし・トラストレス）

## 1. 目的と信頼モデル

Krapition のクラスタは**マスターレス**であり、チャンクは Active と
Standby の複製として別ノードに置かれる（`docs/wide-area.md` §4-4）。
クライアント配信も特定の中央サーバーが行うのではなく、**どのノードでも**
チャンクのスナップショット・コミットメント・証明を返せる。

本機能の目標は、**クライアントが配信元の単一サーバーを信頼せずに、
受け取った世界状態を検証できる**こと（トラストレス配信）。サーバーを
信頼する代わりに、次の 3 層で検証する:

1. **内容コミット（integrity）**: `ClientSnapshot` 自体に SHA-256 の
   内容コミットが載り、クライアントが受信内容から再計算して一致を確認する
2. **独立ノード照合（equivocation detection）**: Active/Standby など
   独立したノードへ同じチャンクの状態コミットを照会し、同じ `seq` で
   状態・履歴ハッシュが一致することを確認する。食い違えば嘘をついた
   ノードの証拠になる
3. **決定論リプレイ（correctness）**: ノードにリプレイ証明（基準
   スナップショット＋適用済みイベント列）を要求し、クライアント自身が
   物理を再実行して先端の状態・履歴ハッシュを再現する

### 信頼モデルの前提と限界

- **正直なノードが 1 つ以上**（照合相手が存在する）なら、状態を偽る
  サーバーは `Agreed` にならない（`Diverged` = 証拠）。全ノードが共謀
  した場合は原理的に検出できない（クライアント自身のリプレイと、事前に
  ピン留めしたチェックポイントが唯一の防御）
- **検閲（イベント欠落）**: 単一サーバーは「そのイベントは無かった」と
  主張できる。複数ノードの `seq` / `history_hash` の食い違いで検出する。
  合意形成による追放は `PHASE-BYZANTINE-NOTE.md` の将来課題
- **署名は付けない**: コミットはデータの同一性を保証するが「誰が言ったか」
  の暗号学的証明ではない。送信者認証は既存の相互 TLS（クラスタ内）、
  署名つき宣言は Byzantine 対応の将来課題
- **浮動小数のビット一致**: `state_hash` は f64/f32 のビットパターンを
  そのままハッシュする。同一実装・同一アーキテクチャのノード間では
  完全一致するが、異なるアーキテクチャ間で FP 演算結果が 1 ULP でも
  違えば `Diverged` になる（1cm 収束の許容はコミットの一致判定には
  適用しない — 安全性側に倒す）。クロスアーキの許容幅は将来課題
- **証明の基準点リセット**: 構造操作（split / merge）や failover・
  migration 直後はリプレイ基準スナップショットが揃わないため、
  `base.seq == tip_seq` の**チェックポイントのみの証明**を返す。
  クライアントは複数ノードの一致（または以前にピン留めしたコミット）で
  そのチェックポイントをアンカーする

## 2. プロトコル v7

ヘッダ形式は不変。`ClientSnapshot` のペイロード拡張と 4 種の
メッセージ追加で、旧 v6 ノードとはバージョンゲートで遮断される。

### 2-1. `ClientSnapshotPayload`（拡張）

- `epoch: u64`: 配信時点の所有権 epoch
- `seq: u64`: チャンクの適用ログ位置
- `state_hash: [u8; 32]`: チャンク全体の状態コミット（§3-1）
- `history_hash: [u8; 32]`: 適用イベント履歴チェーンのコミット（§3-2）
- `commit: [u8; 32]`: 上記を含む**全フィールド（commit 自身を除く）**と
  エンティティ列の SHA-256。ドメイン分離文字列
  `"krapition-client-snapshot-v1"` で区切り、整数は BE、浮動小数は
  ビットパターン。`ClientSnapshotPayload::recompute_commit()` で再計算、
  `verify_commit()` で判定する
- `tier` / `round` も commit に含める（配信メタデータの改ざんも検出）

### 2-2. `CommitRequest` / `ChunkCommit`

- `CommitRequestPayload { chunk }`（クライアント → ノード）
- `ChunkCommitPayload { chunk, epoch, seq, time, state_hash, history_hash }`
  （ノード → クライアント）
- **Active / Standby / Frozen のどれでも応答する**（そのノードが現在
  保持している複製の値を返す）。Standby が Active より遅れている場合は
  `seq` が低い—これは嘘ではなく遅延として扱う（照合は最高 `seq` 同士）
- 受信側の照合は `krapition_cluster::verification::check_commitments`

### 2-3. `ProofRequest` / `ProofData`

- `ProofRequestPayload { chunk }`（クライアント → ノード）
- `ProofDataPayload { chunk, epoch, base: Snapshot, events: Vec<AppliedEvent>,
  tip_time, tip_seq, tip_state_hash, tip_history_hash }`
- Active チャンクが応答する。`base` は基準スナップショット（`base.seq` の
  状態）、`events` は `base.seq+1 ..= tip_seq` の連続した適用イベント列。
  `base` を復元し `events` を順に適用して `tip_time` まで進めると、
  `tip_seq` / `tip_state_hash` / `tip_history_hash` が再現されなければ
  ならない（`krapition_physics::verify_replay`）
- `events` が空で `base.seq == tip_seq` のときはチェックポイントのみの
  証明（基準点リセット時）

## 3. 状態・履歴コミット

### 3-1. `state_hash`（`krapition_physics::state_hash`）

SHA-256 の入力: ドメイン `"krapition-state-v1"`、`time`（f64 ビット）、
`seq`（u64 BE）、`gravity` 3 成分（f64 ビット）、ワールドの正準バイト列
（長さ付き）。正準バイト列（`World::write_canonical`）:

- **生存エンティティを EntityId 昇順にソート**（スロット順・dead スロットに
  依存しない）: ID (u128 BE)、位置 f64×3、回転 f32×4、速度 f32×3、
  角速度 f32×3、逆質量・反発・半径 f32
- 静的箱をバイト列でソート、ボンド `(a, b, rest, limit)` もソート
- `bond_dt`（f64 ビット）、`bond_breaks`（u64）
- `index`（HashMap）は含めない

### 3-2. `history_hash`

- 初期値: `SHA256("krapition-history-v1" || state_hash(genesis, t=0, seq=0, gravity))`
- イベント適用ごと: `H = SHA256("krapition-event-v1" || prev || seq ||
  time || id || kind_encoding)`。`kind_encoding` は variant タグ +
  Force の EntityId (u128) と impulse f32×3
- `Snapshot` に `history_hash` を含める（postcard の末尾フィールドとして
  常にシリアライズ）。Standby のスナップショット復元・migration で履歴が
  引き継がれる
- `Chunk::new_split`: 子チャンクは新しい連鎖を
  `SHA256("krapition-split-v1" || parent_history || parent_seq ||
  state_hash(child, time, 0, gravity))` で開始する（split はイベントでは
  ないため基準点リセット）

### 3-3. リプレイ証明の基準スナップショット

- Node は Active チャンクごとに `proof_bases[chunk]` を保持する
  （初期値 = 作成時スナップショット seq 0）
- 定期スナップショット（`SNAPSHOT_EVERY_N` イベント）で、**直前の定期
  スナップショットを新しい基準**にし、ログはその `seq+1` 以降だけを
  残す（`compact_log` の keep 数を「現在 seq − 前回スナップショット seq」に
  する。通常は従来の `COMPACT_KEEP_N = 1000` と一致）
- 例外: flush でスナップショットを送ったときはそのスナップショットを基準に
  する。split / merge では新しいスナップショットを基準に再設定する
  （ログが連続しない・基準が古い場合はチェックポイントのみの証明へ
  フォールバックする）
- 性能: 基準スナップショットはチャンクごとに 1 つ余分に保持する
  （`snap_cache` と合わせて最大 2 スナップショット）。Merkle 化・増分
  証明で削減するのは将来課題

## 4. クライアント検証手順

1. `ClientSnapshot` 受信 → `verify_client_snapshot(&payload)`（commit 再計算）
2. 複数の独立ノード（Active と Standby など）に `CommitRequest` を送り、
   `check_commitments(&reports, chunk)` を実行:
   - `Agreed`（2 ノード以上が同じ state/history）→ 状態の一致を確認
   - `Diverged` → 矛盾証拠（ノード ID とハッシュの組）を保存・通報
   - `Single` → 1 ノードのみ（さらなる照会先を探す）
   - 低い `seq` のノードは遅延として無視（最高 `seq` 同士を比較）
3. `ProofRequest` → `verify_proof(&proof)` で先端状態を再現。前回検証した
   チェックポイントの `(seq, state_hash, history_hash)` を保持し、
   `proof.base.seq` がそのチェックポイントと一致する場合は
   `base.state_hash` / `base.history_hash` も突き合わせる（連鎖検証）。
   基準点リセット（チェックポイントのみ）の場合は手順 2 の合意で
   アンカーする

ライブラリ API: `krapition_cluster::verification`（`verify_client_snapshot`,
`check_commitments`, `verify_proof`）、
`krapition_physics::{state_hash, verify_replay, replay_applied}`。

## 5. 検証（テスト）

- physics/ecs: 正準バイト列がスロット順・dead スロットに依存しないこと、
  状態変更でハッシュが変わること、基準スナップショットからのリプレイが
  ビット一致すること、seq ギャップ・時間逆行・イベント改ざんで
  `verify_replay` が失敗すること、`history_hash` が snapshot 復元で
  保持されること
- protocol: `ClientSnapshotPayload` の commit 再計算と改ざん検出、
  新メッセージ 4 種のフレーム往復、`MsgType::COUNT` の整合
- verification ユニット: 同一 seq の一致／乖離検出／単一レポート／
  未報告、古い seq の無視、証明の改ざん検出
- cluster 連携:
  - `client_snapshot_is_verifiable_and_matches_chunk_commit`: 配信された
    `ClientSnapshot` の commit が検証でき、`CommitRequest` の応答と
    `seq`/`epoch`/`state_hash`/`history_hash`/`time` が一致。エンティティを
    改ざんすると commit 検証が失敗する
  - `independent_replicas_agree_and_divergence_is_detected`: Active と
    Standby に TCP で `CommitRequest` を送ると同じコミットが返り
    `Agreed`。片方の state_hash を偽造すると `Diverged`（2 グループの
    証拠）になる
  - `proof_replays_to_tip_across_compaction`: 2100 イベント・
    定期スナップショット 2 回を跨いで基準 = 前回スナップショット
    (seq 1000)・イベント 1100 件の証明が再現し、時間改ざん・先端
    ハッシュ改ざんで失敗する。TCP の `ProofRequest` でも同じ
  - `krapition-client-demo`: 全受信 `ClientSnapshot` の commit を検証し、
    `verified snapshots ...` を出力
