# PHASE-SERDEFIX 作業記録 — postcard と `skip_serializing_if` の非互換修正

ブランチ: `wt/timeout-probe`（main `fd573fc` から分岐、統合 `ddd6c42`）

## 背景（誤認の解消）

`flush_after_compaction_resyncs_from_snapshot` と
`voluntary_migration_moves_chunk` の 2 テストが高負荷時に失敗し、
長期間「**load 起因のタイミング問題**」として扱っていた。実際には
**機能バグ**だった（負荷は無関係。負荷が落ちても失敗した）。

## 原因

`World`（`krapition-ecs`）の末尾フィールド 2 つが

```rust
#[serde(default, skip_serializing_if = "Vec::is_empty")]
static_boxes: Vec<StaticBox>,
#[serde(default, skip_serializing_if = "Vec::is_empty")]
bonds: Vec<(EntityId, EntityId, f32)>,
```

だった（`01fb1aa` で静的箱、`296f98b` でボンドを追加した際に導入）。

**postcard は非自己記述形式**で、構造体をバイト列として順に読む。
末尾フィールドが省略されるとデコーダは「構造体がここで終わる」ことを
検出できず、残りバイトを他のフィールドとして読んで
`DeserializeUnexpectedEnd` を返す。`#[serde(default)]` は
「フィールドが存在しない」ことを形式が示せないため効かない。

被害の連鎖:

1. `SnapshotData` のデコードが失敗（空 World で 10B なのに 12B 必要）
2. `read_message` が `Err` → 読みタスクが終了 → **接続切断**
3. standby が snapshot を受け取れず、`b.chunk_seq == 2600` が永遠に来ない
4. migration も同様（snapshot を受け取る側で切断）

## 切り分けの経緯

1. タイムアウトを 15s / 20s に延ばしても失敗 → 負荷でないと判断
2. 受信側に `[dbg] read error` を仕込む → `codec: payload: Hit the end of buffer`
3. codec にデコード種別ログ → `type=SnapshotData` で失敗を特定
4. 最小再現（空 World の postcard roundtrip、`skip` を 1 個/2 個付けた
   構造体）で **`skip_serializing_if` が原因と確定**

## 変更

- `krapition-ecs/src/lib.rs`: `skip_serializing_if` を廃止し
  **常に Serialize**（空でも 1B ずつ。postcard では末尾フィールドの skip は
  不可能）。理由をコメントに明記
- `krapition-protocol/src/header.rs`: wire レイアウトが変わるため
  **`PROTOCOL_VERSION` 2 → 3**（ヘッダ検証が新旧を拒否する）
- `krapition-protocol/src/codec.rs`: 回帰テスト
  `snapshot_payload_roundtrips_with_empty_world`（postcard 単体＋フレーム経由）
- `docs/DEMO.md` / `krapition-cluster/src/lib.rs` のプロトコル記載を v3 に更新

## 教訓

- **タイムアウト失敗を「負荷」と断定する前に、タイムアウトを延ばして
  再現するか試す**（延長しても失敗 = 機能バグ）
- エラーを握りつぶさない。`Err(_) => break` にログを入れると即座に判明した
- **postcard で送る型に `skip_serializing_if` を使わない**
  （末尾フィールドは特に致命的。途中フィールドでも順序依存で壊れうる）
- wire レイアウトが変わる変更は `PROTOCOL_VERSION` を必ず上げる

## 検証

- 両失敗テストが**元のタイムアウト（3000ms）で緑**
- `cargo test --workspace --exclude krapition-viewer`: 全 19 スイート成功・
  失敗 0（cluster 63 件 = 既存 61 + 広域 2）
- `cargo clippy --workspace --all-targets`: 警告 0
