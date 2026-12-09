# PHASE-SNAP 作業記録 — 定期スナップショット＋既定タイミング (v0.3-3/4)

ブランチ: `wt/snap-policy`（main `da2d575` から分岐）

## 背景

v0.2 §6「状態 = ログ + 動的スナップショット」は間隔の具体値が未定（§15-3）、
分断検出閾値も仮置き（§15-4）だった。Active のログは無限に伸びる実装だった。

## 変更

- `krapition-physics/src/chunk.rs`
  - `log_base` 追加（`log[i].seq == log_base + i + 1` を不変条件に）
  - `compact_log(keep)`: 末尾 N 件を残して破棄、`log_base` を更新
  - `restore()`: 圧縮後の index ずれに対応（saturating＋clamp）
  - 単体テスト 2 件（圧縮の base 記録、圧縮後の restore）
- `krapition-cluster/src/node.rs`
  - 定数: `SNAPSHOT_EVERY_N = 1000`、`COMPACT_KEEP_N = 1000`（v0.3-3 初期値）
  - 定数: `DEFAULT_HB_INTERVAL = 100ms`、`DEFAULT_DEAD_TIMEOUT = 500ms`（= 5×HB、v0.3-4）
  - `Node::start_default()`: 既定タイミングでの起動
  - `snap_cache`: Active チャンクごとの最新定期スナップショット
  - `step_chunk_until`: 前回スナップから 1000 イベント適用ごとに snapshot＋compact
  - `flush_chunk_to`: peer の `sent` が圧縮済み領域を指す場合はログではなく
    ライブスナップショットを送信（standby の forward-only restore と `sent` 更新で前進）
  - `handle_snapshot_request`: live と同 seq のキャッシュがあれば world clone を省略
  - テスト 4 件: 既定値の 5 倍則、start_default mesh、圧縮＋キャッシュ、
    圧縮後の flush によるスナップショット再同期（world 一致まで検証）

## 検証（2026-12-10）

- `cargo test -p krapition-cluster`: **24 passed / 0 failed**（+4）
- `cargo test -p krapition-physics`: **16 passed / 0 failed**（+2）
- `cargo test --workspace --exclude krapition-viewer`: 全緑
- `cargo clippy --all-targets`: 警告ゼロ（`large_enum_variant` は Box 化で解消）
- `krapition-demo`: 保全則 OK（entities 2000、handoffs 614）

## 注意：デモ壁時間の悪化は環境要因

- 本 worktree で 25s / 140s（ack timeout 5 / 28 件）を観測したが、
  同時刻の main（変更なし）でも 45s（ack timeout 9 件）。
  マシン load average ~30 下での handoff ack RTT 停滞（1 件 5s）が支配的で、
  本変更によるものではない（83ms の記録は低負荷時のもの）。

## 残課題（将来）

- M バイト基準のスナップショット間隔（§15-3 の後半）は未実装。現状は件数基準のみ
- ログ圧縮は Active 側のみ。Standby の `expected_seq` 追従は flush 駆動のまま
