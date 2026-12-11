# PHASE-TIMEOUTS 作業記録 — 操作タイムアウトの方針定数化

ブランチ: `wt/timeouts`（main `eafd501` から分岐）

## 背景

v0.3-4 で heartbeat 周期・分断検出の既定値は定数化したが、操作系の待ち
（hello 初回・claim ack・handoff ack・redial 間隔）が各所に `5s` / `1s` の
ハードコードで散っていた。変更時の見落とし（片側だけ変える等）を防ぐため
方針定数に集約した。動作変更なし。

## 変更

- `krapition-cluster/src/node.rs`
  - `FIRST_MESSAGE_TIMEOUT` / `CLAIM_ACK_TIMEOUT` /
    `HANDOFF_ACK_TIMEOUT`（各 5s）、`DIAL_COOLDOWN`（1s）を追加。
    いずれも故障検出（500ms）の桁上という意図を doc に明記
  - 使用 4 か所を置換（`register_boxed` 初回・`migrate_chunk_to`・
    `route_exit`・heartbeat の redial 冷却）
  - boundary.rs の未使用 `Duration` import を削除
  - テスト `operation_timeouts_dwarf_failure_detection`:
    待ち ≥ 検出×10、冷却 > 周期×5 を固定
- `docs/v0.2-design.md`: 変更なし（§15-4 は解決済み、本件はその貫徹）

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: **30 passed / 0 failed**（+1）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）
