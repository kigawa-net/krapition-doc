# PHASE-GHOSTFIX 作業記録 — ghost baseline の再起動時陳腐化

ブランチ: `wt/ghost-fix`（main `06c6716` から分岐）

## バグ

`sync_round` の静止抑制（PHASE-GHOST）は送信済みセットを
`ghost_baseline` に覚えるが、neighbor の接続断で無効化していなかった。
neighbor が再起動（ghost store 喪失）して再 mesh しても、
境界が静止している限り再送が永久に抑制され、再起動側が blind のままになる。

再現テスト `restarted_neighbor_gets_ghosts_again` で確認:
修正前は最終 `sync_round` の `ghosts_sent == 0` で失敗（再送なし）。

## 変更

- `krapition-cluster/src/node.rs`
  - 接続 read ポンプ終了時（= peer 切断検知）に
    `invalidate_ghost_baselines_for(peer)` を呼ぶ
- `krapition-cluster/src/boundary.rs`
  - `invalidate_ghost_baselines_for`: その peer が所有する隣接 chunk の
    baseline を破棄。再接続後は full set を再送する（受信側は置換のため安全）
  - `add_neighbor`: 同一 chunk の再登録は置換（重複送信の防止）。
    所有権変更後の再登録を想定
  - テスト 2 件: 再起動 neighbor への再送、再登録の置換

## 検証（2026-12-11）

- 再現テストが修正前 FAIL → 修正後 PASS を確認
- `cargo test -p krapition-cluster`: **40 passed / 0 failed**（+2）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）
