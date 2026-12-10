# PHASE-ROLE-AUDIT 作業記録 — 所有権・liveness 監査カウンタ

ブランチ: `wt/role-audit`（main `c851ee2` から分岐）

## 背景

PHASE-AUDIT で handshake 失敗カウンタを入れ、security-v0.2 §6 に
残り 4 件（所有権変更・failover・migration・分断検出）が残った。
いずれも既存コード経路上の確定点で計数できるため、同型で追加した。
これで §3 の監査対象 5 イベントはすべて観測可能になった。

## 変更

- `krapition-cluster/src/node.rs`
  - `RoleEvents { claims_accepted, claims_rejected, failover_promotions,
    migrations_completed, partitions_observed }`＋ `role_event_stats()`
  - `handle_claim`: 受理/拒否の確定点で計数（roles ロック解放後、ネストなし）
  - `on_peers_dead`: 昇格数だけ `failover_promotions` を加算
  - `migrate_chunk_to`: 受理確定で `migrations_completed += 1`
  - `heartbeat_round`: `prune` で dead が出たら件数を `partitions_observed` に加算
  - 既存テスト 2 件を拡張: failover で promotions=1・partitions≥1、
    migration で sender=1・receiver accept=1、stale claim（epoch 1 < 2）の
    拒否計数まで検証
- `krapition-cluster/src/lib.rs`: `RoleEvents` を再エクスポート
- `docs/security-v0.2.md`: §3 の観測手段と §6 チェックリストを更新
  （§3 の 5 イベントすべてに観測手段がついた）

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: **26 passed / 0 failed**
- `cargo clippy`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- 集約・改ざん検知・保持期間（§6 残り）。カウンタは揮発メモリのため、
  再起動で消える。永続監査ログは未着手
- 失敗・拒否の内訳分類（期限切れ・SAN 不一致・stale epoch の区別）
- 所有権以外のメッセージ監査（log batch の送受は message_stats で代替可能）
