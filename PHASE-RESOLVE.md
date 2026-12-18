# PHASE-RESOLVE 作業記録 — URI 問合せ窓口（Node::resolve_chunk）

ブランチ: `wt/resolve-endpoint`（main `ada93c1` から分岐）

## 背景

uri-routing-v0.2 §3 は client-driven 反復＋next-hop ヒントの手順を定めたが、
ノード側の応答窓口が未実装だった（parse/format と `choose_next` は
PHASE-URI-TYPES で済み）。ノードの内部状態（roles / neighbors /
membership）から `ResolveOutcome` を作る窓口を実装した。

## 変更

- `krapition-cluster/src/node.rs`
  - `Node::resolve_chunk(chunk) -> ResolveOutcome`:
    1. 自ノードの roles: Active/Frozen なら `Found { 自 addr, epoch }`。
       Standby なら owner を特定し、membership で addr が分かり
       **direct で alive** なら `Found { owner addr, epoch }`。
       owner は確定しているが alive 観測がなければ `Unknown`
       （failover が自ノードを昇格させるので、client は retry が正しい）
    2. neighbors に該当 chunk があれば、各 owner の addr を添えて
       `Hints`（membership に addr がなければ `addr: None`）
    3. 手がかりなし → `Unknown`（推測しない。§9 と整合）
  - ロック順: neighbors ロックは保持したまま membership をロックしない
    （収集してから addr を逐次参照）
  - テスト 1 件: 自 Active の Found（自 addr・epoch）／Standby 経由の
    Found（owner addr）／neighbor 経由の Hints／未知 chunk の Unknown
- `docs/uri-routing-v0.2.md`: §3 に窓口の実装、§7 チェックリスト更新

## 検証（2026-12-19）

- `cargo test -p krapition-cluster`: **46 passed / 0 failed**（+1）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- epoch 付き利用と stale 時再解決の呼び出し側規約（Found は epoch を返す。
  利用側 retry ループは URI 消費者が実装）
- client 反復ループ本体（visited + TTL 16）は `choose_next` と
  `ResolveOutcome` の組み合わせで書けるが未統合
- gossip への所有マップ搭載（§5-1）
