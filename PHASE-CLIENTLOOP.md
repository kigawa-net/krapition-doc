# PHASE-CLIENTLOOP 作業記録 — クライアント反復ループ＋epoch 利用規約

ブランチ: `wt/client-loop`（main `6a85ef5` から分岐）

## 背景

PHASE-RESOLVE でノード側の問合せ窓口（`Node::resolve_chunk`）が入り、
`choose_next`（純粋関数）もあったが、§3 のクライアント反復ループ本体と、
§4 の「epoch 付き利用と stale 時再解決」の呼び出し側規約が残っていた。

## 変更

- `krapition-cluster/src/uri.rs`
  - `resolve_loop(entry, ttl, query)` を追加（`Future` トレイト境界の
    async 関数）。entry から query を叩き、`Hints` は `choose_next` で
    未訪問の候補へ、`Found` / `Unknown` / TTL / 走破不能は即終了。
    visited 破棄によりサイクルは必ず止まる（推測しない fail-stop）
  - テスト 3 件: hints 経由の Found（2 hop）、サイクル終了、
    即時 Unknown・TTL 0（1 回も query しない）
- `lib.rs`: `resolve_loop` を再エクスポート
- `docs/uri-routing-v0.2.md`
  - §4 に呼び出し側規約の pseudocode を明文化:
    `resolve_loop` → `Found { addr, epoch }` で利用 → stale 拒否なら
    **同じ URI** で再解決ループ、`Unknown` は fail-stop
  - §7 チェックリストを更新

## 検証（2026-12-19）

- `cargo test -p krapition-cluster uri::`: **7 passed / 0 failed**（+3）
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- gossip への所有マップ搭載（§5-1）。現状は hop 数が増えるだけの
  手順だが、隣接外の所有者を 1 ホップで知るにはこれを待つ
