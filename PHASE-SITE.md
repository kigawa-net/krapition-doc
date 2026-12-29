# PHASE-SITE 作業記録 — 拠点グルーピング（protocol v6）

ブランチ: `wt/site-group`（main `ad98aa8` から分岐）

## 背景

`docs/wide-area.md` §4-2 の将来課題。全ノードを単一の広域 timing にすると、
物理的に同じ拠点（LAN）にいるノードの検出も `dead 5s` まで鈍る。拠点ラベルを
gossip して、**拠点内は密（LAN 既定）、拠点間は疎（広域既定）**の時間定数を
使い分ける。

## 変更

### プロトコル v6（`krapition-protocol`）

- `PeerHint.site: Option<String>` を追加。self hint と gossip する全 peer の
  hint に site を載せる
- `PROTOCOL_VERSION` 5 → **6**（postcard 固定レイアウトのため非互換）

### メンバシップ（`membership.rs`）

- `PeerInfo.site: Option<String>`（直接 heartbeat で更新、gossip は欠落のみ補完）
- `configure_site(site, local_dead)` で拠点モード有効化
- `timeout_for(id)`: peer が同じ site なら `local_dead`、それ以外は
  `dead_timeout`（remote）。**site 不明（None）は拠点間扱い**（安全側）
- RTT フロア `4×RTT` は従来どおり `max(base, floor)` で上に乗る
- `is_local_site(id)` / `site_of(id)` / `known_peers_with_site()` を公開
- `heartbeat_from` に `from_site: Option<&str>` と known の site を追加

### ノード（`node.rs`）

- `SiteConfig { site, local_hb, local_dead, remote_hb, remote_dead }` と
  `Node::start_sited(listen, bootstrap, cfg)`
  - `start` / `start_wide_area` は site 未設定のまま（従来どおり単一 timing）
- heartbeat ループ: local 間隔で tick し、**拠点間 peer へは
  `remote_hb / local_hb` tick に 1 回だけ**送る（`heartbeat_round(include_remote)`）
  - site 未設定なら毎 tick 全 peer に broadcast（従来と同一）
- heartbeat payload に site を載せる（自分の hint + 既知 peer の hint）
- Heartbeat 受信で sender の hint から addr と site の両方を取り出して渡す
- `Node::site_of` / `Node::is_local_site` を公開（テスト・観測用）

## 判断

- **未知の site は拠点間扱い**: 同じ拠点かどうか分からない peer を LAN の
  短い timeout で切ると誤検出するため、長い方（remote）に倒す
- **gossip は欠落のみ補完**: 直接 heartbeat の site が正。gossip の古い値で
  上書きしない
- **ghost の頻度は未実装**: `sync_round` は呼び出し側（demo/viewer）が駆動
  するため、拠点別の間引きは別途設計（§4 項目 3 の ghost 間引きと合わせて）

## 検証

- `site_grouping_splits_local_and_remote_timeouts`（node）: 同 site=local_dead、
  他 site=remote_dead、site は gossip で伝播（B→C、C→A 双方を wait して確認）
- `site_grouping_splits_local_and_remote_dead_timeouts`（membership）:
  None=remote 扱い、RTT フロア優先、gossip の補完と非上書き
- `cross_site_heartbeats_are_sparser_than_local`: 800ms で local ~40 件 /
  remote ~4 件（拠点間が明確に疎）
- workspace 全スイート成功・失敗 0（cluster 98 件）、新規変更由来の clippy 警告 0

## 実装中の修正

- テストが稀に落ちた: `c.site_of(a)` を待たず即 assert していた。c は a の
  heartbeat を拠点間 cadence でしか受けないため、`wait_for` を追加
