# PHASE-GHOSTTHIN 作業記録 — cross-site ghost のラウンド間引き

ブランチ: `wt/ghost-thin`（main `b5127c9` から分岐）

## 背景

`docs/wide-area.md` §4-3 の将来課題（§4-2 の残り「cross-site の ghost 送信
頻度」も同時に解消）。拠点間 neighbor へは毎 `sync_round` で全 `GhostBatch`
を送っており、広域リンクの帯域を圧迫しうる。

## 方針

**拠点間 neighbor への GhostBatch を N ラウンドに 1 回に間引く**。
同じ拠点の neighbor と **handoff（EntityHandoff）は間引かない**。

- 送る ghost 集合は**毎回全件**（部分集合にしない）ので、受信側の
  replace 意味論は崩れない。古くなるのは「前回送った位置からの経過」だけ
- 精度トレードオフ: 遠隔 ghost の位置ずれは最大 `(N-1) × ラウンド間隔`。
  拠点内（cm 精度が要る範囲）は毎ラウンドのため影響なし
- 位相はチャンク ID でずらす（`round % every == chunk % every`、
  `delivery::send_due` と同じ規則）。全チャンクが同じラウンドに集中しない

## 変更

- `SiteConfig.remote_ghost_every: u32`（1 = 毎ラウンド、site 未設定は 1）
- `Node`:
  - `remote_ghost_every`（SiteConfig から）
  - `sync_rounds: std::sync::Mutex<HashMap<ChunkId, u64>>`（チャンクごとの
    ラウンド番号。`sync_round` 呼び出しごとに +1）
- `boundary.rs`:
  - `pub fn remote_ghost_due(round, chunk, every)`（位相規則）
  - `sync_round_inner`: 拠点間 neighbor（`site.is_some()` かつ
    `!is_local_site(owner)`）は `remote_ghost_due` が false のラウンドで
    GhostBatch をスキップ。handoff は従来どおり毎ラウンド

## 判断

- **なぜ距離順の間引きでなくラウンド間引きか**: 距離順（境界マージン内を
  遠い順に落とす）は衝突精度の設計が要るうえ、部分集合を送ると受信側の
  replace ストアで残りの ghost が消える。ラウンド間引きは完全集合を維持し、
  精度への影響が「古さ」に限定される。距離順の間引きと圧縮は未実装として
  残す
- **handoff を間引かない理由**: 越境は正しさ（エンティティの所有権移動）。
  ghost は近似（衝突判定の補助）なので、削る優先順位は ghost が先

## 検証

- `remote_ghost_due_staggers_by_chunk`（unit）: every=3 で chunk 1 は
  ラウンド 1,4／chunk 2 は 2,5、every=1 は常に true
- `cross_site_ghosts_are_thinned_but_same_site_are_not`: 拠点間は
  `[1,0,0,1,0,0]`、同拠点は `[1,1,1]`
- `cross_site_handoff_is_not_thinned`: 送信ラウンドでない回（round 2）でも
  越境 handoff が即時実行され、受信側にエンティティが届く
- `cargo test -p krapition-cluster`: 101 件成功
- workspace 全体と clippy はこの後確認
