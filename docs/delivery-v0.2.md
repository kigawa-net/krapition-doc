# クライアント配信の間引き方針（v0.2 §10、§15-5）

近隣のみ・動的レートの方針と、その根拠となる帯域試算。
**near/mid/far の tier 間引きは実装済み**（プロトコル v5: `Viewpoint` /
`ClientSnapshot`、`krapition-cluster::delivery`、`Node::deliver_client_snapshots`）。
本書は具体値（§15-5 の要求）の決定記録と実装の対応をまとめる。

## 1. 測定値（再現可能）

```bash
cargo test -p krapition-protocol ghost_batch_wire_sizes -- --nocapture
```

postcard 実測（2026-12-10）:

| ghosts/batch | payload | 備考 |
|---|---|---|
| 0 | 11 B | chunk id・時刻のみ |
| 1 | 68 B | |
| 100 | 5711 B | フレーム全体 5779 B（+4B len +64B ヘッダ） |
| 1000 | 57884 B | 限界余裕あり（上限 16MB ≒ 28万 ghosts/frame） |

- 限界コスト: **約 58 B/ghost**（1000 件でも単価不変、varint id のため）
- 式: `bytes/round = 79 + 57.9 × B`（B = 境界 ghosts 数、固定部 79 = 68 + 11）
- ghost 1 件の内訳: id(2) + position 3×f64(24) + velocity 3×f32(12) +
  半径・逆質量・反発 3×f32(12) + 時刻 f64(8) ≒ 58

## 2. 帯域表（間引きなし、全帯域毎ラウンド送信時）

`bytes/s = (79 + 57.9 × B) × R`（R = sync rounds/s、隣接 chunk ごと）

| B＼R | 1/s | 10/s | 60/s |
|---|---|---|---|
| 100 | 5.9 KB/s | 59 KB/s | 352 KB/s |
| 1000 | 58 KB/s | 580 KB/s | 3.5 MB/s |
| 10000 | 579 KB/s | 5.8 MB/s | 35 MB/s |

読み方: コンテスト版（境界数百〜千、R=10 前後）なら 1 隣接あたり
数百 KB/s。問題になるのは B が万超かつ R が高い場合であり、
そこを tier 間引きで削る。

## 3. Tier 方針（具体値・実装済み）

距離はクライアントの視点（`ViewpointPayload::position`）からチャンク境界
（AABB）までのユークリッド距離（`delivery::distance_to_bounds`、内側なら 0m）。
しきい値は viewer の視程（renderer `far = 100.0`）を基準にする。
ノード間 ghost の静止抑制（`ghosts_unchanged`、PHASE-GHOST）とは別経路で、
クライアント配信の full-state スナップショットに tier を適用する。

| 帯域 | 距離 | 送信頻度 | 係数 | 根拠 |
|---|---|---|---|---|
| near | ≤ 30 m | 毎ラウンド | ×1 | 相互作用半径。cm 精度が必要な範囲 |
| mid | 30–100 m | 3 ラウンドに 1 回 | ×1/3 | 視程内だが遠方。0.3s 滞留（R=10/s 時） |
| far | > 100 m | 10 ラウンドに 1 回 | ×1/10 | 視程外。オンデマンド復帰で十分 |

送信要否は `delivery::send_due(tier, round, chunk)`:
`round % stagger == chunk % stagger`（near は常に true、mid stagger=3、
far stagger=10）。位相をチャンク ID でずらし、同一帯域のチャンクが同じ
ラウンドへ集中しないようにする。

混合例（near 20% / mid 30% / far 50%）: 実効係数
`0.2×1 + 0.3/3 + 0.5/10 = 0.35`。B=1000・R=10/s なら 580 → **約 200 KB/s**。

far の 1s 滞留で数 m/s の物体は数 m ずれるが、視程外のため描画に影響しない。
cm 精度が要るのは near のみ、という切り分けが tier の本質である。

## 4. 輸送との関係（将来の UDP/DTLS 移行を見据えて）

- 各 `ClientSnapshot` はその時点のチャンク全集合（full-state）であり冪等。
  受信側は置換するだけなので、1 回分の欠落は次回で自己治癒する。
  したがって本 tier 方針は **信頼性のない輸送でもそのまま使える**
 （v0.2 §10 の UDP/DTLS 行に対応、プロトコル形式変更不要）
- 現行は TCP 上で 1 接続・`Node::deliver_client_snapshots(round)` を
  呼び出し側の配信ループ（別 rate）から呼ぶ。描画配信用の専用ソケット
  分離は将来課題

## 5. 実装（プロトコル v5）

- クライアントは TCP 接続して `Message::Viewpoint { position }` を送るだけ
  （位置のみ。距離判定はチャンク所有ノードが行う）。接続先ノードは
  `viewpoints` に保持し、切断時に掃除する
- protocol v7 以降、`ClientSnapshot` は `epoch`/`seq`/`state_hash`/
  `history_hash`/`commit`（SHA-256 内容コミット）も運ぶ。クライアントは
  単一サーバーを信頼せずに内容・独立ノード照合・決定論リプレイで検証できる
  （[`docs/verifiable-delivery.md`](./verifiable-delivery.md)）
- `Node::deliver_client_snapshots(round)` が所有 Active チャンクについて
  `Message::ClientSnapshot { chunk, round, tier, time, entities }` を送る。
  `entities` は境界 ghost と同じ `GhostEntity` 射影（ID 昇順・full-state）
- 集計: `Node::delivery_stats() -> DeliveryStats`（帯域別の送信バッチ数・
  間引き数・バイト数・エンティティ数。バイト数は 4B 長 + 64B ヘッダ + payload）
- ヘッドレス確認（実 2 ノード TCP・3 チャンク・near/mid/far 1 サンプルずつ）:

  ```bash
  cargo run --release -p krapition-client-demo
  ```

  13 ラウンドで near=13（毎回）・mid=4（1/3）・far=1（1/10）、
  実測ワイヤ長は 100 エンティティで near 7,580B / mid 7,580B / far 7,580B
  （1 バッチあたり。ヘッダ込み）。帯域別バイトを Prometheus 形式
  （`client_delivery_{near,mid,far}_{batches,bytes,skipped,entities}_total`）で
  出力する
- チェックリスト:
  - [x] 視点フィードバック（`Viewpoint` メッセージ・切断時掃除）
  - [x] 帯域別送信カウンタ（`send_due` の round 剰余・`DeliveryStats`）
  - [x] Prometheus に帯域別送信バイトを追加（`DeliveryStats` → `krapition-client-demo` が出力）
