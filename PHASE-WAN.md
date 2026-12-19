# PHASE-WAN 作業記録 — 広域（WAN）拠点間分散

ブランチ: `wt/wide-area`（main `296f98b` から分岐、統合 `fd573fc`）

## 背景

ノードを複数拠点に配置し、1 クラスタとして跨拠点で動かす構成を追加した。
前提ネットワークは **RTT 10〜100ms の広域リンク**（v0.2 §12 の「TCP/TLS」
前提を LAN から WAN に広げたもの）。設計は `docs/wide-area.md` にまとめた。

## LAN 設定が WAN で壊れる箇所（設計の要点）

| 設定 | LAN 既定 | WAN 100ms での挙動 |
|---|---|---|
| HB 間隔 100ms | 往復より十分短い | RTT と同規模。遅延が HB 間隔に溶け込む |
| dead 500ms（5×HB） | 十分 | 5 往復相当。200ms+ のスパイクで超過 → **誤検出 → failover 暴発 → epoch 競合** |
| ghost 同期（毎ラウンド） | 帯域余裕 | 58B/ghost × B × R を広域リンクが食う |

本質は「**dead 判定のマージン**」と「**ghost の鮮度・帯域**」の 2 点。
ack（`CLAIM_ACK_TIMEOUT` 等）・dial・TLS は 100ms RTT でも問題なし。

## 変更

- `krapition-cluster/src/node.rs`
  - `WIDE_AREA_HB_INTERVAL = 500ms`（100ms RTT の 5 往復を 1 回の HB で吸収）
  - `WIDE_AREA_DEAD_TIMEOUT = 5s`（**10×HB**。LAN の 5×HB から拡張）
  - `Node::start_wide_area(listen, bootstrap)`
- `docs/wide-area.md`（設計書）、README に「拠点間分散」方針を追加

## 判断

- **dead を 10×HB に広げた**: 誤検出のコスト（failover 暴発・epoch 遷移・
  再配分）は死に遅れより遥かに大きい。「止まる」は安全側だが実害がある
- **混在クラスタでも安全**: dead 判定は**自分の** HB 間隔ベース。広域ノードの
  dead が長い側に合わせると LAN ノードから「死に遅れ」になるだけで誤検出しない
- **ghost 帯域は運用で対応**: `sync_round` の呼び出し頻度を広域では 1〜2Hz に
  引き下げ（LAN は 10Hz 程度）。帯域の大きい順に守る優先順位は
  **log 複製（正しさ） > entity handoff > ghost（近似）**。ghost は自己治発
  するため帯域圧迫時は最初に削る

## 将来課題（`docs/wide-area.md` §4）

1. RTT 測定と HB 間隔の自動適応（`max(10×HB, k×RTT)`）
2. 拠点グルーピング（拠点内は密・拠点間は疎、トポロジ-aware gossip）
3. クラスタ間 ghost の間引き（`docs/delivery-v0.2.md` の tier は viewer 配信
   が目的でそのままは使えない。精度トレードオフの明示が必要）
4. 拠点単位のフェイルドメイン（1 拠点=複製グループ）

## 検証

- `cargo test -p krapition-cluster wide_area`（2 件）: 定数の関係
  （10×・HB>100ms・LAN 既定より保守的）、広域パラメータでの mesh 形成（両方向）
- **リンク障害注入テスト**（後続 `wt/link-chaos`、`chaos.rs`）:
  `tc netem` は root・名前空間が要るため、フレームポンプに `#[cfg(test)]`
  の gate（送信=片方向遅延＋停電、受信=停電）を入れた
  - `wide_area_link_stall_does_not_failover`: RTT 100ms ＋ 1.5s 停電で
    promote せず自己回復（設計の主張を実証）
  - `lan_defaults_failover_during_same_stall`: 同じ停電を LAN 既定で受けると
    誤検出する（広域タイミングが必要な根拠を固定）
- 実 WAN（物理的に離れた拠点間）での試験は**未実施**（将来課題）
