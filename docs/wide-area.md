# 広域（WAN）拠点間分散 — 設計と現状対応

対象: 複数拠点にノードを配置し、1 クラスタとして跨拠点で動かす構成。
前提ネットワークは **RTT 10〜100ms・帯域制限ありうる広域リンク**（v0.2 §12
の「TCP/TLS」前提を LAN から WAN に広げたもの）。

## 1. LAN 設定が WAN で壊れる箇所

現行の既定値（`DEFAULT_*`）は heartbeat 間隔 ×5 を dead 判定にする LAN 前提。

| 設定 | LAN 既定 | WAN 100ms での挙動 | 影響 |
|---|---|---|---|
| HB 間隔 100ms | 往復より十分短い | RTT と同規模。遅延が HB 間隔に溶け込む | 心拍が「遅い」か「死んだ」か区別しにくい |
| dead 500ms（5×HB） | 十分 | 5 往復相当。200ms+ のスパイクで超過 | **誤検出 → failover 暴発 → epoch 競合**（2 Active化の防止ルールが働くが、一時停止と再配分が発生） |
| ghost 同期（毎ラウンド） | 帯域余裕 | 58B/ghost × B × R を広域リンクが食う | 帯域圧迫。また ghost は送信側時刻の位置を載せるため、RTT 分 stale で衝突計算に使われる |
| ack / dial（5s / 1s） | 50× / 10× HB | 100ms RTT でも十分 | 問題なし（`CLAIM_ACK_TIMEOUT` 等） |
| TLS（mTLS） | — | 往復 1-2 回追加されるだけ | 問題なし |

**本質は「dead 判定のマージン」と「ghost の鮮度・帯域」の 2 点。**

## 2. 実装済み: 広域パラメータ

```rust
WIDE_AREA_HB_INTERVAL = 500ms   // 100ms RTT の 5 往復を 1 回の HB で吸収
WIDE_AREA_DEAD_TIMEOUT = 5s     // 10×HB。200〜500ms のスパイクを許容
Node::start_wide_area(listen, bootstrap)
```

- dead を 5×HB（LAN）から **10×HB（広域）** に広げ、遅延スパイクでの
  誤検出を避ける。誤検出のコスト（failover 暴発）は死に遅れより遥かに大きい
  （v0.2 §9「止まる」は安全側だが、epoch 遷移と再配分は実害）
- 混在クラスタ（LAN ノードと WAN ノード）でも問題ない: dead 判定は
  **自分の** HB 間隔ベース。広域ノードの dead が長い側に合わせると
  LAN ノードから見て「死に遅れ」になるだけで、誤検出はしない

## 3. 推奨運用（広域リンクをまたぐ場合）

- `sync_round`（ghost 同期）の呼び出し頻度をリンク帯域に合わせて下げる。
  現状は呼び出し側（demo/viewer）が毎ステップ呼ぶ。広域では
  **1〜2Hz**（LAN なら 10Hz 程度）が目安。精度への影響は
  ghost の滞留時間（1/f 秒 × 速度）で、cm 精度が必要な範囲
  （`CONVERGENCE_METERS`）に収まる範囲で選ぶ
- 帯域の大きい順に守る優先順位: **log 複製（正しさ） > entity handoff >
  ghost（近似）**。ghost は間引いても自己治発する（次ラウンドで正しい
  位置が届く）ため、帯域圧迫時は最初に ghost を削る

## 4. 将来課題

1. **RTT 測定と HB 間隔の自動適応**: 心拍 RTT を測り、dead を
   `max(10×HB, k×RTT)` で動的に決める。現状は固定値の 2 案のみ
2. **拠点グルーピング**: 拠点内は密（短 HB・高頻度 ghost）、拠点間は疎
   （長 HB・低頻度）。トポロジ-aware な gossip（拠点 ID を PeerHint に載せる）
3. **ghost の圧縮・間引き**: `docs/delivery-v0.2.md` の tier 方針は
   「viewer への配信」が目的で、クラスタ間 ghost は全件が必要な
   境界計算に使うため**そのままは適用できない**。クラスタ間用の
   間引きは「境界マージン内の entity を遠い順に間引く」等の
   別設計（精度トレードオフの明示が必要）
4. **拠点障害のフェイルドメイン**: 拠点が落ちても他の拠点が止まらない
   構成（1 拠点=複製グループ）は、所有権の拠点割当と組み合わせて設計

## 5. 検証

- `cargo test -p krapition-cluster wide_area`（広域パラメータでの mesh 形成と
  定数の関係）
- **リンク障害注入テスト**（`crates/krapition-cluster/src/chaos.rs`）:
  `tc netem` は root と名前空間が要るため、フレームポンプにテスト専用の
  gate を入れて同じ条件を再現する（送信側=片方向遅延＋停電、受信側=停電。
  `#[cfg(test)]` のみで本番ビルドには不在）
  - `wide_area_link_stall_does_not_failover`: 片方向 50ms（RTT 100ms）＋
    **1.5s 停電**（LAN dead の 3 倍）でも standby は promote せず、
    リンクは自己回復する
  - `lan_defaults_failover_during_same_stall`: **同じ停電**を LAN 既定
    （HB 100ms / dead 500ms）で受けると誤検出で promote する。
    広域タイミングが必要である根拠をテストで固定
- 実 WAN（物理的に離れた拠点間）での試験は未実施。将来課題
