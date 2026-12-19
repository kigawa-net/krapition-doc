# PHASE-RTT 作業記録 — RTT 測定と dead timeout の自動適応

ブランチ: `wt/rtt`（main `66b662b` から分岐）

## 背景

`docs/wide-area.md` §4-1 の将来課題第 1 弾。広域リンクでは RTT が
10〜100ms と変動するため、dead timeout を固定値で決めると
「遅いリンクでは誤検出」「速いリンクでは detection が遅い」の
両方を起こす。RTT を実測して dead timeout を動的にする。

## 変更

### プロトコル v4（`krapition-protocol`）

- `Ping { nonce }` / `Pong { nonce }` を追加（`MsgType::Ping = 12`、
  `Pong = 13`、`COUNT = 14`、デモのラベル表も追従）
- **nonce をそのまま echo し、送信側が往復を自 clocks で計る**。
  両ノードの時計同期は不要（片方向遅延の計測には要るが、往復なら要らない）
- `PROTOCOL_VERSION` 3 → **4**。v3 ノードは未知のメッセージ型で
  デコードに失敗し接続を切るため、バージョンゲートが混在クラスタの
  「半分だけ動く」状態を防ぐ

### メンバシップ（`membership.rs`）

- `note_rtt(peer, sample)`: **上下対称の EWMA（α=1/4）**
  - 実装時のバグ: 片方向 `saturating_sub` で書くと減衰側が 0 になり、
    推定値が**過去の最悪値に固定**された（テストで発見・修正）
- `timeout_for(peer) = max(dead_timeout, RTT_DEAD_MULT × RTT)`、
  `RTT_DEAD_MULT = 4`
  - **設定値は下限、RTT×4 が上限ではない**——速リンクでは設定値のまま
    （RTT が小さく detection を遅らせない）、遅いリンクでのみマージンを確保
  - `is_alive` と `prune` の双方に効く。failover トリガは `prune` なので、
    ここを変えなければ意味がない
- RTT サンプルは `prune` と同時に削除: 再ダイアルは再計測する。
  古いリンクの滞空サンプルが新しいリンクを誤って保護するのを防ぐ

### ノード（`node.rs`）

- 接続先ごとに 10 HB 間隔おきに Ping（test 200ms / 広域 5s）。
  心拍より目立たないコスト。応答のない probe は次のラウンドで
  1 世代ぶんだけ残し、マップが無限増殖しない
- `Node::rtt_of(peer)` / `Node::dead_timeout_for(peer)` を公開

### リンク障害注入の修正（`chaos.rs`）

- 既存の送信側 gate は **1 フレームごとの sleep** で、リンクを
  `1/delay` 枚/秒に直列化していた（200ms 遅延＋20ms 心拍なら
  実質 5 枚/秒のリンクになり、検証しようとしている timing 自体を壊す）
- **ディレイライン**（`DelayLine`:着信時刻＋遅延で due、FIFO 出力）に
  改修。定常遅延を再現しつつ帯域は殺さない
- stall 中は due 時刻より stall 優先（障害中に 1 フレームも出さない）

## 判断

- **4 往復**をマージンに: これ以下だと往復 1 回の遅延スパイクで
  誤検出しうる。片方向 RTT 100ms なら 400ms、広域既定（dead 5s）では
  そもそも設定値が勝つので影響しない——**既存の広域既定値は不変**
- **HB 間隔の自動適応は今回していない**（dead timeout のみ）。
  HB 間隔を変えると帯域と検出遅延の両方に直撃するため、別判断として残す

## 検証

- `rtt_probe_raises_dead_timeout`: 片方向 100ms → RTT ≈200ms が測定され、
  dead timeout が設定 200ms → 4×RTT ≈800ms に上がる
- `rtt_floor_tolerates_outage_within_four_round_trips`: **500ms の停電**
  （設定値 200ms 超・4×RTT 未満）で standby は promote しない
  → RTT フロアが誤検出を防ぐことを実証
- membership ユニット 4 件: EWMA の上下対称性、フロアが prune を遅らせるが
  止めないこと、サンプルが peer と同時に消えること
- workspace 全 19 スイート成功・失敗 0（cluster 69 件）、clippy 警告 0
