# PHASE-HBADAPT 作業記録 — RTT に応じた HB 間隔の自動適応（§4-1 残り）

ブランチ: `wt/hb-adapt`（main `fb70111` から分岐）

## 背景

`docs/wide-area.md` §4-1 の残り。RTT 測定（protocol v4）と dead timeout の
`max(設定値, 4×RTT)` 適応は実装済みだったが、**heartbeat 間隔は設定値固定**
だった。広域リンクでは RTT が数十〜数百 ms あるのに、短い設定間隔
（LAN 既定 100ms、テスト 20ms）のままだと RTT の何倍もの頻度で
heartbeat を送り続け、帯域と処理を無駄にする。逆に単に間隔を伸ばすと
dead timeout との関係が崩れうる。

## 方針

**peer ごとに `hb_interval(peer) = max(設定間隔, RTT / 2)` とする**
（`HB_RTT_DIV = 2`）。設定間隔（site グルーピング時は `local_hb` /
`remote_hb`、未グルーピングは `hb_interval`）は**下限**で、RTT が小さい
速いリンクでは従来どおり。遅いリンクでだけ間隔を広げる。

- **なぜ RTT/2 を下限にするか**: dead timeout のフロアは `4×RTT`。
  HB 間隔を `RTT/2` にすると死判定までに 8 間隔ぶんの余裕がある。
  `RTT` を下限にすると 4 間隔ぶんで、遅延スパイクや復旧直後の
  「次 HB 待ち + 片道遅延」が timeout を超えて誤検出しうる
- **プロトコル変更なし**: RTT は自ノードの Ping/Pong 測定値（EWMA）を
  そのまま使う。ワイヤ形式は不変（v6 のまま）
- **per-peer 判定**: heartbeat ループは拠点内間隔で tick し、peer ごとの
  前回送信時刻から `hb_interval_for(peer)` が経過したときだけ送る。
  拠点間の疎な cadence（§4-2）も同じ per-peer 判定に統合される

## 変更

- `membership.rs`:
  - `pub const HB_RTT_DIV: u32 = 2;`
  - `Membership::hb_interval_for(id, local_hb, remote_hb) -> Duration`:
    設定間隔（local/remote 選択）と `RTT / HB_RTT_DIV` の大きい方。
    RTT サンプルは prune で消えるので再接続は設定間隔から再開
- `node.rs`:
  - `Node::hb_interval_for(peer)`（公開。`dead_timeout_for` と対）
  - `Node::hb_last_sent: Mutex<HashMap<NodeId, Instant>>`（接続中 peer の
    前回送信時刻。切断時に掃除）
  - heartbeat ループ: `remote_every` tick ゲートを廃止し、毎 tick
    `heartbeat_round()` を呼ぶ。`heartbeat_round` は **due な peer 集合**を
    計算し、その集合だけに Heartbeat フレームを送る（ペイロード生成は
    送信があるときのみ）。再接続直後は前回送信なし = 即時送信
  - re-dial 処理・prune/failover は従来どおり毎 tick

## 判断

- **既存の `remote_every`（整数 tick 倍数）をやめた**: per-peer の RTT
  適応と二重のゲートを持つより、前回送信時刻ベースの due 判定 1 本に
  統一する方が単純で、`remote_hb / local_hb` が割り切れない設定でも
  正確な間隔になる
- **probe 間隔（`hb_interval * 10`）は設定基準のまま**: probe は毎 HB より
  1 桁少なく、RTT 測定自体を適応で鈍らせないため
- **down 側の適応は既存 EWMA に任せる**: α=1/4 上下対称なので、リンクが
  速くなれば推定 RTT が下がり HB 間隔も設定値へ戻る（新しい状態なし）

## 検証

- `hb_interval_adapts_to_rtt`（membership unit）: RTT 未測定は local/remote
  設定間隔のまま、速い RTT は間隔を縮めない、300ms RTT の持続で
  local/remote とも ~150ms（RTT/2）に上がる、10ms へ回復すると設定間隔へ戻る
- `hb_interval_slows_on_high_rtt_links`（node・実 2ノード＋片道 100ms 遅延）:
  RTT ≈200ms で `hb_interval_for == RTT/2`、1 秒間の受信 Heartbeat が
  未適応 ~50 回から ~8-10 回に減少、両ノード生存のまま
- `cargo test -p krapition-cluster`: 105 件を 3 回連続全緑
- workspace 全体と clippy はこの後確認
