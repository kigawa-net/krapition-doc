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

1. ~~**RTT 測定と HB 間隔の自動適応**~~ → **実装済み**（下記 §4-1:
   dead timeout と HB 間隔の双方が RTT に適応）
2. ~~**拠点グルーピング**~~ → **実装済み**（下記 §4-2）。
   ghost の拠点別頻度は §4-3 で実装
3. ~~**ghost の圧縮・間引き**~~ → **一部実装済み**（下記 §4-3:
   cross-site のラウンド間引き）。**距離順の間引きとペイロード圧縮は未実装**
   ——`docs/delivery-v0.2.md` の tier 方針は「viewer への配信」が目的で、
   クラスタ間 ghost は全件が必要な境界計算に使うため**そのままは
   適用できない**。距離順の間引きは精度トレードオフの設計が必要
4. ~~**拠点障害のフェイルドメイン**~~ → **実装済み**（下記 §4-4:
   standby の拠点分離配置ヘルパと拠点障害フェイルオーバーの検証）

## 4-1. RTT 測定と dead timeout の自動適応（実装済み）

- **プロトコル v4**: `Ping { nonce }` / `Pong { nonce }` を追加。nonce を
  そのまま echo し、**送信側が往復を自 clocks で計る**ため両ノード間の
  時計同期は不要。v3 ノードは未知のメッセージ型で接続を切るため、
  バージョンゲートが混在クラスタの半動作を防ぐ
- **測定**: 接続先ごとに 10 HB 間隔おきに Ping（test 200ms / 広域 5s）。
  心拍より目立たないコスト。 unanswered は次のラウンドで古い分を破棄
- **EWMA（α=1/4・上下対称）**: スパイク 1 回で値が飛び、回復後は下がる。
  片方向だけ更新すると推定値が過去の最悪値に固定される（実装時に踏んだ）
- **dead timeout の適応**: `dead_timeout(peer) = max(設定値, 4×RTT)`
  （`RTT_DEAD_MULT`）。**設定値が上限ではなく下限**——速いリンクでは
  設定値のまま（RTT が小さく detectionを遅らせない）、遅いリンクでのみ
  4往復分のマージンを確保。`Membership::timeout_for` が `is_alive` と
  `prune` の双方に効く
- **HB 間隔の適応**: `hb_interval(peer) = max(設定値, RTT / 2)`
  （`HB_RTT_DIV = 2`、`Membership::hb_interval_for`）。拠点内/拠点間の
  設定間隔（`local_hb` / `remote_hb`）を下限とし、遅いリンクでだけ
  間隔を広げる。RTT の 1/2 を下限にするのは、`4×RTT` の dead timeout が
  8 間隔ぶんをカバーし、遅延スパイクで cadence 自体が timeout を
  追い越さないようにするため。速いリンクでは設定間隔のまま
- **送信ループ**: heartbeat ループは拠点内間隔（`hb_interval`）で tick し、
  **peer ごとに**前回送信時刻からその peer の `hb_interval_for` が経過した
  ときだけ送る（`Node::hb_last_sent`）。site グルーピングの local/remote
  間隔（§4-2）もこの per-peer 判定に統合。切断時に前回送信時刻は消え、
  再接続は即時送信から始まる。プロトコル形式の変更は不要（RTT は自ノードの
  測定値のみを使う）
- RTT サンプルは prune と同時に消える（再ダイアルは再計測。古いリンクの
  滞空サンプルで新しいリンクを誤って保護しない）

## 4-2. 拠点グルーピング（実装済み）

拠点（site）ラベルを付けたノードは、**同じ拠点の peer には LAN の密な
timing、他の拠点の peer には WAN の疎な timing** を使う。全ノードを広域
タイミング一択にすると拠点内の検出が 5s に鈍る（LAN なら 500ms で足りる）
ため、拠点内と拠点間で時間定数を分ける。

- **プロトコル v6**: `PeerHint.site: Option<String>` を追加。自分の hint
  と gossip する全 peer の hint に site を載せる
- **`SiteConfig`**:
  `Node::start_sited(listen, bootstrap, SiteConfig { site, local_hb,
  local_dead, remote_hb, remote_dead })`
  - 例: 東京拠点 = `local_hb 100ms / local_dead 500ms`、
    拠点間 = `remote_hb 500ms / remote_dead 5s`（LAN 既定と広域既定）
  - site 未設定のノード（`start` / `start_wide_area`）は従来どおり単一 timing
- **dead timeout の分岐**: `Membership::timeout_for` が peer の site を
  見て `local_dead` / `remote_dead` を選ぶ。**site 不明（None）は拠点間
  扱い**（誤検出しない安全側）。RTT フロア `4×RTT` は従来どおり上に乗る
- **heartbeat 間隔の分岐**: ループは local 間隔で tick し、拠点間 peer へは
  `remote_hb / local_hb` tick に 1 回だけ送る。拠点内 peer は毎 tick
- **gossip**: site ラベルは `PeerHint` に載って伝播する。直接 heartbeat が
  来ていない peer も gossip で site を学習でき、欠落（None）は後続の gossip
  で補完するが、既存の値は上書きしない（直接観測が正）
- **ghost 頻度**: `SiteConfig.remote_ghost_every` で拠点間 neighbor への
  `GhostBatch` を N ラウンドに 1 回に間引く（§4-3）

## 4-3. ghost の間引き（cross-site ラウンド間引き、実装済み）

**何を削るか**: 拠点間（cross-site）neighbor への `GhostBatch` を
`remote_ghost_every` ラウンドに 1 回にする。**同じ拠点の neighbor は毎ラウンド
のまま**。`remote_ghost_every <= 1`（既定・site 未設定）は従来と同一。

- **実装**: `boundary.rs` の `sync_round_inner`
  - `Node::sync_rounds: Mutex<HashMap<ChunkId, u64>>` がチャンクごとの
    ラウンド番号を数える（`sync_round` 呼び出しごとに +1）
  - `boundary::remote_ghost_due(round, chunk, every)`:
    `round % every == chunk % every`（チャンク ID で位相をずらし、
    全チャンクが同じラウンドに集中しない。`delivery::send_due` と同じ規則）
  - 間引くのは **GhostBatch のみ**。**EntityHandoff は毎ラウンド**
    （正しさは間引かない）
  - 静的境界の抑制（`ghosts_unchanged`）は間引いた後にも従来どおり効く
- **精度トレードオフ（明示）**: 送る ghost 集合は**毎回全件**（部分集合に
  しない）。間引きで古くなるのは「前回送った位置からの経過」だけなので、
  受信側の replace 意味論は崩れず、遠隔 ghost の位置ずれは最大
  `(N-1) × ラウンド間隔` 秒ぶん。速い物体（例: 10m/s、N=3、
  1 ラウンド 50ms なら最大 1m）は衝突判定がその分ずれうる。
  拠点内（cm 精度が要る範囲）は毎ラウンドのため影響なし
- **未実装（意図的）**: 距離順のエンティティ間引き（境界マージン内を
  遠い順に落とす）とペイロード圧縮。前者は衝突精度の設計が要る、
  後者は postcard + 58B/ghost の現状で優先度が低い

## 4-4. 拠点障害のフェイルドメイン（実装済み）

**拠点 = フェイルドメイン**とし、1 チャンクの複製は Active と Standby を
**別拠点**に置く（1 拠点=1 レプリカ）。同じ拠点に両方を置くと、拠点障害で
両方落ちてチャンクが止まる。別拠点なら、拠点障害時は残った拠点の Standby が
`remote_dead` 後に昇格し、他拠点のチャンクは影響を受けずに継続する。

- **配置ヘルパ**: `Node::standby_candidates(owner)` / `Node::choose_standby_host(owner)`
  - site グルーピング有効時: `owner`（Active）の site と**異なる site が
    既知の生存 peer のみ**を返す（同一 site の peer と site 不明の peer は
    除外。site 不明を候補にすると同一障害ドメインに置く事故が防げない）
  - site グルーピングなし、または owner に site ラベルがない場合は従来どおり
    任意の生存 peer（owner 以外）。NodeId 順で決定的
  - 呼び出し側（アプリ）は候補から standby ホストを選び
    `add_standby_chunk` → `flush_chunk_to` で複製を立ち上げる。
    または自動配置（下記）を使う
- **自動再複製（実装済み・既定 OFF）**: `Node::set_auto_standby(true)` で
  有効化すると、 redundancy を失った Active チャンクが自動で Standby を
  再配置する
  - トリガ: 昇格（owner 死亡で Standby が Active 化）、Standby ホストの
    全滅、Byzantine 追放（`on_peers_dead` 経由で同一経路）、
    claim による Active 引き継ぎ（migration take-over など）
  - 配置先: `standby_candidates` の候補から**既存ホスト・追放済みを除いた
    先頭**（site ルールはそのまま適用 → 昇格後も別拠点に置かれる）
  - 複製: 署名つき `SnapshotData` を送り、受信側は役割なしで
    Standby として staging する（既存の migration staging 経路）
  - API: `ensure_standby(chunk)`（候補から 1 つ配置）、
    `replicate_standby_to(chunk, peer)`（明示指定）、
    `standby_hosts_of(chunk)`（ホスト記録）。snapshot 送信時にホストを
    記録し、ホスト死亡時に掃除する
  - 監査: `standby_placed` / `standby_replaced`
  - **未実装（残り）**: 初期チャンクの自動配置（アプリが作成時点で置く
    現行設計のまま）、拠点復旧時の再分散、冗長度 N>1 の複製数指定
- **拠点障害時の挙動**: 拠点内の全ノードが落ちると、他拠点のノードは
  `remote_dead`（+RTT フロア）経過後に死亡を観測する。死者を owner に持つ
  Standby だけが epoch+1 で昇格し、生存拠点がもともと所有している
  チャンクは epoch・進行とも影響を受けない
- **所有権の拠点割当との関係**: 昇格により所有権が受理側の拠点へ移る
  （`on_peers_dead` → `OwnershipClaim` を broadcast）。gossip 所有マップ
  （§4-1 の `owned`）と組み合わせると、クライアントの `resolve_chunk` も
  新所有者（別拠点）へ辿れる。自動再複製（上記）により、昇格した拠点は
  生存している別拠点へ Standby を置き直す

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
- **RTT 適応のテスト**:
  - `rtt_probe_raises_dead_timeout`: 片方向 100ms → RTT ≈200ms が測定され、
    dead timeout が設定値 200ms から 4×RTT ≈800ms に上がる
  - `rtt_floor_tolerates_outage_within_four_round_trips`: 500ms の停電
    （設定値 200ms 超・4×RTT 未満）で promote しない
  - `hb_interval_slows_on_high_rtt_links`: RTT ≈200ms のリンクで
    `hb_interval_for` が RTT/2（≈100ms）になり、1 秒間の受信 Heartbeat が
    未適応の ~50 回から ~8-10 回に減り、peer は生存のまま
  - membership ユニット: EWMA の上下対称性、フロアが prune を遅らせるが
    止めないこと、サンプルが peer と同時に消えること、`hb_interval_for`
    が local/remote の設定間隔を維持しつつ RTT/2 に適応し、回復で
    設定間隔へ戻ること
- **拠点グルーピングのテスト**:
  - `site_grouping_splits_local_and_remote_timeouts`（node）:
    同じ site の peer は local_dead、他 site は remote_dead、site は
    gossip で伝播（B が A 経由で C の site を学ぶ、C も A の site を学ぶ）
  - `site_grouping_splits_local_and_remote_dead_timeouts`（membership）:
    None（site 不明）は remote 扱い、RTT フロアが local より優先、gossip は
    欠落を補完するが上書きしない
  - `cross_site_heartbeats_are_sparser_than_local`: 拠点間 peer への
    heartbeat が拠点内より明確に少ない（800ms で local ~40 / remote ~4）
- **ghost 間引きのテスト**:
  - `remote_ghost_due_staggers_by_chunk`: every=3 で chunk 1 は
    ラウンド 1,4、chunk 2 は 2,5 が送信ラウンド
  - `cross_site_ghosts_are_thinned_but_same_site_are_not`: 拠点間は
    `[1,0,0,1,0,0]`、同拠点は `[1,1,1]`
  - `cross_site_handoff_is_not_thinned`: 送信ラウンドでない回でも
    越境 handoff は即時実行され、受信側にエンティティが届く
- **拠点障害フェイルドメインのテスト**:
  - `standby_candidates_respect_failure_domains`: tokyo の owner の候補に
    同拠点 peer は入らず osaka のみ、osaka の owner の候補は tokyo の
    両ノード、site 未設定クラスタは任意 peer
  - `site_outage_fails_over_to_surviving_site`: tokyo の 2 ノードを
    まとめて落とすと、osaka の standby が昇格（epoch 2）し、osaka 所有の
    別チャンクは epoch 1 のまま継続して step できる。tokyo は生存側から
    消え、osaka の 2 ノードは残る
- **自動再複製のテスト**:
  - `promoted_owner_automatically_replaces_standby`: owner 死亡で昇格した
    新 owner が、残りの生存 peer へ自動で Standby を置き直す
    （`standby_owner` / epoch 2 / ホスト記録）
  - `standby_failure_triggers_replacement`: Standby ホストの死亡でも
    Active は維持され、別 peer へ自動再配置される
  - `auto_standby_respects_site_and_dedups_hosts`: `ensure_standby` の
    2 呼び出しが site ルールに従い別 peer に置かれ、ホスト記録が重複しない
- 実 WAN（物理的に離れた拠点間）での試験は未実施。将来課題
