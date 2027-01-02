# Krapition デモ・提出ランbook（Phase 6）

## 1. ヘッドレスデモ（GPU不要・CI実行可）

2ノード・2チャンク・2000粒子の境界通過デモ。全パイプライン（物理・境界同期・移譲・計測）を実行し、保全則を検証する。

```bash
cargo run --release -p krapition-demo
```

期待結果（目安）:

- `entities: 2000 (started 2000)` — 保全則成立
- `handoffs A->B: 600前後` — 境界通過が発生
- `wall time: <1s`、`throughput: 1千万 entity-steps/s級`
- Prometheus exposition が出力される（メッセージ送受信数＋監査カウンタ
  `tls_*_failures` / `claims_*` / `failover_promotions` /
  `migrations_completed` / `partitions_observed`）

`unrouted: {"no owner": N}` は遠方壁外に漂う粒子（所有者なし・保持）の件数であり、異常ではない。

### MMO クライアント配信デモ（実 TCP・near/mid/far 間引き・GPU不要）

2 ノード TCP メッシュ上の 3 チャンク（A=C1,C2 / B=C3）にクライアント 2 接続が
視点 `[50,50,50]` を送り、`Viewpoint` → `ClientSnapshot` の距離帯間引きを確認する。

```bash
cargo run --release -p krapition-client-demo
```

- C1=0m → near（毎ラウンド 13 回）/ C2=50m → mid（3 ラウンドに 1 回で 4 回:
  round 2,5,8,11）/ C3=150m → far（10 ラウンドに 1 回で 1 回: round 3）
- 各スナップショットは 100 エンティティの全集合。ワイヤ長は 1 バッチ 7,580B
- 最後に帯域別の `client_delivery_{near,mid,far}_{batches,bytes,skipped,entities}_total`
  を Prometheus 形式で出力し、受信回数・tier・ラウンドを assert する
- 詳細設計は `docs/delivery-v0.2.md`

### ヘッドレス自動再配置デモ（実 TCP メッシュ・GPU不要）

viewer の `KRAPITION_RESIZE=1` と同じワークロード（ホットスポットで接触解法の実時間負荷を上げる）を、
実際の 2 ノード TCP メッシュ上で GPU なしで回し、実測負荷 → `RebalanceController` の決定 →
`Topology::apply` での分割・移譲・統合までを一貫して検証する。

```bash
cargo run --release -p krapition-rebalance-demo
```

- 期待結果（目安）: 720 step（約 2 秒）、`splits=2 migrations=4 merges=2`、
  `chunks: C1=4000 C2=4000`、`entities: 8000 (started 8000)`
- イベント例: step150 分割 C1→C1+C3 → step180 移譲 C3 A→B → step330 移譲戻し →
  step360 統合 C3→C1 → step390 分割 C2→C2+C4 → step420 移譲 C2 B→A →
  step570〜600 移譲 C2 A→B → step630 統合 C4→C2
- `KRAPITION_DIAG=1` で毎判定の平滑化負荷と不均衡度を表示、`KRAPITION_STEPS=n` で step 数変更
- 最後に Prometheus 指標（`rebalance_splits_total` / `rebalance_migrations_total` /
  `rebalance_merges_total` / `chunks` / `entities_total`）を出力し、
  粒子数保全と 3 種のアクション発生を assert する

## 2. ビューア（GPU・画面が必要）

```bash
cargo run --release -p krapition-viewer
```

- 2万粒子の描画＋eguiオーバーレイ（entities / fps / sim time / step ms / contacts / 表示モード）
- 表示モード: Speed（速度ヒート）/ Uniform / Depth
- 操作: ウィンドウを閉じると終了

### サンドボックスモード（ゲームデモ）

```bash
KRAPITION_SANDBOX=1 cargo run --release -p krapition-viewer
```

- **Space 長押し**: カーソル上空から砂を連続注入
- **E 長押し**: 消しゴム（カーソル周囲の粒子を消す）
- **右クリック**: 押し出し
- **矢印キー**: パン、**マウスホイール**: ズーム
- **P**: ポーズ、**R**: リセット
- `KRAPITION_ROOM=1` で部屋シーン（家具・小物）

### 環境変数（デモ撮影・自動化）

| 変数 | 効果 |
|---|---|
| `KRAPITION_ENTITIES=n` | 粒子数の上書き |
| `KRAPITION_ENTITY_SCALE=x` | 粒子の描画スケール |
| `KRAPITION_FOLLOW=1` | 雲の重心にカメラ追従 |
| `KRAPITION_ORBIT=1` | 追従カメラを周回（動画用） |
| `KRAPITION_CYCLE_SEC=n` | 表示モードを自動切替する周期[秒]（0で無効） |
| `KRAPITION_GLOW=1` | 加算ブレンド（発光） |
| `KRAPITION_NODES=2` | ローカル2ノードクラスタを起動（A=橙/B=青で色分け） |
| `KRAPITION_CAPTURE=<dir>` | 画面なしのオフスクリーン撮影（`capture.bgra` 出力） |
| `KRAPITION_CAPTURE_FRAMES=n` | 撮影フレーム数 |
| `KRAPITION_CAPTURE_SIZE=WxH` | 撮影解像度 |
| `KRAPITION_SANDBOX_AUTOTEST=1` | サンドボックスの操作を自動再生（回帰用） |
| `KRAPITION_BALANCE=1` | 負荷均衡デモ（3チャンク/2ノード・撮影専用） |
| `KRAPITION_RESIZE=1` | 動的リサイズデモ（分割・統合・2チャンク/2ノード・撮影専用） |
| `KRAPITION_MMO=1` | MMO クライアント配信デモ（near/mid/far 間引き・実クライアント接続・撮影専用） |
| `KRAPITION_MMO_WORLD=1` | MMO ワールドのモデル表示デモ（村・塔・木・水晶・人物・地形・撮影専用。`KRAPITION_CAPTURE` なしならウィンドウで操作可） |
| `KRAPITION_MMO_TOUR=1` | `KRAPITION_MMO_WORLD=1` / `KRAPITION_MMO_REAL=1` の撮影で自動カメラツアー（24秒）を使う |
| `KRAPITION_MMO_REAL=1` | MMO リアルワールド（高さフィールド地形・空・霧・詳細モデル・ウィンドウ操作可） |
| `KRAPITION_WEB_EXPORT=<dir>` | ブラウザ版用に `meshes.bin` / `world.json` を書き出して終了（GPU不要） |

### 負荷均衡デモ（担当変更の実演）

1 ノードが複数チャンクを担当した状態から、**実測負荷**の不均衡を検出して
`Node::migrate_chunk_to` で担当を移すデモ（3 チャンク / 2 ノード、撮影専用）。

```bash
KRAPITION_BALANCE=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=540 \
  KRAPITION_CAPTURE_SIZE=2560x1440 cargo run --release -p krapition-viewer
```

- チャンクは x 方向の帯（C1[0,60] / C2[60,120] / C3[120,180]）。初期所有は A=C1+C2、B=C3
- ホットスポットは 1.5〜5.5s が C2、8.5〜14.5s が C3。粒子を寄せることでそのチャンクの
  接触解法が増え、`step_chunk_until` / `with_world_mut` / `sync_round` の実時間（=`Node::take_chunk_loads`）が上がる
- `krapition_cluster::rebalance::decide` が全ノードの全候補（任意のチャンクを任意の別ノードへ）を評価し、移譲後の不均衡度
  （最熱÷最冷）が **5% 以上改善する場合だけ**移譲する。均一な負荷では改善しないため
  ピングポングしない
- 移譲後はアプリ側が topology から隣接（owner）を張り直す
- HUD: チャンクごとの実測負荷バー / 不均衡度と移譲閾値 / 状態 / 直近の移譲
- 移譲閾値は 2.4。3 チャンクを 2 ノードに割ると 2v1 になり、均一な負荷でも比が約 2.0
  になるため、閾値は 2.0 を上回らせている（ホット時は最熱チャンクが基準の 1.5 倍超になる）

### 動的リサイズデモ（チャンクの分割・統合）

v0.2 設計 §4「Chunk のサイズは動的。負荷に応じて分割・統合・移譲する。
分割・統合にはヒステリシスとクールダウンを設ける」の実演（撮影専用）。

```bash
KRAPITION_RESIZE=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=720 \
  KRAPITION_CAPTURE_SIZE=2560x1440 cargo run --release -p krapition-viewer
```

- 2 チャンク / 2 ノード（A=C1[0,90]、B=C2[90,180]）から開始
- ホットスポットが C1 の左寄りを加熱 → 1 エンティティあたり負荷が他の 1.6 倍を超えると
  `Node::split_chunk` で中央分割（C1[0,45] + C3[45,90]、両方 A）
- 次の判定で `rebalance::decide` が軽い半分 C3 を B へ移譲（A=C1 のみ、B=C3+C2）
- 冷却して兄弟チャンクの 1 エンティティあたり負荷が他の 1.25 倍以下になると
  `Node::merge_chunks` で統合（別ノードなら先に移譲で寄せてから統合）。元の 2 チャンクに復帰
- 同じ流れを C2 側でもう一度実施。分割・統合は 4 秒のクールダウンとエンティティ数/幅の
  下限（細分化の歯止め）で抑制する
- 判断は `krapition_cluster::rebalance::RebalanceController` が行う（EMA 平滑化・
  クールダウン・兄弟チャンクの記憶・次チャンク ID を管理し、`Merge` → `Split` →
  `Migrate` の優先順で 1 アクションを返す。実行後の記録は `applied`）。実行は
  `krapition_cluster::topology::Topology::apply` が行い、移譲時の境界引き継ぎ・
  分割/統合/移譲後の隣接リスト張り直し（面接触の自動判定）までまとめて面倒を見る。
  実ノード 2 台（TCP メッシュ）上での分割→移譲→統合は `krapition-cluster` の
  統合テストで検証する
- 負荷は指数移動平均でならしてから判定する（単一区間のノイズ対策）。処理順は tick ごとに
  回して、先頭チャンクだけが余計に時間を払う偏りを消す
- HUD: チャンクごとの幅・実測負荷バー・不均衡度・状態・直近の操作・累計（分割/統合/移譲）

### MMO クライアント配信デモ（視点フィードバックと near/mid/far 間引きの映像）

2 ノード TCP メッシュ上の 3 チャンク（A=C1,C2 / B=C3）に実 TCP クライアントが
視点 `[45,30,30]` を送り、受信した `ClientSnapshot` だけで描画する（撮影専用）。
クライアントの視点から C1=0m（near・毎回）/ C2=45m（mid・1/3）/
C3=135m（far・1/10）となるため、緑=near は滑らか、黄=mid と赤=far の点は
間引かれて粗く動く。HUD にチャンクごとの距離・更新ラウンド・受信回数と、
帯域ごとの送信数・間引き数・累積バイトを表示する。

```bash
KRAPITION_MMO=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=480 \
  KRAPITION_CAPTURE_SIZE=2560x1440 cargo run --release -p krapition-viewer
```

- 16 秒（30fps・480 フレーム）で near 約 247 バッチ・mid 約 82・far 約 25
- 描画はサーバ側ワールドではなくクライアントが受信した最新スナップショットを使う
  （更新されない間のフレームは前回の位置のまま＝間引きの見た目）
- エンコードは resize デモと同じ（1440p 撮影 → lanczos で 720p、bt709・tv）

### MMO ワールドモデル表示デモ（`KRAPITION_MMO_WORLD=1`）

MMO 配信の世界を点ではなく低ポリモデルで描くシーン。3 チャンク構成
（C1=村・C2=森/池・C3=遺跡/山、2 ノード）で、視点 `[15,12,30]` から
C1=0m near / C2=45m mid / C3=105m far。人物はサーバで歩行し、クライアントが
受信した `ClientSnapshot` の ID・位置からモデルを組み立てるため、far の
人物は 10 フレームごとにワープして見える。モデル種別はエンティティ ID の
下位 8bit（家/塔/尖塔/木/松/水晶/岩/人物/街灯/茂み）、地形（地面・道・池・
雪山）はクライアント側で描画する。カメラは ±0.07rad でゆっくり揺れる。

```bash
KRAPITION_MMO_WORLD=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=480 \
  KRAPITION_CAPTURE_SIZE=2560x1440 cargo run --release -p krapition-viewer
```

- 16 秒（30fps）で near 約 247 / mid 約 82 / far 約 25 バッチ
- HUD にチャンク別の距離・tier・最終更新・受信回数と帯域別の送信数・
  間引き数・KB を表示、地面手前に C1/C2/C3 の tier ラベル

#### ウィンドウで操作する（撮影なし）

`KRAPITION_CAPTURE` を付けずに `KRAPITION_MMO_WORLD=1` で起動すると、
同じ 2 ノード TCP メッシュ + 実 TCP クライアントで世界が動き、カメラを
操作して探索できる。

```bash
KRAPITION_MMO_WORLD=1 cargo run --release -p krapition-viewer
```

- 左ドラッグ: 注視点の周りを回転（yaw/pitch）
- ホイール: ズーム（距離 15〜450m）
- W/A/S/D: 注視点を前後左右へ移動、Q/E: 下/上へ移動
- シミュレーションは表示 1 フレームにつき 1 ステップだけ進む（処理落ちで溜めない）
- 描画は撮影と同じくクライアントが受信した最新 `ClientSnapshot` から組み立てる
  （HUD に注視点・距離・カメラ高さを表示）

#### 自動カメラツアー（`KRAPITION_MMO_TOUR=1`、24 秒）

ウィンドウ操作のカメラ移動を自動化した撮影用ツアー。4 秒区間の
キーフレーム（注視点・yaw・pitch・距離）を Catmull-Rom 補間する。
全景 → 村 → 村周回 → 森/池/クリスタル → 遺跡/山 → 俯瞰の順。

```bash
KRAPITION_MMO_WORLD=1 KRAPITION_MMO_TOUR=1 \
  KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=720 \
  KRAPITION_CAPTURE_SIZE=2560x1440 cargo run --release -p krapition-viewer
```

### MMO リアルワールド（`KRAPITION_MMO_REAL=1`）

地形・空・光・霧・詳細モデルで MMO の世界をリアルに描くシーン。
3 チャンク / 2 ノード（A=C1 村 + C2 森/湖、B=C3 遺跡/山）で、クライアントは
`KRAPITION_MMO_WORLD=1` と同じ実 TCP 配信経路・プロトコル v6 を使う。
描画はクライアントが受信した `ClientSnapshot` の ID・位置・速度から生成する。

- レンダラ: `MeshVertex.color`（RGB + 発光フラグ A）と `MeshSet::from_meshes` を追加。
  `set_realistic(true)` で頂点色・暖色の太陽光 + 青い空の環境光・距離フォグ
  （既定 start 70m / end 470m / strength 0.78、`KRAPITION_FOG_START/END/STRENGTH`
  で上書き可）を有効にする。既定 false は従来シーンと同じ見た目
- 地形: 高さフィールド（-120..300 × -160..200、3m グリッド）を滑らかな法線と
  頂点色で描画。草原・道・村の広場・湖の浜/湖底・斜面の岩・雪・植生の接地影/AO
- 空: グラデーションドーム + 太陽ディスク、雲のノイズ球クラスタ（ゆっくり流れる）
- 湖: 波付きメッシュの水面（深い青→浅い青緑）、岸の砂と葦
- モデル: 切妻屋根・木組み・発光窓・煙突付きの家 3 種、石塔、古代の尖塔、
  遺跡の柱と崩れた壁、井戸、市場の店、桟橋、広葉樹 2 種・松 2 種、岩 3 種、
  水晶 3 色、街灯、茂み、草、柵、人物 6 色（歩行キャラは進行方向を向く）
- チャンク外の手前の草原・山裾・左右の丘にクライアント専用の植生を配置
- 24 秒ツアー（4 秒区間の Catmull-Rom 補間）: 俯瞰 → 村 → 村周回 → 森/湖 → 遺跡/山 → 俯瞰

```bash
# 撮影（ツアー）
KRAPITION_MMO_REAL=1 KRAPITION_MMO_TOUR=1 \
  KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=720 \
  KRAPITION_CAPTURE_SIZE=2560x1440 cargo run --release -p krapition-viewer

# ウィンドウで操作（撮影なし）
KRAPITION_MMO_REAL=1 cargo run --release -p krapition-viewer
# 左ドラッグ: 回転 / ホイール: ズーム / W/A/S/D: 移動 / Q/E: 上下
```

- HUD にチャンク別の距離・tier・最終更新・受信回数・エンティティ数、
  帯域別の送信数・間引き数・KB、カメラ注視点・距離・高さを表示

### MMO リアルワールド ブラウザ版（WebGL2、`web/`）

Rust 版 `KRAPITION_MMO_REAL=1` と同じ世界をブラウザで操作できる。
`web/` は静的なファイルだけで動く（外部 CDN・追加ビルド不要）。

```bash
python3 -m http.server 8080 --directory web
# ブラウザで http://localhost:8080/ を開く
```

- 操作: 既定は **1人称** で地形の上を歩く（W A S D 移動 12m/s / 左ドラッグで見回す /
  ホイールで画角 / V キーまたは「👁 3人称」ボタンで 3人称オービットと切替）。
  3人称では左ドラッグ回転 / ホイールズーム / W A S D 移動 / Q E 上下
- 右下ボタン: 「👁 1人称/3人称」切替、「▶ 自動ツアー」（24 秒、
  `KRAPITION_MMO_TOUR=1` と同じ経路、3人称）、「↺ 視点リセット」。
  ツアー中に操作すると停止
- URL: `?tour=1`（自動ツアー開始）、`&t=8`（開始時刻）、`?hud=0`（UI 非表示）
- 物理: 実クラスタでは人物同士・人物と静的物体（家・塔・木・岩・水晶など）が
  衝突し、反発・押し出しされる。静的物体の当たり判定は描画メッシュの XZ
  バウンディングから作る OBB/円（木は幹の円）で見た目と一致し、静的物体は動かない。
  NPC と 1人称プレイヤーもキャラクターメッシュ外形の OBB（hx0.955 × hz0.375）で
  衝突し、プレイヤーは壁に沿って滑る。NPC はサーバ側でプレイヤーとも衝突する。
  硬さ・柔らかさ・柔軟性・摩擦は物体種別ごとのマテリアル
  （`world.json` の `materials`、サーバは `KRAPITION_MATERIALS` で上書き可）で設定できる。
  他の接続プレイヤーはキャラクターモデルとして表示され、位置は補間される。
  人物は 15Hz 配信をサーバ時刻基準で補間して滑らかに描画する
- **ユーザーとして参加**: 既定で実クラスタ（WebSocket ブリッジ）に接続し、
  ブラウザは実クライアントとして動く。視点（1人称では自分の目の位置、3人称では注視点）をサーバへ送り、
  その視点でサーバが near/mid/far を判定して間引った `ClientSnapshot` だけを
  描画する。接続できれば HUD に「実クラスタ接続済み — ユーザー N人が参加中」、
  失敗時はローカルシミュレーションにフォールバック。`?server=0` で無効化、
  `?ws=<url>` でブリッジ URL を上書き
  - ブリッジの起動: `KRAPITION_WEB_BRIDGE=8090 cargo run --release -p krapition-viewer`
    （プロセス内に 2 ノードクラスタを建てて動かし、`ws://localhost:8090/ws` で待受。
    `/healthz` はプローブ用。本番は `wss://krapition-ws.kigawa.net/ws`、
    k8s の `krapition-bridge` Deployment。イメージは `Dockerfile.bridge`）
- メッシュ・配置は Rust 版 `mmo_real.rs` から書き出す:
  `KRAPITION_WEB_EXPORT="$PWD/web" cargo run --release -p krapition-viewer`
  → `web/meshes.bin`（頂点 pos3+normal3+color4）と `web/world.json`
- `web/main.js` は WebGL2 インスタンス描画で、頂点色（発光フラグ）・暖色太陽光＋
  青空環境光・距離フォグ・sRGB 出力を Rust 版と揃える
- クライアント配信もブラウザ内で再現: 3 チャンク（A=C1+C2 / B=C3）、
  視点 `[15,12,30]`、near 毎回 / mid 1/3 / far 1/10。受信した最新スナップショット
  だけを描画し、歩く人物はローカル移動＋バウンド。HUD に受信回数・エンティティ数・
  帯域別の送信/間引き/KB を表示
- 注意: ブラウザから raw TCP のクラスタへは接続できないため TCP 通信は行わない。
  実配信はネイティブ版 `KRAPITION_MMO_REAL=1` を使う。詳細は `web/README.md`

## 3. テスト・計測

```bash
cargo test --workspace --exclude krapition-viewer   # 全テスト（GPU不要）
cargo test -p krapition-cluster                     # TLS/CRL/監査ログ含むクラスタテスト
cargo clippy --all-targets                          # 警告ゼロを維持
cargo run --release -p krapition-physics --example perf  # ブロードフェーズ比較
```

クラスタのセキュリティ機能は `PHASE-TLS.md` / `PHASE-CRL.md` /
`PHASE-AUDITLOG.md` に記録（相互 TLS・CRL 失効検証・改ざん検知付き監査ログ）。
ノード間プロトコルは v6（gossip 所有マップ + World 全フィールド常時Serialize + Ping/Pong の RTT 探測 + MMO クライアント配信の Viewpoint/ClientSnapshot + 拠点 ID の gossip、`PROTOCOL_VERSION = 6`）。


## 4. 動画撮影の段取り（GPU機）

1. ビューアを起動し、ウィンドウを録画開始
2. egui パネルで fps / contacts / step ms が動いていることを見せる
3. 表示モードを Speed → Uniform → Depth に切替えて見せる
4. 別端末で `krapition-demo` を実行し、handoff ログと Prometheus 出力を見せる
5. 構成図（`docs/chunk-flow.html` の図A〜D）をスライドに使う

## 5. 提出前チェックリスト

- [ ] `cargo test --workspace --exclude krapition-viewer` が全緑
- [ ] `cargo clippy --all-targets` が警告ゼロ
- [ ] `cargo run --release -p krapition-demo` で保全則 OK
- [ ] `cargo test -p krapition-cluster` で TLS/CRL/監査ログのテスト OK
      （mesh・複製・不正 CA 隔離・失効 leaf 拒否・チェーン検証）
- [ ] 動画・スライドに数値（entity-steps/s、handoff数、テスト数）を反映

## 6. 統合状態

- Phase 0-6: `180f7c8`、TLS: `bc69cde`、v0.3 残課題（§15 全項目）:
  定期スナップショット・時刻量子化・速度閾値・分断検出既定値・
  間引き方針・URI 解決・セキュリティ章・旧 docs 整理
- 監査ログ（`AuditLog`）・保持期間（`RetentionPolicy`）・CRL 失効検証・
  gossip 所有マップ（v2）/ World の postcard 非互換 skip 修正（v3）/ Ping-Pong による RTT 適応 dead timeout（v4）
- `origin/main` へ push 済み。以降の作業は main から分岐する
