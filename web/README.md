# Krapition MMO リアルワールド — ブラウザ版（WebGL2）

Rust 版 viewer の `KRAPITION_MMO_REAL=1` と同じ世界（高さフィールド地形・空・霧・
木組みの家・石塔・遺跡・水晶・人物・周囲の植生）を、ブラウザで操作できる
デモです。追加のビルドや外部 CDN は不要で、静的なファイルだけで動きます。

## 起動

リポジトリのルートで:

```bash
python3 -m http.server 8080 --directory web
```

ブラウザで `http://localhost:8080/` を開きます。
（`file://` では `fetch` が動かないため、必ず HTTP サーバ経由で開きます）

## 操作

既定は **1人称（ファーストパーソン）** で、地形の上を自分の目線で歩いて参加します。

- W / A / S / D: 前後左右へ歩く（12 m/s、地形の高さに追従、湖面は水面高さ）。
  家・塔・屋台・遺跡・木の幹・岩・水晶・柵・立ち止まっている人物、および
  歩く NPC には当たり判定があり、壁に沿って滑りながら通れません
  （箱は描画メッシュの外形どおりの OBB、木は幹の円）
- 左ドラッグ: 見回す（yaw / pitch、見上げ・見下ろしは ±約 72°）
- ホイール: 画角（ズーム）
- V キー / 右下の「👁 3人称」ボタン: 3人称オービット ⇔ 1人称の切替
- 右下の「▶ 自動ツアー」: 24 秒の自動カメラツアー（3人称、Rust 版 `KRAPITION_MMO_TOUR=1` と同じ経路）
- 右下の「↺ 視点リセット」: 初期視点（1人称の初期位置）に戻す
- ツアー中にドラッグ・ホイール・移動キーを操作するとツアーは停止します

3人称オービットでは従来どおり:

- 左ドラッグ: カメラ回転（注視点の周りを orbit）
- ホイール: ズーム（距離 15〜450m）
- W / A / S / D: 注視点を前後左右へ移動、Q / E: 下 / 上へ移動

URL パラメータ:

- `?tour=1`: 読み込み直後に自動ツアーを開始
- `?t=8`: `?tour=1` のときの開始時刻（秒、0〜24）
- `?hud=0`: HUD・ラベル・操作ボタンを隠して描画だけにする

例: `http://localhost:8080/?tour=1&t=8`

## 仕組み

- `KRAPITION_MMO_REAL=1` の Rust 版 viewer に `KRAPITION_WEB_EXPORT=<dir>` を渡すと、
  `mmo_real.rs` が生成した全メッシュ・配置・周囲の植生・雲・ツアー経路を
  `meshes.bin` と `world.json` に書き出します（Rust のコードが唯一の生成元）。
- `main.js` は WebGL2 のインスタンス描画で、Rust 版 `MESH_SHADER` と同じ
  頂点色（発光フラグ alpha 付き）・暖色の太陽光＋青空環境光・距離フォグ・
  sRGB 出力を再現します。
- クライアント配信もブラウザ内で再現しています:
  - 3 チャンク（A=C1村+C2森/湖、B=C3遺跡/山）と視点 `[15,12,30]`（C1=0m near / C2=45m mid / C3=105m far）
  - near は毎ラウンド、mid は 3 ラウンドに 1 回、far は 10 ラウンドに 1 回
    スナップショットを更新し、描画は常に「受信した最新スナップショット」から行う
  - 歩く人物はブラウザ内のローカルシミュレーションで移動し、遠いチャンクの
    人物ほど更新が粗くなる（間引きの見た目）
  - 実クラスタでは人物同士・人物と建物/木/岩/水晶などの物体が衝突し、
    反発・押し出しされる（建物など静的物体は動かない）。静的物体の当たり判定は
    描画メッシュの XZ バウンディングから生成した OBB/円で見た目と一致し、
    `world.json` の `collidersByChunk` を NPC 物理とブラウザのプレイヤー移動・
    ローカル再現で共有する
  - NPC とプレイヤーの当たり判定もキャラクターメッシュの外形どおりの OBB
    （hx 0.955 / hz 0.375 × スケール、向きは移動方向）。NPC はサーバ側で
    プレイヤーを障害物として跳ね返り、ブラウザ側でもプレイヤーが NPC・他プレイヤー・
    静的物体と押し出しで衝突する
  - 他の接続プレイヤーはキャラクターモデルとして表示され（ID ごとに服装が変わる）、
    位置・向きはサーバ時刻基準で補間される
  - マテリアル（`world.json` の `materials`）: `hardness`（硬さ・反発）、
    `softness`（柔らかさ・能量吸収）、`flexibility`（柔軟性・滑り/たわみ）、
    `friction`（摩擦）を物体種別ごとに設定できる。サーバは環境変数
    `KRAPITION_MATERIALS=<json>` で上書き可能（例:
    `{"house":{"hardness":0.8,"softness":0.05}}`）。`KRAPITION_WEB_EXPORT` で
    同じマテリアルが `world.json` に書き出される
  - HUD にラウンド・受信回数・エンティティ数・帯域ごとの送信/間引き/KB を表示
- **注意**: ブラウザから raw TCP の 2 ノードメッシュへ接続できないため、実際の
  TCP 通信は行っていません。実クラスタ配信はネイティブ版
  （`KRAPITION_MMO_REAL=1 cargo run --release -p krapition-viewer`）で確認できます。
  ブラウザ版は同じメッシュ・配置・間引きスケジュール・見た目で動きを再現した
  フロントエンドです。

## ファイル

- `index.html` / `style.css` / `main.js`: ブラウザ版 UI・WebGL2 レンダラ・ローカル配信シミュレーション
- `meshes.bin`: 全メッシュの頂点（1 頂点 = pos3 + normal3 + color4 の f32 × 10）
- `world.json`: メッシュ頂点数・チャンク定義・静的エンティティ・歩く人物・周囲の植生・雲・ツアー経路・フォグ設定

## ユーザーとして参加する（実クラスタ接続）

ページを開くと、既定で実クラスタ（WebSocket ブリッジ）への参加を試みます。

- 参加できると HUD の1行目が「**実クラスタ接続済み — ユーザー N人が参加中**」になり、
  ブラウザは実クライアントとして動きます: カメラ注視点（=あなたの視点）をサーバへ
  送り、サーバが near/mid/far を判定して間引いた `ClientSnapshot` だけを受け取って
  描画します。1人称で WASD 歩行すると自分の位置（目の位置）がサーバへ送られ、
  歩いた場所に応じてサーバ側の判定が変わり配信レートが変わります。
  視点マーカーは 3人称のときだけ表示し、1人称では画面中央の十字（クロスヘア）で
  自分の位置を示します。
- 未接続・接続失敗時は、ブラウザ内のローカルシミュレーションにフォールバックします
  （同じ世界・同じ間引きルールの再現。実配信ではありません）。

URL パラメータ:

- `?server=0`: 実クラスタ接続を無効化（ローカルのみ）
- `?ws=<url>`: ブリッジ URL を上書き（既定は
  `wss://krapition-ws.kigawa.net/ws`、localhost では `ws://localhost:8090/ws`）

### ブリッジをローカルで起動する

ブリッジはプロセス内に 2 ノードの MMO リアルワールドクラスタを建てて動かし、
WebSocket で接続したブラウザを実クライアントとして参加させます（GPU 不要）:

```bash
KRAPITION_WEB_BRIDGE=8090 cargo run --release -p krapition-viewer
# ws://localhost:8090/ws で待受、GET /healthz は 200 を返す
```

ブラウザで `http://localhost:8080/` を開くと自動で `ws://localhost:8090/ws` に参加します。

### 本番（k8s）でのブリッジ

k8s では同じイメージが `krapition-bridge` Deployment として動き、
`wss://krapition-ws.kigawa.net/ws` で公開されます（TLS は Ingress が終端）。

## k8s デプロイ用のコンテナイメージ

`web/Dockerfile` は `nginx:alpine` に静的ファイルを焼き込むだけのイメージです:

```bash
docker build -t harbor.kigawa.net/private/krapition-web:main-<sha> -f web/Dockerfile web
docker push harbor.kigawa.net/private/krapition-web:main-<sha>
```

このイメージは kigawa-net-k8s の `krapition/main/` で
`https://krapition.kigawa.net/` としてデプロイする。

## アセットの再生成

`mmo_real.rs` の世界やモデルを変更したら、Rust 版で書き出し直します:

```bash
KRAPITION_WEB_EXPORT="$PWD/web" cargo run --release -p krapition-viewer
```

これで `web/meshes.bin` と `web/world.json` が更新されます。
