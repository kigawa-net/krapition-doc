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

- 左ドラッグ: カメラ回転（注視点の周りを orbit）
- ホイール: ズーム（距離 15〜450m）
- W / A / S / D: 注視点を前後左右へ移動
- Q / E: 下 / 上へ移動
- 右下の「▶ 自動ツアー」: 24 秒の自動カメラツアー（Rust 版 `KRAPITION_MMO_TOUR=1` と同じ経路）
- 右下の「↺ 視点リセット」: 初期視点に戻す
- ツアー中にドラッグ・ホイール・移動キーを操作するとツアーは停止します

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
