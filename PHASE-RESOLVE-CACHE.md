# PHASE-RESOLVE-CACHE 設計評価 — 解決キャッシュは見送り

ブランチなし（docs のみ、main 直接）。2026-12-19。

## 対象

uri-routing-v0.2 §5-2「解決面のキャッシュ＋epoch 無効化」。

## 結論: 見送り

コードを書かず、理由を設計書 §5-2 に記録した。

## 理由

1. **便益が小さい**: `Node::resolve_chunk` の内部参照
   （roles / ownership / neighbors / membership）はいずれも Hash lookup
   級。ネットワークを跨ぐ client loop のキャッシュとは話が別で、
   ノード内の再利用で削れるコストはごく小さい。
2. **alive 鮮度と矛盾する**: `Found` の成立要件は owner の direct
   heartbeat による alive 確認であり、その鮮度は heartbeat 毎に変わる。
   キャッシュすると dead owner に `Found` を返し続ける。epoch は
   owner の dead 判定と独立に進まない（failover で初めて進む）ため、
   鍵を `(chunk, epoch)` にしても無効化しきれない。§4「推測しない」
   と正面からぶつかる。
3. **client 側キャッシュも同じ罠**: 利用前に alive 確認が要り、
   結局 resolve と同コスト。保存できるのは addr と epoch だけで、
   addr は epoch とセットで不変なので情報として薄い。

## 再検討条件

resolve の呼び出し頻度が上がり、かつ alive を含まない応答
（addr と epoch のみ）を許す要件が出たとき。その際は
`ghost_baseline` と同型の `(chunk, epoch)` 鍵で、epoch 遷移時に
破棄する形にする。
