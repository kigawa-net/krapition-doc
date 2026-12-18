# PHASE-GOSHIPOWN 作業記録 — gossip への所有マップ搭載 (uri §5-1)

ブランチ: `wt/gossip-ownership`（main `5650257` から分岐）

## 背景

uri-routing-v0.2 §5-1 は「現行で足りないのは隣接外の所有者を 1 ホップで
知る手段」とし、gossip への所有マップ搭載を将来拡張に挙げていた。
これにより `resolve_chunk` が neighbor 経由だけでなく heartbeat 由来の
知識で隣接外 chunk を解決できる（hop 数の短縮）。

## 変更

- `krapition-protocol`
  - `OwnedHint { chunk, epoch, owner }`（新規）
  - `HeartbeatPayload.owned: Vec<OwnedHint>` 追加。内容は所有権変更時のみ
    変わるため heartbeat 頻度は変わらない
  - `PROTOCOL_VERSION` 1 → 2（postcard 固定レイアウトのため v1/v2 は
    非互換。ヘッダ検証が両者を拒否する）
- `krapition-cluster/src/node.rs`
  - `ownership: Mutex<HashMap<ChunkId, (NodeId, u64)>>`（gossip 知識、
    最高 epoch 採用）
  - `heartbeat_payload`: 自ノードの Active chunk を `owned` に載せる
  - `note_ownership`: 受信時に採用。**自ノードが役割を持つ chunk は
    スキップ**（自分の roles が正）、同 epoch 以上は無視（stale 保険）
  - Heartbeat 受信ハンドラから呼出
  - `resolve_chunk` に 1.5 ステップを追加: gossip 知識 → owner の
    addr が分かり alive なら `Found`、そうでなければ neighbors へ fallthrough
  - テスト 2 件: 隣接外 chunk の gossip 経由解決（poll で反映待ち）、
    epoch 保持＋自役割優先の直接検証
- 既存の `HeartbeatPayload` 構築箇所 5 に `owned: vec![]`、roundtrip
  テストに owned の往復を追加

## 検証（2026-12-19）

- `cargo test -p krapition-cluster -p krapition-protocol`:
  cluster **51 passed / 0 failed**（+2）、protocol 全緑
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 注意

- ユーザーが main で作業中（`viewer/main.rs` / `offscreen.rs` の
  uncommitted 変更）。本変更は protocol / cluster / docs のみで不干渉
