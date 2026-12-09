# Phase 1 作業記録 — 空間分割・粒子生成・レンダラー足場

ブランチ: `wt/phase1`（`wt/phase0` の先端から分岐）/ 対応設計: `docs/v0.2-design.md`

## 成果物

- `crates/krapition-collision`（新規）— Spatial Hash broadphase
  - セル登録（球の重なり全セル）→ 候補ペアのソート・重複排除（決定的順序）
  - `brute_force_pairs`（参照実装・テスト用）
- `crates/krapition-physics` — `detect_collisions(world, cell_size)` がハッシュ版に切替
- `crates/krapition-generator`（新規）— `particles`（seed 決定的 LCG、ID = seed||index、`populate`）
- `crates/krapition-renderer`（新規）— camera（自前 RH/ZO 行列）/ frustum / instance packing（cull + 最近傍優先 + 上限）/ `gpu`（wgpu 24 バックエンド: ビルボード quad・uniform 112B）
- `apps/krapition-viewer`（新規）— winit 0.30 + pollster + 2万粒子デモループ（GPU・画面が必要なため実行は未検証、`cargo check` 通過）

## 検証結果（2026-12-07）

- `cargo test`: **31 passed / 0 failed**（ecs 3 + collision 4 + physics 14 + generator 3 + renderer 7）
  - 接触見逃しゼロ（300 Entity ランダム配置で全接触ペアが候補に含まれる）
  - 境界跨ぎペアの検出、遠方ペアの剪定、出力のソート・重複排除・決定的順序
  - 同一 seed → 同一粒子群、範囲・速度・ID 一意性
  - near/far → NDC 0/1、frustum 内外判定、packing の可視のみ・上限・決定的順序
- `cargo clippy --all-targets`: 警告なし
- 性能スモーク（release, 5k 密集・1250万ペア）:
  - broadphase(hash): **4.2ms** / broadphase(brute): 57.6ms（**13.6x**）
  - integrate 10万 Entity: 325µs
  - → 全ペア方式では 10万規模が約8秒相当だった問題を解消。疎な分布では候補生成はほぼ O(n)

## 既知の範囲外（Phase 2 以降）

- 複数ノード通信、Ghost/境界同期、Standby複製、移譲、Region分割・統合
- ビューアの実機実行（GPU 付き環境で要確認）、egui オーバーレイ（Phase 5）
- 依存あり（glam/bytemuck/wgpu/winit/pollster のみ）。ネットワーク到達可を確認済み
