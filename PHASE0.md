# Phase 0 作業記録 — ECS・単一ノード物理計算

ブランチ: `wt/phase0` / 対応設計: `docs/v0.2-design.md` §3・§5・§6・§7（単一チャンク範囲）

## 成果物

- `crates/krapition-ecs` — SoA ワールド（EntityId u128 / Transform / Velocity / RigidBody / swap-remove / integrate / apply_impulse / resolve_contact）
- `crates/krapition-physics` — event / queue / chunk / collision
  - 順序キー `(時刻, hash(event_id))`、splitmix64（ゴールデンテストで固定）
  - `step_until`（イベント駆動・Tickなし）、`seq` 付き計算ログ、snapshot/restore
  - 1cm 収束判定 `converged`
  - 球-球の検出（O(n²)・決定的順序）+ 反発応答

## 検証結果（2026-12-07）

- `cargo test`: 17 passed, 0 failed（ecs 3 + physics 14）
  - 挿入順非依存の決定的順序、同一イベント列のビット一致リプレイ、自由落下の解析解一致、正面衝突の速度交換、静的物体の不動、遅延イベントの rollback+replay 一致（Fig.D 単一チャンク版）
- `cargo clippy --all-targets`: 警告なし
- 性能スモーク（release, `examples/perf`）:
  - integrate 10万 Entity × 1/60s step: **270µs**（3.7億 Entity/s）
  - broadphase O(n²) 5k Entity（1250万ペア）: **19.8ms**、6100 contacts
  - → 10万規模の全ペア判定は約8秒相当のため、Phase 1 で Spatial Hashing が必須という設計判断（v0.1 P0）を実測で裏付け

## 既知の範囲外（Phase 1 以降）

- Spatial Hashing、AABB、Ghost/境界同期、Standby複製、移譲、レンダリング、ネットワーク
- 依存クレートなし（std のみ、オフラインでビルド可）
