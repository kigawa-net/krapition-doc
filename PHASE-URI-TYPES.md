# PHASE-URI-TYPES 作業記録 — URI 解決の純粋ロジック部分

ブランチ: `wt/uri-types`（main `911ce6d` から分岐）

## 背景

uri-routing-v0.2 は「詳細設計」だが実装は将来課題だった。
実行時統合（問合せ窓口・epoch 運用・gossip 拡張）を除く輸送非依存部分
（parse/format・解決語彙・純粋 next-hop 選択）を切り出して実装した。

## 変更

- `krapition-cluster/src/uri.rs`（新規）
  - `EntityUri { cluster, chunk, entity }`: 厳密 parse（scheme 固定、
    3 要素・十進のみ・query/fragment/余剰要素を拒否）＋ `Display`
  - `ResolveOutcome::{Found { addr, epoch }, Hints { nodes }, Unknown}`:
    設計書 §3 の応答形状を型にしたもの
  - `choose_next(visited, hints)`: 未訪問・addr 付きの先頭候補
  - テスト 4 件: roundtrip、不正形マトリクス、next-hop 選択、
    epoch 付き Found の形状
- `lib.rs`: `uri` モジュール公開＋主要型の再エクスポート
- `docs/uri-routing-v0.2.md`: §7 チェックリストを更新
  （parse/format と純粋 next-hop を解決済みに）

## 検証（2026-12-11）

- `cargo test -p krapition-cluster`: uri 4 件が緑
- `cargo clippy --all-targets`: 警告ゼロ
- `cargo test --workspace --exclude krapition-viewer`: 全緑（main 統合時に再確認）

## 残課題（将来）

- 問合せ窓口（解決面）、epoch 付き利用と stale 時再解決の呼び出し側規約、
  gossip への所有マップ搭載（§7 残り 3 件）
