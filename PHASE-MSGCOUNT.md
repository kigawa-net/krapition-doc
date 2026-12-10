# PHASE-MSGCOUNT 作業記録 — MsgType カウンタ配列の正本化

ブランチ: `wt/msgcount`（main `c8b3d61` から分岐）

## 背景

`Node::message_stats` の送受信配列と demo のラベル表が `12` のハードコードで、
`MsgType`（現行 11 種・判別子 1〜11）に新種を足すと実行時 panic になる
潜在バグ。監査計数の土台でもあるため正本化した。

## 変更

- `krapition-protocol/src/messages.rs`
  - `MsgType::COUNT = 12`（最高判別子の次）＋ `index()` アクセサ
  - テスト `msgtype_count_matches`: 判別子がちょうど `1..COUNT` であることを
    固定。新種追加時は COUNT 増と本テスト更新が必須になり、
    テスト時に大声で失敗する
- `krapition-cluster/src/node.rs`: 配列 4 か所を
  `[u64; MsgType::COUNT]` に、添字 2 か所を `.index()` に
- `apps/krapition-demo`: `krapition-protocol` 依存を追加し、
  ラベル表の長さが `COUNT` と一致することを実行時に表明
  （新種追加時はラベル表の拡張も必須になる）
- `docs/security-v0.2.md`: 「12 種」→「全種（`MsgType::COUNT`）」に修正

## 検証（2026-12-11）

- `cargo test --workspace --exclude krapition-viewer`: 全緑（protocol に +1）
- `cargo clippy --all-targets`: 警告ゼロ
- 動作変更なし（配列サイズ・添字値は同一）のためデモ再実行は省略。
  demo バイナリのコンパイルは通過
