# PHASE-QUANTUM 作業記録 — イベント時刻の量子化 (v0.3-2)

ブランチ: `wt/quantum`（main `9e0a0d4` から分岐）

## 背景

順序キーは `(event time, hash(event_id))` だが、時刻が素の f64 だった。
ノード間で float の計算経路が違うと（`t += dt` 蓄積 vs `t = n * dt`）、
「同時刻」のつもりのイベントが ULP レベルで食い違い、順序が発散しうる（§15-2）。

## 変更

- `krapition-physics/src/queue.rs`
  - `TIME_QUANTUM = 1e-6`（シミュレーション時刻の 1 マイクロ秒）
  - `quantize_time(t)`: グリッドへの丸め。冪等（2 回適用で不変）のため
    sender と standby が必ず一致する
  - `EventQueue::push`: 順序キーと格納イベントの時刻の両方に量子化を適用。
    ログ・再生・`peek_time` の比較対象が全ノードで同一になる。
    非有限入力は従来どおり拒否（量子化結果が非有限になる病理的入力も拒否）
  - 半量子（0.5µs）以内の差は同一キーに畳まれ、hash タイブレークが決定的に順序づける
- `lib.rs`: `TIME_QUANTUM` / `quantize_time` を再エクスポート
- テスト 2 件: グリッド丸め＋冪等性、0.1+0.2 vs 0.3 の順序一致とログ時刻の量子化確認
- `docs/v0.2-design.md` §15-2 を解決済みに更新

## 検証（2026-12-10）

- `cargo test -p krapition-physics`: **18 passed / 0 failed**（+2）
- `cargo test --workspace --exclude krapition-viewer`: 全緑（他クレートへの影響なし）
- `cargo clippy --all-targets`: 警告ゼロ

## 残課題（将来）

- 量子幅 1µs は初期値。サブµs 精度が必要な P1 物理（流体・剛体・音響）が出たら再検討
- 速度・回転の収束閾値（§15-1）は未着手。`converged()` は現状呼び出し元なし
