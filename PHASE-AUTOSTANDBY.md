# PHASE-AUTOSTANDBY 作業記録 — Standby の自動再複製

ブランチ: `wt/autostandby`（main `6fdf0e8` から分岐）

## 背景

`docs/wide-area.md` §4-4 と `docs/byzantine.md` §5 の共通残件。昇格
（owner 死亡で Standby が Active 化）や Byzantine 追放、Standby ホスト
自身の死亡のあと、冗長性は失われたままだった。アプリが配置ヘルパ
（`standby_candidates` / `add_standby_chunk` / `flush_chunk_to`）を明示的に
呼ぶ設計で、呼び忘れると単一障害点に戻る。

## 方針

**Active 側が redundancy を失ったチャンクの Standby を自動で置き直す**。
既定は OFF（`Node::set_auto_standby(true)` で有効化）で、既存の明示配置と
共存する。

- トリガ（`on_peers_dead` 経路 + claim 引き継ぎ）:
  1. 昇格: 死んだ owner の Standby が epoch+1 で Active になった直後
  2. Standby ホストの全滅: chunk は自分が Active のまま
  3. Byzantine 追放: 追放は `on_peers_dead` を経由するため 1/2 に含まれる
  4. claim による Active 引き継ぎ（migration take-over など）
- 配置先: `standby_candidates(owner)`（site フェイルドメインルール適用）から
  **既存ホスト・追放済みを除いた先頭**。昇格後も別拠点に置かれる
- 複製方法: 署名つき `SnapshotData` を送る。受信側は役割がなければ
  Standby として staging する（migration と同じ既存経路。`add_standby_chunk`
  を先に呼ぶ必要がない）
- ホスト記録: `standby_hosts[chunk]` に snapshot 送信先を記録し、ホスト死亡
  時に `on_peers_dead` が掃除する。これで「既に置いた peer」への重複配置と
  「死んだ peer への配置」を防ぐ

## 実装

- `node.rs`:
  - `standby_hosts: Mutex<HashMap<ChunkId, HashSet<NodeId>>>` と
    `auto_standby: AtomicBool`（既定 false）
  - `set_auto_standby` / `auto_standby_enabled`
  - `standby_hosts_of(chunk)`（記録済みホスト一覧）
  - `standby_owner(chunk)`（自分の Standby 複製の owner。テスト/観測用）
  - `replicate_standby_to(chunk, peer)`（明示指定で複製）
  - `ensure_standby(chunk) -> Result<Option<NodeId>, NodeError>`（候補から
    1 つ配置。送信失敗の peer はスキップして次候補）
  - `send_standby_snapshot`（署名 head 付き SnapshotData 送信 + ホスト記録）
  - `flush_chunk_to` の Snapshot 経路でもホストを記録（アプリが手動で
    置いた standby も追跡）
  - `on_peers_dead`: 死亡 peer をホスト記録から除去 → auto flag が有効なら
    「promoted チャンク」と「ホストが空になった Active チャンク」へ
    `ensure_standby`。監査 `standby_replaced` / `standby_placed`
  - `handle_claim` 受理後（Active 引き継ぎ）: auto flag が有効なら ensure
  - migration 受理（sender が役割を手放す）: ホスト記録を削除
  - split / merge: 構造変更で古い複製は無効になるためホスト記録を削除
    （split 親子とも。merge は absorb 側のみ）

## 判断

- **既定 OFF**: 既存の明示配置（`add_standby_chunk` + flush）と二重に
  ならないようオプトイン。有効時のみ自動配置が働く
- **SnapshotData staging を再利用**: 受信側の「役割なしで SnapshotData を
  受けたら Standby として staging」は migration で既に実装済み。新規の
  メッセージやハンドシェイクを足さずに済む。Byzantine 検証（署名 head の
  state/history hash 照合）もそのまま効く
- **ホスト記録は Active ローカルの事実**: 受信側の ack を待たず送信時に
  記録する（簡潔さ優先）。送信は TCP バッファ経由なので極端な場合
  「記録はあるが複製は未到達」がありうる。次の flush で補完されるため
  実害は小さい。厳密化（ack ベース）は将来課題
- **冗長度は 1（Active + Standby 1）のまま**: 複製数 N の指定・拠点復旧時の
  再分散は将来課題。現状は「失った 1 冊を取り戻す」スコープ

## 検証

- `promoted_owner_automatically_replaces_standby`: owner 死亡 → 昇格
  （epoch 2）→ 残存 peer に Standby staging（epoch 2・owner = 新 owner）→
  ホスト記録
- `standby_failure_triggers_replacement`: Standby ホスト死亡でも chunk は
  Active 維持（epoch 1 不変）→ 別 peer に自動再配置
- `auto_standby_respects_site_and_dedups_hosts`: `ensure_standby` 2 回で
  別 osaka peer に配置（site ルール・重複なし）
- 既存テスト（明示配置・failover・追放）は既定 OFF のため挙動不変
- cluster / workspace テストと clippy はこの後確認

## 参照

- `docs/wide-area.md` §4-4（自動再複製）
- `docs/byzantine.md` §5（追放後の再構成）
