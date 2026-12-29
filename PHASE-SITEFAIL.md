# PHASE-SITEFAIL 作業記録 — 拠点障害のフェイルドメイン（§4-4）

ブランチ: `wt/site-failover`（main `f5de734` から分岐）

## 背景

`docs/wide-area.md` §4-4 の将来課題（wide-area 系の最後の項目）。拠点を
**フェイルドメイン**として扱い、拠点全体が落ちても他の拠点が止まらない構成を
設計・実装する。要点は「Active と Standby を同じ拠点に置かない」ことと、
「拠点障害時は残拠点の Standby だけが昇格し、他拠点のチャンクは無傷」で
あること。

## 実装

### 配置ヘルパ（`node.rs`）

- `Node::standby_candidates(owner) -> Vec<NodeId>`
  - site グルーピング有効時: `owner`（Active）の site と**異なる site が
    既知**の生存 peer のみ。同拠点 peer と site 不明 peer は除外
    （site 不明を許すと同一障害ドメインに置く事故を防げない）
  - グルーピングなし、または owner に site ラベルなし: 従来どおり
    `owner` 以外の生存 peer 全部
  - NodeId 昇順で決定的
- `Node::choose_standby_host(owner) -> Option<NodeId>`（候補の先頭）

### 拠点障害時の挙動（既存機構の組み合わせ、動作をテストで固定）

- 拠点内の全ノードが落ちると、他拠点のノードは `remote_dead`
  （+ RTT フロア `4×RTT`）経過後に死亡を観測
- 死亡 owner を持つ Standby だけが epoch+1 で昇格（`on_peers_dead`）し、
  `OwnershipClaim` を broadcast。所有権が受理側の拠点へ移る
- 生存拠点がもともと所有しているチャンクは epoch・進行とも変化しない
  （`on_peers_dead` は Standby だけを見るため）

## 判断

- **候補から site 不明 peer を除外**: グルーピング有効時に site が分からない
  peer へ standby を置くと「別拠点」を保証できない。安全側（除外）に倒した。
  gossip で site が伝播すれば候補に現れる
- **owner が site なし（未グルーピング）の場合は旧挙動**: 混在クラスタで
  候補が空にならないように。拠点を設定したノード同士では必ず分離される
- **自動再複製は未実装**: 昇格後や拠点復旧時に新しい Standby を別拠点へ
  自動で立てる仕組みはない。配置ヘルパをアプリが呼ぶ現状の設計に合わせ、
  将来課題として docs に明記

## 検証

- `standby_candidates_respect_failure_domains`:
  tokyo owner の候補は osaka のみ（同拠点 b を除外）、osaka owner の候補は
  tokyo の両ノード（id 順）、site 未設定クラスタは任意の生存 peer
- `site_outage_fails_over_to_surviving_site`:
  tokyo 2 ノードをまとめて shutdown → osaka の standby が昇格（epoch 2、
  `failover_promotions == 1`）、osaka 所有の別チャンクは epoch 1 のまま
  `step_chunk_until` も成功、生存側から tokyo が消え osaka の 2 ノードは残る
- `cargo test -p krapition-cluster` を 3 回連続で 103 件全緑（フレークなし）
- workspace 全体・clippy はこの後確認
