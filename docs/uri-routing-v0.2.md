# URI 解決ルーティング詳細設計（v0.2 §10、§15-6）

v0.2 §10 の予約事項（「所有ノードの解決は隣接リンクを辿るルーティング
または導入時エントリポイントで行う」）の詳細設計。
**実装は将来課題**であり、本書は手順・形式・不変条件の決定記録である。

## 1. URI 形式（論理識別子）

```
krapition://{cluster}/{chunk}/{entity}
例: krapition://main/7/12345
```

- 保存先ホストを**含まない**（v0.2 §10）。ホストは解決の出力である
- `cluster` は将来の複数クラスタ用に予約。現行は単一のため値は任意の
  不透明文字列とし、解決時に照合しない
- `chunk` は `ChunkId`（u64）、`entity` は `EntityId`（u128）の十進表記。
  entity の一意性は chunk 内でのみ保証される（id は生成側が採番する。
  ECS は「ID とローカル index のみを扱い、URI 文字列は持たない」
  ので、URI は境界（解決面）でのみ組み立て・分解する）
- 解決の出力は**ヒント**である: `(owner NodeId, dial 可能 addr, epoch, 解決時刻)`。
  所有権は移譲・failover で移動するため、URI 自体に鮮度はない。
  利用側は epoch 付きで使い、stale なら再解決する（§4）

## 2. 利用可能な材料（現行実装の確認）

新プロトコルなしで使えるのは以下だけである:

| 材料 | 所在 | 内容 |
|---|---|---|
| 自ノードの役割 | `Node::roles` | chunk → Active（自所有）/ Standby（owner 付き）/ Frozen |
| 隣接表 | `Node::neighbors` | chunk → 隣接 chunk の `(owner: NodeId, bounds)` |
| 生存 peer と住所 | `Membership::known_peers` | `(NodeId, dial 可能 addr)`、gossip 取得 |
| 生存判定 | `Membership::is_alive` | 直接 heartbeat の鮮度のみ（gossip は伝搬しない） |
| epoch ガード | `handle_claim` | `cur > epoch` の stale な所有権変更を拒否 |

gossip（`PeerHint { id, addr }`）に chunk 所有情報は**載っていない**。
したがって隣接外 chunk の所有者は、現行状態だけでは 1 ホップで分からない。
これが下記手順の出発点である。

## 3. 解決手順（client-driven 反復＋next-hop ヒント）

ノード間転送プロトコルを新設せず、クライアントが隣接を辿る。
解決面（ノードの問合せ窓口。将来の viewer/管理 API の一部）の応答は
次のいずれか:

- `Found { addr, epoch }`: 自ノードの roles/neighbors で所有者が確定し、
  かつ `is_alive(owner)` が真
- `Hints { neighbors: [(chunk, owner, addr?)] }`: 確定できない場合、
  自ノードの隣接表の該当エントリ（addr は known の範囲で添付）
- `Unknown`: 手がかりなし（未参加 chunk・分断中）

クライアント側反復:

```
visited = {}
node = entry_point   # 導入時エントリポイント（bootstrap と同じ addr）
for _ in 0..16:
    resp = query(node, uri)
    match resp:
      Found -> return resp          # epoch 付きで利用、stale なら再解決
      Hints(ns) ->
        next = 未訪問の owner addr 付き候補
        なければ return Unknown
        visited += node; node = next
      Unknown -> return Unknown
return Unknown   # TTL 切れ
```

- TTL 16 hop・visited 集合でループを止める。クラスタは 2〜4 ノード
  （§13）が当面の想定で、16 は十分な余裕
- ノード側の応答窓口は `Node::resolve_chunk`（PHASE-RESOLVE 実装済み）:
  自ノードの roles / neighbors / membership から `ResolveOutcome` を返す。
  owner は direct alive 確認時のみ `Found`、それ以外は `Hints` か `Unknown`
- 分断時は止める（v0.2 §9 と整合）。`Unknown` はエラーであり、
  推測の所有者を作らない（スプリットブレイン防止）
- 各 hop は mTLS 内の既存接続を使う。新規ソケット・新メッセージ型は不要

## 4. stale 所有者への対処（epoch による検証）

解決結果はヒントなので、利用側は必ず検証する:

- handoff/claim 経路は既存の epoch ガードが stale を拒否する
  （`cur > epoch` 拒否）。拒否されたら再解決して retry
- Standby からの読み取り（将来の viewer 直読み等）も epoch 付きで行い、
  epoch が進んでいたら破棄・再解決
- キャッシュする場合の無効化条件は「epoch 変化」のみ。
  TTL による推測的無効化はしない（分断時に古い所有者を信じる危険がある）

呼び出し側規約（`resolve_loop` 実装済み、PHASE-CLIENTLOOP）:

```text
loop {
    match resolve_loop(entry, 16, |node| query(node)).await? {
        Found { addr, epoch } => {
            use addr with epoch guard;          // claim / snapshot / read
            if rejected_as_stale { continue; }  // epoch moved on: re-resolve
            return Ok(());
        }
        Unknown => return Err(NoOwner),         // fail-stop, do not guess
    }
}
```

- `resolve_loop(entry, ttl, query)` が §3 の反復（visited 破棄・TTL 16）を実装。
  `query` は hop ごとの問合せ（`Node::resolve_chunk` を mTLS 経由で呼ぶ想定）
- 1 回の解決で stale 判定を受けたら**同じ URI**でループを回す。
  所有権変更は頻度が低く、再解決のコストは 1〜数 hop

## 5. 将来拡張（プロトコル変更を伴うもの）

現行設計で足りないのは「隣接外の所有者を 1 ホップで知る」手段である。
必要になったら以下を検討する（いずれも本書の手順と両立する）:

1. ~~gossip に chunk 所有マップを載せる（`PeerHint` の拡張）~~ → 実装済み
   （PHASE-GOSHIPOWN）。`HeartbeatPayload.owned`（`OwnedHint` =
   chunk + epoch + owner）、`PROTOCOL_VERSION = 2`。受信側は最高 epoch を
   採用し、自役割を持つ chunk はスキップ。所有権変更時のみ内容が変わるため
   heartbeat 頻度は変わらない
2. 解決面のキャッシュ＋epoch 無効化（`ghost_baseline` と同型。
   鍵は `(chunk, epoch)`、epoch 遷移で破棄）
   **→ 評価して見送り（2026-12-19、PHASE-RESOLVE-CACHE 記録）**:
   - ノード側 `resolve_chunk` の内部参照は Hash lookup 級で軽く、
     キャッシュの便益が小さい
   - `Found` の成立要件は owner の **direct alive 確認**であり、その鮮度は
     heartbeat 毎に変わる。キャッシュすると dead owner に `Found` を返し
     続けることになり、§4「推測しない」と矛盾する（epoch は owner の
     dead 判定と独立に進まないため、epoch 鍵だけでは無効化しきれない）
   - client 側キャッシュも同様に、利用前に alive 確認が要り結局
     resolve と同コスト。addr 単体なら epoch とセットで不変なので
     保存価値は低い
   - 再検討条件: resolve の呼び出し頻度が上がり、かつ alive を含まない
     応答（例: addr と epoch のみ）を許す要件が出たとき
3. Byzantine（正しい署名で嘘の所有を主張）への検証つき所有宣言。
   現行は crash-stop 仮定（security-v0.2 §4）。骨子は
   `PHASE-BYZANTINE-NOTE.md` に記録（実装は長期課題）

## 6. セキュリティ

- 解決面は mTLS 内にのみ出す。cluster 外への公開はしない
- 応答の偽装は cluster CA の漏洩時のみ成立する。
  その場合の対応は全鍵再発行（security-v0.2 §1 と同一）
- viewer 等への公開面を作る場合は security-v0.2 §0 に従い、
  利用者認証はその面ごとに設計する（基盤の責務外）

## 7. 実装チェックリスト（将来）

- [x] URI parse/format（`krapition://{cluster}/{chunk}/{entity}`、十進。
  `EntityUri`、PHASE-URI-TYPES）
- [x] 解決語彙と純粋 next-hop 選択（`ResolveOutcome`、`choose_next`。
  問合せ窓口なしで使える部分）
- [x] 問合せ窓口（`Node::resolve_chunk`、PHASE-RESOLVE。自ノードの
  Active/Frozen は自 addr で Found、Standby は owner を direct alive で
  確認して Found、neighbor 由来は Hints、手がかりなしなら Unknown）
- [x] epoch 付き利用と stale 時再解決の呼び出し側規約（§4 に
  `resolve_loop` と retry パターンを明文化。PHASE-CLIENTLOOP）
- [x] §5 の gossip 拡張（§5-1 所有マップは PHASE-GOSHIPOWN で実装。
  §5-2 キャッシュは評価して見送り〔理由は §5-2〕、§5-3 検証つき宣言は
  将来）
