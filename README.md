# Krapition - 分散物理シミュレーション基盤

## 概要

Krapitionは、**仮想世界を実行するための分散コンピューティング基盤**です（ゲームそのものではありません）。
単一のコンピューターでは処理しきれない仮想世界を、複数のコンピューターによって生成・維持します。

**設計文書の正本:** [`docs/v0.2-design.md`](./docs/v0.2-design.md)（設計判断の経緯は `docs/review-v0.1.html` / `docs/design-decisions.html` / `docs/v0.2-event-driven.html` / `docs/chunk-flow.html`）
分野別の現行文書: セキュリティ [`docs/security-v0.2.md`](./docs/security-v0.2.md) /
配信間引き [`docs/delivery-v0.2.md`](./docs/delivery-v0.2.md) /
URI解決 [`docs/uri-routing-v0.2.md`](./docs/uri-routing-v0.2.md) /
検証可能配信 [`docs/verifiable-delivery.md`](./docs/verifiable-delivery.md) /
Byzantine 耐性 [`docs/byzantine.md`](./docs/byzantine.md) /
デモ手順 [`docs/DEMO.md`](./docs/DEMO.md)

**主要方針:**

- **イベント駆動**: Tickなし。シミュレーション時間 = イベント時刻
- **空間分割**: 物理的に近いオブジェクトを同じChunkに配置（動的サイズ）
- **負荷に応じた再配置**: チャンクごとの実測負荷（step/物理/同期の所要時間）を
  `Node::take_chunk_loads` で集計し、`krapition_cluster::rebalance` が担当移譲
  （`migrate_chunk_to`）と動的リサイズ（`Node::split_chunk` / `merge_chunks`）を決める。
  分割・統合は 1 エンティティあたり負荷のヒステリシス（分割 1.6 倍 / 統合 1.25 倍）と
  クールダウン付き。`rebalance::RebalanceController` が平滑化・クールダウン・兄弟
  チャンクの記憶・次チャンク ID をまとめて管理し、`Migrate` / `Split` / `Merge` を
  1 つずつ返す。`topology::Topology` がアクションを実際のノードへ適用し、境界の
  引き継ぎと隣接の張り直しまで行う（デモ: `docs/DEMO.md`）
- **MMO クライアント配信（near/mid/far 間引き）**: クライアントは `Viewpoint`
  で視点位置だけを送り、所有ノードが視点からチャンク境界までの距離で
  near（≤30m・毎回）/ mid（30–100m・1/3）/ far（>100m・1/10）に分けて
  `ClientSnapshot`（full-state）を配信する。帯域別の送信バイト・間引き数は
  `Node::delivery_stats` で取得し Prometheus 出力できる（詳細:
  [`docs/delivery-v0.2.md`](./docs/delivery-v0.2.md)、デモ: `krapition-client-demo`）
- **マスターレス**: 物理計算に中央マスターなし（メンバーシップのみ合意形成）
- **結果整合**: float許容・位置1cm収束、ログ再生による再現
- **耐障害性**: Active/Standby複製、障害・分断時は停止（スプリットブレインを作らない）
- **拠点間分散**: 広域リンク（RTT 10〜100ms）を跨ぐ拠点間でも同一クラスタで動作。
  `Node::start_wide_area`（HB 500ms・dead 5s）で誤検出を回避し、
  Ping/Pong で RTT を実測して dead timeout を `max(設定値, 4×RTT)` に自動調整。
  `SiteConfig` / `Node::start_sited` で拠点 ID を gossip し、拠点内は LAN の
  密な timing、拠点間は WAN の疎な timing を使い分ける。拠点間の ghost 送信は
  `remote_ghost_every` ラウンドに 1 回へ間引く（handoff は間引かない）。
  standby は `standby_candidates` で別拠点に置き、拠点障害時は残拠点が昇格する。
  `Node::set_auto_standby(true)` で冗長性を失ったチャンク（昇格・Standby 死亡・
  追放後）の Standby を自動で置き直す
  （詳細は [`docs/wide-area.md`](./docs/wide-area.md)）
- **検証可能配信（トラストレス・中央サーバーなし）**: どのノードでも配信・照会に応じ、クライアントは単一サーバーを信頼せず検証する。`ClientSnapshot` に SHA-256 の内容コミットと `state_hash`/`history_hash`/`seq`/`epoch` を載せ、`CommitRequest` で独立ノード（Active/Standby）のコミットを照合（食い違いは `Diverged` 証拠）、`ProofRequest` の基準スナップショット＋適用イベント列を決定論リプレイ検証する（protocol v7、詳細は [`docs/verifiable-delivery.md`](./docs/verifiable-delivery.md) / `PHASE-VERIFY.md`）
- **ノード間 Byzantine 耐性**: ノードは Ed25519 鍵を持ち、NodeId は公開鍵から導出。`OwnershipClaim`・`LogBatch`・`SnapshotData` に署名をつけ、受信側が署名とスナップショットの状態/履歴ハッシュ一致を検証する。同じスロット（`(chunk, epoch, seq)` 等）の矛盾する 2 署名を**矛盾証拠**として受理すると、そのノードを追放し証拠を gossip、Standby が epoch+1 で昇格する（protocol v8、詳細は [`docs/byzantine.md`](./docs/byzantine.md) / `PHASE-BYZANTINE.md`）
- **通信保護**: cluster-CA による相互 TLS（`Node::start_tls`、平文 `Node::start` も残す）＋CRL による失効検証（詳細は `PHASE-TLS.md` / `PHASE-CRL.md`）
- **監査**: 所有権・failover・分断・TLS 失敗をハッシュチェーン付き監査ログに記録（改ざん検知、`PHASE-AUDITLOG.md`）
- **Rust実装**: 汎用部品以外は自作（物理・分散制御）

## リポジトリ構成

```
crates/
├── krapition-ecs/         # ECS / SoA ワールド
├── krapition-physics/     # 単一チャンクのイベント駆動物理（運動・衝突応答）
├── krapition-collision/   # Spatial Hash ブロードフェーズ
├── krapition-region/      # 境界・Ghost・移譲の純粋関数
├── krapition-protocol/    # バイナリノードプロトコル（64Bヘッダ + postcard、v8: Byzantine 署名）
├── krapition-cluster/     # 複数ノード：Gossip・複製・failover・移譲・相互TLS/CRL・監査ログ・URI解決
├── krapition-generator/   # 決定論的ワールド生成（seed → 初期状態）
├── krapition-renderer/    # カメラ・カリング・wgpu描画・egui
└── krapition-metrics/     # インメモリ計測・Prometheus出力
apps/
├── krapition-viewer/      # GPUデモビューア（要GPU・画面）
├── krapition-demo/        # ヘッドレス2ノードデモ（GPU不要）
├── krapition-rebalance-demo/ # ヘッドレス自動再配置デモ（実TCPメッシュ・GPU不要）
└── krapition-client-demo/ # MMOクライアント配信デモ（near/mid/far間引き・GPU不要）
```

## クイックスタート

```bash
cargo test --workspace --exclude krapition-viewer   # 全テスト（GPU不要）
cargo clippy --all-targets                          # 警告ゼロを維持
cargo run --release -p krapition-demo               # 2ノード境界通過デモ
cargo run --release -p krapition-rebalance-demo     # 実TCP上の自動再配置デモ
cargo run --release -p krapition-client-demo        # クライアント配信の間引きデモ
cargo run --release -p krapition-viewer             # GPUビューア（要GPU・画面）
```

デモ手順・撮影段取りは [`docs/DEMO.md`](./docs/DEMO.md) を参照。

## 性能目標と実測

| 項目 | コンテスト版 | 長期目標 | 実測（2026-12） |
|------|-------------|---------|----------------|
| 物理Entity数 | 10万〜100万 | 1兆以上（休眠・オンデマンド生成が前提） | デモ 2000 粒子で 1200〜1700万 entity-steps/s |
| 計算ノード数 | 2〜4 | 動的拡張 | 2（gossip mesh・相互 TLS） |
| 描画FPS | 60 | 60以上 | GPU 環境で実測待ち（egui オーバーレイに計測表示） |
| 同期 | ログseq（Tickなし） | 同左 | 境界通過 614 handoffs・保全則 2000/2000 |

- デモ実測は `docs/DEMO.md` の runbook を参照。壁時間はマシン負荷に
  依存して変動する（低負荷時 61〜99ms、高負荷時は ack timeout が出る）。
- テスト: workspace 約 100 件（cluster 61 件、TLS/CRL/監査ログの
  改ざん検知を含む）。`cargo test --workspace --exclude krapition-viewer`

## 旧ドキュメントについて

`docs/architecture.md` / `docs/physics-engine.md` / `docs/security-requirements.md` は v0.1 時点の記録です。
v0.2 での変更点（URIハッシュ→空間分割、Tick廃止、サーバー分割の見直し等）は [`docs/v0.2-design.md`](./docs/v0.2-design.md) §14 に整理しています。
セキュリティの現行判断は [`docs/security-v0.2.md`](./docs/security-v0.2.md)（v0.1 からの継承表つき）を参照してください。

## 作業記録（PHASE-*）

各段階の実装記録・判断の根拠はリポジトリルートの `PHASE-*.md` にあります。

| 分野 | 記録 |
|---|---|
| TLS・鍵管理 | `PHASE-TLS`（相互 TLS）、`PHASE-KEYFILES`（鍵権限）、`PHASE-VALIDITY`（有効期限）、`PHASE-CERTLIFE`（監視フック・ローテーション手順）、`PHASE-SAN`（SAN 検証）、`PHASE-CRL`（失効検証）、`PHASE-RESUME`（再開は無効維持と判断） |
| 監査 | `PHASE-AUDIT`（handshake 失敗）、`PHASE-ROLE-AUDIT`（所有権・liveness）、`PHASE-AUDITLOG`（ハッシュチェーン）、`PHASE-AUDITROT`（保持期間） |
| 物理・同期 | `PHASE-SNAP`（定期スナップショット＋圧縮）、`PHASE-QUANTUM`（時刻量子化）、`PHASE-GHOST`（速度閾値＋差分抑制）、`PHASE-GHOSTFIX`（再起動時陳腐化の修正）、`PHASE-TIMEOUTS`（方針定数化）、`PHASE-MSGCOUNT`（カウンタ正本化） |
| URI 解決 | `PHASE-URI-TYPES`（parse/format）、`PHASE-RESOLVE`（問合せ窓口）、`PHASE-CLIENTLOOP`（反復ループ）、`PHASE-GOSHIPOWN`（gossip 所有マップ）、`PHASE-RESOLVE-CACHE`（見送り判断） |
| 広域・配線 | `PHASE-WAN`（拠点間分散・広域パラメータ）、`PHASE-SERDEFIX`（postcard と skip_serializing_if の非互換修正）、`PHASE-RTT`（RTT 測定と dead timeout 自動適応）、`PHASE-HBADAPT`（RTT に応じた HB 間隔自動適応）、`PHASE-SITE`（拠点グルーピング・protocol v6）、`PHASE-GHOSTTHIN`（cross-site ghost ラウンド間引き）、`PHASE-SITEFAIL`（拠点障害のフェイルドメイン）、`PHASE-AUTOSTANDBY`（Standby 自動再複製） |
| 検証可能配信 | `PHASE-VERIFY`（SHA-256 内容コミット、独立ノード照合、決定論リプレイ証明、protocol v7） |
| Byzantine | `PHASE-BYZANTINE`（Ed25519 署名つき宣言、矛盾証拠、証拠ベース追放と epoch+1 昇格、protocol v8）、`PHASE-BYZANTINE-NOTE`（元の骨子） |

## ライセンス

MIT License（[LICENSE](./LICENSE)）
