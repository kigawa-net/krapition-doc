# PHASE-BYZANTINE-NOTE 設計ノート — 検証つき宣言（§5-3）の将来設計

> **実装済み**: 本ノートの骨子は `PHASE-BYZANTINE.md` / `docs/byzantine.md`
> として実装した（署名つき宣言・矛盾証拠チェーン・証拠ベース追放・
> protocol v8）。本書は元の設計判断の記録として残す。

日付: 2026-12-19。**実装はしない**（長期課題）。crash-stop 仮定のまま
動かす現行設計に対し、将来 Byzantine 耐性が必要になったときの骨子を残す。

## 1. なぜ今やらないか

- 現行の Active/Standby・epoch ガード・停止ルール（v0.2 §9）は
  **crash-stop 故障**を前提に設計されている
  （security-v0.2 §4）。検証つきログは故障モデルを Byzantine に広げ、
  合意形成・ログ証拠・追放の 3 面を同時に増やす大掛かりな変更
- コンテスト版のスコープ（v0.2 §13）に含まれない
- 単に「署名を足す」だけでは不十分（§3 のとおり）

## 2. 何が攻撃されるか

crash-stop の下で安全な機構が、正しい署名付きで嘘を主張される場合:

| 機構 | Byzantine での問題 |
|---|---|
| `OwnershipClaim`（epoch 付き） | 存在しない chunk の所有を主張、または古い epoch の claim を再送して巻き戻し |
| `LogBatch`（seq 連番） | 存在しないイベントの捏造、または seq を飛ばして欠損を隠す |
| `SnapshotData` | 状態を差し替える（1cm 収束の破壊） |
| gossip の `owned`（protocol v2） | 別ノードの所有を嘘で宣伝（resolve を誤誘導） |
| `GhostBatch` / `EntityHandoff` | 境界上の位置・状態を偽装 |

## 3. 骨子（将来実装する場合）

1. **宣言に署名**: `OwnershipClaim` / `LogBatch` / `owned` gossip に
   送信ノードの leaf 鍵による署名を付ける（クラスタ CA は既存）。
   受信側は「誰が言ったか」を証明できるようになる
2. **ログの証拠チェーン**: ノードの計算ログに前エントリの hash を繋ぐ
   （`AuditLog` のハッシュチェーンと同型、既存資産を流用）。
   矛盾する 2 つの証拠（同じ seq で異なる内容）が揃えば偽証が証明される
3. **追放と再構成**: 証拠が揃ったノードを除外し、chunk を epoch 進めで
   再配分する。追放の判断は誰が行うか（quorum? 運用者?）が本質的な
   設計問題で、ここが §6 Raft を再導入する論点になる
4. **gossip の版数**: `owned` に版数（epoch と同一でよい）を付け、
   古い版・矛盾版を拒否する（protocol v2 の epoch 運用と整合）

## 4. やらないこと（明確化）

- 全メッセージへの署名（帯域・遅延コストが大きい。
  3 の証拠チェーンがあれば監査時に遡れる）
- 暗号学的な完全な検証（Paxos/BFT エンジンの再発明はしない。
  必要になったら既存 BFT コンセンサスの組み込みを検討する）

## 5. 参照

- `docs/security-v0.2.md` §4（crash-stop 假定）
- `docs/uri-routing-v0.2.md` §5-3
- `crates/krapition-cluster/src/audit.rs`（証拠チェーンの既存資産）
