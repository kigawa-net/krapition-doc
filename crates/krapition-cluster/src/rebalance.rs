//! 負荷に基づくチャンク再配置（担当変更・動的リサイズ）の決定。
//!
//! ノードは [`Node::take_chunk_loads`] でチャンクごとの実時間負荷を取り出し、
//! 全ノード分のサンプルを [`decide`] に渡す。決定は純粋関数なので、
//! 負荷の運搬方法（アプリからの集約、将来のゴシップ等）は呼び出し側が選べる。
//!
//! 方針:
//! * 不均衡度（全ノード合計の最大 / 最小）が `threshold` 未満なら動かない
//! * 全ノードの各チャンクを他の全ノードへ移した時の不均衡度を全通り計算し、
//!   最小になるものを選ぶ（重い_CHUNK を必ず動かすとは限らない:
//!   ホットな1チャンクだけが重い時は動かしても悪化するため、軽い側を移す。
//!   3 ノード以上では最熱ノード以外を移した方が良くなる場合もある）
//! * 移後の不均衡度が現在より5%以上改善しないなら何もしない
//!   （均一な負荷でのピングポングを防ぐ）
//! * 単一チャンクしか持たないノードからは動かせない（移すと合計 0 になり
//!   不均衡度が無限大になるため評価で除外される。分割はサイズ変更の仕事）
//!
//! サイズ変更（動的リサイズ）の判断も同じサンプルから導く:
//! * [`split_candidate`]: 最熱チャンクが他の平均より `factor` 倍以上重い時に分割
//! * [`merge_candidate`]: 分割で生まれた兄弟チャンクの平均が他の最大の `factor` 倍
//!   以下の時に統合（分割とは別の閾値＝ヒステリシス）
//! * [`ResizeCooldown`]: 同じチャンクの再変更を一定時間禁止するクールダウン
//!
//! これらをまとめて回すのが [`RebalanceController`]。サンプルの平滑化（EMA）、
//! クールダウン、兄弟チャンク（分割で生まれた組）の記憶、次に使うチャンク ID を
//! 管理し、`Merge` → `Split` → `Migrate` の優先順で 1 つずつ
//! [`RebalanceAction`] を返す。実行後の更新は [`RebalanceController::applied`]
//! で記録する（実行に失敗した場合は記録しないので、次の判定で再試行される）。

use crate::node_id::NodeId;
use krapition_protocol::ChunkId;
use krapition_region::Bounds;
use std::collections::HashMap;

///1チャンク分の負荷サンプル。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadSample {
    pub chunk: ChunkId,
    pub owner: NodeId,
    /// 直近の計測区間でそのチャンクに掛かった実時間（ns）
    pub work_ns: u64,
    /// 生存エンティティ数（HUD 表示用。決定には使わない）
    pub entities: usize,
}

/// 負荷サンプルから移譲を 1 つ決める。
///
/// 現在の不均衡度（全ノードの最大合計 / 最小合計）が `threshold` 未満なら動かない。
/// そうでなければ **全ノードの全チャンクを他の全ノードへ移した場合**を評価し、
/// 移譲後の不均衡度が最小になる組み合わせを選ぶ。最熱ノードから冷側へ移すだけでは
/// 3 ノード以上のときに最適解を取りこぼすことがある（例: 最熱ノードのチャンクが
/// 細かく、中位ノードが大きいチャンクを持つ場合は、中位ノードから冷側へ移す方が
/// 最小合計を押し上げられる）。
///
/// 移譲後の不均衡度が現在より 5% 以上改善しないなら何もしない（ピングポング防止）。
/// 戻り値: `(移すチャンク, 現在の所有者, 移す先)`。動くべきでなければ `None`。
pub fn decide(samples: &[LoadSample], threshold: f32) -> Option<(ChunkId, NodeId, NodeId)> {
    let mut totals: std::collections::HashMap<NodeId, u64> = std::collections::HashMap::new();
    for s in samples {
        *totals.entry(s.owner).or_insert(0) += s.work_ns;
    }
    if totals.len() < 2 {
        return None;
    }
    let ratio = |t: &std::collections::HashMap<NodeId, u64>| -> f32 {
        let max = t.values().copied().max().unwrap_or(0);
        let min = t.values().copied().min().unwrap_or(0);
        if max == 0 {
            1.0
        } else if min == 0 {
            f32::INFINITY
        } else {
            max as f32 / min as f32
        }
    };
    let pre = ratio(&totals);
    if pre < threshold {
        return None;
    }
    let mut node_ids: Vec<NodeId> = totals.keys().copied().collect();
    node_ids.sort();
    // (post, chunk, from, to) の最小。post が同じなら ID 順で決定的に選ぶ。
    let mut best: Option<(f32, ChunkId, NodeId, NodeId)> = None;
    for s in samples.iter().filter(|s| s.work_ns > 0) {
        for &to in &node_ids {
            if to == s.owner {
                continue;
            }
            let mut next = totals.clone();
            *next.get_mut(&s.owner).unwrap() -= s.work_ns;
            *next.get_mut(&to).unwrap() += s.work_ns;
            let post = ratio(&next);
            let cand = (post, s.chunk, s.owner, to);
            let better = match best {
                None => true,
                Some(b) => {
                    post < b.0
                        || (post == b.0 && (s.chunk, s.owner, to) < (b.1, b.2, b.3))
                }
            };
            if better {
                best = Some(cand);
            }
        }
    }
    let (post, chunk, from, to) = best?;
    // 5% 以上の改善が必要（ピングポング防止）。pre が無限大なら有限なら改善。
    if post < pre * 0.95 {
        Some((chunk, from, to))
    } else {
        None
    }
}

/// 1 エンティティあたりの負荷（ns/entity）。サイズの違うチャンクを比べる物差し。
fn per_entity(s: &LoadSample) -> f32 {
    if s.entities == 0 {
        0.0
    } else {
        s.work_ns as f32 / s.entities as f32
    }
}

/// 分割対象の候補。最熱チャンクの **1 エンティティあたり** の負荷が、他のチャンクの
/// 平均の `factor` 倍以上ならそのチャンクを返す（分割側のヒステリシス閾値）。
///
/// エンティティ数で割るので、すでに細かく割った小さいチャンクは分割対象になりにくい。
/// 他のチャンクがすべて 0 なら、分割して片方を暇なノードへ回せるので候補にする。
pub fn split_candidate(samples: &[LoadSample], factor: f32) -> Option<ChunkId> {
    if samples.len() < 2 {
        return None;
    }
    let hot = samples
        .iter()
        .max_by(|a, b| per_entity(a).total_cmp(&per_entity(b)).then_with(|| b.chunk.cmp(&a.chunk)))?;
    let hot_pe = per_entity(hot);
    if hot_pe <= 0.0 {
        return None;
    }
    let others: Vec<f32> = samples
        .iter()
        .filter(|s| s.chunk != hot.chunk)
        .map(per_entity)
        .collect();
    let others_avg = others.iter().sum::<f32>() / others.len() as f32;
    if others_avg <= 0.0 || hot_pe >= others_avg * factor {
        Some(hot.chunk)
    } else {
        None
    }
}

/// 分割で生まれた兄弟チャンク `keep` / `absorb` を統合してよいか（統合側の閾値）。
/// 2 つを合わせた **1 エンティティあたり** の負荷が、それ以外のチャンクの平均の
/// `factor` 倍以下なら、分割の原因だった過負荷が解消したと判断する。
/// 比較対象のチャンクが無い／すべて 0 の時は判定材料が無いので false。
pub fn merge_candidate(keep: ChunkId, absorb: ChunkId, samples: &[LoadSample], factor: f32) -> bool {
    let Some(a) = samples.iter().find(|s| s.chunk == keep) else {
        return false;
    };
    let Some(b) = samples.iter().find(|s| s.chunk == absorb) else {
        return false;
    };
    let pair_entities = a.entities + b.entities;
    if pair_entities == 0 {
        return false;
    }
    let pair_pe = (a.work_ns + b.work_ns) as f32 / pair_entities as f32;
    let others: Vec<f32> = samples
        .iter()
        .filter(|s| s.chunk != keep && s.chunk != absorb)
        .map(per_entity)
        .collect();
    if others.is_empty() {
        return false;
    }
    let others_avg = others.iter().sum::<f32>() / others.len() as f32;
    if others_avg <= 0.0 {
        return false;
    }
    pair_pe <= others_avg * factor
}

/// 分割・統合のクールダウン。チャンクごとに最後にサイズを変えた時刻（ns）を覚え、
/// 一定時間は再変更を許さない（分割直後の再分割・再統合を防ぐ）。
#[derive(Debug, Clone)]
pub struct ResizeCooldown {
    cooldown_ns: u64,
    last_change_ns: std::collections::HashMap<ChunkId, u64>,
}

impl ResizeCooldown {
    pub fn new(cooldown_ns: u64) -> Self {
        Self {
            cooldown_ns,
            last_change_ns: std::collections::HashMap::new(),
        }
    }

    /// `chunk` を `now_ns` にサイズ変更してよいか。
    pub fn allows(&self, chunk: ChunkId, now_ns: u64) -> bool {
        match self.last_change_ns.get(&chunk) {
            None => true,
            Some(&t) => now_ns.saturating_sub(t) >= self.cooldown_ns,
        }
    }

    /// サイズ変更を記録する（親と子など関係するチャンク全部）。
    pub fn mark(&mut self, chunks: &[ChunkId], now_ns: u64) {
        for &c in chunks {
            self.last_change_ns.insert(c, now_ns);
        }
    }
}

/// 再配置コントローラの閾値と制約。
///
/// 既定値はデモ（`docs/DEMO.md`）で調整したもの: 移譲 1.6 倍、分割 1.6 倍、
/// 統合 1.25 倍（ヒステリシス）、クールダウン 4 秒、分割は
/// 2500 エンティティ・幅 40 以上（細分化の歯止め）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RebalancePolicy {
    pub migrate_threshold: f32,
    pub split_factor: f32,
    pub merge_factor: f32,
    pub min_split_entities: usize,
    pub min_split_span: f64,
    pub cooldown_ns: u64,
}

impl Default for RebalancePolicy {
    fn default() -> Self {
        Self {
            migrate_threshold: 1.6,
            split_factor: 1.6,
            merge_factor: 1.25,
            min_split_entities: 2500,
            min_split_span: 40.0,
            cooldown_ns: 4_000_000_000,
        }
    }
}

/// コントローラが返す再配置アクション。実行は呼び出し側が Node の API
/// （`migrate_chunk_to` / `split_chunk` / `merge_chunks`）で行う。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RebalanceAction {
    /// 兄弟チャンク `keep` と `absorb` を統合する。別ノードなら
    /// 先に片方を `target` へ移してから同じノードで統合する。
    Merge {
        keep: ChunkId,
        absorb: ChunkId,
        target: NodeId,
    },
    /// 最熱チャンク `chunk` を最も長い軸の中央で 2 つに割り、
    /// `new_chunk`（同じ所有者 `owner`）を作る。
    Split {
        chunk: ChunkId,
        new_chunk: ChunkId,
        owner: NodeId,
        axis: usize,
        coord: f64,
    },
    /// 担当変更: `chunk` を `from` から `to` へ移す。
    Migrate {
        chunk: ChunkId,
        from: NodeId,
        to: NodeId,
    },
}

/// 負荷サンプルから再配置を 1 つずつ決める状態機械。
///
/// 判定順は `Merge` → `Split` → `Migrate`。1 回の [`Self::decide`] は
/// 最大 1 アクションだけ返し、実行後に [`Self::applied`] で結果を記録する。
/// 平滑化（[`Self::smooth`]）は判定のたびに呼ぶ前提で、`(前回 + 今回) / 2` の
/// 指数移動平均で単一区間のノイズによる暴発を抑える。
pub struct RebalanceController {
    policy: RebalancePolicy,
    cooldown: ResizeCooldown,
    /// 分割で生まれた兄弟チャンクの組（統合候補）。
    pairs: Vec<(ChunkId, ChunkId)>,
    /// 次に分割で作るチャンク ID。
    next_chunk_id: ChunkId,
    /// チャンクごとの平滑化済み負荷（ns）。
    ema: HashMap<ChunkId, u64>,
}

impl RebalanceController {
    /// `first_new_chunk_id` は分割で新しく作るチャンク ID の初期値
    /// （既存の最大 ID + 1）。
    pub fn new(policy: RebalancePolicy, first_new_chunk_id: ChunkId) -> Self {
        Self {
            cooldown: ResizeCooldown::new(policy.cooldown_ns),
            policy,
            pairs: Vec::new(),
            next_chunk_id: first_new_chunk_id,
            ema: HashMap::new(),
        }
    }

    pub fn policy(&self) -> &RebalancePolicy {
        &self.policy
    }

    /// 分割で生まれた兄弟チャンクの組（統合候補）。
    pub fn pairs(&self) -> &[(ChunkId, ChunkId)] {
        &self.pairs
    }

    /// 次に分割で作るチャンク ID。
    pub fn next_chunk_id(&self) -> ChunkId {
        self.next_chunk_id
    }

    /// サンプルの負荷を EMA で平滑化する。サンプルから消えたチャンクの
    /// 平滑化状態も破棄する（統合済み・退役したチャンクの記憶を残さない）。
    pub fn smooth(&mut self, samples: &mut [LoadSample]) {
        let present: std::collections::HashSet<ChunkId> =
            samples.iter().map(|s| s.chunk).collect();
        self.ema.retain(|c, _| present.contains(c));
        for s in samples.iter_mut() {
            let v = match self.ema.get(&s.chunk).copied() {
                Some(prev) => (prev + s.work_ns) / 2,
                None => s.work_ns,
            };
            self.ema.insert(s.chunk, v);
            s.work_ns = v;
        }
    }

    /// 現在のサンプル・境界・所有関係から次のアクションを 1 つ決める。
    /// 状態は変更しない（[`Self::applied`] で記録する）。
    pub fn decide(
        &self,
        now_ns: u64,
        samples: &[LoadSample],
        bounds: &HashMap<ChunkId, Bounds>,
        owners: &HashMap<ChunkId, NodeId>,
    ) -> Option<RebalanceAction> {
        // 1) 統合: 冷却した兄弟チャンクを 1 つに戻す
        let pair = self.pairs.iter().copied().find(|(keep, absorb)| {
            owners.contains_key(keep)
                && owners.contains_key(absorb)
                && self.cooldown.allows(*keep, now_ns)
                && self.cooldown.allows(*absorb, now_ns)
                && merge_candidate(*keep, *absorb, samples, self.policy.merge_factor)
        });
        if let Some((keep, absorb)) = pair {
            let target = merge_target(keep, absorb, samples, owners);
            return Some(RebalanceAction::Merge {
                keep,
                absorb,
                target,
            });
        }

        // 2) 分割: 最熱チャンクが他より極端に重い → 最も長い軸の中央で 2 つに割る
        if let Some(hot) = split_candidate(samples, self.policy.split_factor) {
            if owners.contains_key(&hot) && self.cooldown.allows(hot, now_ns) {
                if let Some(bnd) = bounds.get(&hot) {
                    let ents = samples
                        .iter()
                        .find(|s| s.chunk == hot)
                        .map(|s| s.entities)
                        .unwrap_or(0);
                    let mut axis = 0usize;
                    let mut span = bnd.max[0] - bnd.min[0];
                    for a in 1..3 {
                        let s = bnd.max[a] - bnd.min[a];
                        if s > span {
                            span = s;
                            axis = a;
                        }
                    }
                    if span >= self.policy.min_split_span
                        && ents >= self.policy.min_split_entities
                    {
                        let coord = (bnd.min[axis] + bnd.max[axis]) / 2.0;
                        return Some(RebalanceAction::Split {
                            chunk: hot,
                            new_chunk: self.next_chunk_id,
                            owner: owners[&hot],
                            axis,
                            coord,
                        });
                    }
                }
            }
        }

        // 3) 担当変更: 軽い方を冷側ノードへ
        if let Some((chunk, from, to)) = decide(samples, self.policy.migrate_threshold) {
            return Some(RebalanceAction::Migrate { chunk, from, to });
        }
        None
    }

    /// アクションの実行に成功したことを記録する（クールダウン・兄弟組・
    /// 次のチャンク ID）。失敗したアクションは記録しない。
    pub fn applied(&mut self, action: &RebalanceAction, now_ns: u64) {
        match *action {
            RebalanceAction::Merge { keep, absorb, .. } => {
                self.pairs
                    .retain(|&(k, a)| k != keep && k != absorb && a != keep && a != absorb);
                self.cooldown.mark(&[keep], now_ns);
                self.ema.remove(&absorb);
            }
            RebalanceAction::Split {
                chunk, new_chunk, ..
            } => {
                self.pairs.push((chunk, new_chunk));
                self.cooldown.mark(&[chunk, new_chunk], now_ns);
                if new_chunk >= self.next_chunk_id {
                    self.next_chunk_id = new_chunk + 1;
                }
            }
            RebalanceAction::Migrate { .. } => {}
        }
    }
}

/// 統合先のノード: チャンク数が少ない側。同数なら負荷合計が軽い側。
/// それも同じなら NodeId で安定化する（決定を揺らさない）。
fn merge_target(
    keep: ChunkId,
    absorb: ChunkId,
    samples: &[LoadSample],
    owners: &HashMap<ChunkId, NodeId>,
) -> NodeId {
    let ok = owners[&keep];
    let oa = owners[&absorb];
    if ok == oa {
        return ok;
    }
    let count = |id: NodeId| owners.values().filter(|&&o| o == id).count();
    let total = |id: NodeId| -> u64 {
        samples
            .iter()
            .filter(|s| s.owner == id)
            .map(|s| s.work_ns)
            .sum()
    };
    let (ck, ca) = (count(ok), count(oa));
    if ck < ca {
        ok
    } else if ca < ck {
        oa
    } else {
        let (tk, ta) = (total(ok), total(oa));
        if tk < ta {
            ok
        } else if ta < tk {
            oa
        } else {
            if ok.0 <= oa.0 { ok } else { oa }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nid(b: u8) -> NodeId {
        NodeId([b; 32])
    }

    fn s(chunk: u64, owner: NodeId, work: u64) -> LoadSample {
        LoadSample {
            chunk,
            owner,
            work_ns: work,
            entities: 1000,
        }
    }

    #[test]
    fn balanced_is_static() {
        // A: c1=60,c2=60 / B: c3=120 → 比 1.0 で阈値未満
        let samples = [s(1, nid(1), 60), s(2, nid(1), 60), s(3, nid(2), 120)];
        assert_eq!(decide(&samples, 1.6), None);
    }

    #[test]
    fn uniform_two_vs_one_does_not_ping_pong() {
        // A が2チャンクで均一: 移しても比が変わらない → 改善なしで無視
        let samples = [s(1, nid(1), 60), s(2, nid(1), 60), s(3, nid(2), 60)];
        assert_eq!(decide(&samples, 1.6), None);
    }

    #[test]
    fn moves_the_balancing_chunk_not_the_hot_one() {
        // A: c1=70,c2=30 / B: c3=20 → 比5.0。c2 を移すと1.4 に最適
        let samples = [s(1, nid(1), 70), s(2, nid(1), 30), s(3, nid(2), 20)];
        assert_eq!(decide(&samples, 1.6), Some((2, nid(1), nid(2))));
    }

    #[test]
    fn picks_best_move_across_all_node_pairs_for_three_nodes() {
        // A: 10×10=100, B: 2×45=90, C: 10 → 不均衡度 10.0。
        // 最熱 A→最冷 C（10 を移す）は 90/20=4.5 だが、
        // 中位 B→最冷 C（45 を移す）は 100/45≒2.22 でより良い。
        let mut samples: Vec<LoadSample> = (1..=10).map(|c| s(c, nid(1), 10)).collect();
        samples.push(s(11, nid(2), 45));
        samples.push(s(12, nid(2), 45));
        samples.push(s(13, nid(3), 10));
        assert_eq!(decide(&samples, 1.6), Some((11, nid(2), nid(3))));
    }

    #[test]
    fn three_nodes_single_chunk_hot_dispatches_from_others() {
        // A: c1=100（唯一）/ B: c2=45,c3=45 / C: c4=10
        // A からは移せない（0 になる）ので、B の 45 を C へ移すのが最適。
        let samples = [
            s(1, nid(1), 100),
            s(2, nid(2), 45),
            s(3, nid(2), 45),
            s(4, nid(3), 10),
        ];
        assert_eq!(decide(&samples, 1.6), Some((2, nid(2), nid(3))));
    }

    #[test]
    fn hot_single_chunk_cannot_move() {
        // 最熱ノードの唯一のチャンクは移しても悪化（分割はサイズ変更の仕事）
        let samples = [s(1, nid(1), 100), s(3, nid(2), 10)];
        assert_eq!(decide(&samples, 1.6), None);
    }

    #[test]
    fn idle_peer_takes_a_chunk() {
        // 冷側が完全アイドル（work0）→ 何らかのチャンクを移せる
        let samples = [s(1, nid(1), 50), s(2, nid(1), 50), s(3, nid(2), 0)];
        assert!(decide(&samples, 1.6).is_some());
    }

    #[test]
    fn single_node_is_static() {
        let samples = [s(1, nid(1), 100), s(2, nid(1), 10)];
        assert_eq!(decide(&samples, 1.6), None);
    }

    fn s_e(chunk: u64, owner: NodeId, work: u64, entities: usize) -> LoadSample {
        LoadSample {
            chunk,
            owner,
            work_ns: work,
            entities,
        }
    }

    #[test]
    fn split_candidate_uses_per_entity_load() {
        // 同じ 4000e どうしで 3 倍重い → 分割候補
        let samples = [s_e(1, nid(1), 300, 4000), s_e(2, nid(2), 100, 4000)];
        assert_eq!(split_candidate(&samples, 1.8), Some(1));
        // エンティティ数が 2 倍でも負荷が 2 倍なら per-entity は同じ → 分割しない
        let samples = [s_e(1, nid(1), 200, 8000), s_e(2, nid(2), 100, 4000)];
        assert_eq!(split_candidate(&samples, 1.8), None);
        // 1 チャンクだけなら分割の相手がいない
        let samples = [s(1, nid(1), 100)];
        assert_eq!(split_candidate(&samples, 1.8), None);
    }

    #[test]
    fn merge_candidate_waits_for_pair_to_cool() {
        // 分割直後: hot 半分 (2000e/150)、cool 半分 (2000e/30)、他 (4000e/100)
        // pair の per-entity = 180/4000 = 0.045、他 = 0.025 → 1.8 倍 → まだ統合しない
        let samples = [
            s_e(1, nid(1), 150, 2000),
            s_e(3, nid(2), 30, 2000),
            s_e(2, nid(2), 100, 4000),
        ];
        assert!(!merge_candidate(1, 3, &samples, 1.25));
        // 冷却後: 40 と 30 → pair 70/4000 = 0.0175 vs 他 0.025 → 0.7 倍 → 統合する
        let samples = [
            s_e(1, nid(1), 40, 2000),
            s_e(3, nid(2), 30, 2000),
            s_e(2, nid(2), 100, 4000),
        ];
        assert!(merge_candidate(1, 3, &samples, 1.25));
        // 対象チャンクや他チャンクが無ければ判定しない
        let only_pair = [s_e(1, nid(1), 40, 2000), s_e(3, nid(2), 30, 2000)];
        assert!(!merge_candidate(1, 3, &only_pair, 1.25));
    }

    #[test]
    fn resize_cooldown_blocks_repeat_until_elapsed() {
        let mut cd = ResizeCooldown::new(1_000);
        assert!(cd.allows(1, 0));
        cd.mark(&[1, 3], 100);
        assert!(!cd.allows(1, 500), "クールダウン中");
        assert!(!cd.allows(3, 500));
        assert!(cd.allows(1, 1_100), "経過後は許可");
        assert!(cd.allows(2, 0), "触っていないチャンクは常に許可");
    }

    fn bounds_map(entries: &[(u64, [f64; 3], [f64; 3])]) -> HashMap<ChunkId, Bounds> {
        entries
            .iter()
            .map(|(c, min, max)| (*c, Bounds { min: *min, max: *max }))
            .collect()
    }

    fn owners_map(entries: &[(u64, NodeId)]) -> HashMap<ChunkId, NodeId> {
        entries.iter().copied().collect()
    }

    fn policy() -> RebalancePolicy {
        RebalancePolicy {
            migrate_threshold: 1.6,
            split_factor: 1.6,
            merge_factor: 1.25,
            min_split_entities: 100,
            min_split_span: 40.0,
            cooldown_ns: 1_000,
        }
    }

    #[test]
    fn controller_splits_on_longest_axis_then_cools_down() {
        let mut ctl = RebalanceController::new(policy(), 3);
        let samples = [
            s_e(1, nid(1), 300, 4000),
            s_e(2, nid(2), 100, 4000),
        ];
        // x が最も長い（90 vs 60）→ 中央 x=45 で分割、新しい ID は 3
        let bounds = bounds_map(&[
            (1, [0.0, 0.0, 0.0], [90.0, 60.0, 60.0]),
            (2, [90.0, 0.0, 0.0], [180.0, 60.0, 60.0]),
        ]);
        let owners = owners_map(&[(1, nid(1)), (2, nid(2))]);
        let act = ctl.decide(0, &samples, &bounds, &owners).unwrap();
        assert_eq!(
            act,
            RebalanceAction::Split {
                chunk: 1,
                new_chunk: 3,
                owner: nid(1),
                axis: 0,
                coord: 45.0,
            }
        );
        ctl.applied(&act, 0);
        assert_eq!(ctl.pairs(), &[(1, 3)]);
        assert_eq!(ctl.next_chunk_id(), 4);

        // 分割直後はクールダウンで同じチャンクを再分割しない
        // （ただし負荷の不均衡が大きければ移譲は出る）
        let bounds2 = bounds_map(&[
            (1, [0.0, 0.0, 0.0], [45.0, 60.0, 60.0]),
            (3, [45.0, 0.0, 0.0], [90.0, 60.0, 60.0]),
            (2, [90.0, 0.0, 0.0], [180.0, 60.0, 60.0]),
        ]);
        let owners2 = owners_map(&[(1, nid(1)), (3, nid(1)), (2, nid(2))]);
        // 更に偏らせても split は返らず、移譲だけになる
        let skewed = [
            s_e(1, nid(1), 1000, 4000),
            s_e(3, nid(1), 10, 2000),
            s_e(2, nid(2), 100, 4000),
        ];
        match ctl.decide(500, &skewed, &bounds2, &owners2) {
            Some(RebalanceAction::Migrate { chunk, .. }) => assert_eq!(chunk, 3),
            other => panic!("expected Migrate, got {other:?}"),
        }

        // クールダウン経過後は再び分割できる
        let acted = ctl.decide(1_000, &skewed, &bounds2, &owners2);
        assert!(matches!(acted, Some(RebalanceAction::Split { .. })));
    }

    #[test]
    fn controller_merges_pair_after_cooldown_and_picks_less_loaded_node() {
        let mut ctl = RebalanceController::new(policy(), 3);
        let bounds = bounds_map(&[
            (1, [0.0, 0.0, 0.0], [90.0, 60.0, 60.0]),
            (2, [90.0, 0.0, 0.0], [180.0, 60.0, 60.0]),
        ]);
        // 分割を記録
        let split = RebalanceAction::Split {
            chunk: 1,
            new_chunk: 3,
            owner: nid(1),
            axis: 0,
            coord: 45.0,
        };
        ctl.applied(&split, 0);
        // 兄弟 C3 は C1 と別ノード（B）にある想定。C1 のノード A がチャンク 1 つ、
        // B が 2 つなので統合先は A。
        let samples = [
            s_e(1, nid(1), 40, 2000),
            s_e(3, nid(2), 30, 2000),
            s_e(2, nid(2), 100, 4000),
        ];
        let owners = owners_map(&[(1, nid(1)), (3, nid(2)), (2, nid(2))]);
        // クールダウン中は統合せず、移譲判定に落ちる（ここでは均衡なので None）
        let balanced = [
            s_e(1, nid(1), 100, 2000),
            s_e(3, nid(2), 100, 2000),
            s_e(2, nid(2), 100, 4000),
        ];
        assert_eq!(ctl.decide(500, &balanced, &bounds, &owners), None);
        // クールダウン経過 + 冷却で統合
        let act = ctl.decide(1_000, &samples, &bounds, &owners).unwrap();
        assert_eq!(
            act,
            RebalanceAction::Merge {
                keep: 1,
                absorb: 3,
                target: nid(1),
            }
        );
        ctl.applied(&act, 1_000);
        assert!(ctl.pairs().is_empty(), "統合した組は候補から消える");
        // 統合後は同じ負荷でも再統合しない
        let merged = [
            s_e(1, nid(1), 70, 4000),
            s_e(2, nid(2), 100, 4000),
        ];
        let owners = owners_map(&[(1, nid(1)), (2, nid(2))]);
        assert_eq!(ctl.decide(2_000, &merged, &bounds, &owners), None);
    }

    #[test]
    fn controller_respects_min_split_limits_and_smooths_loads() {
        let mut ctl = RebalanceController::new(
            RebalancePolicy {
                min_split_entities: 5000,
                ..policy()
            },
            10,
        );
        let bounds = bounds_map(&[
            (1, [0.0, 0.0, 0.0], [90.0, 60.0, 60.0]),
            (2, [90.0, 0.0, 0.0], [180.0, 60.0, 60.0]),
        ]);
        let owners = owners_map(&[(1, nid(1)), (2, nid(2))]);
        // エンティティ数が足りないので分割されない（移譲にも改善なし → None）
        let samples = [
            s_e(1, nid(1), 300, 4000),
            s_e(2, nid(2), 100, 4000),
        ];
        assert_eq!(ctl.decide(0, &samples, &bounds, &owners), None);

        // smooth: 初回はそのまま、2 回目は平均、消えたチャンクの状態は破棄
        let mut s1 = [s_e(1, nid(1), 100, 1000), s_e(2, nid(2), 50, 1000)];
        ctl.smooth(&mut s1);
        assert_eq!(s1[0].work_ns, 100);
        let mut s2 = [s_e(1, nid(1), 200, 1000), s_e(2, nid(2), 30, 1000)];
        ctl.smooth(&mut s2);
        assert_eq!(s2[0].work_ns, 150, "(100+200)/2");
        assert_eq!(s2[1].work_ns, 40, "(50+30)/2");
        // チャンク 2 が消えてから再登場すると初回扱い（前の状態を残さない）
        let mut s3 = [s_e(1, nid(1), 150, 1000)];
        ctl.smooth(&mut s3);
        let mut s4 = [s_e(1, nid(1), 150, 1000), s_e(2, nid(2), 999, 1000)];
        ctl.smooth(&mut s4);
        assert_eq!(s4[1].work_ns, 999);
    }
}
