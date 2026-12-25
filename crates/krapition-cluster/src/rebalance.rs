//! 負荷に基づくチャンク再配置（担当変更）の決定。
//!
//! ノードは [`Node::take_chunk_loads`] でチャンクごとの実時間負荷を取り出し、
//! 全ノード分のサンプルを [`decide`] に渡す。決定は純粋関数なので、
//! 負荷の運搬方法（アプリからの集約、将来のゴシップ等）は呼び出し側が選べる。
//!
//! 方針:
//! * 不均衡度（最熱ノード合計 / 最冷ノード合計）が `threshold` 未満なら動かない
//! * 最熱ノードの各チャンクを最冷ノードへ移した時の不均衡度を全通り計算し、
//!   最小になるものを選ぶ（重い_CHUNK を必ず動かすとは限らない:
//!   ホットな1チャンクだけが重い時は動かしても悪化するため、軽い側を移す）
//! * 移後の不均衡度が現在より5%以上改善しないなら何もしない
//!   （均一な負荷でのピングポングを防ぐ）
//! * 単一チャンクしか持たないノードからは動かせない（分割はサイズ変更の仕事）
//!
//! サイズ変更（動的リサイズ）の判断も同じサンプルから導く:
//! * [`split_candidate`]: 最熱チャンクが他の平均より `factor` 倍以上重い時に分割
//! * [`merge_candidate`]: 分割で生まれた兄弟チャンクの平均が他の最大の `factor` 倍
//!   以下の時に統合（分割とは別の閾値＝ヒステリシス）
//! * [`ResizeCooldown`]: 同じチャンクの再変更を一定時間禁止するクールダウン

use crate::node_id::NodeId;
use krapition_protocol::ChunkId;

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

/// 負荷サンプルから移譲先を決める。
///
/// 戻り値: `(移すチャンク, 現在の所有者, 移す先)`。
/// 動くべきでなければ `None`。
pub fn decide(samples: &[LoadSample], threshold: f32) -> Option<(ChunkId, NodeId, NodeId)> {
    let mut totals: std::collections::HashMap<NodeId, u64> = std::collections::HashMap::new();
    for s in samples {
        *totals.entry(s.owner).or_insert(0) += s.work_ns;
    }
    if totals.len() < 2 {
        return None;
    }
    let mut nodes: Vec<(NodeId, u64)> = totals.into_iter().collect();
    // 負荷降順。同値は決定が揺れないようノードIDで安定化
    nodes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0 .0.cmp(&b.0 .0)));
    let (hot_id, hot) = nodes[0];
    let (cold_id, cold) = nodes[nodes.len() - 1];
    if hot == 0 || hot_id == cold_id {
        return None;
    }
    let pre = if cold == 0 {
        f32::INFINITY
    } else {
        hot as f32 / cold as f32
    };
    if pre < threshold {
        return None;
    }
    // 最熱ノードの各チャンクを移した場合の不均衡度を評価
    let mut best: Option<(ChunkId, f32)> = None;
    for s in samples.iter().filter(|s| s.owner == hot_id && s.work_ns > 0) {
        let a2 = hot - s.work_ns;
        let b2 = cold + s.work_ns;
        let post = if a2.min(b2) == 0 {
            f32::INFINITY
        } else {
            a2.max(b2) as f32 / a2.min(b2) as f32
        };
        if best.map(|(_, p)| post < p).unwrap_or(true) {
            best = Some((s.chunk, post));
        }
    }
    let (chunk, post) = best?;
    // 5% 以上の改善が必要（ピングポング防止）
    if post < pre * 0.95 {
        Some((chunk, hot_id, cold_id))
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
}
