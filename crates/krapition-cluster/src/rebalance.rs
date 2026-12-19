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
}
