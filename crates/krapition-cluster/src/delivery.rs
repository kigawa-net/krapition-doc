//! クライアント配信の間引き（MMO 向け、v0.2 §10・docs/delivery-v0.2.md）。
//!
//! クライアントは [`krapition_protocol::ViewpointPayload`] で視点位置だけを
//! 送り、チャンク所有ノードが視点からチャンク境界までの距離で near / mid / far
//! の帯域に分ける。送信頻度は near 毎ラウンド、mid 3 ラウンドに 1 回、far 10
//! ラウンドに 1 回（チャンク ID で位相を分散）。各 [`ClientSnapshotPayload`] は
//! その時点のチャンク全集合なので、欠落しても次回で自己治癒する。
//!
//! サーバ側の配信実行は
//! [`crate::node::Node::deliver_client_snapshots`]、集計は
//! [`crate::node::Node::delivery_stats`] で取得する。

use krapition_physics::krapition_ecs::World;
use krapition_protocol::{ChunkId, GhostEntity};
use krapition_region::Bounds;

/// near 帯域の上限距離（m）。相互作用半径・cm 精度が必要な範囲。
pub const NEAR_MAX_METERS: f64 = 30.0;
/// mid 帯域の上限距離（m）。viewer の視程（100m）まで。
pub const FAR_MIN_METERS: f64 = 100.0;

/// 視点からの距離帯。数値は `ClientSnapshotPayload::tier` に対応する。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DeliveryTier {
    Near = 0,
    Mid = 1,
    Far = 2,
}

impl DeliveryTier {
    /// 送信間隔（ラウンド数）。near は毎ラウンド。
    pub fn stagger(self) -> u64 {
        match self {
            DeliveryTier::Near => 1,
            DeliveryTier::Mid => 3,
            DeliveryTier::Far => 10,
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            DeliveryTier::Near => "near",
            DeliveryTier::Mid => "mid",
            DeliveryTier::Far => "far",
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(DeliveryTier::Near),
            1 => Some(DeliveryTier::Mid),
            2 => Some(DeliveryTier::Far),
            _ => None,
        }
    }
}

/// 点 `p` から AABB `bounds` までのユークリッド距離（内側なら 0）。
pub fn distance_to_bounds(p: [f64; 3], bounds: &Bounds) -> f64 {
    let mut d2 = 0.0f64;
    for i in 0..3 {
        let d = if p[i] < bounds.min[i] {
            bounds.min[i] - p[i]
        } else if p[i] > bounds.max[i] {
            p[i] - bounds.max[i]
        } else {
            0.0
        };
        d2 += d * d;
    }
    d2.sqrt()
}

/// 距離から帯域を決める（≤30m near、≤100m mid、>100m far）。
pub fn tier_for_distance(distance: f64) -> DeliveryTier {
    if distance <= NEAR_MAX_METERS {
        DeliveryTier::Near
    } else if distance <= FAR_MIN_METERS {
        DeliveryTier::Mid
    } else {
        DeliveryTier::Far
    }
}

/// `round` で帯域 `tier` のチャンク `chunk` を送るか。
/// 位相をチャンク ID でずらし、同じ帯域のチャンク送信が毎回同じラウンドに
/// 集中しないようにする。
pub fn send_due(tier: DeliveryTier, round: u64, chunk: ChunkId) -> bool {
    let s = tier.stagger();
    s == 1 || round % s == chunk % s
}

/// チャンク内の全生存エンティティをクライアント配信用の射影にする
/// （境界 ghost と同じ `GhostEntity` 形式、ID 昇順）。
pub fn snapshot_entities(world: &World, time: f64) -> Vec<GhostEntity> {
    let pos = world.col_pos();
    let vel = world.col_vel();
    let rad = world.col_radius();
    let inv = world.col_inv_mass();
    let rest = world.col_restitution();
    let alive = world.col_alive();
    let mut out = Vec::new();
    for slot in 0..world.slot_count() {
        if !alive[slot] {
            continue;
        }
        out.push(GhostEntity {
            id: world.id_at(slot),
            position: pos[slot],
            velocity: vel[slot],
            radius: rad[slot],
            inverse_mass: inv[slot],
            restitution: rest[slot],
            time,
        });
    }
    out.sort_by_key(|g| g.id.0);
    out
}

/// クライアント配信の集計（Prometheus 出力の元データ）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeliveryStats {
    /// `deliver_client_snapshots` の呼び出し回数。
    pub rounds: u64,
    /// 帯域別の送信バッチ数 [near, mid, far]。
    pub sent: [u64; 3],
    /// 帯域別の送信しなかった判定数（間引き）。
    pub skipped: [u64; 3],
    /// 帯域別の送信バイト数（4B 長 + 64B ヘッダ + payload のフレーム長）。
    pub bytes: [u64; 3],
    /// 帯域別の送信エンティティ数。
    pub entities: [u64; 3],
}

impl DeliveryStats {
    pub fn sent_for(&self, tier: DeliveryTier) -> u64 {
        self.sent[tier.index()]
    }

    pub fn bytes_for(&self, tier: DeliveryTier) -> u64 {
        self.bytes[tier.index()]
    }

    pub fn skipped_for(&self, tier: DeliveryTier) -> u64 {
        self.skipped[tier.index()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(x0: f64, x1: f64) -> Bounds {
        Bounds {
            min: [x0, 0.0, 0.0],
            max: [x1, 10.0, 10.0],
        }
    }

    #[test]
    fn distance_and_tier_boundaries() {
        let b = bounds(0.0, 10.0);
        assert_eq!(distance_to_bounds([5.0, 5.0, 5.0], &b), 0.0);
        assert!((distance_to_bounds([40.0, 5.0, 5.0], &b) - 30.0).abs() < 1e-12);
        // corner: outside on two axes
        let d = distance_to_bounds([13.0, 14.0, 5.0], &b);
        assert!((d - 5.0).abs() < 1e-12, "3-4-5 triangle");
        assert_eq!(tier_for_distance(0.0), DeliveryTier::Near);
        assert_eq!(tier_for_distance(30.0), DeliveryTier::Near);
        assert_eq!(tier_for_distance(30.001), DeliveryTier::Mid);
        assert_eq!(tier_for_distance(100.0), DeliveryTier::Mid);
        assert_eq!(tier_for_distance(100.001), DeliveryTier::Far);
        assert_eq!(DeliveryTier::from_u8(2), Some(DeliveryTier::Far));
        assert_eq!(DeliveryTier::from_u8(9), None);
    }

    #[test]
    fn send_due_thins_by_tier_and_spreads_phase() {
        assert!(send_due(DeliveryTier::Near, 0, 1));
        assert!(send_due(DeliveryTier::Near, 7, 42));
        // mid: 3 ラウンドに 1 回、chunk 1 は round % 3 == 1
        let mid: Vec<u64> = (0..9)
            .filter(|&r| send_due(DeliveryTier::Mid, r, 1))
            .collect();
        assert_eq!(mid, vec![1, 4, 7]);
        // chunk 2 は別の位相
        let mid2: Vec<u64> = (0..9)
            .filter(|&r| send_due(DeliveryTier::Mid, r, 2))
            .collect();
        assert_eq!(mid2, vec![2, 5, 8]);
        // far: 10 ラウンドに 1 回
        let far: Vec<u64> = (0..25)
            .filter(|&r| send_due(DeliveryTier::Far, r, 3))
            .collect();
        assert_eq!(far, vec![3, 13, 23]);
        // 帯域ごとの名目係数 1/1, 1/3, 1/10
        assert_eq!(DeliveryTier::Near.stagger(), 1);
        assert_eq!(DeliveryTier::Mid.stagger(), 3);
        assert_eq!(DeliveryTier::Far.stagger(), 10);
    }

    #[test]
    fn snapshot_entities_is_sorted_and_complete() {
        let mut w = World::new();
        for (i, x) in [9.0, 1.0, 5.0].iter().enumerate() {
            w.spawn(
                krapition_physics::krapition_ecs::EntityId(100 - i as u128),
                krapition_physics::krapition_ecs::Transform {
                    position: [*x, 1.0, 1.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                krapition_physics::krapition_ecs::Velocity {
                    linear: [0.0; 3],
                    angular: [0.0; 3],
                },
                krapition_physics::krapition_ecs::RigidBody {
                    inverse_mass: 1.0,
                    friction: 0.3,
                    restitution: 0.2,
                },
                0.5,
            )
            .unwrap();
        }
        let ents = snapshot_entities(&w, 2.5);
        assert_eq!(ents.len(), 3);
        assert!(ents.windows(2).all(|p| p[0].id.0 < p[1].id.0));
        assert!(ents.iter().all(|e| e.time == 2.5));
    }
}
