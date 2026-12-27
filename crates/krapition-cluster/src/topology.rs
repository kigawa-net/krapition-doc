//! チャンク配置（所有者・境界・隣接）の追跡と再配置アクションの適用。
//!
//! [`crate::rebalance::RebalanceController`] が返す [`RebalanceAction`] を
//! 実際の [`Node`] 群に適用し、境界の移送・隣接リストの張り直しまで行う。
//! アプリ側は [`Topology::insert`] で初期配置を登録し、判定のたびに
//! [`Topology::apply`] を呼べばよい。適用に失敗した（`Ok(false)` / `Err`）場合は
//! 配置を変えないので、コントローラの `applied` も記録しない。

use std::collections::HashMap;
use std::sync::Arc;

use krapition_protocol::ChunkId;
use krapition_region::Bounds;

use crate::boundary::Neighbor;
use crate::node::NodeError;
use crate::node_id::NodeId;
use crate::rebalance::RebalanceAction;
use crate::Node;

const EPS: f64 = 1e-6;

/// 2 つの AABB が面で接しているか（x/y/z のいずれかで境界面が一致し、
/// 残りの軸で正の長さの重なりがある）。
pub fn face_adjacent(a: &Bounds, b: &Bounds) -> bool {
    for axis in 0..3 {
        let touching = (a.max[axis] - b.min[axis]).abs() < EPS
            || (b.max[axis] - a.min[axis]).abs() < EPS;
        if !touching {
            continue;
        }
        let overlap = (0..3).filter(|&o| o != axis).all(|o| {
            a.max[o] > b.min[o] + EPS && b.max[o] > a.min[o] + EPS
        });
        if overlap {
            return true;
        }
    }
    false
}

fn union_bounds(a: Bounds, b: Bounds) -> Bounds {
    Bounds {
        min: [
            a.min[0].min(b.min[0]),
            a.min[1].min(b.min[1]),
            a.min[2].min(b.min[2]),
        ],
        max: [
            a.max[0].max(b.max[0]),
            a.max[1].max(b.max[1]),
            a.max[2].max(b.max[2]),
        ],
    }
}

fn node_for<'a>(nodes: &'a [Arc<Node>], id: NodeId) -> Option<&'a Arc<Node>> {
    nodes.iter().find(|n| n.my_id() == id)
}

/// クラスタ内のチャンク配置の現在値。
#[derive(Default)]
pub struct Topology {
    owners: HashMap<ChunkId, NodeId>,
    bounds: HashMap<ChunkId, Bounds>,
    /// これまでに登録したチャンク ID（統合で消えたものも含む）。
    /// wire のとき、消えたチャンクの古い隣接リストも消すために使う。
    known: Vec<ChunkId>,
}

impl Topology {
    pub fn new() -> Self {
        Self::default()
    }

    /// チャンクを登録する（初期配置・外部からの追加用）。
    /// ノード側の bounds 登録は呼び出し側で行う。
    pub fn insert(&mut self, chunk: ChunkId, owner: NodeId, bounds: Bounds) {
        self.owners.insert(chunk, owner);
        self.bounds.insert(chunk, bounds);
        if !self.known.contains(&chunk) {
            self.known.push(chunk);
        }
    }

    pub fn owners(&self) -> &HashMap<ChunkId, NodeId> {
        &self.owners
    }

    pub fn bounds(&self) -> &HashMap<ChunkId, Bounds> {
        &self.bounds
    }

    pub fn owner_of(&self, chunk: ChunkId) -> Option<NodeId> {
        self.owners.get(&chunk).copied()
    }

    pub fn bounds_of(&self, chunk: ChunkId) -> Option<Bounds> {
        self.bounds.get(&chunk).copied()
    }

    pub fn contains(&self, chunk: ChunkId) -> bool {
        self.owners.contains_key(&chunk)
    }

    /// 現在存在するチャンク ID（順序は登録順）。
    pub fn chunks(&self) -> impl Iterator<Item = ChunkId> + '_ {
        self.known.iter().copied().filter(|c| self.owners.contains_key(c))
    }

    /// `chunk` と面で接する他チャンクの隣接リスト（chunk 順に安定化）。
    pub fn neighbors_of(&self, chunk: ChunkId) -> Vec<Neighbor> {
        let Some(b) = self.bounds.get(&chunk) else {
            return Vec::new();
        };
        let mut list: Vec<Neighbor> = self
            .owners
            .iter()
            .filter(|(&o, _)| o != chunk)
            .filter_map(|(&o, &owner)| {
                let ob = self.bounds.get(&o)?;
                face_adjacent(b, ob).then_some(Neighbor {
                    chunk: o,
                    owner,
                    bounds: *ob,
                })
            })
            .collect();
        list.sort_by_key(|n| n.chunk);
        list
    }

    /// 全ノードの隣接リストを配置どおりに張り直す。所有チャンクには
    /// 現在の隣接を設定し、それ以外（移譲元・統合で消えたチャンク）は空にする。
    pub async fn wire(&self, nodes: &[Arc<Node>]) {
        let lists: HashMap<ChunkId, Vec<Neighbor>> = self
            .owners
            .keys()
            .map(|&c| (c, self.neighbors_of(c)))
            .collect();
        for node in nodes {
            let me = node.my_id();
            for &c in &self.known {
                if self.owners.get(&c) == Some(&me) {
                    let list = lists.get(&c).cloned().unwrap_or_default();
                    node.set_neighbors(c, list).await;
                } else {
                    node.set_neighbors(c, Vec::new()).await;
                }
            }
        }
    }

    /// 再配置アクションをノード群に適用する。
    ///
    /// 戻り値は適用したかどうか。`Ok(false)` は前提条件不一致やノード側の
    /// 拒否で何も変えていないことを表す（コントローラに記録しないこと）。
    pub async fn apply(
        &mut self,
        action: &RebalanceAction,
        nodes: &[Arc<Node>],
    ) -> Result<bool, NodeError> {
        match *action {
            RebalanceAction::Migrate { chunk, from, to } => {
                self.migrate(chunk, from, to, nodes).await
            }
            RebalanceAction::Split {
                chunk,
                new_chunk,
                owner,
                axis,
                coord,
            } => self.split(chunk, new_chunk, owner, axis, coord, nodes).await,
            RebalanceAction::Merge {
                keep,
                absorb,
                target,
            } => {
                // 兄弟が別ノードなら、まず target へ寄せる
                let (Some(&ok), Some(&oa)) =
                    (self.owners.get(&keep), self.owners.get(&absorb))
                else {
                    return Ok(false);
                };
                let moving = if ok != target {
                    Some((keep, ok))
                } else if oa != target {
                    Some((absorb, oa))
                } else {
                    None
                };
                if let Some((m, from)) = moving {
                    if !self.migrate(m, from, target, nodes).await? {
                        return Ok(false);
                    }
                }
                self.merge(keep, absorb, nodes).await
            }
        }
    }

    async fn migrate(
        &mut self,
        chunk: ChunkId,
        from: NodeId,
        to: NodeId,
        nodes: &[Arc<Node>],
    ) -> Result<bool, NodeError> {
        if self.owners.get(&chunk) != Some(&from) {
            return Ok(false);
        }
        let Some(src) = node_for(nodes, from) else {
            return Err(NodeError::InvalidArg(format!(
                "migrate: node {from:?} not provided"
            )));
        };
        if !src.migrate_chunk_to(chunk, to).await? {
            return Ok(false);
        }
        self.owners.insert(chunk, to);
        // 受け側に境界を引き継ぐ（次の分割・統合が target 側で行えるように）
        if let (Some(b), Some(dst)) = (self.bounds.get(&chunk).copied(), node_for(nodes, to)) {
            dst.set_bounds(chunk, b).await;
        }
        self.wire(nodes).await;
        Ok(true)
    }

    async fn split(
        &mut self,
        chunk: ChunkId,
        new_chunk: ChunkId,
        owner: NodeId,
        axis: usize,
        coord: f64,
        nodes: &[Arc<Node>],
    ) -> Result<bool, NodeError> {
        if self.owners.get(&chunk) != Some(&owner) || self.owners.contains_key(&new_chunk) {
            return Ok(false);
        }
        let Some(bnd) = self.bounds.get(&chunk).copied() else {
            return Ok(false);
        };
        let Some(node) = node_for(nodes, owner) else {
            return Err(NodeError::InvalidArg(format!(
                "split: node {owner:?} not provided"
            )));
        };
        node.split_chunk(chunk, new_chunk, axis, coord).await?;
        let mut lo = bnd;
        lo.max[axis] = coord;
        let mut hi = bnd;
        hi.min[axis] = coord;
        self.bounds.insert(chunk, lo);
        self.bounds.insert(new_chunk, hi);
        self.owners.insert(new_chunk, owner);
        if !self.known.contains(&new_chunk) {
            self.known.push(new_chunk);
        }
        self.wire(nodes).await;
        Ok(true)
    }

    async fn merge(
        &mut self,
        keep: ChunkId,
        absorb: ChunkId,
        nodes: &[Arc<Node>],
    ) -> Result<bool, NodeError> {
        let (Some(&ok), Some(&oa)) =
            (self.owners.get(&keep), self.owners.get(&absorb))
        else {
            return Ok(false);
        };
        if ok != oa {
            return Ok(false);
        }
        let (Some(kb), Some(ab)) =
            (self.bounds.get(&keep).copied(), self.bounds.get(&absorb).copied())
        else {
            return Ok(false);
        };
        let Some(node) = node_for(nodes, ok) else {
            return Err(NodeError::InvalidArg(format!(
                "merge: node {ok:?} not provided"
            )));
        };
        node.merge_chunks(keep, absorb).await?;
        self.bounds.insert(keep, union_bounds(kb, ab));
        self.bounds.remove(&absorb);
        self.owners.remove(&absorb);
        self.wire(nodes).await;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(x0: f64, y0: f64, z0: f64, x1: f64, y1: f64, z1: f64) -> Bounds {
        Bounds {
            min: [x0, y0, z0],
            max: [x1, y1, z1],
        }
    }

    #[test]
    fn face_adjacent_requires_touching_plane_and_overlap() {
        let a = b(0.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        // x 面で接する
        assert!(face_adjacent(&a, &b(10.0, 0.0, 0.0, 20.0, 10.0, 10.0)));
        // y 面で接する
        assert!(face_adjacent(&a, &b(0.0, 10.0, 0.0, 10.0, 20.0, 10.0)));
        // 離れている
        assert!(!face_adjacent(&a, &b(10.1, 0.0, 0.0, 20.0, 10.0, 10.0)));
        // 面は一致するが重なりが無い（角で接する）
        assert!(!face_adjacent(&a, &b(10.0, 10.0, 0.0, 20.0, 20.0, 10.0)));
        // 重なっている（面接触ではない）
        assert!(!face_adjacent(&a, &b(5.0, 0.0, 0.0, 15.0, 10.0, 10.0)));
    }

    #[test]
    fn neighbors_of_lists_only_adjacent_chunks_sorted() {
        let n1 = NodeId([1; 32]);
        let n2 = NodeId([2; 32]);
        let mut topo = Topology::new();
        topo.insert(3, n2, b(20.0, 0.0, 0.0, 30.0, 10.0, 10.0));
        topo.insert(1, n1, b(0.0, 0.0, 0.0, 10.0, 10.0, 10.0));
        topo.insert(2, n1, b(10.0, 0.0, 0.0, 20.0, 10.0, 10.0));
        let list = topo.neighbors_of(1);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].chunk, 2);
        assert_eq!(list[0].owner, n1);
        let list3 = topo.neighbors_of(3);
        assert_eq!(list3.len(), 1);
        assert_eq!(list3[0].chunk, 2);
        assert_eq!(list3[0].owner, n1);
        assert_eq!(topo.chunks().collect::<Vec<_>>(), vec![3, 1, 2]);
        assert_eq!(topo.owner_of(2), Some(n1));
        assert_eq!(topo.bounds_of(2), Some(b(10.0, 0.0, 0.0, 20.0, 10.0, 10.0)));
    }
}
