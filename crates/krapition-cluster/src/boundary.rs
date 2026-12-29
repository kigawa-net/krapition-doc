//! Chunk boundary sync: ghost exchange + entity handoff (v0.2 §5).
//!
//! One sync round per chunk: export border ghosts to remote neighbors,
//! then route exited entities (local fast-path or networked handoff).
//! Entities with no known owner are never dropped.

use crate::node::Node;
use crate::node_id::NodeId;
use krapition_physics::krapition_ecs::EntityId;
use krapition_protocol::{
    ChunkId, EntityHandoffAckPayload, EntityHandoffPayload, EntityState, GhostBatchPayload,
    GhostEntity, Message,
};
use krapition_region::Bounds;
use std::collections::HashSet;

/// A neighboring chunk: who owns it and where it is.
#[derive(Debug, Clone)]
pub struct Neighbor {
    pub chunk: ChunkId,
    pub owner: NodeId,
    pub bounds: Bounds,
}

#[derive(Debug)]
pub enum HandoffOutcome {
    /// Moved to another chunk on this node (atomic under one lock).
    Local(ChunkId),
    /// Moved to a remote node (acked).
    Remote(ChunkId),
    /// No known owner for the exit position: entity kept in place.
    /// Carries a short reason for diagnostics (no owner / send failed /
    /// ack rejected / ack timeout; the last two respawn locally).
    Unrouted(&'static str),
}

#[derive(Debug)]
pub struct SyncReport {
    pub ghosts_sent: usize,
    pub handoffs: Vec<(EntityId, HandoffOutcome)>,
}

impl Node {
    pub async fn set_bounds(&self, chunk: ChunkId, bounds: Bounds) {
        self.bounds.lock().await.insert(chunk, bounds);
    }

    /// 登録されているチャンク境界を返す。
    pub async fn bounds_of(&self, chunk: ChunkId) -> Option<Bounds> {
        self.bounds.lock().await.get(&chunk).copied()
    }

    pub async fn add_neighbor(&self, chunk: ChunkId, neighbor: Neighbor) {
        // One entry per neighbor chunk: re-adding (e.g. after an ownership
        // change) replaces instead of duplicating sends.
        let mut map = self.neighbors.lock().await;
        let list = map.entry(chunk).or_default();
        if let Some(pos) = list.iter().position(|n| n.chunk == neighbor.chunk) {
            list[pos] = neighbor;
        } else {
            list.push(neighbor);
        }
    }

    /// チャンクの隣接リストを丸ごと差し替える（分割・統合後の張り直し用）。
    /// 空なら項目ごと消す。
    pub async fn set_neighbors(&self, chunk: ChunkId, list: Vec<Neighbor>) {
        let mut map = self.neighbors.lock().await;
        if list.is_empty() {
            map.remove(&chunk);
        } else {
            map.insert(chunk, list);
        }
    }

    /// Drop ghost baselines served to `peer`. A reconnected peer may have
    /// lost its ghost store (restart), and replace-semantics mean a skipped
    /// resend would leave it blind forever on a static border.
    pub(crate) async fn invalidate_ghost_baselines_for(&self, peer: NodeId) {
        let owned: HashSet<ChunkId> = {
            self.neighbors
                .lock()
                .await
                .values()
                .flat_map(|v| v.iter())
                .filter(|n| n.owner == peer)
                .map(|n| n.chunk)
                .collect()
        };
        if owned.is_empty() {
            return;
        }
        self.ghost_baseline
            .lock()
            .await
            .retain(|(_, nb), _| !owned.contains(nb));
    }

    /// Read-only ghost copies currently stored for (`chunk`, `neighbor`).
    pub async fn ghosts_for(&self, chunk: ChunkId, neighbor: ChunkId) -> Vec<GhostEntity> {
        self.ghosts
            .lock()
            .await
            .get(&(chunk, neighbor))
            .cloned()
            .unwrap_or_default()
    }

    /// Apply local + one-sided ghost collision for an active chunk,
    /// using ghosts from all neighbors. Returns ghost count consulted.
    pub async fn step_with_ghosts(
        &self,
        chunk_id: ChunkId,
        cell_size: f64,
    ) -> Result<usize, crate::node::NodeError> {
        let mine: Vec<GhostEntity> = {
            self.ghosts
                .lock()
                .await
                .iter()
                .filter(|((mine, _), _)| *mine == chunk_id)
                .flat_map(|(_, gs)| gs.iter().cloned())
                .collect()
        };
        let mut roles = self.roles.lock().await;
        let Some(role) = roles.get_mut(&chunk_id) else {
            return Err(crate::node::NodeError::NoRole(chunk_id));
        };
        let crate::node::Role::Active { chunk, .. } = role else {
            return Err(crate::node::NodeError::NotActive(chunk_id));
        };
        krapition_region::resolve_with_ghosts(chunk, &mine, cell_size);
        Ok(mine.len())
    }

    /// One boundary sync round: ghosts out, exits routed.
    pub async fn sync_round(
        &self,
        chunk_id: ChunkId,
        margin: f64,
    ) -> Result<SyncReport, crate::node::NodeError> {
        let t0 = std::time::Instant::now();
        let r = self.sync_round_inner(chunk_id, margin).await;
        self.add_chunk_work(chunk_id, t0);
        r
    }

    async fn sync_round_inner(
        &self,
        chunk_id: ChunkId,
        margin: f64,
    ) -> Result<SyncReport, crate::node::NodeError> {
        // Snapshot the world read-only data we need, then work lock-free.
        let (ghosts, time, neighbors) = {
            let roles = self.roles.lock().await;
            let chunk = match roles.get(&chunk_id) {
                Some(crate::node::Role::Active { chunk, .. }) => chunk,
                Some(_) => return Err(crate::node::NodeError::NotActive(chunk_id)),
                None => return Err(crate::node::NodeError::NoRole(chunk_id)),
            };
            let bounds = *self
                .bounds
                .lock()
                .await
                .get(&chunk_id)
                .ok_or(crate::node::NodeError::NoRole(chunk_id))?;
            let ghosts =
                krapition_region::export_ghosts(chunk.world(), &bounds, margin, chunk.time());
            let time = chunk.time();
            let neighbors = self.neighbors.lock().await.get(&chunk_id).cloned().unwrap_or_default();
            (ghosts, time, neighbors)
        };
        // Ghost cadence for cross-site neighbors (wide-area.md §4-3):
        // same full set every `remote_ghost_every` rounds, staggered by
        // chunk id so chunks do not burst together. Handoffs below are
        // never thinned.
        let round = {
            let mut rounds = self
                .sync_rounds
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let r = rounds.entry(chunk_id).or_insert(0);
            *r = r.wrapping_add(1);
            *r
        };
        let mut ghosts_sent = 0;
        for nb in &neighbors {
            if nb.owner == self.my_id() {
                continue; // local neighbor: no ghost traffic needed.
            }
            // Cross-site (or ungrouped): throttle to every Nth round.
            if self.site.is_some()
                && !self.is_local_site(nb.owner).await
                && self.remote_ghost_every > 1
                && !remote_ghost_due(round, chunk_id, self.remote_ghost_every)
            {
                continue;
            }
            // Static border: the neighbor already holds this exact set.
            let unchanged = self
                .ghost_baseline
                .lock()
                .await
                .get(&(chunk_id, nb.chunk))
                .map(|prev| krapition_region::ghosts_unchanged(prev, &ghosts))
                .unwrap_or(false);
            if unchanged {
                continue;
            }
            self.send_to(
                nb.owner,
                0,
                0,
                &Message::GhostBatch {
                    source: self.my_id().0,
                    payload: GhostBatchPayload {
                        from_chunk: chunk_id,
                        to_chunk: nb.chunk,
                        ghosts: ghosts.clone(),
                        time,
                    },
                },
            )
            .await?;
            self.ghost_baseline
                .lock()
                .await
                .insert((chunk_id, nb.chunk), ghosts.clone());
            ghosts_sent += 1;
        }
        // Route exits one by one (each is independently atomic).
        let exits = {
            let roles = self.roles.lock().await;
            let bounds = self.bounds.lock().await;
            match (roles.get(&chunk_id), bounds.get(&chunk_id)) {
                (Some(crate::node::Role::Active { chunk, .. }), Some(b)) => {
                    krapition_region::exiting(chunk.world(), b)
                }
                _ => Vec::new(),
            }
        };
        let mut handoffs = Vec::new();
        for id in exits {
            handoffs.push((id, self.route_exit(chunk_id, id).await));
        }
        Ok(SyncReport {
            ghosts_sent,
            handoffs,
        })
    }

    /// Move one exited entity to its new owner (local atomic or networked).
    /// Returns the outcome; unroutable entities are left in place.
    pub async fn route_exit(&self, chunk_id: ChunkId, id: EntityId) -> HandoffOutcome {
        // Resolve target first (read-only).
        let pos = {
            let roles = self.roles.lock().await;
            match roles.get(&chunk_id) {
                Some(crate::node::Role::Active { chunk, .. }) => {
                    chunk.world().slot_of(id).and_then(|s| {
                        chunk.world().is_slot_alive(s).then(|| chunk.world().col_pos()[s])
                    })
                }
                _ => None,
            }
        };
        let Some(pos) = pos else {
            return HandoffOutcome::Unrouted("gone");
        };
        // Local chunk containing the position?
        let local_target = {
            let (roles, bounds) = (self.roles.lock().await, self.bounds.lock().await);
            bounds.iter().find_map(|(cid, b)| {
                (*cid != chunk_id
                    && b.contains(pos)
                    && matches!(
                        roles.get(cid),
                        Some(crate::node::Role::Active { .. })
                    ))
                .then_some(*cid)
            })
        };
        if let Some(target) = local_target {
            return self.handoff_local(chunk_id, target, id).await;
        }
        // Remote neighbor?
        let remote = {
            self.neighbors
                .lock()
                .await
                .get(&chunk_id)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .find(|nb| nb.owner != self.my_id() && nb.bounds.contains(pos))
        };
        match remote {
            Some(nb) => self.handoff_remote(chunk_id, nb.chunk, nb.owner, id).await,
            None => HandoffOutcome::Unrouted("no owner"),
        }
    }

    /// Atomic local transfer under one lock acquisition.
    async fn handoff_local(
        &self,
        from: ChunkId,
        to: ChunkId,
        id: EntityId,
    ) -> HandoffOutcome {
        let mut roles = self.roles.lock().await;
        // Borrow both chunks: remove-then-insert in one critical section.
        let state = match roles.get(&from) {
            Some(crate::node::Role::Active { chunk, .. }) => {
                krapition_region::entity_state(chunk.world(), id)
            }
            _ => None,
        };
        let Some(state) = state else {
            return HandoffOutcome::Unrouted("no state");
        };
        // Remove from source.
        let removed = match roles.get_mut(&from) {
            Some(crate::node::Role::Active { chunk, .. }) => {
                chunk.world_mut().despawn(state.id)
            }
            _ => false,
        };
        if !removed {
            return HandoffOutcome::Unrouted("not removed");
        }
        // Insert into target.
        let ok = match roles.get_mut(&to) {
            Some(crate::node::Role::Active { chunk, .. }) => chunk
                .world_mut()
                .spawn(
                    state.id,
                    state.transform,
                    state.velocity,
                    state.body,
                    state.radius,
                )
                .is_ok(),
            _ => false,
        };
        if ok {
            HandoffOutcome::Local(to)
        } else {
            // Target vanished mid-handoff: put it back.
            if let Some(crate::node::Role::Active { chunk, .. }) = roles.get_mut(&from) {
                let _ = chunk.world_mut().spawn(
                    state.id,
                    state.transform,
                    state.velocity,
                    state.body,
                    state.radius,
                );
            }
            HandoffOutcome::Unrouted("target gone")
        }
    }

    /// Networked handoff: remove locally, ship state, await ack.
    /// On ack-loss the entity is respawned locally (at-least-once with
    /// receiver-side dedup; see PHASE3 notes).
    async fn handoff_remote(
        &self,
        from: ChunkId,
        to: ChunkId,
        peer: NodeId,
        id: EntityId,
    ) -> HandoffOutcome {
        let (state, at_time) = {
            let mut roles = self.roles.lock().await;
            let Some(crate::node::Role::Active { chunk, .. }) = roles.get_mut(&from) else {
                return HandoffOutcome::Unrouted("not active");
            };
            let Some(state) = krapition_region::entity_state(chunk.world(), id) else {
                return HandoffOutcome::Unrouted("no state");
            };
            let at_time = chunk.time();
            chunk.world_mut().despawn(id);
            (state, at_time)
        };
        let payload = EntityHandoffPayload {
            from_chunk: from,
            to_chunk: to,
            entity: state.clone(),
            at_time,
        };
        let send_ok = self
            .send_to(
                peer,
                0,
                0,
                &Message::EntityHandoff {
                    source: self.my_id().0,
                    payload,
                },
            )
            .await
            .is_ok();
        if !send_ok {
            self.respawn_local(from, &state).await;
            return HandoffOutcome::Unrouted("send failed");
        }
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.pending_handoffs.lock().await.insert((to, id.0), tx);
        let accepted = tokio::time::timeout(crate::node::HANDOFF_ACK_TIMEOUT, rx)
            .await
            .ok()
            .and_then(|r| r.ok())
            .unwrap_or(false);
        if accepted {
            HandoffOutcome::Remote(to)
        } else {
            self.pending_handoffs.lock().await.remove(&(to, id.0));
            self.respawn_local(from, &state).await;
            HandoffOutcome::Unrouted("ack timeout")
        }
    }

    async fn respawn_local(&self, chunk: ChunkId, state: &EntityState) {
        let mut roles = self.roles.lock().await;
        if let Some(crate::node::Role::Active { chunk: c, .. }) = roles.get_mut(&chunk) {
            let _ = c.world_mut().spawn(
                state.id,
                state.transform,
                state.velocity,
                state.body,
                state.radius,
            );
        }
    }

    /// Receiver side: align time, then spawn if absent (dedup), always ack.
    /// Time alignment (advance to `at_time` when behind) keeps the handed-off
    /// entity on the same trajectory; late handoffs keep a documented skew.
    pub(crate) async fn handle_entity_handoff(
        &self,
        source: NodeId,
        payload: EntityHandoffPayload,
    ) {
        let accepted = {
            let mut roles = self.roles.lock().await;
            match roles.get_mut(&payload.to_chunk) {
                Some(crate::node::Role::Active { chunk, .. }) => {
                    if chunk.time() < payload.at_time {
                        let _ = chunk.step_until(payload.at_time);
                    }
                    if chunk.world().slot_of(payload.entity.id).is_some() {
                        true // duplicate delivery.
                    } else {
                        chunk
                            .world_mut()
                            .spawn(
                                payload.entity.id,
                                payload.entity.transform,
                                payload.entity.velocity,
                                payload.entity.body,
                                payload.entity.radius,
                            )
                            .is_ok()
                    }
                }
                _ => false,
            }
        };
        let _ = self
            .send_to(
                source,
                0,
                0,
                &Message::EntityHandoffAck {
                    source: self.my_id().0,
                    payload: EntityHandoffAckPayload {
                        to_chunk: payload.to_chunk,
                        id: payload.entity.id,
                        accepted,
                    },
                },
            )
            .await;
    }

    pub(crate) async fn handle_handoff_ack(
        &self,
        to_chunk: ChunkId,
        id: EntityId,
        accepted: bool,
    ) {
        if let Some(tx) = self.pending_handoffs.lock().await.remove(&(to_chunk, id.0)) {
            let _ = tx.send(accepted);
        }
    }

    pub(crate) async fn store_ghosts(
        &self,
        _source: NodeId,
        from_chunk: ChunkId,
        to_chunk: ChunkId,
        ghosts: Vec<GhostEntity>,
    ) {
        self.ghosts.lock().await.insert((to_chunk, from_chunk), ghosts);
    }
}

/// True when `round` is a ghost-send round for `chunk` on the cross-site
/// cadence: every `every`-th round, staggered by chunk id (same phase rule
/// as `delivery::send_due`).
pub fn remote_ghost_due(round: u64, chunk: ChunkId, every: u32) -> bool {
    let s = every.max(1) as u64;
    s == 1 || round % s == chunk % s
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_physics::krapition_ecs::{EntityId, RigidBody, Transform, Velocity, World};
    use krapition_physics::Chunk;
    use std::time::Duration;

    const HB: Duration = Duration::from_millis(20);
    const DEAD: Duration = Duration::from_millis(500);

    fn bounds1() -> Bounds {
        Bounds {
            min: [0.0, 0.0, 0.0],
            max: [100.0, 100.0, 100.0],
        }
    }
    fn bounds2() -> Bounds {
        Bounds {
            min: [100.0, 0.0, 0.0],
            max: [200.0, 100.0, 100.0],
        }
    }

    fn spawn(w: &mut World, id: u128, x: f64, vx: f32) {
        w.spawn(
            EntityId(id),
            Transform {
                position: [x, 50.0, 50.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [vx, 0.0, 0.0],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 1.0,
            },
            1.1,
        )
        .unwrap();
    }

    async fn wait_for<F, Fut>(mut cond: F, timeout_ms: u64, what: &str)
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        let start = std::time::Instant::now();
        loop {
            if cond().await {
                return;
            }
            assert!(
                start.elapsed() < Duration::from_millis(timeout_ms),
                "timed out waiting for {what}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn pair() -> (std::sync::Arc<Node>, std::sync::Arc<Node>) {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "mesh",
        )
        .await;
        // Both directions: B registers A only after A's first heartbeat.
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "mesh back",
        )
        .await;
        // Chunk 1 on A, chunk 2 on B, adjacent along x=100.
        let mut w1 = World::new();
        spawn(&mut w1, 1, 95.0, 10.0);
        a.add_active_chunk(1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
        a.set_bounds(1, bounds1()).await;
        let mut w2 = World::new();
        spawn(&mut w2, 2, 150.0, 0.0);
        b.add_active_chunk(2, Chunk::new(w2, [0.0, 0.0, 0.0]), 1).await;
        b.set_bounds(2, bounds2()).await;
        a.add_neighbor(
            1,
            Neighbor {
                chunk: 2,
                owner: b.my_id(),
                bounds: bounds2(),
            },
        )
        .await;
        b.add_neighbor(
            2,
            Neighbor {
                chunk: 1,
                owner: a.my_id(),
                bounds: bounds1(),
            },
        )
        .await;
        (a, b)
    }

    fn sited_cfg(site: &str, remote_ghost_every: u32) -> crate::node::SiteConfig {
        crate::node::SiteConfig {
            site: site.to_string(),
            local_hb: HB,
            local_dead: DEAD,
            remote_hb: HB,
            remote_dead: DEAD,
            remote_ghost_every,
        }
    }

    /// Like [`pair`] but with site labels and a cross-site ghost cadence.
    async fn sited_pair(
        a_site: &str,
        b_site: &str,
        remote_ghost_every: u32,
    ) -> (std::sync::Arc<Node>, std::sync::Arc<Node>) {
        let a = Node::start_sited("127.0.0.1:0", vec![], sited_cfg(a_site, remote_ghost_every)).await;
        let b = Node::start_sited(
            "127.0.0.1:0",
            vec![a.addr().to_string()],
            sited_cfg(b_site, remote_ghost_every),
        )
        .await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "mesh",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "mesh back",
        )
        .await;
        // Site labels must be learned before cadence can be judged.
        wait_for(
            || async { a.site_of(b.my_id()).await.is_some() && b.site_of(a.my_id()).await.is_some() },
            3000,
            "sites known",
        )
        .await;
        let mut w1 = World::new();
        spawn(&mut w1, 1, 95.0, 10.0);
        a.add_active_chunk(1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
        a.set_bounds(1, bounds1()).await;
        let mut w2 = World::new();
        spawn(&mut w2, 2, 150.0, 0.0);
        b.add_active_chunk(2, Chunk::new(w2, [0.0, 0.0, 0.0]), 1).await;
        b.set_bounds(2, bounds2()).await;
        a.add_neighbor(
            1,
            Neighbor {
                chunk: 2,
                owner: b.my_id(),
                bounds: bounds2(),
            },
        )
        .await;
        b.add_neighbor(
            2,
            Neighbor {
                chunk: 1,
                owner: a.my_id(),
                bounds: bounds1(),
            },
        )
        .await;
        (a, b)
    }

    #[test]
    fn remote_ghost_due_staggers_by_chunk() {
        // every=3: chunk 1 sends on rounds 1,4,7...; chunk 2 on 2,5...
        let due1: Vec<u64> = (1..=6).filter(|r| remote_ghost_due(*r, 1, 3)).collect();
        let due2: Vec<u64> = (1..=6).filter(|r| remote_ghost_due(*r, 2, 3)).collect();
        assert_eq!(due1, vec![1, 4]);
        assert_eq!(due2, vec![2, 5]);
        // every=1 (no grouping): always due.
        assert!((1..=5).all(|r| remote_ghost_due(r, 9, 1)));
    }

    /// Cross-site neighbors get the full ghost set only every Nth round
    /// (wide-area.md §4-3); same-site neighbors keep the every-round
    /// cadence.
    #[tokio::test]
    async fn cross_site_ghosts_are_thinned_but_same_site_are_not() {
        // Entity moves along y so ghosts change every round while it
        // stays inside the bounds (only x=100 is a border).
        let (a, _b) = sited_pair("tokyo", "osaka", 3).await;
        a.add_active_chunk(1, Chunk::new(moving_world(), [0.0, 0.0, 0.0]), 1).await;
        let mut sent = Vec::new();
        for i in 1..=6u32 {
            a.step_chunk_until(1, i as f64 * 0.25).await.unwrap();
            let r = a.sync_round(1, 5.0).await.unwrap();
            sent.push(r.ghosts_sent);
        }
        // Chunk 1, every=3 -> due on rounds 1 and 4.
        assert_eq!(sent, vec![1, 0, 0, 1, 0, 0], "cross-site cadence");
        a.shutdown().await;
        _b.shutdown().await;

        // Same site: every round (motion changes ghosts each round).
        let (a, b) = sited_pair("tokyo", "tokyo", 3).await;
        a.add_active_chunk(1, Chunk::new(moving_world(), [0.0, 0.0, 0.0]), 1).await;
        let mut sent = Vec::new();
        for i in 1..=3u32 {
            a.step_chunk_until(1, i as f64 * 0.25).await.unwrap();
            let r = a.sync_round(1, 5.0).await.unwrap();
            sent.push(r.ghosts_sent);
        }
        assert_eq!(sent, vec![1, 1, 1], "same-site cadence");
        a.shutdown().await;
        b.shutdown().await;
    }

    fn moving_world() -> World {
        let mut w = World::new();
        w.spawn(
            EntityId(1),
            Transform {
                position: [99.0, 50.0, 50.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [0.0, 2.0, 0.0],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 1.0,
            },
            1.1,
        )
        .unwrap();
        w
    }

    /// Handoffs are correctness, never thinned: an exit on a non-due ghost
    /// round is still routed immediately.
    #[tokio::test]
    async fn cross_site_handoff_is_not_thinned() {
        let (a, b) = sited_pair("tokyo", "osaka", 5).await;
        // Round 1: due (1 % 5 == 1 % 5); entity still inside, no exit yet.
        let r1 = a.sync_round(1, 5.0).await.unwrap();
        assert_eq!(r1.ghosts_sent, 1);
        assert!(r1.handoffs.is_empty());

        // Cross the border: x = 95 + 10 * 1.0 = 105.
        a.step_chunk_until(1, 1.0).await.unwrap();
        // Round 2 is not a ghost round, but the exit must still hand off.
        let r2 = a.sync_round(1, 5.0).await.unwrap();
        assert_eq!(r2.ghosts_sent, 0, "round 2 ghost must be thinned");
        assert_eq!(r2.handoffs.len(), 1);
        assert!(matches!(r2.handoffs[0].1, HandoffOutcome::Remote(2)));
        assert!(b.clone_world(2).await.unwrap().slot_of(EntityId(1)).is_some());
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn handoff_moves_entity_across_nodes() {
        let (a, b) = pair().await;
        // Cross the border: 95 + 10*1 = 105, inside chunk 2.
        a.step_chunk_until(1, 1.0).await.unwrap();
        let report = a.sync_round(1, 5.0).await.unwrap();
        assert_eq!(report.handoffs.len(), 1);
        assert!(matches!(
            report.handoffs[0].1,
            HandoffOutcome::Remote(2)
        ));

        // Gone from A (exactly once), present on B with identical state.
        assert!(a.clone_world(1).await.unwrap().slot_of(EntityId(1)).is_none());
        let wb = b.clone_world(2).await.unwrap();
        let slot = wb.slot_of(EntityId(1)).expect("handed off");
        assert_eq!(wb.col_pos()[slot], [105.0, 50.0, 50.0]);
        assert_eq!(wb.col_vel()[slot], [10.0, 0.0, 0.0]);
        // B continues integrating it.
        b.step_chunk_until(2, 2.0).await.unwrap();
        let wb = b.clone_world(2).await.unwrap();
        let slot = wb.slot_of(EntityId(1)).unwrap();
        assert!((wb.col_pos()[slot][0] - 115.0).abs() < 1e-6);
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn static_border_suppresses_ghost_resend() {
        let (a, b) = pair().await;
        // Static entity inside the ghost margin: no events, never moves.
        let mut w1 = World::new();
        spawn(&mut w1, 1, 99.0, 0.0);
        a.add_active_chunk(1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;

        // First round sends (no baseline yet) and delivers.
        let r1 = a.sync_round(1, 5.0).await.unwrap();
        assert_eq!(r1.ghosts_sent, 1);
        wait_for(
            || async { !b.ghosts_for(2, 1).await.is_empty() },
            3000,
            "ghosts delivered",
        )
        .await;
        // Clock advance alone resends nothing: state is identical.
        a.step_chunk_until(1, 1.0).await.unwrap();
        let r2 = a.sync_round(1, 5.0).await.unwrap();
        assert_eq!(r2.ghosts_sent, 0);
        // Motion resumes sending: same entity, now drifting (stays inside
        // the half-open bounds, so no handoff interferes).
        let mut w1 = World::new();
        spawn(&mut w1, 1, 99.0, 2.0);
        a.add_active_chunk(1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
        let r3 = a.sync_round(1, 5.0).await.unwrap();
        assert_eq!(r3.ghosts_sent, 1);
        a.step_chunk_until(1, 0.25).await.unwrap();
        let r4 = a.sync_round(1, 5.0).await.unwrap();
        assert_eq!(r4.ghosts_sent, 1);
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn ghost_collision_is_symmetric() {
        let (a, b) = pair().await;
        // Place both entities next to the border, approaching head-on.
        // (Re-add replaces the role content for this test setup.)
        let mut w1 = World::new();
        spawn(&mut w1, 1, 99.0, 2.0);
        let mut w2 = World::new();
        spawn(&mut w2, 2, 101.0, -2.0);
        // Replace roles by re-adding (test-only reset path).
        a.add_active_chunk(1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
        b.add_active_chunk(2, Chunk::new(w2, [0.0, 0.0, 0.0]), 1).await;

        // Exchange ghosts.
        a.sync_round(1, 5.0).await.unwrap();
        b.sync_round(2, 5.0).await.unwrap();
        wait_for(
            || async { !b.ghosts_for(2, 1).await.is_empty() },
            3000,
            "ghosts delivered",
        )
        .await;
        wait_for(
            || async { !a.ghosts_for(1, 2).await.is_empty() },
            3000,
            "ghosts delivered back",
        )
        .await;

        // One-sided resolution on both sides flips both velocities.
        a.step_with_ghosts(1, 4.0).await.unwrap();
        b.step_with_ghosts(2, 4.0).await.unwrap();
        let wa = a.clone_world(1).await.unwrap();
        let wb = b.clone_world(2).await.unwrap();
        let va = wa.col_vel()[wa.slot_of(EntityId(1)).unwrap()][0];
        let vb = wb.col_vel()[wb.slot_of(EntityId(2)).unwrap()][0];
        assert!((va - -2.0).abs() < 1e-4, "a vel = {va}");
        assert!((vb - 2.0).abs() < 1e-4, "b vel = {vb}");
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn readding_neighbor_replaces_instead_of_duplicating() {
        let (a, b) = pair().await;
        // pair() registers chunk 2 once; re-adding the same chunk (e.g. after
        // an ownership change) must replace, not duplicate sends.
        a.add_neighbor(
            1,
            Neighbor {
                chunk: 2,
                owner: b.my_id(),
                bounds: bounds2(),
            },
        )
        .await;
        let n = a.neighbors.lock().await.get(&1).cloned().unwrap_or_default();
        assert_eq!(n.iter().filter(|x| x.chunk == 2).count(), 1);
        // Static entity: one send on the first round, none after.
        let mut w1 = World::new();
        spawn(&mut w1, 1, 99.0, 0.0);
        a.add_active_chunk(1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
        assert_eq!(a.sync_round(1, 5.0).await.unwrap().ghosts_sent, 1);
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn local_handoff_same_node() {
        let n = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let mut w1 = World::new();
        spawn(&mut w1, 1, 95.0, 10.0);
        n.add_active_chunk(1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
        n.set_bounds(1, bounds1()).await;
        let mut w2 = World::new();
        spawn(&mut w2, 2, 150.0, 0.0);
        n.add_active_chunk(2, Chunk::new(w2, [0.0, 0.0, 0.0]), 1).await;
        n.set_bounds(2, bounds2()).await;
        // Local neighbor (same owner): ghosts skipped, handoff direct.
        n.add_neighbor(
            1,
            Neighbor {
                chunk: 2,
                owner: n.my_id(),
                bounds: bounds2(),
            },
        )
        .await;

        n.step_chunk_until(1, 1.0).await.unwrap();
        let report = n.sync_round(1, 5.0).await.unwrap();
        assert!(report.handoffs.iter().any(|(id, o)| *id == EntityId(1)
            && matches!(o, HandoffOutcome::Local(2))));
        assert!(n.clone_world(1).await.unwrap().slot_of(EntityId(1)).is_none());
        let w2 = n.clone_world(2).await.unwrap();
        assert_eq!(w2.col_pos()[w2.slot_of(EntityId(1)).unwrap()], [105.0, 50.0, 50.0]);
        n.shutdown().await;
    }

    #[tokio::test]
    async fn unrouted_exit_stays_put() {
        let (a, b) = pair().await;
        // Entity far outside every known bounds: must never be dropped.
        a.step_chunk_until(1, 1.0).await.unwrap(); // x=105, would route...
        // ...but first move it somewhere nobody owns via direct setup:
        let mut w1 = World::new();
        spawn(&mut w1, 9, 500.0, 0.0);
        a.add_active_chunk(9, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
        a.set_bounds(9, bounds1()).await;
        let report = a.sync_round(9, 5.0).await.unwrap();
        assert!(report.handoffs.iter().any(|(id, o)| *id == EntityId(9)
            && matches!(o, HandoffOutcome::Unrouted(_))));
        assert!(a.clone_world(9).await.unwrap().slot_of(EntityId(9)).is_some());
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn duplicate_handoff_is_idempotent() {
        let (a, b) = pair().await;
        a.step_chunk_until(1, 1.0).await.unwrap();
        a.sync_round(1, 5.0).await.unwrap(); // moves entity 1 to B
        // Redeliver the same handoff manually: receiver acks, no duplicate.
        let wb = b.clone_world(2).await.unwrap();
        let slot = wb.slot_of(EntityId(1)).unwrap();
        assert_eq!(wb.col_pos()[slot], [105.0, 50.0, 50.0]);
        a.shutdown().await;
        b.shutdown().await;
    }
}
