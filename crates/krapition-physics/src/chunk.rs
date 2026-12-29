//! Single-chunk event-driven stepper (Phase 0: one chunk, one node).
//!
//! v0.2 §3: no tick. [`Chunk::step_until`] advances simulation time to a
//! target by draining the [`EventQueue`] in `(time, hash)` order and then
//! integrating forward. [`Chunk::advance_to`] integrates positions with
//! semi-implicit Euler; gravity is a constant acceleration here (uniform
//! gravity, v0.1 P0). The applied-event log carries the `seq` counter that
//! `krapition-cluster` uses as the cross-node sync point (v0.2 §7).

use crate::event::{Event, EventKind};
use crate::queue::EventQueue;
use krapition_ecs::World;

/// One applied event in the chunk's compute log.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AppliedEvent {
    /// Monotonic log position (v0.2 §7 sync point).
    pub seq: u64,
    pub time: f64,
    pub id: u64,
    pub kind: EventKind,
}

/// Restorable chunk state: world + time + log position (v0.2 §6 snapshot).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Snapshot {
    pub time: f64,
    pub seq: u64,
    pub world: World,
    /// Gravity is part of the chunk config so migration restores it.
    pub gravity: [f64; 3],
    /// Hash chain over applied events up to `seq` (trustless delivery,
    /// docs/verifiable-delivery.md). Carried by snapshots so replicas and
    /// migrated chunks share the same history commitment.
    pub history_hash: [u8; 32],
}

#[derive(Debug)]
pub struct Chunk {
    world: World,
    queue: EventQueue,
    time: f64,
    seq: u64,
    gravity: [f64; 3],
    log: Vec<AppliedEvent>,
    /// seq of the newest compacted-away entry (0 = nothing compacted).
    /// `log[i].seq == log_base + i + 1` always holds.
    log_base: u64,
    /// Deterministic hash chain over every applied event (plus genesis and
    /// split markers). See `commit.rs`.
    history_hash: [u8; 32],
}

#[derive(Debug, Clone, PartialEq)]
pub enum StepError {
    TimeWentBackwards { current: f64, target: f64 },
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StepError::TimeWentBackwards { current, target } => {
                write!(f, "cannot advance from {current} to {target}")
            }
        }
    }
}

impl std::error::Error for StepError {}

impl Chunk {
    pub fn new(world: World, gravity: [f64; 3]) -> Self {
        let history_hash = crate::commit::genesis_history_hash(&world, gravity);
        Self {
            world,
            queue: EventQueue::new(),
            time: 0.0,
            seq: 0,
            gravity,
            log: Vec::new(),
            log_base: 0,
            history_hash,
        }
    }

    /// 分割で子チャンクを作る: world と重力を引き継ぎ、時計（time）を元チャンクに揃える。
    /// seq / log は 0 から始まる（新しいチャンクのログは独立）。
    pub fn new_split(parent: &Chunk, world: World) -> Self {
        let history_hash = crate::commit::split_history_hash(
            parent.history_hash,
            parent.seq,
            &world,
            parent.time,
            parent.gravity,
        );
        Self {
            world,
            queue: EventQueue::new(),
            time: parent.time,
            seq: 0,
            gravity: parent.gravity,
            log: Vec::new(),
            log_base: 0,
            history_hash,
        }
    }

    pub fn gravity(&self) -> [f64; 3] {
        self.gravity
    }

    pub fn time(&self) -> f64 {
        self.time
    }
    pub fn seq(&self) -> u64 {
        self.seq
    }
    pub fn world(&self) -> &World {
        &self.world
    }
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }
    pub fn log(&self) -> &[AppliedEvent] {
        &self.log
    }
    /// seq of the newest entry dropped by [`Chunk::compact_log`]
    /// (0 when the log still starts at seq 1).
    pub fn log_base(&self) -> u64 {
        self.log_base
    }

    /// Hash chain over applied events (see `commit.rs`).
    pub fn history_hash(&self) -> [u8; 32] {
        self.history_hash
    }

    /// Canonical commitment to this chunk's full state (see `commit.rs`).
    pub fn state_hash(&self) -> [u8; 32] {
        crate::commit::state_hash(&self.world, self.time, self.seq, self.gravity)
    }

    /// Drop oldest log entries, keeping the newest `keep`. Records
    /// `log_base` so seq-indexed readers can detect the compaction gap.
    /// No-op when the log already fits.
    pub fn compact_log(&mut self, keep: usize) {
        if self.log.len() > keep {
            let drop_n = self.log.len() - keep;
            let base = self.log[drop_n - 1].seq;
            debug_assert!(base > self.log_base);
            self.log.drain(..drop_n);
            self.log_base = base;
        }
    }

    pub fn push_event(&mut self, event: Event) -> Result<(), crate::queue::QueueError> {
        self.queue.push(event)
    }

    /// Integrate all live entities forward to `t` with semi-implicit Euler:
    /// v += a·dt, then x += v_new·dt. One call = one jump; replaying the same
    /// call sequence reproduces bit-identical state.
    pub fn advance_to(&mut self, t: f64) -> Result<(), StepError> {
        if t < self.time {
            return Err(StepError::TimeWentBackwards {
                current: self.time,
                target: t,
            });
        }
        let dt = t - self.time;
        if dt > 0.0 {
            self.world.integrate(dt, self.gravity);
            self.time = t;
        }
        Ok(())
    }

    /// Apply one already-ordered event (also used by replay verification).
    pub(crate) fn apply_event(&mut self, event: Event) {
        let id = event.id.0;
        match &event.kind {
            EventKind::Force { entity, impulse } => {
                if let Some(slot) = self.world.slot_of(*entity) {
                    self.world.apply_impulse(slot, *impulse);
                }
            }
            EventKind::Nop => {}
        }
        self.seq += 1;
        self.history_hash = crate::commit::next_history_hash(
            self.history_hash,
            self.seq,
            event.time,
            id,
            &event.kind,
        );
        self.log.push(AppliedEvent {
            seq: self.seq,
            time: event.time,
            id,
            kind: event.kind,
        });
    }

    /// Drain queued events with `time <= t` in order, then integrate to `t`.
    pub fn step_until(&mut self, t: f64) -> Result<(), StepError> {
        while let Some(next) = self.queue.peek_time() {
            if next > t {
                break;
            }
            let ev = self.queue.pop().expect("peeked event vanished");
            self.advance_to(ev.time)?;
            self.apply_event(ev);
        }
        self.advance_to(t)
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            time: self.time,
            seq: self.seq,
            world: self.world.clone(),
            gravity: self.gravity,
            history_hash: self.history_hash,
        }
    }

    /// Restore a snapshot and truncate the log to the snapshot's seq.
    /// Also restores gravity (migration path); rollback callers observe
    /// the same value they snapshotted, so this is a no-op for them.
    /// Drops any queued events at or before the restored time; the caller
    /// re-queues the corrected event set (rollback + replay protocol).
    pub fn restore(&mut self, snap: &Snapshot) {
        self.time = snap.time;
        self.seq = snap.seq;
        self.world = snap.world.clone();
        self.gravity = snap.gravity;
        self.history_hash = snap.history_hash;
        // Log indexes shift under compaction: log[i].seq == log_base + i + 1.
        let keep = snap.seq.saturating_sub(self.log_base) as usize;
        self.log.truncate(keep.min(self.log.len()));
        // Drop any queued events at or before the restored time; the caller
        // re-queues the corrected event set (rollback + replay protocol).
        let mut kept = EventQueue::new();
        while let Some(ev) = self.queue.pop() {
            if ev.time > snap.time {
                kept.push(ev).expect("restored event must be finite");
            }
        }
        self.queue = kept;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::EventId;
    use krapition_ecs::{EntityId, RigidBody, Transform, Velocity};

    fn genesis() -> World {
        let mut w = World::new();
        w.spawn(
            EntityId(1),
            Transform {
                position: [0.0, 10.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [0.0; 3],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 0.0,
            },
            0.5,
        )
        .unwrap();
        w
    }

    #[test]
    fn free_fall_matches_analytic_single_jump() {
        let mut c = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        c.step_until(1.0).unwrap();
        let p = c.world().col_pos()[0];
        let v = c.world().col_vel()[0];
        // Semi-implicit Euler in one jump: v = -9.81, y = 10 - 9.81.
        assert!((v[1] as f64 - -9.81).abs() < 1e-3, "v = {v:?}");
        assert!((p[1] - (10.0 - 9.81)).abs() < 1e-3, "p = {p:?}");
        assert_eq!(c.time(), 1.0);
    }

    #[test]
    fn same_event_sequence_replays_bit_identical() {
        let mk = || {
            let mut c = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
            c.push_event(Event {
                time: 0.5,
                id: EventId(11),
                kind: EventKind::Force {
                    entity: EntityId(1),
                    impulse: [1.0, 2.0, -0.5],
                },
            })
            .unwrap();
            c.push_event(Event {
                time: 0.2,
                id: EventId(7),
                kind: EventKind::Nop,
            })
            .unwrap();
            c.push_event(Event {
                time: 0.9,
                id: EventId(3),
                kind: EventKind::Force {
                    entity: EntityId(1),
                    impulse: [0.25, 0.0, 1.0],
                },
            })
            .unwrap();
            c
        };
        let mut a = mk();
        let mut b = mk();
        a.step_until(1.0).unwrap();
        b.step_until(1.0).unwrap();
        assert_eq!(a.seq(), 3);
        assert_eq!(a.world().col_pos(), b.world().col_pos());
        assert_eq!(a.world().col_vel(), b.world().col_vel());
    }

    #[test]
    fn force_accumulates_as_impulse() {
        let mut c = Chunk::new(genesis(), [0.0, 0.0, 0.0]);
        c.push_event(Event {
            time: 0.0,
            id: EventId(1),
            kind: EventKind::Force {
                entity: EntityId(1),
                impulse: [3.0, 0.0, 0.0],
            },
        })
        .unwrap();
        c.step_until(0.0).unwrap();
        assert_eq!(c.world().col_vel()[0], [3.0, 0.0, 0.0]);
        assert_eq!(c.seq(), 1);
        assert_eq!(c.log()[0].id, 1);
    }

    #[test]
    fn unknown_entity_force_is_ignored_but_logged() {
        let mut c = Chunk::new(genesis(), [0.0, 0.0, 0.0]);
        c.push_event(Event {
            time: 0.1,
            id: EventId(5),
            kind: EventKind::Force {
                entity: EntityId(999),
                impulse: [3.0, 0.0, 0.0],
            },
        })
        .unwrap();
        c.step_until(0.1).unwrap();
        assert_eq!(c.seq(), 1); // logged even though it hit nothing
        assert_eq!(c.world().col_vel()[0], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn snapshot_restore_then_replay_matches_fresh_run() {
        // Fig.D protocol at single-chunk level: process e2 late by rolling
        // back to the pre-e2 snapshot and replaying e1,e2 in order.
        let e1 = Event {
            time: 0.3,
            id: EventId(1),
            kind: EventKind::Force {
                entity: EntityId(1),
                impulse: [1.0, 0.0, 0.0],
            },
        };
        let e2 = Event {
            time: 0.6,
            id: EventId(2),
            kind: EventKind::Force {
                entity: EntityId(1),
                impulse: [0.0, 2.0, 0.0],
            },
        };
        // Reference: fresh run with both events known upfront.
        let mut reference = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        reference.push_event(e1.clone()).unwrap();
        reference.push_event(e2.clone()).unwrap();
        reference.step_until(1.0).unwrap();

        // Late path: only e1 known at first. Snapshot the genesis state
        // (t=0, before the late event's time), run ahead with e1 only,
        // then roll back and replay the full set when e2 arrives late.
        let mut late = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        let snap = late.snapshot();
        late.push_event(e1.clone()).unwrap();
        late.step_until(0.5).unwrap();
        late.step_until(1.0).unwrap(); // ran ahead without e2
        // Roll back and replay with the full set.
        late.restore(&snap);
        late.push_event(e1).unwrap();
        late.push_event(e2).unwrap();
        late.step_until(1.0).unwrap();

        assert_eq!(late.world().col_pos(), reference.world().col_pos());
        assert_eq!(late.world().col_vel(), reference.world().col_vel());
    }

    #[test]
    fn time_never_goes_backwards() {
        let mut c = Chunk::new(genesis(), [0.0, 0.0, 0.0]);
        c.step_until(1.0).unwrap();
        assert!(c.advance_to(0.5).is_err());
    }

    fn force_at(id: u64, t: f64) -> Event {
        Event {
            time: t,
            id: EventId(id),
            kind: EventKind::Force {
                entity: EntityId(1),
                impulse: [1.0, 0.0, 0.0],
            },
        }
    }

    #[test]
    fn compact_log_keeps_newest_and_records_base() {
        let mut c = Chunk::new(genesis(), [0.0, 0.0, 0.0]);
        for i in 1..=10u64 {
            c.push_event(force_at(i, i as f64 * 0.1)).unwrap();
        }
        c.step_until(2.0).unwrap();
        assert_eq!(c.seq(), 10);
        c.compact_log(4);
        assert_eq!(c.log_base(), 6);
        assert_eq!(c.log().len(), 4);
        assert_eq!(c.log()[0].seq, 7);
        assert_eq!(c.log()[3].seq, 10);
        // No-op when it fits.
        c.compact_log(4);
        assert_eq!(c.log_base(), 6);
        assert_eq!(c.log().len(), 4);
    }

    #[test]
    fn restore_after_compaction_truncates_by_base() {
        let mut c = Chunk::new(genesis(), [0.0, 0.0, 0.0]);
        for i in 1..=10u64 {
            c.push_event(force_at(i, i as f64 * 0.1)).unwrap();
        }
        c.step_until(2.0).unwrap();
        let full = c.snapshot();
        assert_eq!(full.seq, 10);
        c.compact_log(4); // base 6, keeps seqs 7..10.
        // Roll back to the pre-compaction tip: keeps everything.
        c.restore(&full);
        assert_eq!(c.log().len(), 4);
        // A snapshot older than the compaction base clears the log safely.
        let mut c2 = Chunk::new(genesis(), [0.0, 0.0, 0.0]);
        for i in 1..=3u64 {
            c2.push_event(force_at(i, i as f64 * 0.1)).unwrap();
        }
        c2.step_until(1.0).unwrap();
        let old = c2.snapshot();
        assert_eq!(old.seq, 3);
        for i in 4..=10u64 {
            c2.push_event(force_at(i, 1.0 + i as f64 * 0.1)).unwrap();
        }
        c2.step_until(3.0).unwrap();
        c2.compact_log(4); // base 6.
        c2.restore(&old); // seq 3 <= base 6: nothing retained, no panic.
        assert!(c2.log().is_empty());
        assert_eq!(c2.seq(), 3);
    }

    #[test]
    fn new_split_inherits_time_and_gravity() {
        let mut parent = Chunk::new(genesis(), [0.0, -3.0, 0.0]);
        parent.step_until(2.0).unwrap();
        let child = Chunk::new_split(&parent, World::new());
        assert_eq!(child.time(), 2.0);
        assert_eq!(child.gravity(), [0.0, -3.0, 0.0]);
        assert_eq!(child.seq(), 0);
        // 新しいチャンクはそのまま時刻を進められる（dt=0 ではなく前進）
        let mut child = child;
        child.advance_to(2.5).unwrap();
        assert_eq!(child.time(), 2.5);
    }
}
