//! Single-chunk event-driven stepper (Phase 0: one chunk, one node).
//!
//! v0.2 §3: no tick. [`Chunk::step_until`] advances simulation time to a
//! target by draining the [`EventQueue`] in `(time, hash)` order and then
//! integrating forward. [`Chunk::advance_to`] integrates positions with
//! semi-implicit Euler; gravity is a constant acceleration here (uniform
//! gravity, v0.1 P0). The applied-event log carries the `seq` counter that
//! later phases use as the cross-node sync point (v0.2 §7).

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
}

#[derive(Debug)]
pub struct Chunk {
    world: World,
    queue: EventQueue,
    time: f64,
    seq: u64,
    gravity: [f64; 3],
    log: Vec<AppliedEvent>,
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
        Self {
            world,
            queue: EventQueue::new(),
            time: 0.0,
            seq: 0,
            gravity,
            log: Vec::new(),
        }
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

    fn apply(&mut self, event: Event) {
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
            self.apply(ev);
        }
        self.advance_to(t)
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            time: self.time,
            seq: self.seq,
            world: self.world.clone(),
            gravity: self.gravity,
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
        self.log.truncate(snap.seq as usize);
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
}
