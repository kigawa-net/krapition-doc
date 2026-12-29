//! Deterministic commitments and replay verification for trustless delivery
//! (`docs/verifiable-delivery.md`).
//!
//! A server never has to be trusted for the *values* it sends:
//! - [`state_hash`] commits to the full chunk state (canonical world bytes,
//!   simulation time, log seq, gravity).
//! - [`Chunk::history_hash`] is a hash chain over every applied event (plus
//!   a marker on split), carried in snapshots so replicas agree on history.
//! - [`verify_replay`] re-simulates `AppliedEvent`s from a base snapshot and
//!   checks that the advertised tip seq/state/history hashes match. Anyone
//!   (a client, another node) can reproduce the transition bit-identically.

use crate::chunk::{AppliedEvent, Chunk, Snapshot, StepError};
use crate::event::{Event, EventId, EventKind};
use krapition_ecs::World;
use sha2::{Digest, Sha256};

pub const STATE_HASH_DOMAIN: &[u8] = b"krapition-state-v1";
pub const HISTORY_GENESIS_DOMAIN: &[u8] = b"krapition-history-v1";
pub const HISTORY_EVENT_DOMAIN: &[u8] = b"krapition-event-v1";
pub const SPLIT_DOMAIN: &[u8] = b"krapition-split-v1";

/// SHA-256 commitment to a complete chunk state: canonical world bytes
/// (alive entities sorted by id, static boxes/bonds sorted, all float bit
/// patterns), simulation time, log seq and gravity.
pub fn state_hash(world: &World, time: f64, seq: u64, gravity: [f64; 3]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(STATE_HASH_DOMAIN);
    h.update(time.to_bits().to_be_bytes());
    h.update(seq.to_be_bytes());
    for g in gravity {
        h.update(g.to_bits().to_be_bytes());
    }
    let mut buf = Vec::new();
    world.write_canonical(&mut buf);
    h.update((buf.len() as u64).to_be_bytes());
    h.update(&buf);
    h.finalize().into()
}

/// Initial history chain value for a fresh chunk (binds the genesis state).
pub(crate) fn genesis_history_hash(world: &World, gravity: [f64; 3]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(HISTORY_GENESIS_DOMAIN);
    h.update(state_hash(world, 0.0, 0, gravity));
    h.finalize().into()
}

/// History chain value for a chunk created by a split: new chunk starts a
/// fresh chain anchored to the parent's history and the child's state.
pub(crate) fn split_history_hash(
    parent_history: [u8; 32],
    parent_seq: u64,
    world: &World,
    time: f64,
    gravity: [f64; 3],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(SPLIT_DOMAIN);
    h.update(parent_history);
    h.update(parent_seq.to_be_bytes());
    h.update(state_hash(world, time, 0, gravity));
    h.finalize().into()
}

/// Extend the history chain with one applied event.
pub(crate) fn next_history_hash(
    prev: [u8; 32],
    seq: u64,
    time: f64,
    id: u64,
    kind: &EventKind,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(HISTORY_EVENT_DOMAIN);
    h.update(prev);
    h.update(seq.to_be_bytes());
    h.update(time.to_bits().to_be_bytes());
    h.update(id.to_be_bytes());
    match kind {
        EventKind::Nop => h.update([0u8]),
        EventKind::Force { entity, impulse } => {
            h.update([1u8]);
            h.update(entity.0.to_be_bytes());
            for v in impulse {
                h.update(v.to_bits().to_be_bytes());
            }
        }
    }
    h.finalize().into()
}

#[derive(Debug, Clone, PartialEq)]
pub enum ReplayError {
    SeqGap { expected: u64, got: u64 },
    TimeBackwards { from: f64, to: f64 },
    NonFiniteTime(f64),
    SeqMismatch { expected: u64, got: u64 },
    StateHashMismatch { expected: [u8; 32], got: [u8; 32] },
    HistoryHashMismatch { expected: [u8; 32], got: [u8; 32] },
}

impl std::fmt::Display for ReplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReplayError::SeqGap { expected, got } => {
                write!(f, "event seq gap: expected {expected}, got {got}")
            }
            ReplayError::TimeBackwards { from, to } => {
                write!(f, "event time goes backwards: {from} -> {to}")
            }
            ReplayError::NonFiniteTime(t) => write!(f, "event time is not finite: {t}"),
            ReplayError::SeqMismatch { expected, got } => {
                write!(f, "tip seq mismatch: expected {expected}, got {got}")
            }
            ReplayError::StateHashMismatch { expected, got } => {
                write!(f, "state hash mismatch: expected {}, got {}", hex(expected), hex(got))
            }
            ReplayError::HistoryHashMismatch { expected, got } => {
                write!(
                    f,
                    "history hash mismatch: expected {}, got {}",
                    hex(expected),
                    hex(got)
                )
            }
        }
    }
}

impl std::error::Error for ReplayError {}

fn hex(b: &[u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn map_step_err(e: StepError) -> ReplayError {
    match e {
        StepError::TimeWentBackwards { current, target } => ReplayError::TimeBackwards {
            from: current,
            to: target,
        },
    }
}

/// Deterministically replay `events` on top of `base` and advance to
/// `tip_time`. Fails if the seq chain has a gap or time goes backwards.
pub fn replay_applied(
    base: &Snapshot,
    events: &[AppliedEvent],
    tip_time: f64,
) -> Result<Chunk, ReplayError> {
    let mut chunk = Chunk::new(base.world.clone(), base.gravity);
    chunk.restore(base);
    for ev in events {
        let expected = chunk.seq() + 1;
        if ev.seq != expected {
            return Err(ReplayError::SeqGap {
                expected,
                got: ev.seq,
            });
        }
        if !ev.time.is_finite() {
            return Err(ReplayError::NonFiniteTime(ev.time));
        }
        chunk.advance_to(ev.time).map_err(map_step_err)?;
        let event = Event {
            time: ev.time,
            id: EventId(ev.id),
            kind: ev.kind.clone(),
        };
        chunk.apply_event(event);
    }
    chunk.advance_to(tip_time).map_err(map_step_err)?;
    Ok(chunk)
}

/// Replay `events` from `base` and check that the resulting chunk matches
/// the advertised tip commitments (verifiable delivery proof).
pub fn verify_replay(
    base: &Snapshot,
    events: &[AppliedEvent],
    tip_time: f64,
    tip_seq: u64,
    tip_state_hash: [u8; 32],
    tip_history_hash: [u8; 32],
) -> Result<(), ReplayError> {
    let chunk = replay_applied(base, events, tip_time)?;
    if chunk.seq() != tip_seq {
        return Err(ReplayError::SeqMismatch {
            expected: tip_seq,
            got: chunk.seq(),
        });
    }
    let state = chunk.state_hash();
    if state != tip_state_hash {
        return Err(ReplayError::StateHashMismatch {
            expected: tip_state_hash,
            got: state,
        });
    }
    let history = chunk.history_hash();
    if history != tip_history_hash {
        return Err(ReplayError::HistoryHashMismatch {
            expected: tip_history_hash,
            got: history,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::quantize_time;
    use krapition_ecs::{EntityId, RigidBody, Transform, Velocity};

    fn genesis() -> World {
        let mut w = World::new();
        w.spawn(
            EntityId(1),
            Transform { position: [0.0, 10.0, 0.0], rotation: [0.0, 0.0, 0.0, 1.0] },
            Velocity { linear: [0.0; 3], angular: [0.0; 3] },
            RigidBody { inverse_mass: 1.0, friction: 0.0, restitution: 0.0 },
            0.5,
        )
        .unwrap();
        w
    }

    #[test]
    fn state_hash_pins_state_and_ignores_slot_order() {
        let w = genesis();
        let h1 = state_hash(&w, 1.0, 2, [0.0, -9.81, 0.0]);
        let h2 = state_hash(&w, 1.0, 2, [0.0, -9.81, 0.0]);
        assert_eq!(h1, h2);
        assert_ne!(h1, state_hash(&w, 1.001, 2, [0.0, -9.81, 0.0]));
        assert_ne!(h1, state_hash(&w, 1.0, 3, [0.0, -9.81, 0.0]));
        let mut w2 = w.clone();
        w2.set_pos(EntityId(1), [0.01, 10.0, 0.0]);
        assert_ne!(h1, state_hash(&w2, 1.0, 2, [0.0, -9.81, 0.0]));
    }

    #[test]
    fn replay_from_base_matches_original_bit_identically() {
        let mut c = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        c.push_event(Event {
            time: 0.3,
            id: EventId(11),
            kind: EventKind::Force { entity: EntityId(1), impulse: [1.0, 2.0, -0.5] },
        })
        .unwrap();
        c.push_event(Event {
            time: 0.6,
            id: EventId(4),
            kind: EventKind::Nop,
        })
        .unwrap();
        c.step_until(1.0).unwrap();
        let base = Chunk::new(genesis(), [0.0, -9.81, 0.0]).snapshot();
        let events = c.log().to_vec();
        assert!(events.iter().all(|e| e.time == quantize_time(e.time)));
        let state = c.state_hash();
        let history = c.history_hash();
        verify_replay(&base, &events, 1.0, c.seq(), state, history).expect("valid replay");

        // Tampering with one event breaks the history/state check.
        let mut bad = events.clone();
        bad[0].kind = EventKind::Force { entity: EntityId(1), impulse: [9.0, 0.0, 0.0] };
        let err = verify_replay(&base, &bad, 1.0, c.seq(), state, history).unwrap_err();
        assert!(matches!(err, ReplayError::HistoryHashMismatch { .. } | ReplayError::StateHashMismatch { .. }));
    }

    #[test]
    fn replay_rejects_seq_gaps_and_time_regression() {
        let mut c = Chunk::new(genesis(), [0.0, 0.0, 0.0]);
        for i in 1..=3u64 {
            c.push_event(Event {
                time: i as f64 * 0.1,
                id: EventId(i),
                kind: EventKind::Nop,
            })
            .unwrap();
        }
        c.step_until(1.0).unwrap();
        let base = Chunk::new(genesis(), [0.0, 0.0, 0.0]).snapshot();
        let mut events = c.log().to_vec();
        events.remove(1);
        let err = replay_applied(&base, &events, 1.0).unwrap_err();
        assert!(matches!(err, ReplayError::SeqGap { .. }));
        let err = replay_applied(&base, c.log(), 0.05).unwrap_err();
        assert!(matches!(err, ReplayError::TimeBackwards { .. }));
    }

    #[test]
    fn snapshot_restore_preserves_history_hash() {
        let mut c = Chunk::new(genesis(), [0.0, 0.0, 0.0]);
        c.push_event(Event { time: 0.1, id: EventId(1), kind: EventKind::Nop }).unwrap();
        c.step_until(0.2).unwrap();
        let snap = c.snapshot();
        let h = c.history_hash();
        assert_eq!(snap.history_hash, h);
        c.push_event(Event { time: 0.3, id: EventId(2), kind: EventKind::Nop }).unwrap();
        c.step_until(0.4).unwrap();
        assert_ne!(c.history_hash(), h);
        c.restore(&snap);
        assert_eq!(c.history_hash(), h);
        assert_eq!(c.snapshot().history_hash, snap.history_hash);
    }
}
