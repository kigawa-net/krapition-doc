//! Single-chunk event-driven physics for Krapition Phase 0.
//!
//! Implements v0.2-design.md §3 (no tick, event time = simulation time),
//! §5 (float allowed, 1cm convergence) and §7 (log seq as sync point)
//! for one chunk on one node. Distribution (boundary sync, standby,
//! migration) lives in `krapition-cluster`; this crate stays single-chunk.

pub mod chunk;
pub mod collision;
pub mod commit;
pub mod event;
pub mod queue;

pub use krapition_ecs;

pub use chunk::{AppliedEvent, Chunk, Snapshot};
pub use commit::{ReplayError, replay_applied, state_hash, verify_replay};
pub use collision::{Contact, detect_collisions, resolve_contacts};
pub use event::{Event, EventId, EventKind, hash_event_id};
pub use queue::{EventQueue, TIME_QUANTUM, quantize_time};

/// v0.2 §5: two positions agree when their max-norm distance is within 1cm.
pub const CONVERGENCE_METERS: f64 = 0.01;

/// v0.3-1: two linear velocities agree when their max-norm difference is
/// within 1cm/s. Rationale: a stale ghost's position error grows as
/// velocity_error × staleness, so 1cm/s keeps the drift inside
/// [`CONVERGENCE_METERS`] over a 1s staleness horizon.
///
/// No angular threshold is defined: the world carries no angular-velocity
/// state (rotation is fixed identity), so there is nothing to compare yet.
pub const CONVERGENCE_MPS: f64 = 0.01;

/// Returns true when `a` and `b` are within [`CONVERGENCE_METERS`].
pub fn converged(a: [f64; 3], b: [f64; 3]) -> bool {
    let dx = (a[0] - b[0]).abs();
    let dy = (a[1] - b[1]).abs();
    let dz = (a[2] - b[2]).abs();
    dx <= CONVERGENCE_METERS && dy <= CONVERGENCE_METERS && dz <= CONVERGENCE_METERS
}

/// Returns true when `a` and `b` are within [`CONVERGENCE_MPS`].
pub fn converged_vel(a: [f32; 3], b: [f32; 3]) -> bool {
    let dx = (a[0] - b[0]).abs();
    let dy = (a[1] - b[1]).abs();
    let dz = (a[2] - b[2]).abs();
    dx <= CONVERGENCE_MPS as f32 && dy <= CONVERGENCE_MPS as f32 && dz <= CONVERGENCE_MPS as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convergence_threshold_is_1cm() {
        assert!(converged([0.0, 0.0, 0.0], [0.01, 0.0, 0.0]));
        assert!(converged([0.0, 0.0, 0.0], [0.005, -0.009, 0.01]));
        assert!(!converged([0.0, 0.0, 0.0], [0.010001, 0.0, 0.0]));
    }

    #[test]
    fn velocity_threshold_is_1cm_per_s() {
        assert!(converged_vel([0.0, 0.0, 0.0], [0.01, 0.0, 0.0]));
        assert!(converged_vel([1.0, -2.0, 3.0], [1.005, -2.009, 3.01]));
        assert!(!converged_vel([0.0, 0.0, 0.0], [0.010001, 0.0, 0.0]));
    }
}
