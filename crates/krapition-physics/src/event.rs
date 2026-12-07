//! Events and deterministic ordering.
//!
//! v0.2 §3: order key is `(event time, hash(event_id))`. The hash must be a
//! pure function of the ID (never a per-process random seed), otherwise two
//! nodes replaying the same log would diverge.

/// Opaque event identifier assigned by the producing chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct EventId(pub u64);

/// Minimal Phase 0 event set. `Force` carries an impulse applied instantly;
/// continuous effects (gravity) are integrated by [`crate::Chunk::advance_to`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum EventKind {
    /// Instantaneous impulse (kg·m/s) applied to one entity.
    Force {
        entity: krapition_ecs::EntityId,
        impulse: [f32; 3],
    },
    /// Marker event: advances time with no other effect.
    Nop,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Event {
    /// Simulation time. Must be finite; NaN/infinite is rejected at push.
    pub time: f64,
    pub id: EventId,
    pub kind: EventKind,
}

/// Deterministic 64-bit hash of an event ID (splitmix64 finalizer).
/// Same input -> same output on every platform and every run.
pub fn hash_event_id(id: u64) -> u64 {
    let mut z = id.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_is_stable_and_spreads() {
        // golden values pin the algorithm (computed once, must never change)
        assert_eq!(hash_event_id(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(hash_event_id(1), 0x910A_2DEC_8902_5CC1);
        assert_eq!(hash_event_id(u64::MAX), 0xE4D9_7177_1B65_2C20);
        assert_ne!(hash_event_id(2), hash_event_id(3));
    }
}
