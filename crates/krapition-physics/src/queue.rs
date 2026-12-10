//! Time-ordered event queue with deterministic tie-breaking.
//!
//! v0.3-2: push times are snapped to a [`TIME_QUANTUM`] grid before ordering.
//! Float paths that differ by less than half a quantum (e.g. accumulated
//! `t += dt` vs `t = n * dt` across nodes) then share one order key, and the
//! hash tiebreak decides deterministically instead of fp noise.

use crate::event::{Event, hash_event_id};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Order-key grid spacing (1 microsecond of simulation time).
pub const TIME_QUANTUM: f64 = 1e-6;

/// Snap `t` to the [`TIME_QUANTUM`] grid. Idempotent: quantizing twice
/// yields the same value, so sender and standby always agree.
pub fn quantize_time(t: f64) -> f64 {
    (t / TIME_QUANTUM).round() * TIME_QUANTUM
}

/// Queue entry ordered by `(time, hash(id))`. `BinaryHeap` is a max-heap,
/// so entries are wrapped in `Reverse` at the use site.
#[derive(Debug, Clone)]
struct QueuedEvent {
    time: f64,
    tiebreak: u64,
    event: Event,
}

impl PartialEq for QueuedEvent {
    fn eq(&self, other: &Self) -> bool {
        self.time == other.time && self.tiebreak == other.tiebreak
    }
}
impl Eq for QueuedEvent {}

impl PartialOrd for QueuedEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueuedEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        self.time
            .total_cmp(&other.time)
            .then_with(|| self.tiebreak.cmp(&other.tiebreak))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueError {
    NonFiniteTime,
}

impl std::fmt::Display for QueueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QueueError::NonFiniteTime => write!(f, "event time must be finite"),
        }
    }
}

impl std::error::Error for QueueError {}

/// Min-time event queue. Popping N events always yields the same order for
/// the same event set, regardless of insertion order.
#[derive(Debug, Default)]
pub struct EventQueue {
    heap: BinaryHeap<Reverse<QueuedEvent>>,
}

impl EventQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, event: Event) -> Result<(), QueueError> {
        if !event.time.is_finite() {
            return Err(QueueError::NonFiniteTime);
        }
        // Order (and later log/replay) on the quantized time so all nodes
        // agree even when their float paths round differently.
        let time = quantize_time(event.time);
        if !time.is_finite() {
            return Err(QueueError::NonFiniteTime);
        }
        let mut event = event;
        event.time = time;
        self.heap.push(Reverse(QueuedEvent {
            time,
            tiebreak: hash_event_id(event.id.0),
            event,
        }));
        Ok(())
    }

    pub fn peek_time(&self) -> Option<f64> {
        self.heap.peek().map(|r| r.0.time)
    }

    pub fn pop(&mut self) -> Option<Event> {
        self.heap.pop().map(|r| r.0.event)
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::{EventId, EventKind};

    fn ev(time: f64, id: u64) -> Event {
        Event {
            time,
            id: EventId(id),
            kind: EventKind::Nop,
        }
    }

    #[test]
    fn pops_in_time_order() {
        let mut q = EventQueue::new();
        for &(t, id) in &[(3.0, 1), (1.0, 2), (2.0, 3)] {
            q.push(ev(t, id)).unwrap();
        }
        let order: Vec<u64> = std::iter::from_fn(|| q.pop()).map(|e| e.id.0).collect();
        assert_eq!(order, vec![2, 3, 1]);
    }

    #[test]
    fn insertion_order_does_not_matter() {
        let events = [ev(1.0, 9), ev(1.0, 4), ev(0.5, 7), ev(2.0, 2)];
        let mut a = EventQueue::new();
        let mut b = EventQueue::new();
        for e in events.iter().cloned() {
            a.push(e).unwrap();
        }
        for e in events.iter().rev().cloned() {
            b.push(e).unwrap();
        }
        let pa: Vec<u64> = std::iter::from_fn(|| a.pop()).map(|e| e.id.0).collect();
        let pb: Vec<u64> = std::iter::from_fn(|| b.pop()).map(|e| e.id.0).collect();
        assert_eq!(pa, pb);
        // 0.5 first, then the two t=1.0 events in hash order.
        assert_eq!(pa[0], 7);
        let mut h: Vec<u64> = [9, 4].into_iter().map(hash_event_id).collect();
        h.sort_unstable();
        let expected: Vec<u64> = h
            .iter()
            .map(|hh| if *hh == hash_event_id(9) { 9 } else { 4 })
            .collect();
        assert_eq!(&pa[1..3], expected.as_slice());
    }

    #[test]
    fn rejects_non_finite_time() {
        let mut q = EventQueue::new();
        assert_eq!(q.push(ev(f64::NAN, 1)), Err(QueueError::NonFiniteTime));
        assert_eq!(
            q.push(ev(f64::INFINITY, 2)),
            Err(QueueError::NonFiniteTime)
        );
        assert!(q.is_empty());
    }

    #[test]
    fn quantize_snaps_to_grid_and_is_idempotent() {
        assert_eq!(quantize_time(1.0), 1.0);
        assert_eq!(quantize_time(0.0), 0.0);
        // 2.5 quanta rounds half away from zero.
        assert_eq!(quantize_time(2.5e-6), 3e-6);
        assert_eq!(quantize_time(2.4e-6), 2e-6);
        for t in [0.1, 1.0 / 60.0, 123.456789, -0.3000000004] {
            let once = quantize_time(t);
            assert_eq!(quantize_time(once), once, "not idempotent at {t}");
            assert!((once - t).abs() <= TIME_QUANTUM / 2.0 + f64::EPSILON);
        }
    }

    #[test]
    fn near_simultaneous_times_share_one_order_key() {
        // Two float paths to "the same" instant, differing by fp noise.
        let t_accum = 0.1f64 + 0.2f64; // 0.30000000000000004
        let t_exact = 0.3f64;
        assert_ne!(t_accum, t_exact);
        assert_eq!(quantize_time(t_accum), quantize_time(t_exact));
        // Both insertion orders pop identically: quantized time ties fall
        // through to the hash tiebreak.
        let mut a = EventQueue::new();
        a.push(ev(t_accum, 5)).unwrap();
        a.push(ev(t_exact, 9)).unwrap();
        let mut b = EventQueue::new();
        b.push(ev(t_exact, 9)).unwrap();
        b.push(ev(t_accum, 5)).unwrap();
        let pa: Vec<u64> = std::iter::from_fn(|| a.pop()).map(|e| e.id.0).collect();
        let pb: Vec<u64> = std::iter::from_fn(|| b.pop()).map(|e| e.id.0).collect();
        assert_eq!(pa, pb);
        assert_eq!(pa.len(), 2);
        // Logged event times are the quantized values, so replicas agree.
        let mut c = EventQueue::new();
        c.push(ev(t_accum, 5)).unwrap();
        assert_eq!(c.pop().unwrap().time, quantize_time(t_exact));
    }
}
