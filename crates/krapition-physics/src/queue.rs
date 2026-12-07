//! Time-ordered event queue with deterministic tie-breaking.

use crate::event::{Event, hash_event_id};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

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
        self.heap.push(Reverse(QueuedEvent {
            time: event.time,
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
        let events = vec![ev(1.0, 9), ev(1.0, 4), ev(0.5, 7), ev(2.0, 2)];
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
}
