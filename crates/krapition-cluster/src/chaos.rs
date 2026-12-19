//! Test-only link impairment: one-way delay and timed stalls
//! (`docs/wide-area.md` §5).
//!
//! `tc netem` needs root and a network namespace, so WAN conditions are
//! injected at the frame pump instead: every outgoing frame is delayed and
//! both directions can be frozen for a period, which is exactly the
//! "delay spike" the wide-area timing has to survive.
//!
//! The delay is a **delay line**, not a per-frame sleep in the write loop:
//! each frame is written at `enqueue + delay`, in order. Sleeping per frame
//! would serialize the link at `1/delay` frames per second, so a 200ms
//! delay with 20ms heartbeats would silently turn into a 5/s link and
//! break the very timing under test.
//!
//! Compiled only for this crate's tests (`#[cfg(test)] mod chaos` in
//! `lib.rs`); production builds contain none of it.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Shared by a node's write task (delay + stall) and read loop (stall).
pub(crate) struct LinkChaos {
    /// One-way delay added to each outgoing frame (nanoseconds).
    delay_nanos: AtomicU64,
    /// Frames are held until this instant, both directions.
    stall_until: Mutex<Option<Instant>>,
}

impl LinkChaos {
    pub(crate) fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            delay_nanos: AtomicU64::new(0),
            stall_until: Mutex::new(None),
        })
    }

    /// One-way delay for every frame this node sends (RTT = sum of both
    /// nodes' delays).
    pub(crate) fn set_delay(&self, delay: Duration) {
        self.delay_nanos.store(delay.as_nanos() as u64, Ordering::Relaxed);
    }

    /// Freeze both directions for `period`, then let the link recover on
    /// its own (no explicit release needed).
    pub(crate) fn stall_for(&self, period: Duration) {
        *self.stall_until.lock().unwrap() = Some(Instant::now() + period);
    }

    /// Due time for a frame leaving the pump now (delay line: constant
    /// latency without serializing the link).
    pub(crate) fn due_at(&self) -> tokio::time::Instant {
        let delay = Duration::from_nanos(self.delay_nanos.load(Ordering::Relaxed));
        tokio::time::Instant::now() + delay
    }

    /// Sender side: hold while the link is down, then return the time the
    /// frame becomes due. Lock is dropped before any await.
    pub(crate) async fn gate_send(&self) -> tokio::time::Instant {
        self.wait_stall().await;
        self.due_at()
    }

    /// Receiver side: hold the read while the link is down, so nothing
    /// queued during the stall is delivered early.
    pub(crate) async fn gate_recv(&self) {
        self.wait_stall().await;
    }

    async fn wait_stall(&self) {
        loop {
            let until = *self.stall_until.lock().unwrap();
            let Some(until) = until else { return };
            let now = Instant::now();
            if now >= until {
                return;
            }
            tokio::time::sleep(until - now).await;
        }
    }
}

/// Ordered write queue: frames become due at `enqueue + delay` and are
/// written in FIFO order as their due time arrives.
pub(crate) struct DelayLine {
    queue: VecDeque<(tokio::time::Instant, Vec<u8>)>,
}

impl DelayLine {
    pub(crate) fn new() -> Self {
        Self {
            queue: VecDeque::new(),
        }
    }

    pub(crate) fn push(&mut self, due: tokio::time::Instant, frame: Vec<u8>) {
        self.queue.push_back((due, frame));
    }

    /// Time to wait until the head frame is due, if any.
    pub(crate) fn next_due(&self) -> Option<tokio::time::Instant> {
        self.queue.front().map(|(due, _)| *due)
    }

    pub(crate) fn pop(&mut self) -> Option<Vec<u8>> {
        self.queue.pop_front().map(|(_, frame)| frame)
    }
}
