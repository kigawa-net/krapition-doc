//! Test-only link impairment: one-way delay and timed stalls
//! (`docs/wide-area.md` §5).
//!
//! `tc netem` needs root and a network namespace, so WAN conditions are
//! injected at the frame pump instead: every outgoing frame is delayed and
//! both directions can be frozen for a period, which is exactly the
//! "delay spike" the wide-area timing has to survive.
//!
//! Compiled only for this crate's tests (`#[cfg(test)] mod chaos` in
//! `lib.rs`); production builds contain none of it.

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

    /// Sender side: propagation delay, then any ongoing stall.
    pub(crate) async fn gate_send(&self) {
        let delay = Duration::from_nanos(self.delay_nanos.load(Ordering::Relaxed));
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        self.wait_stall().await;
    }

    /// Receiver side: hold the read while the link is down, so nothing
    /// queued during the stall is delivered early.
    pub(crate) async fn gate_recv(&self) {
        self.wait_stall().await;
    }

    async fn wait_stall(&self) {
        loop {
            // Lock is dropped before sleeping: no guard across await.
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
