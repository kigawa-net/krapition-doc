//! Heartbeat membership with timeout-based failure detection.
//!
//! Gossip content is the known peer set (id + dialable address). Liveness
//! is per-direct-observation: only heartbeats received on *this* node
//! refresh a peer; gossip only spreads knowledge, never liveness.

use crate::NodeId;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Dead timeout floor from measured RTT (wide-area.md §4-1): a peer is
/// never declared dead faster than this many round trips, so a delay spike
/// on a long link cannot outrun the configured timeout. The configured
/// `dead_timeout` stays the ceiling for fast links (RTT is tiny on a LAN
/// and must not shorten detection).
pub const RTT_DEAD_MULT: u32 = 4;

/// Heartbeat interval floor from measured RTT (wide-area.md §4-1): on a
/// slow link heartbeats are spaced at least `RTT / HB_RTT_DIV` apart, so
/// the `RTT_DEAD_MULT` (4×) dead timeout still spans 8 heartbeat intervals
/// and a delay spike cannot outrun the cadence. The configured interval
/// stays the floor on fast links (RTT is tiny on a LAN and must not speed
/// heartbeats up).
pub const HB_RTT_DIV: u32 = 2;

#[derive(Debug, Clone)]
pub struct PeerInfo {
    pub addr: String,
    pub last_seen: Instant,
    /// True only for directly received heartbeats. Gossip spreads
    /// knowledge, never liveness.
    pub direct: bool,
    /// Site label advertised by the peer (wide-area.md §4-2). `None` when
    /// the peer does not advertise one; treated as cross-site.
    pub site: Option<String>,
}

pub struct Membership {
    me: NodeId,
    peers: HashMap<NodeId, PeerInfo>,
    /// Dead timeout for cross-site (or site-less) peers; also the only
    /// timeout when this node has no site configured.
    dead_timeout: Duration,
    /// Measured RTT (EWMA) per peer; drives [`RTT_DEAD_MULT`] in
    /// [`Membership::timeout_for`]. Kept out of `PeerInfo` so a pruned
    /// peer's sample survives a re-dial instead of restarting cold.
    rtt: HashMap<NodeId, Duration>,
    /// Site grouping (wide-area.md §4-2): my site label and the dense
    /// dead timeout used toward peers advertising the same label.
    my_site: Option<String>,
    local_dead: Option<Duration>,
}

impl Membership {
    pub fn new(me: NodeId, dead_timeout: Duration) -> Self {
        Self {
            me,
            peers: HashMap::new(),
            dead_timeout,
            rtt: HashMap::new(),
            my_site: None,
            local_dead: None,
        }
    }

    /// Enable site grouping: peers advertising the same `site` use the
    /// dense `local_dead` timeout; everyone else keeps `dead_timeout`.
    pub fn configure_site(&mut self, site: String, local_dead: Duration) {
        self.my_site = Some(site);
        self.local_dead = Some(local_dead);
    }

    /// True when site grouping is on and `id` advertises my site label.
    /// Unknown or absent labels are cross-site (conservative).
    pub fn is_local_site(&self, id: &NodeId) -> bool {
        match (
            self.my_site.as_deref(),
            self.peers.get(id).and_then(|p| p.site.as_deref()),
        ) {
            (Some(mine), Some(theirs)) => mine == theirs,
            _ => false,
        }
    }

    /// Record a measured RTT sample as an EWMA (alpha 1/4): one spike
    /// moves the estimate a little, a sustained change moves it fully.
    pub fn note_rtt(&mut self, from: NodeId, sample: Duration) {
        let next = match self.rtt.get(&from) {
            None => sample,
            // Symmetric EWMA: a spike moves the estimate up by a quarter
            // of the gap, a recovery moves it down by the same fraction.
            // (Using `saturating_sub` in one direction only would freeze
            // the estimate at its worst-ever value.)
            Some(prev) if sample >= *prev => *prev + (sample - *prev) / 4,
            Some(prev) => *prev - (*prev - sample) / 4,
        };
        self.rtt.insert(from, next);
    }

    pub fn rtt(&self, id: &NodeId) -> Option<Duration> {
        self.rtt.get(id).copied()
    }

    /// Effective dead timeout for one peer: the configured timeout, raised
    /// to `RTT_DEAD_MULT` round trips when the link is slower than that.
    pub fn timeout_for(&self, id: &NodeId) -> Duration {
        let base = if self.is_local_site(id) {
            self.local_dead.unwrap_or(self.dead_timeout)
        } else {
            self.dead_timeout
        };
        let floor = self
            .rtt
            .get(id)
            .map(|r| r.saturating_mul(RTT_DEAD_MULT))
            .unwrap_or(Duration::ZERO);
        base.max(floor)
    }

    /// Effective heartbeat interval for one peer (wide-area.md §4-1): the
    /// configured local/remote cadence, raised to `RTT / HB_RTT_DIV` when
    /// the measured RTT is larger. Prevents hammering a slow link with
    /// heartbeats faster than useful; fast links keep their cadence.
    pub fn hb_interval_for(
        &self,
        id: &NodeId,
        local_hb: Duration,
        remote_hb: Duration,
    ) -> Duration {
        let base = if self.is_local_site(id) {
            local_hb
        } else {
            remote_hb
        };
        let floor = self
            .rtt
            .get(id)
            .map(|r| *r / HB_RTT_DIV)
            .unwrap_or(Duration::ZERO);
        base.max(floor)
    }

    pub fn me(&self) -> NodeId {
        self.me
    }

    /// Record a heartbeat. Returns addresses worth dialing: newly learned
    /// peers, plus the sender if we have no connection to it yet.
    pub fn heartbeat_from(
        &mut self,
        from: NodeId,
        from_addr: &str,
        from_site: Option<&str>,
        known: &[(NodeId, String, Option<String>)],
        connected: &[NodeId],
    ) -> Vec<(NodeId, String)> {
        let now = Instant::now();
        self.peers
            .entry(from)
            .and_modify(|p| {
                p.last_seen = now;
                p.direct = true;
                p.addr = from_addr.to_string();
                p.site = from_site.map(str::to_string);
            })
            .or_insert(PeerInfo {
                addr: from_addr.to_string(),
                last_seen: now,
                direct: true,
                site: from_site.map(str::to_string),
            });
        let mut dial = Vec::new();
        if from != self.me && !connected.contains(&from) {
            dial.push((from, from_addr.to_string()));
        }
        for (id, addr, site) in known {
            if *id == self.me {
                continue;
            }
            if let Some(p) = self.peers.get_mut(id) {
                // A later gossip hop may fill in a missing site label.
                if p.site.is_none() && site.is_some() {
                    p.site = site.clone();
                }
                continue;
            }
            self.peers.insert(
                *id,
                PeerInfo {
                    addr: addr.clone(),
                    last_seen: now,
                    direct: false,
                    site: site.clone(),
                },
            );
            // Only auto-dial in id order to avoid duplicate dials.
            if *id > self.me && !connected.contains(id) {
                dial.push((*id, addr.clone()));
            }
        }
        dial
    }

    pub fn is_alive(&self, id: &NodeId) -> bool {
        self.peers
            .get(id)
            .map(|p| p.direct && p.last_seen.elapsed() < self.timeout_for(id))
            .unwrap_or(false)
    }

    /// Drop timed-out peers; returns their ids (failover triggers on these).
    pub fn prune(&mut self) -> Vec<NodeId> {
        let dead: Vec<NodeId> = self
            .peers
            .iter()
            .filter(|(id, p)| p.last_seen.elapsed() >= self.timeout_for(id))
            .map(|(id, _)| *id)
            .collect();
        for id in &dead {
            self.peers.remove(id);
            self.rtt.remove(id);
        }
        dead
    }

    /// Remove a peer entirely (Byzantine expulsion): not just timed out,
    /// dropped from membership and RTT samples. Returns true if present.
    pub fn remove_peer(&mut self, id: &NodeId) -> bool {
        self.rtt.remove(id);
        self.peers.remove(id).is_some()
    }

    pub fn known_peers(&self) -> Vec<(NodeId, String)> {
        self.peers
            .iter()
            .map(|(id, p)| (*id, p.addr.clone()))
            .collect()
    }

    pub fn site_of(&self, id: &NodeId) -> Option<String> {
        self.peers.get(id).and_then(|p| p.site.clone())
    }

    /// Known peers with their advertised site labels, for gossip.
    pub fn known_peers_with_site(&self) -> Vec<(NodeId, String, Option<String>)> {
        self.peers
            .iter()
            .map(|(id, p)| (*id, p.addr.clone(), p.site.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liveness_expires_and_prunes() {
        let me = NodeId([0u8; 32]);
        let mut m = Membership::new(me, Duration::from_millis(50));
        let peer = NodeId([1u8; 32]);
        let dial = m.heartbeat_from(peer, "127.0.0.1:1", None, &[], &[]);
        assert_eq!(dial, vec![(peer, "127.0.0.1:1".to_string())]);
        assert!(m.is_alive(&peer));
        std::thread::sleep(Duration::from_millis(80));
        assert!(!m.is_alive(&peer));
        assert_eq!(m.prune(), vec![peer]);
    }

    #[test]
    fn rtt_raises_the_dead_timeout_floor() {
        let me = NodeId([0u8; 32]);
        let mut m = Membership::new(me, Duration::from_millis(200));
        let peer = NodeId([1u8; 32]);
        m.heartbeat_from(peer, "127.0.0.1:1", None, &[], &[]);
        // No sample yet: the configured timeout applies unchanged.
        assert_eq!(m.timeout_for(&peer), Duration::from_millis(200));

        // A 500ms-RTT link must not be judged by a 200ms timeout.
        m.note_rtt(peer, Duration::from_millis(500));
        assert_eq!(m.timeout_for(&peer), Duration::from_millis(2000));
        assert!(m.is_alive(&peer));

        // The EWMA damps a single spike: from a 10ms baseline one 500ms
        // sample must not jump to 500ms.
        let mut m2 = Membership::new(me, Duration::from_millis(200));
        m2.heartbeat_from(peer, "127.0.0.1:1", None, &[], &[]);
        for _ in 0..20 {
            m2.note_rtt(peer, Duration::from_millis(10));
        }
        assert_eq!(m2.rtt(&peer), Some(Duration::from_millis(10)));
        m2.note_rtt(peer, Duration::from_millis(500));
        let spiked = m2.rtt(&peer).unwrap();
        assert!(spiked > Duration::from_millis(10) && spiked < Duration::from_millis(140));

        // ...and sustained fast samples pull a stale estimate back down,
        // so a recovered link stops paying the old penalty.
        for _ in 0..40 {
            m.note_rtt(peer, Duration::from_millis(10));
        }
        assert!(m.rtt(&peer).unwrap() < Duration::from_millis(50));
        assert_eq!(m.timeout_for(&peer), Duration::from_millis(200));
    }

    #[test]
    fn rtt_floor_delays_prune_but_does_not_block_it() {
        let me = NodeId([0u8; 32]);
        let mut m = Membership::new(me, Duration::from_millis(50));
        let peer = NodeId([1u8; 32]);
        m.heartbeat_from(peer, "127.0.0.1:1", None, &[], &[]);
        m.note_rtt(peer, Duration::from_millis(100)); // floor = 400ms
        std::thread::sleep(Duration::from_millis(150));
        // Past the configured 50ms, still inside the RTT floor: alive.
        assert!(m.is_alive(&peer));
        assert_eq!(m.prune(), Vec::new());
        std::thread::sleep(Duration::from_millis(300));
        // Past the floor too: the peer is pruned as before.
        assert!(!m.is_alive(&peer));
        assert_eq!(m.prune(), vec![peer]);
        // The sample goes with the peer; a re-dial starts cold.
        assert_eq!(m.rtt(&peer), None);
    }

    #[test]
    fn site_grouping_splits_local_and_remote_dead_timeouts() {
        let me = NodeId([0u8; 32]);
        let mut m = Membership::new(me, Duration::from_millis(2000));
        m.configure_site("tokyo".into(), Duration::from_millis(200));
        let local = NodeId([1u8; 32]);
        let remote = NodeId([2u8; 32]);
        let unknown = NodeId([3u8; 32]);
        m.heartbeat_from(local, "127.0.0.1:1", Some("tokyo"), &[], &[]);
        m.heartbeat_from(remote, "127.0.0.1:2", Some("osaka"), &[], &[]);
        m.heartbeat_from(unknown, "127.0.0.1:3", None, &[], &[]);

        assert!(m.is_local_site(&local));
        assert!(!m.is_local_site(&remote));
        assert!(!m.is_local_site(&unknown));
        assert_eq!(m.timeout_for(&local), Duration::from_millis(200));
        assert_eq!(m.timeout_for(&remote), Duration::from_millis(2000));
        assert_eq!(m.timeout_for(&unknown), Duration::from_millis(2000));

        // The RTT floor still wins over the local timeout on a slow link.
        m.note_rtt(local, Duration::from_millis(100)); // floor 400ms
        assert_eq!(m.timeout_for(&local), Duration::from_millis(400));

        // Gossip fills in a missing site label but never overwrites one.
        let hinted = NodeId([4u8; 32]);
        m.heartbeat_from(
            local,
            "127.0.0.1:1",
            Some("tokyo"),
            &[
                (hinted, "127.0.0.1:4".into(), Some("tokyo".into())),
                (remote, "127.0.0.1:2".into(), Some("tokyo".into())),
            ],
            &[],
        );
        assert!(m.is_local_site(&hinted)); // learned via gossip
        assert!(!m.is_local_site(&remote)); // direct heartbeat wins
    }

    #[test]
    fn hb_interval_adapts_to_rtt() {
        let me = NodeId([0u8; 32]);
        let mut m = Membership::new(me, Duration::from_millis(2000));
        m.configure_site("tokyo".into(), Duration::from_millis(200));
        let local = NodeId([1u8; 32]);
        let remote = NodeId([2u8; 32]);
        m.heartbeat_from(local, "127.0.0.1:1", Some("tokyo"), &[], &[]);
        m.heartbeat_from(remote, "127.0.0.1:2", Some("osaka"), &[], &[]);
        let lhb = Duration::from_millis(20);
        let rhb = Duration::from_millis(100);

        // No RTT sample: configured local/remote cadence unchanged.
        assert_eq!(m.hb_interval_for(&local, lhb, rhb), lhb);
        assert_eq!(m.hb_interval_for(&remote, lhb, rhb), rhb);

        // Fast link must not shorten the configured cadence.
        m.note_rtt(remote, Duration::from_millis(10)); // floor 5ms
        assert_eq!(m.hb_interval_for(&remote, lhb, rhb), rhb);
        assert_eq!(m.hb_interval_for(&local, lhb, rhb), lhb);

        // A sustained slow link converges the EWMA to 300ms and slows
        // heartbeats to RTT/2, for both local and remote.
        for _ in 0..20 {
            m.note_rtt(remote, Duration::from_millis(300));
            m.note_rtt(local, Duration::from_millis(300));
        }
        let r_iv = m.hb_interval_for(&remote, lhb, rhb);
        let l_iv = m.hb_interval_for(&local, lhb, rhb);
        assert!(
            r_iv >= Duration::from_millis(145) && r_iv <= Duration::from_millis(150),
            "remote interval {r_iv:?} not ~150ms"
        );
        assert!(
            l_iv >= Duration::from_millis(145) && l_iv <= Duration::from_millis(150),
            "local interval {l_iv:?} not ~150ms"
        );

        // Recovery lowers the interval back to the configured base (EWMA
        // is symmetric, so the stale high estimate does not stick).
        for _ in 0..40 {
            m.note_rtt(remote, Duration::from_millis(10));
        }
        assert_eq!(m.hb_interval_for(&remote, lhb, rhb), rhb);
    }

    #[test]
    fn gossip_learns_but_does_not_revive() {
        let me = NodeId([9u8; 32]);
        let mut m = Membership::new(me, Duration::from_secs(60));
        let relay = NodeId([1u8; 32]);
        let far = NodeId([2u8; 32]);
        // `far` learned via gossip: known, but `direct == false` means it
        // is not trusted until a direct heartbeat arrives.
        m.heartbeat_from(relay, "127.0.0.1:1", None, &[(far, "127.0.0.1:2".into(), None)], &[]);
        assert!(m.known_peers().iter().any(|(id, _)| *id == far));
        m.prune();
        assert!(!m.is_alive(&far));
        m.heartbeat_from(far, "127.0.0.1:2", None, &[], &[]);
        assert!(m.is_alive(&far));
    }
}
