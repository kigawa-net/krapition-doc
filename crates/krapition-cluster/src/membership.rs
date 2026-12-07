//! Heartbeat membership with timeout-based failure detection.
//!
//! Gossip content is the known peer set (id + dialable address). Liveness
//! is per-direct-observation: only heartbeats received on *this* node
//! refresh a peer; gossip only spreads knowledge, never liveness.

use crate::NodeId;
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct PeerInfo {
    pub addr: String,
    pub last_seen: Instant,
    /// True only for directly received heartbeats. Gossip spreads
    /// knowledge, never liveness.
    pub direct: bool,
}

pub struct Membership {
    me: NodeId,
    peers: HashMap<NodeId, PeerInfo>,
    dead_timeout: Duration,
}

impl Membership {
    pub fn new(me: NodeId, dead_timeout: Duration) -> Self {
        Self {
            me,
            peers: HashMap::new(),
            dead_timeout,
        }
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
        known: &[(NodeId, String)],
        connected: &[NodeId],
    ) -> Vec<(NodeId, String)> {
        let now = Instant::now();
        self.peers
            .entry(from)
            .and_modify(|p| {
                p.last_seen = now;
                p.direct = true;
                p.addr = from_addr.to_string();
            })
            .or_insert(PeerInfo {
                addr: from_addr.to_string(),
                last_seen: now,
                direct: true,
            });
        let mut dial = Vec::new();
        if from != self.me && !connected.contains(&from) {
            dial.push((from, from_addr.to_string()));
        }
        for (id, addr) in known {
            if *id == self.me {
                continue;
            }
            if !self.peers.contains_key(id) {
                self.peers.insert(
                    *id,
                    PeerInfo {
                        addr: addr.clone(),
                        last_seen: now,
                        direct: false,
                    },
                );
                // Only auto-dial in id order to avoid duplicate dials.
                if *id > self.me && !connected.contains(id) {
                    dial.push((*id, addr.clone()));
                }
            }
        }
        dial
    }

    pub fn is_alive(&self, id: &NodeId) -> bool {
        self.peers
            .get(id)
            .map(|p| p.direct && p.last_seen.elapsed() < self.dead_timeout)
            .unwrap_or(false)
    }

    /// Drop timed-out peers; returns their ids (failover triggers on these).
    pub fn prune(&mut self) -> Vec<NodeId> {
        let dead: Vec<NodeId> = self
            .peers
            .iter()
            .filter(|(_, p)| p.last_seen.elapsed() >= self.dead_timeout)
            .map(|(id, _)| *id)
            .collect();
        for id in &dead {
            self.peers.remove(id);
        }
        dead
    }

    pub fn known_peers(&self) -> Vec<(NodeId, String)> {
        self.peers
            .iter()
            .map(|(id, p)| (*id, p.addr.clone()))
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
        let dial = m.heartbeat_from(peer, "127.0.0.1:1", &[], &[]);
        assert_eq!(dial, vec![(peer, "127.0.0.1:1".to_string())]);
        assert!(m.is_alive(&peer));
        std::thread::sleep(Duration::from_millis(80));
        assert!(!m.is_alive(&peer));
        assert_eq!(m.prune(), vec![peer]);
    }

    #[test]
    fn gossip_learns_but_does_not_revive() {
        let me = NodeId([9u8; 32]);
        let mut m = Membership::new(me, Duration::from_secs(60));
        let relay = NodeId([1u8; 32]);
        let far = NodeId([2u8; 32]);
        // `far` learned via gossip: known, but `direct == false` means it
        // is not trusted until a direct heartbeat arrives.
        m.heartbeat_from(relay, "127.0.0.1:1", &[(far, "127.0.0.1:2".into())], &[]);
        assert!(m.known_peers().iter().any(|(id, _)| *id == far));
        m.prune();
        assert!(!m.is_alive(&far));
        m.heartbeat_from(far, "127.0.0.1:2", &[], &[]);
        assert!(m.is_alive(&far));
    }
}
