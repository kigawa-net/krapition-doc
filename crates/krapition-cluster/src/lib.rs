//! Multi-node cluster: membership, transport, replication, failover.
//!
//! Phase 2 scope (v0.2 §6/§8/§9/§11/§12): plaintext TCP with the v0.2
//! packet header, heartbeat gossip mesh, per-chunk Active/Standby roles,
//! ordered log replication, timeout-based failover (stop, never split
//! brain), and voluntary migration (freeze + snapshot + claim).
//! TLS and dynamic repartitioning are later phases.

pub mod boundary;
pub mod membership;
pub mod node;
pub mod node_id;
pub mod tls;
pub mod transport;

pub use boundary::Neighbor;
pub use membership::Membership;
pub use node::Node;
pub use node_id::NodeId;
