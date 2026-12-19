//! Multi-node cluster: membership, transport, replication, failover.
//!
//! Phase 2 scope (v0.2 §6/§8/§9/§11/§12): plaintext TCP with the v0.2
//! packet header, heartbeat gossip mesh, per-chunk Active/Standby roles,
//! ordered log replication, timeout-based failover (stop, never split
//! brain), and voluntary migration (freeze + snapshot + claim).
//! Optional mutual TLS (PHASE-TLS) wraps the same framing; dynamic
//! repartitioning is a later phase.

pub mod audit;
pub mod boundary;
pub mod membership;
pub mod node;
pub mod node_id;
pub mod tls;
pub mod transport;
pub mod uri;

pub use boundary::Neighbor;
pub use membership::Membership;
pub use audit::{AuditEntry, AuditLog, ChainError, RetentionPolicy};
pub use node::{Node, RoleEvents, TlsFailures};
pub use uri::{EntityUri, NodeHint, ParseError, ResolveOutcome, choose_next, resolve_loop};
pub use node_id::NodeId;
