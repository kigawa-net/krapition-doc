//! Multi-node cluster: membership, transport, replication, failover.
//!
//! Scope (v0.2 §6/§8/§9/§11/§12): TCP with the v0.2 packet header
//! (protocol v6: heartbeat gossip carries the ownership map and site
//! labels, World always serializes its trailing fields, Ping/Pong probes
//! measure RTT so the dead timeout scales with the link,
//! Viewpoint/ClientSnapshot deliver tiered snapshots to MMO clients),
//! site-scoped timing (`SiteConfig`), per-chunk Active/Standby roles, ordered
//! log replication, timeout-based
//! failover (stop, never split brain), and voluntary migration
//! (freeze + snapshot + claim). Connections are plaintext (`Node::start`)
//! or mutual TLS (`Node::start_tls`, PHASE-TLS); the same framing serves
//! both. Load-driven rebalancing lives in [`rebalance`]: per-chunk work
//! accounting ([`node::Node::take_chunk_loads`]), ownership migration
//! decisions, and dynamic resize ([`node::Node::split_chunk`] /
//! [`node::Node::merge_chunks`]) with hysteresis and cooldown.
//! [`rebalance::RebalanceController`] runs the full policy loop (EMA
//! smoothing, cooldown, split pairs, chunk-id allocation) and yields one
//! [`rebalance::RebalanceAction`] per decision; [`topology::Topology`]
//! tracks owners/bounds/adjacency and applies an action to the nodes
//! (migration, split, merge, bounds handoff, neighbor rewiring).
//!
//! MMO client delivery lives in [`delivery`]: a client sends its viewpoint
//! (`Message::Viewpoint`) and owned chunks are streamed back as
//! `Message::ClientSnapshot` thinned by near/mid/far distance tiers
//! ([`node::Node::deliver_client_snapshots`], [`node::Node::delivery_stats`]).

pub mod audit;
pub mod byzantine;
#[cfg(test)]
mod chaos;
pub mod boundary;
pub mod delivery;
pub mod membership;
pub mod node;
pub mod rebalance;
pub mod node_id;
pub mod tls;
pub mod topology;
pub mod transport;
pub mod uri;
pub mod verification;

pub use boundary::Neighbor;
pub use membership::Membership;
pub use audit::{AuditEntry, AuditLog, ChainError, RetentionPolicy};
pub use byzantine::{
    ByzantineError, NodeIdentity, StatementKey, node_id_from_public_key, proof_digest,
    statement_key, verify_equivocation_proof, verify_signed_statement,
};
pub use delivery::{DeliveryStats, DeliveryTier};
pub use node::{Node, RoleEvents, TlsFailures};
pub use topology::Topology;
pub use uri::{EntityUri, NodeHint, ParseError, ResolveOutcome, choose_next, resolve_loop};
pub use verification::{
    Agreement, CommitGroup, NodeCommitment, SnapshotVerifyError, check_commitments,
    verify_client_snapshot, verify_proof,
};
pub use node_id::NodeId;
