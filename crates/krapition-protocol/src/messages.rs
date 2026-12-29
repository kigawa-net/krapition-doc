//! Message types and postcard payloads.

use krapition_physics::{AppliedEvent, Snapshot};
use sha2::{Digest, Sha256};

/// Chunk identifier (v0.2 §4 unit of ownership).
pub type ChunkId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum MsgType {
    Heartbeat = 1,
    LogBatch = 2,
    LogAck = 3,
    SnapshotRequest = 4,
    SnapshotData = 5,
    OwnershipClaim = 6,
    OwnershipAck = 7,
    Freeze = 8,
    GhostBatch = 9,
    EntityHandoff = 10,
    EntityHandoffAck = 11,
    Ping = 12,
    Pong = 13,
    /// Client → node: latest viewpoint (MMO client delivery, v0.2 §10).
    Viewpoint = 14,
    /// Node → client: full-state entity snapshot of one owned chunk,
    /// thinned by the distance tier from the client's viewpoint.
    ClientSnapshot = 15,
    /// Client → node: ask for the chunk state/history commitment this node
    /// currently serves (verifiable delivery). Any replica may answer.
    CommitRequest = 16,
    /// Node → client: current chunk commitment (state + history hashes).
    ChunkCommit = 17,
    /// Client → node: ask for a replayable proof window (base snapshot +
    /// retained applied events + tip commitments).
    ProofRequest = 18,
    /// Node → client: proof window for deterministic replay verification.
    ProofData = 19,
    /// Node → node: signed equivocation proof (two conflicting statements
    /// by the same accused node) for evidence-based expulsion.
    EquivocationProof = 20,
}

impl MsgType {
    /// One past the highest discriminant. Message counter arrays
    /// (`Node::message_stats`, demo labels) are sized by this; adding a
    /// variant without bumping `COUNT` fails `msgtype_count_matches`
    /// instead of panicking at runtime on an out-of-bounds index.
    pub const COUNT: usize = 21;

    /// Discriminant as a counter-array index (0 is unused).
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(MsgType::Heartbeat),
            2 => Some(MsgType::LogBatch),
            3 => Some(MsgType::LogAck),
            4 => Some(MsgType::SnapshotRequest),
            5 => Some(MsgType::SnapshotData),
            6 => Some(MsgType::OwnershipClaim),
            7 => Some(MsgType::OwnershipAck),
            8 => Some(MsgType::Freeze),
            9 => Some(MsgType::GhostBatch),
            10 => Some(MsgType::EntityHandoff),
            11 => Some(MsgType::EntityHandoffAck),
            12 => Some(MsgType::Ping),
            13 => Some(MsgType::Pong),
            14 => Some(MsgType::Viewpoint),
            15 => Some(MsgType::ClientSnapshot),
            16 => Some(MsgType::CommitRequest),
            17 => Some(MsgType::ChunkCommit),
            18 => Some(MsgType::ProofRequest),
            19 => Some(MsgType::ProofData),
            20 => Some(MsgType::EquivocationProof),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HeartbeatPayload {
    /// Peers this node knows, with dialable addresses, for gossip mesh.
    pub known_peers: Vec<PeerHint>,
    /// Chunks this node currently owns (Active), with epochs — ownership
    /// gossip (uri-routing-v0.2 §5-1). Content changes only on ownership
    /// transitions, so heartbeat rate is unchanged. Receivers keep the
    /// highest epoch per chunk and ignore stale versions.
    pub owned: Vec<OwnedHint>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PeerHint {
    pub id: [u8; 32],
    pub addr: String,
    /// Site label (wide-area.md §4-2). `None` for nodes that do not group
    /// by site; receivers treat unknown/None as cross-site (conservative).
    pub site: Option<String>,
}

/// One gossiped ownership fact: `owner` holds `chunk` at `epoch`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OwnedHint {
    pub chunk: ChunkId,
    pub epoch: u64,
    pub owner: [u8; 32],
}

pub const STATEMENT_DOMAIN: &[u8] = b"krapition-statement-v1";

/// A statement a node signs with its Ed25519 identity key
/// (`docs/byzantine.md`). The signer's public key is carried in
/// [`SignedStatementPayload`]; the node id is derived from that key.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Statement {
    /// Commitment to a chunk's state/history at `(epoch, seq)` — attached
    /// to LogBatch and SnapshotData so a node cannot later sign a
    /// conflicting history for the same slot.
    LogHead {
        chunk: ChunkId,
        epoch: u64,
        seq: u64,
        time: f64,
        state_hash: [u8; 32],
        history_hash: [u8; 32],
    },
    /// Ownership claim for `chunk` at `epoch` starting from `from_seq`.
    Ownership {
        chunk: ChunkId,
        epoch: u64,
        from_seq: u64,
    },
}

impl Statement {
    /// Deterministic bytes covered by the Ed25519 signature.
    pub fn signing_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128);
        out.extend_from_slice(STATEMENT_DOMAIN);
        match self {
            Statement::LogHead {
                chunk,
                epoch,
                seq,
                time,
                state_hash,
                history_hash,
            } => {
                out.push(1);
                out.extend_from_slice(&chunk.to_be_bytes());
                out.extend_from_slice(&epoch.to_be_bytes());
                out.extend_from_slice(&seq.to_be_bytes());
                out.extend_from_slice(&time.to_bits().to_be_bytes());
                out.extend_from_slice(state_hash);
                out.extend_from_slice(history_hash);
            }
            Statement::Ownership {
                chunk,
                epoch,
                from_seq,
            } => {
                out.push(2);
                out.extend_from_slice(&chunk.to_be_bytes());
                out.extend_from_slice(&epoch.to_be_bytes());
                out.extend_from_slice(&from_seq.to_be_bytes());
            }
        }
        out
    }

    pub fn chunk(&self) -> ChunkId {
        match self {
            Statement::LogHead { chunk, .. } | Statement::Ownership { chunk, .. } => *chunk,
        }
    }

    pub fn epoch(&self) -> u64 {
        match self {
            Statement::LogHead { epoch, .. } | Statement::Ownership { epoch, .. } => *epoch,
        }
    }
}

/// A signed [`Statement`]: `signer` is the Ed25519 public key (32 bytes),
/// `signature` is the 64-byte Ed25519 signature over
/// `statement.signing_bytes()`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SignedStatementPayload {
    pub signer: [u8; 32],
    pub statement: Statement,
    /// 64-byte Ed25519 signature (Vec: serde arrays stop at 32 bytes).
    pub signature: Vec<u8>,
}

/// Two signed statements by the same node for the same conflict slot
/// (log head `(chunk, epoch, seq)` or ownership `(chunk, epoch)`) that
/// differ — cryptographic proof of equivocation.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EquivocationProofPayload {
    pub accused: [u8; 32],
    pub first: SignedStatementPayload,
    pub second: SignedStatementPayload,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LogBatchPayload {
    pub chunk: ChunkId,
    /// Ownership epoch of the sending Active role.
    pub epoch: u64,
    /// Seq of `events[0]`; receiver expects continuity from its own tip.
    pub from_seq: u64,
    pub events: Vec<AppliedEvent>,
    /// Active tip time: the standby advances to this after applying, so
    /// replicas stay time-aligned (v0.2 §3: simulation time = event time).
    pub tip_time: f64,
    /// Sender-signed log head at the tip (`epoch`, last event seq,
    /// `tip_time`, state/history hashes). Verified on receive.
    pub head: SignedStatementPayload,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LogAckPayload {
    pub chunk: ChunkId,
    pub applied_seq: u64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SnapshotRequestPayload {
    pub chunk: ChunkId,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SnapshotDataPayload {
    pub chunk: ChunkId,
    pub snapshot: Snapshot,
    /// Sender-signed log head for this snapshot (`epoch`, seq, time,
    /// state/history hashes). Verified on receive so a Byzantine sender
    /// cannot substitute an unsigned state.
    pub head: SignedStatementPayload,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OwnershipClaimPayload {
    pub chunk: ChunkId,
    pub epoch: u64,
    /// First seq the claimant will produce (receiver validates continuity).
    pub from_seq: u64,
    /// Signature over `Statement::Ownership { chunk, epoch, from_seq }`.
    pub signed: SignedStatementPayload,
}

/// RTT probe (wide-area.md §4-1). The nonce is echoed verbatim by
/// [`Pong`]; the sender clocks the round trip locally, so the two nodes
/// need no shared clock.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PingPayload {
    pub nonce: u64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PongPayload {
    pub nonce: u64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OwnershipAckPayload {
    pub chunk: ChunkId,
    pub epoch: u64,
    pub accepted: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FreezePayload {
    pub chunk: ChunkId,
    pub at_seq: u64,
}

/// Read-only copy of a neighbor chunk's entity near the shared border
/// (v0.2 §5.1 Ghost). The receiver never integrates ghosts.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GhostEntity {
    pub id: krapition_physics::krapition_ecs::EntityId,
    pub position: [f64; 3],
    pub velocity: [f32; 3],
    pub radius: f32,
    pub inverse_mass: f32,
    pub restitution: f32,
    /// Source simulation time (staleness bound checks use this).
    pub time: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GhostBatchPayload {
    pub from_chunk: ChunkId,
    pub to_chunk: ChunkId,
    /// Sorted by entity id for deterministic processing.
    pub ghosts: Vec<GhostEntity>,
    pub time: f64,
}

/// Client → node viewpoint feedback (MMO client delivery, v0.2 §10).
/// Only the camera/cursor position is sent; the node classifies chunks into
/// near/mid/far distance tiers from it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ViewpointPayload {
    pub position: [f64; 3],
}

/// Node → client full-state snapshot of one owned chunk (MMO client
/// delivery). `tier`: 0 = near, 1 = mid, 2 = far. The set is a complete
/// replacement for the chunk as of `time`, so a missed batch self-heals on
/// the next send (idempotent over unreliable transports).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ClientSnapshotPayload {
    pub chunk: ChunkId,
    /// Delivery round that produced this batch.
    pub round: u64,
    /// 0 = near (≤30m), 1 = mid (30–100m), 2 = far (>100m).
    pub tier: u8,
    /// Ownership epoch of the serving chunk.
    pub epoch: u64,
    /// Applied-event log position of the chunk at `time`.
    pub seq: u64,
    pub time: f64,
    /// Full chunk state commitment (`krapition_physics::Chunk::state_hash`).
    pub state_hash: [u8; 32],
    /// Applied-event history chain commitment
    /// (`krapition_physics::Chunk::history_hash`).
    pub history_hash: [u8; 32],
    /// SHA-256 over every field of this payload except `commit` itself.
    /// Clients recompute it (`recompute_commit`) and reject a mismatch.
    pub commit: [u8; 32],
    /// Sorted by entity id (same projection as boundary ghosts).
    pub entities: Vec<GhostEntity>,
}

pub const CLIENT_SNAPSHOT_COMMIT_DOMAIN: &[u8] = b"krapition-client-snapshot-v1";

/// Canonical content commitment for a [`ClientSnapshotPayload`]. Any party
/// holding the payload can recompute it; a single modified field or entity
/// changes the digest.
#[allow(clippy::too_many_arguments)]
pub fn client_snapshot_commit(
    chunk: ChunkId,
    round: u64,
    tier: u8,
    epoch: u64,
    seq: u64,
    time: f64,
    state_hash: &[u8; 32],
    history_hash: &[u8; 32],
    entities: &[GhostEntity],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(CLIENT_SNAPSHOT_COMMIT_DOMAIN);
    h.update(chunk.to_be_bytes());
    h.update(round.to_be_bytes());
    h.update([tier]);
    h.update(epoch.to_be_bytes());
    h.update(seq.to_be_bytes());
    h.update(time.to_bits().to_be_bytes());
    h.update(state_hash);
    h.update(history_hash);
    h.update((entities.len() as u64).to_be_bytes());
    for e in entities {
        h.update(e.id.0.to_be_bytes());
        for v in e.position {
            h.update(v.to_bits().to_be_bytes());
        }
        for v in e.velocity {
            h.update(v.to_bits().to_be_bytes());
        }
        h.update(e.radius.to_bits().to_be_bytes());
        h.update(e.inverse_mass.to_bits().to_be_bytes());
        h.update(e.restitution.to_bits().to_be_bytes());
        h.update(e.time.to_bits().to_be_bytes());
    }
    h.finalize().into()
}

impl ClientSnapshotPayload {
    pub fn recompute_commit(&self) -> [u8; 32] {
        client_snapshot_commit(
            self.chunk,
            self.round,
            self.tier,
            self.epoch,
            self.seq,
            self.time,
            &self.state_hash,
            &self.history_hash,
            &self.entities,
        )
    }

    pub fn verify_commit(&self) -> bool {
        self.commit == self.recompute_commit()
    }
}

/// Client → node: request the current commitment of `chunk`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CommitRequestPayload {
    pub chunk: ChunkId,
}

/// Node → client: commitment of a chunk replica (Active, Standby or Frozen).
/// Two independent nodes serving the same `(chunk, seq)` must report the
/// same `state_hash` and `history_hash`; otherwise one can be proven to lie
/// (equivocation evidence, `krapition_cluster::verification`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChunkCommitPayload {
    pub chunk: ChunkId,
    pub epoch: u64,
    pub seq: u64,
    pub time: f64,
    pub state_hash: [u8; 32],
    pub history_hash: [u8; 32],
}

/// Client → node: request a replay proof window for `chunk`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProofRequestPayload {
    pub chunk: ChunkId,
}

/// Node → client: a replayable window. Restoring `base`, applying `events`
/// in order and advancing to `tip_time` must reproduce `tip_seq`,
/// `tip_state_hash` and `tip_history_hash` (see
/// `krapition_physics::verify_replay`). An empty `events` with
/// `base.seq == tip_seq` is a valid checkpoint-only proof.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProofDataPayload {
    pub chunk: ChunkId,
    pub epoch: u64,
    pub base: Box<Snapshot>,
    pub events: Vec<AppliedEvent>,
    pub tip_time: f64,
    pub tip_seq: u64,
    pub tip_state_hash: [u8; 32],
    pub tip_history_hash: [u8; 32],
}

/// Full entity state crossing a chunk border (v0.2 §5.2 migration).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EntityState {
    pub id: krapition_physics::krapition_ecs::EntityId,
    pub transform: krapition_physics::krapition_ecs::Transform,
    pub velocity: krapition_physics::krapition_ecs::Velocity,
    pub body: krapition_physics::krapition_ecs::RigidBody,
    pub radius: f32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EntityHandoffPayload {
    pub from_chunk: ChunkId,
    pub to_chunk: ChunkId,
    pub entity: EntityState,
    pub at_time: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EntityHandoffAckPayload {
    pub to_chunk: ChunkId,
    pub id: krapition_physics::krapition_ecs::EntityId,
    pub accepted: bool,
}

/// A decoded message: header fields + typed payload.
#[derive(Debug)]
pub enum Message {
    Heartbeat {
        source: [u8; 32],
        payload: HeartbeatPayload,
    },
    LogBatch {
        source: [u8; 32],
        payload: LogBatchPayload,
    },
    LogAck {
        source: [u8; 32],
        payload: LogAckPayload,
    },
    SnapshotRequest {
        source: [u8; 32],
        payload: SnapshotRequestPayload,
    },
    SnapshotData {
        source: [u8; 32],
        epoch: u64,
        payload: Box<SnapshotDataPayload>,
    },
    OwnershipClaim {
        source: [u8; 32],
        epoch: u64,
        payload: OwnershipClaimPayload,
    },
    OwnershipAck {
        source: [u8; 32],
        epoch: u64,
        payload: OwnershipAckPayload,
    },
    Freeze {
        source: [u8; 32],
        epoch: u64,
        payload: FreezePayload,
    },
    GhostBatch {
        source: [u8; 32],
        payload: GhostBatchPayload,
    },
    EntityHandoff {
        source: [u8; 32],
        payload: EntityHandoffPayload,
    },
    EntityHandoffAck {
        source: [u8; 32],
        payload: EntityHandoffAckPayload,
    },
    Ping {
        source: [u8; 32],
        payload: PingPayload,
    },
    Pong {
        source: [u8; 32],
        payload: PongPayload,
    },
    Viewpoint {
        source: [u8; 32],
        payload: ViewpointPayload,
    },
    ClientSnapshot {
        source: [u8; 32],
        payload: ClientSnapshotPayload,
    },
    CommitRequest {
        source: [u8; 32],
        payload: CommitRequestPayload,
    },
    ChunkCommit {
        source: [u8; 32],
        payload: ChunkCommitPayload,
    },
    ProofRequest {
        source: [u8; 32],
        payload: ProofRequestPayload,
    },
    ProofData {
        source: [u8; 32],
        payload: Box<ProofDataPayload>,
    },
    EquivocationProof {
        source: [u8; 32],
        payload: Box<EquivocationProofPayload>,
    },
}

impl Message {
    pub fn msg_type(&self) -> MsgType {
        match self {
            Message::Heartbeat { .. } => MsgType::Heartbeat,
            Message::LogBatch { .. } => MsgType::LogBatch,
            Message::LogAck { .. } => MsgType::LogAck,
            Message::SnapshotRequest { .. } => MsgType::SnapshotRequest,
            Message::SnapshotData { .. } => MsgType::SnapshotData,
            Message::OwnershipClaim { .. } => MsgType::OwnershipClaim,
            Message::OwnershipAck { .. } => MsgType::OwnershipAck,
            Message::Freeze { .. } => MsgType::Freeze,
            Message::GhostBatch { .. } => MsgType::GhostBatch,
            Message::EntityHandoff { .. } => MsgType::EntityHandoff,
            Message::EntityHandoffAck { .. } => MsgType::EntityHandoffAck,
            Message::Ping { .. } => MsgType::Ping,
            Message::Pong { .. } => MsgType::Pong,
            Message::Viewpoint { .. } => MsgType::Viewpoint,
            Message::ClientSnapshot { .. } => MsgType::ClientSnapshot,
            Message::CommitRequest { .. } => MsgType::CommitRequest,
            Message::ChunkCommit { .. } => MsgType::ChunkCommit,
            Message::ProofRequest { .. } => MsgType::ProofRequest,
            Message::ProofData { .. } => MsgType::ProofData,
            Message::EquivocationProof { .. } => MsgType::EquivocationProof,
        }
    }

    pub fn source(&self) -> [u8; 32] {
        match self {
            Message::Heartbeat { source, .. }
            | Message::LogBatch { source, .. }
            | Message::LogAck { source, .. }
            | Message::SnapshotRequest { source, .. }
            | Message::SnapshotData { source, .. }
            | Message::OwnershipClaim { source, .. }
            | Message::OwnershipAck { source, .. }
            | Message::Freeze { source, .. }
            | Message::GhostBatch { source, .. }
            | Message::EntityHandoff { source, .. }
            | Message::EntityHandoffAck { source, .. }
            | Message::Ping { source, .. }
            | Message::Pong { source, .. }
            | Message::Viewpoint { source, .. }
            | Message::ClientSnapshot { source, .. }
            | Message::CommitRequest { source, .. }
            | Message::ChunkCommit { source, .. }
            | Message::ProofRequest { source, .. }
            | Message::ProofData { source, .. }
            | Message::EquivocationProof { source, .. } => *source,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_physics::{Event, EventId, EventKind};

    #[test]
    fn msgtype_count_matches() {
        use MsgType::*;
        let all = [
            Heartbeat,
            LogBatch,
            LogAck,
            SnapshotRequest,
            SnapshotData,
            OwnershipClaim,
            OwnershipAck,
            Freeze,
            GhostBatch,
            EntityHandoff,
            EntityHandoffAck,
            Ping,
            Pong,
            Viewpoint,
            ClientSnapshot,
            CommitRequest,
            ChunkCommit,
            ProofRequest,
            ProofData,
            EquivocationProof,
        ];
        // Discriminants are exactly 1..COUNT (0 unused): any new variant
        // must bump COUNT, or this fails loudly at test time.
        let mut ds: Vec<usize> = all.iter().map(|m| m.index()).collect();
        ds.sort_unstable();
        let want: Vec<usize> = (1..MsgType::COUNT).collect();
        assert_eq!(ds, want);
    }

    #[test]
    fn payload_postcard_roundtrips() {
        let dummy = SignedStatementPayload {
            signer: [5u8; 32],
            statement: Statement::Ownership { chunk: 9, epoch: 1, from_seq: 101 },
            signature: vec![6u8; 64],
        };
        let batch = LogBatchPayload {
            chunk: 9,
            epoch: 1,
            from_seq: 101,
            tip_time: 0.5,
            head: dummy.clone(),
            events: vec![AppliedEvent {
                seq: 101,
                time: 0.5,
                id: 3,
                kind: EventKind::Force {
                    entity: krapition_physics::krapition_ecs::EntityId(1),
                    impulse: [1.0, 0.0, 0.0],
                },
            }],
        };
        let bytes = postcard::to_allocvec(&batch).unwrap();
        let back: LogBatchPayload = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back.chunk, 9);
        assert_eq!(back.from_seq, 101);
        assert_eq!(back.events[0].seq, 101);

        let hb = HeartbeatPayload {
            known_peers: vec![PeerHint {
                id: [1u8; 32],
                addr: "127.0.0.1:9000".into(),
                site: Some("tokyo".into()),
            }],
            owned: vec![OwnedHint {
                chunk: 7,
                epoch: 3,
                owner: [2u8; 32],
            }],
        };
        let bytes = postcard::to_allocvec(&hb).unwrap();
        let back: HeartbeatPayload = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back.known_peers[0].addr, "127.0.0.1:9000");
        assert_eq!(back.known_peers[0].site.as_deref(), Some("tokyo"));
        assert_eq!(back.owned[0].chunk, 7);
        assert_eq!(back.owned[0].epoch, 3);

        let ev = Event {
            time: 0.25,
            id: EventId(8),
            kind: EventKind::Nop,
        };
        let bytes = postcard::to_allocvec(&ev).unwrap();
        let back: Event = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back.id, EventId(8));
    }

    fn ghost(id: u128) -> GhostEntity {
        use krapition_physics::krapition_ecs::EntityId;
        GhostEntity {
            id: EntityId(id),
            position: [98.0, 50.0, 50.0],
            velocity: [2.0, 0.0, 0.0],
            radius: 0.5,
            inverse_mass: 1.0,
            restitution: 0.3,
            time: 1.0,
        }
    }

    fn ghost_batch(n: u128) -> GhostBatchPayload {
        GhostBatchPayload {
            from_chunk: 7,
            to_chunk: 8,
            ghosts: (0..n).map(ghost).collect(),
            time: 1.0,
        }
    }

    /// Measured wire sizes backing the bandwidth table in
    /// `docs/delivery-v0.2.md`. Frame = 4B len + 64B header + payload.
    #[test]
    fn ghost_batch_wire_sizes() {
        let s0 = postcard::to_allocvec(&ghost_batch(0)).unwrap().len();
        let s1 = postcard::to_allocvec(&ghost_batch(1)).unwrap().len();
        let s100 = postcard::to_allocvec(&ghost_batch(100)).unwrap().len();
        let s1000 = postcard::to_allocvec(&ghost_batch(1000)).unwrap().len();
        eprintln!("ghost batch postcard bytes: n=0:{s0} n=1:{s1} n=100:{s100} n=1000:{s1000}");
        // Marginal cost per ghost stays flat (varint ids stay small).
        let per_ghost = (s1000 - s1) as f64 / 999.0;
        eprintln!("marginal bytes per ghost: {per_ghost:.1}");
        assert!(per_ghost < 96.0, "per-ghost cost blew up: {per_ghost}");
        assert!(s100 > s1 && s1000 > s100);
        // Full frame for 100 ghosts fits comfortably in one frame.
        let frame = crate::encode_frame([0u8; 32], 0, 0, &crate::Message::GhostBatch {
            source: [0u8; 32],
            payload: ghost_batch(100),
        })
        .unwrap();
        assert_eq!(frame.len(), 4 + crate::HEADER_LEN + s100);
    }
}
