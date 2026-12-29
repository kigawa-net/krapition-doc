//! Binary node protocol (v0.2 §12).
//!
//! Framing: `[u32 total_len][Header 64B][payload]`.
//! All integers big-endian. Payloads are postcard-encoded (no JSON on the
//! node path). `flags` bit 0 reserves the future TLS requirement; Phase 2
//! runs plaintext TCP on trusted networks and asserts the flag is clear.

pub mod codec;
pub mod header;
pub mod messages;

pub use codec::{CodecError, decode_frame, encode_frame, max_frame_bytes};
pub use header::{Header, HEADER_LEN, PROTOCOL_VERSION};
pub use messages::{
    ChunkCommitPayload, ChunkId, ClientSnapshotPayload, CommitRequestPayload,
    EntityHandoffAckPayload, EntityHandoffPayload, EntityState, EquivocationProofPayload,
    FreezePayload, GhostBatchPayload, GhostEntity, HeartbeatPayload, LogAckPayload,
    LogBatchPayload, Message, MsgType, OwnedHint, OwnershipAckPayload, OwnershipClaimPayload,
    PeerHint, PingPayload, PongPayload, ProofDataPayload, ProofRequestPayload,
    SignedStatementPayload, SnapshotDataPayload, SnapshotRequestPayload, Statement,
    ViewpointPayload, client_snapshot_commit,
};
