//! Message types and postcard payloads.

use krapition_physics::{AppliedEvent, Snapshot};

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
}

impl MsgType {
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
            _ => None,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HeartbeatPayload {
    /// Peers this node knows, with dialable addresses, for gossip mesh.
    pub known_peers: Vec<PeerHint>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PeerHint {
    pub id: [u8; 32],
    pub addr: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LogBatchPayload {
    pub chunk: ChunkId,
    /// Seq of `events[0]`; receiver expects continuity from its own tip.
    pub from_seq: u64,
    pub events: Vec<AppliedEvent>,
    /// Active tip time: the standby advances to this after applying, so
    /// replicas stay time-aligned (v0.2 §3: simulation time = event time).
    pub tip_time: f64,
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
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OwnershipClaimPayload {
    pub chunk: ChunkId,
    pub epoch: u64,
    /// First seq the claimant will produce (receiver validates continuity).
    pub from_seq: u64,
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
            | Message::Freeze { source, .. } => *source,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_physics::{Event, EventId, EventKind};

    #[test]
    fn payload_postcard_roundtrips() {
        let batch = LogBatchPayload {
            chunk: 9,
            from_seq: 101,
            tip_time: 0.5,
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
            }],
        };
        let bytes = postcard::to_allocvec(&hb).unwrap();
        let back: HeartbeatPayload = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back.known_peers[0].addr, "127.0.0.1:9000");

        let ev = Event {
            time: 0.25,
            id: EventId(8),
            kind: EventKind::Nop,
        };
        let bytes = postcard::to_allocvec(&ev).unwrap();
        let back: Event = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back.id, EventId(8));
    }
}
