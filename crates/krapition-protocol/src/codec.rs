//! Frame encode/decode: `[u32 len][Header][payload]`.

use crate::header::{Header, HeaderError, HEADER_LEN};
use crate::messages::*;

/// Hard cap per frame (header + payload). Chunk snapshots must fit;
/// larger states are sent as repeated SnapshotData frames.
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

pub fn max_frame_bytes() -> usize {
    MAX_FRAME_BYTES
}

#[derive(Debug)]
pub enum CodecError {
    Header(HeaderError),
    UnknownMsgType(u16),
    Postcard(postcard::Error),
    FrameTooLarge(u32),
}

impl std::fmt::Display for CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CodecError::Header(e) => write!(f, "header: {e}"),
            CodecError::UnknownMsgType(t) => write!(f, "unknown message type {t}"),
            CodecError::Postcard(e) => write!(f, "payload: {e}"),
            CodecError::FrameTooLarge(n) => write!(f, "frame too large: {n}"),
        }
    }
}

impl std::error::Error for CodecError {}

/// Serialize a message into one frame.
pub fn encode_frame(
    source: [u8; 32],
    epoch: u64,
    seq: u64,
    msg: &Message,
) -> Result<Vec<u8>, CodecError> {
    let payload: Vec<u8> = match msg {
        Message::Heartbeat { payload, .. } => postcard::to_allocvec(payload),
        Message::LogBatch { payload, .. } => postcard::to_allocvec(payload),
        Message::LogAck { payload, .. } => postcard::to_allocvec(payload),
        Message::SnapshotRequest { payload, .. } => postcard::to_allocvec(payload),
        Message::SnapshotData { payload, .. } => postcard::to_allocvec(payload),
        Message::OwnershipClaim { payload, .. } => postcard::to_allocvec(payload),
        Message::OwnershipAck { payload, .. } => postcard::to_allocvec(payload),
        Message::Freeze { payload, .. } => postcard::to_allocvec(payload),
        Message::GhostBatch { payload, .. } => postcard::to_allocvec(payload),
        Message::EntityHandoff { payload, .. } => postcard::to_allocvec(payload),
        Message::EntityHandoffAck { payload, .. } => postcard::to_allocvec(payload),
        Message::Ping { payload, .. } => postcard::to_allocvec(payload),
        Message::Pong { payload, .. } => postcard::to_allocvec(payload),
        Message::Viewpoint { payload, .. } => postcard::to_allocvec(payload),
        Message::ClientSnapshot { payload, .. } => postcard::to_allocvec(payload),
        Message::CommitRequest { payload, .. } => postcard::to_allocvec(payload),
        Message::ChunkCommit { payload, .. } => postcard::to_allocvec(payload),
        Message::ProofRequest { payload, .. } => postcard::to_allocvec(payload),
        Message::ProofData { payload, .. } => postcard::to_allocvec(payload),
        Message::EquivocationProof { payload, .. } => postcard::to_allocvec(payload),
    }
    .map_err(CodecError::Postcard)?;
    let header = Header {
        version: crate::header::PROTOCOL_VERSION,
        msg_type: msg.msg_type() as u16,
        source,
        epoch,
        seq,
        payload_len: payload.len() as u32,
        flags: 0,
    };
    let total = HEADER_LEN + payload.len();
    if total > MAX_FRAME_BYTES {
        return Err(CodecError::FrameTooLarge(total as u32));
    }
    let mut frame = Vec::with_capacity(4 + total);
    frame.extend_from_slice(&(total as u32).to_be_bytes());
    frame.extend_from_slice(&header.encode());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decode one frame (without the 4-byte length prefix).
pub fn decode_frame(raw: &[u8]) -> Result<Message, CodecError> {
    if raw.len() < HEADER_LEN {
        return Err(CodecError::FrameTooLarge(raw.len() as u32));
    }
    let hdr_bytes: &[u8; HEADER_LEN] = raw[..HEADER_LEN].try_into().unwrap();
    let header =
        Header::decode(hdr_bytes, (MAX_FRAME_BYTES - HEADER_LEN) as u32).map_err(CodecError::Header)?;
    if raw.len() != HEADER_LEN + header.payload_len as usize {
        return Err(CodecError::FrameTooLarge(raw.len() as u32));
    }
    let body = &raw[HEADER_LEN..];
    let msg_type = MsgType::from_u16(header.msg_type)
        .ok_or(CodecError::UnknownMsgType(header.msg_type))?;
    Ok(match msg_type {
        MsgType::Heartbeat => Message::Heartbeat {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::LogBatch => Message::LogBatch {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::LogAck => Message::LogAck {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::SnapshotRequest => Message::SnapshotRequest {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::SnapshotData => Message::SnapshotData {
            source: header.source,
            epoch: header.epoch,
            payload: de(body)?,
        },
        MsgType::OwnershipClaim => Message::OwnershipClaim {
            source: header.source,
            epoch: header.epoch,
            payload: de(body)?,
        },
        MsgType::OwnershipAck => Message::OwnershipAck {
            source: header.source,
            epoch: header.epoch,
            payload: de(body)?,
        },
        MsgType::Freeze => Message::Freeze {
            source: header.source,
            epoch: header.epoch,
            payload: de(body)?,
        },
        MsgType::GhostBatch => Message::GhostBatch {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::EntityHandoff => Message::EntityHandoff {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::EntityHandoffAck => Message::EntityHandoffAck {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::Ping => Message::Ping {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::Pong => Message::Pong {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::Viewpoint => Message::Viewpoint {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::ClientSnapshot => Message::ClientSnapshot {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::CommitRequest => Message::CommitRequest {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::ChunkCommit => Message::ChunkCommit {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::ProofRequest => Message::ProofRequest {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::ProofData => Message::ProofData {
            source: header.source,
            payload: de(body)?,
        },
        MsgType::EquivocationProof => Message::EquivocationProof {
            source: header.source,
            payload: de(body)?,
        },
    })
}

fn de<T: serde::de::DeserializeOwned>(b: &[u8]) -> Result<T, CodecError> {
    postcard::from_bytes(b).map_err(CodecError::Postcard)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::{HeartbeatPayload, PeerHint};

    /// Regression: `World` once carried `#[serde(skip_serializing_if)]` on
    /// its trailing fields. postcard is not self-describing, so a skipped
    /// trailing field leaves the decoder with no end-of-struct marker and
    /// `SnapshotData` failed with `DeserializeUnexpectedEnd` — the receiving
    /// node dropped the connection and the standby could never resync.
    #[test]
    fn snapshot_payload_roundtrips_with_empty_world() {
        let src = [3u8; 32];
        let world = krapition_physics::krapition_ecs::World::new();
        let payload = SnapshotDataPayload {
            chunk: 7,
            snapshot: krapition_physics::Snapshot {
                time: 2.6,
                seq: 2600,
                world,
                gravity: [0.0, -9.81, 0.0],
                history_hash: [0u8; 32],
            },
            head: SignedStatementPayload {
                signer: [1u8; 32],
                statement: Statement::LogHead {
                    chunk: 7,
                    epoch: 1,
                    seq: 2600,
                    time: 2.6,
                    state_hash: [2u8; 32],
                    history_hash: [3u8; 32],
                },
                signature: vec![4u8; 64],
            },
        };
        let raw = postcard::to_allocvec(&payload).expect("serialize");
        let back: SnapshotDataPayload =
            postcard::from_bytes(&raw).expect("deserialize must not hit end of buffer");
        assert_eq!(back.chunk, 7);
        assert_eq!(back.snapshot.seq, 2600);

        // Same through a full frame.
        let m = Message::SnapshotData {
            source: src,
            epoch: 1,
            payload: Box::new(payload),
        };
        let frame = encode_frame(src, 1, 2600, &m).expect("encode");
        decode_frame(&frame[4..]).expect("frame decode");
    }

    #[test]
    fn frame_roundtrip_all_types() {
        let src = [9u8; 32];
        let msgs = vec![
            Message::Heartbeat {
                source: src,
                payload: HeartbeatPayload { known_peers: vec![], owned: vec![] },
            },
            Message::LogAck {
                source: src,
                payload: LogAckPayload {
                    chunk: 1,
                    applied_seq: 55,
                },
            },
            Message::SnapshotRequest {
                source: src,
                payload: SnapshotRequestPayload { chunk: 2 },
            },
            Message::OwnershipClaim {
                source: src,
                epoch: 3,
                payload: OwnershipClaimPayload {
                    chunk: 2,
                    epoch: 3,
                    from_seq: 56,
                    signed: SignedStatementPayload {
                        signer: [5u8; 32],
                        statement: Statement::Ownership { chunk: 2, epoch: 3, from_seq: 56 },
                        signature: vec![6u8; 64],
                    },
                },
            },
            Message::OwnershipAck {
                source: src,
                epoch: 3,
                payload: OwnershipAckPayload {
                    chunk: 2,
                    epoch: 3,
                    accepted: true,
                },
            },
            Message::Freeze {
                source: src,
                epoch: 3,
                payload: FreezePayload {
                    chunk: 2,
                    at_seq: 60,
                },
            },
            Message::Viewpoint {
                source: src,
                payload: ViewpointPayload {
                    position: [1.0, 2.0, 3.0],
                },
            },
            Message::ClientSnapshot {
                source: src,
                payload: {
                    let mut p = ClientSnapshotPayload {
                        chunk: 2,
                        round: 5,
                        tier: 1,
                        epoch: 1,
                        seq: 7,
                        time: 0.5,
                        state_hash: [1u8; 32],
                        history_hash: [2u8; 32],
                        commit: [0u8; 32],
                        entities: vec![],
                    };
                    p.commit = p.recompute_commit();
                    p
                },
            },
            Message::CommitRequest {
                source: src,
                payload: CommitRequestPayload { chunk: 2 },
            },
            Message::ChunkCommit {
                source: src,
                payload: ChunkCommitPayload {
                    chunk: 2,
                    epoch: 1,
                    seq: 7,
                    time: 0.5,
                    state_hash: [1u8; 32],
                    history_hash: [2u8; 32],
                },
            },
            Message::ProofRequest {
                source: src,
                payload: ProofRequestPayload { chunk: 2 },
            },
            Message::ProofData {
                source: src,
                payload: Box::new(ProofDataPayload {
                    chunk: 2,
                    epoch: 1,
                    base: Box::new(krapition_physics::Snapshot {
                        time: 0.0,
                        seq: 0,
                        world: krapition_physics::krapition_ecs::World::new(),
                        gravity: [0.0, 0.0, 0.0],
                        history_hash: [0u8; 32],
                    }),
                    events: vec![],
                    tip_time: 0.5,
                    tip_seq: 0,
                    tip_state_hash: [0u8; 32],
                    tip_history_hash: [0u8; 32],
                }),
            },
            Message::EquivocationProof {
                source: src,
                payload: Box::new(EquivocationProofPayload {
                    accused: [7u8; 32],
                    first: SignedStatementPayload {
                        signer: [8u8; 32],
                        statement: Statement::Ownership { chunk: 2, epoch: 1, from_seq: 1 },
                        signature: vec![9u8; 64],
                    },
                    second: SignedStatementPayload {
                        signer: [8u8; 32],
                        statement: Statement::Ownership { chunk: 2, epoch: 1, from_seq: 2 },
                        signature: vec![10u8; 64],
                    },
                }),
            },
        ];
        for m in msgs {
            let frame = encode_frame(src, 3, 60, &m).unwrap();
            let len = u32::from_be_bytes(frame[0..4].try_into().unwrap()) as usize;
            assert_eq!(len, frame.len() - 4);
            let back = decode_frame(&frame[4..]).unwrap();
            assert_eq!(back.msg_type() as u16, m.msg_type() as u16);
            assert_eq!(back.source(), src);
        }
    }

    #[test]
    fn client_snapshot_commit_detects_tampering() {
        use crate::messages::{GhostEntity, client_snapshot_commit};
        let entities = vec![GhostEntity {
            id: krapition_physics::krapition_ecs::EntityId(1),
            position: [1.0, 2.0, 3.0],
            velocity: [0.0; 3],
            radius: 0.5,
            inverse_mass: 1.0,
            restitution: 0.3,
            time: 0.5,
        }];
        let mut p = ClientSnapshotPayload {
            chunk: 1,
            round: 0,
            tier: 0,
            epoch: 1,
            seq: 3,
            time: 0.5,
            state_hash: [7u8; 32],
            history_hash: [8u8; 32],
            commit: [0u8; 32],
            entities: entities.clone(),
        };
        p.commit = client_snapshot_commit(
            1, 0, 0, 1, 3, 0.5, &p.state_hash, &p.history_hash, &p.entities,
        );
        assert!(p.verify_commit());
        let mut bad = p.clone();
        bad.entities[0].position[0] += 0.01;
        assert!(!bad.verify_commit());
        let mut bad2 = p.clone();
        bad2.seq += 1;
        assert!(!bad2.verify_commit());
        let mut bad3 = p;
        bad3.state_hash[0] ^= 1;
        assert!(!bad3.verify_commit());
    }

    #[test]
    fn rejects_truncated_and_unknown() {
        let src = [9u8; 32];
        let frame = encode_frame(
            src,
            0,
            0,
            &Message::Heartbeat {
                source: src,
                payload: HeartbeatPayload { known_peers: vec![], owned: vec![] },
            },
        )
        .unwrap();
        assert!(decode_frame(&frame[4..10]).is_err());
        let mut bad = frame.clone();
        bad[4 + 6] = 0xFF;
        bad[4 + 7] = 0xFF;
        assert!(matches!(
            decode_frame(&bad[4..]),
            Err(CodecError::UnknownMsgType(0xFFFF))
        ));
        let _ = PeerHint {
            id: [0u8; 32],
            addr: String::new(),
            site: None,
        };
    }
}
