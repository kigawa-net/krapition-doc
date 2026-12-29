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
                payload: ClientSnapshotPayload {
                    chunk: 2,
                    round: 5,
                    tier: 1,
                    time: 0.5,
                    entities: vec![],
                },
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
