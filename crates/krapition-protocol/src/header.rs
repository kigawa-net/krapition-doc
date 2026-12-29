//! Fixed 64-byte packet header (v0.2 §9).

/// Magic bytes "KPTN".
pub const MAGIC: u32 = 0x4B50_544E;
/// v2: `HeartbeatPayload.owned` (ownership gossip, uri-routing-v0.2 §5-1).
/// The payload is postcard-fixed-layout, so v1/v2 nodes cannot interoperate.
/// v3: `World` always serializes `static_boxes`/`bonds` (postcard cannot
/// skip trailing fields — see krapition-protocol regression test).
/// v4: `Ping`/`Pong` RTT probes (wide-area.md §4-1). A v3 node would drop
/// the connection on the unknown message type, so the version gate keeps
/// mixed clusters from half-working.
/// v5: `Viewpoint` / `ClientSnapshot` client delivery (v0.2 §10, MMO).
/// v6: `PeerHint.site` for site grouping (wide-area.md §4-2).
/// v7: verifiable delivery (docs/verifiable-delivery.md): `ClientSnapshot`
/// carries epoch/seq/state_hash/history_hash/commit, plus `CommitRequest` /
/// `ChunkCommit` and `ProofRequest` / `ProofData`.
/// v8: Byzantine tolerance (docs/byzantine.md): signed `OwnershipClaim`,
/// `LogBatch.head`, `SnapshotData.head` (Ed25519 statements) and
/// `EquivocationProof` gossip.
pub const PROTOCOL_VERSION: u16 = 8;
pub const HEADER_LEN: usize = 64;
/// Bit 0: TLS required (Phase 2 sends cleartext and rejects the bit).
pub const FLAG_TLS_REQUIRED: u16 = 0x0001;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub version: u16,
    pub msg_type: u16,
    pub source: [u8; 32],
    /// Ownership epoch (0 for non-ownership messages).
    pub epoch: u64,
    /// Log seq for LogBatch/LogAck (0 otherwise).
    pub seq: u64,
    pub payload_len: u32,
    pub flags: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeaderError {
    BadMagic(u32),
    BadVersion(u16),
    TlsRequired,
    PayloadTooLarge(u32),
}

impl std::fmt::Display for HeaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HeaderError::BadMagic(m) => write!(f, "bad magic {m:#x}"),
            HeaderError::BadVersion(v) => write!(f, "unsupported version {v}"),
            HeaderError::TlsRequired => write!(f, "peer requires TLS (not yet supported)"),
            HeaderError::PayloadTooLarge(n) => write!(f, "payload too large: {n}"),
        }
    }
}

impl std::error::Error for HeaderError {}

impl Header {
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[0..4].copy_from_slice(&MAGIC.to_be_bytes());
        b[4..6].copy_from_slice(&self.version.to_be_bytes());
        b[6..8].copy_from_slice(&self.msg_type.to_be_bytes());
        b[8..40].copy_from_slice(&self.source);
        b[40..48].copy_from_slice(&self.epoch.to_be_bytes());
        b[48..56].copy_from_slice(&self.seq.to_be_bytes());
        b[56..60].copy_from_slice(&self.payload_len.to_be_bytes());
        b[60..62].copy_from_slice(&self.flags.to_be_bytes());
        // b[62..64] reserved, zero.
        b
    }

    pub fn decode(raw: &[u8; HEADER_LEN], max_payload: u32) -> Result<Self, HeaderError> {
        let magic = u32::from_be_bytes(raw[0..4].try_into().unwrap());
        if magic != MAGIC {
            return Err(HeaderError::BadMagic(magic));
        }
        let version = u16::from_be_bytes(raw[4..6].try_into().unwrap());
        if version != PROTOCOL_VERSION {
            return Err(HeaderError::BadVersion(version));
        }
        let flags = u16::from_be_bytes(raw[60..62].try_into().unwrap());
        if flags & FLAG_TLS_REQUIRED != 0 {
            return Err(HeaderError::TlsRequired);
        }
        let payload_len = u32::from_be_bytes(raw[56..60].try_into().unwrap());
        if payload_len > max_payload {
            return Err(HeaderError::PayloadTooLarge(payload_len));
        }
        let mut source = [0u8; 32];
        source.copy_from_slice(&raw[8..40]);
        Ok(Self {
            version,
            msg_type: u16::from_be_bytes(raw[6..8].try_into().unwrap()),
            source,
            epoch: u64::from_be_bytes(raw[40..48].try_into().unwrap()),
            seq: u64::from_be_bytes(raw[48..56].try_into().unwrap()),
            payload_len,
            flags,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr() -> Header {
        Header {
            version: PROTOCOL_VERSION,
            msg_type: 3,
            source: [7u8; 32],
            epoch: 42,
            seq: 1000,
            payload_len: 128,
            flags: 0,
        }
    }

    #[test]
    fn roundtrip() {
        let h = hdr();
        let raw = h.encode();
        assert_eq!(raw.len(), HEADER_LEN);
        assert_eq!(Header::decode(&raw, 1024).unwrap(), h);
    }

    #[test]
    fn rejects_bad_magic_version_tls_oversize() {
        let mut raw = hdr().encode();
        raw[0] = 0xFF;
        assert!(matches!(
            Header::decode(&raw, 1024),
            Err(HeaderError::BadMagic(_))
        ));
        let mut raw = hdr().encode();
        raw[4..6].copy_from_slice(&99u16.to_be_bytes());
        assert!(matches!(
            Header::decode(&raw, 1024),
            Err(HeaderError::BadVersion(_))
        ));
        let mut raw = hdr().encode();
        raw[60..62].copy_from_slice(&FLAG_TLS_REQUIRED.to_be_bytes());
        assert_eq!(
            Header::decode(&raw, 1024),
            Err(HeaderError::TlsRequired)
        );
        let raw = hdr().encode();
        assert_eq!(
            Header::decode(&raw, 64),
            Err(HeaderError::PayloadTooLarge(128))
        );
    }
}
