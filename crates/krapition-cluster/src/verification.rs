//! Client-side verification for trustless, central-server-free delivery
//! (`docs/verifiable-delivery.md`).
//!
//! The cluster is masterless: any node may hold a replica of a chunk and
//! serve snapshots, commitments or replay proofs. A client therefore does
//! not have to trust one server; it combines three checks:
//!
//! 1. **Content commit** — [`verify_client_snapshot`] recomputes the
//!    SHA-256 over the received `ClientSnapshot` fields (`commit`).
//! 2. **Cross-node agreement** — [`check_commitments`] compares
//!    [`ChunkCommitPayload`] reports from independent nodes at the same
//!    `(chunk, seq)`; differing `state_hash`/`history_hash` is evidence of
//!    equivocation (a lying or buggy server).
//! 3. **Deterministic replay** — [`verify_proof`] restores the proof's base
//!    snapshot and replays its applied events, checking bit-identical
//!    state/history hashes.

use crate::NodeId;
use krapition_physics::ReplayError;
use krapition_protocol::{
    ChunkCommitPayload, ChunkId, ClientSnapshotPayload, ProofDataPayload,
};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotVerifyError {
    CommitMismatch {
        expected: [u8; 32],
        got: [u8; 32],
    },
}

impl std::fmt::Display for SnapshotVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SnapshotVerifyError::CommitMismatch { expected, got } => {
                write!(f, "client snapshot commit mismatch: expected {}, got {}", hex(expected), hex(got))
            }
        }
    }
}

impl std::error::Error for SnapshotVerifyError {}

fn hex(b: &[u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Verify that a received `ClientSnapshot` matches its embedded content
/// commitment. Rejects any modified field/entity or a wrong commit.
pub fn verify_client_snapshot(
    payload: &ClientSnapshotPayload,
) -> Result<(), SnapshotVerifyError> {
    let expected = payload.recompute_commit();
    if payload.commit == expected {
        Ok(())
    } else {
        Err(SnapshotVerifyError::CommitMismatch {
            expected,
            got: payload.commit,
        })
    }
}

/// Verify a replay proof window: restoring `base`, applying `events` and
/// advancing to `tip_time` must reproduce the advertised tip seq/state/history.
pub fn verify_proof(proof: &ProofDataPayload) -> Result<(), ReplayError> {
    krapition_physics::verify_replay(
        &proof.base,
        &proof.events,
        proof.tip_time,
        proof.tip_seq,
        proof.tip_state_hash,
        proof.tip_history_hash,
    )
}

/// One node's commitment report (collected from a `ChunkCommit` reply or
/// via [`crate::Node::chunk_commit`]).
#[derive(Debug, Clone, PartialEq)]
pub struct NodeCommitment {
    pub node: NodeId,
    pub commit: ChunkCommitPayload,
}

/// One distinct `(state_hash, history_hash)` reported at the consensus seq.
#[derive(Debug, Clone, PartialEq)]
pub struct CommitGroup {
    pub state_hash: [u8; 32],
    pub history_hash: [u8; 32],
    pub nodes: Vec<NodeId>,
}

/// Outcome of comparing commitment reports across independent servers for
/// one chunk. Replicas at lower seq are lagging, not lying: only reports at
/// the highest seq are compared.
#[derive(Debug, Clone, PartialEq)]
pub enum Agreement {
    /// No report for this chunk.
    NoData,
    /// Only one server reported (nothing to cross-check yet).
    Single {
        node: NodeId,
        commit: ChunkCommitPayload,
    },
    /// Two or more independent servers report the identical commitment.
    Agreed {
        seq: u64,
        epoch: u64,
        state_hash: [u8; 32],
        history_hash: [u8; 32],
        nodes: Vec<NodeId>,
    },
    /// Independent servers disagree at the same seq — equivocation
    /// evidence. `groups` lists each claimed hash and the nodes backing it.
    Diverged {
        chunk: ChunkId,
        seq: u64,
        groups: Vec<CommitGroup>,
    },
}

/// Cross-check commitment reports for `chunk`. Only the highest reported
/// seq participates (stale replicas are ignored); several nodes at that seq
/// must agree on both state and history hashes.
pub fn check_commitments(reports: &[NodeCommitment], chunk: ChunkId) -> Agreement {
    let matching: Vec<&NodeCommitment> = reports
        .iter()
        .filter(|r| r.commit.chunk == chunk)
        .collect();
    if matching.is_empty() {
        return Agreement::NoData;
    }
    let max_seq = matching.iter().map(|r| r.commit.seq).max().unwrap();
    let latest: Vec<&NodeCommitment> = matching
        .into_iter()
        .filter(|r| r.commit.seq == max_seq)
        .collect();
    let mut groups: BTreeMap<([u8; 32], [u8; 32]), Vec<NodeId>> = BTreeMap::new();
    let mut max_epoch = 0u64;
    for r in latest {
        max_epoch = max_epoch.max(r.commit.epoch);
        groups
            .entry((r.commit.state_hash, r.commit.history_hash))
            .or_default()
            .push(r.node);
    }
    if groups.len() > 1 {
        let groups = groups
            .into_iter()
            .map(|((state_hash, history_hash), mut nodes)| {
                nodes.sort();
                nodes.dedup();
                CommitGroup {
                    state_hash,
                    history_hash,
                    nodes,
                }
            })
            .collect();
        return Agreement::Diverged {
            chunk,
            seq: max_seq,
            groups,
        };
    }
    let ((state_hash, history_hash), mut nodes) = groups.into_iter().next().unwrap();
    nodes.sort();
    nodes.dedup();
    if nodes.len() == 1 {
        // Pick the original report (preserving epoch/time).
        let r = reports
            .iter()
            .find(|r| r.node == nodes[0] && r.commit.chunk == chunk && r.commit.seq == max_seq)
            .unwrap();
        Agreement::Single {
            node: r.node,
            commit: r.commit,
        }
    } else {
        Agreement::Agreed {
            seq: max_seq,
            epoch: max_epoch,
            state_hash,
            history_hash,
            nodes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_physics::Chunk;

    fn commit(node: u8, seq: u64, state: [u8; 32], history: [u8; 32]) -> NodeCommitment {
        NodeCommitment {
            node: NodeId([node; 32]),
            commit: ChunkCommitPayload {
                chunk: 1,
                epoch: 1,
                seq,
                time: seq as f64 * 0.1,
                state_hash: state,
                history_hash: history,
            },
        }
    }

    #[test]
    fn commitments_agree_and_flag_divergence_at_same_seq() {
        let a = commit(1, 10, [1; 32], [2; 32]);
        let b = commit(2, 10, [1; 32], [2; 32]);
        let stale = commit(3, 9, [9; 32], [9; 32]);
        assert_eq!(
            check_commitments(&[a.clone(), b.clone(), stale], 1),
            Agreement::Agreed {
                seq: 10,
                epoch: 1,
                state_hash: [1; 32],
                history_hash: [2; 32],
                nodes: vec![NodeId([1; 32]), NodeId([2; 32])],
            }
        );
        // A single server is not consensus yet.
        assert!(matches!(
            check_commitments(std::slice::from_ref(&a), 1),
            Agreement::Single { .. }
        ));
        // Same seq, different state hash -> divergence (evidence).
        let liar = commit(2, 10, [7; 32], [2; 32]);
        match check_commitments(&[a, liar], 1) {
            Agreement::Diverged { chunk, seq, groups } => {
                assert_eq!((chunk, seq), (1, 10));
                assert_eq!(groups.len(), 2);
                assert!(groups.iter().any(|g| g.nodes == vec![NodeId([1; 32])]));
                assert!(groups.iter().any(|g| g.nodes == vec![NodeId([2; 32])]));
            }
            other => panic!("expected Diverged, got {other:?}"),
        }
        assert_eq!(check_commitments(&[], 1), Agreement::NoData);
    }

    #[test]
    fn verify_client_snapshot_checks_commit() {
        let mut p = ClientSnapshotPayload {
            chunk: 1,
            round: 0,
            tier: 0,
            epoch: 1,
            seq: 1,
            time: 0.0,
            state_hash: [0; 32],
            history_hash: [0; 32],
            commit: [0; 32],
            entities: vec![],
        };
        p.commit = p.recompute_commit();
        assert!(verify_client_snapshot(&p).is_ok());
        p.time = 1.0;
        assert!(matches!(
            verify_client_snapshot(&p),
            Err(SnapshotVerifyError::CommitMismatch { .. })
        ));
    }

    #[test]
    fn verify_proof_accepts_valid_and_rejects_tampered_events() {
        use krapition_ecs::{EntityId, RigidBody, Transform, Velocity};
        use krapition_physics::{Event, EventId, EventKind};
        let mut w = krapition_ecs::World::new();
        w.spawn(
            EntityId(1),
            Transform { position: [0.0, 10.0, 0.0], rotation: [0.0; 4] },
            Velocity { linear: [0.0; 3], angular: [0.0; 3] },
            RigidBody { inverse_mass: 1.0, friction: 0.0, restitution: 0.0 },
            0.5,
        )
        .unwrap();
        let mut c = Chunk::new(w.clone(), [0.0, -9.81, 0.0]);
        c.push_event(Event {
            time: 0.5,
            id: EventId(1),
            kind: EventKind::Force { entity: EntityId(1), impulse: [1.0, 0.0, 0.0] },
        })
        .unwrap();
        c.step_until(1.0).unwrap();
        let base = Chunk::new(w, [0.0, -9.81, 0.0]).snapshot();
        let proof = ProofDataPayload {
            chunk: 1,
            epoch: 1,
            base: Box::new(base),
            events: c.log().to_vec(),
            tip_time: c.time(),
            tip_seq: c.seq(),
            tip_state_hash: c.state_hash(),
            tip_history_hash: c.history_hash(),
        };
        assert!(verify_proof(&proof).is_ok());
        let mut bad = proof.clone();
        bad.events.clear();
        assert!(verify_proof(&bad).is_err());
    }
}
