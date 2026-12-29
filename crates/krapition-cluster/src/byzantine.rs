//! Node-to-node Byzantine tolerance (`docs/byzantine.md`).
//!
//! Crash-stop assumptions are not enough when a node with a valid cluster
//! certificate can sign lies. This module provides the cryptographic
//! primitives:
//! - [`NodeIdentity`]: an Ed25519 keypair; the node id is
//!   `SHA-256("krapition-node-id-v1" || public_key)`, so a statement signed
//!   by a key can only be attributed to the node id derived from that key.
//! - [`verify_signed_statement`]: checks the Ed25519 signature and derives
//!   the signer node id.
//! - [`verify_equivocation_proof`]: checks that two statements signed by
//!   the same node occupy the same conflict slot and differ — proof of
//!   equivocation that anyone can verify without trusting a central
//!   authority.

use crate::NodeId;
use krapition_protocol::{EquivocationProofPayload, SignedStatementPayload, Statement};
use ring::rand::SystemRandom;
use ring::signature::{self, Ed25519KeyPair, KeyPair, UnparsedPublicKey};
use sha2::{Digest, Sha256};

pub const NODE_ID_DOMAIN: &[u8] = b"krapition-node-id-v1";
pub const EVIDENCE_DOMAIN: &[u8] = b"krapition-evidence-v1";

/// Conflict slot: a correct node signs at most one statement per slot.
/// - LogHead evolves with `seq`, so the key is `(chunk, epoch)` and the
///   caller compares `seq` (same seq + different content = equivocation;
///   higher seq supersedes; lower seq is stale).
/// - Ownership is one statement per `(chunk, epoch)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StatementKey {
    LogHead { chunk: u64, epoch: u64 },
    Ownership { chunk: u64, epoch: u64 },
}

pub fn statement_key(statement: &Statement) -> StatementKey {
    match statement {
        Statement::LogHead { chunk, epoch, .. } => StatementKey::LogHead {
            chunk: *chunk,
            epoch: *epoch,
        },
        Statement::Ownership { chunk, epoch, .. } => StatementKey::Ownership {
            chunk: *chunk,
            epoch: *epoch,
        },
    }
}

/// Ed25519 identity of a node. `NodeId` is derived from the public key, so
/// messages signed by this key are attributable to exactly this node id.
pub struct NodeIdentity {
    key: Ed25519KeyPair,
    public_key: [u8; 32],
    node_id: NodeId,
}

impl NodeIdentity {
    pub fn generate() -> Self {
        let rng = SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).expect("generate ed25519 key");
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).expect("parse generated key");
        let mut public_key = [0u8; 32];
        public_key.copy_from_slice(key.public_key().as_ref());
        let node_id = node_id_from_public_key(&public_key);
        Self {
            key,
            public_key,
            node_id,
        }
    }

    pub fn node_id(&self) -> NodeId {
        self.node_id
    }

    pub fn public_key(&self) -> [u8; 32] {
        self.public_key
    }

    pub fn sign(&self, statement: Statement) -> SignedStatementPayload {
        let signature = self.key.sign(&statement.signing_bytes()).as_ref().to_vec();
        SignedStatementPayload {
            signer: self.public_key,
            statement,
            signature,
        }
    }
}

pub fn node_id_from_public_key(public_key: &[u8; 32]) -> NodeId {
    let mut h = Sha256::new();
    h.update(NODE_ID_DOMAIN);
    h.update(public_key);
    let out: [u8; 32] = h.finalize().into();
    NodeId(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ByzantineError {
    /// Signature is malformed or does not verify against the signer key.
    BadSignature,
    /// The node id derived from `signer` is not the expected sender.
    SignerMismatch { expected: NodeId, derived: NodeId },
    /// A statement did not match the enclosing message fields.
    StatementMismatch,
    /// The two statements do not form an equivocation (different slots or
    /// identical content).
    NotConflicting,
    /// Proof statements are not both signed by the accused node.
    WrongAccused,
}

impl std::fmt::Display for ByzantineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ByzantineError::BadSignature => write!(f, "bad statement signature"),
            ByzantineError::SignerMismatch { expected, derived } => {
                write!(f, "statement signer {derived} does not match sender {expected}")
            }
            ByzantineError::StatementMismatch => {
                write!(f, "signed statement does not match message fields")
            }
            ByzantineError::NotConflicting => {
                write!(f, "statements are not a conflict (same slot/content or different slots)")
            }
            ByzantineError::WrongAccused => {
                write!(f, "proof statements are not both signed by the accused node")
            }
        }
    }
}

impl std::error::Error for ByzantineError {}

/// Verify an Ed25519 statement and return the signer's derived node id.
pub fn verify_signed_statement(signed: &SignedStatementPayload) -> Result<NodeId, ByzantineError> {
    if signed.signature.len() != 64 {
        return Err(ByzantineError::BadSignature);
    }
    let verifier = UnparsedPublicKey::new(&signature::ED25519, &signed.signer);
    verifier
        .verify(&signed.statement.signing_bytes(), &signed.signature)
        .map_err(|_| ByzantineError::BadSignature)?;
    Ok(node_id_from_public_key(&signed.signer))
}

/// Verify an equivocation proof and return the accused node id.
pub fn verify_equivocation_proof(
    proof: &EquivocationProofPayload,
) -> Result<NodeId, ByzantineError> {
    let first_signer = verify_signed_statement(&proof.first)?;
    let second_signer = verify_signed_statement(&proof.second)?;
    let accused = NodeId(proof.accused);
    if first_signer != accused || second_signer != accused {
        return Err(ByzantineError::WrongAccused);
    }
    if statement_key(&proof.first.statement) != statement_key(&proof.second.statement) {
        return Err(ByzantineError::NotConflicting);
    }
    if let (
        Statement::LogHead { seq: a, .. },
        Statement::LogHead { seq: b, .. },
    ) = (&proof.first.statement, &proof.second.statement)
    {
        // Different seq is normal log evolution, not equivocation.
        if a != b {
            return Err(ByzantineError::NotConflicting);
        }
    }
    if proof.first.statement.signing_bytes() == proof.second.statement.signing_bytes() {
        return Err(ByzantineError::NotConflicting);
    }
    Ok(accused)
}

/// Order-independent digest of an equivocation proof (for deduping gossip).
pub fn proof_digest(proof: &EquivocationProofPayload) -> [u8; 32] {
    fn statement_bytes(s: &SignedStatementPayload) -> Vec<u8> {
        let mut v = s.statement.signing_bytes();
        v.extend_from_slice(&s.signature);
        v
    }
    let a = statement_bytes(&proof.first);
    let b = statement_bytes(&proof.second);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let mut h = Sha256::new();
    h.update(EVIDENCE_DOMAIN);
    h.update(proof.accused);
    h.update((lo.len() as u64).to_be_bytes());
    h.update(&lo);
    h.update((hi.len() as u64).to_be_bytes());
    h.update(&hi);
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use krapition_protocol::Statement;

    fn head(seq: u64, state: u8) -> Statement {
        Statement::LogHead {
            chunk: 1,
            epoch: 1,
            seq,
            time: 0.5,
            state_hash: [state; 32],
            history_hash: [state; 32],
        }
    }

    #[test]
    fn identity_binds_node_id_to_public_key_and_verifies_signature() {
        let id = NodeIdentity::generate();
        assert_eq!(id.node_id(), node_id_from_public_key(&id.public_key()));
        let signed = id.sign(head(1, 1));
        assert_eq!(verify_signed_statement(&signed), Ok(id.node_id()));

        let mut bad = signed.clone();
        bad.signature[0] ^= 1;
        assert_eq!(verify_signed_statement(&bad), Err(ByzantineError::BadSignature));

        let mut bad_stmt = signed.clone();
        bad_stmt.statement = head(1, 2);
        assert_eq!(
            verify_signed_statement(&bad_stmt),
            Err(ByzantineError::BadSignature)
        );

        // A different key cannot impersonate the node id.
        let other = NodeIdentity::generate();
        assert_ne!(other.node_id(), id.node_id());
    }

    #[test]
    fn equivocation_proof_requires_same_slot_different_content_same_signer() {
        let id = NodeIdentity::generate();
        let other = NodeIdentity::generate();
        let first = id.sign(head(1, 1));
        let conflicting = id.sign(head(1, 2));
        let proof = EquivocationProofPayload {
            accused: id.node_id().0,
            first: first.clone(),
            second: conflicting.clone(),
        };
        assert_eq!(verify_equivocation_proof(&proof), Ok(id.node_id()));
        assert_eq!(proof_digest(&proof), proof_digest(&EquivocationProofPayload {
            accused: proof.accused,
            first: conflicting,
            second: first.clone(),
        }));

        // Same statement twice is not a proof.
        let same = EquivocationProofPayload {
            accused: id.node_id().0,
            first: first.clone(),
            second: first.clone(),
        };
        assert_eq!(verify_equivocation_proof(&same), Err(ByzantineError::NotConflicting));

        // Different seq is normal evolution, not a conflict.
        let newer = id.sign(head(2, 2));
        let diff_seq = EquivocationProofPayload {
            accused: id.node_id().0,
            first: first.clone(),
            second: newer,
        };
        assert_eq!(
            verify_equivocation_proof(&diff_seq),
            Err(ByzantineError::NotConflicting)
        );

        // Different signer is not the accused.
        let framed = EquivocationProofPayload {
            accused: id.node_id().0,
            first: first.clone(),
            second: other.sign(head(1, 2)),
        };
        assert_eq!(verify_equivocation_proof(&framed), Err(ByzantineError::WrongAccused));

        // Ownership slot conflicts (same chunk+epoch, different from_seq).
        let o1 = id.sign(Statement::Ownership { chunk: 1, epoch: 1, from_seq: 1 });
        let o2 = id.sign(Statement::Ownership { chunk: 1, epoch: 1, from_seq: 2 });
        let op = EquivocationProofPayload {
            accused: id.node_id().0,
            first: o1,
            second: o2,
        };
        assert_eq!(verify_equivocation_proof(&op), Ok(id.node_id()));
    }
}
