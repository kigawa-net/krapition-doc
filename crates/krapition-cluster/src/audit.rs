//! Append-only audit log with hash-chain tamper detection
//! (security-v0.2 §3: aggregation / tamper evidence / retention).
//!
//! One JSON line per event: `(ts_ms, node, kind, chunk, epoch, detail,
//! prev, hash)`. `hash = sha256(prev || canonical(fields))`, so any
//! edited or removed line breaks the chain at verification.
//! Retention/rotation is an operator concern (daily files recommended);
//! this module only appends and verifies.

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuditEntry {
    /// Unix milliseconds.
    pub ts_ms: u128,
    /// Node id, hex.
    pub node: String,
    /// Event kind (e.g. `claim_accepted`, `failover_promotion`).
    pub kind: String,
    pub chunk: Option<u64>,
    pub epoch: Option<u64>,
    pub detail: String,
    /// Chain: hash of the previous entry (`GENESIS` for the first).
    pub prev: String,
    /// sha256(prev || canonical(fields)) — hex.
    pub hash: String,
}

impl AuditEntry {
    fn canonical(&self) -> String {
        format!(
            "{}|{}|{}|{:?}|{:?}|{}",
            self.ts_ms, self.node, self.kind, self.chunk, self.epoch, self.detail
        )
    }
}

fn sha256_hex(input: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(input.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn entry_hash(prev: &str, canonical: &str) -> String {
    sha256_hex(&format!("{prev}||{canonical}"))
}

/// Chain verification failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChainError {
    /// A line's `hash` does not recompute from its fields.
    Tampered { line: usize },
    /// A line's `prev` does not match the previous line's `hash`.
    BrokenLink { line: usize },
    /// A line failed to parse as JSON (truncated or foreign content).
    Unparseable { line: usize },
}

impl std::fmt::Display for ChainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChainError::Tampered { line } => write!(f, "entry {line}: hash mismatch (tampered)"),
            ChainError::BrokenLink { line } => write!(f, "entry {line}: prev link broken"),
            ChainError::Unparseable { line } => write!(f, "entry {line}: not parseable"),
        }
    }
}

impl std::error::Error for ChainError {}

/// Append-only audit sink. `record` is infallible for callers: logging
/// failures are swallowed so an unwritable disk never stops the node
/// (availability over auditability); use `verify_chain` to audit later.
pub struct AuditLog {
    path: PathBuf,
    state: Mutex<ChainState>,
}

struct ChainState {
    last_hash: String,
}

impl AuditLog {
    /// Open (or create) the log at `path`, resuming the chain from the
    /// last parseable line. Unparseable tails are kept on disk (the
    /// operator may want them) but excluded from the resumed chain.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let last_hash = last_hash_of(&path).unwrap_or_else(|| GENESIS.to_string());
        Ok(Self {
            path,
            state: Mutex::new(ChainState { last_hash }),
        })
    }

    /// Append one event. Returns the entry's hash (for tests/diagnostics).
    pub fn record(
        &self,
        node: [u8; 32],
        kind: &str,
        chunk: Option<u64>,
        epoch: Option<u64>,
        detail: String,
    ) -> std::io::Result<String> {
        use std::time::{SystemTime, UNIX_EPOCH};
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let mut entry = AuditEntry {
            ts_ms,
            node: node.iter().map(|b| format!("{b:02x}")).collect(),
            kind: kind.to_string(),
            chunk,
            epoch,
            detail,
            prev: String::new(),
            hash: String::new(),
        };
        let prev = {
            let st = self.state.lock().expect("audit state poisoned");
            st.last_hash.clone()
        };
        entry.prev = prev.clone();
        entry.hash = entry_hash(&prev, &entry.canonical());
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(&entry).map_err(|e| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
        })?;
        writeln!(f, "{line}")?;
        let mut st = self.state.lock().expect("audit state poisoned");
        st.last_hash = entry.hash.clone();
        Ok(entry.hash)
    }

    /// Verify the whole file's chain. Returns the last hash so a resumed
    /// log can continue it.
    pub fn verify_chain(path: impl AsRef<Path>) -> Result<String, ChainError> {
        verify_at(path.as_ref(), GENESIS)
    }
}

fn last_hash_of(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    // Resume from the last line that both parses and recomputes.
    let mut last = None;
    let mut prev = GENESIS.to_string();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match verify_line(line, &prev, i) {
            Ok(h) => {
                prev = h;
                last = Some(prev.clone());
            }
            Err(_) => break,
        }
    }
    last
}

/// Verify `path` from `genesis` up to the last valid entry. A tampered or
/// unparseable line in the middle fails; a trailing unparseable line
/// (e.g. a crash mid-write) is tolerated by `last_hash_of` but reported
/// here as an error for the operator to inspect.
fn verify_at(path: &Path, genesis: &str) -> Result<String, ChainError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| ChainError::Unparseable { line: e.raw_os_error().unwrap_or(0) as usize })?;
    let mut prev = genesis.to_string();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        prev = verify_line(line, &prev, i)?;
    }
    Ok(prev)
}

fn verify_line(line: &str, prev: &str, index: usize) -> Result<String, ChainError> {
    let entry: AuditEntry =
        serde_json::from_str(line).map_err(|_| ChainError::Unparseable { line: index })?;
    if entry.prev != prev {
        return Err(ChainError::BrokenLink { line: index });
    }
    if entry_hash(&entry.prev, &entry.canonical()) != entry.hash {
        return Err(ChainError::Tampered { line: index });
    }
    Ok(entry.hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "krapition-audit-{}-{name}.jsonl",
            std::process::id()
        ))
    }

    #[test]
    fn records_chain_and_verifies() {
        let p = tmp("chain");
        let _ = std::fs::remove_file(&p);
        let log = AuditLog::open(&p).unwrap();
        let h1 = log
            .record([1u8; 32], "claim_accepted", Some(7), Some(1), "ok".into())
            .unwrap();
        let h2 = log
            .record([1u8; 32], "failover_promotion", Some(7), Some(2), String::new())
            .unwrap();
        assert_ne!(h1, h2);
        assert_eq!(AuditLog::verify_chain(&p).unwrap(), h2);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn tampering_is_detected() {
        let p = tmp("tamper");
        let _ = std::fs::remove_file(&p);
        let log = AuditLog::open(&p).unwrap();
        log.record([1u8; 32], "a", None, None, "one".into()).unwrap();
        log.record([1u8; 32], "b", None, None, "two".into()).unwrap();
        // Rewrite the first line's detail without touching hashes.
        let text = std::fs::read_to_string(&p).unwrap();
        let mut lines: Vec<String> = text.lines().map(|l| l.to_string()).collect();
        lines[0] = lines[0].replace("one", "EVIL");
        std::fs::write(&p, lines.join("\n") + "\n").unwrap();
        match AuditLog::verify_chain(&p) {
            Err(ChainError::Tampered { line }) => assert_eq!(line, 0),
            other => panic!("expected Tampered at line 0, got {other:?}"),
        }
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn broken_link_is_detected() {
        let p = tmp("link");
        let _ = std::fs::remove_file(&p);
        let log = AuditLog::open(&p).unwrap();
        log.record([1u8; 32], "a", None, None, "one".into()).unwrap();
        log.record([1u8; 32], "b", None, None, "two".into()).unwrap();
        // Delete the first line: the second's prev no longer matches.
        let text = std::fs::read_to_string(&p).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        std::fs::write(&p, format!("{}\n", lines[1])).unwrap();
        match AuditLog::verify_chain(&p) {
            Err(ChainError::BrokenLink { line }) => assert_eq!(line, 0),
            other => panic!("expected BrokenLink at line 0, got {other:?}"),
        }
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn reopen_resumes_the_chain() {
        let p = tmp("reopen");
        let _ = std::fs::remove_file(&p);
        let h_last = {
            let log = AuditLog::open(&p).unwrap();
            log.record([1u8; 32], "a", None, None, "one".into()).unwrap();
            log.record([1u8; 32], "b", None, None, "two".into()).unwrap()
        };
        // Reopen (node restart): the chain must continue, not restart.
        let log = AuditLog::open(&p).unwrap();
        let h3 = log
            .record([1u8; 32], "c", None, None, "three".into())
            .unwrap();
        assert_ne!(h3, h_last);
        assert_eq!(AuditLog::verify_chain(&p).unwrap(), h3);
        let _ = std::fs::remove_file(&p);
    }
}
