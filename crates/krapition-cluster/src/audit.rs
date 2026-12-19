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

/// Retention for the audit file: rotate after `max_lines_per_file` lines,
/// keeping `keep_files` archives (`.1` = newest archive). Rotation is
/// line-based (capacity control); time-based rotation is an operator's
/// cron/retention job on top of the numbered archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetentionPolicy {
    pub max_lines_per_file: usize,
    pub keep_files: usize,
}

/// Append-only audit sink. `record` is infallible for callers: logging
/// failures are swallowed so an unwritable disk never stops the node
/// (availability over auditability); use `verify_chain` to audit later.
pub struct AuditLog {
    path: PathBuf,
    state: Mutex<ChainState>,
}

struct ChainState {
    last_hash: String,
    /// Lines written to the current file (rotation counter).
    lines: usize,
    policy: Option<RetentionPolicy>,
}

impl AuditLog {
    /// Open (or create) the log at `path`, resuming the chain from the
    /// last parseable line. Unparseable tails are kept on disk (the
    /// operator may want them) but excluded from the resumed chain.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        Self::open_with(path, None)
    }

    /// Open with an optional retention policy (line-count rotation).
    pub fn open_with(
        path: impl AsRef<Path>,
        policy: Option<RetentionPolicy>,
    ) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let last_hash = last_hash_of(&path).unwrap_or_else(|| GENESIS.to_string());
        let lines = std::fs::read_to_string(&path)
            .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count())
            .unwrap_or(0);
        Ok(Self {
            path,
            state: Mutex::new(ChainState {
                last_hash,
                lines,
                policy,
            }),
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
        let mut st = self.state.lock().expect("audit state poisoned");
        if let Some(policy) = st.policy {
            if st.lines >= policy.max_lines_per_file {
                rotate(&self.path, policy, &mut st)?;
            }
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(&entry).map_err(|e| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
        })?;
        writeln!(f, "{line}")?;
        st.lines += 1;
        st.last_hash = entry.hash.clone();
        Ok(entry.hash)
    }

    /// Verify the whole file's chain from the genesis head. Returns the
    /// last hash so a resumed log can continue it.
    pub fn verify_chain(path: impl AsRef<Path>) -> Result<String, ChainError> {
        Self::verify_chain_from(path, GENESIS)
    }

    /// Verify starting from `genesis` instead of the all-zero head.
    /// Use this for a rotation segment: pass the previous archive's
    /// `verify_chain` result as `genesis` so the chain spans files
    /// (`{path}.1` archive -> current `{path}`).
    pub fn verify_chain_from(
        path: impl AsRef<Path>,
        genesis: &str,
    ) -> Result<String, ChainError> {
        verify_at(path.as_ref(), genesis)
    }
}

/// Shift archives (`{path}.N`) and move the current file to `{path}.1`,
/// dropping anything beyond `keep_files`. The chain hash lives in
/// `ChainState`, so it survives rotation unchanged.
fn rotate(path: &Path, policy: RetentionPolicy, state: &mut ChainState) -> std::io::Result<()> {
    let base = path.display().to_string();
    let oldest = format!("{base}.{}", policy.keep_files);
    if Path::new(&oldest).exists() {
        let _ = std::fs::remove_file(&oldest);
    }
    for i in (1..policy.keep_files).rev() {
        let from = format!("{base}.{i}");
        let to = format!("{base}.{}", i + 1);
        if Path::new(&from).exists() {
            let _ = std::fs::rename(&from, &to);
        }
    }
    if path.exists() {
        std::fs::rename(path, format!("{base}.1"))?;
    }
    state.lines = 0;
    Ok(())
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
    fn rotation_moves_archives_and_prunes() {
        // Archives are `{path}.N` (after the extension).
        let p = tmp("rotate");
        let arch = |n: u32| PathBuf::from(format!("{}.{}", p.display(), n));
        for f in [&p, &arch(1), &arch(2), &arch(3)] {
            let _ = std::fs::remove_file(f);
        }
        let policy = RetentionPolicy {
            max_lines_per_file: 2,
            keep_files: 2,
        };
        let log = AuditLog::open_with(&p, Some(policy)).unwrap();
        for i in 0..5 {
            log.record([1u8; 32], "e", None, None, format!("{i}"))
                .unwrap();
        }
        // r1-2 fill the file -> rotate on r3; r3-4 fill -> rotate on r5.
        // current holds r5 (1 line), .1 holds r3-4 (2), .2 holds r1-2 (2).
        let count = |f: &PathBuf| {
            std::fs::read_to_string(f)
                .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count())
                .unwrap_or(0)
        };
        assert_eq!(count(&p), 1);
        assert_eq!(count(&arch(1)), 2);
        assert_eq!(count(&arch(2)), 2);
        assert!(!arch(3).exists(), "keep_files=2 must prune .3");
        for f in [&p, &arch(1), &arch(2)] {
            let _ = std::fs::remove_file(f);
        }
    }

    #[test]
    fn chain_continues_across_rotation() {
        let p = tmp("chainrot");
        let arch1 = PathBuf::from(format!("{}.1", p.display()));
        for f in [&p, &arch1] {
            let _ = std::fs::remove_file(f);
        }
        let policy = RetentionPolicy {
            max_lines_per_file: 2,
            keep_files: 3,
        };
        let log = AuditLog::open_with(&p, Some(policy)).unwrap();
        log.record([1u8; 32], "a", None, None, "one".into()).unwrap();
        log.record([1u8; 32], "b", None, None, "two".into()).unwrap();
        log.record([1u8; 32], "c", None, None, "three".into()).unwrap();
        // The archive's last hash must be the current file's first prev.
        let arch_hash = AuditLog::verify_chain(&arch1).expect("archive chain");
        let text = std::fs::read_to_string(&p).unwrap();
        let first: AuditEntry =
            serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(first.prev, arch_hash, "chain must span the rotation boundary");
        assert_eq!(
            AuditLog::verify_chain_from(&p, &arch_hash).unwrap(),
            first.hash
        );
        for f in [&p, &arch1] {
            let _ = std::fs::remove_file(f);
        }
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
