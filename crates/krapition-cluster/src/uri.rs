//! Logical entity URIs and resolution vocabulary (uri-routing-v0.2).
//!
//! `krapition://{cluster}/{chunk}/{entity}` names an entity without a host:
//! the owner is resolved at use time (§3 of the design doc). This module
//! owns the transport-independent parts — parsing, formatting, and the
//! resolution outcome shapes plus the pure next-hop choice. The query
//! endpoint, epoch-guarded use, and gossip ownership maps are future work
//! (they need runtime integration).

use std::collections::HashSet;
use std::fmt;
use std::future::Future;

/// Logical entity address: `krapition://{cluster}/{chunk}/{entity}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityUri {
    /// Opaque cluster name (not validated; current clusters ignore it).
    pub cluster: String,
    /// Owning chunk at naming time (ownership moves; see resolution).
    pub chunk: u64,
    /// Entity id, unique within the chunk.
    pub entity: u128,
}

/// URI parse failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// Wrong scheme or missing `://` separator.
    BadScheme,
    /// Not exactly `{cluster}/{chunk}/{entity}`.
    BadShape,
    /// Empty cluster name.
    EmptyCluster,
    /// Non-decimal or out-of-range chunk/entity id.
    BadId(&'static str),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseError::BadScheme => write!(f, "URI must start with krapition://"),
            ParseError::BadShape => write!(f, "URI must be krapition://{{cluster}}/{{chunk}}/{{entity}}"),
            ParseError::EmptyCluster => write!(f, "cluster name must not be empty"),
            ParseError::BadId(which) => write!(f, "{which} id must be a decimal integer"),
        }
    }
}

impl std::error::Error for ParseError {}

impl EntityUri {
    /// Strict parse: exact scheme, three `/`-separated parts, decimal ids.
    /// Query strings, fragments, and extra slashes are rejected.
    pub fn parse(s: &str) -> Result<Self, ParseError> {
        let rest = s.strip_prefix("krapition://").ok_or(ParseError::BadScheme)?;
        let mut parts = rest.split('/');
        let (cluster, chunk, entity) = match (parts.next(), parts.next(), parts.next(), parts.next())
        {
            (Some(c), Some(ch), Some(e), None) => (c, ch, e),
            _ => return Err(ParseError::BadShape),
        };
        if cluster.is_empty() {
            return Err(ParseError::EmptyCluster);
        }
        // Decimal only: reject `+`, `-`, `0x`, and surrounding whitespace.
        if !chunk.bytes().all(|b| b.is_ascii_digit()) || chunk.is_empty() {
            return Err(ParseError::BadId("chunk"));
        }
        if !entity.bytes().all(|b| b.is_ascii_digit()) || entity.is_empty() {
            return Err(ParseError::BadId("entity"));
        }
        Ok(Self {
            cluster: cluster.to_string(),
            chunk: chunk.parse().map_err(|_| ParseError::BadId("chunk"))?,
            entity: entity.parse().map_err(|_| ParseError::BadId("entity"))?,
        })
    }
}

impl fmt::Display for EntityUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "krapition://{}/{}/{}", self.cluster, self.chunk, self.entity)
    }
}

/// One candidate next hop from a Hints response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeHint {
    /// Dialable address, if known for this candidate.
    pub addr: Option<String>,
    /// Neighbor chunk this candidate is known to own, if any.
    pub chunk: Option<u64>,
}

/// Resolution outcome shapes (uri-routing-v0.2 §3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveOutcome {
    /// Owner determined and alive: use `addr`, verify with `epoch`.
    Found { addr: String, epoch: u64 },
    /// Not determined here: try these candidates in order.
    Hints { nodes: Vec<NodeHint> },
    /// No trail (unknown chunk, partition): fail-stop, do not guess.
    Unknown,
}

/// Pure next-hop choice for the client-driven iteration: the first
/// candidate with a known address that has not been visited yet.
pub fn choose_next(visited: &HashSet<String>, hints: &[NodeHint]) -> Option<String> {
    hints
        .iter()
        .filter_map(|h| h.addr.clone())
        .find(|a| !visited.contains(a))
}

/// Client-driven resolution loop (uri-routing-v0.2 §3): start at `entry`,
/// query each node, follow `Hints` to unvisited candidates, and stop on
/// `Found`, `Unknown`, or TTL expiry. Never guesses — fail-stop on every
/// dead end, and the visited set makes cycles terminate.
///
/// The returned `Found { addr, epoch }` is still only a hint: use it with
/// the epoch guard (claims/replication reject stale epochs) and re-resolve
/// on rejection (§4 of the design doc).
pub async fn resolve_loop<F, Fut>(entry: String, ttl: usize, mut query: F) -> ResolveOutcome
where
    F: FnMut(String) -> Fut,
    Fut: Future<Output = ResolveOutcome>,
{
    let mut visited: HashSet<String> = HashSet::new();
    let mut node = entry;
    for _ in 0..ttl {
        visited.insert(node.clone());
        let outcome = query(node.clone()).await;
        match outcome {
            ResolveOutcome::Found { .. } | ResolveOutcome::Unknown => {
                // Terminal: hand the verdict to the caller as-is.
                return outcome;
            }
            ResolveOutcome::Hints { nodes } => match choose_next(&visited, &nodes) {
                Some(next) => node = next,
                None => return ResolveOutcome::Unknown,
            },
        }
    }
    ResolveOutcome::Unknown
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_format_roundtrip() {
        let u = EntityUri::parse("krapition://main/7/12345").unwrap();
        assert_eq!(
            u,
            EntityUri {
                cluster: "main".to_string(),
                chunk: 7,
                entity: 12345,
            }
        );
        assert_eq!(u.to_string(), "krapition://main/7/12345");
        assert_eq!(EntityUri::parse(&u.to_string()).unwrap(), u);
    }

    #[test]
    fn parse_rejects_non_canonical_forms() {
        // Wrong scheme / separator.
        assert_eq!(
            EntityUri::parse("http://main/7/1"),
            Err(ParseError::BadScheme)
        );
        assert_eq!(EntityUri::parse("krapition:/main/7/1"), Err(ParseError::BadScheme));
        // Shape violations.
        for bad in [
            "krapition://main/7",
            "krapition://main/7/1/extra",
            "krapition:///7/1",
        ] {
            assert!(
                matches!(
                    EntityUri::parse(bad),
                    Err(ParseError::BadShape) | Err(ParseError::EmptyCluster)
                ),
                "{bad}"
            );
        }
        // Empty parts and query/fragment junk surface as BadId.
        for bad in [
            "krapition://main//1",
            "krapition://main/7/",
            "krapition://main/7/1?x=1",
            "krapition://main/7/1#frag",
        ] {
            assert!(
                matches!(EntityUri::parse(bad), Err(ParseError::BadId(_))),
                "{bad}"
            );
        }
        // Non-decimal ids.
        assert_eq!(
            EntityUri::parse("krapition://main/x/1"),
            Err(ParseError::BadId("chunk"))
        );
        assert_eq!(
            EntityUri::parse("krapition://main/7/0x1"),
            Err(ParseError::BadId("entity"))
        );
        assert_eq!(
            EntityUri::parse("krapition://main/-1/1"),
            Err(ParseError::BadId("chunk"))
        );
        assert_eq!(
            EntityUri::parse("krapition://main/7/ 1"),
            Err(ParseError::BadId("entity"))
        );
        // Overflow.
        assert_eq!(
            EntityUri::parse("krapition://main/18446744073709551616/1"),
            Err(ParseError::BadId("chunk"))
        );
    }

    #[test]
    fn choose_next_skips_visited_and_addr_less() {
        let hints = vec![
            NodeHint {
                addr: None,
                chunk: Some(9),
            },
            NodeHint {
                addr: Some("a:1".to_string()),
                chunk: Some(7),
            },
            NodeHint {
                addr: Some("b:2".to_string()),
                chunk: Some(8),
            },
        ];
        let visited: HashSet<String> = ["a:1".to_string()].into_iter().collect();
        assert_eq!(choose_next(&visited, &hints), Some("b:2".to_string()));
        let visited: HashSet<String> = ["a:1".to_string(), "b:2".to_string()]
            .into_iter()
            .collect();
        assert_eq!(choose_next(&visited, &hints), None);
        assert_eq!(choose_next(&HashSet::new(), &[]), None);
    }

    #[test]
    fn outcomes_carry_epoch_for_stale_detection() {
        let found = ResolveOutcome::Found {
            addr: "a:1".to_string(),
            epoch: 3,
        };
        assert!(matches!(found, ResolveOutcome::Found { epoch: 3, .. }));
        assert!(matches!(ResolveOutcome::Unknown, ResolveOutcome::Unknown));
    }

    fn hint_to(addr: &str) -> ResolveOutcome {
        ResolveOutcome::Hints {
            nodes: vec![NodeHint {
                addr: Some(addr.to_string()),
                chunk: None,
            }],
        }
    }

    #[tokio::test]
    async fn resolve_loop_follows_hints_to_found() {
        let table: std::collections::HashMap<String, ResolveOutcome> = [
            ("n1".to_string(), hint_to("n2")),
            (
                "n2".to_string(),
                ResolveOutcome::Found {
                    addr: "n3:7".to_string(),
                    epoch: 2,
                },
            ),
        ]
        .into_iter()
        .collect();
        let out = resolve_loop("n1".to_string(), 16, move |node| {
            let o = table.get(&node).cloned().unwrap_or(ResolveOutcome::Unknown);
            async move { o }
        })
        .await;
        match out {
            ResolveOutcome::Found { addr, epoch } => {
                assert_eq!(addr, "n3:7");
                assert_eq!(epoch, 2);
            }
            other => panic!("expected Found, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn resolve_loop_terminates_on_cycles() {
        // n1 -> n2 -> n1: the visited set must break the loop (no TTL hit).
        let table: std::collections::HashMap<String, ResolveOutcome> = [
            ("n1".to_string(), hint_to("n2")),
            ("n2".to_string(), hint_to("n1")),
        ]
        .into_iter()
        .collect();
        let out = resolve_loop("n1".to_string(), 16, move |node| {
            let o = table.get(&node).cloned().unwrap_or(ResolveOutcome::Unknown);
            async move { o }
        })
        .await;
        assert!(matches!(out, ResolveOutcome::Unknown), "{out:?}");
    }

    #[tokio::test]
    async fn resolve_loop_stops_at_terminal_and_ttl() {
        // Immediate Unknown is terminal.
        let out = resolve_loop("nobody".to_string(), 16, |node: String| async move {
            let _ = node;
            ResolveOutcome::Unknown
        })
        .await;
        assert!(matches!(out, ResolveOutcome::Unknown));
        // TTL 0 never queries: fail-stop without a single hop.
        let out = resolve_loop("n1".to_string(), 0, |node: String| async move {
            let _ = node;
            ResolveOutcome::Found {
                addr: "x".to_string(),
                epoch: 1,
            }
        })
        .await;
        assert!(matches!(out, ResolveOutcome::Unknown));
    }
}
