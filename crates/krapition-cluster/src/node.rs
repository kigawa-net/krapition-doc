//! Node runtime: TCP mesh, heartbeat gossip, log replication, failover,
//! voluntary migration. One writer per chunk; on partition the affected
//! side stops (v0.2 §9) so two writers can never diverge.

use crate::byzantine::{
    ByzantineError, NodeIdentity, StatementKey, proof_digest, statement_key,
    verify_equivocation_proof, verify_signed_statement,
};
use crate::membership::Membership;
use crate::node_id::NodeId;
use crate::transport::{BoxStream, TransportError, boxed, read_message};
use crate::tls::{TlsConfig, TlsState};
use krapition_physics::{AppliedEvent, Chunk, Event, Snapshot, krapition_ecs::World};
use krapition_protocol::{
    ChunkCommitPayload, ChunkId, ClientSnapshotPayload, EquivocationProofPayload,
    HeartbeatPayload, LogAckPayload, LogBatchPayload, Message, MsgType, OwnershipAckPayload,
    OwnershipClaimPayload, OwnedHint, PeerHint, PingPayload, PongPayload, ProofDataPayload,
    SignedStatementPayload, SnapshotDataPayload, SnapshotRequestPayload, Statement,
};
use krapition_region::Bounds;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::task::JoinHandle;

#[derive(Debug)]
pub(crate) enum Role {
    Active { chunk: Chunk, epoch: u64 },
    Standby {
        chunk: Chunk,
        epoch: u64,
        owner: NodeId,
        expected_seq: u64,
    },
    Frozen { snapshot: Snapshot, epoch: u64 },
}

/// v0.2 §6 / v0.3-3: periodic snapshot cadence — an Active chunk takes a
/// fresh snapshot once it has applied this many log entries past the last
/// snapshot, then compacts the log to [`COMPACT_KEEP_N`] entries.
pub const SNAPSHOT_EVERY_N: u64 = 1000;
/// Log entries retained on the Active side after compaction.
pub const COMPACT_KEEP_N: usize = 1000;
/// v0.3-4: default failure-detection timing. Dead timeout is 5x the
/// heartbeat interval (design §15-4: 3〜5 heartbeat intervals).
pub const DEFAULT_HB_INTERVAL: Duration = Duration::from_millis(100);
pub const DEFAULT_DEAD_TIMEOUT: Duration = Duration::from_millis(500);
/// Wide-area (WAN) timing for links with RTT 10-100ms (wide-area.md).
/// Heartbeats are spaced far above the RTT so latency does not masquerade
/// as failure, and the dead timeout is 10x (not 5x) the interval so
/// 200-500ms delay spikes do not trigger false failovers.
pub const WIDE_AREA_HB_INTERVAL: Duration = Duration::from_millis(500);
pub const WIDE_AREA_DEAD_TIMEOUT: Duration = Duration::from_millis(5000);
/// v0.3-4 (continued): operation timeouts. All are generous upper bounds,
/// an order of magnitude above failure detection, so transient stalls take
/// the local-fallback path instead of hanging a task forever:
/// - `FIRST_MESSAGE_TIMEOUT`: new socket must deliver the hello (peer id)
/// - `CLAIM_ACK_TIMEOUT` / `HANDOFF_ACK_TIMEOUT`: ownership/handoff round trips
/// - `DIAL_COOLDOWN`: minimum gap between redials of the same address
pub const FIRST_MESSAGE_TIMEOUT: Duration = Duration::from_secs(5);
pub const CLAIM_ACK_TIMEOUT: Duration = Duration::from_secs(5);
pub const HANDOFF_ACK_TIMEOUT: Duration = Duration::from_secs(5);
pub const DIAL_COOLDOWN: Duration = Duration::from_secs(1);

impl Role {
    fn epoch(&self) -> u64 {
        match self {
            Role::Active { epoch, .. }
            | Role::Standby { epoch, .. }
            | Role::Frozen { epoch, .. } => *epoch,
        }
    }
}

#[derive(Debug)]
pub enum NodeError {
    Transport(TransportError),
    NotActive(ChunkId),
    NoRole(ChunkId),
    ClaimRejected,
    Timeout,
    ShutDown,
    BadTime(String),
    InvalidArg(String),
}

impl std::fmt::Display for NodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NodeError::Transport(e) => write!(f, "transport: {e}"),
            NodeError::NotActive(c) => write!(f, "chunk {c} is not active here"),
            NodeError::NoRole(c) => write!(f, "no role for chunk {c}"),
            NodeError::ClaimRejected => write!(f, "ownership claim rejected"),
            NodeError::Timeout => write!(f, "timed out waiting for peer"),
            NodeError::ShutDown => write!(f, "node is shut down"),
            NodeError::BadTime(e) => write!(f, "bad time advance: {e}"),
            NodeError::InvalidArg(e) => write!(f, "invalid argument: {e}"),
        }
    }
}

impl std::error::Error for NodeError {}

/// 動的リサイズ（分割）の結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitReport {
    pub chunk: ChunkId,
    pub new_chunk: ChunkId,
    /// 新しいチャンクへ移ったエンティティ数
    pub moved: usize,
    /// 元のチャンクに残ったエンティティ数
    pub remaining: usize,
    /// 平面をまたいで切ったボンド数
    pub cut_bonds: usize,
}

/// 動的リサイズ（統合）の結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeReport {
    pub keep: ChunkId,
    pub absorbed: ChunkId,
    /// 統合後のエンティティ数
    pub entities: usize,
}

/// Site grouping configuration (wide-area.md §4-2): peers advertising the
/// same `site` label use the dense local timing; peers in other sites (or
/// without a label) use the sparse remote timing.
#[derive(Debug, Clone)]
pub struct SiteConfig {
    pub site: String,
    /// Heartbeat interval toward same-site peers.
    pub local_hb: Duration,
    /// Dead timeout toward same-site peers.
    pub local_dead: Duration,
    /// Heartbeat interval toward other-site peers.
    pub remote_hb: Duration,
    /// Dead timeout toward other-site peers.
    pub remote_dead: Duration,
    /// Send border ghosts to cross-site neighbors every Nth sync round
    /// (staggered by chunk id; 1 = every round). Handoffs are never
    /// thinned. See `boundary.rs` / wide-area.md §4-3.
    pub remote_ghost_every: u32,
}

/// One chunk's delivery snapshot inputs: (chunk, bounds, epoch, seq, time,
/// state_hash, history_hash, projected entities).
type DeliveryChunk = (
    ChunkId,
    Bounds,
    u64,
    u64,
    f64,
    [u8; 32],
    [u8; 32],
    Vec<krapition_protocol::GhostEntity>,
);

pub struct Node {
    id: NodeId,
    /// Ed25519 identity; `id` is derived from its public key (byzantine.rs).
    identity: NodeIdentity,
    /// Latest signed statement per (signer, slot) for equivocation detection.
    observed_statements:
        std::sync::Mutex<HashMap<(NodeId, StatementKey), SignedStatementPayload>>,
    /// Verified equivocation proofs collected so far.
    equivocation_proofs: std::sync::Mutex<Vec<EquivocationProofPayload>>,
    /// Digests of proofs already processed (gossip dedup).
    seen_proofs: std::sync::Mutex<HashSet<[u8; 32]>>,
    /// Nodes expelled after cryptographic evidence of equivocation.
    expelled: std::sync::Mutex<HashSet<NodeId>>,
    advertise_addr: String,
    /// Heartbeat interval: the local (same-site) cadence when site
    /// grouping is on, the only cadence otherwise.
    hb_interval: Duration,
    /// Cross-site heartbeat cadence (== `hb_interval` without grouping).
    remote_hb: Duration,
    /// My site label, gossiped in `PeerHint.site` (None = ungrouped).
    pub(crate) site: Option<String>,
    /// Cross-site ghost cadence (1 = every sync round; no grouping).
    pub(crate) remote_ghost_every: u32,
    /// Per-chunk sync round counter (ghost cadence stagger, §4-3).
    pub(crate) sync_rounds: std::sync::Mutex<HashMap<ChunkId, u64>>,
    membership: Mutex<Membership>,
    pub(crate) roles: Mutex<HashMap<ChunkId, Role>>,
    pub(crate) pending_snaps: Mutex<HashMap<ChunkId, Snapshot>>,
    peers_tx: Mutex<HashMap<NodeId, mpsc::UnboundedSender<Vec<u8>>>>,
    /// Last heartbeat sent per connected peer; drives the per-peer adaptive
    /// cadence (wide-area.md §4-1). Cleared when the peer disconnects.
    hb_last_sent: Mutex<HashMap<NodeId, std::time::Instant>>,
    sent: Mutex<HashMap<(ChunkId, NodeId), u64>>,
    acked: Mutex<HashMap<(ChunkId, NodeId), u64>>,
    pending_claims: Mutex<HashMap<(ChunkId, u64), oneshot::Sender<bool>>>,
    dialing: Mutex<HashSet<String>>,
    dial_cooldown: Mutex<HashMap<String, std::time::Instant>>,
    shutdown: AtomicBool,
    tasks: Mutex<Vec<JoinHandle<()>>>,
    tls: Option<TlsState>,
    inbox_tx: mpsc::UnboundedSender<(NodeId, Message)>,
    // Phase 3: spatial bounds, adjacency, ghost stores, handoff acks.
    pub(crate) bounds: Mutex<HashMap<ChunkId, Bounds>>,
    pub(crate) neighbors: Mutex<HashMap<ChunkId, Vec<crate::boundary::Neighbor>>>,
    pub(crate) ghosts: Mutex<HashMap<(ChunkId, ChunkId), Vec<krapition_protocol::GhostEntity>>>,
    /// Last ghost set sent per (mine, neighbor) chunk (v0.3-1). A sync round
    /// skips the GhostBatch when the border is static; the receiver's
    /// replace-semantics store stays valid because only identical resends
    /// are suppressed.
    pub(crate) ghost_baseline: Mutex<HashMap<(ChunkId, ChunkId), Vec<krapition_protocol::GhostEntity>>>,
    pub(crate) pending_handoffs: Mutex<HashMap<(ChunkId, u128), oneshot::Sender<bool>>>,
    /// Latest periodic snapshot per active chunk (v0.2 §6). Refreshed every
    /// [`SNAPSHOT_EVERY_N`] applied events by [`Node::step_chunk_until`];
    /// served to lagging standbys that outran the compacted log.
    snap_cache: Mutex<HashMap<ChunkId, Snapshot>>,
    /// Replay proof base per active chunk: state at `chunk.log_base()`
    /// (verifiable delivery, docs/verifiable-delivery.md). Updated with the
    /// previous periodic snapshot whenever the log is compacted.
    proof_bases: Mutex<HashMap<ChunkId, Snapshot>>,
    /// Peers hosting a Standby replica of each chunk I serve as Active
    /// (auto standby re-replication, docs/wide-area.md §4-4). Recorded on
    /// snapshot sends; cleaned when a host dies.
    standby_hosts: Mutex<HashMap<ChunkId, HashSet<NodeId>>>,
    /// When enabled, Active chunks that lost all standby hosts (owner
    /// promotion, standby failure, expulsion) automatically place a new
    /// standby on a best candidate peer (`docs/wide-area.md` §4-4).
    auto_standby: std::sync::atomic::AtomicBool,
    /// Gossiped ownership facts (uri-routing-v0.2 §5-1): highest epoch seen
    /// per chunk, minus chunks I manage myself (my roles win).
    ownership: Mutex<HashMap<ChunkId, (NodeId, u64)>>,
    msg_sent: Mutex<[u64; MsgType::COUNT]>,
    msg_recv: Mutex<[u64; MsgType::COUNT]>,
    tls_failures: Mutex<TlsFailures>,
    role_events: Mutex<RoleEvents>,
    /// チャンクごとの累計作業時間（ns）。step / with_world_mut / sync_round の
    /// 実行時間を積算し、take_chunk_loads() で負荷サンプルとして取り出す。
    /// std::Mutex（await 中は持たない短いロック）。
    pub(crate) work: std::sync::Mutex<HashMap<ChunkId, u64>>,
    /// MMO クライアントの最新視点（クライアント ID → 位置）。`Viewpoint`
    /// メッセージで更新し、切断時に掃除する。
    viewpoints: Mutex<HashMap<NodeId, [f64; 3]>>,
    /// クライアント配信の帯域別集計。
    delivery: std::sync::Mutex<crate::delivery::DeliveryStats>,
    /// Optional append-only audit sink (security-v0.2 §3); set at runtime.
    audit: Mutex<Option<crate::audit::AuditLog>>,
    /// In-flight RTT probes: `(peer, nonce) -> sent_at` (wide-area.md §4-1).
    /// Entries are dropped on reply or aged out at the next probe round.
    pending_pings: Mutex<HashMap<(NodeId, u64), std::time::Instant>>,
    /// Nonce source for [`Message::Ping`].
    probe_nonce: std::sync::atomic::AtomicU64,
    /// Test-only link impairment (delay + stall), `chaos.rs`. Absent from
    /// production builds so the frame pump costs nothing there.
    #[cfg(test)]
    chaos: std::sync::Arc<crate::chaos::LinkChaos>,
}

/// TLS handshake failure counters (security-v0.2 §3 audit hook).
/// `accept` counts failed server-side accepts, `dial` failed client-side
/// connects. Plaintext nodes never increment these.
#[derive(Debug, Clone, Copy, Default)]
pub struct TlsFailures {
    pub accept: u64,
    pub dial: u64,
}

/// Ownership/liveness event counters (security-v0.2 §3 audit hook).
/// Each maps 1:1 to an auditable event: claim verdicts, failover
/// promotions, completed voluntary migrations, peers observed dead.
#[derive(Debug, Clone, Copy, Default)]
pub struct RoleEvents {
    pub claims_accepted: u64,
    pub claims_rejected: u64,
    pub failover_promotions: u64,
    pub migrations_completed: u64,
    pub partitions_observed: u64,
}

impl Node {
    /// Bind (use `127.0.0.1:0` for an ephemeral port) and start background
    /// tasks. `bootstrap` addrs are dialed immediately.
    pub async fn start(
        listen: &str,
        bootstrap: Vec<String>,
        hb_interval: Duration,
        dead_timeout: Duration,
    ) -> Arc<Self> {
        Self::start_inner(listen, bootstrap, hb_interval, dead_timeout, None, None).await
    }

    /// Start with site grouping (wide-area.md §4-2): same-site peers use
    /// `cfg.local_hb` / `cfg.local_dead`; cross-site peers use
    /// `cfg.remote_hb` / `cfg.remote_dead`. The site label is gossiped in
    /// heartbeats (`PeerHint.site`, protocol v6).
    pub async fn start_sited(listen: &str, bootstrap: Vec<String>, cfg: SiteConfig) -> Arc<Self> {
        Self::start_inner(
            listen,
            bootstrap,
            cfg.local_hb,
            cfg.remote_dead,
            Some(cfg),
            None,
        )
        .await
    }

    /// Same as [`Node::start`] but wraps every connection in mutual TLS.
    pub async fn start_tls(
        listen: &str,
        bootstrap: Vec<String>,
        hb_interval: Duration,
        dead_timeout: Duration,
        tls: TlsConfig,
    ) -> Result<Arc<Self>, String> {
        let state = TlsState::new(&tls).map_err(|e| format!("tls: {e:?}"))?;
        Ok(Self::start_inner(listen, bootstrap, hb_interval, dead_timeout, None, Some(state)).await)
    }

    async fn start_inner(
        listen: &str,
        bootstrap: Vec<String>,
        hb_interval: Duration,
        dead_timeout: Duration,
        site: Option<SiteConfig>,
        tls: Option<TlsState>,
    ) -> Arc<Self> {
        let listener = TcpListener::bind(listen).await.expect("bind");
        let advertise_addr = listener.local_addr().expect("local addr").to_string();
        let identity = NodeIdentity::generate();
        let id = identity.node_id();
        let (inbox_tx, mut inbox_rx) = mpsc::unbounded_channel::<(NodeId, Message)>();
        let mut membership = Membership::new(id, dead_timeout);
        if let Some(c) = &site {
            membership.configure_site(c.site.clone(), c.local_dead);
        }
        let node = Arc::new(Self {
            id,
            identity,
            observed_statements: std::sync::Mutex::new(HashMap::new()),
            equivocation_proofs: std::sync::Mutex::new(Vec::new()),
            seen_proofs: std::sync::Mutex::new(HashSet::new()),
            expelled: std::sync::Mutex::new(HashSet::new()),
            advertise_addr,
            hb_interval,
            remote_hb: site.as_ref().map(|c| c.remote_hb).unwrap_or(hb_interval),
            site: site.as_ref().map(|c| c.site.clone()),
            remote_ghost_every: site
                .as_ref()
                .map(|c| c.remote_ghost_every.max(1))
                .unwrap_or(1),
            sync_rounds: std::sync::Mutex::new(HashMap::new()),
            membership: Mutex::new(membership),
            roles: Mutex::new(HashMap::new()),
            pending_snaps: Mutex::new(HashMap::new()),
            peers_tx: Mutex::new(HashMap::new()),
            hb_last_sent: Mutex::new(HashMap::new()),
            sent: Mutex::new(HashMap::new()),
            acked: Mutex::new(HashMap::new()),
            pending_claims: Mutex::new(HashMap::new()),
            dialing: Mutex::new(HashSet::new()),
            dial_cooldown: Mutex::new(HashMap::new()),
            shutdown: AtomicBool::new(false),
            tasks: Mutex::new(Vec::new()),
            tls,
            inbox_tx,
            bounds: Mutex::new(HashMap::new()),
            neighbors: Mutex::new(HashMap::new()),
            ghosts: Mutex::new(HashMap::new()),
            ghost_baseline: Mutex::new(HashMap::new()),
            pending_handoffs: Mutex::new(HashMap::new()),
            snap_cache: Mutex::new(HashMap::new()),
            proof_bases: Mutex::new(HashMap::new()),
            standby_hosts: Mutex::new(HashMap::new()),
            auto_standby: std::sync::atomic::AtomicBool::new(false),
            ownership: Mutex::new(HashMap::new()),
            msg_sent: Mutex::new([0; MsgType::COUNT]),
            msg_recv: Mutex::new([0; MsgType::COUNT]),
            tls_failures: Mutex::new(TlsFailures::default()),
            role_events: Mutex::new(RoleEvents::default()),
            work: std::sync::Mutex::new(HashMap::new()),
            viewpoints: Mutex::new(HashMap::new()),
            delivery: std::sync::Mutex::new(crate::delivery::DeliveryStats::default()),
            audit: Mutex::new(None),
            pending_pings: Mutex::new(HashMap::new()),
            probe_nonce: std::sync::atomic::AtomicU64::new(1),
            #[cfg(test)]
            chaos: crate::chaos::LinkChaos::new(),
        });
        // Single dispatcher: connection pumps forward decoded messages here,
        // so handler futures never nest inside transport futures (no cycles).
        {
            let me = node.clone();
            let h = tokio::spawn(async move {
                while let Some((_peer, msg)) = inbox_rx.recv().await {
                    if me.is_shut_down() {
                        break;
                    }
                    me.clone().handle_message(msg).await;
                }
            });
            node.tasks.lock().await.push(h);
        }
        // Accept loop.
        {
            let me = node.clone();
            let h = tokio::spawn(async move {
                loop {
                    if me.is_shut_down() {
                        break;
                    }
                    let Ok((stream, _)) = listener.accept().await else {
                        break;
                    };
                    me.clone().handle_accept(stream).await;
                }
            });
            node.tasks.lock().await.push(h);
        }
        // Heartbeat loop. Ticks at the local cadence; each round sends to
        // the connected peers that are due under their own effective
        // interval: configured local/remote cadence, raised by measured
        // RTT (wide-area.md §4-1, §4-2).
        {
            let me = node.clone();
            let h = tokio::spawn(async move {
                let mut tick = tokio::time::interval_at(
                    tokio::time::Instant::now() + me.hb_interval,
                    me.hb_interval,
                );
                loop {
                    if me.is_shut_down() {
                        break;
                    }
                    tick.tick().await;
                    me.clone().heartbeat_round().await;
                }
            });
            node.tasks.lock().await.push(h);
        }
        // RTT probe loop (wide-area.md §4-1): one Ping per connected peer
        // every 10 heartbeat intervals — cheap next to heartbeats, and it
        // scales with the configured timing (200ms on test links, 5s on
        // wide-area ones).
        {
            let me = node.clone();
            let h = tokio::spawn(async move {
                let mut tick = tokio::time::interval_at(
                    tokio::time::Instant::now() + me.hb_interval * 10,
                    me.hb_interval * 10,
                );
                loop {
                    if me.is_shut_down() {
                        break;
                    }
                    tick.tick().await;
                    me.probe_round().await;
                }
            });
            node.tasks.lock().await.push(h);
        }
        for addr in bootstrap {
            let n = node.clone();
            tokio::spawn(async move {
                n.dial(addr).await;
            });
        }
        node
    }

    /// Same as [`Node::start`] with the documented default timing
    /// ([`DEFAULT_HB_INTERVAL`], [`DEFAULT_DEAD_TIMEOUT`]).
    pub async fn start_default(listen: &str, bootstrap: Vec<String>) -> Arc<Self> {
        Self::start(listen, bootstrap, DEFAULT_HB_INTERVAL, DEFAULT_DEAD_TIMEOUT).await
    }

    /// Same as [`Node::start`] with wide-area timing
    /// ([`WIDE_AREA_HB_INTERVAL`], [`WIDE_AREA_DEAD_TIMEOUT`]) for links
    /// with RTT 10-100ms. See `docs/wide-area.md`.
    pub async fn start_wide_area(listen: &str, bootstrap: Vec<String>) -> Arc<Self> {
        Self::start(
            listen,
            bootstrap,
            WIDE_AREA_HB_INTERVAL,
            WIDE_AREA_DEAD_TIMEOUT,
        )
        .await
    }

    pub fn my_id(&self) -> NodeId {
        self.id
    }
    /// Ed25519 public key of this node (the node id is derived from it).
    pub fn node_public_key(&self) -> [u8; 32] {
        self.identity.public_key()
    }

    /// Sign a statement with this node's Ed25519 identity.
    pub fn sign_statement(&self, statement: Statement) -> SignedStatementPayload {
        self.identity.sign(statement)
    }

    /// Signed log-head statement for this node's current chunk replica
    /// (Active, Standby or Frozen), if any.
    pub async fn signed_chunk_head(&self, chunk_id: ChunkId) -> Option<SignedStatementPayload> {
        let commit = self.chunk_commit(chunk_id).await?;
        Some(self.sign_statement(Statement::LogHead {
            chunk: commit.chunk,
            epoch: commit.epoch,
            seq: commit.seq,
            time: commit.time,
            state_hash: commit.state_hash,
            history_hash: commit.history_hash,
        }))
    }

    fn sign_snapshot_head(
        &self,
        chunk: ChunkId,
        epoch: u64,
        snapshot: &Snapshot,
    ) -> SignedStatementPayload {
        self.sign_statement(Statement::LogHead {
            chunk,
            epoch,
            seq: snapshot.seq,
            time: snapshot.time,
            state_hash: krapition_physics::state_hash(
                &snapshot.world,
                snapshot.time,
                snapshot.seq,
                snapshot.gravity,
            ),
            history_hash: snapshot.history_hash,
        })
    }

    /// Enable/disable automatic standby re-replication (docs/wide-area.md
    /// §4-4): Active chunks that lose all standby hosts (owner promotion,
    /// standby failure, Byzantine expulsion, claim takeover) place a new
    /// standby on the best candidate peer. Default: disabled.
    pub fn set_auto_standby(&self, enabled: bool) {
        self.auto_standby
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn auto_standby_enabled(&self) -> bool {
        self.auto_standby
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Peers currently recorded as hosting a Standby replica of `chunk`
    /// (sorted). Recorded when this node sends them a chunk snapshot.
    pub async fn standby_hosts_of(&self, chunk_id: ChunkId) -> Vec<NodeId> {
        let mut v: Vec<NodeId> = self
            .standby_hosts
            .lock()
            .await
            .get(&chunk_id)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        v.sort();
        v
    }

    /// Owner recorded on my Standby replica of `chunk`, if any.
    pub async fn standby_owner(&self, chunk_id: ChunkId) -> Option<NodeId> {
        match self.roles.lock().await.get(&chunk_id) {
            Some(Role::Standby { owner, .. }) => Some(*owner),
            _ => None,
        }
    }

    /// Replicate an Active chunk's snapshot to `peer`, staging a Standby
    /// replica there (the receiver stages on `SnapshotData` when it has no
    /// role). Returns the snapshot seq. Records `peer` as a standby host.
    pub async fn replicate_standby_to(
        &self,
        chunk_id: ChunkId,
        peer: NodeId,
    ) -> Result<u64, NodeError> {
        let (snapshot, epoch) = {
            let roles = self.roles.lock().await;
            match roles.get(&chunk_id) {
                Some(Role::Active { chunk, epoch }) => (chunk.snapshot(), *epoch),
                _ => return Err(NodeError::NotActive(chunk_id)),
            }
        };
        let seq = snapshot.seq;
        self.send_standby_snapshot(chunk_id, epoch, &snapshot, peer)
            .await?;
        Ok(seq)
    }

    /// Pick the best alive peer without a standby host record for this
    /// chunk (site failure-domain rules via [`Node::standby_candidates`])
    /// and stage a Standby replica there. `Ok(None)` when no candidate or
    /// the chunk is not Active here.
    pub async fn ensure_standby(&self, chunk_id: ChunkId) -> Result<Option<NodeId>, NodeError> {
        let (snapshot, epoch) = {
            let roles = self.roles.lock().await;
            match roles.get(&chunk_id) {
                Some(Role::Active { chunk, epoch }) => (chunk.snapshot(), *epoch),
                _ => return Ok(None),
            }
        };
        let existing = self
            .standby_hosts
            .lock()
            .await
            .get(&chunk_id)
            .cloned()
            .unwrap_or_default();
        for peer in self.standby_candidates(self.id).await {
            if peer == self.id || existing.contains(&peer) || self.is_expelled(peer) {
                continue;
            }
            match self
                .send_standby_snapshot(chunk_id, epoch, &snapshot, peer)
                .await
            {
                Ok(_) => {
                    self.audit_event(
                        "standby_placed",
                        Some(chunk_id),
                        Some(epoch),
                        format!("host {peer}"),
                    )
                    .await;
                    return Ok(Some(peer));
                }
                // Connection vanished between liveness and send; try the
                // next candidate.
                Err(_) => continue,
            }
        }
        Ok(None)
    }

    async fn send_standby_snapshot(
        &self,
        chunk_id: ChunkId,
        epoch: u64,
        snapshot: &Snapshot,
        peer: NodeId,
    ) -> Result<u64, NodeError> {
        let head = self.sign_snapshot_head(chunk_id, epoch, snapshot);
        self.send_to(
            peer,
            epoch,
            snapshot.seq,
            &Message::SnapshotData {
                source: self.id.0,
                epoch,
                payload: Box::new(SnapshotDataPayload {
                    chunk: chunk_id,
                    snapshot: snapshot.clone(),
                    head,
                }),
            },
        )
        .await?;
        self.sent.lock().await.insert((chunk_id, peer), snapshot.seq);
        self.standby_hosts
            .lock()
            .await
            .entry(chunk_id)
            .or_default()
            .insert(peer);
        Ok(snapshot.seq)
    }

    /// True when `id` has been expelled after equivocation evidence.
    pub fn is_expelled(&self, id: NodeId) -> bool {
        self.expelled
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&id)
    }

    pub fn expelled_nodes(&self) -> Vec<NodeId> {
        let mut v: Vec<NodeId> = self
            .expelled
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .collect();
        v.sort();
        v
    }

    pub fn equivocation_proofs(&self) -> Vec<EquivocationProofPayload> {
        self.equivocation_proofs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Record a signed statement for `signer` and return an equivocation
    /// proof if it contradicts an earlier statement in the same slot.
    fn note_statement(
        &self,
        signed: &SignedStatementPayload,
        signer: NodeId,
    ) -> Option<EquivocationProofPayload> {
        let key = (signer, statement_key(&signed.statement));
        let mut observed = self
            .observed_statements
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match observed.get(&key) {
            None => {
                observed.insert(key, signed.clone());
                None
            }
            Some(prev) => match (&prev.statement, &signed.statement) {
                (
                    Statement::LogHead { seq: prev_seq, .. },
                    Statement::LogHead { seq: new_seq, .. },
                ) => {
                    if new_seq == prev_seq {
                        if prev.statement.signing_bytes() == signed.statement.signing_bytes() {
                            None
                        } else {
                            Some(EquivocationProofPayload {
                                accused: signer.0,
                                first: prev.clone(),
                                second: signed.clone(),
                            })
                        }
                    } else if new_seq > prev_seq {
                        observed.insert(key, signed.clone());
                        None
                    } else {
                        // Stale lower-seq statement: ignore, no proof.
                        None
                    }
                }
                _ => {
                    if prev.statement.signing_bytes() == signed.statement.signing_bytes() {
                        None
                    } else {
                        Some(EquivocationProofPayload {
                            accused: signer.0,
                            first: prev.clone(),
                            second: signed.clone(),
                        })
                    }
                }
            },
        }
    }

    /// Verify a signed statement, require it to come from `sender`, record
    /// it, and auto-expel on contradiction. Returns the verified signer id.
    async fn admit_statement(
        &self,
        signed: &SignedStatementPayload,
        sender: NodeId,
    ) -> Result<NodeId, ByzantineError> {
        let signer = verify_signed_statement(signed)?;
        if signer != sender {
            return Err(ByzantineError::SignerMismatch {
                expected: sender,
                derived: signer,
            });
        }
        if let Some(proof) = self.note_statement(signed, signer) {
            let _ = self.observe_evidence(proof).await;
        }
        Ok(signer)
    }

    /// Verify an equivocation proof, record it, expel the accused node and
    /// gossip the proof to remaining peers. Returns true if newly expelled.
    pub async fn observe_evidence(
        &self,
        proof: EquivocationProofPayload,
    ) -> Result<bool, ByzantineError> {
        let accused = verify_equivocation_proof(&proof)?;
        let digest = proof_digest(&proof);
        {
            let mut seen = self
                .seen_proofs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !seen.insert(digest) {
                return Ok(false);
            }
            self.equivocation_proofs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(proof.clone());
        }
        if accused == self.id {
            return Ok(false);
        }
        let newly = self
            .expelled
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(accused);
        if !newly {
            return Ok(false);
        }
        self.membership.lock().await.remove_peer(&accused);
        self.peers_tx.lock().await.remove(&accused);
        self.pending_pings
            .lock()
            .await
            .retain(|(peer, _), _| *peer != accused);
        self.role_events.lock().await.partitions_observed += 1;
        let chunk = proof.first.statement.chunk();
        let epoch = proof.first.statement.epoch();
        self.audit_event(
            "node_expelled",
            Some(chunk),
            Some(epoch),
            format!("accused {}", accused.hex()),
        )
        .await;
        self.broadcast(
            0,
            0,
            &Message::EquivocationProof {
                source: self.id.0,
                payload: Box::new(proof),
            },
        )
        .await;
        // Byzantine expulsion is treated like a permanent failure for
        // ownership: standbys of the accused owner promote with epoch+1.
        self.on_peers_dead(vec![accused]).await;
        Ok(true)
    }

    pub fn addr(&self) -> &str {
        &self.advertise_addr
    }
    pub fn is_shut_down(&self) -> bool {
        self.shutdown.load(Ordering::Relaxed)
    }

    pub async fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let mut tasks = self.tasks.lock().await;
        for t in tasks.drain(..) {
            t.abort();
        }
    }

    // ---- chunk roles ----

    pub async fn add_active_chunk(&self, chunk_id: ChunkId, chunk: Chunk, epoch: u64) {
        let base = chunk.snapshot();
        self.roles
            .lock()
            .await
            .insert(chunk_id, Role::Active { chunk, epoch });
        self.proof_bases.lock().await.insert(chunk_id, base);
    }

    pub async fn add_standby_chunk(
        &self,
        chunk_id: ChunkId,
        chunk: Chunk,
        epoch: u64,
        owner: NodeId,
    ) {
        let expected = chunk.seq();
        self.roles.lock().await.insert(
            chunk_id,
            Role::Standby {
                chunk,
                epoch,
                owner,
                expected_seq: expected,
            },
        );
        // Standbys answer commitments, not replay proofs (proof_bases are
        // maintained for the Active writer's event log).
        self.proof_bases.lock().await.remove(&chunk_id);
    }

    pub async fn is_active(&self, chunk_id: ChunkId) -> bool {
        matches!(
            self.roles.lock().await.get(&chunk_id),
            Some(Role::Active { .. })
        )
    }

    pub async fn role_epoch(&self, chunk_id: ChunkId) -> Option<u64> {
        self.roles.lock().await.get(&chunk_id).map(Role::epoch)
    }

    pub async fn chunk_seq(&self, chunk_id: ChunkId) -> Option<u64> {        match self.roles.lock().await.get(&chunk_id) {
            Some(Role::Active { chunk, .. }) | Some(Role::Standby { chunk, .. }) => {
                Some(chunk.seq())
            }
            Some(Role::Frozen { snapshot, .. }) => Some(snapshot.seq),
            None => None,
        }
    }

    /// Advance an active chunk's simulation time (test/simulation driver).
    pub async fn step_chunk_until(&self, chunk_id: ChunkId, t: f64) -> Result<(), NodeError> {
        let t0 = Instant::now();
        // Read the snapshot cadence point first so the roles lock is never
        // held while awaiting the cache lock (lock order: cache, then roles).
        let cached_seq = self
            .snap_cache
            .lock()
            .await
            .get(&chunk_id)
            .map(|s| s.seq)
            .unwrap_or(0);
        let (result, snap) = {
            let mut roles = self.roles.lock().await;
            match roles.get_mut(&chunk_id) {
                Some(Role::Active { chunk, .. }) => {
                    let r = chunk
                        .step_until(t)
                        .map_err(|e| NodeError::BadTime(e.to_string()));
                    let snap = if r.is_ok()
                        && chunk.seq().saturating_sub(cached_seq) >= SNAPSHOT_EVERY_N
                    {
                        let s = chunk.snapshot();
                        // Keep the log from the previous periodic snapshot
                        // (the new proof base) so replays stay contiguous
                        // (verifiable delivery); normally this is exactly
                        // COMPACT_KEEP_N entries.
                        let keep = chunk.seq().saturating_sub(cached_seq) as usize;
                        chunk.compact_log(keep);
                        Some(s)
                    } else {
                        None
                    };
                    (r, snap)
                }
                Some(_) => (Err(NodeError::NotActive(chunk_id)), None),
                None => (Err(NodeError::NoRole(chunk_id)), None),
            }
        };
        if let Some(s) = snap {
            let prev = self.snap_cache.lock().await.insert(chunk_id, s);
            if let Some(prev) = prev {
                // The previous periodic snapshot becomes the base of the
                // retained log window (compact_log above kept its tail).
                self.proof_bases.lock().await.insert(chunk_id, prev);
            }
        }
        self.add_chunk_work(chunk_id, t0);
        result
    }

    pub async fn clone_world(&self, chunk_id: ChunkId) -> Option<World> {
        match self.roles.lock().await.get(&chunk_id) {
            Some(Role::Active { chunk, .. }) | Some(Role::Standby { chunk, .. }) => {
                Some(chunk.world().clone())
            }
            Some(Role::Frozen { snapshot, .. }) => Some(snapshot.world.clone()),
            None => None,
        }
    }

    /// ゲーム統合用: アクティブなチャンクの World へ可変アクセスする。
    /// 外力の適用（サンドボックスの吸引/反発）や実行時の粒子生成に使う。
    /// roles ロックを保持してクロージャを呼ぶので、重い処理を入れないこと。
    pub async fn with_world_mut<R>(
        &self,
        chunk_id: ChunkId,
        f: impl FnOnce(&mut World) -> R,
    ) -> Option<R> {
        let t0 = Instant::now();
        let out = {
            let mut roles = self.roles.lock().await;
            match roles.get_mut(&chunk_id) {
                Some(Role::Active { chunk, .. }) => Some(f(chunk.world_mut())),
                _ => None,
            }
        };
        self.add_chunk_work(chunk_id, t0);
        out
    }

    /// 負荷会計: この呼び出しに掛かった時間をチャンクへ積算する。
    /// std::Mutex の短いロック（await はしない）。
    pub(crate) fn add_chunk_work(&self, chunk_id: ChunkId, t0: Instant) {
        let ns = t0.elapsed().as_nanos() as u64;
        let mut map = self.work.lock().unwrap_or_else(|e| e.into_inner());
        *map.entry(chunk_id).or_insert(0) += ns;
    }

    /// チャンクごとの負荷スナップショットを取得して会計をリセットする。
    /// 返るのはこのノードがロールを持つチャンクの (chunk, work_ns, entities)。
    /// work_ns は前回の呼び出しからの増分（step / 物理 / 同期に掛かった実時間）、
    /// entities は生存エンティティ数。所有権が移ったチャンクは新しい所有者が報告する。
    pub async fn take_chunk_loads(&self) -> Vec<(ChunkId, u64, usize)> {
        let mut work = std::mem::take(&mut *self.work.lock().unwrap_or_else(|e| e.into_inner()));
        let roles = self.roles.lock().await;
        let mut out: Vec<(ChunkId, u64, usize)> = roles
            .iter()
            .map(|(id, r)| {
                let entities = match r {
                    Role::Active { chunk, .. } | Role::Standby { chunk, .. } => {
                        chunk.world().alive_count()
                    }
                    Role::Frozen { snapshot, .. } => snapshot.world.alive_count(),
                };
                (*id, work.remove(id).unwrap_or(0), entities)
            })
            .collect();
        out.sort_by_key(|x| x.0);
        out
    }

    pub async fn acked_seq(&self, chunk_id: ChunkId, peer: NodeId) -> u64 {
        *self
            .acked
            .lock()
            .await
            .get(&(chunk_id, peer))
            .unwrap_or(&0)
    }

    pub async fn alive_peers(&self) -> Vec<NodeId> {
        let m = self.membership.lock().await;
        m.known_peers()
            .into_iter()
            .filter_map(|(id, _)| m.is_alive(&id).then_some(id))
            .collect()
    }

    // ---- replication ----

    /// Send unsent log entries of an active chunk to one peer.
    /// Returns the new tip (or current tip if nothing was new).
    ///
    /// If the peer's next entries were compacted away (v0.3-3), a live
    /// snapshot goes instead: the standby's forward-only restore plus the
    /// reset `sent` pointer keep replication moving.
    pub async fn flush_chunk_to(
        &self,
        chunk_id: ChunkId,
        peer: NodeId,
    ) -> Result<u64, NodeError> {
        enum Flush {
            Batch(LogBatchPayload),
            Snapshot {
                snapshot: Box<Snapshot>,
                epoch: u64,
                head: SignedStatementPayload,
            },
            Empty,
        }
        let flush = {
            let roles = self.roles.lock().await;
            let sent = self.sent.lock().await;
            match roles.get(&chunk_id) {
                Some(Role::Active { chunk, epoch }) => {
                    let from = sent.get(&(chunk_id, peer)).copied().unwrap_or(0);
                    if from < chunk.log_base() {
                        let snapshot = chunk.snapshot();
                        let head = self.sign_snapshot_head(chunk_id, *epoch, &snapshot);
                        Flush::Snapshot {
                            snapshot: Box::new(snapshot),
                            epoch: *epoch,
                            head,
                        }
                    } else {
                        let events: Vec<AppliedEvent> = chunk
                            .log()
                            .iter()
                            .filter(|e| e.seq > from)
                            .cloned()
                            .collect();
                        if events.is_empty() {
                            Flush::Empty
                        } else {
                            let from_seq = events[0].seq;
                            let tip_time = chunk.time();
                            let head = self.sign_statement(Statement::LogHead {
                                chunk: chunk_id,
                                epoch: *epoch,
                                seq: chunk.seq(),
                                time: tip_time,
                                state_hash: chunk.state_hash(),
                                history_hash: chunk.history_hash(),
                            });
                            Flush::Batch(LogBatchPayload {
                                chunk: chunk_id,
                                epoch: *epoch,
                                from_seq,
                                events,
                                tip_time,
                                head,
                            })
                        }
                    }
                }
                _ => return Err(NodeError::NoRole(chunk_id)),
            }
        };
        match flush {
            Flush::Batch(batch) => {
                let last = batch.events.last().map(|e| e.seq).unwrap_or(0);
                self.send_to(
                    peer,
                    0,
                    last,
                    &Message::LogBatch {
                        source: self.id.0,
                        payload: batch,
                    },
                )
                .await?;
                self.sent.lock().await.insert((chunk_id, peer), last);
                Ok(last)
            }
            Flush::Snapshot {
                snapshot,
                epoch,
                head,
            } => {
                let seq = snapshot.seq;
                self.send_to(
                    peer,
                    epoch,
                    seq,
                    &Message::SnapshotData {
                        source: self.id.0,
                        epoch,
                        payload: Box::new(SnapshotDataPayload {
                            chunk: chunk_id,
                            snapshot: (*snapshot).clone(),
                            head,
                        }),
                    },
                )
                .await?;
                self.sent.lock().await.insert((chunk_id, peer), seq);
                self.snap_cache.lock().await.insert(chunk_id, (*snapshot).clone());
                self.proof_bases.lock().await.insert(chunk_id, *snapshot);
                // The peer now hosts a standby replica (auto placement book).
                self.standby_hosts
                    .lock()
                    .await
                    .entry(chunk_id)
                    .or_default()
                    .insert(peer);
                Ok(seq)
            }
            Flush::Empty => self
                .chunk_seq(chunk_id)
                .await
                .ok_or(NodeError::NoRole(chunk_id)),
        }
    }

    /// Freeze an active chunk for migration. Returns its snapshot.
    pub async fn freeze_chunk(&self, chunk_id: ChunkId) -> Result<Snapshot, NodeError> {
        let mut roles = self.roles.lock().await;
        match roles.remove(&chunk_id) {
            Some(Role::Active { chunk, epoch }) => {
                let snap = chunk.snapshot();
                roles.insert(chunk_id, Role::Frozen { snapshot: snap.clone(), epoch });
                Ok(snap)
            }
            Some(other) => {
                roles.insert(chunk_id, other);
                Err(NodeError::NotActive(chunk_id))
            }
            None => Err(NodeError::NoRole(chunk_id)),
        }
    }

    /// Voluntary migration: freeze locally, ship snapshot + claim, await ack.
    /// On accept the local role is dropped; the peer becomes the writer.
    pub async fn migrate_chunk_to(
        &self,
        chunk_id: ChunkId,
        peer: NodeId,
    ) -> Result<bool, NodeError> {
        let (snapshot, epoch) = {
            let snap = self.freeze_chunk(chunk_id).await?;
            let epoch = self.role_epoch(chunk_id).await.unwrap_or(0);
            (snap, epoch)
        };
        let new_epoch = epoch + 1;
        let snap_head = self.sign_snapshot_head(chunk_id, new_epoch, &snapshot);
        self.send_to(
            peer,
            new_epoch,
            snapshot.seq,
            &Message::SnapshotData {
                source: self.id.0,
                epoch: new_epoch,
                payload: Box::new(SnapshotDataPayload {
                    chunk: chunk_id,
                    snapshot,
                    head: snap_head,
                }),
            },
        )
        .await?;
        let (tx, rx) = oneshot::channel();
        self.pending_claims
            .lock()
            .await
            .insert((chunk_id, new_epoch), tx);
        let from_seq = self.chunk_seq(chunk_id).await.unwrap_or(0) + 1;
        let signed = self.sign_statement(Statement::Ownership {
            chunk: chunk_id,
            epoch: new_epoch,
            from_seq,
        });
        let sent = self
            .send_to(
                peer,
                new_epoch,
                0,
                &Message::OwnershipClaim {
                    source: self.id.0,
                    epoch: new_epoch,
                    payload: OwnershipClaimPayload {
                        chunk: chunk_id,
                        epoch: new_epoch,
                        from_seq,
                        signed,
                    },
                },
            )
            .await;
        if let Err(e) = sent {
            self.pending_claims.lock().await.remove(&(chunk_id, new_epoch));
            return Err(e);
        }
        let accepted = tokio::time::timeout(CLAIM_ACK_TIMEOUT, rx)
            .await
            .map_err(|_| NodeError::Timeout)?
            .map_err(|_| NodeError::Timeout)?;
        if accepted {
            self.roles.lock().await.remove(&chunk_id);
            // The new owner manages replica placement from here.
            self.standby_hosts.lock().await.remove(&chunk_id);
            // 移譲先へ所有が移ったチャンクの負荷会計は持ち越さない
            // （再び所有した時に古い作業時間が次サンプルへ混ざるのを防ぐ）
            self.work
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&chunk_id);
            self.role_events.lock().await.migrations_completed += 1;
            self.audit_event(
                "migration_completed",
                Some(chunk_id),
                Some(new_epoch),
                format!("to {}", peer.0.iter().map(|b| format!("{b:02x}")).collect::<String>()),
            )
            .await;
        }
        Ok(accepted)
    }

    // ---- dynamic resize (split / merge) ----

    /// 所有チャンクを平面 `pos[axis] = coord` で 2 つに分割する（動的リサイズ）。
    ///
    /// 元のチャンクは `coord` 未満の側を保持し（bounds の max を coord に詰める）、
    /// `coord` 以上側が新しいチャンク `new_id` として同じノードの Active になる
    /// （bounds の min を coord にする）。新しいチャンクはそのまま
    /// [`Node::migrate_chunk_to`] で別ノードへ移せる。
    /// 隣接（neighbors）の張り直しは移譲と同じくアプリ側の責任。
    pub async fn split_chunk(
        &self,
        chunk_id: ChunkId,
        new_id: ChunkId,
        axis: usize,
        coord: f64,
    ) -> Result<SplitReport, NodeError> {
        if axis > 2 {
            return Err(NodeError::InvalidArg(format!(
                "split axis {axis} out of range"
            )));
        }
        let old_bounds = {
            let b = self.bounds.lock().await;
            match b.get(&chunk_id) {
                Some(bounds) => *bounds,
                None => {
                    return Err(NodeError::InvalidArg(format!(
                        "chunk {chunk_id} has no bounds"
                    )))
                }
            }
        };
        if !(coord > old_bounds.min[axis] && coord < old_bounds.max[axis]) {
            return Err(NodeError::InvalidArg(format!(
                "split coord {coord} outside ({}, {}) on axis {axis}",
                old_bounds.min[axis], old_bounds.max[axis]
            )));
        }
        let mut roles = self.roles.lock().await;
        if roles.contains_key(&new_id) {
            return Err(NodeError::InvalidArg(format!(
                "chunk {new_id} already exists"
            )));
        }
        let (new_chunk, cut_bonds, remaining, child_epoch, parent_snap) =
            match roles.get_mut(&chunk_id) {
                Some(Role::Active { chunk, epoch }) => {
                    let (world, cut) = chunk.world_mut().split_by_plane(axis, coord);
                    let remaining = chunk.world().alive_count();
                    let new_chunk = Chunk::new_split(chunk, world);
                    let parent_snap = chunk.snapshot();
                    // Structural changes are not applied events; bump the
                    // parent epoch so its signed log-head slot changes (no
                    // false equivocation). The child starts at epoch 1.
                    *epoch += 1;
                    (new_chunk, cut, remaining, 1u64, parent_snap)
                }
                Some(_) => return Err(NodeError::NotActive(chunk_id)),
                None => return Err(NodeError::NoRole(chunk_id)),
            };
        let moved = new_chunk.world().alive_count();
        let child_snap = new_chunk.snapshot();
        roles.insert(
            new_id,
            Role::Active {
                chunk: new_chunk,
                epoch: child_epoch,
            },
        );
        drop(roles);
        {
            // Structural split is not an applied event: reset proof bases
            // (clients anchor the new chunks' chains here).
            let mut pb = self.proof_bases.lock().await;
            pb.insert(chunk_id, parent_snap);
            pb.insert(new_id, child_snap);
        }
        {
            // Old replicas hosted the pre-split chunk; the new halves need
            // fresh placement (auto placement re-adds when enabled).
            let mut hosts = self.standby_hosts.lock().await;
            hosts.remove(&chunk_id);
            hosts.remove(&new_id);
        }

        let mut b = self.bounds.lock().await;
        let mut lo = old_bounds;
        lo.max[axis] = coord;
        let mut hi = old_bounds;
        hi.min[axis] = coord;
        b.insert(chunk_id, lo);
        b.insert(new_id, hi);
        Ok(SplitReport {
            chunk: chunk_id,
            new_chunk: new_id,
            moved,
            remaining,
            cut_bonds,
        })
    }

    /// 同じノード上の 2 つの Active チャンクを 1 つに統合する。
    ///
    /// `absorb` の全エンティティを `keep` に移し、`absorb` のロールを消す。
    /// bounds は 2 つの和集合になる。別ノードにあるチャンクは、先に
    /// [`Node::migrate_chunk_to`] で同じノードへ寄せてから呼ぶ。
    /// `absorb` を指していた隣接・ゴースト・キャッシュは掃除するが、
    /// 新しい隣接関係の張り直しはアプリ側の責任。
    pub async fn merge_chunks(
        &self,
        keep: ChunkId,
        absorb: ChunkId,
    ) -> Result<MergeReport, NodeError> {
        if keep == absorb {
            return Err(NodeError::InvalidArg("merge keep == absorb".into()));
        }
        let (kb, ab) = {
            let b = self.bounds.lock().await;
            match (b.get(&keep), b.get(&absorb)) {
                (Some(k), Some(a)) => (*k, *a),
                _ => {
                    return Err(NodeError::InvalidArg(format!(
                        "merge: missing bounds for {keep} or {absorb}"
                    )))
                }
            }
        };
        let mut roles = self.roles.lock().await;
        if !matches!(roles.get(&keep), Some(Role::Active { .. })) {
            return Err(NodeError::NotActive(keep));
        }
        let absorb_chunk = match roles.remove(&absorb) {
            Some(Role::Active { chunk, .. }) => chunk,
            Some(other) => {
                roles.insert(absorb, other);
                return Err(NodeError::NotActive(absorb));
            }
            None => return Err(NodeError::NoRole(absorb)),
        };
        let (entities, keep_snap) = match roles.get_mut(&keep) {
            Some(Role::Active { chunk, epoch }) => {
                chunk.world_mut().absorb(absorb_chunk.world());
                let n = chunk.world().alive_count();
                // Structural merge changes state without events: bump the
                // epoch so the signed log-head slot moves with it.
                *epoch += 1;
                (n, chunk.snapshot())
            }
            _ => unreachable!("checked Active above"),
        };
        drop(roles);
        {
            // Structural merge resets the keep chunk's proof anchor.
            let mut pb = self.proof_bases.lock().await;
            pb.insert(keep, keep_snap);
            pb.remove(&absorb);
        }
        {
            // Absorbed chunk is gone; keep-chunk replicas stay and will
            // receive the merged state by the normal log flush.
            self.standby_hosts.lock().await.remove(&absorb);
        }

        let bounds = Bounds {
            min: [
                kb.min[0].min(ab.min[0]),
                kb.min[1].min(ab.min[1]),
                kb.min[2].min(ab.min[2]),
            ],
            max: [
                kb.max[0].max(ab.max[0]),
                kb.max[1].max(ab.max[1]),
                kb.max[2].max(ab.max[2]),
            ],
        };
        {
            let mut b = self.bounds.lock().await;
            b.insert(keep, bounds);
            b.remove(&absorb);
        }
        {
            let mut nb = self.neighbors.lock().await;
            nb.remove(&absorb);
            for list in nb.values_mut() {
                list.retain(|n| n.chunk != absorb);
            }
        }
        self.ghosts
            .lock()
            .await
            .retain(|&(mine, other), _| mine != absorb && other != absorb);
        self.ghost_baseline
            .lock()
            .await
            .retain(|&(mine, other), _| mine != absorb && other != absorb);
        self.pending_handoffs.lock().await.retain(|&(c, _), _| c != absorb);
        self.snap_cache.lock().await.remove(&absorb);
        self.work
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&absorb);
        Ok(MergeReport {
            keep,
            absorbed: absorb,
            entities,
        })
    }

    // ---- transport plumbing ----

    pub(crate) async fn send_to(
        &self,
        peer: NodeId,
        epoch: u64,
        seq: u64,
        msg: &Message,
    ) -> Result<(), NodeError> {
        let tx = self.peers_tx.lock().await.get(&peer).cloned();
        let Some(tx) = tx else {
            return Err(NodeError::ShutDown);
        };
        let frame = krapition_protocol::encode_frame(self.id.0, epoch, seq, msg)
            .map_err(|_| NodeError::ShutDown)?;
        self.msg_sent.lock().await[msg.msg_type().index()] += 1;
        tx.send(frame).map_err(|_| NodeError::ShutDown)?;
        Ok(())
    }

    async fn broadcast(&self, epoch: u64, seq: u64, msg: &Message) {
        let frame = match krapition_protocol::encode_frame(self.id.0, epoch, seq, msg) {
            Ok(f) => f,
            Err(_) => return,
        };
        for tx in self.peers_tx.lock().await.values() {
            let _ = tx.send(frame.clone());
        }
    }

    /// Dial a peer, say hello, then register the socket. Used for bootstrap
    /// addrs and gossip-learned peers.
    pub async fn dial(self: Arc<Self>, addr: String) {
        {
            let mut dialing = self.dialing.lock().await;
            if !dialing.insert(addr.clone()) {
                return;
            }
        }
        let res = TcpStream::connect(&addr).await;
        self.dialing.lock().await.remove(&addr);
        let Ok(stream) = res else { return };
        let _ = stream.set_nodelay(true);
        let mut boxed: BoxStream = if let Some(tls) = self.tls.clone() {
            let name = Self::tls_server_name(&addr);
            match tls.connector.connect(name, stream).await {
                Ok(s) => boxed(s),
                Err(e) => {
                    self.tls_failures.lock().await.dial += 1;
                    self.audit_event("tls_dial_failure", None, None, format!("{addr}: {e}"))
                        .await;
                    return;
                }
            }
        } else {
            boxed(stream)
        };
        // Say hello immediately so the peer learns our id.
        let hello = Message::Heartbeat {
            source: self.id.0,
            payload: self.heartbeat_payload().await,
        };
        if crate::transport::write_message(&mut boxed, self.id.0, 0, 0, &hello)
            .await
            .is_err()
        {
            return;
        }
        self.register_boxed(boxed).await;
    }

    async fn handle_accept(self: Arc<Self>, stream: TcpStream) {
        if let Some(tls) = self.tls.clone() {
            match tls.acceptor.accept(stream).await {
                Ok(s) => self.register_boxed(boxed(s)).await,
                Err(e) => {
                    self.tls_failures.lock().await.accept += 1;
                    self.audit_event("tls_accept_failure", None, None, format!("{e}"))
                        .await;
                }
            }
        } else {
            let _ = stream.set_nodelay(true);
            self.register_boxed(boxed(stream)).await;
        }
    }

    /// Register one socket: identify the peer from its first message
    /// (the dialer's hello), then pump both directions. Duplicate
    /// connections for a known peer are closed; first wins.
    async fn register_boxed(self: Arc<Self>, stream: BoxStream) {
        let (mut reader, mut writer) = tokio::io::split(stream);
        let first = match tokio::time::timeout(
            FIRST_MESSAGE_TIMEOUT,
            read_message(&mut reader),
        )
        .await
        {
            Ok(Ok(m)) => m,
            _ => return,
        };
        let peer = NodeId(first.source());
        if peer == self.id {
            return; // self-dial; ignore.
        }
        if self.is_expelled(peer) {
            return; // expelled nodes are permanently cut off.
        }
        let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
        {
            let mut map = self.peers_tx.lock().await;
            if map.contains_key(&peer) {
                return;
            }
            map.insert(peer, tx);
        }
        let inbox = self.inbox_tx.clone();
        let _ = inbox.send((peer, first));
        #[cfg(test)]
        let chaos_w = self.chaos.clone();
        let write_task = tokio::spawn(async move {
            // `#[cfg(test)]`: a delay line. Without one, a per-frame sleep
            // would serialize the link at 1/delay frames per second and
            // distort the timing under test (see chaos.rs).
            #[cfg(test)]
            let mut line = crate::chaos::DelayLine::new();
            loop {
                #[cfg(test)]
                {
                    let head_due = line.next_due();
                    tokio::select! {
                        biased;
                        _ = async {
                            match head_due {
                                Some(due) => tokio::time::sleep_until(due).await,
                                None => std::future::pending::<()>().await,
                            }
                        }, if head_due.is_some() => {
                            // A stall that started while waiting wins over
                            // the due time: nothing goes out mid-outage.
                            chaos_w.gate_recv().await;
                            let Some(frame) = line.pop() else { continue };
                            if writer.write_all(&frame).await.is_err() {
                                break;
                            }
                        }
                        frame = rx.recv() => {
                            let Some(frame) = frame else { break };
                            let due = chaos_w.gate_send().await;
                            line.push(due, frame);
                        }
                    }
                }
                #[cfg(not(test))]
                {
                    let Some(frame) = rx.recv().await else { break };
                    if writer.write_all(&frame).await.is_err() {
                        break;
                    }
                }
            }
        });
        let me2 = self.clone();
        let read_task = tokio::spawn(async move {
            loop {
                if me2.is_shut_down() {
                    break;
                }
                #[cfg(test)]
                me2.chaos.gate_recv().await;
                match read_message(&mut reader).await {
                    Ok(msg) => {
                        if inbox.send((peer, msg)).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            me2.peers_tx.lock().await.remove(&peer);
            me2.viewpoints.lock().await.remove(&peer);
            me2.invalidate_ghost_baselines_for(peer).await;
        });
        self.tasks.lock().await.push(write_task);
        self.tasks.lock().await.push(read_task);
    }

fn tls_server_name(addr: &str) -> rustls::pki_types::ServerName<'static> {
    use std::convert::TryFrom;
    // Strip port: "host:port" -> "host". IPv6 bracketed not expected on loopback.
    let host = addr.rsplit_once(':').map(|(h, _)| h).unwrap_or(addr);
    let host = host.trim_matches(|c| c == '[' || c == ']').to_string();
    rustls::pki_types::ServerName::try_from(host)
        .map(|n| n.to_owned())
        .unwrap_or_else(|_| crate::tls::loopback_server_name())
}

    /// Resolve who owns `chunk` for a client (uri-routing-v0.2 §3):
    /// `Found` when the owner is determined and observed alive,
    /// `Hints` from the neighbor table when not determined here,
    /// `Unknown` when there is no trail (fail-stop, never guess).
    pub async fn resolve_chunk(&self, chunk: ChunkId) -> crate::uri::ResolveOutcome {
        use crate::uri::{NodeHint, ResolveOutcome};
        // 1. My own roles: I may be the owner (Active/Frozen) or hold the
        //    authoritative owner id (Standby).
        let standby_owner = {
            let roles = self.roles.lock().await;
            match roles.get(&chunk) {
                Some(Role::Active { epoch, .. }) | Some(Role::Frozen { epoch, .. }) => {
                    return ResolveOutcome::Found {
                        addr: self.advertise_addr.clone(),
                        epoch: *epoch,
                    };
                }
                Some(Role::Standby { epoch, owner, .. }) => Some((*owner, *epoch)),
                None => None,
            }
        };
        if let Some((owner, epoch)) = standby_owner {
            let addr = self.addr_of(owner).await;
            if let Some(addr) = addr {
                if self.is_peer_alive(owner).await {
                    return ResolveOutcome::Found { addr, epoch };
                }
            }
            // Owner known but unobserved alive: failover will promote us;
            // the client should retry rather than guess.
            return ResolveOutcome::Unknown;
        }
        // 1.5. Ownership gossip (uri-routing-v0.2 §5-1): a chunk I neither
        //      own nor neighbor may still be resolvable from heartbeats.
        let gossiped = {
            let owned = self.ownership.lock().await;
            owned.get(&chunk).copied()
        };
        if let Some((owner, epoch)) = gossiped {
            if owner != self.id {
                if let Some(addr) = self.addr_of(owner).await {
                    if self.is_peer_alive(owner).await {
                        return ResolveOutcome::Found { addr, epoch };
                    }
                }
                // Owner known but unobserved alive (or address not learned
                // yet): fall through to the neighbor table, then Unknown.
            }
        }
        // 2. Neighbor table: candidate owners of a chunk I do not hold.
        //    Collect under the neighbors lock, then look up addresses one
        //    by one (membership has its own lock; never nest the two).
        let candidates: Vec<(NodeId, ChunkId)> = {
            let neighbors = self.neighbors.lock().await;
            neighbors
                .values()
                .flatten()
                .filter(|n| n.chunk == chunk)
                .map(|n| (n.owner, n.chunk))
                .collect()
        };
        let mut hints = Vec::new();
        for (owner, c) in candidates {
            hints.push(NodeHint {
                addr: self.addr_of(owner).await,
                chunk: Some(c),
            });
        }
        if hints.is_empty() {
            ResolveOutcome::Unknown
        } else {
            ResolveOutcome::Hints { nodes: hints }
        }
    }

    /// Dialable address of `peer`, if membership has learned one.
    async fn addr_of(&self, peer: NodeId) -> Option<String> {
        let m = self.membership.lock().await;
        m.known_peers()
            .into_iter()
            .find(|(id, _)| *id == peer)
            .map(|(_, a)| a)
    }

    /// Membership liveness: direct-heartbeat observation only.
    async fn is_peer_alive(&self, peer: NodeId) -> bool {
        self.membership.lock().await.is_alive(&peer)
    }

    /// Measured RTT (EWMA) toward `peer`, if a probe has completed.
    pub async fn rtt_of(&self, peer: NodeId) -> Option<Duration> {
        self.membership.lock().await.rtt(&peer)
    }

    /// Effective dead timeout for `peer`: the site-scoped timeout (local
    /// vs remote), raised to `RTT_DEAD_MULT` round trips on a slow link.
    pub async fn dead_timeout_for(&self, peer: NodeId) -> Duration {
        self.membership.lock().await.timeout_for(&peer)
    }

    /// Effective heartbeat interval for `peer`: the site-scoped cadence
    /// (local vs remote), raised to `RTT / HB_RTT_DIV` on a slow link.
    pub async fn hb_interval_for(&self, peer: NodeId) -> Duration {
        self.membership.lock().await.hb_interval_for(
            &peer,
            self.hb_interval,
            self.remote_hb,
        )
    }

    /// Site label advertised by `peer` (gossip or direct heartbeat).
    pub async fn site_of(&self, peer: NodeId) -> Option<String> {
        self.membership.lock().await.site_of(&peer)
    }

    /// True when `peer` advertises the same site label as this node.
    pub async fn is_local_site(&self, peer: NodeId) -> bool {
        self.membership.lock().await.is_local_site(&peer)
    }

    /// Alive peers that may host a standby replica for a chunk whose
    /// active owner is `owner` (wide-area.md §4-4).
    ///
    /// With site grouping on, a standby must sit in a **different failure
    /// domain (site)** from the active, otherwise a single site outage
    /// takes both replicas down. So only alive peers whose site label is
    /// known and differs from the owner's are returned. Without site
    /// grouping (or when the owner carries no site label) every alive peer
    /// other than `owner` qualifies. Sorted by node id for determinism.
    pub async fn standby_candidates(&self, owner: NodeId) -> Vec<NodeId> {
        let m = self.membership.lock().await;
        let owner_site = if owner == self.id {
            self.site.clone()
        } else {
            m.site_of(&owner)
        };
        let mut out: Vec<NodeId> = m
            .known_peers()
            .into_iter()
            .map(|(id, _)| id)
            .filter(|id| *id != owner && m.is_alive(id))
            .filter(|id| match (&self.site, &owner_site) {
                (Some(_), Some(os)) => m
                    .site_of(id)
                    .map(|ps| ps != *os)
                    .unwrap_or(false),
                // No grouping, or the owner has no site label: domain
                // separation cannot be enforced, keep the old behaviour.
                _ => true,
            })
            .collect();
        out.sort();
        out
    }

    /// Deterministic single pick from [`Node::standby_candidates`].
    pub async fn choose_standby_host(&self, owner: NodeId) -> Option<NodeId> {
        self.standby_candidates(owner).await.into_iter().next()
    }

    /// Send one Ping to every connected peer and age out lost probes.
    async fn probe_round(&self) {
        let peers: Vec<NodeId> = self.peers_tx.lock().await.keys().copied().collect();
        {
            let mut pending = self.pending_pings.lock().await;
            // A peer that never answered is gone or blocked; keep at most
            // one generation so the map cannot grow without bound.
            let horizon = std::time::Instant::now() - self.hb_interval * 40;
            pending.retain(|_, sent| *sent > horizon);
            for peer in peers {
                let nonce = self.probe_nonce.fetch_add(1, Ordering::Relaxed);
                if let Err(NodeError::ShutDown) = self
                    .send_to(
                        peer,
                        0,
                        0,
                        &Message::Ping {
                            source: self.id.0,
                            payload: PingPayload { nonce },
                        },
                    )
                    .await
                {
                    continue;
                }
                pending.insert((peer, nonce), std::time::Instant::now());
            }
        }
    }

    async fn heartbeat_payload(&self) -> HeartbeatPayload {
        let mut known: Vec<PeerHint> = self
            .membership
            .lock()
            .await
            .known_peers_with_site()
            .into_iter()
            .filter(|(id, _, _)| !self.is_expelled(*id))
            .map(|(id, addr, site)| PeerHint {
                id: id.0,
                addr,
                site,
            })
            .collect();
        known.push(PeerHint {
            id: self.id.0,
            addr: self.advertise_addr.clone(),
            site: self.site.clone(),
        });
        // Ownership gossip (uri-routing-v0.2 §5-1): my Active chunks with
        // epochs. Content changes only on ownership transitions.
        let owned: Vec<OwnedHint> = {
            let roles = self.roles.lock().await;
            roles
                .iter()
                .filter_map(|(chunk, role)| match role {
                    Role::Active { epoch, .. } => Some(OwnedHint {
                        chunk: *chunk,
                        epoch: *epoch,
                        owner: self.id.0,
                    }),
                    _ => None,
                })
                .collect()
        };
        HeartbeatPayload {
            known_peers: known,
            owned,
        }
    }

    /// Adopt gossiped ownership facts, keeping the highest epoch per chunk.
    /// Chunks I manage myself are skipped: my roles are authoritative
    /// (a stale peer must not overwrite my own view of my chunks).
    pub(crate) async fn note_ownership(&self, hints: &[OwnedHint]) {
        if hints.is_empty() {
            return;
        }
        let mine: HashSet<ChunkId> = {
            let roles = self.roles.lock().await;
            roles.keys().copied().collect()
        };
        let mut map = self.ownership.lock().await;
        for h in hints {
            if mine.contains(&h.chunk) {
                continue;
            }
            match map.get(&h.chunk) {
                Some((_, epoch)) if *epoch >= h.epoch => {} // stale or duplicate
                _ => {
                    map.insert(h.chunk, (NodeId(h.owner), h.epoch));
                }
            }
        }
    }

    async fn heartbeat_round(self: Arc<Self>) {
        let now = std::time::Instant::now();
        let senders: Vec<(NodeId, mpsc::UnboundedSender<Vec<u8>>)> = self
            .peers_tx
            .lock()
            .await
            .iter()
            .map(|(id, tx)| (*id, tx.clone()))
            .collect();
        // Per-peer cadence: configured local/remote interval, raised by
        // measured RTT (wide-area.md §4-1/§4-2). Each peer is sent to only
        // when its own interval has elapsed since its last heartbeat.
        let due: Vec<(NodeId, mpsc::UnboundedSender<Vec<u8>>)> = {
            let m = self.membership.lock().await;
            let mut last = self.hb_last_sent.lock().await;
            last.retain(|id, _| senders.iter().any(|(p, _)| p == id));
            let mut due = Vec::new();
            for (id, tx) in &senders {
                let interval = m.hb_interval_for(id, self.hb_interval, self.remote_hb);
                let ready = last
                    .get(id)
                    .map(|sent| now.duration_since(*sent) >= interval)
                    .unwrap_or(true);
                if ready {
                    last.insert(*id, now);
                    due.push((*id, tx.clone()));
                }
            }
            due
        };
        if !due.is_empty() {
            let payload = self.heartbeat_payload().await;
            let msg = Message::Heartbeat {
                source: self.id.0,
                payload,
            };
            if let Ok(frame) = krapition_protocol::encode_frame(self.id.0, 0, 0, &msg) {
                for (_, tx) in due {
                    let _ = tx.send(frame.clone());
                }
            }
        }
        // Re-dial gossip-learned peers (higher id dials: one dialer/pair).
        let connected: Vec<NodeId> = self.peers_tx.lock().await.keys().copied().collect();
        let me = self.id;
        let mut to_dial = Vec::new();
        {
            let m = self.membership.lock().await;
            for (id, addr) in m.known_peers() {
                if id != me
                    && id > me
                    && !connected.contains(&id)
                    && !self.is_expelled(id)
                {
                    to_dial.push(addr);
                }
            }
        }
        for addr in to_dial {
            let cooled = self
                .dial_cooldown
                .lock()
                .await
                .get(&addr)
                .map(|t| t.elapsed() < DIAL_COOLDOWN)
                .unwrap_or(false);
            if cooled {
                continue;
            }
            self.dial_cooldown
                .lock()
                .await
                .insert(addr.clone(), std::time::Instant::now());
            self.clone().dial(addr).await;
        }
        // Prune + failover.
        let dead = self.membership.lock().await.prune();
        if !dead.is_empty() {
            self.role_events.lock().await.partitions_observed += dead.len() as u64;
            self.audit_event(
                "peers_dead",
                None,
                None,
                dead.iter()
                    .map(|p| p.0.iter().map(|b| format!("{b:02x}")).collect::<String>())
                    .collect::<Vec<_>>()
                    .join(","),
            )
            .await;
            self.on_peers_dead(dead).await;
        }
    }

    /// Timeout-based failover: promote my Standby replicas whose owner died.
    async fn on_peers_dead(&self, dead: Vec<NodeId>) {
        let mut promotions = Vec::new();
        {
            let mut roles = self.roles.lock().await;
            let mut to_promote = Vec::new();
            for (id, role) in roles.iter() {
                if let Role::Standby { owner, epoch, .. } = role {
                    if dead.contains(owner) {
                        to_promote.push((*id, *epoch));
                    }
                }
            }
            for (id, epoch) in to_promote {
                if let Some(Role::Standby { chunk, .. }) = roles.remove(&id) {
                    let from_seq = chunk.seq() + 1;
                    let new_epoch = epoch + 1;
                    roles.insert(id, Role::Active { chunk, epoch: new_epoch });
                    promotions.push((id, new_epoch, from_seq));
                }
            }
        }
        if !promotions.is_empty() {
            self.role_events.lock().await.failover_promotions += promotions.len() as u64;
            for (chunk_id, epoch, _) in &promotions {
                self.audit_event(
                    "failover_promotion",
                    Some(*chunk_id),
                    Some(*epoch),
                    format!("dead peers: {dead:?}"),
                )
                .await;
            }
        }
        let promoted_chunks: Vec<ChunkId> = promotions.iter().map(|(c, _, _)| *c).collect();
        for (chunk_id, epoch, from_seq) in promotions {
            let signed = self.sign_statement(Statement::Ownership {
                chunk: chunk_id,
                epoch,
                from_seq,
            });
            self.broadcast(
                epoch,
                0,
                &Message::OwnershipClaim {
                    source: self.id.0,
                    epoch,
                    payload: OwnershipClaimPayload {
                        chunk: chunk_id,
                        epoch,
                        from_seq,
                        signed,
                    },
                },
            )
            .await;
        }
        // Standby-host records: dead peers no longer host anything.
        {
            let mut hosts = self.standby_hosts.lock().await;
            for set in hosts.values_mut() {
                for d in &dead {
                    set.remove(d);
                }
            }
            hosts.retain(|_, s| !s.is_empty());
        }
        // Auto standby re-replication (docs/wide-area.md §4-4): promoted
        // chunks start with no replica; chunks I still own whose standby
        // hosts all died get a replacement on a best candidate.
        if self.auto_standby_enabled() {
            let promoted = promoted_chunks;
            let mut need: Vec<ChunkId> = {
                let roles = self.roles.lock().await;
                let hosts = self.standby_hosts.lock().await;
                roles
                    .iter()
                    .filter_map(|(&c, r)| match r {
                        Role::Active { .. }
                            if hosts.get(&c).is_none_or(|s| s.is_empty()) =>
                        {
                            Some(c)
                        }
                        _ => None,
                    })
                    .collect()
            };
            need.sort_unstable();
            need.dedup();
            for chunk in need {
                let was_promoted = promoted.contains(&chunk);
                if let Ok(Some(peer)) = self.ensure_standby(chunk).await {
                    self.audit_event(
                        "standby_replaced",
                        Some(chunk),
                        None,
                        if was_promoted {
                            format!("after promotion, host {peer}")
                        } else {
                            format!("hosts died, host {peer}")
                        },
                    )
                    .await;
                }
            }
        }
    }

    /// Per-message-type counters ([sent, received]), indexed by MsgType discriminant.
    pub async fn message_stats(&self) -> ([u64; MsgType::COUNT], [u64; MsgType::COUNT]) {
        (*self.msg_sent.lock().await, *self.msg_recv.lock().await)
    }

    /// TLS handshake failures (audit hook, security-v0.2 §3).
    pub async fn tls_failure_stats(&self) -> TlsFailures {
        *self.tls_failures.lock().await
    }

    /// Ownership/liveness events (audit hook, security-v0.2 §3).
    pub async fn role_event_stats(&self) -> RoleEvents {
        *self.role_events.lock().await
    }

    // ---- MMO client delivery (v0.2 §10, docs/delivery-v0.2.md) ----

    /// クライアントの視点を更新する。通常はクライアントからの
    /// `Message::Viewpoint` で届くが、組み込みクライアント向けに直接設定もできる。
    pub async fn set_viewpoint(&self, client: NodeId, position: [f64; 3]) {
        self.viewpoints.lock().await.insert(client, position);
    }

    pub async fn clear_viewpoint(&self, client: NodeId) {
        self.viewpoints.lock().await.remove(&client);
    }

    /// 登録されている視点の一覧（ID 順）。
    pub async fn viewpoints(&self) -> Vec<(NodeId, [f64; 3])> {
        let mut out: Vec<(NodeId, [f64; 3])> = self
            .viewpoints
            .lock()
            .await
            .iter()
            .map(|(id, pos)| (*id, *pos))
            .collect();
        out.sort_by_key(|(id, _)| *id);
        out
    }

    /// クライアント配信の累計（帯域別バッチ数・バイト数・間引き数）。
    pub fn delivery_stats(&self) -> crate::delivery::DeliveryStats {
        *self
            .delivery
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Current commitment of any chunk replica this node holds (Active,
    /// Standby or Frozen). Used for cross-node verification: independent
    /// nodes serving the same `(chunk, seq)` must report the same hashes.
    pub async fn chunk_commit(&self, chunk_id: ChunkId) -> Option<ChunkCommitPayload> {
        let roles = self.roles.lock().await;
        match roles.get(&chunk_id) {
            Some(Role::Active { chunk, epoch })
            | Some(Role::Standby { chunk, epoch, .. }) => Some(ChunkCommitPayload {
                chunk: chunk_id,
                epoch: *epoch,
                seq: chunk.seq(),
                time: chunk.time(),
                state_hash: chunk.state_hash(),
                history_hash: chunk.history_hash(),
            }),
            Some(Role::Frozen { snapshot, epoch }) => Some(ChunkCommitPayload {
                chunk: chunk_id,
                epoch: *epoch,
                seq: snapshot.seq,
                time: snapshot.time,
                state_hash: krapition_physics::state_hash(
                    &snapshot.world,
                    snapshot.time,
                    snapshot.seq,
                    snapshot.gravity,
                ),
                history_hash: snapshot.history_hash,
            }),
            None => None,
        }
    }

    /// Replay proof window for an Active chunk: base snapshot + retained
    /// applied events + tip commitments. Falls back to a checkpoint-only
    /// proof (base == current snapshot, empty events) when no aligned base
    /// exists (e.g. just after failover or a structural split/merge).
    pub async fn chunk_proof(&self, chunk_id: ChunkId) -> Option<ProofDataPayload> {
        let roles = self.roles.lock().await;
        let (chunk, epoch) = match roles.get(&chunk_id) {
            Some(Role::Active { chunk, epoch }) => (chunk, *epoch),
            _ => return None,
        };
        let stored = self.proof_bases.lock().await.get(&chunk_id).cloned();
        let (base, events) = match stored {
            Some(base) if base.seq <= chunk.seq() => {
                let events: Vec<AppliedEvent> = chunk
                    .log()
                    .iter()
                    .filter(|e| e.seq > base.seq)
                    .cloned()
                    .collect();
                let contiguous = events.len() as u64 == chunk.seq() - base.seq
                    && events
                        .iter()
                        .enumerate()
                        .all(|(i, e)| e.seq == base.seq + 1 + i as u64);
                if contiguous {
                    (base, events)
                } else {
                    (chunk.snapshot(), Vec::new())
                }
            }
            _ => (chunk.snapshot(), Vec::new()),
        };
        Some(ProofDataPayload {
            chunk: chunk_id,
            epoch,
            base: Box::new(base),
            events,
            tip_time: chunk.time(),
            tip_seq: chunk.seq(),
            tip_state_hash: chunk.state_hash(),
            tip_history_hash: chunk.history_hash(),
        })
    }

    /// 接続中のクライアントへ、所有 Active チャンクのスナップショットを
    /// 距離帯（near/mid/far）に応じた間引きで配信する。
    ///
    /// `round` は単調増加の配信ラウンド番号（呼び出し側が管理し、通常は
    /// 配信ループごとに +1）。同じチャンクの送信要否は `send_due(tier, round, chunk)`
    /// で決まる。戻り値はこの呼び出しで送信したバッチ数。
    pub async fn deliver_client_snapshots(&self, round: u64) -> usize {
        // ラウンド内はチャンク内容を固定し、クライアントごとに再利用する
        let chunks: Vec<DeliveryChunk> = {
            let roles = self.roles.lock().await;
            let bounds = self.bounds.lock().await;
            let mut out = Vec::new();
            for (&chunk_id, role) in roles.iter() {
                if let Role::Active { chunk, epoch } = role {
                    let Some(b) = bounds.get(&chunk_id).copied() else {
                        continue;
                    };
                    let time = chunk.time();
                    let entities = crate::delivery::snapshot_entities(chunk.world(), time);
                    out.push((
                        chunk_id,
                        b,
                        *epoch,
                        chunk.seq(),
                        time,
                        chunk.state_hash(),
                        chunk.history_hash(),
                        entities,
                    ));
                }
            }
            out.sort_by_key(|x| x.0);
            out
        };
        let clients: Vec<(NodeId, [f64; 3])> = {
            let vp = self.viewpoints.lock().await;
            let peers = self.peers_tx.lock().await;
            let mut out: Vec<(NodeId, [f64; 3])> = vp
                .iter()
                .filter(|(id, _)| peers.contains_key(id))
                .map(|(id, pos)| (*id, *pos))
                .collect();
            out.sort_by_key(|(id, _)| *id);
            out
        };
        self.delivery
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rounds += 1;
        let mut sent = 0usize;
        for (client, pos) in clients {
            for (chunk_id, bounds, epoch, seq, time, state_hash, history_hash, entities) in &chunks {
                let tier = crate::delivery::tier_for_distance(
                    crate::delivery::distance_to_bounds(pos, bounds),
                );
                if !crate::delivery::send_due(tier, round, *chunk_id) {
                    self.delivery
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .skipped[tier.index()] += 1;
                    continue;
                }
                let mut payload = ClientSnapshotPayload {
                    chunk: *chunk_id,
                    round,
                    tier: tier as u8,
                    epoch: *epoch,
                    seq: *seq,
                    time: *time,
                    state_hash: *state_hash,
                    history_hash: *history_hash,
                    commit: [0u8; 32],
                    entities: entities.clone(),
                };
                payload.commit = payload.recompute_commit();
                let msg = Message::ClientSnapshot {
                    source: self.id.0,
                    payload,
                };
                let bytes = krapition_protocol::encode_frame(self.id.0, 0, 0, &msg)
                    .map(|f| f.len() as u64)
                    .unwrap_or(0);
                if self.send_to(client, 0, 0, &msg).await.is_ok() {
                    let mut st = self
                        .delivery
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    st.sent[tier.index()] += 1;
                    st.bytes[tier.index()] += bytes;
                    st.entities[tier.index()] += entities.len() as u64;
                    drop(st);
                    sent += 1;
                }
            }
        }
        sent
    }

    /// Test-only: one-way delay added to every frame this node sends
    /// (`chaos.rs`). RTT seen by the peer is the sum of both nodes' delays.
    #[cfg(test)]
    pub fn set_link_delay(&self, delay: Duration) {
        self.chaos.set_delay(delay);
    }

    /// Test-only: freeze both directions of this node's links for `period`
    /// (a WAN-style outage/spike). Recovers on its own.
    #[cfg(test)]
    pub fn stall_link(&self, period: Duration) {
        self.chaos.stall_for(period);
    }

    /// Enable the append-only audit log (hash-chained, tamper-evident).
    /// Recording failures are swallowed: an unwritable disk must not stop
    /// the node (security-v0.2 §3).
    pub async fn set_audit_log(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        let log = crate::audit::AuditLog::open(path)?;
        *self.audit.lock().await = Some(log);
        Ok(())
    }

    async fn audit_event(
        &self,
        kind: &str,
        chunk: Option<ChunkId>,
        epoch: Option<u64>,
        detail: String,
    ) {
        let guard = self.audit.lock().await;
        if let Some(log) = guard.as_ref() {
            let _ = log.record(self.id.0, kind, chunk, epoch, detail);
        }
    }

    async fn handle_message(self: Arc<Self>, msg: Message) {
        let sender = NodeId(msg.source());
        if self.is_expelled(sender) {
            return;
        }
        self.msg_recv.lock().await[msg.msg_type().index()] += 1;
        match msg {
            Message::Heartbeat { source, payload } => {
                let peer = NodeId(source);
                let Some(sender_hint) = payload.known_peers.iter().find(|h| h.id == source)
                else {
                    return;
                };
                let addr = sender_hint.addr.clone();
                let from_site = sender_hint.site.clone();
                let connected: Vec<NodeId> =
                    self.peers_tx.lock().await.keys().copied().collect();
                let known: Vec<(NodeId, String, Option<String>)> = payload
                    .known_peers
                    .iter()
                    .filter(|h| !self.is_expelled(NodeId(h.id)))
                    .map(|h| (NodeId(h.id), h.addr.clone(), h.site.clone()))
                    .collect();
                let dials = {
                    let mut m = self.membership.lock().await;
                    let d = m.heartbeat_from(
                        peer,
                        &addr,
                        from_site.as_deref(),
                        &known,
                        &connected,
                    );
                    for id in self.expelled_nodes() {
                        m.remove_peer(&id);
                    }
                    d
                };
                for (id, dial_addr) in dials {
                    if self.is_expelled(id) {
                        continue;
                    }
                    // Only the higher id dials: exactly one dialer per pair.
                    if id > self.id {
                        let me = self.clone();
                        me.dial(dial_addr).await;
                    }
                }
                // Ownership gossip (uri-routing-v0.2 §5-1). A node may
                // only gossip itself as an owner (Byzantine hardening:
                // third-party ownership claims in gossip are ignored; the
                // authoritative transitions are signed OwnershipClaims).
                let own_owned: Vec<OwnedHint> = payload
                    .owned
                    .iter()
                    .filter(|h| h.owner == source)
                    .cloned()
                    .collect();
                self.note_ownership(&own_owned).await;
            }
            Message::LogBatch { source, payload } => {
                self.handle_log_batch(NodeId(source), payload).await;
            }
            Message::LogAck { source, payload } => {
                self.acked
                    .lock()
                    .await
                    .insert((payload.chunk, NodeId(source)), payload.applied_seq);
            }
            Message::SnapshotRequest { source, payload } => {
                self.handle_snapshot_request(NodeId(source), payload).await;
            }
            Message::SnapshotData {
                source,
                epoch,
                payload,
            } => {
                self.handle_snapshot_data(NodeId(source), epoch, payload)
                    .await;
            }
            Message::OwnershipClaim {
                source,
                epoch,
                payload,
            } => {
                self.handle_claim(NodeId(source), epoch, payload).await;
            }
            Message::OwnershipAck { payload, epoch, .. } => {
                if let Some(tx) = self
                    .pending_claims
                    .lock()
                    .await
                    .remove(&(payload.chunk, epoch))
                {
                    let _ = tx.send(payload.accepted);
                }
            }
            Message::Freeze { .. } => {
                // Informational; the OwnershipClaim drives the takeover.
            }
            Message::Ping { source, payload } => {
                // Echo the nonce verbatim; the requester clocks the round
                // trip locally, so no shared clock is needed.
                let _ = self
                    .send_to(
                        NodeId(source),
                        0,
                        0,
                        &Message::Pong {
                            source: self.id.0,
                            payload: PongPayload {
                                nonce: payload.nonce,
                            },
                        },
                    )
                    .await;
            }
            Message::Pong { source, payload } => {
                let peer = NodeId(source);
                let sent = {
                    let mut pending = self.pending_pings.lock().await;
                    pending.remove(&(peer, payload.nonce))
                };
                if let Some(sent) = sent {
                    let sample = sent.elapsed();
                    self.membership.lock().await.note_rtt(peer, sample);
                }
            }
            Message::GhostBatch { source, payload } => {
                self.store_ghosts(
                    NodeId(source),
                    payload.from_chunk,
                    payload.to_chunk,
                    payload.ghosts,
                )
                .await;
            }
            Message::EntityHandoff { source, payload } => {
                self.handle_entity_handoff(NodeId(source), payload).await;
            }
            Message::EntityHandoffAck { payload, .. } => {
                self.handle_handoff_ack(payload.to_chunk, payload.id, payload.accepted)
                    .await;
            }
            Message::Viewpoint { source, payload } => {
                self.viewpoints
                    .lock()
                    .await
                    .insert(NodeId(source), payload.position);
            }
            Message::ClientSnapshot { .. } => {
                // Node → client direction only; ignore if a peer sends it here.
            }
            Message::CommitRequest { source, payload } => {
                if let Some(commit) = self.chunk_commit(payload.chunk).await {
                    let _ = self
                        .send_to(
                            NodeId(source),
                            0,
                            0,
                            &Message::ChunkCommit {
                                source: self.id.0,
                                payload: commit,
                            },
                        )
                        .await;
                }
            }
            Message::ChunkCommit { .. } => {
                // Node → client direction only.
            }
            Message::ProofRequest { source, payload } => {
                if let Some(proof) = self.chunk_proof(payload.chunk).await {
                    let _ = self
                        .send_to(
                            NodeId(source),
                            0,
                            0,
                            &Message::ProofData {
                                source: self.id.0,
                                payload: Box::new(proof),
                            },
                        )
                        .await;
                }
            }
            Message::ProofData { .. } => {
                // Node → client direction only.
            }
            Message::EquivocationProof { payload, .. } => {
                let _ = self.observe_evidence(*payload).await;
            }
        }
    }

    async fn handle_log_batch(&self, source: NodeId, batch: LogBatchPayload) {
        // Byzantine check (docs/byzantine.md): the batch must carry the
        // sender's signed log head matching the batch metadata.
        let head_ok = matches!(
            &batch.head.statement,
            Statement::LogHead { chunk, epoch, seq, time, .. }
                if *chunk == batch.chunk
                    && *epoch == batch.epoch
                    && *seq == batch.events.last().map(|e| e.seq).unwrap_or(0)
                    && *time == batch.tip_time
        );
        if !head_ok || self.admit_statement(&batch.head, source).await.is_err() {
            return;
        }
        if self.is_expelled(source) {
            return;
        }
        let mut need_snapshot = false;
        let mut ack_seq: Option<u64> = None;
        {
            let mut roles = self.roles.lock().await;
            if let Some(Role::Standby {
                chunk,
                expected_seq,
                ..
            }) = roles.get_mut(&batch.chunk)
            {
                for ev in &batch.events {
                    if ev.seq <= *expected_seq {
                        continue; // duplicate delivery.
                    }
                    if ev.seq != *expected_seq + 1 {
                        need_snapshot = true; // gap: resync from snapshot.
                        break;
                    }
                    let event = Event {
                        time: ev.time,
                        id: krapition_physics::EventId(ev.id),
                        kind: ev.kind.clone(),
                    };
                    if chunk.push_event(event).is_err() || chunk.step_until(ev.time).is_err()
                    {
                        need_snapshot = true;
                        break;
                    }
                    *expected_seq = ev.seq;
                }
                // Stay time-aligned with the active tip.
                if !need_snapshot
                    && batch.tip_time >= chunk.time()
                    && chunk.step_until(batch.tip_time).is_err()
                {
                    need_snapshot = true;
                }
                ack_seq = Some(*expected_seq);
            }
        }
        if let Some(seq) = ack_seq {
            let _ = self
                .send_to(
                    source,
                    0,
                    seq,
                    &Message::LogAck {
                        source: self.id.0,
                        payload: LogAckPayload {
                            chunk: batch.chunk,
                            applied_seq: seq,
                        },
                    },
                )
                .await;
        }
        if need_snapshot {
            let _ = self
                .send_to(
                    source,
                    0,
                    0,
                    &Message::SnapshotRequest {
                        source: self.id.0,
                        payload: SnapshotRequestPayload { chunk: batch.chunk },
                    },
                )
                .await;
        }
    }

    async fn handle_snapshot_request(&self, source: NodeId, req: SnapshotRequestPayload) {
        let snap = {
            let roles = self.roles.lock().await;
            match roles.get(&req.chunk) {
                Some(Role::Active { chunk, epoch }) => {
                    let epoch = *epoch;
                    // No new events since the periodic snapshot: skip the
                    // world clone and serve the cache.
                    match self.snap_cache.lock().await.get(&req.chunk).cloned() {
                        Some(s) if s.seq == chunk.seq() => Some((s, epoch)),
                        _ => Some((chunk.snapshot(), epoch)),
                    }
                }
                Some(Role::Frozen { snapshot, epoch }) => Some((snapshot.clone(), *epoch)),
                _ => None,
            }
        };
        if let Some((snapshot, epoch)) = snap {
            let head = self.sign_snapshot_head(req.chunk, epoch, &snapshot);
            let _ = self
                .send_to(
                    source,
                    epoch,
                    snapshot.seq,
                    &Message::SnapshotData {
                        source: self.id.0,
                        epoch,
                        payload: Box::new(SnapshotDataPayload {
                            chunk: req.chunk,
                            snapshot,
                            head,
                        }),
                    },
                )
                .await;
        }
    }

    async fn handle_snapshot_data(
        &self,
        source: NodeId,
        epoch: u64,
        data: Box<SnapshotDataPayload>,
    ) {
        // Byzantine check: the snapshot must match the sender's signed
        // log head (chunk, epoch, seq, time, state/history hashes) so an
        // unsigned or substituted state is rejected.
        let head_ok = matches!(
            &data.head.statement,
            Statement::LogHead { chunk, epoch: he, seq, time, state_hash, history_hash }
                if *chunk == data.chunk
                    && *he == epoch
                    && *seq == data.snapshot.seq
                    && *time == data.snapshot.time
                    && *state_hash
                        == krapition_physics::state_hash(
                            &data.snapshot.world,
                            data.snapshot.time,
                            data.snapshot.seq,
                            data.snapshot.gravity,
                        )
                    && *history_hash == data.snapshot.history_hash
        );
        if !head_ok || self.admit_statement(&data.head, source).await.is_err() {
            return;
        }
        if self.is_expelled(source) {
            return;
        }
        let mut roles = self.roles.lock().await;
        match roles.get(&data.chunk).map(Role::epoch) {
            Some(cur) if epoch < cur => {} // stale: ignore.
            Some(_) => {
                // Forward-only fill (migration top-up or standby catch-up).
                if let Some(role) = roles.get_mut(&data.chunk) {
                    let (chunk, expected) = match role {
                        Role::Standby {
                            chunk,
                            expected_seq,
                            epoch: role_epoch,
                            ..
                        } => {
                            *role_epoch = epoch;
                            (chunk, Some(expected_seq))
                        }
                        Role::Active { chunk, epoch: role_epoch } => {
                            *role_epoch = epoch;
                            (chunk, None)
                        }
                        Role::Frozen { .. } => return,
                    };
                    if data.snapshot.seq > chunk.seq() {
                        chunk.restore(&data.snapshot);
                        if let Some(e) = expected {
                            *e = data.snapshot.seq;
                        }
                    }
                }
            }
            None => {
                // No role yet (migration target): stage as standby; the
                // OwnershipClaim promotes it.
                let mut fresh = Chunk::new(data.snapshot.world.clone(), data.snapshot.gravity);
                fresh.restore(&data.snapshot);
                roles.insert(
                    data.chunk,
                    Role::Standby {
                        chunk: fresh,
                        epoch,
                        owner: source,
                        expected_seq: data.snapshot.seq,
                    },
                );
            }
        }
    }

    async fn handle_claim(&self, source: NodeId, epoch: u64, claim: OwnershipClaimPayload) {
        // Byzantine check: the claim must carry the sender's Ed25519
        // signature over the matching Ownership statement.
        let stmt_ok = claim.epoch == epoch
            && matches!(
                &claim.signed.statement,
                Statement::Ownership { chunk, epoch: ce, from_seq }
                    if *chunk == claim.chunk
                        && *ce == claim.epoch
                        && *from_seq == claim.from_seq
            );
        if !stmt_ok || self.admit_statement(&claim.signed, source).await.is_err() {
            self.role_events.lock().await.claims_rejected += 1;
            self.audit_event(
                "claim_rejected",
                Some(claim.chunk),
                Some(epoch),
                format!("bad signature from {}", source.hex()),
            )
            .await;
            let _ = self
                .send_to(
                    source,
                    epoch,
                    0,
                    &Message::OwnershipAck {
                        source: self.id.0,
                        epoch,
                        payload: OwnershipAckPayload {
                            chunk: claim.chunk,
                            epoch,
                            accepted: false,
                        },
                    },
                )
                .await;
            return;
        }
        if self.is_expelled(source) {
            return;
        }
        // `cur > epoch` rejects stale claims. Equal epoch is accepted
        // idempotently (duplicate SnapshotData already staged the epoch);
        // single-standby per chunk is assumed (v0.2 §13).
        let accepted = {
            let mut roles = self.roles.lock().await;
            let cur = roles.get(&claim.chunk).map(Role::epoch).unwrap_or(0);
            if cur > epoch {
                false
            } else {
                match roles.remove(&claim.chunk) {
                    Some(Role::Active { chunk, .. }) => {
                        if cur == epoch {
                            // Duplicate claim: already the writer.
                            roles.insert(claim.chunk, Role::Active { chunk, epoch });
                        } else {
                            // Step down: higher epoch took over.
                            let expected = chunk.seq();
                            roles.insert(
                                claim.chunk,
                                Role::Standby {
                                    chunk,
                                    epoch,
                                    owner: source,
                                    expected_seq: expected,
                                },
                            );
                        }
                        true
                    }
                    Some(Role::Standby { chunk, .. }) => {
                        roles.insert(claim.chunk, Role::Active { chunk, epoch });
                        true
                    }
                    Some(Role::Frozen { .. }) => {
                        roles.insert(
                            claim.chunk,
                            Role::Standby {
                                chunk: Chunk::new(World::new(), [0.0, 0.0, 0.0]),
                                epoch,
                                owner: source,
                                expected_seq: 0,
                            },
                        );
                        true
                    }
                    None => {
                        // Accept only with a staged snapshot (migration).
                        match self.pending_snaps.lock().await.remove(&claim.chunk) {
                            Some(snap) => {
                                let mut fresh =
                                    Chunk::new(snap.world.clone(), snap.gravity);
                                fresh.restore(&snap);
                                roles.insert(
                                    claim.chunk,
                                    Role::Active {
                                        chunk: fresh,
                                        epoch,
                                    },
                                );
                                true
                            }
                            None => false,
                        }
                    }
                }
            }
        };
        if accepted {
            self.role_events.lock().await.claims_accepted += 1;
        } else {
            self.role_events.lock().await.claims_rejected += 1;
        }
        self.audit_event(
            if accepted { "claim_accepted" } else { "claim_rejected" },
            Some(claim.chunk),
            Some(epoch),
            format!("from {}", source.0.iter().map(|b| format!("{b:02x}")).collect::<String>()),
        )
        .await;
        let _ = self
            .send_to(
                source,
                epoch,
                0,
                &Message::OwnershipAck {
                    source: self.id.0,
                    epoch,
                    payload: OwnershipAckPayload {
                        chunk: claim.chunk,
                        epoch,
                        accepted,
                    },
                },
            )
            .await;
        // Auto standby re-replication: I just became the Active writer of a
        // chunk whose replica situation I don't control yet (migration
        // takeover, promotion by claim). Place a replacement if enabled.
        if accepted && self.auto_standby_enabled() {
            if let Ok(Some(peer)) = self.ensure_standby(claim.chunk).await {
                self.audit_event(
                    "standby_replaced",
                    Some(claim.chunk),
                    Some(epoch),
                    format!("after claim, host {peer}"),
                )
                .await;
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use krapition_physics::krapition_ecs::{EntityId, RigidBody, Transform, Velocity};
    use krapition_physics::{Chunk, Event, EventId, EventKind};

    const HB: Duration = Duration::from_millis(20);
    const DEAD: Duration = Duration::from_millis(200);

    fn genesis() -> krapition_physics::krapition_ecs::World {
        let mut w = krapition_physics::krapition_ecs::World::new();
        w.spawn(
            EntityId(1),
            Transform {
                position: [0.0, 10.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [0.0; 3],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 0.0,
            },
            0.5,
        )
        .unwrap();
        w
    }

    fn force(id: u64, t: f64) -> Event {
        Event {
            time: t,
            id: EventId(id),
            kind: EventKind::Force {
                entity: EntityId(1),
                impulse: [1.0, 0.0, 0.0],
            },
        }
    }

    async fn wait_for<F, Fut>(mut cond: F, timeout_ms: u64, what: &str)
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        let start = std::time::Instant::now();
        loop {
            if cond().await {
                return;
            }
            assert!(
                start.elapsed() < Duration::from_millis(timeout_ms),
                "timed out waiting for {what}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn conflicting_log_head(stmt: &Statement) -> Statement {
        match stmt {
            Statement::LogHead {
                chunk,
                epoch,
                seq,
                time,
                state_hash,
                history_hash,
            } => {
                let mut sh = *state_hash;
                sh[0] ^= 0xFF;
                let mut hh = *history_hash;
                hh[0] ^= 0xFF;
                Statement::LogHead {
                    chunk: *chunk,
                    epoch: *epoch,
                    seq: *seq,
                    time: *time,
                    state_hash: sh,
                    history_hash: hh,
                }
            }
            other => other.clone(),
        }
    }

    /// Byzantine owner equivocation (docs/byzantine.md): a node signs two
    /// conflicting log heads for the same `(chunk, epoch, seq)`. Any peer
    /// verifies the Ed25519 proof, expels the accused, promotes its standby
    /// with epoch+1, and gossips the proof so other honest nodes expel too.
    #[tokio::test]
    async fn equivocation_proof_expels_owner_propagates_and_fails_over() {
        use krapition_protocol::EquivocationProofPayload;

        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        let c = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        for n in [&a, &b, &c] {
            wait_for(
                || async { n.alive_peers().await.len() >= 2 },
                5000,
                "three-node mesh",
            )
            .await;
        }
        wait_for(
            || async {
                b.alive_peers().await.contains(&c.my_id())
                    && c.alive_peers().await.contains(&b.my_id())
            },
            5000,
            "b and c direct",
        )
        .await;

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        active.push_event(force(1, 0.3)).unwrap();
        active.step_until(0.5).unwrap();
        a.add_active_chunk(1, active, 1).await;
        b.add_standby_chunk(1, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;
        a.flush_chunk_to(1, b.my_id()).await.unwrap();
        wait_for(
            || async { b.chunk_seq(1).await == Some(1) },
            3000,
            "standby synced",
        )
        .await;

        let honest = a.signed_chunk_head(1).await.unwrap();
        let forged = a.sign_statement(conflicting_log_head(&honest.statement));
        let proof = EquivocationProofPayload {
            accused: a.my_id().0,
            first: honest,
            second: forged,
        };
        assert_eq!(
            crate::byzantine::verify_equivocation_proof(&proof),
            Ok(a.my_id())
        );

        // Deliver the proof to B from an unrelated client; B verifies,
        // expels A, promotes its standby and broadcasts the proof to C.
        let client = NodeId([0x91; 32]);
        let mut stream = tokio::net::TcpStream::connect(b.addr()).await.unwrap();
        crate::transport::write_message(
            &mut stream,
            client.0,
            0,
            0,
            &Message::EquivocationProof {
                source: client.0,
                payload: Box::new(proof),
            },
        )
        .await
        .unwrap();

        wait_for(
            || async { b.is_expelled(a.my_id()) },
            3000,
            "b expels a",
        )
        .await;
        wait_for(|| async { b.is_active(1).await }, 8000, "b promotes standby").await;
        assert_eq!(b.role_epoch(1).await, Some(2));
        assert_eq!(b.role_event_stats().await.failover_promotions, 1);
        wait_for(
            || async { c.is_expelled(a.my_id()) },
            5000,
            "c expels a via gossip",
        )
        .await;
        assert!(b.equivocation_proofs().iter().any(|p| p.accused == a.my_id().0));
        assert!(c.equivocation_proofs().iter().any(|p| p.accused == a.my_id().0));
        for p in c.equivocation_proofs() {
            assert_eq!(crate::byzantine::verify_equivocation_proof(&p), Ok(a.my_id()));
        }
        assert!(!b.alive_peers().await.contains(&a.my_id()));

        a.shutdown().await;
        b.shutdown().await;
        c.shutdown().await;
    }

    /// A contradictory signed log head received on the normal replication
    /// path is detected automatically (same `(chunk, epoch, seq)`, different
    /// hashes) and expels the signer without an operator.
    #[tokio::test]
    async fn conflicting_signed_head_is_auto_detected_and_expels_owner() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async {
                a.alive_peers().await.contains(&b.my_id())
                    && b.alive_peers().await.contains(&a.my_id())
            },
            3000,
            "mesh",
        )
        .await;

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        active.push_event(force(1, 0.3)).unwrap();
        active.step_until(0.5).unwrap();
        a.add_active_chunk(1, active, 1).await;
        b.add_standby_chunk(1, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;
        a.flush_chunk_to(1, b.my_id()).await.unwrap();
        wait_for(
            || async { b.chunk_seq(1).await == Some(1) },
            3000,
            "standby synced",
        )
        .await;

        let honest = a.signed_chunk_head(1).await.unwrap();
        let conflicting = a.sign_statement(conflicting_log_head(&honest.statement));
        b.admit_statement(&conflicting, a.my_id())
            .await
            .expect("signature itself is valid");
        wait_for(
            || async { b.is_expelled(a.my_id()) },
            3000,
            "b expels a",
        )
        .await;
        wait_for(|| async { b.is_active(1).await }, 8000, "b promotes").await;
        assert_eq!(b.role_epoch(1).await, Some(2));
        assert_eq!(b.role_event_stats().await.failover_promotions, 1);
        a.shutdown().await;
        b.shutdown().await;
    }

    /// Forged signatures, mismatched statements and framed proofs are
    /// rejected: no unsigned/half-signed claim changes roles and no invalid
    /// proof expels an innocent node.
    #[tokio::test]
    async fn forged_signatures_and_framed_evidence_are_rejected() {
        use krapition_protocol::EquivocationProofPayload;

        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "mesh",
        )
        .await;
        a.add_active_chunk(1, Chunk::new(genesis(), [0.0; 3]), 1).await;

        // Signed statement does not match the claim fields -> rejected.
        let signed = b.sign_statement(Statement::Ownership {
            chunk: 1,
            epoch: 2,
            from_seq: 99,
        });
        a.handle_claim(
            b.my_id(),
            2,
            OwnershipClaimPayload {
                chunk: 1,
                epoch: 2,
                from_seq: 5,
                signed,
            },
        )
        .await;
        let st = a.role_event_stats().await;
        assert_eq!(st.claims_accepted, 0);
        assert_eq!(st.claims_rejected, 1);
        assert_eq!(a.role_epoch(1).await, Some(1));

        // Corrupted signature is not a proof.
        let honest = a.signed_chunk_head(1).await.unwrap();
        let mut bad = a.sign_statement(conflicting_log_head(&honest.statement));
        bad.signature[0] ^= 1;
        let proof = EquivocationProofPayload {
            accused: a.my_id().0,
            first: honest.clone(),
            second: bad,
        };
        assert_eq!(
            b.observe_evidence(proof).await,
            Err(crate::byzantine::ByzantineError::BadSignature)
        );
        // Different signer cannot frame A.
        let framed = EquivocationProofPayload {
            accused: a.my_id().0,
            first: honest.clone(),
            second: b.sign_statement(conflicting_log_head(&honest.statement)),
        };
        assert_eq!(
            b.observe_evidence(framed).await,
            Err(crate::byzantine::ByzantineError::WrongAccused)
        );
        assert!(!b.is_expelled(a.my_id()));
        assert!(b.equivocation_proofs().is_empty());
        a.shutdown().await;
        b.shutdown().await;
    }

    /// Auto standby re-replication (docs/wide-area.md §4-4): when the owner
    /// dies, the promoting standby becomes Active and automatically places
    /// a replacement standby on a remaining alive peer.
    #[tokio::test]
    async fn promoted_owner_automatically_replaces_standby() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        let c = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        for n in [&a, &b, &c] {
            wait_for(
                || async { n.alive_peers().await.len() >= 2 },
                5000,
                "three-node mesh",
            )
            .await;
        }
        b.set_auto_standby(true);

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        active.push_event(force(1, 0.3)).unwrap();
        active.step_until(0.5).unwrap();
        a.add_active_chunk(1, active, 1).await;
        b.add_standby_chunk(1, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;
        a.flush_chunk_to(1, b.my_id()).await.unwrap();
        wait_for(
            || async { b.chunk_seq(1).await == Some(1) },
            3000,
            "b synced",
        )
        .await;

        a.shutdown().await;
        wait_for(|| async { b.is_active(1).await }, 8000, "b promotes").await;
        assert_eq!(b.role_epoch(1).await, Some(2));
        // The new owner places a replacement standby on the remaining peer.
        wait_for(
            || async { c.chunk_seq(1).await == Some(1) },
            8000,
            "c staged replacement standby",
        )
        .await;
        assert_eq!(c.standby_owner(1).await, Some(b.my_id()));
        assert_eq!(c.role_epoch(1).await, Some(2));
        wait_for(
            || async { b.standby_hosts_of(1).await.contains(&c.my_id()) },
            3000,
            "host recorded on new owner",
        )
        .await;
        b.shutdown().await;
        c.shutdown().await;
    }

    /// When a standby host dies but the chunk is still Active here, auto
    /// placement puts a replacement on another alive peer.
    #[tokio::test]
    async fn standby_failure_triggers_replacement() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        let c = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        for n in [&a, &b, &c] {
            wait_for(
                || async { n.alive_peers().await.len() >= 2 },
                5000,
                "three-node mesh",
            )
            .await;
        }
        a.set_auto_standby(true);

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        active.push_event(force(1, 0.2)).unwrap();
        active.step_until(0.5).unwrap();
        a.add_active_chunk(1, active, 1).await;
        b.add_standby_chunk(1, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;
        a.flush_chunk_to(1, b.my_id()).await.unwrap();
        wait_for(
            || async { b.chunk_seq(1).await == Some(1) },
            3000,
            "b synced",
        )
        .await;

        // The standby host dies; the owner keeps the chunk and replaces it.
        b.shutdown().await;
        wait_for(
            || async { c.chunk_seq(1).await == Some(1) },
            8000,
            "c staged replacement standby",
        )
        .await;
        assert_eq!(c.standby_owner(1).await, Some(a.my_id()));
        assert!(a.is_active(1).await);
        assert_eq!(a.role_epoch(1).await, Some(1));
        assert_eq!(a.standby_hosts_of(1).await, vec![c.my_id()]);
        a.shutdown().await;
        c.shutdown().await;
    }

    /// Placement respects site failure domains and never reuses an
    /// existing standby host: two `ensure_standby` calls land on two
    /// different other-site peers.
    #[tokio::test]
    async fn auto_standby_respects_site_and_dedups_hosts() {
        let cfg = |site: &str| {
            site_cfg(
                site,
                Duration::from_millis(20),
                Duration::from_millis(200),
                Duration::from_millis(50),
                Duration::from_millis(500),
            )
        };
        let a = Node::start_sited("127.0.0.1:0", vec![], cfg("tokyo")).await;
        let b = Node::start_sited("127.0.0.1:0", vec![a.addr().to_string()], cfg("osaka")).await;
        let c = Node::start_sited("127.0.0.1:0", vec![a.addr().to_string()], cfg("osaka")).await;
        wait_for(
            || async { a.alive_peers().await.len() >= 2 },
            5000,
            "mesh",
        )
        .await;
        wait_for(
            || async {
                a.site_of(b.my_id()).await.as_deref() == Some("osaka")
                    && a.site_of(c.my_id()).await.as_deref() == Some("osaka")
            },
            5000,
            "sites known",
        )
        .await;
        a.add_active_chunk(1, Chunk::new(genesis(), [0.0; 3]), 1).await;

        let h1 = a.ensure_standby(1).await.unwrap().expect("first host");
        assert_ne!(h1, a.my_id());
        let h2 = a.ensure_standby(1).await.unwrap().expect("second host");
        assert_ne!(h2, h1);
        let mut want = vec![h1, h2];
        want.sort();
        assert_eq!(a.standby_hosts_of(1).await, want);

        // Both peers staged the standby replica of the tokyo owner.
        wait_for(
            || async {
                b.chunk_seq(1).await == Some(0)
                    && c.chunk_seq(1).await == Some(0)
                    && b.standby_owner(1).await == Some(a.my_id())
                    && c.standby_owner(1).await == Some(a.my_id())
            },
            3000,
            "both peers staged standby",
        )
        .await;
        a.shutdown().await;
        b.shutdown().await;
        c.shutdown().await;
    }

    #[tokio::test]
    async fn two_nodes_see_each_other() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "a sees b",
        )
        .await;
        // Both directions: the dialer registers the acceptor only after
        // the first heartbeat arrives.
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn gossip_forms_three_node_mesh() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        // C only dials A; it must learn B (and be learned by B) via gossip.
        let c = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        for (n, name) in [(&a, "a"), (&b, "b"), (&c, "c")] {
            let (x, y) = match name {
                "a" => (b.my_id(), c.my_id()),
                "b" => (a.my_id(), c.my_id()),
                _ => (a.my_id(), b.my_id()),
            };
            wait_for(
                || async {
                    let p = n.alive_peers().await;
                    p.contains(&x) && p.contains(&y)
                },
                5000,
                "full mesh",
            )
            .await;
        }
        a.shutdown().await;
        b.shutdown().await;
        c.shutdown().await;
    }

    #[tokio::test]
    async fn log_replication_matches_state() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "a sees b",
        )
        .await;
        // Both directions: the dialer registers the acceptor only after
        // the first heartbeat arrives.
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        for (i, t) in [0.2, 0.5, 0.9].iter().enumerate() {
            active.push_event(force(i as u64 + 1, *t)).unwrap();
        }
        active.step_until(1.0).unwrap();
        a.add_active_chunk(7, active, 1).await;
        b.add_standby_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;

        a.flush_chunk_to(7, b.my_id()).await.unwrap();
        wait_for(|| async { b.chunk_seq(7).await == Some(3) }, 3000, "b caught up").await;
        wait_for(
            || async { a.acked_seq(7, b.my_id()).await == 3 },
            3000,
            "a got ack",
        )
        .await;

        let wa = a.clone_world(7).await.unwrap();
        let wb = b.clone_world(7).await.unwrap();
        assert_eq!(wa.col_pos(), wb.col_pos());
        assert_eq!(wa.col_vel(), wb.col_vel());
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn failover_promotes_standby() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "a sees b",
        )
        .await;
        // Both directions: the dialer registers the acceptor only after
        // the first heartbeat arrives.
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        active.push_event(force(1, 0.3)).unwrap();
        active.step_until(0.5).unwrap();
        a.add_active_chunk(7, active, 1).await;
        b.add_standby_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;
        a.flush_chunk_to(7, b.my_id()).await.unwrap();
        wait_for(|| async { b.chunk_seq(7).await == Some(1) }, 3000, "synced").await;

        // Kill the owner: standby must promote itself after the timeout.
        a.shutdown().await;
        wait_for(|| async { b.is_active(7).await }, 5000, "b promoted").await;
        assert_eq!(b.role_epoch(7).await, Some(2));
        // Audit: one dead owner observed, one promotion performed.
        let ev = b.role_event_stats().await;
        assert_eq!(ev.failover_promotions, 1);
        assert!(ev.partitions_observed >= 1);
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn chunk_load_accounting() {
        let n = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let mut w = krapition_physics::krapition_ecs::World::new();
        w.spawn(
            EntityId(1),
            Transform {
                position: [5.0, 10.0, 5.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [0.0; 3],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.3,
                restitution: 0.3,
            },
            0.5,
        )
        .unwrap();
        n.add_active_chunk(1, Chunk::new(w, [0.0, -9.81, 0.0]), 1)
            .await;
        n.step_chunk_until(1, 0.5).await.unwrap();
        n.with_world_mut(1, |w| w.alive_count()).await;
        let loads = n.take_chunk_loads().await;
        assert_eq!(loads.len(), 1, "only owned chunks are reported");
        assert_eq!(loads[0].0, 1);
        assert!(loads[0].1 > 0, "work_ns must record step/world time");
        assert_eq!(loads[0].2, 1, "entities = alive count");
        // take は会計をリセットする（entities は残る）
        let again = n.take_chunk_loads().await;
        assert_eq!(again[0].1, 0, "work resets after take");
        assert_eq!(again[0].2, 1);
        n.shutdown().await;
    }

    fn world_with_xs(xs: &[f64]) -> krapition_physics::krapition_ecs::World {
        use krapition_physics::krapition_ecs::{EntityId, RigidBody, Transform, Velocity};
        let mut w = krapition_physics::krapition_ecs::World::new();
        for (i, x) in xs.iter().enumerate() {
            w.spawn(
                EntityId(i as u128 + 1),
                Transform {
                    position: [*x, 5.0, 5.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                Velocity {
                    linear: [1.0, 0.0, 0.0],
                    angular: [0.0; 3],
                },
                RigidBody {
                    inverse_mass: 1.0,
                    friction: 0.3,
                    restitution: 0.3,
                },
                0.5,
            )
            .unwrap();
        }
        w
    }

    #[tokio::test]
    async fn split_chunk_partitions_bounds_and_can_migrate() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;

        let bounds = Bounds {
            min: [0.0, 0.0, 0.0],
            max: [100.0, 10.0, 10.0],
        };
        a.add_active_chunk(
            7,
            Chunk::new(world_with_xs(&[10.0, 30.0, 70.0, 90.0]), [0.0; 3]),
            1,
        )
        .await;
        a.set_bounds(7, bounds).await;

        let rep = a.split_chunk(7, 8, 0, 50.0).await.unwrap();
        assert_eq!(rep.moved, 2);
        assert_eq!(rep.remaining, 2);
        assert_eq!(rep.cut_bonds, 0);
        // 新しいチャンクは同じノードの Active で、境界が 2 つに割れる
        assert!(a.is_active(8).await);
        assert_eq!(
            a.bounds_of(7).await,
            Some(Bounds {
                min: [0.0, 0.0, 0.0],
                max: [50.0, 10.0, 10.0]
            })
        );
        assert_eq!(
            a.bounds_of(8).await,
            Some(Bounds {
                min: [50.0, 0.0, 0.0],
                max: [100.0, 10.0, 10.0]
            })
        );
        let w7 = a.clone_world(7).await.unwrap();
        let w8 = a.clone_world(8).await.unwrap();
        assert_eq!(w7.alive_count(), 2);
        assert_eq!(w8.alive_count(), 2);
        assert!(w8.col_pos().iter().all(|p| p[0] >= 50.0));
        assert!(w7.col_pos().iter().all(|p| p[0] < 50.0));
        // 速度も保たれている
        assert!(w8.col_vel().iter().all(|v| v[0] == 1.0));

        // 新チャンクを peer へ移せる（owner が変わる）
        assert!(a.migrate_chunk_to(8, b.my_id()).await.unwrap());
        assert!(!a.is_active(8).await);
        wait_for(|| async { b.is_active(8).await }, 3000, "b active 8").await;
        assert_eq!(b.clone_world(8).await.unwrap().alive_count(), 2);

        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn merge_chunks_unions_entities_and_bounds() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let bounds = Bounds {
            min: [0.0, 0.0, 0.0],
            max: [100.0, 10.0, 10.0],
        };
        a.add_active_chunk(
            7,
            Chunk::new(world_with_xs(&[10.0, 30.0, 70.0, 90.0]), [0.0; 3]),
            1,
        )
        .await;
        a.set_bounds(7, bounds).await;
        a.split_chunk(7, 8, 0, 50.0).await.unwrap();

        let rep = a.merge_chunks(7, 8).await.unwrap();
        assert_eq!(rep.keep, 7);
        assert_eq!(rep.absorbed, 8);
        assert_eq!(rep.entities, 4);
        assert!(a.is_active(7).await);
        assert_eq!(a.chunk_seq(8).await, None, "absorbed chunk is gone");
        assert_eq!(a.bounds_of(7).await, Some(bounds));
        assert_eq!(a.bounds_of(8).await, None);
        assert_eq!(a.clone_world(7).await.unwrap().alive_count(), 4);

        // 消えたチャンクの統合・同じチャンク同士・範囲外の分割はエラー
        assert!(a.merge_chunks(7, 8).await.is_err());
        assert!(a.merge_chunks(7, 7).await.is_err());
        assert!(a.split_chunk(7, 9, 0, 500.0).await.is_err());
        assert!(a.split_chunk(7, 9, 3, 50.0).await.is_err());

        a.shutdown().await;
    }

    fn bx(x0: f64, x1: f64) -> Bounds {
        Bounds {
            min: [x0, 0.0, 0.0],
            max: [x1, 10.0, 10.0],
        }
    }

    fn set_work(n: &Node, chunk: ChunkId, ns: u64) {
        n.work.lock().unwrap().insert(chunk, ns);
    }

    async fn samples_of(nodes: &[(&Node, NodeId)]) -> Vec<crate::rebalance::LoadSample> {
        let mut out = Vec::new();
        for (n, id) in nodes {
            for (c, work_ns, entities) in n.take_chunk_loads().await {
                out.push(crate::rebalance::LoadSample {
                    chunk: c,
                    owner: *id,
                    work_ns,
                    entities,
                });
            }
        }
        out
    }

    async fn wait_mesh(a: &Node, b: &Node) {
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;
    }

    #[tokio::test]
    async fn rebalance_controller_migrates_chunk_over_real_mesh() {
        use crate::rebalance::{RebalanceAction, RebalanceController, RebalancePolicy};
        use crate::topology::Topology;

        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_mesh(&a, &b).await;
        let id_a = a.my_id();
        let id_b = b.my_id();
        let nodes = vec![a.clone(), b.clone()];

        let mut topo = Topology::new();
        topo.insert(1, id_a, bx(0.0, 50.0));
        topo.insert(2, id_a, bx(50.0, 100.0));
        topo.insert(3, id_b, bx(100.0, 150.0));
        a.add_active_chunk(1, Chunk::new(world_with_xs(&[10.0, 30.0]), [0.0; 3]), 1)
            .await;
        a.add_active_chunk(2, Chunk::new(world_with_xs(&[60.0, 70.0]), [0.0; 3]), 1)
            .await;
        b.add_active_chunk(3, Chunk::new(world_with_xs(&[110.0, 120.0]), [0.0; 3]), 1)
            .await;
        for chunk in [1, 2, 3] {
            let owner = topo.owner_of(chunk).unwrap();
            let node = if owner == id_a { &a } else { &b };
            node.set_bounds(chunk, topo.bounds_of(chunk).unwrap()).await;
        }
        topo.wire(&nodes).await;
        let mut ctl = RebalanceController::new(RebalancePolicy::default(), 4);

        // A: 70+30, B: 20 → C2 を A→B へ移すと最適（65% 改善）
        set_work(&a, 1, 70);
        set_work(&a, 2, 30);
        set_work(&b, 3, 20);
        let samples = samples_of(&[(&a, id_a), (&b, id_b)]).await;
        let act = ctl
            .decide(0, &samples, topo.bounds(), topo.owners())
            .expect("migrate decision");
        assert_eq!(
            act,
            RebalanceAction::Migrate {
                chunk: 2,
                from: id_a,
                to: id_b,
            }
        );
        assert!(topo.apply(&act, &nodes).await.unwrap());
        ctl.applied(&act, 0);
        wait_for(|| async { b.is_active(2).await }, 3000, "b active 2").await;
        assert!(!a.is_active(2).await);
        assert_eq!(b.clone_world(2).await.unwrap().alive_count(), 2);
        // Topology::apply が所有者・境界・隣接を引き継ぐ
        assert_eq!(topo.owner_of(2), Some(id_b));
        assert_eq!(b.bounds_of(2).await, Some(topo.bounds_of(2).unwrap()));
        let b_nb = b.neighbors.lock().await;
        assert!(b_nb.get(&2).into_iter().flatten().any(|n| n.chunk == 3));
        assert!(b_nb.get(&3).into_iter().flatten().any(|n| n.chunk == 2));
        drop(b_nb);
        assert_eq!(a.role_event_stats().await.migrations_completed, 1);

        // 移譲後は均衡 → 何も動かさない（ピングポングしない）
        set_work(&a, 1, 60);
        set_work(&b, 2, 30);
        set_work(&b, 3, 30);
        let samples = samples_of(&[(&a, id_a), (&b, id_b)]).await;
        assert_eq!(
            ctl.decide(1_000, &samples, topo.bounds(), topo.owners()),
            None
        );

        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn rebalance_controller_split_migrate_merge_over_real_mesh() {
        use crate::rebalance::{RebalanceAction, RebalanceController, RebalancePolicy};
        use crate::topology::Topology;

        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_mesh(&a, &b).await;
        let id_a = a.my_id();
        let id_b = b.my_id();
        let nodes = vec![a.clone(), b.clone()];

        let xs1: Vec<f64> = (0..200).map(|i| 10.0 + i as f64 * 0.4).collect();
        let xs2: Vec<f64> = (0..100).map(|i| 110.0 + i as f64 * 0.4).collect();
        let b1 = bx(0.0, 100.0);
        let b2 = bx(100.0, 200.0);
        let mut topo = Topology::new();
        topo.insert(1, id_a, b1);
        topo.insert(2, id_b, b2);
        a.add_active_chunk(1, Chunk::new(world_with_xs(&xs1), [0.0; 3]), 1)
            .await;
        a.set_bounds(1, b1).await;
        b.add_active_chunk(2, Chunk::new(world_with_xs(&xs2), [0.0; 3]), 1)
            .await;
        b.set_bounds(2, b2).await;
        topo.wire(&nodes).await;

        let policy = RebalancePolicy {
            migrate_threshold: 1.6,
            split_factor: 1.6,
            merge_factor: 1.25,
            min_split_entities: 100,
            min_split_span: 40.0,
            cooldown_ns: 1_000,
        };
        let mut ctl = RebalanceController::new(policy, 3);

        // 1) 分割: C1 が per-entity で 2 倍重い → 中央 x=50 で C1+C3 に分割
        set_work(&a, 1, 400);
        set_work(&b, 2, 100);
        let samples = samples_of(&[(&a, id_a), (&b, id_b)]).await;
        let act = ctl
            .decide(0, &samples, topo.bounds(), topo.owners())
            .expect("split decision");
        assert_eq!(
            act,
            RebalanceAction::Split {
                chunk: 1,
                new_chunk: 3,
                owner: id_a,
                axis: 0,
                coord: 50.0,
            }
        );
        assert!(topo.apply(&act, &nodes).await.unwrap());
        ctl.applied(&act, 0);
        assert_eq!(ctl.pairs(), &[(1, 3)]);
        let e1 = a.clone_world(1).await.unwrap().alive_count();
        let e3 = a.clone_world(3).await.unwrap().alive_count();
        assert_eq!(e1 + e3, 200);
        assert_eq!(topo.bounds_of(1), Some(bx(0.0, 50.0)));
        assert_eq!(topo.bounds_of(3), Some(bx(50.0, 100.0)));
        // A の C1 と C3 は隣接として張られる
        let a_nb = a.neighbors.lock().await;
        assert!(a_nb.get(&1).into_iter().flatten().any(|n| n.chunk == 3));
        drop(a_nb);

        // 2) 移譲: クールダウン中は再分割されず、軽い C3 を A→B へ
        set_work(&a, 1, 200);
        set_work(&a, 3, 50);
        set_work(&b, 2, 100);
        let samples = samples_of(&[(&a, id_a), (&b, id_b)]).await;
        let act = ctl
            .decide(500, &samples, topo.bounds(), topo.owners())
            .expect("migrate decision");
        assert_eq!(
            act,
            RebalanceAction::Migrate {
                chunk: 3,
                from: id_a,
                to: id_b,
            }
        );
        assert!(topo.apply(&act, &nodes).await.unwrap());
        ctl.applied(&act, 500);
        wait_for(|| async { b.is_active(3).await }, 3000, "b active 3").await;
        assert_eq!(b.bounds_of(3).await, Some(bx(50.0, 100.0)));
        // 移譲後に隣接が張り直される: A の C1 は C3(B) を指す
        {
            let a_nb = a.neighbors.lock().await;
            let nb = &a_nb[&1];
            assert_eq!(nb.len(), 1);
            assert_eq!(nb[0].chunk, 3);
            assert_eq!(nb[0].owner, id_b);
        }
        assert_eq!(a.role_event_stats().await.migrations_completed, 1);

        // 3) 統合: クールダウン経過 + 冷却 → 兄弟を A に寄せて統合
        set_work(&a, 1, 40);
        set_work(&b, 2, 100);
        set_work(&b, 3, 30);
        let samples = samples_of(&[(&a, id_a), (&b, id_b)]).await;
        let act = ctl
            .decide(1_000, &samples, topo.bounds(), topo.owners())
            .expect("merge decision");
        assert_eq!(
            act,
            RebalanceAction::Merge {
                keep: 1,
                absorb: 3,
                target: id_a,
            }
        );
        // apply が「B の C3 を A へ移譲してから統合」まで行う
        assert!(topo.apply(&act, &nodes).await.unwrap());
        ctl.applied(&act, 1_000);
        assert!(a.is_active(1).await);
        assert_eq!(a.chunk_seq(3).await, None);
        assert_eq!(a.bounds_of(1).await, Some(b1));
        assert_eq!(a.clone_world(1).await.unwrap().alive_count(), 200);
        assert_eq!(b.clone_world(2).await.unwrap().alive_count(), 100);
        assert!(!topo.contains(3));
        assert!(ctl.pairs().is_empty());
        // 消えたチャンクの古い隣接は両ノードから掃除される
        assert!(b.neighbors.lock().await.get(&3).is_none());
        assert!(a.neighbors.lock().await.get(&3).is_none());
        assert_eq!(b.role_event_stats().await.migrations_completed, 1);

        // 4) 均衡に戻れば静止（per-entity 同じ、単一チャンクの最熱ノードは移せない）
        set_work(&a, 1, 200);
        set_work(&b, 2, 100);
        let samples = samples_of(&[(&a, id_a), (&b, id_b)]).await;
        assert_eq!(
            ctl.decide(2_000, &samples, topo.bounds(), topo.owners()),
            None
        );

        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn client_viewpoint_is_delivered_by_distance_tier() {
        use crate::delivery::DeliveryTier;
        use krapition_protocol::ViewpointPayload;

        async fn recv_snapshot(
            stream: &mut tokio::net::TcpStream,
        ) -> krapition_protocol::ClientSnapshotPayload {
            tokio::time::timeout(Duration::from_secs(3), async {
                loop {
                    let m = crate::transport::read_message(stream).await.unwrap();
                    if let Message::ClientSnapshot { payload, .. } = m {
                        return payload;
                    }
                }
            })
            .await
            .expect("timed out waiting for ClientSnapshot")
        }

        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let bounds = Bounds {
            min: [0.0, 0.0, 0.0],
            max: [10.0, 10.0, 10.0],
        };
        a.add_active_chunk(1, Chunk::new(world_with_xs(&[1.0, 5.0, 9.0]), [0.0; 3]), 1)
            .await;
        a.set_bounds(1, bounds).await;

        let client = NodeId([0x77; 32]);
        let mut stream = tokio::net::TcpStream::connect(a.addr()).await.unwrap();
        crate::transport::write_message(
            &mut stream,
            client.0,
            0,
            0,
            &Message::Viewpoint {
                source: client.0,
                payload: ViewpointPayload {
                    position: [5.0, 5.0, 5.0],
                },
            },
        )
        .await
        .unwrap();
        wait_for(
            || async {
                a.viewpoints().await.iter().any(|(id, _)| *id == client)
            },
            3000,
            "viewpoint registered",
        )
        .await;

        // near: 毎ラウンド送信
        assert_eq!(a.deliver_client_snapshots(0).await, 1);
        let snap = recv_snapshot(&mut stream).await;
        assert_eq!(snap.chunk, 1);
        assert_eq!(snap.tier, 0);
        assert_eq!(snap.round, 0);
        assert_eq!(snap.entities.len(), 3);
        assert_eq!(a.delivery_stats().sent_for(DeliveryTier::Near), 1);
        assert!(a.delivery_stats().bytes_for(DeliveryTier::Near) > 0);

        // mid: 距離 50m（x=60）→ 3 ラウンドに 1 回（round % 3 == chunk % 3 = 1）
        crate::transport::write_message(
            &mut stream,
            client.0,
            0,
            0,
            &Message::Viewpoint {
                source: client.0,
                payload: ViewpointPayload {
                    position: [60.0, 5.0, 5.0],
                },
            },
        )
        .await
        .unwrap();
        wait_for(
            || async {
                a.viewpoints()
                    .await
                    .iter()
                    .any(|(id, p)| *id == client && *p == [60.0, 5.0, 5.0])
            },
            3000,
            "mid viewpoint",
        )
        .await;
        let mut mid_rounds = Vec::new();
        for r in 1..=4u64 {
            if a.deliver_client_snapshots(r).await == 1 {
                let snap = recv_snapshot(&mut stream).await;
                assert_eq!(snap.chunk, 1);
                assert_eq!(snap.tier, 1);
                mid_rounds.push(snap.round);
            }
        }
        assert_eq!(mid_rounds, vec![1, 4]);
        assert_eq!(a.delivery_stats().sent_for(DeliveryTier::Mid), 2);
        assert_eq!(a.delivery_stats().skipped_for(DeliveryTier::Mid), 2);

        // far: 距離 190m（x=200）→ 10 ラウンドに 1 回（round % 10 == 1）
        crate::transport::write_message(
            &mut stream,
            client.0,
            0,
            0,
            &Message::Viewpoint {
                source: client.0,
                payload: ViewpointPayload {
                    position: [200.0, 5.0, 5.0],
                },
            },
        )
        .await
        .unwrap();
        wait_for(
            || async {
                a.viewpoints()
                    .await
                    .iter()
                    .any(|(id, p)| *id == client && *p == [200.0, 5.0, 5.0])
            },
            3000,
            "far viewpoint",
        )
        .await;
        let mut far_rounds = Vec::new();
        for r in 1..=12u64 {
            if a.deliver_client_snapshots(r).await == 1 {
                let snap = recv_snapshot(&mut stream).await;
                assert_eq!(snap.tier, 2);
                far_rounds.push(snap.round);
            }
        }
        assert_eq!(far_rounds, vec![1, 11]);
        assert_eq!(a.delivery_stats().sent_for(DeliveryTier::Far), 2);
        assert!(a.delivery_stats().skipped_for(DeliveryTier::Far) >= 10);
        assert_eq!(a.delivery_stats().rounds, 1 + 4 + 12);

        // 切断すると視点が掃除される
        drop(stream);
        wait_for(
            || async {
                !a.viewpoints().await.iter().any(|(id, _)| *id == client)
            },
            3000,
            "viewpoint removed",
        )
        .await;
        a.shutdown().await;
    }

    /// Trustless delivery (docs/verifiable-delivery.md): every
    /// `ClientSnapshot` carries a recomputable content commit plus chunk
    /// state/history hashes, and a `CommitRequest` returns the same hashes
    /// from the serving node. Tampering with any entity breaks the commit.
    #[tokio::test]
    async fn client_snapshot_is_verifiable_and_matches_chunk_commit() {
        use crate::verification::verify_client_snapshot;
        use krapition_protocol::{CommitRequestPayload, ViewpointPayload};

        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let bounds = Bounds {
            min: [0.0, 0.0, 0.0],
            max: [10.0, 10.0, 10.0],
        };
        let mut active = Chunk::new(world_with_xs(&[1.0, 5.0, 9.0]), [0.0; 3]);
        active.push_event(Event {
            time: 0.1,
            id: krapition_physics::EventId(42),
            kind: krapition_physics::EventKind::Force {
                entity: krapition_ecs::EntityId(1),
                impulse: [0.5, 0.0, 0.0],
            },
        })
        .unwrap();
        a.add_active_chunk(1, active, 1).await;
        a.set_bounds(1, bounds).await;
        a.step_chunk_until(1, 0.5).await.unwrap();
        assert_eq!(a.chunk_seq(1).await, Some(1));

        let client = NodeId([0x81; 32]);
        let mut stream = tokio::net::TcpStream::connect(a.addr()).await.unwrap();
        crate::transport::write_message(
            &mut stream,
            client.0,
            0,
            0,
            &Message::Viewpoint {
                source: client.0,
                payload: ViewpointPayload { position: [5.0, 5.0, 5.0] },
            },
        )
        .await
        .unwrap();
        wait_for(
            || async { a.viewpoints().await.iter().any(|(id, _)| *id == client) },
            3000,
            "viewpoint registered",
        )
        .await;
        assert_eq!(a.deliver_client_snapshots(0).await, 1);

        let snap = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let m = crate::transport::read_message(&mut stream).await.unwrap();
                if let Message::ClientSnapshot { payload, .. } = m {
                    return payload;
                }
            }
        })
        .await
        .unwrap();
        verify_client_snapshot(&snap).expect("snapshot commit verifies");
        assert_eq!(snap.chunk, 1);
        assert_eq!(snap.epoch, 1);
        assert_eq!(snap.seq, 1);
        let commit = a.chunk_commit(1).await.unwrap();
        assert_eq!(snap.state_hash, commit.state_hash);
        assert_eq!(snap.history_hash, commit.history_hash);
        assert_eq!(snap.seq, commit.seq);
        assert_eq!(snap.time, commit.time);
        assert_eq!(snap.epoch, commit.epoch);

        // Tampering with an entity breaks the commit.
        let mut bad = snap.clone();
        bad.entities[0].position[0] += 0.5;
        assert!(verify_client_snapshot(&bad).is_err());

        // CommitRequest returns the node's current commitment.
        crate::transport::write_message(
            &mut stream,
            client.0,
            0,
            0,
            &Message::CommitRequest {
                source: client.0,
                payload: CommitRequestPayload { chunk: 1 },
            },
        )
        .await
        .unwrap();
        let got = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let m = crate::transport::read_message(&mut stream).await.unwrap();
                if let Message::ChunkCommit { payload, .. } = m {
                    return payload;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(got, commit);
        a.shutdown().await;
    }

    /// No central server: an independent replica (standby) reports the same
    /// state/history commitment as the active owner; a forged report at the
    /// same seq is flagged as divergence (equivocation evidence).
    #[tokio::test]
    async fn independent_replicas_agree_and_divergence_is_detected() {
        use crate::verification::{
            Agreement, NodeCommitment, check_commitments,
        };
        use krapition_protocol::CommitRequestPayload;

        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async {
                a.alive_peers().await.contains(&b.my_id())
                    && b.alive_peers().await.contains(&a.my_id())
            },
            3000,
            "mesh",
        )
        .await;

        let mut active = Chunk::new(world_with_xs(&[1.0, 5.0]), [0.0; 3]);
        active.push_event(Event {
            time: 0.2,
            id: krapition_physics::EventId(1),
            kind: krapition_physics::EventKind::Force {
                entity: krapition_ecs::EntityId(1),
                impulse: [1.0, 0.0, 0.0],
            },
        })
        .unwrap();
        active.step_until(0.5).unwrap();
        a.add_active_chunk(1, active, 1).await;
        b.add_standby_chunk(
            1,
            Chunk::new(world_with_xs(&[1.0, 5.0]), [0.0; 3]),
            1,
            a.my_id(),
        )
        .await;
        a.flush_chunk_to(1, b.my_id()).await.unwrap();
        wait_for(
            || async { b.chunk_seq(1).await == Some(1) },
            3000,
            "standby synced",
        )
        .await;

        let ca = a.chunk_commit(1).await.unwrap();
        let cb = b.chunk_commit(1).await.unwrap();
        assert_eq!(ca.seq, cb.seq);
        assert_eq!(ca.state_hash, cb.state_hash);
        assert_eq!(ca.history_hash, cb.history_hash);

        // Query both independent servers over TCP (any server can answer).
        let client = NodeId([0x82; 32]);
        let mut streams = [
            (a.my_id(), tokio::net::TcpStream::connect(a.addr()).await.unwrap()),
            (b.my_id(), tokio::net::TcpStream::connect(b.addr()).await.unwrap()),
        ];
        let mut reports = Vec::new();
        for (node, stream) in streams.iter_mut() {
            crate::transport::write_message(
                stream,
                client.0,
                0,
                0,
                &Message::CommitRequest {
                    source: client.0,
                    payload: CommitRequestPayload { chunk: 1 },
                },
            )
            .await
            .unwrap();
            let got = tokio::time::timeout(Duration::from_secs(3), async {
                loop {
                    let m = crate::transport::read_message(stream).await.unwrap();
                    if let Message::ChunkCommit { payload, .. } = m {
                        return payload;
                    }
                }
            })
            .await
            .unwrap();
            reports.push(NodeCommitment {
                node: *node,
                commit: got,
            });
        }
        assert!(matches!(
            check_commitments(&reports, 1),
            Agreement::Agreed { seq: 1, .. }
        ));

        // A lying replica claiming a different state at the same seq is
        // caught as divergence (two groups of evidence).
        let mut forged = reports.clone();
        forged[1].commit.state_hash[0] ^= 0xFF;
        match check_commitments(&forged, 1) {
            Agreement::Diverged { seq, groups, .. } => {
                assert_eq!(seq, 1);
                assert_eq!(groups.len(), 2);
            }
            other => panic!("expected Diverged, got {other:?}"),
        }
        a.shutdown().await;
        b.shutdown().await;
    }

    /// Replay proof over the network: base snapshot + applied events replay
    /// deterministically to the advertised tip hashes; tampering is rejected.
    /// Also covers the compaction rollover where the previous periodic
    /// snapshot becomes the proof base.
    #[tokio::test]
    async fn proof_replays_to_tip_across_compaction() {
        use crate::verification::verify_proof;
        use krapition_protocol::ProofRequestPayload;

        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let mut active = Chunk::new(world_with_xs(&[1.0]), [0.0; 3]);
        for i in 1..=2100u64 {
            active
                .push_event(Event {
                    time: i as f64 * 0.001,
                    id: krapition_physics::EventId(i),
                    kind: krapition_physics::EventKind::Nop,
                })
                .unwrap();
        }
        a.add_active_chunk(3, active, 1).await;
        // Slice the stepping so period snapshots fire at seq 1000 and 2000.
        for step in 1..=5u64 {
            a.step_chunk_until(3, step as f64 * 0.5).await.unwrap();
        }
        assert_eq!(a.chunk_seq(3).await, Some(2100));

        let local = a.chunk_proof(3).await.unwrap();
        assert_eq!(local.base.seq, 1000, "previous periodic snapshot is the base");
        assert_eq!(local.events.len(), 1100);
        assert_eq!(local.tip_seq, 2100);
        verify_proof(&local).expect("replay matches tip hashes");
        let mut tampered = local.clone();
        tampered.events[5].time += 0.25;
        assert!(verify_proof(&tampered).is_err());
        let mut wrong_tip = local.clone();
        wrong_tip.tip_state_hash[0] ^= 1;
        assert!(verify_proof(&wrong_tip).is_err());

        // Same proof over the wire via ProofRequest / ProofData.
        let client = NodeId([0x83; 32]);
        let mut stream = tokio::net::TcpStream::connect(a.addr()).await.unwrap();
        crate::transport::write_message(
            &mut stream,
            client.0,
            0,
            0,
            &Message::ProofRequest {
                source: client.0,
                payload: ProofRequestPayload { chunk: 3 },
            },
        )
        .await
        .unwrap();
        let got = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let m = crate::transport::read_message(&mut stream).await.unwrap();
                if let Message::ProofData { payload, .. } = m {
                    return *payload;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(got.tip_seq, 2100);
        verify_proof(&got).expect("wire proof verifies");
        a.shutdown().await;
    }

    #[tokio::test]
    async fn migration_clears_sender_work_accounting() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_mesh(&a, &b).await;

        a.add_active_chunk(1, Chunk::new(genesis(), [0.0; 3]), 1).await;
        a.step_chunk_until(1, 0.5).await.unwrap();
        set_work(&a, 1, 12_345);
        assert!(a.migrate_chunk_to(1, b.my_id()).await.unwrap());
        assert!(
            a.work.lock().unwrap().get(&1).is_none(),
            "移譲元に古い負荷会計が残らない"
        );
        wait_for(|| async { b.is_active(1).await }, 3000, "b active 1").await;

        // 再び A へ戻しても、以前の 12_345ns は次のサンプルに混ざらない
        assert!(b.migrate_chunk_to(1, a.my_id()).await.unwrap());
        wait_for(|| async { a.is_active(1).await }, 3000, "a active 1").await;
        let loads = a.take_chunk_loads().await;
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].1, 0, "再所有時に以前の作業時間が混ざらない");

        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn voluntary_migration_moves_chunk() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "a sees b",
        )
        .await;
        // Both directions: the dialer registers the acceptor only after
        // the first heartbeat arrives.
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        for (i, t) in [0.2, 0.5, 0.9].iter().enumerate() {
            active.push_event(force(i as u64 + 1, *t)).unwrap();
        }
        active.step_until(1.0).unwrap();
        a.add_active_chunk(7, active, 1).await;

        let before = a.clone_world(7).await.unwrap();
        assert!(a.migrate_chunk_to(7, b.my_id()).await.unwrap());
        // Sender dropped the role; receiver is the writer at epoch 2.
        assert_eq!(a.chunk_seq(7).await, None);
        wait_for(|| async { b.is_active(7).await }, 3000, "b active").await;
        assert_eq!(b.role_epoch(7).await, Some(2));
        let after = b.clone_world(7).await.unwrap();
        assert_eq!(before.col_pos(), after.col_pos());
        assert_eq!(before.col_vel(), after.col_vel());
        // Audit: sender completed one migration, receiver accepted one claim.
        let ea = a.role_event_stats().await;
        let eb = b.role_event_stats().await;
        assert_eq!(ea.migrations_completed, 1);
        assert_eq!(eb.claims_accepted, 1);
        assert_eq!(eb.claims_rejected, 0);
        // A stale claim (epoch 1 < current 2) is rejected and counted.
        b.handle_claim(
            a.my_id(),
            1,
            OwnershipClaimPayload {
                chunk: 7,
                epoch: 1,
                from_seq: 0,
                signed: a.sign_statement(Statement::Ownership {
                    chunk: 7,
                    epoch: 1,
                    from_seq: 0,
                }),
            },
        )
        .await;
        let eb = b.role_event_stats().await;
        assert_eq!(eb.claims_accepted, 1);
        assert_eq!(eb.claims_rejected, 1);
        a.shutdown().await;
        b.shutdown().await;
    }

    fn tls_pair() -> (crate::tls::TlsConfig, crate::tls::TlsConfig) {
        let (ca_cert, ca_key) = crate::tls::generate_cluster_ca().unwrap();
        let ca_der = crate::tls::ca_der(&ca_cert);
        let (c1, k1) = crate::tls::issue_node_cert(&ca_cert, &ca_key).unwrap();
        let (c2, k2) = crate::tls::issue_node_cert(&ca_cert, &ca_key).unwrap();
        (
            crate::tls::TlsConfig {
                ca_der: ca_der.clone(),
                cert_der: c1,
                key_der: k1,
                crls: vec![],
            },
            crate::tls::TlsConfig {
                ca_der,
                cert_der: c2,
                key_der: k2,
                crls: vec![],
            },
        )
    }

    #[tokio::test]
    async fn tls_mesh_forms() {
        let (ta, tb) = tls_pair();
        let a = Node::start_tls("127.0.0.1:0", vec![], HB, DEAD, ta)
            .await
            .unwrap();
        let b = Node::start_tls("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD, tb)
            .await
            .unwrap();
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "tls a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "tls b sees a",
        )
        .await;
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn tls_log_replication_matches_state() {
        let (ta, tb) = tls_pair();
        let a = Node::start_tls("127.0.0.1:0", vec![], HB, DEAD, ta)
            .await
            .unwrap();
        let b = Node::start_tls("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD, tb)
            .await
            .unwrap();
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "tls a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "tls b sees a",
        )
        .await;

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        for (i, t) in [0.2, 0.5, 0.9].iter().enumerate() {
            active.push_event(force(i as u64 + 1, *t)).unwrap();
        }
        active.step_until(1.0).unwrap();
        a.add_active_chunk(7, active, 1).await;
        b.add_standby_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;

        a.flush_chunk_to(7, b.my_id()).await.unwrap();
        wait_for(|| async { b.chunk_seq(7).await == Some(3) }, 3000, "tls b caught up").await;
        let wa = a.clone_world(7).await.unwrap();
        let wb = b.clone_world(7).await.unwrap();
        assert_eq!(wa.col_pos(), wb.col_pos());
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn tls_wrong_ca_cannot_mesh() {
        let (ta, _) = tls_pair();
        // Rogue node mints its own CA.
        let (evil_ca, evil_key) = crate::tls::generate_cluster_ca().unwrap();
        let (ec, ek) = crate::tls::issue_node_cert(&evil_ca, &evil_key).unwrap();
        let evil = crate::tls::TlsConfig {
            ca_der: crate::tls::ca_der(&evil_ca),
            cert_der: ec,
            key_der: ek,
            crls: vec![],
        };
        let a = Node::start_tls("127.0.0.1:0", vec![], HB, DEAD, ta)
            .await
            .unwrap();
        let r = Node::start_tls(
            "127.0.0.1:0",
            vec![a.addr().to_string()],
            HB,
            DEAD,
            evil,
        )
        .await
        .unwrap();
        // Handshakes must fail: no peer visibility either way.
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(!a.alive_peers().await.contains(&r.my_id()));
        assert!(!r.alive_peers().await.contains(&a.my_id()));
        // Both sides observed the failure (audit hook, security-v0.2 §3):
        // the rogue's dial failed and the honest accept rejected it.
        wait_for(
            || async { a.tls_failure_stats().await.accept > 0 },
            3000,
            "honest accept failures",
        )
        .await;
        wait_for(
            || async { r.tls_failure_stats().await.dial > 0 },
            3000,
            "rogue dial failures",
        )
        .await;
        a.shutdown().await;
        r.shutdown().await;
    }

    #[tokio::test]
    async fn healthy_tls_and_plaintext_record_no_failures() {
        // TLS mesh with a shared CA: handshakes succeed, counters stay zero.
        let (ta, tb) = tls_pair();
        let a = Node::start_tls("127.0.0.1:0", vec![], HB, DEAD, ta)
            .await
            .unwrap();
        let b = Node::start_tls("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD, tb)
            .await
            .unwrap();
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "tls a sees b",
        )
        .await;
        let fa = a.tls_failure_stats().await;
        let fb = b.tls_failure_stats().await;
        assert_eq!((fa.accept, fa.dial), (0, 0));
        assert_eq!((fb.accept, fb.dial), (0, 0));
        // Plaintext nodes never touch the TLS counters either.
        let p = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let fp = p.tls_failure_stats().await;
        assert_eq!((fp.accept, fp.dial), (0, 0));
        a.shutdown().await;
        b.shutdown().await;
        p.shutdown().await;
    }

    #[test]
    fn default_timing_is_five_heartbeats() {
        assert_eq!(DEFAULT_DEAD_TIMEOUT, DEFAULT_HB_INTERVAL * 5);
    }

    #[test]
    fn wide_area_timing_is_tens_of_heartbeats() {
        // 10x the interval: absorbs 200-500ms WAN spikes (wide-area.md).
        assert_eq!(WIDE_AREA_DEAD_TIMEOUT, WIDE_AREA_HB_INTERVAL * 10);
        // Spacing must exceed a 100ms-RTT round trip by a clear margin.
        assert!(WIDE_AREA_HB_INTERVAL > Duration::from_millis(100));
        // Wide-area detection stays conservative vs. the LAN default.
        assert!(WIDE_AREA_DEAD_TIMEOUT > DEFAULT_DEAD_TIMEOUT);
    }

    #[tokio::test]
    async fn wide_area_mesh_forms() {
        let a = Node::start_wide_area("127.0.0.1:0", vec![]).await;
        let b = Node::start_wide_area("127.0.0.1:0", vec![a.addr().to_string()]).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "wide-area a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            8000,
            "wide-area b sees a",
        )
        .await;
        a.shutdown().await;
        b.shutdown().await;
    }

    /// `chaos.rs`: both directions freeze for `period`. Wide-area nodes
    /// (HB 500ms / dead 5s) must ride out a spike shorter than the dead
    /// timeout instead of failing over — the whole point of the wide-area
    /// timing (wide-area.md §2).
    #[tokio::test]
    async fn wide_area_link_stall_does_not_failover() {
        let a = Node::start_wide_area("127.0.0.1:0", vec![]).await;
        let b = Node::start_wide_area("127.0.0.1:0", vec![a.addr().to_string()]).await;
        // WAN-ish one-way delay: RTT 100ms, still well under the 500ms HB gap.
        a.set_link_delay(Duration::from_millis(50));
        b.set_link_delay(Duration::from_millis(50));
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "wide-area a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            8000,
            "wide-area b sees a",
        )
        .await;

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        active.push_event(force(1, 0.3)).unwrap();
        active.step_until(0.5).unwrap();
        a.add_active_chunk(7, active, 1).await;
        b.add_standby_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;

        // 1.5s outage: 3x the LAN dead timeout, far under the wide-area 5s.
        a.stall_link(Duration::from_millis(1500));
        b.stall_link(Duration::from_millis(1500));
        tokio::time::sleep(Duration::from_millis(2000)).await;

        // No false failover: the standby still waits for the owner.
        assert!(!b.is_active(7).await, "standby must not promote on a short stall");
        assert_eq!(b.role_epoch(7).await, Some(1));
        assert_eq!(b.role_event_stats().await.failover_promotions, 0);

        // The link recovers on its own and the mesh heals.
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "recovered a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            8000,
            "recovered b sees a",
        )
        .await;
        assert_eq!(b.role_event_stats().await.failover_promotions, 0);
        a.shutdown().await;
        b.shutdown().await;
    }

    fn site_cfg(site: &str, local_hb: Duration, local_dead: Duration, remote_hb: Duration, remote_dead: Duration) -> SiteConfig {
        SiteConfig {
            site: site.to_string(),
            local_hb,
            local_dead,
            remote_hb,
            remote_dead,
            remote_ghost_every: 1,
        }
    }

    /// Site grouping (wide-area.md §4-2): peers advertising the same site
    /// get the dense local dead timeout, others the sparse remote one.
    /// Site labels propagate by gossip, so B (tokyo) learns C (osaka)'s
    /// label from A even before a direct heartbeat arrives.
    #[tokio::test]
    async fn site_grouping_splits_local_and_remote_timeouts() {
        let local_hb = Duration::from_millis(20);
        let remote_hb = Duration::from_millis(100);
        let a = Node::start_sited(
            "127.0.0.1:0",
            vec![],
            site_cfg("tokyo", local_hb, Duration::from_millis(200), remote_hb, Duration::from_millis(1000)),
        )
        .await;
        let b = Node::start_sited(
            "127.0.0.1:0",
            vec![a.addr().to_string()],
            site_cfg("tokyo", local_hb, Duration::from_millis(200), remote_hb, Duration::from_millis(1000)),
        )
        .await;
        let c = Node::start_sited(
            "127.0.0.1:0",
            vec![a.addr().to_string()],
            site_cfg("osaka", local_hb, Duration::from_millis(200), remote_hb, Duration::from_millis(1000)),
        )
        .await;

        wait_for(
            || async { a.alive_peers().await.len() >= 2 },
            8000,
            "a sees both",
        )
        .await;
        wait_for(
            || async { a.site_of(c.my_id()).await.as_deref() == Some("osaka") },
            8000,
            "a knows c's site",
        )
        .await;

        // Same site -> dense local timeout; other site -> sparse remote one.
        assert!(a.is_local_site(b.my_id()).await);
        assert!(!a.is_local_site(c.my_id()).await);
        assert_eq!(a.dead_timeout_for(b.my_id()).await, Duration::from_millis(200));
        assert_eq!(a.dead_timeout_for(c.my_id()).await, Duration::from_millis(1000));

        // Site labels travel by gossip: B learns C's label (and vice versa).
        wait_for(
            || async { b.site_of(c.my_id()).await.as_deref() == Some("osaka") },
            8000,
            "b learns c's site by gossip",
        )
        .await;
        assert!(!b.is_local_site(c.my_id()).await);
        assert_eq!(b.dead_timeout_for(c.my_id()).await, Duration::from_millis(1000));
        // C learns A's label the same way (a's heartbeat reaches c at the
        // remote cadence, so wait for it instead of asserting immediately).
        wait_for(
            || async { c.site_of(a.my_id()).await.as_deref() == Some("tokyo") },
            8000,
            "c learns a's site",
        )
        .await;

        a.shutdown().await;
        b.shutdown().await;
        c.shutdown().await;
    }

    /// Cross-site heartbeats are sent at the sparse remote cadence, so a
    /// remote peer receives markedly fewer heartbeats than a same-site one
    /// (wide-area.md §4-2: dense inside a site, sparse across sites).
    #[tokio::test]
    async fn cross_site_heartbeats_are_sparser_than_local() {
        use krapition_protocol::MsgType;
        let hb_idx = MsgType::Heartbeat.index();
        let local_hb = Duration::from_millis(20);
        let remote_hb = Duration::from_millis(200);
        let a = Node::start_sited(
            "127.0.0.1:0",
            vec![],
            site_cfg("tokyo", local_hb, Duration::from_millis(300), remote_hb, Duration::from_millis(2000)),
        )
        .await;
        let b = Node::start_sited(
            "127.0.0.1:0",
            vec![a.addr().to_string()],
            site_cfg("tokyo", local_hb, Duration::from_millis(300), remote_hb, Duration::from_millis(2000)),
        )
        .await;
        let c = Node::start_sited(
            "127.0.0.1:0",
            vec![a.addr().to_string()],
            site_cfg("osaka", local_hb, Duration::from_millis(300), remote_hb, Duration::from_millis(2000)),
        )
        .await;
        wait_for(
            || async { a.alive_peers().await.len() >= 2 },
            8000,
            "a sees both",
        )
        .await;
        // c must be recognized as cross-site before measuring.
        wait_for(
            || async { a.site_of(c.my_id()).await.as_deref() == Some("osaka") },
            8000,
            "a knows c's site",
        )
        .await;

        let b0 = b.message_stats().await.1[hb_idx];
        let c0 = c.message_stats().await.1[hb_idx];
        tokio::time::sleep(Duration::from_millis(800)).await;
        let b_delta = b.message_stats().await.1[hb_idx] - b0;
        let c_delta = c.message_stats().await.1[hb_idx] - c0;
        // Local peer: ~40 in 800ms. Remote peer: ~4.
        assert!(
            b_delta > c_delta * 2,
            "local hb {b_delta} should clearly exceed remote hb {c_delta}"
        );
        assert!(c_delta >= 1, "remote peer must still hear from a");

        a.shutdown().await;
        b.shutdown().await;
        c.shutdown().await;
    }

    /// Standby placement must separate failure domains (wide-area.md §4-4):
    /// with site grouping on, a chunk active in tokyo may only put its
    /// standby on an osaka node. Without grouping every alive peer
    /// qualifies (old behaviour).
    #[tokio::test]
    async fn standby_candidates_respect_failure_domains() {
        let cfg = |site: &str| {
            site_cfg(
                site,
                Duration::from_millis(20),
                Duration::from_millis(200),
                Duration::from_millis(50),
                Duration::from_millis(500),
            )
        };
        let a = Node::start_sited("127.0.0.1:0", vec![], cfg("tokyo")).await;
        let b = Node::start_sited("127.0.0.1:0", vec![a.addr().to_string()], cfg("tokyo")).await;
        let c = Node::start_sited("127.0.0.1:0", vec![a.addr().to_string()], cfg("osaka")).await;
        wait_for(
            || async { a.alive_peers().await.len() >= 2 && c.alive_peers().await.len() >= 2 },
            8000,
            "mesh",
        )
        .await;
        wait_for(
            || async {
                a.site_of(c.my_id()).await.as_deref() == Some("osaka")
                    && c.site_of(a.my_id()).await.as_deref() == Some("tokyo")
                    && c.site_of(b.my_id()).await.as_deref() == Some("tokyo")
            },
            8000,
            "sites known",
        )
        .await;

        // tokyo owner: the same-site peer b is NOT a valid standby host.
        assert_eq!(
            a.standby_candidates(a.my_id()).await,
            vec![c.my_id()],
            "only the other-site peer may host the standby"
        );
        assert_eq!(a.choose_standby_host(a.my_id()).await, Some(c.my_id()));

        // osaka owner: both tokyo peers qualify, sorted by id.
        let mut want = vec![a.my_id(), b.my_id()];
        want.sort();
        assert_eq!(c.standby_candidates(c.my_id()).await, want);

        // Ungrouped cluster: any other alive peer qualifies.
        let d = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let e = Node::start("127.0.0.1:0", vec![d.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async {
                d.alive_peers().await.contains(&e.my_id())
                    && e.alive_peers().await.contains(&d.my_id())
            },
            3000,
            "plain mesh",
        )
        .await;
        assert_eq!(d.standby_candidates(d.my_id()).await, vec![e.my_id()]);

        a.shutdown().await;
        b.shutdown().await;
        c.shutdown().await;
        d.shutdown().await;
        e.shutdown().await;
    }

    /// Whole-site outage (wide-area.md §4-4): when the tokyo site (both
    /// nodes) goes down, the osaka standby promotes and the osaka site's
    /// own chunk keeps running untouched.
    #[tokio::test]
    async fn site_outage_fails_over_to_surviving_site() {
        let cfg = |site: &str| {
            site_cfg(
                site,
                Duration::from_millis(20),
                Duration::from_millis(200),
                Duration::from_millis(50),
                Duration::from_millis(500),
            )
        };
        let t1 = Node::start_sited("127.0.0.1:0", vec![], cfg("tokyo")).await;
        let t2 = Node::start_sited("127.0.0.1:0", vec![t1.addr().to_string()], cfg("tokyo")).await;
        let o1 = Node::start_sited("127.0.0.1:0", vec![t1.addr().to_string()], cfg("osaka")).await;
        let o2 = Node::start_sited("127.0.0.1:0", vec![o1.addr().to_string()], cfg("osaka")).await;
        wait_for(
            || async {
                o1.alive_peers().await.len() >= 3 && o2.alive_peers().await.len() >= 3
            },
            8000,
            "mesh",
        )
        .await;
        wait_for(
            || async {
                o1.site_of(t1.my_id()).await.as_deref() == Some("tokyo")
                    && t1.site_of(o1.my_id()).await.as_deref() == Some("osaka")
                    && t1.site_of(o2.my_id()).await.as_deref() == Some("osaka")
            },
            8000,
            "sites known",
        )
        .await;

        wait_for(
            || async {
                let alive = t1.alive_peers().await;
                alive.contains(&o1.my_id()) && alive.contains(&o2.my_id())
            },
            8000,
            "t1 sees both osaka peers alive",
        )
        .await;

        // Chunk 1: active on t1 (tokyo), standby on o1 (osaka). Both osaka
        // peers are valid hosts (failure-domain rule), never same-site t2.
        let candidates = t1.standby_candidates(t1.my_id()).await;
        assert!(candidates.contains(&o1.my_id()) && candidates.contains(&o2.my_id()));
        assert!(!candidates.contains(&t2.my_id()));
        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        active.push_event(force(1, 0.3)).unwrap();
        active.step_until(0.5).unwrap();
        t1.add_active_chunk(1, active, 1).await;
        o1.add_standby_chunk(1, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, t1.my_id())
            .await;
        t1.flush_chunk_to(1, o1.my_id()).await.unwrap();
        wait_for(
            || async { o1.chunk_seq(1).await == Some(1) },
            3000,
            "synced",
        )
        .await;

        // Chunk 2: owned by the surviving site (osaka), no standby needed.
        o2.add_active_chunk(2, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1).await;

        // Whole tokyo site goes down.
        t1.shutdown().await;
        t2.shutdown().await;

        // The osaka standby promotes after the cross-site dead timeout.
        wait_for(|| async { o1.is_active(1).await }, 8000, "osaka standby promotes").await;
        assert_eq!(o1.role_epoch(1).await, Some(2));
        assert_eq!(o1.role_event_stats().await.failover_promotions, 1);

        // The osaka site's own chunk is unaffected: still active at epoch
        // 1 and still simulating.
        assert!(o2.is_active(2).await);
        assert_eq!(o2.role_epoch(2).await, Some(1));
        o2.step_chunk_until(2, 0.5).await.unwrap();
        assert_eq!(o2.role_event_stats().await.failover_promotions, 0);

        // Tokyo peers are gone from the survivor's view.
        wait_for(
            || async { o1.alive_peers().await.len() == 1 },
            8000,
            "tokyo pruned",
        )
        .await;
        assert!(o1.alive_peers().await.contains(&o2.my_id()));

        o1.shutdown().await;
        o2.shutdown().await;
    }

    /// RTT probes (wide-area.md §4-1): a one-way delay of 100ms must show
    /// up as a ~200ms round trip, and the effective dead timeout must be
    /// raised to `RTT_DEAD_MULT` (4x) instead of staying at the configured
    /// value — otherwise a delay spike outruns it and fails over.
    #[tokio::test]
    async fn rtt_probe_raises_dead_timeout() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        a.set_link_delay(Duration::from_millis(100));
        b.set_link_delay(Duration::from_millis(100));
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "a sees b",
        )
        .await;

        // Probe cadence is 10 heartbeat intervals (200ms here), so the
        // first sample lands within a couple of rounds.
        wait_for(
            || async { a.rtt_of(b.my_id()).await.is_some() },
            8000,
            "rtt measured",
        )
        .await;
        let rtt = a.rtt_of(b.my_id()).await.unwrap();
        // 100ms each way, with scheduling slack but well under 2x.
        assert!(
            rtt >= Duration::from_millis(180) && rtt < Duration::from_millis(400),
            "rtt {rtt:?} not ~200ms"
        );
        // Configured DEAD is 200ms; the floor is 4x the measured RTT, so
        // it lands just above 800ms for a 200ms link (EWMA of the actual
        // sample, not a constant).
        let effective = a.dead_timeout_for(b.my_id()).await;
        assert!(
            effective >= Duration::from_millis(800) && effective < Duration::from_millis(900),
            "effective {effective:?} not 4x ~200ms"
        );
        assert!(effective > DEAD);
        a.shutdown().await;
        b.shutdown().await;
    }

    /// Heartbeat interval adapts to measured RTT (wide-area.md §4-1): with
    /// the short test cadence (20ms) on a ~200ms-RTT link, heartbeats slow
    /// to RTT/2 instead of hammering the link every 20ms, while the peer
    /// stays alive thanks to the 4xRTT dead timeout floor.
    #[tokio::test]
    async fn hb_interval_slows_on_high_rtt_links() {
        use krapition_protocol::MsgType;
        let hb_idx = MsgType::Heartbeat.index();
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        a.set_link_delay(Duration::from_millis(100));
        b.set_link_delay(Duration::from_millis(100));
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "a sees b",
        )
        .await;
        wait_for(
            || async { a.rtt_of(b.my_id()).await.is_some() },
            8000,
            "rtt measured",
        )
        .await;
        let rtt = a.rtt_of(b.my_id()).await.unwrap();
        let interval = a.hb_interval_for(b.my_id()).await;
        assert_eq!(
            interval,
            rtt / 2,
            "effective interval {interval:?} not RTT/2 of {rtt:?}"
        );
        assert!(
            interval > HB * 2,
            "interval {interval:?} should be well above the 20ms base"
        );

        // Wire check: unadapted heartbeats (20ms) would be ~50 in 1s;
        // adapted (~100-130ms) is ~8-10.
        let before = b.message_stats().await.1[hb_idx];
        tokio::time::sleep(Duration::from_millis(1000)).await;
        let delta = b.message_stats().await.1[hb_idx] - before;
        assert!(delta <= 25, "heartbeats were not slowed: {delta} in 1s");
        assert!(delta >= 1, "the peer must still hear heartbeats");
        assert!(
            a.alive_peers().await.contains(&b.my_id()),
            "slowed cadence must stay inside the RTT-extended dead timeout"
        );
        assert!(b.alive_peers().await.contains(&a.my_id()));
        a.shutdown().await;
        b.shutdown().await;
    }

    /// The RTT floor is what keeps a slow link from failing over: with
    /// RTT ~200ms and a 200ms configured timeout, a 500ms outage fits
    /// inside `4 x RTT` and must not promote the standby — while the same
    /// outage with no floor (LAN defaults, no delay) does promote.
    #[tokio::test]
    async fn rtt_floor_tolerates_outage_within_four_round_trips() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        a.set_link_delay(Duration::from_millis(100));
        b.set_link_delay(Duration::from_millis(100));
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "a sees b",
        )
        .await;
        wait_for(
            || async { b.rtt_of(a.my_id()).await.is_some() },
            8000,
            "rtt measured",
        )
        .await;
        assert!(b.dead_timeout_for(a.my_id()).await > DEAD);

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        active.push_event(force(1, 0.3)).unwrap();
        active.step_until(0.5).unwrap();
        a.add_active_chunk(7, active, 1).await;
        b.add_standby_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;

        // 500ms outage: past the configured 200ms, inside the 800ms floor.
        a.stall_link(Duration::from_millis(500));
        b.stall_link(Duration::from_millis(500));
        tokio::time::sleep(Duration::from_millis(1200)).await;
        assert!(
            !b.is_active(7).await,
            "standby promoted inside the RTT floor"
        );
        assert_eq!(b.role_event_stats().await.failover_promotions, 0);

        // The link recovers and the mesh heals.
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "recovered a sees b",
        )
        .await;
        a.shutdown().await;
        b.shutdown().await;
    }

    /// Same spike under the LAN defaults (HB 100ms / dead 500ms): the
    /// standby *does* promote while the owner is merely partitioned. This
    /// is the false failover the wide-area timing exists to avoid, pinned
    /// so the LAN defaults are never reused on a WAN link unnoticed.
    #[tokio::test]
    async fn lan_defaults_failover_during_same_stall() {
        let a = Node::start("127.0.0.1:0", vec![], DEFAULT_HB_INTERVAL, DEFAULT_DEAD_TIMEOUT)
            .await;
        let b = Node::start(
            "127.0.0.1:0",
            vec![a.addr().to_string()],
            DEFAULT_HB_INTERVAL,
            DEFAULT_DEAD_TIMEOUT,
        )
        .await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "lan a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            8000,
            "lan b sees a",
        )
        .await;

        a.add_active_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1).await;
        b.add_standby_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;

        a.stall_link(Duration::from_millis(1500));
        b.stall_link(Duration::from_millis(1500));
        wait_for(
            || async { b.is_active(7).await },
            5000,
            "lan standby promotes during the stall",
        )
        .await;
        assert!(b.role_event_stats().await.failover_promotions >= 1);
        a.shutdown().await;
        b.shutdown().await;
    }

    /// Two-node mesh with chunk 1 active on `a` (for resolve tests).
    async fn pair_for_resolve() -> (std::sync::Arc<Node>, std::sync::Arc<Node>) {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;
        a.add_active_chunk(1, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1)
            .await;
        (a, b)
    }

    #[tokio::test]
    async fn audit_log_records_role_events() {
        use krapition_protocol::OwnershipClaimPayload;
        let p = std::env::temp_dir().join(format!(
            "krapition-node-audit-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&p);
        let (a, b) = pair_for_resolve().await; // a owns chunk 1 at epoch 1
        a.set_audit_log(&p).await.unwrap();
        // A stale claim (epoch 0 < current 1) is rejected and audited.
        a.handle_claim(
            b.my_id(),
            0,
            OwnershipClaimPayload {
                chunk: 1,
                epoch: 0,
                from_seq: 0,
                signed: b.sign_statement(Statement::Ownership {
                    chunk: 1,
                    epoch: 0,
                    from_seq: 0,
                }),
            },
        )
        .await;
        // The rejection is synchronous inside handle_claim, but the file
        // write happens under the audit lock; poll for the line anyway.
        let text = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    if t.contains("claim_rejected") {
                        break t;
                    }
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("audit line lands");
        assert!(text.contains("claim_rejected"));
        // The chain over the recorded events must verify.
        let last = crate::audit::AuditLog::verify_chain(&p).expect("chain intact");
        assert!(!last.is_empty());
        a.shutdown().await;
        b.shutdown().await;
        let _ = std::fs::remove_file(&p);
    }

    #[tokio::test]
    async fn gossip_spreads_ownership_for_resolve() {
        use crate::uri::ResolveOutcome;
        let (a, b) = pair_for_resolve().await; // a owns chunk 1 (active)
        // B holds no role and no neighbor for chunk 1: only heartbeats can
        // teach it. Liveness and ownership adoption happen in the same
        // handler but not atomically, so poll until the gossip lands.
        wait_for(
            || async { matches!(b.resolve_chunk(1).await, ResolveOutcome::Found { .. }) },
            3000,
            "ownership gossip lands",
        )
        .await;
        match b.resolve_chunk(1).await {
            ResolveOutcome::Found { addr, epoch } => {
                assert_eq!(addr, a.addr());
                assert_eq!(epoch, 1);
            }
            other => panic!("expected Found via ownership gossip, got {other:?}"),
        }
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn ownership_gossip_keeps_highest_epoch_and_own_roles() {
        let n = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        // I own chunk 5 myself: gossip must not overwrite my view.
        n.add_active_chunk(5, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 9)
            .await;
        let peer = NodeId([9u8; 32]);
        let mk = |chunk: u64, epoch: u64| OwnedHint {
            chunk,
            epoch,
            owner: peer.0,
        };
        n.note_ownership(&[mk(5, 1), mk(7, 3)]).await;
        {
            let map = n.ownership.lock().await;
            assert!(!map.contains_key(&5), "own role must win over gossip");
            assert_eq!(map.get(&7).map(|(o, e)| (*o, *e)), Some((peer, 3)));
        }
        // Stale version (epoch 1 < 3) is ignored; newer (7) is adopted.
        n.note_ownership(&[mk(7, 1)]).await;
        assert_eq!(n.ownership.lock().await.get(&7).map(|(_, e)| *e), Some(3));
        n.note_ownership(&[mk(7, 7)]).await;
        assert_eq!(n.ownership.lock().await.get(&7).map(|(_, e)| *e), Some(7));
        n.shutdown().await;
    }

    #[tokio::test]
    async fn resolve_chunk_reports_found_hints_unknown() {
        use crate::uri::ResolveOutcome;
        let (a, b) = pair_for_resolve().await; // a owns chunk 1 (active), b chunk 2
        // Owner knows itself: Found with its own addr and epoch.
        match a.resolve_chunk(1).await {
            ResolveOutcome::Found { addr, epoch } => {
                assert_eq!(addr, a.addr());
                assert_eq!(epoch, 1);
            }
            other => panic!("expected Found for own active chunk, got {other:?}"),
        }
        // A Standby holds the authoritative owner id: Found with that addr.
        b.add_standby_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;
        match b.resolve_chunk(7).await {
            ResolveOutcome::Found { addr, epoch } => {
                assert_eq!(addr, a.addr());
                assert_eq!(epoch, 1);
            }
            other => panic!("expected Found via standby, got {other:?}"),
        }
        // A chunk I only know as a neighbor: Hints with the owner's addr.
        a.add_neighbor(
            99,
            crate::boundary::Neighbor {
                chunk: 99,
                owner: b.my_id(),
                bounds: krapition_region::Bounds {
                    min: [0.0, 0.0, 0.0],
                    max: [1.0, 1.0, 1.0],
                },
            },
        )
        .await;
        match a.resolve_chunk(99).await {
            ResolveOutcome::Hints { nodes } => {
                assert_eq!(nodes.len(), 1);
                assert_eq!(nodes[0].addr.as_deref(), Some(b.addr()));
                assert_eq!(nodes[0].chunk, Some(99));
            }
            other => panic!("expected Hints, got {other:?}"),
        }
        // No role, no neighbor: fail-stop, never guess.
        assert!(matches!(
            a.resolve_chunk(12345).await,
            ResolveOutcome::Unknown
        ));
        a.shutdown().await;
        b.shutdown().await;
    }

    #[test]
    fn operation_timeouts_dwarf_failure_detection() {
        // Transient stalls take the local-fallback path, never hang a task:
        // every wait is an order of magnitude above dead-timeout failover.
        for t in [
            FIRST_MESSAGE_TIMEOUT,
            CLAIM_ACK_TIMEOUT,
            HANDOFF_ACK_TIMEOUT,
        ] {
            assert!(t >= DEFAULT_DEAD_TIMEOUT * 10, "{t:?}");
        }
        // Redial cooling stays well above one heartbeat round.
        assert!(DIAL_COOLDOWN > DEFAULT_HB_INTERVAL * 5);
    }

    #[tokio::test]
    async fn start_default_forms_mesh() {
        let a = Node::start_default("127.0.0.1:0", vec![]).await;
        let b = Node::start_default("127.0.0.1:0", vec![a.addr().to_string()]).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            8000,
            "default a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            8000,
            "default b sees a",
        )
        .await;
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test]
    async fn snapshot_policy_compacts_log_and_caches() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        for i in 1..=2500u64 {
            active.push_event(force(i, i as f64 * 0.001)).unwrap();
        }
        a.add_active_chunk(7, active, 1).await;
        // Apply through the stepping path in slices (500 events each).
        for step in 1..=5u64 {
            a.step_chunk_until(7, step as f64 * 0.5).await.unwrap();
        }
        assert_eq!(a.chunk_seq(7).await, Some(2500));
        // Refresh fired at seq 1000 and 2000; the log holds only the tail.
        let (len, base) = {
            let roles = a.roles.lock().await;
            match roles.get(&7) {
                Some(Role::Active { chunk, .. }) => (chunk.log().len(), chunk.log_base()),
                _ => panic!("chunk 7 must be active"),
            }
        };
        assert!(len <= COMPACT_KEEP_N + SNAPSHOT_EVERY_N as usize, "log len {len}");
        assert!(base > 0, "compaction must have run");
        let cached = a.snap_cache.lock().await.get(&7).map(|s| s.seq);
        assert_eq!(cached, Some(2000));
        a.shutdown().await;
    }

    #[tokio::test]
    async fn flush_after_compaction_resyncs_from_snapshot() {
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "a sees b",
        )
        .await;
        wait_for(
            || async { b.alive_peers().await.contains(&a.my_id()) },
            3000,
            "b sees a",
        )
        .await;

        let mut active = Chunk::new(genesis(), [0.0, -9.81, 0.0]);
        for i in 1..=2600u64 {
            active.push_event(force(i, i as f64 * 0.001)).unwrap();
        }
        a.add_active_chunk(7, active, 1).await;
        b.add_standby_chunk(7, Chunk::new(genesis(), [0.0, -9.81, 0.0]), 1, a.my_id())
            .await;
        // Park the sent pointer early, then drive the active log past the
        // compaction point without flushing.
        a.step_chunk_until(7, 0.5).await.unwrap();
        a.flush_chunk_to(7, b.my_id()).await.unwrap();
        wait_for(|| async { b.chunk_seq(7).await == Some(500) }, 3000, "caught up").await;
        a.step_chunk_until(7, 2.6).await.unwrap();
        assert_eq!(a.chunk_seq(7).await, Some(2600));
        // The parked pointer (500) now points into compacted history, so
        // this flush must take the snapshot path and land the standby.
        let tip = a.flush_chunk_to(7, b.my_id()).await.unwrap();
        assert_eq!(tip, 2600);
        wait_for(
            || async { b.chunk_seq(7).await == Some(2600) },
            3000,
            "snapshot resync",
        )
        .await;
        let wa = a.clone_world(7).await.unwrap();
        let wb = b.clone_world(7).await.unwrap();
        assert_eq!(wa.col_pos(), wb.col_pos());
        assert_eq!(wa.col_vel(), wb.col_vel());
        a.shutdown().await;
        b.shutdown().await;
    }

    fn static_world_at(x: f64) -> krapition_physics::krapition_ecs::World {
        let mut w = krapition_physics::krapition_ecs::World::new();
        w.spawn(
            EntityId(1),
            Transform {
                position: [x, 50.0, 50.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [0.0; 3],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 1.0,
            },
            0.5,
        )
        .unwrap();
        w
    }

    fn pair_bounds() -> (krapition_region::Bounds, krapition_region::Bounds) {
        (
            krapition_region::Bounds {
                min: [0.0, 0.0, 0.0],
                max: [100.0, 100.0, 100.0],
            },
            krapition_region::Bounds {
                min: [100.0, 0.0, 0.0],
                max: [200.0, 100.0, 100.0],
            },
        )
    }

    #[tokio::test]
    async fn restarted_neighbor_gets_ghosts_again() {
        use crate::boundary::Neighbor;
        let (b1, b2) = pair_bounds();
        let a = Node::start("127.0.0.1:0", vec![], HB, DEAD).await;
        let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&b.my_id()) },
            3000,
            "mesh",
        )
        .await;
        a.add_active_chunk(1, Chunk::new(static_world_at(99.0), [0.0; 3]), 1)
            .await;
        a.set_bounds(1, b1).await;
        a.add_neighbor(
            1,
            Neighbor {
                chunk: 2,
                owner: b.my_id(),
                bounds: b2,
            },
        )
        .await;

        // Static border: first round sends, second is suppressed.
        assert_eq!(a.sync_round(1, 5.0).await.unwrap().ghosts_sent, 1);
        wait_for(
            || async { !b.ghosts_for(2, 1).await.is_empty() },
            3000,
            "delivered",
        )
        .await;
        assert_eq!(a.sync_round(1, 5.0).await.unwrap().ghosts_sent, 0);

        // B dies and restarts with an empty ghost store. A must notice the
        // dropped connection and forget the baseline, or the restarted
        // neighbor stays blind forever on a static border.
        b.shutdown().await;
        wait_for(
            || async { a.peers_tx.lock().await.is_empty() },
            3000,
            "a drops b",
        )
        .await;
        let c = Node::start("127.0.0.1:0", vec![a.addr().to_string()], HB, DEAD).await;
        wait_for(
            || async { a.alive_peers().await.contains(&c.my_id()) },
            3000,
            "remesh",
        )
        .await;
        {
            let mut nb = a.neighbors.lock().await;
            for n in nb.get_mut(&1).into_iter().flatten() {
                if n.chunk == 2 {
                    n.owner = c.my_id();
                }
            }
        }
        let r = a.sync_round(1, 5.0).await.unwrap();
        assert_eq!(r.ghosts_sent, 1, "restarted neighbor must be resent");
        wait_for(
            || async { !c.ghosts_for(2, 1).await.is_empty() },
            3000,
            "redelivered",
        )
        .await;
        a.shutdown().await;
        c.shutdown().await;
    }
}
