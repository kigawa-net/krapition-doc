//! MMO クライアント配信のヘッドレスデモ（GPU不要）。
//!
//! 2 ノードの実 TCP メッシュ上に 3 チャンクを置き、クライアントが視点
//! `[50, 50, 50]` を送る。視点から各チャンク境界までの距離で
//!   - C1 (A): 0m   → near（毎ラウンド）
//!   - C2 (A): 50m  → mid（3 ラウンドに 1 回）
//!   - C3 (B): 150m → far（10 ラウンドに 1 回）
//! に分類され、`ClientSnapshot` が帯域ごとの頻度で届くことを確認する。
//! 最後に帯域別バイト数を Prometheus 形式で出力する。
//!
//! 実行: `cargo run --release -p krapition-client-demo`

use std::time::{Duration, Instant};

use krapition_cluster::node_id::NodeId;
use krapition_cluster::{DeliveryTier, Node};
use krapition_ecs::World;
use krapition_generator::{ParticleSpec, generate_particles, populate};
use krapition_metrics::Registry;
use krapition_physics::Chunk;
use krapition_protocol::{ClientSnapshotPayload, Message, ViewpointPayload};
use krapition_region::Bounds;
use tokio::io::AsyncWriteExt;

const ENTITIES: usize = 100;
const ROUNDS: u64 = 13;
const VIEWPOINT: [f64; 3] = [50.0, 50.0, 50.0];

fn chunk_bounds(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * 100.0;
    Bounds {
        min: [x0, 0.0, 0.0],
        max: [x0 + 100.0, 100.0, 100.0],
    }
}

fn world_for(chunk: u64) -> World {
    let b = chunk_bounds(chunk);
    let min = [b.min[0] + 2.0, 2.0, 2.0];
    let max = [b.max[0] - 2.0, 98.0, 98.0];
    let mut w = World::new();
    populate(
        &mut w,
        &generate_particles(
            0x4D4D_0000_0000_0001u64 + chunk,
            &ParticleSpec {
                count: ENTITIES,
                bounds: (min, max),
                speed: (0.0, 2.0),
                radius: 0.5,
                mass: 1.0,
                restitution: 0.3,
            },
        ),
    );
    w
}

async fn wait_until<F, Fut>(mut cond: F, what: &str)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let start = Instant::now();
    loop {
        if cond().await {
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(3), "timeout: {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn recv_snapshot(stream: &mut tokio::net::TcpStream) -> ClientSnapshotPayload {
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let m = krapition_cluster::transport::read_message(stream)
                .await
                .expect("client read");
            if let Message::ClientSnapshot { payload, .. } = m {
                return payload;
            }
        }
    })
    .await
    .expect("timed out waiting for ClientSnapshot")
}

async fn send_viewpoint(stream: &mut tokio::net::TcpStream, client: NodeId, position: [f64; 3]) {
    krapition_cluster::transport::write_message(
        stream,
        client.0,
        0,
        0,
        &Message::Viewpoint {
            source: client.0,
            payload: ViewpointPayload { position },
        },
    )
    .await
    .expect("send viewpoint");
}

#[tokio::main]
async fn main() {
    let hb = Duration::from_millis(20);
    let dead = Duration::from_millis(500);
    let a = Node::start("127.0.0.1:0", vec![], hb, dead).await;
    let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], hb, dead).await;
    wait_until(
        || async {
            a.alive_peers().await.contains(&b.my_id())
                && b.alive_peers().await.contains(&a.my_id())
        },
        "mesh",
    )
    .await;

    // A: C1 (near) + C2 (mid)、B: C3 (far)
    for (node, chunk) in [(&a, 1u64), (&a, 2u64), (&b, 3u64)] {
        node.add_active_chunk(chunk, Chunk::new(world_for(chunk), [0.0; 3]), 1)
            .await;
        node.set_bounds(chunk, chunk_bounds(chunk)).await;
    }

    // クライアントは両ノードへ接続し、同じ視点を送る（各ノードは自分の所有チャンクを配信）
    let client = NodeId([0xCC; 32]);
    let mut stream_a = tokio::net::TcpStream::connect(a.addr()).await.unwrap();
    let mut stream_b = tokio::net::TcpStream::connect(b.addr()).await.unwrap();
    send_viewpoint(&mut stream_a, client, VIEWPOINT).await;
    send_viewpoint(&mut stream_b, client, VIEWPOINT).await;
    wait_until(
        || async {
            a.viewpoints().await.iter().any(|(id, _)| *id == client)
                && b.viewpoints().await.iter().any(|(id, _)| *id == client)
        },
        "viewpoint registration",
    )
    .await;

    let mut got: [Vec<u64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut received = 0usize;
    for round in 0..ROUNDS {
        let sent_a = a.deliver_client_snapshots(round).await;
        let sent_b = b.deliver_client_snapshots(round).await;
        for _ in 0..sent_a {
            let snap = recv_snapshot(&mut stream_a).await;
            assert!(snap.verify_commit(), "snapshot content commit must verify");
            let tier = DeliveryTier::from_u8(snap.tier).expect("valid tier");
            assert_eq!(snap.entities.len(), ENTITIES, "chunk {}", snap.chunk);
            assert_eq!(snap.round, round);
            let want_tier = match snap.chunk {
                1 => DeliveryTier::Near,
                2 => DeliveryTier::Mid,
                3 => DeliveryTier::Far,
                other => panic!("unexpected chunk {other}"),
            };
            assert_eq!(tier, want_tier);
            got[tier.index()].push(round);
            received += 1;
        }
        for _ in 0..sent_b {
            let snap = recv_snapshot(&mut stream_b).await;
            assert!(snap.verify_commit(), "snapshot content commit must verify");
            assert_eq!(snap.chunk, 3);
            assert_eq!(snap.tier, DeliveryTier::Far as u8);
            assert_eq!(snap.entities.len(), ENTITIES);
            assert_eq!(snap.round, round);
            got[DeliveryTier::Far.index()].push(round);
            received += 1;
        }
    }

    let sa = a.delivery_stats();
    let sb = b.delivery_stats();
    let mut sent = [0u64; 3];
    let mut bytes = [0u64; 3];
    let mut skipped = [0u64; 3];
    let mut entities = [0u64; 3];
    for t in 0..3 {
        sent[t] = sa.sent[t] + sb.sent[t];
        bytes[t] = sa.bytes[t] + sb.bytes[t];
        skipped[t] = sa.skipped[t] + sb.skipped[t];
        entities[t] = sa.entities[t] + sb.entities[t];
    }

    println!("rounds: {ROUNDS}, viewpoint: {VIEWPOINT:?}");
    println!("received: near={} mid={} far={} (total={received})", got[0].len(), got[1].len(), got[2].len());
    println!("verified snapshots (SHA-256 content commit): {received}");
    println!("near rounds: {:?}", got[0]);
    println!("mid  rounds: {:?}", got[1]);
    println!("far  rounds: {:?}", got[2]);
    println!(
        "wire bytes: near={} mid={} far={}",
        bytes[0], bytes[1], bytes[2]
    );

    let metrics = Registry::new();
    for tier in [DeliveryTier::Near, DeliveryTier::Mid, DeliveryTier::Far] {
        let i = tier.index();
        let n = tier.name();
        metrics.counter(&format!("client_delivery_{n}_batches"), sent[i]);
        metrics.counter(&format!("client_delivery_{n}_bytes"), bytes[i]);
        metrics.counter(&format!("client_delivery_{n}_skipped"), skipped[i]);
        metrics.counter(&format!("client_delivery_{n}_entities"), entities[i]);
    }
    metrics.counter("client_delivery_rounds", ROUNDS);
    println!("--- prometheus ---\n{}", metrics.render_prometheus());

    // 期待: near は毎ラウンド 13、mid は round%3==2 で 4、far は round%10==3 で 1
    assert_eq!(got[DeliveryTier::Near.index()], (0..ROUNDS).collect::<Vec<_>>());
    assert_eq!(got[DeliveryTier::Mid.index()], vec![2, 5, 8, 11]);
    assert_eq!(got[DeliveryTier::Far.index()], vec![3]);
    assert_eq!(sent, [13, 4, 1]);
    assert_eq!(received, 18);
    println!("OK: client delivery is thinned near 1/1, mid 1/3, far 1/10.");

    let _ = stream_a.shutdown().await;
    let _ = stream_b.shutdown().await;
    a.shutdown().await;
    b.shutdown().await;
}
