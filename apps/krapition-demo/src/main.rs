//! Headless two-node demo: drifting particles cross a chunk border.
//!
//! Node A owns chunk 1 ([0,100]^3), node B owns chunk 2 ([100,200]^3).
//! Particles drift +x, exchange ghosts across the border, and hand off
//! ownership on crossing. Conservation (no loss, no duplication) is
//! asserted at the end; Prometheus exposition is printed.
//!
//! Run: cargo run --release -p krapition-demo

use krapition_cluster::{Neighbor, Node};
use krapition_generator::{ParticleSpec, generate_particles, populate};
use krapition_metrics::Registry;
use krapition_physics::Chunk;
use krapition_region::Bounds;
use std::time::{Duration, Instant};

const CHUNK1: u64 = 1;
const CHUNK2: u64 = 2;
const ENTITIES: usize = 2000;
const STEPS: usize = 600;
const DT: f64 = 1.0 / 60.0;
const MARGIN: f64 = 5.0;

/// デモ撮影用: 各ステップの粒子位置と所有者を CSV に書き出す（可視化用）。
/// `KRAPITION_DUMP=/path/to/dump.csv` で有効化。`KRAPITION_DUMP_EVERY` は間隔（既定10）。
fn dump_path() -> Option<String> {
    std::env::var("KRAPITION_DUMP").ok().filter(|s| !s.is_empty())
}
fn dump_every() -> usize {
    std::env::var("KRAPITION_DUMP_EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10)
}

fn bounds1() -> Bounds {
    Bounds {
        min: [0.0, 0.0, 0.0],
        max: [100.0, 100.0, 100.0],
    }
}
fn bounds2() -> Bounds {
    Bounds {
        min: [100.0, 0.0, 0.0],
        max: [200.0, 100.0, 100.0],
    }
}

#[tokio::main]
async fn main() {
    let metrics = Registry::new();
    let hb = Duration::from_millis(20);
    let dead = Duration::from_millis(500);

    let a = Node::start("127.0.0.1:0", vec![], hb, dead).await;
    let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], hb, dead).await;
    wait_mesh(&a, &b).await;

    // Chunk 1 on A: particles drifting +x toward the border at x=100.
    let mut w1 = krapition_ecs::World::new();
    populate(
        &mut w1,
        &generate_particles(
            0xDE00_0001,
            &ParticleSpec {
                count: ENTITIES,
                bounds: ([5.0, 10.0, 10.0], [90.0, 90.0, 90.0]),
                speed: (2.0, 6.0),
                radius: 0.5,
                mass: 1.0,
                restitution: 0.3,
            },
        ),
    );
    // Bias every velocity +x so the flow crosses the border.
    for v in w1.col_vel_mut() {
        v[0] = v[0].abs() + 2.0;
    }
    a.add_active_chunk(CHUNK1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
    a.set_bounds(CHUNK1, bounds1()).await;
    let w2 = krapition_ecs::World::new();
    b.add_active_chunk(CHUNK2, Chunk::new(w2, [0.0, 0.0, 0.0]), 1).await;
    b.set_bounds(CHUNK2, bounds2()).await;
    a.add_neighbor(
        CHUNK1,
        Neighbor {
            chunk: CHUNK2,
            owner: b.my_id(),
            bounds: bounds2(),
        },
    )
    .await;
    b.add_neighbor(
        CHUNK2,
        Neighbor {
            chunk: CHUNK1,
            owner: a.my_id(),
            bounds: bounds1(),
        },
    )
    .await;

    let t0 = Instant::now();
    let mut handoffs = 0usize;
    let mut unrouted: std::collections::HashMap<&'static str, usize> =
        std::collections::HashMap::new();
    let mut ghosts_seen = 0usize;
    let mut dump = dump_path().map(|p| std::io::BufWriter::new(
        std::fs::File::create(&p).expect("dump file"),
    ));
    let every = dump_every();
    for step in 0..STEPS {
        let t = (step + 1) as f64 * DT;
        a.step_chunk_until(CHUNK1, t).await.unwrap();
        let rep_a = a.sync_round(CHUNK1, MARGIN).await.unwrap();
        for (_, o) in &rep_a.handoffs {
            match o {
                krapition_cluster::boundary::HandoffOutcome::Remote(_) => handoffs += 1,
                krapition_cluster::boundary::HandoffOutcome::Unrouted(r) => {
                    *unrouted.entry(r).or_default() += 1
                }
                _ => {}
            }
        }
        b.step_chunk_until(CHUNK2, t).await.unwrap();
        let rep_b = b.sync_round(CHUNK2, MARGIN).await.unwrap();
        for (_, o) in &rep_b.handoffs {
            match o {
                krapition_cluster::boundary::HandoffOutcome::Remote(_) => handoffs += 1,
                krapition_cluster::boundary::HandoffOutcome::Unrouted(r) => {
                    *unrouted.entry(r).or_default() += 1
                }
                _ => {}
            }
        }
        ghosts_seen += b.ghosts_for(CHUNK2, CHUNK1).await.len();
        // 可視化用ダンプ: 両チャンクの全粒子位置と所有者を出力
        if dump.is_some() && (step % every == 0 || step + 1 == STEPS) {
            let w = std::io::Write::by_ref(dump.as_mut().unwrap());
            dump_world(w, step, &a, CHUNK1, 'A').await;
            dump_world(std::io::Write::by_ref(dump.as_mut().unwrap()), step, &b, CHUNK2, 'B').await;
        }
        metrics.counter("sync_rounds", 2);
        if step % 120 == 0 {
            println!(
                "step {step:>4}: A={} B={} handoffs={handoffs}",
                count(&a, CHUNK1).await,
                count(&b, CHUNK2).await,
            );
        }
    }
    let elapsed = t0.elapsed();
    let total = count(&a, CHUNK1).await + count(&b, CHUNK2).await;

    println!("---");
    println!("steps: {STEPS}, entities: {total} (started {ENTITIES})");
    println!("handoffs A->B: {handoffs}");
    println!("unrouted: {unrouted:?}");
    println!("wall time: {elapsed:?}");
    println!(
        "throughput: {:.0} entity-steps/s",
        (ENTITIES * STEPS) as f64 / elapsed.as_secs_f64()
    );
    metrics.gauge("entities_total", total as f64);
    metrics.gauge("handoffs", handoffs as f64);
    metrics.gauge("steps", STEPS as f64);
    let (sent, recv) = a.message_stats().await;
    let names = [
        "none",
        "heartbeat",
        "log_batch",
        "log_ack",
        "snapshot_request",
        "snapshot_data",
        "ownership_claim",
        "ownership_ack",
        "freeze",
        "ghost_batch",
        "entity_handoff",
        "entity_handoff_ack",
        "ping",
        "pong",
        "viewpoint",
        "client_snapshot",
    ];
    // Labels track MsgType discriminants 1:1 (index 0 unused); a new
    // message type must extend this table, not just MsgType::COUNT.
    assert_eq!(names.len(), krapition_protocol::MsgType::COUNT);
    for (i, name) in names.iter().enumerate() {
        if sent[i] + recv[i] > 0 {
            metrics.counter(&format!("node_a_sent_{name}"), sent[i]);
            metrics.counter(&format!("node_a_recv_{name}"), recv[i]);
        }
    }
    // Audit signals (security-v0.2 §3), node A side. Emitted unconditionally
    // so the exposition documents the available signals even when zero.
    let tf = a.tls_failure_stats().await;
    metrics.counter("node_a_tls_accept_failures", tf.accept);
    metrics.counter("node_a_tls_dial_failures", tf.dial);
    let re = a.role_event_stats().await;
    metrics.gauge("node_a_claims_accepted", re.claims_accepted as f64);
    metrics.gauge("node_a_claims_rejected", re.claims_rejected as f64);
    metrics.gauge("node_a_failover_promotions", re.failover_promotions as f64);
    metrics.gauge(
        "node_a_migrations_completed",
        re.migrations_completed as f64,
    );
    metrics.gauge(
        "node_a_partitions_observed",
        re.partitions_observed as f64,
    );
    println!("--- prometheus ---\n{}", metrics.render_prometheus());

    // Conservation: no loss, no duplication across the migration.
    assert_eq!(total, ENTITIES, "entity conservation violated");
    // Ghosts actually flowed (border was active).
    assert!(ghosts_seen > 0, "no ghosts exchanged");
    assert!(handoffs > 0, "nothing crossed the border");
    println!("OK: conservation holds, border active.");

    a.shutdown().await;
    b.shutdown().await;
}

async fn wait_mesh(a: &Node, b: &Node) {
    let start = Instant::now();
    loop {
        if a.alive_peers().await.contains(&b.my_id())
            && b.alive_peers().await.contains(&a.my_id())
        {
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(5), "mesh timeout");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn count(n: &Node, chunk: u64) -> usize {
    n.clone_world(chunk).await.map(|w| w.alive_count()).unwrap_or(0)
}

/// 可視化用: チャンク内の全粒子を `frame,x,y,z,owner` 形式で書き出す。
async fn dump_world<W: std::io::Write>(
    mut w: W,
    step: usize,
    n: &Node,
    chunk: u64,
    owner: char,
) {
    if let Some(world) = n.clone_world(chunk).await {
        let pos = world.col_pos();
        let alive = world.col_alive();
        for (i, a) in alive.iter().enumerate() {
            if *a {
                let _ = writeln!(w, "{},{:.3},{:.3},{:.3},{}", step, pos[i][0], pos[i][1], pos[i][2], owner);
            }
        }
    }
}
