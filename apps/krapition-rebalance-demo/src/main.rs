//! Headless 自動再配置デモ: 実 TCP メッシュ上の 2 ノード・2 チャンク。
//!
//! viewer の `KRAPITION_RESIZE=1` と同じワークロード（ホットスポットで接触解法の
//! 実時間負荷を上げる）を GPU なしで実行し、実測した負荷から
//! `RebalanceController` が分割・移譲・統合を決め、`Topology` が実ノードへ適用する
//! 一連の流れを検証する。最後に粒子数の保全と Prometheus 指標を出力する。
//!
//! 実行: `cargo run --release -p krapition-rebalance-demo`

use std::collections::HashMap;
use std::time::{Duration, Instant};

use krapition_cluster::node_id::NodeId;
use krapition_cluster::rebalance::{
    LoadSample, RebalanceAction, RebalanceController, RebalancePolicy,
};
use krapition_cluster::topology::Topology;
use krapition_cluster::Node;
use krapition_ecs::World;
use krapition_generator::{ParticleSpec, generate_particles, populate};
use krapition_metrics::Registry;
use krapition_physics::{Chunk, detect_collisions, resolve_contacts};
use krapition_region::Bounds;

const C1: u64 = 1;
const C2: u64 = 2;
const PER_CHUNK: usize = 4000;
const DT: f64 = 1.0 / 60.0;
const DECIDE_EVERY: usize = 30;
const NANOS_PER_TICK: u64 = 1_000_000_000 / 30;
const MIGRATE_THRESHOLD: f32 = 1.6;
const SPLIT_FACTOR: f32 = 1.6;
const MERGE_FACTOR: f32 = 1.25;
const COOLDOWN_NS: u64 = 4_000_000_000;
const MIN_SPLIT_ENTITIES: usize = 2500;
const MIN_SPLIT_SPAN: f64 = 40.0;
const HOT1: (usize, usize) = (30, 210);
const HOT2: (usize, usize) = (300, 480);
const SLAB_Y: (f64, f64) = (6.0, 54.0);
const SLAB_Z: (f64, f64) = (24.0, 36.0);

fn bounds_of(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * 90.0;
    Bounds {
        min: [x0, 0.0, 0.0],
        max: [x0 + 90.0, 60.0, 60.0],
    }
}

fn slab_of(b: &Bounds) -> Bounds {
    Bounds {
        min: [b.min[0] + 2.0, SLAB_Y.0, SLAB_Z.0],
        max: [b.max[0] - 2.0, SLAB_Y.1, SLAB_Z.1],
    }
}

fn hotspot_at(step: usize) -> Option<[f64; 3]> {
    if (HOT1.0..HOT1.1).contains(&step) {
        Some([20.0, 30.0, 30.0])
    } else if (HOT2.0..HOT2.1).contains(&step) {
        Some([160.0, 30.0, 30.0])
    } else {
        None
    }
}

/// 半径 R 以内の粒子を中心へ引き寄せる（viewer の resize デモと同じ）。
fn attract(w: &mut World, center: [f64; 3]) {
    const R: f64 = 24.0;
    const K: f64 = 70.0;
    const VMAX: f32 = 16.0;
    let pos: Vec<[f64; 3]> = w.col_pos().to_vec();
    let alive: Vec<bool> = w.col_alive().to_vec();
    let vel = w.col_vel_mut();
    for i in 0..pos.len() {
        if !alive[i] {
            continue;
        }
        let dx = center[0] - pos[i][0];
        let dy = center[1] - pos[i][1];
        let dz = center[2] - pos[i][2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 >= R * R || d2 < 1e-9 {
            continue;
        }
        let d = d2.sqrt();
        let f = K * (1.0 - d / R) * DT;
        vel[i][0] += (dx / d * f) as f32;
        vel[i][1] += (dy / d * f) as f32;
        vel[i][2] += (dz / d * f) as f32;
        let s = (vel[i][0] * vel[i][0] + vel[i][1] * vel[i][1] + vel[i][2] * vel[i][2]).sqrt();
        if s > VMAX {
            let k = VMAX / s;
            vel[i][0] *= k;
            vel[i][1] *= k;
            vel[i][2] *= k;
        }
    }
}

fn node_label(id: &NodeId, a_id: &NodeId) -> &'static str {
    if id == a_id { "A" } else { "B" }
}

fn imbalance_with(samples: &[LoadSample], topo: &Topology, id_a: NodeId, id_b: NodeId) -> f32 {
    let (mut ta, mut tb) = (0u64, 0u64);
    for s in samples {
        match topo.owner_of(s.chunk) {
            Some(o) if o == id_a => ta += s.work_ns,
            Some(o) if o == id_b => tb += s.work_ns,
            _ => {}
        }
    }
    let (lo, hi) = if ta <= tb { (ta, tb) } else { (tb, ta) };
    if hi == 0 {
        1.0
    } else if lo == 0 {
        f32::INFINITY
    } else {
        hi as f32 / lo as f32
    }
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

#[tokio::main]
async fn main() {
    let steps: usize = std::env::var("KRAPITION_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(720);
    let diag = std::env::var("KRAPITION_DIAG").is_ok();
    let metrics = Registry::new();

    let hb = Duration::from_millis(20);
    let dead = Duration::from_millis(500);
    let a = Node::start("127.0.0.1:0", vec![], hb, dead).await;
    let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], hb, dead).await;
    wait_mesh(&a, &b).await;
    let id_a = a.my_id();
    let id_b = b.my_id();
    let nodes = vec![a.clone(), b.clone()];

    let mut topo = Topology::new();
    topo.insert(C1, id_a, bounds_of(C1));
    topo.insert(C2, id_b, bounds_of(C2));
    for c in [C1, C2] {
        let bnd = topo.bounds_of(c).unwrap();
        let s = slab_of(&bnd);
        let mut w = World::new();
        let min = [s.min[0] + 1.0, s.min[1] + 1.0, s.min[2] + 1.0];
        let max = [s.max[0] - 1.0, s.max[1] - 1.0, s.max[2] - 1.0];
        populate(
            &mut w,
            &generate_particles(
                0x51E0_0000_0000_0001u64 + c,
                &ParticleSpec {
                    count: PER_CHUNK,
                    bounds: (min, max),
                    speed: (0.0, 3.0),
                    radius: 0.5,
                    mass: 1.0,
                    restitution: 0.95,
                },
            ),
        );
        let node = if topo.owner_of(c) == Some(id_a) { &a } else { &b };
        node.add_active_chunk(c, Chunk::new(w, [0.0, 0.0, 0.0]), 1)
            .await;
        node.set_bounds(c, bnd).await;
    }
    topo.wire(&nodes).await;

    let mut ctl = RebalanceController::new(
        RebalancePolicy {
            migrate_threshold: MIGRATE_THRESHOLD,
            split_factor: SPLIT_FACTOR,
            merge_factor: MERGE_FACTOR,
            min_split_entities: MIN_SPLIT_ENTITIES,
            min_split_span: MIN_SPLIT_SPAN,
            cooldown_ns: COOLDOWN_NS,
        },
        3,
    );
    let mut splits = 0usize;
    let mut merges = 0usize;
    let mut migrations = 0usize;

    let t0 = Instant::now();
    let mut t = 0.0f64;
    for step in 1..=steps {
        t += DT;
        let hotspot = hotspot_at(step);
        let live: Vec<u64> = topo.chunks().collect();
        let n = live.len();
        let off = if n > 0 { step % n } else { 0 };
        for k in 0..n {
            let c = live[(off + k) % n];
            let owner = topo.owner_of(c).unwrap();
            let node = if owner == id_a { &a } else { &b };
            let _ = node.step_chunk_until(c, t).await;
            let bnd = topo.bounds_of(c).unwrap();
            let slab = slab_of(&bnd);
            let h = hotspot.filter(|hc| bnd.contains(*hc));
            let _ = node
                .with_world_mut(c, move |w| {
                    if let Some(hc) = h {
                        attract(w, hc);
                    }
                    let cs = detect_collisions(w, 2.5);
                    resolve_contacts(w, &cs);
                    w.confine_box(slab.min, slab.max, 0.95, 0.0);
                })
                .await;
            let _ = node.sync_round(c, 5.0).await;
        }

        if step % DECIDE_EVERY == 0 {
            let mut samples: Vec<LoadSample> = Vec::new();
            for (node, id) in [(&a, id_a), (&b, id_b)] {
                for (c, work_ns, entities) in node.take_chunk_loads().await {
                    samples.push(LoadSample {
                        chunk: c,
                        owner: id,
                        work_ns,
                        entities,
                    });
                }
            }
            ctl.smooth(&mut samples);
            let now_ns = step as u64 * NANOS_PER_TICK;
            if diag {
                let imb = imbalance_with(&samples, &topo, id_a, id_b);
                let mut parts: Vec<String> = samples
                    .iter()
                    .map(|s| {
                        let o = topo.owner_of(s.chunk).unwrap_or(s.owner);
                        format!(
                            "C{}:{}({}ms/{}e)",
                            s.chunk,
                            node_label(&o, &id_a),
                            s.work_ns / 1_000_000,
                            s.entities
                        )
                    })
                    .collect();
                parts.sort();
                println!("[dec] step={step} imb={imb:.2} {}", parts.join(" "));
            }
            if let Some(action) = ctl.decide(now_ns, &samples, topo.bounds(), topo.owners()) {
                match topo.apply(&action, &nodes).await {
                    Ok(true) => {
                        ctl.applied(&action, now_ns);
                        match action {
                            RebalanceAction::Merge { keep, absorb, .. } => {
                                merges += 1;
                                println!("[act] step={step} merge C{absorb}->C{keep}");
                            }
                            RebalanceAction::Split {
                                chunk,
                                new_chunk,
                                ..
                            } => {
                                splits += 1;
                                println!("[act] step={step} split C{chunk}->C{chunk}+C{new_chunk}");
                            }
                            RebalanceAction::Migrate { chunk, from, to } => {
                                migrations += 1;
                                println!(
                                    "[act] step={step} migrate C{chunk} {}->{}",
                                    node_label(&from, &id_a),
                                    node_label(&to, &id_a)
                                );
                            }
                        }
                    }
                    Ok(false) => {}
                    Err(e) => eprintln!("[act] step={step} apply failed: {e}"),
                }
            }
        }
    }

    let elapsed = t0.elapsed();
    let mut total = 0usize;
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for c in topo.chunks() {
        let owner = topo.owner_of(c).unwrap();
        let node = if owner == id_a { &a } else { &b };
        let n = node
            .clone_world(c)
            .await
            .map(|w| w.alive_count())
            .unwrap_or(0);
        counts.insert(c, n);
        total += n;
    }

    println!("---");
    println!(
        "steps: {steps}, wall time: {elapsed:?}, entities: {total} (started {})",
        PER_CHUNK * 2
    );
    let mut cs: Vec<String> = counts.iter().map(|(c, n)| format!("C{c}={n}")).collect();
    cs.sort();
    println!("chunks: {}", cs.join(" "));
    println!("actions: splits={splits} migrations={migrations} merges={merges}");

    metrics.counter("rebalance_splits", splits as u64);
    metrics.counter("rebalance_migrations", migrations as u64);
    metrics.counter("rebalance_merges", merges as u64);
    metrics.gauge("entities_total", total as f64);
    metrics.gauge("chunks", topo.chunks().count() as f64);
    println!("--- prometheus ---\n{}", metrics.render_prometheus());

    assert_eq!(total, PER_CHUNK * 2, "entity conservation violated");
    assert!(splits >= 1, "expected at least one split");
    assert!(migrations >= 1, "expected at least one migration");
    assert!(merges >= 1, "expected at least one merge");
    println!("OK: conservation holds, rebalance actions applied over real mesh.");

    a.shutdown().await;
    b.shutdown().await;
}
