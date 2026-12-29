//! MMO ワールドのモデル表示デモ: 3 チャンク / 2 ノード + 実 TCP クライアント。
//!
//! 点の代わりに低ポリゴンのモデル（家・塔・木・岩・クリスタル・人物など）で
//! MMO 風の世界を描く。描画はサーバ側ワールドではなく、実 TCP クライアントが
//! 受信した最新の `ClientSnapshot` のエンティティ ID・位置から組み立てる。
//! エンティティ ID の下位 8bit にモデル種別を埋め込んでいる（物理的には単なる
//! 球だが、クライアントが種別に応じたモデルを表示する）。
//!
//! 視点 `[15, 12, 30]` から: C1=0m near（毎回）/ C2=45m mid（1/3）/
//! C3=105m far（1/10）。人物はサーバで歩き回るので、far のキャラクターが
//! 10 フレームごとにワープして見える = 間引きの効果がモデルでも分かる。
//!
//! 撮影: `KRAPITION_MMO_WORLD=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=540`

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use glam::Vec3;
use krapition_cluster::delivery::{distance_to_bounds, send_due, tier_for_distance, DeliveryTier};
use krapition_cluster::node_id::NodeId;
use krapition_cluster::Node;
use krapition_ecs::{EntityId, RigidBody, Transform, Velocity, World};
use krapition_physics::Chunk;
use krapition_protocol::{ClientSnapshotPayload, Message, ViewpointPayload};
use krapition_region::Bounds;
use krapition_renderer::gpu::{EguiFrame, Renderer};
use krapition_renderer::mesh::{MeshInstance, MeshSet};
use krapition_renderer::{Camera, Frustum, OffscreenRenderer};

const C1: u64 = 1;
const C2: u64 = 2;
const C3: u64 = 3;
const CHUNKS: [u64; 3] = [C1, C2, C3];
const DT: f64 = 1.0 / 60.0;
/// 視点: C1 内 (x=15)。C2 まで 45m、C3 まで 105m。
const VIEWPOINT: [f64; 3] = [15.0, 12.0, 30.0];
const CHUNK_W: f64 = 60.0;

// ===== プロシージャル低ポリメッシュ =====

const M_CUBE: usize = 0;
const M_PYRAMID: usize = 1;
const M_CYL: usize = 2;
const M_CONE: usize = 3;
const M_OCT: usize = 4;

fn obj_from(verts: &[[f32; 3]], faces: &[Vec<usize>]) -> String {
    let mut s = String::new();
    for v in verts {
        s.push_str(&format!("v {:.6} {:.6} {:.6}\n", v[0], v[1], v[2]));
    }
    for f in faces {
        s.push('f');
        for i in f {
            s.push_str(&format!(" {}", i + 1));
        }
        s.push('\n');
    }
    s
}

/// 単位キューブ: x,z ∈ [-0.5,0.5], y ∈ [0,1]。
fn cube_obj() -> String {
    let v = [
        [-0.5, 0.0, -0.5],
        [0.5, 0.0, -0.5],
        [0.5, 0.0, 0.5],
        [-0.5, 0.0, 0.5],
        [-0.5, 1.0, -0.5],
        [0.5, 1.0, -0.5],
        [0.5, 1.0, 0.5],
        [-0.5, 1.0, 0.5],
    ];
    let f = vec![
        vec![4, 7, 6, 5], // +y
        vec![0, 1, 2, 3], // -y
        vec![3, 2, 6, 7], // +z
        vec![1, 0, 4, 5], // -z
        vec![2, 1, 5, 6], // +x
        vec![0, 3, 7, 4], // -x
    ];
    obj_from(&v, &f)
}

/// 四角錐（屋根）: 底面 y=0 ±0.5、頂点 (0,1,0)。
fn pyramid_obj() -> String {
    let v = [
        [-0.5, 0.0, -0.5],
        [0.5, 0.0, -0.5],
        [0.5, 0.0, 0.5],
        [-0.5, 0.0, 0.5],
        [0.0, 1.0, 0.0],
    ];
    let f = vec![
        vec![0, 1, 2, 3], // bottom
        vec![3, 2, 4],    // +z
        vec![2, 1, 4],    // +x
        vec![1, 0, 4],    // -z
        vec![0, 3, 4],    // -x
    ];
    obj_from(&v, &f)
}

/// 八角柱: 半径 0.5、y ∈ [0,1]。
fn cylinder_obj() -> String {
    let n = 8usize;
    let mut v = Vec::new();
    for i in 0..n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU;
        v.push([a.cos() * 0.5, 0.0, a.sin() * 0.5]);
    }
    for i in 0..n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU;
        v.push([a.cos() * 0.5, 1.0, a.sin() * 0.5]);
    }
    let top = v.len();
    v.push([0.0, 1.0, 0.0]);
    let bottom = v.len();
    v.push([0.0, 0.0, 0.0]);
    let mut f = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        f.push(vec![i, i + n, j + n, j]);
        f.push(vec![top, j + n, i + n]);
        f.push(vec![bottom, i, j]);
    }
    obj_from(&v, &f)
}

/// 八角錐: 半径 0.5、y ∈ [0,1]。
fn cone_obj() -> String {
    let n = 8usize;
    let mut v = Vec::new();
    for i in 0..n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU;
        v.push([a.cos() * 0.5, 0.0, a.sin() * 0.5]);
    }
    let apex = v.len();
    v.push([0.0, 1.0, 0.0]);
    let bottom = v.len();
    v.push([0.0, 0.0, 0.0]);
    let mut f = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        f.push(vec![i, apex, j]);
        f.push(vec![bottom, i, j]);
    }
    obj_from(&v, &f)
}

/// 八面体（中心原点、半径 0.5）。
fn octa_obj() -> String {
    let v = [
        [0.0, 0.5, 0.0],
        [0.0, -0.5, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.0, 0.5],
        [-0.5, 0.0, 0.0],
        [0.0, 0.0, -0.5],
    ];
    let mut f = Vec::new();
    let ring = [2usize, 3, 4, 5];
    for i in 0..4 {
        let r0 = ring[i];
        let r1 = ring[(i + 1) % 4];
        f.push(vec![0, r1, r0]);
        f.push(vec![1, r0, r1]);
    }
    obj_from(&v, &f)
}

pub fn mesh_set() -> MeshSet {
    let srcs = [
        cube_obj(),
        pyramid_obj(),
        cylinder_obj(),
        cone_obj(),
        octa_obj(),
    ];
    let refs: Vec<&str> = srcs.iter().map(|s| s.as_str()).collect();
    MeshSet::from_sources(&refs)
}

// ===== エンティティ種別（ID 下位 8bit） =====

const K_HOUSE: u8 = 1;
const K_TREE: u8 = 2;
const K_PINE: u8 = 3;
const K_TOWER: u8 = 4;
const K_SPIRE: u8 = 5;
const K_CRYSTAL: u8 = 6;
const K_ROCK: u8 = 7;
const K_CHAR: u8 = 8;
const K_LANTERN: u8 = 9;
const K_BUSH: u8 = 10;

fn make_id(chunk: u64, seq: u64, kind: u8) -> u128 {
    ((chunk as u128) << 48) | ((seq as u128) << 8) | kind as u128
}
fn id_kind(id: u128) -> u8 {
    (id & 0xFF) as u8
}
fn id_variant(id: u128) -> u32 {
    ((id >> 8) & 0xFFFF) as u32
}
fn entity_yaw(id: u128) -> f32 {
    let h = (id as u32) ^ ((id >> 32) as u32).wrapping_mul(2_654_435_761);
    (h % 628) as f32 / 100.0
}

// ===== ワールド形状・配置 =====

fn bounds_of(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * CHUNK_W;
    Bounds {
        min: [x0, 0.0, 0.0],
        max: [x0 + CHUNK_W, 60.0, 60.0],
    }
}

fn inner_bounds(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * CHUNK_W;
    Bounds {
        min: [x0 + 4.0, 0.0, 4.0],
        max: [x0 + CHUNK_W - 4.0, 2.0, 56.0],
    }
}

fn owner_is_a(chunk: u64) -> bool {
    chunk == C1 || chunk == C2
}

fn tier_of(chunk: u64) -> DeliveryTier {
    tier_for_distance(distance_to_bounds(VIEWPOINT, &bounds_of(chunk)))
}

pub fn tier_color(tier: DeliveryTier) -> egui::Color32 {
    match tier {
        DeliveryTier::Near => egui::Color32::from_rgb(120, 255, 160),
        DeliveryTier::Mid => egui::Color32::from_rgb(255, 215, 90),
        DeliveryTier::Far => egui::Color32::from_rgb(255, 110, 110),
    }
}

pub fn tier_rate(tier: DeliveryTier) -> &'static str {
    match tier {
        DeliveryTier::Near => "毎回",
        DeliveryTier::Mid => "1/3",
        DeliveryTier::Far => "1/10",
    }
}

/// 池（C2 の一部）。ローカル座標で x∈[38,56], z∈[38,56]。
fn in_water(chunk: u64, xlocal: f64, zlocal: f64) -> bool {
    chunk == C2 && (38.0..=56.0).contains(&xlocal) && (38.0..=56.0).contains(&zlocal)
}

fn placements(chunk: u64) -> Vec<(u8, f64, f64)> {
    let mut v: Vec<(u8, f64, f64)> = Vec::new();
    match chunk {
        C1 => {
            // 村: 家・塔・木・岩・街灯・茂み
            for &(x, z) in &[
                (13.0, 13.0),
                (30.0, 11.0),
                (46.0, 15.0),
                (14.0, 47.0),
                (31.0, 46.0),
                (46.0, 48.0),
            ] {
                v.push((K_HOUSE, x, z));
            }
            for &(x, z) in &[(50.0, 39.0), (8.0, 39.0)] {
                v.push((K_TOWER, x, z));
            }
            for &(x, z) in &[
                (5.0, 6.0),
                (22.0, 5.0),
                (38.0, 6.0),
                (55.0, 8.0),
                (5.0, 24.0),
                (55.0, 23.0),
                (4.0, 35.0),
                (24.0, 38.0),
                (38.0, 38.0),
                (55.0, 42.0),
                (7.0, 56.0),
                (20.0, 55.0),
                (38.0, 56.0),
                (54.0, 55.0),
            ] {
                v.push((K_TREE, x, z));
            }
            for &(x, z) in &[(40.0, 22.0), (20.0, 40.0)] {
                v.push((K_ROCK, x, z));
            }
            for x in [8.0, 22.0, 38.0, 52.0] {
                v.push((K_LANTERN, x, 25.8));
                v.push((K_LANTERN, x, 34.2));
            }
            for &(x, z) in &[(18.0, 20.0), (42.0, 24.0), (10.0, 52.0), (50.0, 52.0)] {
                v.push((K_BUSH, x, z));
            }
        }
        C2 => {
            // 森と市場: 家・塔・木・クリスタル（池の周り）
            for &(x, z) in &[
                (13.0, 13.0),
                (29.0, 12.0),
                (12.0, 47.0),
                (26.0, 48.0),
            ] {
                v.push((K_HOUSE, x, z));
            }
            for &(x, z) in &[(49.0, 15.0), (8.0, 24.0)] {
                v.push((K_TOWER, x, z));
            }
            for &(x, z) in &[
                (5.0, 6.0),
                (21.0, 6.0),
                (37.0, 6.0),
                (53.0, 6.0),
                (5.0, 20.0),
                (22.0, 21.0),
                (54.0, 21.0),
                (4.0, 36.0),
                (20.0, 36.0),
                (30.0, 36.0),
                (18.0, 53.0),
                (30.0, 54.0),
                (5.0, 52.0),
            ] {
                v.push((K_TREE, x, z));
            }
            for &(x, z) in &[
                (34.0, 44.0),
                (35.0, 50.0),
                (48.0, 36.0),
                (36.0, 20.0),
            ] {
                v.push((K_CRYSTAL, x, z));
            }
            for &(x, z) in &[(42.0, 22.0), (16.0, 24.0)] {
                v.push((K_ROCK, x, z));
            }
            for x in [8.0, 20.0, 32.0, 44.0, 54.0] {
                v.push((K_LANTERN, x, 25.8));
                v.push((K_LANTERN, x, 34.2));
            }
            for &(x, z) in &[(6.0, 45.0), (36.0, 30.0), (24.0, 42.0), (52.0, 30.0)] {
                v.push((K_BUSH, x, z));
            }
        }
        C3 => {
            // 遺跡とクリスタルの山: 尖塔・水晶・岩・松
            v.push((K_SPIRE, 30.0, 13.0));
            v.push((K_TOWER, 11.0, 14.0));
            for &(x, z) in &[
                (8.0, 8.0),
                (12.0, 11.0),
                (48.0, 12.0),
                (52.0, 15.0),
                (8.0, 47.0),
                (12.0, 50.0),
                (46.0, 44.0),
                (50.0, 46.0),
                (54.0, 22.0),
                (54.0, 38.0),
                (30.0, 42.0),
            ] {
                v.push((K_CRYSTAL, x, z));
            }
            for &(x, z) in &[
                (4.0, 26.0),
                (20.0, 6.0),
                (54.0, 7.0),
                (44.0, 22.0),
                (4.0, 55.0),
                (20.0, 55.0),
                (54.0, 54.0),
                (34.0, 54.0),
            ] {
                v.push((K_PINE, x, z));
            }
            for &(x, z) in &[
                (24.0, 10.0),
                (38.0, 18.0),
                (8.0, 38.0),
                (36.0, 42.0),
                (52.0, 52.0),
                (20.0, 38.0),
            ] {
                v.push((K_ROCK, x, z));
            }
            for x in [10.0, 30.0, 50.0] {
                v.push((K_LANTERN, x, 25.8));
                v.push((K_LANTERN, x, 34.2));
            }
        }
        _ => {}
    }
    // 池の上の配置は避ける
    v.retain(|&(_, x, z)| !in_water(chunk, x, z));
    v
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
}

fn spawn_entity(
    w: &mut World,
    chunk: u64,
    seq: u64,
    kind: u8,
    xlocal: f64,
    zlocal: f64,
    vel: [f32; 3],
    inv_mass: f32,
) {
    let x0 = (chunk - 1) as f64 * CHUNK_W;
    let id = EntityId(make_id(chunk, seq, kind));
    let _ = w.spawn(
        id,
        Transform {
            position: [x0 + xlocal, 0.0, zlocal],
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
        Velocity {
            linear: vel,
            angular: [0.0; 3],
        },
        RigidBody {
            inverse_mass: inv_mass,
            friction: 0.0,
            restitution: 0.95,
        },
        0.5,
    );
}

fn build_chunk_world(chunk: u64) -> World {
    let mut w = World::new();
    let mut seq = 0u64;
    for (kind, x, z) in placements(chunk) {
        spawn_entity(&mut w, chunk, seq, kind, x, z, [0.0; 3], 0.0);
        seq += 1;
    }
    // 歩き回るキャラクター（実効的な物理は等速 + バウンド）
    let mut rng = Lcg(0x4D4D_4F00_0000_0001u64 ^ chunk.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let chars = match chunk {
        C1 => 8,
        C2 => 8,
        _ => 6,
    };
    for _ in 0..chars {
        let mut x = 8.0 + rng.f() * (CHUNK_W - 16.0);
        let mut z = 6.0 + rng.f() * 48.0;
        for _ in 0..8 {
            if !in_water(chunk, x, z) {
                break;
            }
            x = 8.0 + rng.f() * (CHUNK_W - 16.0);
            z = 6.0 + rng.f() * 34.0;
        }
        let ang = rng.range(0.0, std::f64::consts::TAU);
        let speed = rng.range(4.0, 7.0);
        spawn_entity(
            &mut w,
            chunk,
            seq,
            K_CHAR,
            x,
            z,
            [(ang.cos() * speed) as f32, 0.0, (ang.sin() * speed) as f32],
            1.0,
        );
        seq += 1;
    }
    w
}

// ===== クライアント受信状態とスナップショット =====

#[derive(Clone)]
struct ReceivedChunk {
    round: u64,
    count: u64,
    entities: Vec<(u128, [f32; 3])>,
    velocities: Vec<[f32; 3]>,
}

#[derive(Default)]
struct RecvState {
    chunks: HashMap<u64, ReceivedChunk>,
}

#[derive(Clone)]
pub struct ChunkHud {
    pub id: u64,
    pub owner: u8,
    pub min_x: f64,
    pub max_x: f64,
    pub distance: f64,
    pub tier: u8,
    pub recv_count: u64,
    pub last_round: u64,
    pub entities: usize,
}

#[derive(Clone, Default)]
pub struct MmoWorldSnap {
    pub step: usize,
    pub round: u64,
    pub entities: Vec<(u128, [f32; 3])>,
    /// entities と同じ長さ・順序の速度（キャラクターの向きに使う）
    pub velocities: Vec<[f32; 3]>,
    pub chunks: Vec<ChunkHud>,
    pub sent: [u64; 3],
    pub skipped: [u64; 3],
    pub bytes: [u64; 3],
    pub phase: String,
}

fn apply_snapshot(recv: &Arc<RwLock<RecvState>>, payload: ClientSnapshotPayload) {
    if DeliveryTier::from_u8(payload.tier).is_none() {
        return;
    }
    let entities: Vec<(u128, [f32; 3])> = payload
        .entities
        .iter()
        .map(|e| {
            (
                e.id.0,
                [
                    e.position[0] as f32,
                    e.position[1] as f32,
                    e.position[2] as f32,
                ],
            )
        })
        .collect();
    let velocities: Vec<[f32; 3]> = payload.entities.iter().map(|e| e.velocity).collect();
    let mut st = recv.write().unwrap();
    let count = st
        .chunks
        .get(&payload.chunk)
        .map(|c| c.count + 1)
        .unwrap_or(1);
    st.chunks.insert(
        payload.chunk,
        ReceivedChunk {
            round: payload.round,
            count,
            entities,
            velocities,
        },
    );
}

// ===== シミュレーション + 配信スレッド =====

pub fn spawn_mmo_world_thread(
    tick_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
    snap: Arc<RwLock<MmoWorldSnap>>,
    stop: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async move {
            let hb = Duration::from_millis(20);
            let dead = Duration::from_millis(500);
            let a = Node::start("127.0.0.1:0", vec![], hb, dead).await;
            let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], hb, dead).await;
            let start = Instant::now();
            loop {
                if a.alive_peers().await.contains(&b.my_id())
                    && b.alive_peers().await.contains(&a.my_id())
                {
                    break;
                }
                assert!(start.elapsed() < Duration::from_secs(5), "mesh timeout");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }

            for chunk in CHUNKS {
                let node = if owner_is_a(chunk) { &a } else { &b };
                let w = build_chunk_world(chunk);
                node.add_active_chunk(chunk, Chunk::new(w, [0.0; 3]), 1)
                    .await;
                node.set_bounds(chunk, bounds_of(chunk)).await;
            }

            let client = NodeId([0xCC; 32]);
            let mut stream_a = tokio::net::TcpStream::connect(a.addr()).await.unwrap();
            let mut stream_b = tokio::net::TcpStream::connect(b.addr()).await.unwrap();
            let vp_msg = Message::Viewpoint {
                source: client.0,
                payload: ViewpointPayload {
                    position: VIEWPOINT,
                },
            };
            krapition_cluster::transport::write_message(&mut stream_a, client.0, 0, 0, &vp_msg)
                .await
                .unwrap();
            krapition_cluster::transport::write_message(&mut stream_b, client.0, 0, 0, &vp_msg)
                .await
                .unwrap();
            loop {
                let ok = a.viewpoints().await.iter().any(|(id, _)| *id == client)
                    && b.viewpoints().await.iter().any(|(id, _)| *id == client);
                if ok {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }

            let recv = Arc::new(RwLock::new(RecvState::default()));
            for mut stream in [stream_a, stream_b] {
                let recv = recv.clone();
                tokio::spawn(async move {
                    loop {
                        match krapition_cluster::transport::read_message(&mut stream).await {
                            Ok(Message::ClientSnapshot { payload, .. }) => {
                                apply_snapshot(&recv, payload);
                            }
                            Ok(_) => {}
                            Err(_) => break,
                        }
                    }
                });
            }

            for round in 0..=3u64 {
                let _ = a.deliver_client_snapshots(round).await;
                let _ = b.deliver_client_snapshots(round).await;
            }
            for _ in 0..200 {
                if recv.read().unwrap().chunks.len() == 3 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }

            let mut tick_rx = tick_rx;
            let mut t = 0.0f64;
            let mut step = 0usize;
            let mut round = 3u64;

            loop {
                if tick_rx.recv().await.is_none() || stop.load(Ordering::Relaxed) {
                    break;
                }
                t += DT;
                step += 1;
                round += 1;

                let n = CHUNKS.len();
                let off = step % n;
                for k in 0..n {
                    let c = CHUNKS[(off + k) % n];
                    let node = if owner_is_a(c) { &a } else { &b };
                    let _ = node.step_chunk_until(c, t).await;
                    let ib = inner_bounds(c);
                    let _ = node
                        .with_world_mut(c, move |w| {
                            w.confine_box(ib.min, ib.max, 0.95, 0.0);
                        })
                        .await;
                }

                let _ = a.deliver_client_snapshots(round).await;
                let _ = b.deliver_client_snapshots(round).await;

                let due: Vec<u64> = CHUNKS
                    .iter()
                    .copied()
                    .filter(|&c| send_due(tier_of(c), round, c))
                    .collect();
                for _ in 0..50 {
                    let ok = {
                        let st = recv.read().unwrap();
                        due.iter()
                            .all(|c| st.chunks.get(c).map(|r| r.round >= round).unwrap_or(false))
                    };
                    if ok {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }

                let sa = a.delivery_stats();
                let sb = b.delivery_stats();
                let mut sent = [0u64; 3];
                let mut skipped = [0u64; 3];
                let mut bytes = [0u64; 3];
                for i in 0..3 {
                    sent[i] = sa.sent[i] + sb.sent[i];
                    skipped[i] = sa.skipped[i] + sb.skipped[i];
                    bytes[i] = sa.bytes[i] + sb.bytes[i];
                }
                let (entities, velocities, chunks) = {
                    let st = recv.read().unwrap();
                    let mut all = Vec::new();
                    let mut all_vel = Vec::new();
                    for r in st.chunks.values() {
                        all.extend_from_slice(&r.entities);
                        all_vel.extend_from_slice(&r.velocities);
                    }
                    let chunks = CHUNKS
                        .iter()
                        .map(|&c| {
                            let b = bounds_of(c);
                            let dist = distance_to_bounds(VIEWPOINT, &b);
                            let tier = tier_for_distance(dist);
                            let r = st.chunks.get(&c);
                            ChunkHud {
                                id: c,
                                owner: if owner_is_a(c) { 0 } else { 1 },
                                min_x: b.min[0],
                                max_x: b.max[0],
                                distance: dist,
                                tier: tier as u8,
                                recv_count: r.map(|x| x.count).unwrap_or(0),
                                last_round: r.map(|x| x.round).unwrap_or(0),
                                entities: r.map(|x| x.entities.len()).unwrap_or(0),
                            }
                        })
                        .collect();
                    (all, all_vel, chunks)
                };
                *snap.write().unwrap() = MmoWorldSnap {
                    step,
                    round,
                    entities,
                    velocities,
                    chunks,
                    sent,
                    skipped,
                    bytes,
                    phase: "視点 [15,12,30] — 近傍は滑らか、遠方はモデルも間引かれる"
                        .to_string(),
                };
            }
            a.shutdown().await;
            b.shutdown().await;
        });
    })
}

// ===== モデル射出（ID の種別から複数メッシュを組み立てる） =====

const WALLS: [[f32; 3]; 4] = [
    [0.85, 0.78, 0.66],
    [0.78, 0.64, 0.48],
    [0.88, 0.82, 0.74],
    [0.72, 0.62, 0.52],
];
const ROOFS: [[f32; 3]; 4] = [
    [0.72, 0.25, 0.20],
    [0.24, 0.40, 0.66],
    [0.55, 0.30, 0.22],
    [0.30, 0.52, 0.36],
];
const LEAVES: [[f32; 3]; 4] = [
    [0.20, 0.52, 0.25],
    [0.26, 0.60, 0.28],
    [0.16, 0.44, 0.22],
    [0.34, 0.62, 0.30],
];
const CRYSTALS: [[f32; 3]; 4] = [
    [0.30, 0.85, 0.95],
    [0.75, 0.45, 1.0],
    [1.0, 0.45, 0.85],
    [0.55, 0.95, 0.85],
];
const CHAR_COLORS: [[f32; 3]; 8] = [
    [0.90, 0.27, 0.25],
    [0.20, 0.52, 0.90],
    [0.95, 0.65, 0.15],
    [0.25, 0.75, 0.35],
    [0.70, 0.35, 0.90],
    [0.90, 0.40, 0.70],
    [0.20, 0.75, 0.75],
    [0.90, 0.85, 0.25],
];

fn yaw_quat(yaw: f32) -> [f32; 4] {
    [
        0.0,
        (yaw * 0.5).sin(),
        0.0,
        (yaw * 0.5).cos(),
    ]
}

/// ローカルオフセット（yaw 回転）を base に足す。
fn rot_off(base: [f32; 3], yaw: f32, local: [f32; 3]) -> [f32; 3] {
    let (s, c) = (yaw.sin(), yaw.cos());
    [
        base[0] + local[0] * c + local[2] * s,
        base[1] + local[1],
        base[2] - local[0] * s + local[2] * c,
    ]
}

fn push_mesh(
    by_mesh: &mut [Vec<MeshInstance>],
    mesh: usize,
    pos: [f32; 3],
    scale: [f32; 3],
    color: [f32; 3],
    yaw: f32,
) {
    let mut inst = MeshInstance::new(pos, scale, [color[0], color[1], color[2], 1.0]);
    inst.rot = yaw_quat(yaw);
    by_mesh[mesh].push(inst);
}

fn emit_entity(by_mesh: &mut [Vec<MeshInstance>], id: u128, pos: [f32; 3]) {
    let kind = id_kind(id);
    let var = id_variant(id);
    let yaw = entity_yaw(id);
    let base = [pos[0], pos[1] + 0.04, pos[2]];
    let h = (id as u32) ^ ((id >> 32) as u32).wrapping_mul(0x9E37_79B1);
    let sv = 0.85 + ((h >> 8) % 41) as f32 / 40.0 * 0.4;

    match kind {
        K_HOUSE => {
            let wall = WALLS[(var as usize) % WALLS.len()];
            let roof = ROOFS[((var >> 2) as usize) % ROOFS.len()];
            let w = 8.0 * sv;
            let hgt = 5.0 * sv;
            let d = 6.0 * sv;
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [0.0, 0.0, 0.0]),
                [w, hgt, d],
                wall,
                yaw,
            );
            push_mesh(
                by_mesh,
                M_PYRAMID,
                rot_off(base, yaw, [0.0, hgt, 0.0]),
                [w * 1.14, 3.2 * sv, d * 1.14],
                roof,
                yaw,
            );
            // 扉と煙突
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [0.0, 0.0, d * 0.5 + 0.06]),
                [1.6 * sv, 2.2 * sv, 0.2],
                [0.26, 0.16, 0.10],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [w * 0.28, hgt + 1.5 * sv, -d * 0.15]),
                [0.8 * sv, 2.0 * sv, 0.8 * sv],
                [0.42, 0.38, 0.36],
                yaw,
            );
        }
        K_TREE => {
            let leaf = LEAVES[(var as usize) % LEAVES.len()];
            push_mesh(
                by_mesh,
                M_CYL,
                base,
                [0.85 * sv, 3.1 * sv, 0.85 * sv],
                [0.38, 0.25, 0.14],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [0.0, 5.2 * sv, 0.0]),
                [5.0 * sv, 4.6 * sv, 5.0 * sv],
                leaf,
                yaw,
            );
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [0.9 * sv, 6.6 * sv, -0.4 * sv]),
                [3.0 * sv, 2.8 * sv, 3.0 * sv],
                [leaf[0] * 1.15, leaf[1] * 1.15, leaf[2] * 1.1],
                yaw + 0.4,
            );
        }
        K_PINE => {
            let leaf = LEAVES[((var as usize) + 2) % LEAVES.len()];
            push_mesh(
                by_mesh,
                M_CYL,
                base,
                [0.75 * sv, 2.4 * sv, 0.75 * sv],
                [0.34, 0.22, 0.13],
                yaw,
            );
            for (i, (r, h, y)) in [(4.8, 3.6, 2.0), (3.8, 3.2, 4.0), (2.7, 2.8, 5.8)]
                .into_iter()
                .enumerate()
            {
                let scale = 1.0 - i as f32 * 0.04;
                push_mesh(
                    by_mesh,
                    M_CONE,
                    rot_off(base, yaw, [0.0, y * sv, 0.0]),
                    [r * sv, h * sv * scale, r * sv],
                    leaf,
                    yaw,
                );
            }
        }
        K_TOWER => {
            let roof = ROOFS[(var as usize) % ROOFS.len()];
            push_mesh(
                by_mesh,
                M_CYL,
                base,
                [4.4 * sv, 8.4 * sv, 4.4 * sv],
                [0.55, 0.52, 0.48],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [0.0, 8.4 * sv, 0.0]),
                [5.6 * sv, 1.1 * sv, 5.6 * sv],
                [0.62, 0.60, 0.56],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_PYRAMID,
                rot_off(base, yaw, [0.0, 9.5 * sv, 0.0]),
                [6.2 * sv, 4.4 * sv, 6.2 * sv],
                roof,
                yaw,
            );
            // 旗
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [0.0, 13.4 * sv, 0.0]),
                [0.25, 2.0, 0.25],
                [0.2, 0.15, 0.1],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [0.8 * sv, 14.4 * sv, 0.0]),
                [1.4 * sv, 0.8 * sv, 0.15],
                [0.95, 0.25, 0.2],
                yaw,
            );
        }
        K_SPIRE => {
            push_mesh(
                by_mesh,
                M_CYL,
                base,
                [6.4 * sv, 16.0 * sv, 6.4 * sv],
                [0.30, 0.30, 0.38],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_PYRAMID,
                rot_off(base, yaw, [0.0, 16.0 * sv, 0.0]),
                [8.0 * sv, 6.8 * sv, 8.0 * sv],
                [0.24, 0.18, 0.36],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [0.0, 23.8 * sv, 0.0]),
                [2.4 * sv, 3.8 * sv, 2.4 * sv],
                CRYSTALS[(var as usize) % CRYSTALS.len()],
                yaw,
            );
        }
        K_CRYSTAL => {
            let col = CRYSTALS[(var as usize) % CRYSTALS.len()];
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [0.0, 2.1 * sv, 0.0]),
                [1.6 * sv, 4.4 * sv, 1.6 * sv],
                col,
                yaw + 0.25,
            );
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [1.1 * sv, 1.2 * sv, 0.4 * sv]),
                [0.9 * sv, 2.4 * sv, 0.9 * sv],
                [col[0] * 1.15, col[1] * 1.1, col[2] * 1.15],
                yaw - 0.35,
            );
        }
        K_ROCK => {
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [0.0, 1.15 * sv, 0.0]),
                [3.6 * sv, 2.5 * sv, 2.8 * sv],
                [0.46, 0.46, 0.50],
                yaw + 0.2,
            );
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [1.7 * sv, 0.6 * sv, 0.6 * sv]),
                [1.6 * sv, 1.2 * sv, 1.4 * sv],
                [0.40, 0.40, 0.44],
                yaw - 0.5,
            );
        }
        K_CHAR => {
            let col = CHAR_COLORS[(var as usize) % CHAR_COLORS.len()];
            let s = 1.35 + ((h >> 4) % 3) as f32 * 0.12;
            let skin = [0.95, 0.78, 0.62];
            let dark = [0.22, 0.18, 0.22];
            // 脚
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [-0.36 * s, 0.0, 0.0]),
                [0.42 * s, 0.85 * s, 0.5 * s],
                dark,
                yaw,
            );
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [0.36 * s, 0.0, 0.0]),
                [0.42 * s, 0.85 * s, 0.5 * s],
                dark,
                yaw,
            );
            // 胴体
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [0.0, 0.8 * s, 0.0]),
                [1.25 * s, 1.3 * s, 0.85 * s],
                col,
                yaw,
            );
            // 頭
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [0.0, 2.68 * s, 0.0]),
                [1.1 * s, 1.1 * s, 1.1 * s],
                skin,
                yaw,
            );
            // 帽子
            push_mesh(
                by_mesh,
                M_CONE,
                rot_off(base, yaw, [0.0, 3.05 * s, 0.0]),
                [1.45 * s, 1.15 * s, 1.45 * s],
                [col[0] * 0.85, col[1] * 0.85, col[2] * 0.9],
                yaw,
            );
        }
        K_LANTERN => {
            push_mesh(
                by_mesh,
                M_CUBE,
                base,
                [0.45, 2.8, 0.45],
                [0.30, 0.22, 0.16],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_CUBE,
                rot_off(base, yaw, [0.0, 2.8, 0.0]),
                [0.78, 0.78, 0.78],
                [1.0, 0.86, 0.45],
                yaw,
            );
            push_mesh(
                by_mesh,
                M_PYRAMID,
                rot_off(base, yaw, [0.0, 3.58, 0.0]),
                [1.15, 0.75, 1.15],
                [0.34, 0.24, 0.16],
                yaw,
            );
        }
        K_BUSH => {
            let leaf = LEAVES[(var as usize) % LEAVES.len()];
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [0.0, 0.9 * sv, 0.0]),
                [2.4 * sv, 1.7 * sv, 2.4 * sv],
                leaf,
                yaw,
            );
            push_mesh(
                by_mesh,
                M_OCT,
                rot_off(base, yaw, [0.9 * sv, 0.65 * sv, 0.4 * sv]),
                [1.4 * sv, 1.1 * sv, 1.4 * sv],
                [leaf[0] * 1.12, leaf[1] * 1.12, leaf[2] * 1.08],
                yaw + 0.6,
            );
        }
        _ => {}
    }
}

/// 地形（地面スラブ・道・池・山）をクライアント側で描く。
fn add_terrain(by_mesh: &mut [Vec<MeshInstance>]) {
    let ground_cols = [
        [0.30, 0.50, 0.27],
        [0.28, 0.46, 0.29],
        [0.30, 0.36, 0.27],
    ];
    for (i, &chunk) in CHUNKS.iter().enumerate() {
        let x0 = (chunk - 1) as f32 * CHUNK_W as f32;
        push_mesh(
            by_mesh,
            M_CUBE,
            [x0 + 30.0, -1.0, 30.0],
            [60.0, 1.0, 60.0],
            ground_cols[i],
            0.0,
        );
    }
    // 道（x 方向に貫通）
    push_mesh(
        by_mesh,
        M_CUBE,
        [90.0, 0.0, 30.0],
        [180.0, 0.06, 5.2],
        [0.55, 0.47, 0.35],
        0.0,
    );
    // C2 の池
    push_mesh(
        by_mesh,
        M_CUBE,
        [60.0 + 47.0, 0.0, 47.0],
        [18.0, 0.08, 18.0],
        [0.14, 0.44, 0.72],
        0.0,
    );
    // C3 奥の山（大きな山 + 雪帽子、小さな山）
    push_mesh(
        by_mesh,
        M_PYRAMID,
        [120.0 + 44.0, 0.0, 9.0],
        [34.0, 26.0, 34.0],
        [0.36, 0.40, 0.46],
        0.0,
    );
    push_mesh(
        by_mesh,
        M_PYRAMID,
        [120.0 + 44.0, 17.5, 9.0],
        [11.5, 8.5, 11.5],
        [0.90, 0.92, 0.96],
        0.0,
    );
    push_mesh(
        by_mesh,
        M_PYRAMID,
        [120.0 + 12.0, 0.0, 9.0],
        [22.0, 16.0, 22.0],
        [0.38, 0.41, 0.45],
        0.0,
    );
    push_mesh(
        by_mesh,
        M_PYRAMID,
        [120.0 + 12.0, 10.8, 9.0],
        [7.5, 5.4, 7.5],
        [0.90, 0.92, 0.96],
        0.0,
    );
}

pub fn build_by_mesh(
    mesh_len: usize,
    entities: &[(u128, [f32; 3])],
    frustum: &Frustum,
) -> Vec<Vec<MeshInstance>> {
    let mut by_mesh: Vec<Vec<MeshInstance>> = vec![Vec::new(); mesh_len];
    add_terrain(&mut by_mesh);
    for &(id, pos) in entities {
        // 粗い視錐台カリング（エンティティ全体は原点の位置で判定）
        if !frustum.sphere_visible(Vec3::new(pos[0], pos[1] + 6.0, pos[2]), 14.0) {
            continue;
        }
        emit_entity(&mut by_mesh, id, pos);
    }
    by_mesh
}

/// クライアント HUD とワールド上のラベルを描く（撮影・ウィンドウ共通）。
pub fn draw_overlay(
    ctx: &egui::Context,
    screen_w: u32,
    screen_h: u32,
    ppp: f32,
    vp: &glam::Mat4,
    snap: &MmoWorldSnap,
    sim_time: f64,
    gpu: &str,
    interactive: bool,
    cam_info: Option<&str>,
) {
    let logical_w = screen_w as f32 / ppp;
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("mmo_world_labels"),
    ));
    for c in &snap.chunks {
        let tier = DeliveryTier::from_u8(c.tier).unwrap_or(DeliveryTier::Near);
        let cx = ((c.min_x + c.max_x) / 2.0) as f32;
        if let Some(q) = crate::room_project(
            vp,
            [cx, 0.0, 64.0],
            screen_w as f32,
            screen_h as f32,
            ppp,
        ) {
            painter.text(
                q,
                egui::Align2::CENTER_TOP,
                format!("C{} {}", c.id, tier.name()),
                egui::FontId::proportional(19.0),
                tier_color(tier),
            );
        }
    }
    if let Some(q) = crate::room_project(
        vp,
        [VIEWPOINT[0] as f32, 9.0, VIEWPOINT[2] as f32],
        screen_w as f32,
        screen_h as f32,
        ppp,
    ) {
        let col = egui::Color32::from_rgb(255, 255, 255);
        painter.circle_stroke(q, 11.0, egui::Stroke::new(2.0_f32, col));
        painter.line_segment(
            [q + egui::vec2(-16.0, 0.0), q + egui::vec2(16.0, 0.0)],
            egui::Stroke::new(1.0_f32, col),
        );
        painter.line_segment(
            [q + egui::vec2(0.0, -16.0), q + egui::vec2(0.0, 16.0)],
            egui::Stroke::new(1.0_f32, col),
        );
        painter.text(
            q + egui::vec2(15.0, -15.0),
            egui::Align2::LEFT_BOTTOM,
            "視点",
            egui::FontId::proportional(16.0),
            col,
        );
    }

    let own = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("mmo_world_own"),
    ));
    own.text(
        egui::pos2(logical_w - 8.0, 18.0),
        egui::Align2::RIGHT_TOP,
        "ノードA: C1, C2",
        egui::FontId::proportional(17.0),
        egui::Color32::from_rgb(255, 176, 92),
    );
    own.text(
        egui::pos2(logical_w - 8.0, 42.0),
        egui::Align2::RIGHT_TOP,
        "ノードB: C3",
        egui::FontId::proportional(17.0),
        egui::Color32::from_rgb(120, 196, 255),
    );

    egui::Window::new("MMO world — モデル表示と near/mid/far クライアント配信")
        .fixed_pos(egui::pos2(16.0, 16.0))
        .show(ctx, |ui| {
            ui.label(format!(
                "round {} / step {} / sim {:.2}s   視点 ({:.0}, {:.0}, {:.0})",
                snap.round, snap.step, sim_time, VIEWPOINT[0], VIEWPOINT[1], VIEWPOINT[2]
            ));
            if let Some(cam) = cam_info {
                ui.label(cam);
            }
            ui.separator();
            for c in &snap.chunks {
                let tier = DeliveryTier::from_u8(c.tier).unwrap_or(DeliveryTier::Near);
                let owner = if c.owner == 0 { "A" } else { "B" };
                ui.horizontal(|ui| {
                    ui.colored_label(tier_color(tier), format!("C{} [{owner}]", c.id));
                    ui.label(format!("距離 {:.0}m", c.distance));
                    ui.colored_label(
                        tier_color(tier),
                        format!("{}（{}）", tier.name(), tier_rate(tier)),
                    );
                    ui.label(format!(
                        "最終 R{} / 受信 {}回 / {} e",
                        c.last_round, c.recv_count, c.entities
                    ));
                });
            }
            ui.separator();
            for tier in [DeliveryTier::Near, DeliveryTier::Mid, DeliveryTier::Far] {
                let i = tier.index();
                ui.colored_label(
                    tier_color(tier),
                    format!(
                        "{:<4} 送信 {:<4} 間引き {:<4} {:>7.1} KB",
                        tier.name(),
                        snap.sent[i],
                        snap.skipped[i],
                        snap.bytes[i] as f64 / 1000.0
                    ),
                );
            }
            ui.separator();
            ui.label(format!("状態: {}", snap.phase));
            if interactive {
                ui.separator();
                ui.label("カメラ: 左ドラッグ 回転 / ホイール ズーム");
                ui.label("        W/A/S/D 移動 / Q 下へ / E 上へ");
            } else {
                ui.label("描画 = 実 TCP クライアントが受信した最新スナップショット（人物はサーバで歩行）");
                ui.label("緑=near は滑らか / 黄=mid は 1/3 / 赤=far は 1/10 で人物の更新が粗い");
                ui.label("モデル種別はエンティティ ID の下位 8bit（家/木/塔/水晶/人物など）");
            }
            ui.label(format!("GPU: {gpu}"));
        });
}

// ===== 自動カメラツアー（撮影用） =====

/// 4 秒区間のキーフレーム: [target x, y, z, yaw, pitch, dist]
const TOUR_KEYS: [[f32; 6]; 7] = [
    [90.0, 7.0, 30.0, -0.40, 0.34, 165.0],
    [70.0, 6.0, 30.0, -0.05, 0.33, 130.0],
    [30.0, 5.0, 28.0, 0.35, 0.30, 58.0],
    [32.0, 5.0, 29.0, -0.55, 0.32, 50.0],
    [88.0, 5.0, 31.0, 0.05, 0.30, 55.0],
    [146.0, 10.0, 22.0, 0.30, 0.26, 75.0],
    [90.0, 8.0, 30.0, 0.50, 0.44, 175.0],
];

fn catmull(p0: f32, p1: f32, p2: f32, p3: f32, u: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
}

/// 自動カメラツアー（KRAPITION_MMO_TOUR=1）: 24 秒で全景 → 村 →
/// 村周回 → 森/池 → 遺跡/山 → 俯瞰へ。`yaw=0` で +z から -z を見る。
pub fn tour_camera(t: f64, aspect: f32) -> Camera {
    let seg_len = 4.0f32;
    let n = TOUR_KEYS.len();
    let tt = (t as f32).clamp(0.0, seg_len * (n - 1) as f32);
    let seg = ((tt / seg_len).floor() as usize).min(n - 2);
    let u = (tt - seg as f32 * seg_len) / seg_len;
    let i0 = seg.saturating_sub(1);
    let i1 = seg;
    let i2 = seg + 1;
    let i3 = (seg + 2).min(n - 1);
    let mut v = [0.0f32; 6];
    for j in 0..6 {
        v[j] = catmull(
            TOUR_KEYS[i0][j],
            TOUR_KEYS[i1][j],
            TOUR_KEYS[i2][j],
            TOUR_KEYS[i3][j],
            u,
        );
    }
    let target = Vec3::new(v[0], v[1], v[2]);
    let yaw = v[3];
    let pitch = v[4].clamp(0.08, 1.3);
    let dist = v[5].max(10.0);
    let cp = pitch.cos();
    let eye = target + Vec3::new(cp * yaw.sin(), pitch.sin(), cp * yaw.cos()) * dist;
    Camera {
        eye,
        target,
        up: Vec3::Y,
        fov_y_rad: 0.88,
        aspect,
        near: 0.1,
        far: 1200.0,
    }
}

/// カメラ情報の HUD 文字列。
pub fn cam_info(camera: &Camera) -> String {
    let dist = (camera.eye - camera.target).length();
    format!(
        "カメラ 注視点 ({:.0}, {:.0}, {:.0}) / 距離 {:.0}m / 高さ {:.0}",
        camera.target.x, camera.target.y, camera.target.z, dist, camera.eye.y
    )
}

// ===== 画面なし撮影 =====


pub fn run_capture_mmo_world(dir: &str, frames: usize) -> Result<(), Box<dyn std::error::Error>> {
    let (cw, ch) = std::env::var("KRAPITION_CAPTURE_SIZE")
        .ok()
        .and_then(|v| {
            let mut it = v.split('x');
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        })
        .unwrap_or((1280u32, 720u32));
    let ppp = cw as f32 / 1280.0;
    std::fs::create_dir_all(dir)?;
    let mset = mesh_set();
    pollster::block_on(async move {
        let mut r = OffscreenRenderer::new(cw, ch).await.expect("offscreen renderer");
        r.upload_meshes(&mset);
        let egui_ctx = Renderer::egui_context();
        let target = Vec3::new(90.0, 6.0, 32.0);
        let tour = std::env::var("KRAPITION_MMO_TOUR")
            .map(|v| v == "1")
            .unwrap_or(false);
        let make_camera = |sway: f32| -> Camera {
            let eye =
                target + Vec3::new(sway.sin() * 140.0, 50.0, sway.cos() * 140.0);
            Camera {
                eye,
                target,
                up: Vec3::Y,
                fov_y_rad: 0.88,
                aspect: cw as f32 / ch as f32,
                near: 0.1,
                far: 1200.0,
            }
        };
        let snap = Arc::new(RwLock::new(MmoWorldSnap::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_mmo_world_thread(tick_rx, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        const WARMUP: u64 = 2;
        let mut rendered = 0u64;
        let mut frames_done = 0u64;
        let mut sim_time = 0f64;
        let _ = tick_tx.send(());
        while snap.read().unwrap().step < 1 {
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut expect = 1usize;
        let start = Instant::now();
        while frames_done < frames as u64 {
            while snap.read().unwrap().step < expect {
                std::thread::sleep(Duration::from_millis(1));
            }
            sim_time = expect as f64 / 30.0;
            let s = snap.read().unwrap().clone();
            let camera = if tour {
                tour_camera(sim_time, cw as f32 / ch as f32)
            } else {
                make_camera((sim_time * 0.55).sin() as f32 * 0.07)
            };
            let cam_line = if tour {
                Some(cam_info(&camera))
            } else {
                None
            };
            let frustum = Frustum::from_view_proj(camera.view_proj());
            let by_mesh = build_by_mesh(mset.len(), &s.entities, &frustum);
            let vp = camera.view_proj();
            let fwd = (camera.target - camera.eye).normalize();
            let right = fwd.cross(camera.up).normalize();
            let up = right.cross(fwd).normalize();
            let cols = vp.to_cols_array_2d();
            let gpu_v = r.adapter_name().to_string();
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(cw as f32 / ppp, ch as f32 / ppp),
                )),
                time: Some(sim_time),
                ..Default::default()
            };
            let full_output = egui_ctx.run(raw_input, |ctx| {
                draw_overlay(
                    ctx,
                    cw,
                    ch,
                    ppp,
                    &vp,
                    &s,
                    sim_time,
                    &gpu_v,
                    false,
                    cam_line.as_deref(),
                );
            });
            let paint_jobs = egui_ctx.tessellate(full_output.shapes, ppp);
            let frame = EguiFrame {
                jobs: &paint_jobs,
                textures_delta: &full_output.textures_delta,
                screen: egui_wgpu::ScreenDescriptor {
                    size_in_pixels: [cw, ch],
                    pixels_per_point: ppp,
                },
            };
            let bytes = r.render(
                cols,
                right.to_array(),
                up.to_array(),
                &[],
                &by_mesh,
                Some(frame),
            )?;
            use std::io::Write;
            rendered += 1;
            if rendered > WARMUP {
                file.write_all(&bytes)?;
                frames_done += 1;
            }
            expect += 1;
            let _ = tick_tx.send(());
            let target_frame = start + Duration::from_secs_f64(rendered as f64 / 30.0);
            let now = Instant::now();
            if now < target_frame {
                std::thread::sleep(target_frame - now);
            }
        }
        stop.store(true, Ordering::Relaxed);
        drop(tick_tx);
        let _ = handle.join();
        println!(
            "capture done: {frames} frames in {:.1}s -> {dir}/capture.bgra (sim {:.1}s)",
            start.elapsed().as_secs_f64(),
            sim_time
        );
        Ok(())
    })
}
