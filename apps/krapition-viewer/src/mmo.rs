//! MMO クライアント配信デモ: 3 チャンク / 2 ノード + 実 TCP クライアント。
//!
//! クライアントは視点 `[45, 30, 30]` を両ノードへ送り、ノード A（C1, C2）と
//! ノード B（C3）が `Node::deliver_client_snapshots` で `ClientSnapshot` を返す。
//! 視点からの距離で
//!   - C1: 0m   → near（毎ラウンド）
//!   - C2: 45m  → mid（3 ラウンドに 1 回）
//!   - C3: 135m → far（10 ラウンドに 1 回）
//! に分類される。描画はサーバのワールドではなく **クライアントが受信した最新の
//! スナップショット** を使うので、mid/far の点が間引かれて粗く動くのが見える。
//!
//! 撮影: `KRAPITION_MMO=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=480`

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use glam::Vec3;
use krapition_cluster::delivery::{distance_to_bounds, send_due, tier_for_distance, DeliveryTier};
use krapition_cluster::node_id::NodeId;
use krapition_cluster::Node;
use krapition_ecs::World;
use krapition_generator::{ParticleSpec, generate_particles, populate};
use krapition_physics::{Chunk, detect_collisions, resolve_contacts};
use krapition_protocol::{ClientSnapshotPayload, Message, ViewpointPayload};
use krapition_region::Bounds;
use krapition_renderer::gpu::{EguiFrame, Renderer};
use krapition_renderer::{Camera, Frustum, Instance, OffscreenRenderer};

const C1: u64 = 1;
const C2: u64 = 2;
const C3: u64 = 3;
const CHUNKS: [u64; 3] = [C1, C2, C3];
const PER_CHUNK: usize = 1500;
const DT: f64 = 1.0 / 60.0;
/// クライアントの視点（固定）。C1 の中、C2 まで 45m、C3 まで 135m。
const VIEWPOINT: [f64; 3] = [45.0, 30.0, 30.0];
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

fn owner_is_a(chunk: u64) -> bool {
    chunk == C1 || chunk == C2
}

fn tier_of(chunk: u64) -> DeliveryTier {
    tier_for_distance(distance_to_bounds(VIEWPOINT, &bounds_of(chunk)))
}

fn tier_color(tier: DeliveryTier) -> egui::Color32 {
    match tier {
        DeliveryTier::Near => egui::Color32::from_rgb(120, 255, 160),
        DeliveryTier::Mid => egui::Color32::from_rgb(255, 215, 90),
        DeliveryTier::Far => egui::Color32::from_rgb(255, 110, 110),
    }
}

fn tier_rate(tier: DeliveryTier) -> &'static str {
    match tier {
        DeliveryTier::Near => "毎回",
        DeliveryTier::Mid => "1/3",
        DeliveryTier::Far => "1/10",
    }
}

// ===== クライアント受信状態とスナップショット =====

#[derive(Clone)]
struct ReceivedChunk {
    tier: DeliveryTier,
    round: u64,
    count: u64,
    positions: Vec<[f32; 3]>,
}

#[derive(Default)]
struct RecvState {
    chunks: HashMap<u64, ReceivedChunk>,
}

#[derive(Clone)]
pub struct ChunkHud {
    pub id: u64,
    /// 0 = A（橙） / 1 = B（青）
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
pub struct MmoSnap {
    pub step: usize,
    pub round: u64,
    pub near: Vec<[f32; 3]>,
    pub mid: Vec<[f32; 3]>,
    pub far: Vec<[f32; 3]>,
    pub chunks: Vec<ChunkHud>,
    pub sent: [u64; 3],
    pub skipped: [u64; 3],
    pub bytes: [u64; 3],
    pub phase: String,
}

fn apply_snapshot(recv: &Arc<RwLock<RecvState>>, payload: ClientSnapshotPayload) {
    let Some(tier) = DeliveryTier::from_u8(payload.tier) else {
        return;
    };
    let positions: Vec<[f32; 3]> = payload
        .entities
        .iter()
        .map(|e| [e.position[0] as f32, e.position[1] as f32, e.position[2] as f32])
        .collect();
    let mut st = recv.write().unwrap();
    let count = st
        .chunks
        .get(&payload.chunk)
        .map(|c| c.count + 1)
        .unwrap_or(1);
    st.chunks.insert(
        payload.chunk,
        ReceivedChunk {
            tier,
            round: payload.round,
            count,
            positions,
        },
    );
}

// ===== シミュレーション + 配信スレッド =====

pub fn spawn_mmo_thread(
    tick_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
    snap: Arc<RwLock<MmoSnap>>,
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

            // チャンクを配置: A = C1 + C2、B = C3
            for chunk in CHUNKS {
                let bnd = bounds_of(chunk);
                let s = slab_of(&bnd);
                let mut w = World::new();
                let min = [s.min[0] + 1.0, s.min[1] + 1.0, s.min[2] + 1.0];
                let max = [s.max[0] - 1.0, s.max[1] - 1.0, s.max[2] - 1.0];
                populate(
                    &mut w,
                    &generate_particles(
                        0x4D4D_0000_0000_0001u64 + chunk,
                        &ParticleSpec {
                            count: PER_CHUNK,
                            bounds: (min, max),
                            speed: (2.0, 6.0),
                            radius: 0.5,
                            mass: 1.0,
                            restitution: 0.95,
                        },
                    ),
                );
                let node = if owner_is_a(chunk) { &a } else { &b };
                node.add_active_chunk(chunk, Chunk::new(w, [0.0; 3]), 1)
                    .await;
                node.set_bounds(chunk, bnd).await;
            }

            // 実 TCP クライアント（同一クライアントが両ノードへ接続して視点を送る）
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

            // 最初の数ラウンドを流し、far の初回スナップショットまで受信してから
            // 撮影ループへ入る（先頭フレームが空にならないように）。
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

                // 3 チャンクを物理更新（描画はサーバ状態ではなく受信スナップショット）
                let n = CHUNKS.len();
                let off = step % n;
                for k in 0..n {
                    let c = CHUNKS[(off + k) % n];
                    let node = if owner_is_a(c) { &a } else { &b };
                    let _ = node.step_chunk_until(c, t).await;
                    let slab = slab_of(&bounds_of(c));
                    let _ = node
                        .with_world_mut(c, move |w| {
                            let cs = detect_collisions(w, 2.5);
                            resolve_contacts(w, &cs);
                            w.confine_box(slab.min, slab.max, 0.90, 0.0);
                        })
                        .await;
                    let _ = node.sync_round(c, 5.0).await;
                }

                // クライアント配信: 距離帯に応じて near 毎回 / mid 1/3 / far 1/10
                let _ = a.deliver_client_snapshots(round).await;
                let _ = b.deliver_client_snapshots(round).await;

                // このラウンドで送られるはずのチャンクの受信を待つ（最大50ms）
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
                let (near, mid, far, chunks) = {
                    let st = recv.read().unwrap();
                    let mut buckets: [Vec<[f32; 3]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                    for r in st.chunks.values() {
                        buckets[r.tier.index()].extend_from_slice(&r.positions);
                    }
                    let mut it = buckets.into_iter();
                    let near = it.next().unwrap();
                    let mid = it.next().unwrap();
                    let far = it.next().unwrap();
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
                                entities: r.map(|x| x.positions.len()).unwrap_or(0),
                            }
                        })
                        .collect();
                    (near, mid, far, chunks)
                };
                *snap.write().unwrap() = MmoSnap {
                    step,
                    round,
                    near,
                    mid,
                    far,
                    chunks,
                    sent,
                    skipped,
                    bytes,
                    phase: "視点固定 [45,30,30] — 近傍ほど密に、遠方は粗く配信".to_string(),
                };
            }
            a.shutdown().await;
            b.shutdown().await;
        });
    })
}

// ===== 描画用インスタンス（帯域色） =====

fn pack_tier_instances(
    near: &[[f32; 3]],
    mid: &[[f32; 3]],
    far: &[[f32; 3]],
    camera: &Camera,
    max_each: usize,
    escale: f32,
) -> Vec<Instance> {
    let frustum = Frustum::from_view_proj(camera.view_proj());
    let eye = camera.eye;
    let cols: [[f32; 3]; 3] = [
        [0.35, 1.0, 0.55],  // near: 緑
        [1.0, 0.84, 0.30], // mid: 黄
        [1.0, 0.35, 0.35], // far: 赤
    ];
    let mut items: Vec<(f32, Instance, usize)> = Vec::new();
    for (ti, pts) in [near, mid, far].into_iter().enumerate() {
        for p in pts {
            let c = Vec3::new(p[0], p[1], p[2]);
            if !frustum.sphere_visible(c, 0.5) {
                continue;
            }
            items.push((
                c.distance_squared(eye),
                Instance {
                    pos: [c.x, c.y, c.z],
                    scale: 0.5 * escale,
                    color: cols[ti],
                    _pad: 0.0,
                },
                ti,
            ));
        }
    }
    items.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut counts = [0usize; 3];
    let mut out = Vec::new();
    for (_, inst, ti) in items {
        if counts[ti] >= max_each {
            continue;
        }
        counts[ti] += 1;
        out.push(inst);
    }
    out
}

// ===== 画面なし撮影 =====

pub fn run_capture_mmo(dir: &str, frames: usize) -> Result<(), Box<dyn std::error::Error>> {
    let (cw, ch) = std::env::var("KRAPITION_CAPTURE_SIZE")
        .ok()
        .and_then(|v| {
            let mut it = v.split('x');
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        })
        .unwrap_or((1280u32, 720u32));
    let ppp = cw as f32 / 1280.0;
    std::fs::create_dir_all(dir)?;
    pollster::block_on(async move {
        let mut r = OffscreenRenderer::new(cw, ch).await.expect("offscreen renderer");
        let egui_ctx = Renderer::egui_context();
        let camera = Camera {
            eye: Vec3::new(135.0, 86.0, 245.0),
            target: Vec3::new(135.0, 46.0, 30.0),
            up: Vec3::Y,
            fov_y_rad: 0.81,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let snap = Arc::new(RwLock::new(MmoSnap::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_mmo_thread(tick_rx, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        // egui は初回 2 フレームでテキストが揃わないので捨てる（balance/resize と同じ）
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
            let (near, mid, far, step, round, chunks, sent, skipped, bytes, phase) = {
                let s = snap.read().unwrap();
                (
                    s.near.clone(),
                    s.mid.clone(),
                    s.far.clone(),
                    s.step,
                    s.round,
                    s.chunks.clone(),
                    s.sent,
                    s.skipped,
                    s.bytes,
                    s.phase.clone(),
                )
            };
            let max_each = PER_CHUNK * 4;
            let instances = pack_tier_instances(&near, &mid, &far, &camera, max_each, 1.0);
            let vp = camera.view_proj();
            let fwd = (camera.target - camera.eye).normalize();
            let right = fwd.cross(camera.up).normalize();
            let up = right.cross(fwd).normalize();
            let cols = vp.to_cols_array_2d();
            let gpu_v = r.adapter_name().to_string();
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(cw as f32, ch as f32),
                )),
                time: Some(sim_time),
                ..Default::default()
            };
            let full_output = egui_ctx.run(raw_input, |ctx| {
                // チャンク境界・ラベル・視点マーカー（背景レイヤ）
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Background,
                    egui::Id::new("mmo_chunks"),
                ));
                for x in [0.0f32, 90.0, 180.0, 270.0] {
                    let p0 = crate::room_project(&vp, [x, 0.0, 30.0], cw as f32, ch as f32, ppp);
                    let p1 = crate::room_project(&vp, [x, 62.0, 30.0], cw as f32, ch as f32, ppp);
                    if let (Some(p0), Some(p1)) = (p0, p1) {
                        painter.line_segment(
                            [p0, p1],
                            egui::Stroke::new(2.0_f32, egui::Color32::from_gray(165)),
                        );
                    }
                }
                for c in &chunks {
                    let cx = ((c.min_x + c.max_x) / 2.0) as f32;
                    if let Some(q) =
                        crate::room_project(&vp, [cx, 3.0, 30.0], cw as f32, ch as f32, ppp)
                    {
                        painter.text(
                            q,
                            egui::Align2::CENTER_BOTTOM,
                            format!("C{}", c.id),
                            egui::FontId::proportional(17.0),
                            egui::Color32::from_gray(215),
                        );
                    }
                }
                if let Some(q) = crate::room_project(
                    &vp,
                    [VIEWPOINT[0] as f32, VIEWPOINT[1] as f32, VIEWPOINT[2] as f32],
                    cw as f32,
                    ch as f32,
                    ppp,
                ) {
                    let col = egui::Color32::from_rgb(255, 255, 255);
                    painter.circle_stroke(q, 12.0, egui::Stroke::new(2.0_f32, col));
                    painter.line_segment([q + egui::vec2(-17.0, 0.0), q + egui::vec2(17.0, 0.0)], egui::Stroke::new(1.0_f32, col));
                    painter.line_segment([q + egui::vec2(0.0, -17.0), q + egui::vec2(0.0, 17.0)], egui::Stroke::new(1.0_f32, col));
                    painter.text(
                        q + egui::vec2(16.0, -16.0),
                        egui::Align2::LEFT_BOTTOM,
                        "視点",
                        egui::FontId::proportional(16.0),
                        col,
                    );
                }

                // 所有ノード（右上）
                let own = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Foreground,
                    egui::Id::new("mmo_own"),
                ));
                own.text(
                    egui::pos2(1272.0, 18.0),
                    egui::Align2::RIGHT_TOP,
                    "ノードA（橙）: C1, C2",
                    egui::FontId::proportional(17.0),
                    egui::Color32::from_rgb(255, 176, 92),
                );
                own.text(
                    egui::pos2(1272.0, 42.0),
                    egui::Align2::RIGHT_TOP,
                    "ノードB（青）: C3",
                    egui::FontId::proportional(17.0),
                    egui::Color32::from_rgb(120, 196, 255),
                );

                egui::Window::new("MMO client delivery — 視点フィードバックと near/mid/far 間引き")
                    .fixed_pos(egui::pos2(16.0, 16.0))
                    .show(ctx, |ui| {
                        ui.label(format!(
                            "round {round} / step {step} / sim {:.2}s   視点 ({:.0}, {:.0}, {:.0})",
                            sim_time, VIEWPOINT[0], VIEWPOINT[1], VIEWPOINT[2]
                        ));
                        ui.separator();
                        for c in &chunks {
                            let tier = DeliveryTier::from_u8(c.tier).unwrap_or(DeliveryTier::Near);
                            let owner = if c.owner == 0 { "A" } else { "B" };
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    tier_color(tier),
                                    format!("C{} [{owner}]", c.id),
                                );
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
                                    "{:<4} 送信 {:<4} 間引き {:<4} {:>6.1} MB",
                                    tier.name(),
                                    sent[i],
                                    skipped[i],
                                    bytes[i] as f64 / 1_000_000.0
                                ),
                            );
                        }
                        ui.separator();
                        ui.label(format!("状態: {phase}"));
                        ui.label("点 = クライアントが最後に受信したスナップショット（緑=near / 黄=mid / 赤=far）");
                        ui.label("far は 1/10 の更新なので、点の動きが粗く見える（間のフレームは前回のまま）");
                        ui.label(format!("GPU: {gpu_v}"));
                    });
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
            let bytes = r.render(cols, right.to_array(), up.to_array(), &instances, &[], Some(frame))?;
            use std::io::Write;
            rendered += 1;
            if rendered > WARMUP {
                file.write_all(&bytes)?;
                frames_done += 1;
            }
            expect += 1;
            let _ = tick_tx.send(());
            let target = start + Duration::from_secs_f64(rendered as f64 / 30.0);
            let now = Instant::now();
            if now < target {
                std::thread::sleep(target - now);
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
