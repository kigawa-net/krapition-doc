//! 負荷均衡デモ: 3 チャンク / 2 ノード。
//!
//! 1 ノードが複数チャンクを担当した状態から、ホットスポットが特定チャンクの
//! 負荷を押し上げ、ノードが**実測負荷**（step / 物理 / 同期に掛かった実時間）で
//! 不均衡を検出し、`rebalance::decide` の決定に従って `migrate_chunk_to` で
//! チャンクの担当を移す。移譲後は隣接関係（owner）を張り直す。
//!
//! チャンクは帯状（x 方向 3 分割）で、粒子は各チャンクの薄いスラブ内に
//! confinement される。这样にすることでクラウドが潰れず、所有ノードの色
//! （A=橙 / B=青）の変化がはっきり見える。
//!
//! 撮影: `KRAPITION_BALANCE=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=540`

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use glam::Vec3;
use krapition_cluster::rebalance::{LoadSample, decide};
use krapition_cluster::{Neighbor, Node, node_id::NodeId};
use krapition_ecs::World;
use krapition_generator::{ParticleSpec, generate_particles, populate};
use krapition_physics::{Chunk, detect_collisions, resolve_contacts};
use krapition_region::Bounds;
use krapition_renderer::gpu::{EguiFrame, Renderer};
use krapition_renderer::{Camera, OffscreenRenderer};

use crate::pack_owner_instances;

// ===== 定数 =====

const C1: u64 = 1;
const C2: u64 = 2;
const C3: u64 = 3;
const ALL: [u64; 3] = [C1, C2, C3];
/// チャンクごとの粒子数
const PER_CHUNK: usize = 4000;
const DT: f64 = 1.0 / 60.0;
/// 移譲判定の間隔（tick）。30 = 1 秒（動画の 1 秒）
const DECIDE_EVERY: usize = 30;
/// 不均衡度（最熱 / 最冷）の移譲閾値。
/// 3 チャンクを 2 ノードで分けると 2v1 になり、均一な負荷でも比は約 2.0 になる。
/// そこで閾値は 2.0 を上回らせ、均一な状態では判定を打ち切る（ピングポング防止）。
/// ホットスポット時は最熱チャンクが基準の 1.5 倍を超えるため閾値を上回る。
const THRESHOLD: f32 = 2.4;
/// ホットスポット区間（tick）。動画は 1 tick = 1/30 秒
const HOT2: (usize, usize) = (45, 165);
const HOT3: (usize, usize) = (255, 435);

/// チャンクの全面境界（隣接登録用）
fn bounds_of(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * 60.0;
    Bounds {
        min: [x0, 0.0, 0.0],
        max: [x0 + 60.0, 60.0, 60.0],
    }
}

/// 粒子を閉じ込める薄いスラブ（x = チャンク帯、y/z は中央の薄い層）。
/// 見た目を潰さず、密度を保ったままホットスポットで寄せられるようにする。
fn slab_of(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * 60.0;
    Bounds {
        min: [x0 + 2.0, 6.0, 24.0],
        max: [x0 + 58.0, 54.0, 36.0],
    }
}

/// チャンクの隣接（帯状: C1-C2-C3）
const ADJ: [(u64, u64); 2] = [(C1, C2), (C2, C3)];

// ===== スナップショット（スレッド → 描画） =====

#[derive(Clone)]
pub struct ChunkHud {
    pub id: u64,
    /// 0 = A（橙） / 1 = B（青）
    pub owner: u8,
    pub entities: usize,
    /// 直前の判定区間でそのチャンクに掛かった実時間（ns）
    pub work_ns: u64,
}

#[derive(Default, Clone)]
pub struct BalanceSnap {
    pub a: Vec<[f32; 3]>,
    pub b: Vec<[f32; 3]>,
    pub migrations: usize,
    pub step: usize,
    pub chunks: Vec<ChunkHud>,
    /// 最熱 / 最冷 の実時間比（判定区間ごと）
    pub imbalance: f32,
    pub phase: String,
    pub last_move: String,
}

// ===== ホットスポット =====

/// 半径 R 以内の粒子を中心へ引き寄せる（速度上限つき）。
/// 粒子が1箇所に集中し、そのチャンクの実測負荷（接触解法）が上がる。
fn attract(w: &mut World, center: [f64; 3]) {
    const R: f64 = 20.0;
    const K: f64 = 34.0;
    const VMAX: f32 = 12.0;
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

/// ホットスポットの中心（スラブ中央: y=30, z=30）
fn hotspot_at(step: usize) -> Option<[f64; 3]> {
    if (HOT2.0..HOT2.1).contains(&step) {
        Some([90.0, 30.0, 30.0]) // C2 の中心
    } else if (HOT3.0..HOT3.1).contains(&step) {
        Some([150.0, 30.0, 30.0]) // C3 の中心
    } else {
        None
    }
}

fn phase_at(step: usize, migrations: usize, hot_owner: Option<&str>) -> String {
    let hot = if (HOT2.0..HOT2.1).contains(&step) {
        Some((2u64, hot_owner))
    } else if (HOT3.0..HOT3.1).contains(&step) {
        Some((3u64, hot_owner))
    } else {
        None
    };
    if let Some((c, owner)) = hot {
        return format!(
            "ホットスポット C{c} — ノード{}の負荷が上昇",
            owner.unwrap_or("?")
        );
    }
    if step < HOT2.0 {
        if migrations > 0 {
            "起動時の不均衡を検知 — 移譲で解消した".into()
        } else {
            "起動 — ノードAが C1+C2 の2チャンクを担当".into()
        }
    } else if step < HOT3.0 {
        if migrations > 0 {
            "移譲を検知 — 不均衡が解消された".into()
        } else {
            "均衡".into()
        }
    } else if migrations > 1 {
        "均衡状態（不均衡が解消、振り返りなし）".into()
    } else {
        "均衡".into()
    }
}

fn node_label(id: &NodeId, a_id: &NodeId) -> &'static str {
    if id == a_id { "A" } else { "B" }
}

// ===== 隣接関係の張り直し =====

/// 所有関係が変わった後、全ノードの隣接テーブルを topology から作り直す。
/// （ghost / handoff の送り先 owner が移譲後の所有者を指すようにする）
async fn wire(a: &Node, b: &Node, owners: &HashMap<u64, NodeId>) {
    let mut dirs: Vec<(u64, u64)> = Vec::new();
    for (x, y) in ADJ {
        dirs.push((x, y));
        dirs.push((y, x));
    }
    for (x, y) in dirs {
        let ox = owners[&x];
        let nb = Neighbor {
            chunk: y,
            owner: owners[&y],
            bounds: bounds_of(y),
        };
        if ox == a.my_id() {
            a.add_neighbor(x, nb).await;
        } else if ox == b.my_id() {
            b.add_neighbor(x, nb).await;
        }
    }
}

// ===== メインスレッド =====

/// 3チャンク / 2ノードの負荷均衡を動かし、スナップショットへ書き続ける。
pub fn spawn_balance_thread(
    tick_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
    snap: Arc<RwLock<BalanceSnap>>,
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
            let id_a = a.my_id();
            let id_b = b.my_id();

            // 初期所有: A = C1 + C2（1ノード2チャンク）, B = C3
            let mut owners: HashMap<u64, NodeId> =
                HashMap::from([(C1, id_a), (C2, id_a), (C3, id_b)]);
            for c in ALL {
                let bnd = bounds_of(c);
                let s = slab_of(c);
                let mut w = World::new();
                let min = [s.min[0] + 3.0, s.min[1] + 3.0, s.min[2] + 2.0];
                let max = [s.max[0] - 3.0, s.max[1] - 3.0, s.max[2] - 2.0];
                populate(
                    &mut w,
                    &generate_particles(
                        0xBA10_0000_0000_0001u64 + c,
                        &ParticleSpec {
                            count: PER_CHUNK,
                            bounds: (min, max),
                            speed: (0.0, 3.0),
                            radius: 0.5,
                            mass: 1.0,
                            restitution: 0.85,
                        },
                    ),
                );
                let node = if owners[&c] == id_a { &a } else { &b };
                node.add_active_chunk(c, Chunk::new(w, [0.0, 0.0, 0.0]), 1)
                    .await;
                node.set_bounds(c, bnd).await;
            }
            wire(&a, &b, &owners).await;

            let mut tick_rx = tick_rx;
            let mut t = 0.0f64;
            let mut step = 0usize;
            let mut migrations = 0usize;
            let mut last_work: HashMap<u64, u64> = HashMap::new();
            // step15 の分（判定には使わない。step30 で加算して30ステップ窓にする）
            let mut pending: HashMap<u64, u64> = HashMap::new();
            let mut imbalance = 1.0f32;
            let mut last_move = String::new();

            loop {
                if tick_rx.recv().await.is_none() || stop.load(Ordering::Relaxed) {
                    break;
                }
                t += DT;
                step += 1;
                let hotspot = hotspot_at(step);

                // 所チャンクを step → 物理（ホットスポット + 接触）→ 同期
                for c in ALL {
                    let owner = owners[&c];
                    let node = if owner == id_a { &a } else { &b };
                    let _ = node.step_chunk_until(c, t).await;
                    let h = hotspot;
                    let slab = slab_of(c);
                    let _ = node
                        .with_world_mut(c, move |w| {
                            if let Some(hc) = h {
                                attract(w, hc);
                            }
                            let cs = detect_collisions(w, 2.5);
                            resolve_contacts(w, &cs);
                            w.confine_box(slab.min, slab.max, 0.85, 0.0);
                        })
                        .await;
                    let _ = node.sync_round(c, 5.0).await;
                }

                // 負荷サンプルを取得して再配置を決める（DECIDE_EVERY ごと）。
                // 最初の15ステップ目でもサンプリングして HUD のバーを早期に表示する。
                if step % DECIDE_EVERY == 0 || step == 15 {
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
                    // 前回の早期サンプル（step15）があれば合算し、30ステップ窓に戻す
                    for s in &mut samples {
                        if let Some(p) = pending.remove(&s.chunk) {
                            s.work_ns += p;
                        }
                    }
                    if step == 15 {
                        // HUD の早期表示用に退避（判定はしない）
                        for s in &samples {
                            pending.insert(s.chunk, s.work_ns);
                        }
                    }
                    // 不均衡度（最熱 / 最冷）を HUD 用に計算
                    let mut totals: HashMap<NodeId, u64> = HashMap::new();
                    for s in &samples {
                        *totals.entry(s.owner).or_insert(0) += s.work_ns;
                    }
                    if totals.len() == 2 {
                        let mut v: Vec<u64> = totals.values().copied().collect();
                        v.sort_unstable();
                        imbalance = if v[0] == 0 {
                            f32::INFINITY
                        } else {
                            v[1] as f32 / v[0] as f32
                        };
                    }
                    let scale = if step == 15 { 2 } else { 1 };
                    last_work = samples
                        .iter()
                        .map(|s| (s.chunk, s.work_ns * scale))
                        .collect();
                    let do_decide = step % DECIDE_EVERY == 0;
                    if let (true, Some((chunk, from, to))) =
                        (do_decide, decide(&samples, THRESHOLD))
                    {
                        let src = if from == id_a { &a } else { &b };
                        if src.migrate_chunk_to(chunk, to).await.unwrap_or(false) {
                            owners.insert(chunk, to);
                            wire(&a, &b, &owners).await;
                            migrations += 1;
                            // HUD の不均衡度を移譲後の所有関係で即座に再計算する
                            // （古い値が1秒間残って「均衡なのに閾値超過」に見えないよう）
                            if let Some(s) = samples.iter_mut().find(|s| s.chunk == chunk) {
                                s.owner = to;
                            }
                            let mut t2: HashMap<NodeId, u64> = HashMap::new();
                            for s in &samples {
                                *t2.entry(s.owner).or_insert(0) += s.work_ns;
                            }
                            if t2.len() == 2 {
                                let mut v: Vec<u64> = t2.values().copied().collect();
                                v.sort_unstable();
                                imbalance = if v[0] == 0 {
                                    f32::INFINITY
                                } else {
                                    v[1] as f32 / v[0] as f32
                                };
                            }
                            last_move = format!(
                                "移譲: C{chunk} をノード{} → ノード{} へ",
                                node_label(&from, &id_a),
                                node_label(&to, &id_a),
                            );
                            eprintln!(
                                "[mig] step={step} C{chunk} {} -> {}",
                                node_label(&from, &id_a),
                                node_label(&to, &id_a)
                            );
                        }
                    }
                }

                // スナップショット（所有者ごとに色分け）
                let hot_owner = if (HOT2.0..HOT2.1).contains(&step) {
                    Some(node_label(&owners[&C2], &id_a))
                } else if (HOT3.0..HOT3.1).contains(&step) {
                    Some(node_label(&owners[&C3], &id_a))
                } else {
                    None
                };
                let mut s = BalanceSnap {
                    migrations,
                    step,
                    imbalance,
                    phase: phase_at(step, migrations, hot_owner),
                    last_move: last_move.clone(),
                    ..Default::default()
                };
                for c in ALL {
                    let owner = owners[&c];
                    let node = if owner == id_a { &a } else { &b };
                    let entities = match node.clone_world(c).await {
                        Some(w) => {
                            let pos = w.col_pos();
                            let alive = w.col_alive();
                            let mut n = 0usize;
                            for (i, al) in alive.iter().enumerate() {
                                if *al {
                                    let p = [pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32];
                                    if owner == id_a {
                                        s.a.push(p);
                                    } else {
                                        s.b.push(p);
                                    }
                                    n += 1;
                                }
                            }
                            n
                        }
                        None => 0,
                    };
                    s.chunks.push(ChunkHud {
                        id: c,
                        owner: if owner == id_a { 0 } else { 1 },
                        entities,
                        work_ns: *last_work.get(&c).unwrap_or(&0),
                    });
                }
                *snap.write().unwrap() = s;
            }
            a.shutdown().await;
            b.shutdown().await;
        });
    })
}

// ===== 画面なし撮影 =====

/// 負荷均衡デモの撮影: KRAPITION_BALANCE=1 + KRAPITION_CAPTURE=<dir>。
pub fn run_capture_balance(
    dir: &str,
    frames: usize,
) -> Result<(), Box<dyn std::error::Error>> {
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
        // 3 つの帯（x=0..180）が画面幅のほぼ全体を占め、下半分に収まるよう
        // カメラをやや上方から見下ろす。上半分は HUD 用。
        let camera = Camera {
            eye: Vec3::new(90.0, 62.0, 155.0),
            target: Vec3::new(90.0, 52.0, 30.0),
            up: Vec3::Y,
            fov_y_rad: 0.81,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let snap = Arc::new(RwLock::new(BalanceSnap::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_balance_thread(tick_rx, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        // egui は初回描画でウィンドウが出ず、2回目でテキストが揃う（フォント
        // アトラスの初回アップロードのため）。この2フレームは捨てる。
        const WARMUP: u64 = 2;
        let mut rendered = 0u64;
        let mut frames_done = 0u64;
        let mut sim_time = 0f64;
        // sim の起動（2 ノードの確立・3 チャンクのワールド生成）と最初の 1 ステップを
        // 待ってから映像ループに入る。これにより先頭の空フレームが撮影に混ざらず、
        // フレーム N が必ずステップ N+1 に対応する（trim が不要になる）。
        let _ = tick_tx.send(());
        while snap.read().unwrap().step < 1 {
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut expect = 1usize;
        let start = Instant::now();
        while frames_done < frames as u64 {
            // このフレームに対応するステップが終わるだけ待つ（フレームとステップを1:1に）
            while snap.read().unwrap().step < expect {
                std::thread::sleep(Duration::from_millis(1));
            }
            sim_time = expect as f64 / 30.0;
            let (sa, sb, migrations, step, chunks, imbalance, phase, last_move) = {
                let s = snap.read().unwrap();
                (
                    s.a.clone(),
                    s.b.clone(),
                    s.migrations,
                    s.step,
                    s.chunks.clone(),
                    s.imbalance,
                    s.phase.clone(),
                    s.last_move.clone(),
                )
            };
            let instances =
                pack_owner_instances(&sa, &sb, &camera, PER_CHUNK * 3, false, 1.0);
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
                // チャンク帯の仕切りとラベルは背景レイヤ（HUD より下）
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Background,
                    egui::Id::new("balance_chunks"),
                ));
                for x in [60.0f32, 120.0f32] {
                    let p0 = crate::room_project(&vp, [x, 0.0, 30.0], cw as f32, ch as f32, ppp);
                    let p1 = crate::room_project(&vp, [x, 62.0, 30.0], cw as f32, ch as f32, ppp);
                    if let (Some(p0), Some(p1)) = (p0, p1) {
                        painter.line_segment(
                            [p0, p1],
                            egui::Stroke::new(2.0, egui::Color32::from_gray(165)),
                        );
                    }
                }
                for (cid, cx) in [(1u64, 30.0f32), (2, 90.0), (3, 150.0)] {
                    if let Some(q) =
                        crate::room_project(&vp, [cx, 3.0, 30.0], cw as f32, ch as f32, ppp)
                    {
                        painter.text(
                            q,
                            egui::Align2::CENTER_BOTTOM,
                            format!("C{cid}"),
                            egui::FontId::proportional(17.0),
                            egui::Color32::from_gray(215),
                        );
                    }
                }

                // 所有関係の要約（右上）
                let own = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Foreground,
                    egui::Id::new("balance_own"),
                ));
                let mut a_owned: Vec<String> = Vec::new();
                let mut b_list: Vec<String> = Vec::new();
                for c in &chunks {
                    if c.owner == 0 {
                        a_owned.push(format!("C{}", c.id));
                    } else {
                        b_list.push(format!("C{}", c.id));
                    }
                }
                own.text(
                    egui::pos2(1272.0, 18.0),
                    egui::Align2::RIGHT_TOP,
                    format!("ノードA（橙）: {}", a_owned.join(", ")),
                    egui::FontId::proportional(17.0),
                    egui::Color32::from_rgb(255, 176, 92),
                );
                own.text(
                    egui::pos2(1272.0, 42.0),
                    egui::Align2::RIGHT_TOP,
                    format!("ノードB（青）: {}", b_list.join(", ")),
                    egui::FontId::proportional(17.0),
                    egui::Color32::from_rgb(120, 196, 255),
                );

                egui::Window::new("Load balancing — 負荷に応じたチャンク再配置")
                    .fixed_pos(egui::pos2(16.0, 16.0))
                    .show(ctx, |ui| {
                        ui.label(format!(
                            "chunks: 3 / nodes: 2    step {step} / sim {:.2}s",
                            sim_time
                        ));
                        ui.separator();
                        let max_work = chunks
                            .iter()
                            .map(|c| c.work_ns)
                            .max()
                            .unwrap_or(1)
                            .max(1);
                        for c in &chunks {
                            let owner = if c.owner == 0 { "A" } else { "B" };
                            let frac = c.work_ns as f32 / max_work as f32;
                            ui.horizontal(|ui| {
                                ui.label(format!("C{} [{owner}]", c.id));
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .desired_width(170.0)
                                        .text(format!("{:.1} ms", c.work_ns as f32 / 1e6)),
                                );
                                ui.label(format!("{} e", c.entities));
                            });
                        }
                        ui.separator();
                        let imb_txt = if imbalance.is_finite() {
                            format!("{imbalance:.2}")
                        } else {
                            "∞".into()
                        };
                        ui.label(format!(
                            "不均衡度（最熱/最冷）: {imb_txt}   移譲閾値 {THRESHOLD}"
                        ));
                        ui.label(format!("状態: {phase}"));
                        if !last_move.is_empty() {
                            ui.colored_label(egui::Color32::from_rgb(255, 210, 120), &last_move);
                        }
                        ui.label(format!("累計の移譲: {migrations} 回"));
                        ui.separator();
                        ui.label("色 = 所有ノード (A=橙 / B=青) / バー = チャンクごとの実測負荷");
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
            // 次の sim tick を送ってから待機する。描画中は sim スレッドが止まって
            // いるので、負荷計測が描画の CPU 使用と競合しない（先頭チャンクだけが
            // 過大に計上されるのを防ぐ）。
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
