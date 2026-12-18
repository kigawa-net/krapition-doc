//! Phase-5 demo viewer: particles + event-driven physics + wgpu view +
//! egui overlay (metrics, display modes).
//!
//! Requires a GPU + display to run. Headless CI only compile-checks this
//! binary (`cargo check -p krapition-viewer`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use krapition_cluster::{Neighbor, Node};
use krapition_generator::{ParticleSpec, generate_particles, populate};
use krapition_metrics::Registry;
use krapition_physics::{Chunk, detect_collisions, resolve_contacts};
use krapition_region::Bounds;
use krapition_renderer::{
    Camera, Frustum, Instance, OffscreenRenderer,
    gpu::EguiFrame, gpu::Renderer,
    pack_instances,
};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const ENTITY_COUNT: usize = 20_000;
const SIM_SLICE: f64 = 1.0 / 60.0;

/// デモ撮影用: 粒子数を環境変数で上書き（例: KRAPITION_ENTITIES=100000）。
fn entity_count() -> usize {
    std::env::var("KRAPITION_ENTITIES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(ENTITY_COUNT)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DisplayMode {
    Speed,
    Uniform,
    Depth,
}

impl DisplayMode {
    fn all() -> [DisplayMode; 3] {
        [DisplayMode::Speed, DisplayMode::Uniform, DisplayMode::Depth]
    }
    fn name(&self) -> &'static str {
        match self {
            DisplayMode::Speed => "Speed",
            DisplayMode::Uniform => "Uniform",
            DisplayMode::Depth => "Depth",
        }
    }
}

fn colorize(instances: &mut [Instance], mode: DisplayMode, eye: Vec3, far: f32) {
    match mode {
        DisplayMode::Speed => {}
        DisplayMode::Uniform => {
            for inst in instances.iter_mut() {
                inst.color = [0.85, 0.87, 0.9];
            }
        }
        DisplayMode::Depth => {
            for inst in instances.iter_mut() {
                let d = Vec3::new(inst.pos[0], inst.pos[1], inst.pos[2]).distance(eye);
                let t = (d / far).clamp(0.0, 1.0);
                inst.color = [t, t, 1.0 - 0.5 * t];
            }
        }
    }
}

/// 生きている粒子の重心と広がり（デモのカメラ追従用）。
fn cloud_stats(world: &krapition_ecs::World) -> Option<([f32; 3], f32)> {
    let pos = world.col_pos();
    let alive = world.col_alive();
    let mut n = 0usize;
    let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);
    for (i, a) in alive.iter().enumerate() {
        if *a {
            sx += pos[i][0];
            sy += pos[i][1];
            sz += pos[i][2];
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let (cx, cy, cz) = (sx / n as f64, sy / n as f64, sz / n as f64);
    let mut sum = 0.0f64;
    for (i, a) in alive.iter().enumerate() {
        if *a {
            let dx = pos[i][0] - cx;
            let dy = pos[i][1] - cy;
            let dz = pos[i][2] - cz;
            sum += dx * dx + dy * dy + dz * dz;
        }
    }
    let spread = (sum / n as f64).sqrt() as f32;
    Some(([cx as f32, cy as f32, cz as f32], spread))
}

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    chunk: Option<Chunk>,
    camera: Camera,
    metrics: Registry,
    mode: DisplayMode,
    sim_time: f64,
    last_frame: Instant,
    frames: u64,
    last_fps: f64,
    last_contacts: usize,
    last_step_ms: f64,
    /// デモ撮影用: 雲の重心にカメラを追従（KRAPITION_FOLLOW=1）
    follow: bool,
    /// デモ撮影用: 表示モードを自動で切り替える周期[秒]（KRAPITION_CYCLE_SEC、0で無効）
    cycle_sec: f64,
    /// デモ撮影用: 追従カメラをゆるく周回させる（KRAPITION_ORBIT=1）
    orbit: bool,
    /// デモ撮影用: 加算ブレンド（KRAPITION_GLOW=1）
    glow: bool,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            egui_ctx: Renderer::egui_context(),
            egui_state: None,
            chunk: None,
            camera: Camera {
                eye: Vec3::new(0.0, 40.0, 120.0),
                target: Vec3::new(0.0, 20.0, 0.0),
                up: Vec3::Y,
                fov_y_rad: 1.0,
                aspect: 16.0 / 9.0,
                near: 0.1,
                far: 1000.0,
            },
            metrics: Registry::new(),
            mode: DisplayMode::Speed,
            sim_time: 0.0,
            last_frame: Instant::now(),
            frames: 0,
            last_fps: 0.0,
            last_contacts: 0,
            last_step_ms: 0.0,
            follow: std::env::var("KRAPITION_FOLLOW").map(|v| v != "0").unwrap_or(false),
            orbit: std::env::var("KRAPITION_ORBIT").map(|v| v == "1").unwrap_or(false),
            glow: std::env::var("KRAPITION_GLOW").map(|v| v == "1").unwrap_or(false),
            cycle_sec: std::env::var("KRAPITION_CYCLE_SEC")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0),
        }
    }

    fn redraw(&mut self) {
        let (Some(window), Some(renderer), Some(chunk)) =
            (&self.window, &mut self.renderer, &mut self.chunk)
        else {
            return;
        };
        let step_start = Instant::now();
        self.sim_time += SIM_SLICE;
        if chunk.step_until(self.sim_time).is_err() {
            return;
        }
        let contacts = detect_collisions(chunk.world(), 2.0);
        resolve_contacts(chunk.world_mut(), &contacts);
        self.last_step_ms = step_start.elapsed().as_secs_f64() * 1000.0;
        self.last_contacts = contacts.len();
        self.metrics.counter("physics_steps", 1);
        self.metrics.counter("contacts_resolved", contacts.len() as u64);
        self.metrics.gauge("sim_time", self.sim_time);
        self.metrics.gauge("entities", chunk.world().alive_count() as f64);
        self.metrics.observe("step_seconds", step_start.elapsed().as_secs_f64());

        // デモ撮影用: 表示モードの自動切替
        if self.cycle_sec > 0.0 {
            let n = DisplayMode::all().len();
            let idx = ((self.sim_time / self.cycle_sec).floor() as usize) % n;
            self.mode = DisplayMode::all()[idx];
        }
        // デモ撮影用: 落下していく雲の重心・広がりにカメラを合わせる
        if self.follow {
            if let Some((c, spread)) = cloud_stats(chunk.world()) {
                let dist = 30.0f32.max(spread * 2.6);
                self.camera.target = Vec3::new(c[0], c[1], c[2]);
                if self.orbit {
                    // 追従しつつゆるく周回する（シミュレーション時間を位相に使う）
                    let ang = (self.sim_time as f32) * 0.16;
                    self.camera.eye = self.camera.target
                        + Vec3::new(ang.cos() * dist, dist * 0.45, ang.sin() * dist);
                } else {
                    let dir = (self.camera.eye - self.camera.target).normalize();
                    self.camera.eye = self.camera.target + dir * dist;
                }
            }
        }

        let vp = self.camera.view_proj();
        let mut instances = pack_instances(chunk.world(), &self.camera, entity_count());
        colorize(&mut instances, self.mode, self.camera.eye, self.camera.far);
        if self.glow {
            for inst in instances.iter_mut() {
                inst.color = [inst.color[0] * 0.42, inst.color[1] * 0.42, inst.color[2] * 0.42];
            }
        }
        let fwd = (self.camera.target - self.camera.eye).normalize();
        let right = fwd.cross(self.camera.up).normalize();
        let up = right.cross(fwd).normalize();
        let cols = vp.to_cols_array_2d();

        // Egui frame (locals avoid borrow overlap with chunk/renderer).
        let mut mode = self.mode;
        let (fps, sim_time, step_ms, contacts, entities, instances_len) = (
            self.last_fps,
            self.sim_time,
            self.last_step_ms,
            self.last_contacts,
            chunk.world().alive_count(),
            instances.len(),
        );
        let egui_state = self.egui_state.as_mut().unwrap();
        let raw_input = egui_state.take_egui_input(window);
        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            egui::Window::new("Krapition").show(ctx, |ui| {
                ui.label(format!("entities: {entities}"));
                ui.label(format!("fps: {fps:.0}"));
                ui.label(format!("sim time: {sim_time:.2}s"));
                ui.label(format!("step: {step_ms:.2} ms"));
                ui.label(format!("contacts: {contacts}"));
                ui.label(format!("instances: {instances_len}"));
                ui.separator();
                ui.label("Display mode:");
                for m in DisplayMode::all() {
                    ui.radio_value(&mut mode, m, m.name());
                }
            });
        });
        self.mode = mode;
        egui_state.handle_platform_output(window, full_output.platform_output);
        let ppp = window.scale_factor() as f32;
        let paint_jobs = self.egui_ctx.tessellate(full_output.shapes, ppp);
        let size = window.inner_size();
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.width, size.height],
            pixels_per_point: ppp,
        };
        let frame = EguiFrame {
            jobs: &paint_jobs,
            textures_delta: &full_output.textures_delta,
            screen,
        };
        if renderer
            .render(cols, right.to_array(), up.to_array(), &instances, Some(frame))
            .is_err()
        {
            return;
        }
        self.frames += 1;
        let elapsed = self.last_frame.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            self.last_fps = self.frames as f64 / elapsed;
            self.metrics.gauge("fps", self.last_fps);
            window.set_title(&format!(
                "krapition viewer | {} entities | {} contacts | {:.0} fps | {:?}",
                chunk.world().alive_count(),
                self.last_contacts,
                self.last_fps,
                self.mode,
            ));
            self.frames = 0;
            self.last_frame = Instant::now();
        }
        window.request_redraw();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("krapition viewer")
                        .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0)),
                )
                .expect("window"),
        );
        let size = window.inner_size();
        self.camera.aspect = size.width as f32 / size.height.max(1) as f32;
        let renderer =
            pollster::block_on(Renderer::new(window.clone())).expect("gpu renderer");
        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);

        let mut world = krapition_ecs::World::new();
        populate(
            &mut world,
            &generate_particles(
                0xC0F6_EE42_5EED_0001,
                &ParticleSpec {
                    count: entity_count(),
                    bounds: ([-60.0, 0.0, -60.0], [60.0, 80.0, 60.0]),
                    speed: (0.0, 6.0),
                    radius: 0.5,
                    mass: 1.0,
                    restitution: 0.4,
                },
            ),
        );
        self.chunk = Some(Chunk::new(world, [0.0, -9.81, 0.0]));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(state) = &mut self.egui_state {
            if let Some(window) = &self.window {
                let resp = state.on_window_event(window, &event);
                // Let egui consume pointer/keyboard; window chrome stays ours.
                let _ = resp.consumed;
            }
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => self.redraw(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // KRAPITION_CAPTURE=<dir> で画面なしの撮影モード（GPU があれば GPU で描画する）
    if std::env::var("KRAPITION_CAPTURE").map(|v| !v.is_empty()).unwrap_or(false) {
        return run_capture();
    }
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app)?;
    Ok(())
}

// ===== 画面なし撮影モード + ローカルクラスタ（複数ノード色分け） =====

/// 2ノードのスナップショット（撮影スレッド → 描画側へ渡す最新状態）。
#[derive(Default, Clone)]
struct ClusterSnap {
    a: Vec<[f32; 3]>,
    b: Vec<[f32; 3]>,
    handoffs: usize,
    step: usize,
}

/// ローカルクラスタ（2ノード・localhost TCP）を別スレッドで動かし、
/// 粒子位置と所有者をスナップショットへ書き続ける。デモと同じ構成。
fn spawn_cluster_thread(
    entities_per_chunk: usize,
    snap: std::sync::Arc<std::sync::RwLock<ClusterSnap>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async move {
            let metrics = krapition_metrics::Registry::new();
            let hb = Duration::from_millis(20);
            let dead = Duration::from_millis(500);
            let a = Node::start("127.0.0.1:0", vec![], hb, dead).await;
            let b = Node::start("127.0.0.1:0", vec![a.addr().to_string()], hb, dead).await;
            // デモと同じメッシュ確立待ち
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
            let mut w1 = krapition_ecs::World::new();
            populate(
                &mut w1,
                &generate_particles(
                    0xDE00_0001,
                    &ParticleSpec {
                        count: entities_per_chunk,
                        bounds: ([5.0, 10.0, 10.0], [90.0, 90.0, 90.0]),
                        speed: (2.0, 6.0),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.3,
                    },
                ),
            );
            for v in w1.col_vel_mut() {
                v[0] = v[0].abs() + 2.0;
            }
            const C1: u64 = 1;
            const C2: u64 = 2;
            let b1 = Bounds { min: [0.0, 0.0, 0.0], max: [100.0, 100.0, 100.0] };
            let b2 = Bounds { min: [100.0, 0.0, 0.0], max: [200.0, 100.0, 100.0] };
            a.add_active_chunk(C1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
            a.set_bounds(C1, b1).await;
            b.add_active_chunk(C2, Chunk::new(krapition_ecs::World::new(), [0.0, 0.0, 0.0]), 1).await;
            b.set_bounds(C2, b2).await;
            a.add_neighbor(C1, Neighbor { chunk: C2, owner: b.my_id(), bounds: b2 }).await;
            b.add_neighbor(C2, Neighbor { chunk: C1, owner: a.my_id(), bounds: b1 }).await;

            let dt = 1.0 / 60.0;
            // 物理は 16ms ごと（≒60ステップ/秒）に進める。動画（30fps）に対して
            // 約2倍速で進み、handoff が徐々に積み上がる様子がよく見える。
            let mut wall = tokio::time::interval(Duration::from_millis(16));
            let mut t = 0.0f64;
            let mut handoffs = 0usize;
            let mut step = 0usize;
            loop {
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                wall.tick().await;
                t += dt;
                step += 1;
                let _ = a.step_chunk_until(C1, t).await;
                if let Ok(rep) = a.sync_round(C1, 5.0).await {
                    for (_, o) in &rep.handoffs {
                        if matches!(o, krapition_cluster::boundary::HandoffOutcome::Remote(_)) {
                            handoffs += 1;
                        }
                    }
                }
                let _ = b.step_chunk_until(C2, t).await;
                if let Ok(rep) = b.sync_round(C2, 5.0).await {
                    for (_, o) in &rep.handoffs {
                        if matches!(o, krapition_cluster::boundary::HandoffOutcome::Remote(_)) {
                            handoffs += 1;
                        }
                    }
                }
                let mut s = ClusterSnap { handoffs, step, ..Default::default() };
                if let Some(w) = a.clone_world(C1).await {
                    let pos = w.col_pos();
                    let alive = w.col_alive();
                    for (i, al) in alive.iter().enumerate() {
                        if *al {
                            s.a.push([pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32]);
                        }
                    }
                }
                if let Some(w) = b.clone_world(C2).await {
                    let pos = w.col_pos();
                    let alive = w.col_alive();
                    for (i, al) in alive.iter().enumerate() {
                        if *al {
                            s.b.push([pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32]);
                        }
                    }
                }
                *snap.write().unwrap() = s;
                metrics.counter("sync_rounds", 2);
            }
            a.shutdown().await;
            b.shutdown().await;
        });
    })
}

/// 所有者色つきインスタンスを作る（フラスタムカリング＋距離順）。
fn pack_owner_instances(
    a: &[[f32; 3]],
    b: &[[f32; 3]],
    camera: &Camera,
    max_each: usize,
    glow: bool,
    escale: f32,
) -> Vec<Instance> {
    let frustum = Frustum::from_view_proj(camera.view_proj());
    let eye = camera.eye;
    let mut items: Vec<(f32, Instance, bool)> = Vec::with_capacity(a.len() + b.len());
    let push = |pts: &[[f32; 3]], owner_a: bool, items: &mut Vec<(f32, Instance, bool)>| {
        let col: [f32; 3] = if owner_a { [1.0, 0.55, 0.2] } else { [0.3, 0.8, 1.0] };
        for p in pts {
            let c = Vec3::new(p[0], p[1], p[2]);
            if !frustum.sphere_visible(c, 0.5) {
                continue;
            }
            items.push((
                c.distance_squared(eye),
                Instance { pos: [c.x, c.y, c.z], scale: 0.5 * escale, color: col, _pad: 0.0 },
                owner_a,
            ));
        }
    };
    push(a, true, &mut items);
    push(b, false, &mut items);
    items.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<Instance> = Vec::new();
    let mut na = 0usize;
    let mut nb = 0usize;
    for (_, inst, owner_a) in items {
        if owner_a {
            if na >= max_each { continue; }
            na += 1;
        } else {
            if nb >= max_each { continue; }
            nb += 1;
        }
        out.push(inst);
    }
    if glow {
        for inst in out.iter_mut() {
            inst.color = [inst.color[0] * 0.42, inst.color[1] * 0.42, inst.color[2] * 0.42];
        }
    }
    out
}

/// 画面なし撮影モード: KRAPITION_CAPTURE=<dir> で呼ばれる。
/// 出力: <dir>/capture.bgra（1280x720 BGRA、30fps 前提）と capture.log
fn run_capture() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::var("KRAPITION_CAPTURE").unwrap();
    let frames: usize = std::env::var("KRAPITION_CAPTURE_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);
    let cluster = std::env::var("KRAPITION_NODES").map(|v| v == "2").unwrap_or(false);
    let glow = std::env::var("KRAPITION_GLOW").map(|v| v == "1").unwrap_or(false);
    // 粒子サイズ倍率（既定 1.0）。スーパーサンプリング時に縮める
    let escale: f32 = std::env::var("KRAPITION_ENTITY_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    // 撮影解像度（既定 1280x720）。例: KRAPITION_CAPTURE_SIZE=2560x1440 でスーパーサンプリング
    let (cw, ch) = std::env::var("KRAPITION_CAPTURE_SIZE")
        .ok()
        .and_then(|v| {
            let mut it = v.split('x');
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        })
        .unwrap_or((1280, 720));
    let ppp = cw as f32 / 1280.0;   // egui の文字倍率（720p 基準）
    let follow = std::env::var("KRAPITION_FOLLOW").map(|v| v != "0").unwrap_or(false);
    let orbit = std::env::var("KRAPITION_ORBIT").map(|v| v == "1").unwrap_or(false);
    std::fs::create_dir_all(&dir)?;

    pollster::block_on(async move {
        let mut r = OffscreenRenderer::new(cw, ch).await.expect("offscreen renderer");
        let egui_ctx = Renderer::egui_context();
        let mut camera = Camera {
            eye: Vec3::new(100.0, 120.0, 190.0),
            target: Vec3::new(100.0, 45.0, 0.0),
            up: Vec3::Y,
            fov_y_rad: 1.0,
            aspect: 16.0 / 9.0,
            near: 0.1,
            far: 1200.0,
        };
        let mut sim_time = 0f64;
        let mut last_frame = Instant::now();
        let mut frames_done = 0u64;
        let mut fps_frames = 0u64;
        let mut last_fps = 0.0f64;
        let start = Instant::now();

        if cluster {
            // --- 2ノード（ローカルクラスタ、所有者色分け） ---
            let snap = std::sync::Arc::new(std::sync::RwLock::new(ClusterSnap::default()));
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let handle = spawn_cluster_thread(entity_count(), snap.clone(), stop.clone());
            let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
            let mut file = std::io::BufWriter::new(cap);
            while frames_done < frames as u64 {
                sim_time += 1.0 / 60.0;
                let _t0 = Instant::now();
                let (sa, sb, handoffs, step) = {
                    let s = snap.read().unwrap();
                    (s.a.clone(), s.b.clone(), s.handoffs, s.step)
                };
                if follow {
                    let n = (sa.len() + sb.len()) as f32;
                    if n > 0.0 {
                        let mut c = [0f32; 3];
                        for p in &sa { for k in 0..3 { c[k] += p[k] / n; } }
                        for p in &sb { for k in 0..3 { c[k] += p[k] / n; } }
                        let mut spread = 0f32;
                        for p in &sa { for k in 0..3 { spread += (p[k] - c[k]).powi(2); } }
                        for p in &sb { for k in 0..3 { spread += (p[k] - c[k]).powi(2); } }
                        let spread = (spread / n).sqrt();
                        let dist = 100.0f32.max(spread * 1.6);
                        camera.target = Vec3::new(c[0], c[1], c[2]);
                        if orbit {
                            let ang = (sim_time as f32) * 0.16;
                            camera.eye = camera.target
                                + Vec3::new(ang.cos() * dist, dist * 0.45, ang.sin() * dist);
                        } else {
                            let dir = (camera.eye - camera.target).normalize();
                            camera.eye = camera.target + dir * dist;
                        }
                    }
                }
                let instances =
                    pack_owner_instances(&sa, &sb, &camera, entity_count(), glow, escale);
                if orbit {
                    // ゆるく周回していることを分かりやすくするため target は固定
                }
                let vp = camera.view_proj();
                let fwd = (camera.target - camera.eye).normalize();
                let right = fwd.cross(camera.up).normalize();
                let up = right.cross(fwd).normalize();
                let cols = vp.to_cols_array_2d();
                let elapsed = last_frame.elapsed().as_secs_f64();
                if elapsed >= 1.0 {
                    last_fps = fps_frames as f64 / elapsed;
                    fps_frames = 0;
                    last_frame = Instant::now();
                }
                let (sim_v, gpu_v) = (sim_time, r.adapter_name().to_string());
                let (na, nb) = (sa.len(), sb.len());
                let raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(cw as f32, ch as f32),
                    )),
                    time: Some(sim_time),
                    ..Default::default()
                };
                let full_output = egui_ctx.run(raw_input, |ui| {
                    egui::Window::new("Krapition").show(ui, |ui| {
                        ui.label(format!("entities: {} (2 nodes)", na + nb));
                        ui.label(format!("  node A: {na} / node B: {nb}"));
                        ui.label(format!("handoffs: {handoffs}"));
                        ui.label(format!("sim time: {sim_v:.2}s / step: {step}"));
                        ui.label(format!("GPU: {gpu_v}"));
                        ui.separator();
                        ui.label("色 = 所有ノード (A=橙 / B=青)");
                    });
                });
                let paint_jobs = egui_ctx.tessellate(full_output.shapes, 1.0);
                let frame = krapition_renderer::gpu::EguiFrame {
                    jobs: &paint_jobs,
                    textures_delta: &full_output.textures_delta,
                    screen: egui_wgpu::ScreenDescriptor {
                        size_in_pixels: [cw, ch],
                        pixels_per_point: ppp,
                    },
                };
                let bytes = r.render(cols, right.to_array(), up.to_array(), &instances, Some(frame))?;
                use std::io::Write;
                file.write_all(&bytes)?;
                frames_done += 1;
                fps_frames += 1;
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = handle.join();
        } else {
            // --- 単一チャンク（既存の挙動を画面なしで） ---
            let mut world = krapition_ecs::World::new();
            populate(
                &mut world,
                &generate_particles(
                    0xC0F6_EE42_5EED_0001,
                    &ParticleSpec {
                        count: entity_count(),
                        bounds: ([-60.0, 0.0, -60.0], [60.0, 80.0, 60.0]),
                        speed: (0.0, 6.0),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.4,
                    },
                ),
            );
            let mut chunk = Chunk::new(world, [0.0, -9.81, 0.0]);
            let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
            let mut file = std::io::BufWriter::new(cap);
            let mut mode_i = 0usize;
            let modes = DisplayMode::all();
            while frames_done < frames as u64 {
                sim_time += 1.0 / 60.0;
                let t0 = Instant::now();
                let _ = chunk.step_until(sim_time);
                let contacts = detect_collisions(chunk.world(), 2.0);
                resolve_contacts(chunk.world_mut(), &contacts);
                if follow {
                    if let Some((c, spread)) = cloud_stats(chunk.world()) {
                        let dist = 30.0f32.max(spread * 2.6);
                        camera.target = Vec3::new(c[0], c[1], c[2]);
                        if orbit {
                            let ang = (sim_time as f32) * 0.16;
                            camera.eye = camera.target
                                + Vec3::new(ang.cos() * dist, dist * 0.45, ang.sin() * dist);
                        } else {
                            let dir = (camera.eye - camera.target).normalize();
                            camera.eye = camera.target + dir * dist;
                        }
                    }
                }
                let mut instances = pack_instances(chunk.world(), &camera, entity_count());
                colorize(&mut instances, modes[mode_i], camera.eye, camera.far);
                if (escale - 1.0).abs() > f32::EPSILON {
                    for inst in instances.iter_mut() {
                        inst.scale *= escale;
                    }
                }
                if glow {
                    for inst in instances.iter_mut() {
                        inst.color = [inst.color[0] * 0.42, inst.color[1] * 0.42, inst.color[2] * 0.42];
                    }
                }
                let vp = camera.view_proj();
                let fwd = (camera.target - camera.eye).normalize();
                let right = fwd.cross(camera.up).normalize();
                let up = right.cross(fwd).normalize();
                let cols = vp.to_cols_array_2d();
                let entities = chunk.world().alive_count();
                let contacts_n = contacts.len();
                let elapsed = last_frame.elapsed().as_secs_f64();
                if elapsed >= 1.0 {
                    last_fps = fps_frames as f64 / elapsed;
                    fps_frames = 0;
                    last_frame = Instant::now();
                }
                let (sim_v, gpu_v) = (sim_time, r.adapter_name().to_string());
                let mode_name = modes[mode_i].name();
                let raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(1280.0, 720.0),
                    )),
                    time: Some(sim_time),
                    ..Default::default()
                };
                let full_output = egui_ctx.run(raw_input, |ui| {
                    egui::Window::new("Krapition").show(ui, |ui| {
                        ui.label(format!("entities: {entities}"));
                        ui.label(format!("sim time: {sim_v:.2}s"));
                        ui.label(format!("contacts: {contacts_n}"));
                        ui.label(format!("GPU: {gpu_v}"));
                        ui.separator();
                        ui.label(format!("Display mode: {mode_name}"));
                    });
                });
                let paint_jobs = egui_ctx.tessellate(full_output.shapes, 1.0);
                let frame = krapition_renderer::gpu::EguiFrame {
                    jobs: &paint_jobs,
                    textures_delta: &full_output.textures_delta,
                    screen: egui_wgpu::ScreenDescriptor {
                        size_in_pixels: [cw, ch],
                        pixels_per_point: ppp,
                    },
                };
                let bytes = r.render(cols, right.to_array(), up.to_array(), &instances, Some(frame))?;
                use std::io::Write;
                file.write_all(&bytes)?;
                frames_done += 1;
                fps_frames += 1;
                // モード自動切替（6秒ごと）
                if sim_time % 6.0 < 1.0 / 60.0 {
                    mode_i = (mode_i + 1) % modes.len();
                }
            }
        }
        println!(
            "capture done: {frames} frames in {:.1}s -> {dir}/capture.bgra",
            start.elapsed().as_secs_f64()
        );
        Ok(())
    })
}
