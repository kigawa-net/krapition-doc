//! Phase-5 demo viewer: particles + event-driven physics + wgpu view +
//! egui overlay (metrics, display modes).
//!
//! Requires a GPU + display to run. Headless CI only compile-checks this
//! binary (`cargo check -p krapition-viewer`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Vec3, Vec4};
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
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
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
    /// サンドボックス（ゲームデモ）: KRAPITION_SANDBOX=1 で有効。
    /// カーソルで吸引/反発、Space で粒子を生成できる。
    sandbox: bool,
    sb_point_px: Option<(f32, f32)>,
    sb_lmb: bool,
    sb_rmb: bool,
    sb_spawn: usize,
    sb_burst: u64,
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
            sandbox: std::env::var("KRAPITION_SANDBOX").map(|v| v == "1").unwrap_or(false),
            sb_point_px: None,
            sb_lmb: false,
            sb_rmb: false,
            sb_spawn: 0,
            sb_burst: 0,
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
        // サンドボックス（ゲームデモ）: 入力から吸引/反発/生成を適用してから 1 ステップ進める
        let mut sb_hud_mode = if self.sandbox { "待機" } else { "" };
        let mut sb_ring_world: Option<([f32; 3], SbMode)> = None;
        if self.sandbox {
            if let Some((px, py)) = self.sb_point_px {
                let size = window.inner_size();
                let (w, h) = (size.width.max(1) as f32, size.height.max(1) as f32);
                let ndc = [(px / w) * 2.0 - 1.0, 1.0 - (py / h) * 2.0];
                let fwd = (self.camera.target - self.camera.eye).normalize();
                let right = fwd.cross(self.camera.up).normalize();
                let upv = right.cross(fwd).normalize();
                let tan = (self.camera.fov_y_rad / 2.0).tan();
                let dir = (fwd
                    + right * (ndc[0] * tan * self.camera.aspect)
                    + upv * (ndc[1] * tan))
                    .normalize();
                // スラブ中心平面 (z=0) との交点 = 作用点
                if dir.z.abs() > 1e-4 {
                    let t = (0.0 - self.camera.eye.z) / dir.z;
                    if t > 0.0 {
                        let p = self.camera.eye + dir * t;
                        let point = [p.x as f64, p.y as f64, 0.0];
                        let mode = if self.sb_lmb { SbMode::Attract } else { SbMode::Repel };
                        let pressing = self.sb_lmb || self.sb_rmb;
                        if self.sb_spawn > 0 {
                            let n = self.sb_spawn;
                            let burst = self.sb_burst;
                            spawn_burst(chunk.world_mut(), point, n, burst);
                            self.sb_burst += 1;
                            self.sb_spawn = 0;
                        } else if pressing {
                            let sb = Sandbox { mode, point, radius: 30.0 };
                            let _ = sb.apply(chunk.world_mut(), SIM_SLICE);
                        }
                        sb_hud_mode = if pressing { mode.name() } else { "待機" };
                        sb_ring_world = Some(([p.x, p.y, 0.0], mode));
                    }
                }
            }
        }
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

        // サンドボックスのリング（ワールド → 画面投影、egui はポイント単位）
        let sandbox = self.sandbox;
        let sb_ring_pt = if let (true, Some((p, m))) = (self.sandbox, sb_ring_world) {
            let clip = vp * Vec4::new(p[0], p[1], p[2], 1.0);
            if clip.w > 1e-3 {
                let ndc = [clip.x / clip.w, clip.y / clip.w];
                let size = window.inner_size();
                let ppp = window.scale_factor() as f32;
                Some((
                    (ndc[0] * 0.5 + 0.5) * size.width as f32 / ppp,
                    (1.0 - (ndc[1] * 0.5 + 0.5)) * size.height as f32 / ppp,
                    m,
                ))
            } else {
                None
            }
        } else {
            None
        };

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
                if sandbox {
                    ui.label(format!("entities: {entities}"));
                    ui.label(format!("fps: {fps:.0}"));
                    ui.label(format!("sim time: {sim_time:.2}s"));
                    ui.label(format!("contacts: {contacts}"));
                    ui.separator();
                    ui.label(format!("mode: {sb_hud_mode}"));
                    ui.label("左クリック: 吸引 / 右クリック: 反発 / Space: 生成");
                } else {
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
                }
            });
            if let Some((sx, sy, m)) = sb_ring_pt {
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Foreground,
                    egui::Id::new("sb_ring"),
                ));
                let col = m.color();
                painter.circle_filled(egui::pos2(sx, sy), 4.0, col);
                painter.circle_stroke(egui::pos2(sx, sy), 30.0, egui::Stroke::new(2.0, col));
            }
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
        if self.sandbox {
            // サンドボックス: 薄いスラブ（z が薄いのでカーソル平面との交点が安定する）
            populate(
                &mut world,
                &generate_particles(
                    0xC0F6_EE42_5EED_0001,
                    &ParticleSpec {
                        count: entity_count(),
                        bounds: ([-45.0, 2.0, -6.0], [45.0, 58.0, 6.0]),
                        speed: (0.0, 2.0),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.5,
                    },
                ),
            );
            self.chunk = Some(Chunk::new(world, [0.0, 0.0, 0.0]));
            self.camera = Camera {
                eye: Vec3::new(0.0, 35.0, 118.0),
                target: Vec3::new(0.0, 30.0, 0.0),
                up: Vec3::Y,
                fov_y_rad: 0.95,
                aspect: 16.0 / 9.0,
                near: 0.1,
                far: 1000.0,
            };
        } else {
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
            WindowEvent::CursorMoved { position, .. } => {
                self.sb_point_px = Some((position.x as f32, position.y as f32));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                match (button, state) {
                    (MouseButton::Left, ElementState::Pressed) => self.sb_lmb = true,
                    (MouseButton::Left, ElementState::Released) => self.sb_lmb = false,
                    (MouseButton::Right, ElementState::Pressed) => self.sb_rmb = true,
                    (MouseButton::Right, ElementState::Released) => self.sb_rmb = false,
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::Space)
                {
                    self.sb_spawn = 2000;
                }
            }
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
    if std::env::var("KRAPITION_SANDBOX").map(|v| v == "1").unwrap_or(false) {
        return run_capture_sandbox(&dir, frames);
    }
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

// ===== サンドボックス（ゲームデモ） =====
//
// krapition を「ゲームの物理エンジン」として使う最小構成:
// - ポインタのワールド平面交点に吸引/反発の外力を速度インパルスとして適用
// - Space で粒子を生成（生成は World::spawn、クラスタでは所有ノードに生えて
//   境界を跨ぐ分は handoff で自動配られる）
// - 2ノード構成では粒子を所有ノードの色で描画するので、所有権の移動がそのまま
//   ゲームの見た目になる

#[derive(Clone, Copy, PartialEq, Debug)]
enum SbMode {
    Attract,
    Repel,
}

impl SbMode {
    fn name(&self) -> &'static str {
        match self {
            SbMode::Attract => "吸引 (左クリック)",
            SbMode::Repel => "反発 (右クリック)",
        }
    }
    fn color(&self) -> egui::Color32 {
        match self {
            SbMode::Attract => egui::Color32::from_rgba_unmultiplied(255, 210, 120, 230),
            SbMode::Repel => egui::Color32::from_rgba_unmultiplied(120, 200, 255, 230),
        }
    }
}

/// 指定点の半径 r 以内に吸引/反発を適用する。戻り値は作用した粒子数。
#[derive(Clone, Copy)]
struct Sandbox {
    mode: SbMode,
    point: [f64; 3],
    radius: f64,
}

impl Sandbox {
    const ATTRACT: f32 = 130.0;
    const REPEL: f32 = -150.0;

    fn apply(&self, world: &mut krapition_ecs::World, dt: f64) -> usize {
        let r = self.radius;
        let pos = world.col_pos().to_vec();
        let alive = world.col_alive().to_vec();
        let c = self.point;
        let mut touched: Vec<(usize, [f32; 3], f32)> = Vec::new();
        for (i, a) in alive.iter().enumerate() {
            if !*a {
                continue;
            }
            let p = pos[i];
            let d = [c[0] - p[0], c[1] - p[1], c[2] - p[2]];
            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if d2 > r * r || d2 < 1e-9 {
                continue;
            }
            let dist = d2.sqrt();
            let fall = (1.0 - dist / r) as f32;
            let inv = (1.0 / dist) as f32;
            touched.push((
                i,
                [(d[0] as f32) * inv, (d[1] as f32) * inv, (d[2] as f32) * inv],
                fall,
            ));
        }
        let a = match self.mode {
            SbMode::Attract => Self::ATTRACT,
            SbMode::Repel => Self::REPEL,
        };
        let vel = world.col_vel_mut();
        for (i, dir, fall) in &touched {
            let v = &mut vel[*i];
            let s = a * fall * dt as f32;
            // 半径内だけ軽く減衰させる（吸引時に過剰に加速しない）
            v[0] = v[0] * 0.97 + dir[0] * s;
            v[1] = v[1] * 0.97 + dir[1] * s;
            v[2] = v[2] * 0.97 + dir[2] * s;
        }
        touched.len()
    }
}

/// サンドボックスの生成: center の周囲に count 個の粒子をばらまく。
/// burst（ステップ番号）から種を作り、初期生成と ID が衝突しない専用領域で振る。
fn spawn_burst(world: &mut krapition_ecs::World, center: [f64; 3], count: usize, burst: u64) {
    let spec = ParticleSpec {
        count,
        bounds: (
            [center[0] - 7.0, center[1] - 7.0, center[2] - 2.5],
            [center[0] + 7.0, center[1] + 7.0, center[2] + 2.5],
        ),
        speed: (0.5, 3.5),
        radius: 0.5,
        mass: 1.0,
        restitution: 0.5,
    };
    let seed = 0x5A00_0000_0000_0001u64.wrapping_add(burst);
    populate(world, &generate_particles(seed, &spec));
}

/// 撮影用の演出スクリプト: (モード, 作用点, 生成数)。
fn sb_timeline(t: f64, prev_t: f64) -> (SbMode, [f64; 3], usize) {
    let crossed = |at: f64| prev_t < at && t >= at;
    if crossed(7.0) {
        return (SbMode::Attract, [100.0, 50.0, 50.0], 2000);
    }
    if crossed(11.5) {
        return (SbMode::Attract, [70.0, 50.0, 50.0], 2000);
    }
    if t < 3.0 {
        (SbMode::Attract, [55.0, 55.0, 50.0])
    } else if t < 4.0 {
        (SbMode::Repel, [100.0, 50.0, 50.0])
    } else if t < 7.0 {
        let a = (t - 4.0) * 0.8;
        (SbMode::Attract, [100.0 + a.cos() * 30.0, 55.0 + a.sin() * 15.0, 50.0])
    } else if t < 10.0 {
        (SbMode::Attract, [140.0, 50.0, 50.0])
    } else if t < 11.0 {
        (SbMode::Repel, [140.0, 50.0, 50.0])
    } else if t < 14.0 {
        (SbMode::Attract, [70.0, 60.0, 50.0])
    } else if t < 15.0 {
        (SbMode::Repel, [100.0, 50.0, 50.0])
    } else {
        let a = (t - 15.0) * 0.8;
        (SbMode::Attract, [100.0 + a.cos() * 25.0, 55.0 + a.sin() * 12.0, 50.0])
    }
    .into_tuple()
}

trait IntoTuple {
    fn into_tuple(self) -> (SbMode, [f64; 3], usize);
}
impl IntoTuple for (SbMode, [f64; 3]) {
    fn into_tuple(self) -> (SbMode, [f64; 3], usize) {
        (self.0, self.1, 0)
    }
}
impl IntoTuple for (SbMode, [f64; 3], usize) {
    fn into_tuple(self) -> (SbMode, [f64; 3], usize) {
        self
    }
}

/// サンドボックス（2ノード）のスナップショット。
#[derive(Default, Clone)]
struct SbSnap {
    a: Vec<[f32; 3]>,
    b: Vec<[f32; 3]>,
    handoffs: usize,
    step: usize,
    sim: f64,
    mode: &'static str,
    point: [f32; 3],
    spawned: usize,
}

fn spawn_sandbox_cluster(
    entities_per_chunk: usize,
    snap: std::sync::Arc<std::sync::RwLock<SbSnap>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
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
            const C1: u64 = 1;
            const C2: u64 = 2;
            let b1 = Bounds { min: [0.0, 0.0, 0.0], max: [100.0, 100.0, 100.0] };
            let b2 = Bounds { min: [100.0, 0.0, 0.0], max: [200.0, 100.0, 100.0] };
            // 薄いスラブに初期配置（両ノード半分ずつ。所有ノードの色で分かれて見える）
            let mut w1 = krapition_ecs::World::new();
            populate(
                &mut w1,
                &generate_particles(
                    0x5B0C_0001,
                    &ParticleSpec {
                        count: entities_per_chunk,
                        bounds: ([15.0, 22.0, 45.0], [85.0, 80.0, 55.0]),
                        speed: (0.5, 2.0),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.5,
                    },
                ),
            );
            let mut w2 = krapition_ecs::World::new();
            populate(
                &mut w2,
                &generate_particles(
                    0x5B0C_0002,
                    &ParticleSpec {
                        count: entities_per_chunk,
                        bounds: ([115.0, 22.0, 45.0], [185.0, 80.0, 55.0]),
                        speed: (0.5, 2.0),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.5,
                    },
                ),
            );
            a.add_active_chunk(C1, Chunk::new(w1, [0.0, 0.0, 0.0]), 1).await;
            a.set_bounds(C1, b1).await;
            b.add_active_chunk(C2, Chunk::new(w2, [0.0, 0.0, 0.0]), 1).await;
            b.set_bounds(C2, b2).await;
            a.add_neighbor(C1, Neighbor { chunk: C2, owner: b.my_id(), bounds: b2 }).await;
            b.add_neighbor(C2, Neighbor { chunk: C1, owner: a.my_id(), bounds: b1 }).await;

            let dt = 1.0 / 60.0;
            let mut wall = tokio::time::interval(Duration::from_millis(16));
            let mut t = 0.0f64;
            let mut prev_t = 0.0f64;
            let mut handoffs = 0usize;
            let mut step = 0usize;
            let mut spawned = 0usize;
            loop {
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                wall.tick().await;
                prev_t = t;
                t += dt;
                step += 1;
                let (mode, point, spawn_n) = sb_timeline(t, prev_t);
                if spawn_n > 0 {
                    // 生成点を所有するノードに生やす。境界付近なら越境分は
                    // sync_round の handoff で自動的に配られる。
                    let (owner, cid) = if point[0] < 100.0 { (&a, C1) } else { (&b, C2) };
                    let p = point;
                    let n = spawn_n;
                    let burst = step as u64;
                    owner
                        .with_world_mut(cid, move |w| {
                            spawn_burst(w, p, n, burst);
                        })
                        .await;
                    spawned += spawn_n;
                }
                let sb = Sandbox { mode, point, radius: 40.0 };
                let _ = a.with_world_mut(C1, |w| {
                    sb.apply(w, dt);
                })
                .await;
                let _ = b.with_world_mut(C2, |w| {
                    sb.apply(w, dt);
                })
                .await;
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
                let mut s = SbSnap {
                    handoffs,
                    step,
                    sim: t,
                    mode: mode.name(),
                    point: [point[0] as f32, point[1] as f32, point[2] as f32],
                    spawned,
                    ..Default::default()
                };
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
            }
            a.shutdown().await;
            b.shutdown().await;
        });
    })
}

/// 画面なしサンドボックス撮影: KRAPITION_CAPTURE=<dir> + KRAPITION_SANDBOX=1。
fn run_capture_sandbox(dir: &str, frames: usize) -> Result<(), Box<dyn std::error::Error>> {
    let glow = std::env::var("KRAPITION_GLOW").map(|v| v == "1").unwrap_or(false);
    let (cw, ch) = std::env::var("KRAPITION_CAPTURE_SIZE")
        .ok()
        .and_then(|v| {
            let mut it = v.split('x');
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        })
        .unwrap_or((1280, 720));
    let ppp = cw as f32 / 1280.0;
    let per_chunk = entity_count() / 2;
    std::fs::create_dir_all(dir)?;
    pollster::block_on(async move {
        let mut r = OffscreenRenderer::new(cw, ch).await.expect("offscreen renderer");
        let egui_ctx = Renderer::egui_context();
        let mut camera = Camera {
            eye: Vec3::new(100.0, 75.0, 170.0),
            target: Vec3::new(100.0, 50.0, 50.0),
            up: Vec3::Y,
            fov_y_rad: 0.94,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let snap = std::sync::Arc::new(std::sync::RwLock::new(SbSnap::default()));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let handle = spawn_sandbox_cluster(per_chunk, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        let mut frames_done = 0u64;
        let mut sim_time = 0f64;
        let start = Instant::now();
        while frames_done < frames as u64 {
            // 壁時計 30fps に合わせる。物理スレッドは 60 step/s（=1倍速）で進むので
            // 動画の時間軸とシミュレーションの時間軸が一致する（演出は実時間で再生）
            let target = start + Duration::from_secs_f64(frames_done as f64 / 30.0);
            let now = Instant::now();
            if now < target {
                std::thread::sleep(target - now);
            }
            sim_time += 1.0 / 30.0;
            let (sa, sb_pos, handoffs, step, sim, mode_name, point, spawned) = {
                let s = snap.read().unwrap();
                (
                    s.a.clone(),
                    s.b.clone(),
                    s.handoffs,
                    s.step,
                    s.sim,
                    s.mode,
                    s.point,
                    s.spawned,
                )
            };
            let mut instances =
                pack_owner_instances(&sa, &sb_pos, &camera, entity_count(), glow, 1.0);
            let vp = camera.view_proj();
            let fwd = (camera.target - camera.eye).normalize();
            let right = fwd.cross(camera.up).normalize();
            let up = right.cross(fwd).normalize();
            let cols = vp.to_cols_array_2d();
            let total = sa.len() + sb_pos.len();
            let gpu_v = r.adapter_name().to_string();
            let ring = {
                let clip = vp * Vec4::new(point[0], point[1], point[2], 1.0);
                if clip.w > 1e-3 {
                    let ndc = [clip.x / clip.w, clip.y / clip.w];
                    Some((
                        (ndc[0] * 0.5 + 0.5) * cw as f32 / ppp,
                        (1.0 - (ndc[1] * 0.5 + 0.5)) * ch as f32 / ppp,
                    ))
                } else {
                    None
                }
            };
            let ring_col = if mode_name.starts_with("反発") {
                egui::Color32::from_rgba_unmultiplied(120, 200, 255, 230)
            } else {
                egui::Color32::from_rgba_unmultiplied(255, 210, 120, 230)
            };
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(cw as f32, ch as f32),
                )),
                time: Some(sim_time),
                ..Default::default()
            };
            let full_output = egui_ctx.run(raw_input, |ctx| {
                egui::Window::new("Sandbox — 2 nodes").show(ctx, |ui| {
                    ui.label(format!("entities: {total} (+{spawned} spawned)"));
                    ui.label(format!("handoffs: {handoffs}"));
                    ui.label(format!("sim time: {sim:.2}s / step: {step}"));
                    ui.label(format!("mode: {mode_name}"));
                    ui.label(format!("GPU: {gpu_v}"));
                    ui.separator();
                    ui.label("色 = 所有ノード (A=橙 / B=青)");
                    ui.label("左クリック: 吸引 / 右クリック: 反発 / Space: 生成");
                });
                if let Some((sx, sy)) = ring {
                    let painter = ctx.layer_painter(egui::LayerId::new(
                        egui::Order::Foreground,
                        egui::Id::new("sb_ring"),
                    ));
                    painter.circle_filled(egui::pos2(sx, sy), 4.0, ring_col);
                    painter.circle_stroke(egui::pos2(sx, sy), 34.0, egui::Stroke::new(2.0, ring_col));
                }
            });
            let paint_jobs = egui_ctx.tessellate(full_output.shapes, ppp);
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
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = handle.join();
        println!(
            "capture done: {frames} frames in {:.1}s -> {dir}/capture.bgra",
            start.elapsed().as_secs_f64()
        );
        Ok(())
    })
}
