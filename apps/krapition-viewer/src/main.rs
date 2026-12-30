//! Phase-5 demo viewer: particles + event-driven physics + wgpu view +
//! egui overlay (metrics, display modes).
//!
//! Requires a GPU + display to run. Headless CI only compile-checks this
//! binary (`cargo check -p krapition-viewer`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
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
    mesh::{MeshInstance, MeshSet},
    pack_instances,
};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

mod balance;
mod mmo;
mod mmo_real;
mod mmo_world;
mod resize;
mod weapon;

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
    Mixed,
}

impl DisplayMode {
    fn all() -> [DisplayMode; 4] {
        [
            DisplayMode::Speed,
            DisplayMode::Uniform,
            DisplayMode::Depth,
            DisplayMode::Mixed,
        ]
    }
    fn name(&self) -> &'static str {
        match self {
            DisplayMode::Speed => "Speed",
            DisplayMode::Uniform => "Uniform",
            DisplayMode::Depth => "Depth",
            DisplayMode::Mixed => "Mixed",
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
        // 素材色: スロット順のハッシュで小物ごとに色を変える（部屋モード用）
        DisplayMode::Mixed => {
            const PALETTE: [[f32; 3]; 8] = [
                [0.91, 0.55, 0.25],
                [0.35, 0.75, 0.75],
                [0.95, 0.85, 0.35],
                [0.85, 0.45, 0.6],
                [0.45, 0.8, 0.45],
                [0.5, 0.6, 0.9],
                [0.9, 0.9, 0.92],
                [0.75, 0.45, 0.3],
            ];
            for (k, inst) in instances.iter_mut().enumerate() {
                let h = (k as u32).wrapping_mul(2654435761);
                inst.color = PALETTE[((h >> 8) as usize) % PALETTE.len()];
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
    /// 部屋シーン（家具・小物）: KRAPITION_ROOM=1 で有効（sandbox の変種）。
    room: bool,
    sb_point_px: Option<(f32, f32)>,
    sb_lmb: bool,
    sb_rmb: bool,
    sb_prev_rmb: bool,
    sb_prev_point: Option<[f64; 3]>,
    /// Space 長押し: 砂を連続注入
    sb_pour_held: bool,
    /// E 長押し: カーソル周囲の粒子を消す（消しゴム）
    sb_erase: bool,
    sb_zoom: f32,
    sb_pan: [f32; 2],
    sb_pan_keys: [bool; 4],
    sb_pause: bool,
    sb_reset: bool,
    sb_frame: u64,
    sb_burst: u64,
    /// 1-5 キー: 図形スタンプのリクエスト（丸/四角/三角/星/ハート）
    sb_stamp_req: Option<u8>,
    /// 6 キー: 攻城兵器の組立リクエスト
    sb_machine_req: bool,
    /// 7 キー: 城の構築リクエスト
    sb_castle_req: bool,
    /// A/D キー: 走行（0 / +1）
    sb_drive_keys: [bool; 2],
    /// 組み立てた兵器（走行の対象）
    sb_vehicle: Option<Machine>,
    /// 武器ゲーム（KRAPITION_WEAPON=1）
    weapon: bool,
    /// 1-4 キー: 武器パーツの組立リクエスト（1=柄で新規武器）
    sb_part_req: Option<u8>,
    /// 5/6/7 キー: オブジェクト配置（箱 / 樽 / ダミー）
    sb_obj_req: Option<u8>,
    /// 組み立て中の武器（グリップ・パーツ）
    weapon_state: Option<weapon::WeaponState>,
    /// 配置済みオブジェクト
    objects: Vec<weapon::ObjectDef>,
    /// 武器ごとの ID 空間（パーツ間で EntityId を共有する）
    sb_weapon_seed: u64,
    /// OBJ メセット（床・オブジェクト・武器の3Dモデル）
    mesh_set: MeshSet,
    /// 武器の向き（グリップ→先端の単位ベクトル）
    weapon_dir: [f64; 3],
    /// AUTOTEST の発火済みビット（pulse を一度だけにする）
    sb_at_fired: u32,
    /// MMO ワールドのモデル表示（KRAPITION_MMO_WORLD=1、ウィンドウで操作）
    mmo_world: bool,
    /// MMO リアルワールド（KRAPITION_MMO_REAL=1、ウィンドウで操作）
    mmo_real: bool,
    mmo_snap: Option<Arc<RwLock<mmo_world::MmoWorldSnap>>>,
    mmo_tick: Option<tokio::sync::mpsc::UnboundedSender<()>>,
    mmo_stop: Option<Arc<AtomicBool>>,
    mmo_handle: Option<JoinHandle<()>>,
    /// カメラの注視点・向き（yaw=0 で +z から -z を見る）・距離
    mmo_target: Vec3,
    mmo_yaw: f32,
    mmo_pitch: f32,
    mmo_dist: f32,
    mmo_dragging: bool,
    mmo_last_cursor: Option<(f32, f32)>,
    /// W/S/A/D/Q/E の押下状態
    mmo_keys: [bool; 6],
    /// シミュレーションに要求済みの step（1 フレームに 1 ステップに抑える）
    mmo_ticked_step: usize,
}

impl App {
    fn new() -> Self {
        let mmo_real = std::env::var("KRAPITION_MMO_REAL")
            .map(|v| v == "1")
            .unwrap_or(false);
        let mmo_world = !mmo_real
            && std::env::var("KRAPITION_MMO_WORLD")
                .map(|v| v == "1")
                .unwrap_or(false);
        let mesh_set = if mmo_real {
            mmo_real::mesh_set_public()
        } else if mmo_world {
            mmo_world::mesh_set()
        } else {
            weapon::mesh_set()
        };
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
            sandbox: std::env::var("KRAPITION_SANDBOX").map(|v| v == "1").unwrap_or(false)
                || std::env::var("KRAPITION_ROOM").map(|v| v == "1").unwrap_or(false)
                || std::env::var("KRAPITION_WEAPON").map(|v| v == "1").unwrap_or(false),
            weapon: std::env::var("KRAPITION_WEAPON").map(|v| v == "1").unwrap_or(false),
            sb_part_req: None,
            sb_obj_req: None,
            weapon_state: None,
            objects: Vec::new(),
            sb_weapon_seed: 0,
            mesh_set,
            weapon_dir: [0.0, 1.0, 0.0],
            sb_at_fired: 0,
            mmo_world,
            mmo_real,
            mmo_snap: None,
            mmo_tick: None,
            mmo_stop: None,
            mmo_handle: None,
            mmo_target: Vec3::new(90.0, 6.0, 32.0),
            mmo_yaw: 0.0,
            mmo_pitch: 0.343,
            mmo_dist: 150.0,
            mmo_dragging: false,
            mmo_last_cursor: None,
            mmo_keys: [false; 6],
            mmo_ticked_step: 0,
            room: std::env::var("KRAPITION_ROOM").map(|v| v == "1").unwrap_or(false),
            sb_point_px: None,
            sb_lmb: false,
            sb_rmb: false,
            sb_prev_rmb: false,
            sb_prev_point: None,
            sb_pour_held: false,
            sb_erase: false,
            sb_zoom: 1.0,
            sb_pan: [0.0, 0.0],
            sb_pan_keys: [false; 4],
            sb_pause: false,
            sb_reset: false,
            sb_frame: 0,
            sb_burst: 0,
            sb_stamp_req: None,
            sb_machine_req: false,
            sb_castle_req: false,
            sb_drive_keys: [false; 2],
            sb_vehicle: None,
            cycle_sec: std::env::var("KRAPITION_CYCLE_SEC")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0),
        }
    }

    fn redraw(&mut self) {
        if self.mmo_world || self.mmo_real {
            self.redraw_mmo_world();
            return;
        }
        let (Some(window), Some(renderer), Some(chunk)) =
            (&self.window, &mut self.renderer, &mut self.chunk)
        else {
            return;
        };
        // サンドボックス（リアル指向）: 生成/押し出しイベントを適用して 1 ステップ進め、
        // そのあとで固体球カーソルと床・壁のシーン衝突（ゲーム側）を解決する
        let mut sb_hud_mode = if self.sandbox { SbMode::Idle.name() } else { "" };
        let mut sb_cursor: Option<Sandbox> = None;
        let mut sb_cursor_world: Option<[f32; 3]> = None;
        // 武器ゲーム: カーソル＝手（グリップ）の位置と速度
        let mut weapon_hand: Option<[f64; 3]> = None;
        let mut weapon_hand_vel: Option<[f32; 3]> = None;
        let mut sb_ball_mode = SbMode::Idle;
        if self.sandbox {
            // ヘッドレス動作確認用: 入力を自動生成してインタラクティブ経路そのものを
            // 検証する（Xvfb 上でのスモークテスト用。通常の遊び方は実入力を使う）
            if std::env::var("KRAPITION_SANDBOX_AUTOTEST")
                .map(|v| v == "1")
                .unwrap_or(false)
            {
                let t = self.sim_time;
                self.sb_lmb = t > 1.0 && t < 4.0;
                self.sb_pour_held = t > 4.5 && t < 6.5;
                self.sb_erase = t > 7.0 && t < 8.5;
                self.sb_rmb = (t * 3.0).fract() < 0.05;
                self.sb_pan_keys[0] = t > 9.0;
                self.sb_zoom = 1.0 + 0.3 * ((t * 0.5).sin() as f32);
                // 図形スタンプ（丸・星・ハート）— 武器モードでは使わない
                self.sb_stamp_req = if !self.weapon
                    && (t * 2.0).fract() < 0.03
                    && t > 0.5
                    && t < 9.0
                {
                    Some(1 + ((t * 2.0) as u8) % 5)
                } else {
                    None
                };
                // 攻城兵器: 組立 → 城 → 走行（ヘッドレス検証）— 武器モード外のみ
                self.sb_machine_req = !self.weapon && t > 10.0 && t < 10.2;
                self.sb_castle_req = !self.weapon && t > 11.0 && t < 11.2;
                self.sb_drive_keys = [false, !self.weapon && t > 11.5 && t < 16.0];
                // 武器ゲーム: 部品を順に組み立ててオブジェクトを1個配置。
                // 一度だけ発火しないと pulse ウィンドウ中の全フレームで重複生成される
                if self.weapon {
                    let mut f = self.sb_at_fired;
                    let mut once = |bit: u32, at: f64| -> bool {
                        if t >= at && (f & bit) == 0 {
                            f |= bit;
                            true
                        } else {
                            false
                        }
                    };
                    if self.sb_part_req.is_none() {
                        if once(1 << 0, 0.3) {
                            self.sb_part_req = Some(1);
                        } else if once(1 << 1, 0.6) {
                            self.sb_part_req = Some(2);
                        } else if once(1 << 2, 0.9) {
                            self.sb_part_req = Some(3);
                        } else if once(1 << 3, 1.2) {
                            self.sb_part_req = Some(4);
                        }
                    }
                    if self.sb_obj_req.is_none() && once(1 << 4, 2.0) {
                        self.sb_obj_req = Some(5);
                    }
                    self.sb_at_fired = f;
                } else {
                    self.sb_part_req = None;
                    self.sb_obj_req = None;
                }
                let px = 640.0 + 220.0 * (t as f32 * 0.8).sin();
                let py = 400.0 + 140.0 * (t as f32 * 0.6).cos();
                self.sb_point_px = Some((px, py));
            }
            // ゲームカメラ: 矢印キーでパン、ホイールでズーム
            if self.sb_pan_keys[0] {
                self.sb_pan[0] -= 1.6;
            }
            if self.sb_pan_keys[1] {
                self.sb_pan[0] += 1.6;
            }
            if self.sb_pan_keys[2] {
                self.sb_pan[1] += 1.0;
            }
            if self.sb_pan_keys[3] {
                self.sb_pan[1] -= 1.0;
            }
            self.sb_pan[0] = self.sb_pan[0].clamp(-40.0, 40.0);
            self.sb_pan[1] = self.sb_pan[1].clamp(-6.0, 46.0);
            let dist = 112.0 * self.sb_zoom;
            self.camera.target = Vec3::new(self.sb_pan[0], self.sb_pan[1] + 24.0, 0.0);
            self.camera.eye = self.camera.target + Vec3::new(0.0, 10.0 * self.sb_zoom, dist);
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
                        let mut point = [p.x as f64, p.y as f64, 0.0];
                        if self.weapon {
                            // 手が床下に潜らないようクランプ（組立・グリップ共通）
                            point[1] = point[1].max(1.5);
                        }
                        // カーソル速度（前フレームとの差分）→ 固体球の運動量になる
                        let cv = match self.sb_prev_point {
                            Some(q) => [
                                ((point[0] - q[0]) / SIM_SLICE) as f32,
                                ((point[1] - q[1]) / SIM_SLICE) as f32,
                                0.0,
                            ],
                            None => [0.0; 3],
                        };
                        self.sb_prev_point = Some(point);
                        // ツール（複数同時なら後勝ちで表示）
                        let ball_r = if self.room { 2.5 } else { 8.0 };
                        let mut tool = SbMode::Idle;
                        if self.sb_erase && !self.weapon {
                            let er = if self.room { 3.5 } else { 12.0 };
                            let _ = chunk.world_mut().remove_radius(point, er);
                            tool = SbMode::Erase;
                        }
                        if self.weapon {
                            // 武器ゲーム: カーソルがそのまま「手」になる
                            weapon_hand = Some(point);
                            weapon_hand_vel = Some(cv);
                            let sp = (cv[0] * cv[0] + cv[1] * cv[1]).sqrt();
                            if self.weapon_state.is_some() && sp > 2.0 {
                                tool = SbMode::Swing;
                            }
                        }
                        if let Some(kind) = self.sb_part_req.take() {
                            // 1-4: 武器のパーツを組み立てる（1 で新規武器）。
                            // グリップが無ければ先に柄を作る（どのキーからでも始められる）
                            let has_handle = self
                                .weapon_state
                                .as_ref()
                                .map_or(false, |w| w.grip.is_some());
                            if self.sb_weapon_seed == 0 || (kind == 1 && has_handle) {
                                if let Some(old) = &self.weapon_state {
                                    for id in &old.balls {
                                        chunk.world_mut().despawn(*id);
                                    }
                                }
                                self.sb_weapon_seed =
                                    0x6D00_0000_0000_0001u64.wrapping_add(self.sb_burst);
                                self.sb_burst += 1;
                                self.weapon_state = None;
                            }
                            let seed = self.sb_weapon_seed;
                            let need_handle = self
                                .weapon_state
                                .as_ref()
                                .map_or(true, |w| w.grip.is_none());
                            if need_handle {
                                let bp = weapon::build_part(chunk.world_mut(), 1, point, seed);
                                let mut st = self.weapon_state.take().unwrap_or_default();
                                st.ingest(bp);
                                self.weapon_state = Some(st);
                            }
                            if kind != 1 {
                                let bp = weapon::build_part(chunk.world_mut(), kind, point, seed);
                                if let Some(st) = &mut self.weapon_state {
                                    st.ingest(bp);
                                }
                            }
                            tool = SbMode::Build;
                        }
                        if let Some(kind) = self.sb_obj_req.take() {
                            // 5-7: オブジェクトを配置（箱 / 樽 / ダミー）
                            let y = match kind {
                                6 => 2.0,
                                7 => 1.4,
                                _ => 1.32,
                            };
                            let burst = self.sb_burst;
                            self.sb_burst += 1;
                            let def = weapon::spawn_object(
                                chunk.world_mut(),
                                kind,
                                [point[0].clamp(-40.0, 40.0), y, 0.0],
                                0x6F00_0000_0000_0001u64.wrapping_add(burst),
                            );
                            self.objects.push(def);
                            tool = SbMode::Build;
                        }
                        if let Some(kind) = self.sb_stamp_req.take() {
                            // 1-5: 好きな形の図形（球の塊 + ボンド）を置く
                            let pr = if self.room { 0.8 } else { 0.65 };
                            let burst = self.sb_burst;
                            let _ = sb_stamp(chunk.world_mut(), kind, point, pr, burst);
                            self.sb_burst += 1;
                            tool = SbMode::Stamp;
                        }
                        if std::mem::take(&mut self.sb_machine_req) {
                            // 6: 攻城兵器を組み立てる（車体→車輪→ラム）
                            let burst = self.sb_burst;
                            let origin = [point[0].clamp(-34.0, 12.0), 0.0, 0.0];
                            let mut m = Machine::default();
                            for p in 1..=3u8 {
                                let part =
                                    sb_machine_part(chunk.world_mut(), p, origin, burst, &m.hubs);
                                m.chassis.extend(part.chassis);
                                m.hubs.extend(part.hubs);
                                m.wheels.extend(part.wheels);
                            }
                            self.sb_vehicle = Some(m);
                            self.sb_burst += 1;
                            tool = SbMode::Build;
                        }
                        if std::mem::take(&mut self.sb_castle_req) {
                            // 7: 城を組む（カーソル位置の床に）
                            let burst = self.sb_burst;
                            let _ = sb_castle(
                                chunk.world_mut(),
                                [point[0], 0.0, -0.95],
                                burst,
                            );
                            self.sb_burst += 1;
                            tool = SbMode::Build;
                        }
                        if self.sb_pour_held && !self.weapon {
                            // Space 長押し: カーソル上空から連続注入
                            let y_top = if self.room {
                                (point[1] + 14.0).min(27.0)
                            } else {
                                (point[1] + 24.0).min(88.0)
                            };
                            let burst = self.sb_burst;
                            let pr = if self.room { 0.7 } else { 0.5 };
                            sb_pour(chunk.world_mut(), point[0], y_top, 120, pr, burst);
                            self.sb_burst += 1;
                            tool = SbMode::Pour;
                        }
                        if !self.weapon && self.sb_rmb && !self.sb_prev_rmb {
                            // 右クリック押下の瞬間に一度だけ押し出す
                            let (tr, ts) = if self.room { (12.0, 45.0) } else { (35.0, 55.0) };
                            sb_thrust(chunk.world_mut(), point, tr, ts);
                            tool = SbMode::Thrust;
                        }
                        if self.sb_lmb && !self.weapon {
                            if tool == SbMode::Idle {
                                tool = SbMode::Push;
                            }
                            sb_cursor = Some(Sandbox { point, vel: cv, radius: ball_r });
                        }
                        sb_hud_mode = tool.name();
                        sb_ball_mode = tool;
                        sb_cursor_world = Some([p.x, p.y, 0.0]);
                    }
                }
            }
        }
        let step_start = Instant::now();
        let stepped = !self.sandbox || !self.sb_pause;
        if stepped {
            self.sim_time += SIM_SLICE;
            if chunk.step_until(self.sim_time).is_err() {
                return;
            }
        }
        let mut contacts = Vec::new();
        if !self.sandbox {
            contacts = detect_collisions(chunk.world(), 2.0);
            resolve_contacts(chunk.world_mut(), &contacts);
            self.last_contacts = contacts.len();
        } else if stepped && self.weapon {
            // 武器ゲーム: 手でグリップ+先端を駆動（剛体）→ ボンド → 接触 → 床・壁
            if let (Some(h), Some(st)) = (weapon_hand, &self.weapon_state) {
                if let Some(grip) = st.grip {
                    let hv = weapon_hand_vel.unwrap_or([0.0; 3]);
                    weapon::update_dir(
                        &mut self.weapon_dir,
                        [hv[0] as f64, hv[1] as f64, hv[2] as f64],
                    );
                    let d = self.weapon_dir;
                    let (top, len) = st.spine.unwrap_or((grip, 0.0));
                    let tip_pos = [h[0] + d[0] * len, h[1] + d[1] * len, h[2] + d[2] * len];
                    weapon::apply_hand(chunk.world_mut(), grip, top, h, tip_pos, hv);
                }
            }
            let _ = chunk.world_mut().solve_bonds(6);
            contacts = detect_collisions(chunk.world(), 2.5);
            resolve_contacts(chunk.world_mut(), &contacts);
            let _ = chunk.world_mut().solve_bonds(4);
            self.last_contacts = contacts.len();
            let _ = chunk
                .world_mut()
                .confine_box([-45.0, 0.0, -6.0], [45.0, 100.0, 6.0], 0.1, 0.15);
            self.sb_frame += 1;
        } else if stepped {
            // シーン衝突（ゲーム側）: 家具（静的箱）→ 固体球カーソル → 床・壁
            if self.room {
                let _ = chunk.world_mut().collide_static_boxes();
            }
            if let Some(sb) = sb_cursor {
                let _ = sb.interact(chunk.world_mut(), 0.2);
            }
            if self.room {
                let _ = chunk
                    .world_mut()
                    .confine_box([-25.0, 0.0, -15.0], [25.0, 30.0, 15.0], 0.1, 0.05);
            } else {
                let _ = chunk
                    .world_mut()
                    .confine_box([-45.0, 0.0, -6.0], [45.0, 100.0, 6.0], 0.12, 0.06);
            }
            // 粒子間接触（数が多いときは 1 フレームおきで負荷を抑える）
            self.sb_frame += 1;
            if self.room {
                let _ = chunk.world_mut().solve_bonds(3);
                let contacts = detect_collisions(chunk.world(), 3.0);
                resolve_contacts(chunk.world_mut(), &contacts);
                let _ = chunk.world_mut().solve_bonds(2);
                self.last_contacts = contacts.len();
            } else if chunk.world().alive_count() < 8000 || self.sb_frame.is_multiple_of(2) {
                let _ = chunk.world_mut().solve_bonds(3);
                contacts = detect_collisions(chunk.world(), 1.3);
                resolve_contacts(chunk.world_mut(), &contacts);
                let _ = chunk.world_mut().solve_bonds(2);
                self.last_contacts = contacts.len();
            }
            // 攻城兵器の走行（A/D）: 車体に駆動力 + 車輪の転がり速度ブレンド
            let drive_dir =
                (self.sb_drive_keys[1] as i32 - self.sb_drive_keys[0] as i32) as f64;
            if let Some(v) = &self.sb_vehicle {
                if drive_dir != 0.0 {
                    sb_drive(chunk.world_mut(), v, drive_dir, 76.0, SIM_SLICE);
                }
                // ボンドは位置しか直さないので、支えられた球の速度が重力で
                // 伸びるのを防ぐ減衰も毎チック掛ける（砂には触らない）
                sb_damp_machine(chunk.world_mut(), v, 0.94);
            }
        }
        self.sb_prev_rmb = self.sb_rmb;
        // リセット（R）: 世界を初期状態から作り直す
        if self.sandbox && self.sb_reset {
            self.sb_reset = false;
            self.sb_vehicle = None;
            let mut w = krapition_ecs::World::new();
            if self.weapon {
                // 武器ゲーム: シーンを作り直す
                self.weapon_state = None;
                self.objects.clear();
                self.sb_weapon_seed = 0;
                spawn_initial_objects(&mut w, &mut self.objects);
            } else {
                populate(
                    &mut w,
                    &generate_particles(
                        0xC0F6_EE42_5EED_0001,
                        &ParticleSpec {
                            count: entity_count(),
                            bounds: ([-40.0, 4.0, -5.0], [40.0, 42.0, 5.0]),
                            speed: (0.0, 1.0),
                            radius: 0.5,
                            mass: 1.0,
                            restitution: 0.15,
                        },
                    ),
                );
            }
            *chunk = Chunk::new(w, [0.0, -9.81, 0.0]);
            self.sim_time = 0.0;
        }
        self.last_step_ms = step_start.elapsed().as_secs_f64() * 1000.0;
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
        // 武器ゲーム: intact な球はモデルの中に隠れるので、破壊した球だけ描く
        let weapon_scene = if self.weapon {
            let map = weapon::position_map(&[(chunk.world(), true)]);
            weapon::update_object_rotations(&mut self.objects, &map);
            Some(weapon::scene_instances(
                &map,
                &self.objects,
                &self.weapon_state.clone().unwrap_or_default(),
                0.0,
                &self.mesh_set,
            ))
        } else {
            None
        };
        if let Some(sc) = &weapon_scene {
            instances = sc
                .a_spheres
                .iter()
                .chain(sc.b_spheres.iter())
                .map(|(p, r)| Instance {
                    pos: *p,
                    scale: *r,
                    color: [0.85, 0.88, 0.95],
                    _pad: 0.0,
                })
                .collect();
        }
        // 3D メッシュ（床・オブジェクト・武器の OBJ モデル）
        let mesh_draw: Vec<Vec<MeshInstance>> = if let Some(sc) = &weapon_scene {
            let frustum = Frustum::from_view_proj(self.camera.view_proj());
            let mut by_mesh: Vec<Vec<MeshInstance>> = vec![Vec::new(); self.mesh_set.len()];
            by_mesh[weapon::M_FLOOR].push(MeshInstance::new(
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [0.14, 0.15, 0.18, 1.0],
            ));
            for (id, inst) in &sc.models {
                let bound = self.mesh_set.radius(*id)
                    * inst.scale[0].max(inst.scale[1]).max(inst.scale[2]);
                if frustum.sphere_visible(Vec3::from(inst.pos), bound) {
                    by_mesh[*id].push(*inst);
                }
            }
            by_mesh
        } else {
            Vec::new()
        };
        let fwd = (self.camera.target - self.camera.eye).normalize();
        let right = fwd.cross(self.camera.up).normalize();
        let up = right.cross(fwd).normalize();
        let cols = vp.to_cols_array_2d();

        // サンドボックスの固体球（ワールド → 画面投影、egui はポイント単位）
        let sandbox = self.sandbox;
        let weapon = self.weapon;
        let sb_ball_pt = if let (true, Some(p)) = (self.sandbox, sb_cursor_world) {
            let clip = vp * Vec4::new(p[0], p[1], p[2], 1.0);
            if clip.w > 1e-3 {
                let ndc = [clip.x / clip.w, clip.y / clip.w];
                let size = window.inner_size();
                let ppp = window.scale_factor() as f32;
                Some((
                    (ndc[0] * 0.5 + 0.5) * size.width as f32 / ppp,
                    (1.0 - (ndc[1] * 0.5 + 0.5)) * size.height as f32 / ppp,
                    sb_ball_mode,
                ))
            } else {
                None
            }
        } else {
            None
        };

        // Egui frame (locals avoid borrow overlap with chunk/renderer).
        let sb_pause = self.sb_pause;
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
            // 部屋シーン: 家具（静的箱）を背景レイヤに描く
            if self.room {
                let painter =
                    ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("room")));
                let size = window.inner_size();
                room_draw_overlay(
                    &painter,
                    &vp,
                    size.width as f32,
                    size.height as f32,
                    window.scale_factor() as f32,
                );
            }
            egui::Window::new("Krapition").show(ctx, |ui| {
                if sandbox {
                    ui.label(format!("entities: {entities}"));
                    ui.label(format!("fps: {fps:.0}"));
                    ui.label(format!("sim time: {sim_time:.2}s"));
                    ui.label(format!("contacts: {contacts}"));
                    if sb_pause {
                        ui.label("一時停止中（P で再開）");
                    }
                    ui.separator();
                    ui.label(format!("mode: {sb_hud_mode}"));
                    if weapon {
                        ui.label("マウス移動: 手（グリップ）を動かして武器を振る");
                        ui.label("1-4: 武器のパーツ（1 で新規） / 5-7: 箱/樽/ダミー");
                    } else {
                        ui.label("左ドラッグ: 固体球 / 右クリック: 押し出し / Space: 砂を注入（連続）");
                        ui.label("1-5: 図形を置く（丸/四角/三角/星/ハート）");
                    }
                    ui.label("E: 削る / R: リセット / P: 一時停止");
                    ui.label("ホイール: ズーム / 矢印キー: パン");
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
            if let Some((sx, sy, m)) = sb_ball_pt {
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Foreground,
                    egui::Id::new("sb_ball"),
                ));
                let col = m.color();
                // 固体球（カーソル）: 塗りつぶし円 + 輪郭
                painter.circle_filled(egui::pos2(sx, sy), 9.0, col);
                painter.circle_stroke(egui::pos2(sx, sy), 9.0, egui::Stroke::new(1.5_f32, col));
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
            .render(cols, right.to_array(), up.to_array(), &instances, &mesh_draw, Some(frame))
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

impl App {
    /// MMO ワールド（KRAPITION_MMO_WORLD=1）のウィンドウ描画。
    /// シミュレーションは実 TCP 2 ノード + クライアントの別スレッドで動き、
    /// ここでは最新スナップショットのエンティティからモデルを組み立てて描く。
    fn redraw_mmo_world(&mut self) {
        let Some(window) = self.window.clone() else {
            return;
        };
        let Some(snap_arc) = self.mmo_snap.clone() else {
            return;
        };
        // シミュレーションは 1 フレームに 1 ステップだけ進める（処理落ちで溜めない）
        {
            let step = snap_arc.read().unwrap().step;
            if step >= self.mmo_ticked_step {
                if let Some(tx) = &self.mmo_tick {
                    let _ = tx.send(());
                }
                self.mmo_ticked_step = step + 1;
            }
        }
        // カメラ操作: W/A/S/D 移動、Q/E 上下、ドラッグ回転、ホイールズーム
        let dt = 1.0 / 60.0_f32;
        let speed = (self.mmo_dist * 0.45).max(20.0) * dt;
        let (sy, cy) = (self.mmo_yaw.sin(), self.mmo_yaw.cos());
        let fwd_flat = Vec3::new(-sy, 0.0, -cy);
        let right_flat = Vec3::new(cy, 0.0, -sy);
        if self.mmo_keys[0] {
            self.mmo_target += fwd_flat * speed;
        }
        if self.mmo_keys[1] {
            self.mmo_target -= fwd_flat * speed;
        }
        if self.mmo_keys[2] {
            self.mmo_target -= right_flat * speed;
        }
        if self.mmo_keys[3] {
            self.mmo_target += right_flat * speed;
        }
        if self.mmo_keys[4] {
            self.mmo_target.y -= speed;
        }
        if self.mmo_keys[5] {
            self.mmo_target.y += speed;
        }
        self.mmo_target.x = self.mmo_target.x.clamp(-20.0, 200.0);
        self.mmo_target.y = self.mmo_target.y.clamp(0.0, 60.0);
        self.mmo_target.z = self.mmo_target.z.clamp(-20.0, 80.0);

        let size = window.inner_size();
        let cw = size.width.max(1);
        let ch = size.height.max(1);
        let ppp = window.scale_factor() as f32;
        let cp = self.mmo_pitch.cos();
        let eye = self.mmo_target
            + Vec3::new(
                cp * self.mmo_yaw.sin(),
                self.mmo_pitch.sin(),
                cp * self.mmo_yaw.cos(),
            ) * self.mmo_dist;
        let camera = Camera {
            eye,
            target: self.mmo_target,
            up: Vec3::Y,
            fov_y_rad: 0.88,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let s = snap_arc.read().unwrap().clone();
        let vp = camera.view_proj();
        let frustum = Frustum::from_view_proj(vp);
        let real = self.mmo_real;
        let by_mesh = if real {
            mmo_real::build_by_mesh(
                self.mesh_set.len(),
                &s,
                &frustum,
                s.step as f64 / 60.0,
            )
        } else {
            mmo_world::build_by_mesh(self.mesh_set.len(), &s.entities, &frustum)
        };
        let fwd = (camera.target - camera.eye).normalize();
        let right = fwd.cross(camera.up).normalize();
        let up = right.cross(fwd).normalize();
        let cols = vp.to_cols_array_2d();

        let cam_info = format!(
            "カメラ 注視点 ({:.0}, {:.0}, {:.0}) / 距離 {:.0}m / 高さ {:.0}",
            self.mmo_target.x,
            self.mmo_target.y,
            self.mmo_target.z,
            self.mmo_dist,
            eye.y
        );
        let egui_state = self.egui_state.as_mut().unwrap();
        let raw_input = egui_state.take_egui_input(window.as_ref());
        let gpu_v = "wgpu（ウィンドウ）".to_string();
        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            if real {
                mmo_real::draw_overlay(
                    ctx,
                    cw,
                    ch,
                    ppp,
                    &vp,
                    &s,
                    s.step as f64 / 60.0,
                    &gpu_v,
                    true,
                    Some(&cam_info),
                );
            } else {
                mmo_world::draw_overlay(
                    ctx,
                    cw,
                    ch,
                    ppp,
                    &vp,
                    &s,
                    s.step as f64 / 60.0,
                    &gpu_v,
                    true,
                    Some(&cam_info),
                );
            }
        });
        egui_state.handle_platform_output(window.as_ref(), full_output.platform_output);
        let paint_jobs = self.egui_ctx.tessellate(full_output.shapes, ppp);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [cw, ch],
            pixels_per_point: ppp,
        };
        let frame = EguiFrame {
            jobs: &paint_jobs,
            textures_delta: &full_output.textures_delta,
            screen,
        };
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        if renderer
            .render(cols, right.to_array(), up.to_array(), &[], &by_mesh, Some(frame))
            .is_err()
        {
            return;
        }
        self.frames += 1;
        let elapsed = self.last_frame.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            self.last_fps = self.frames as f64 / elapsed;
            window.set_title(&format!(
                "krapition {} | {} entities | {:.0} fps",
                if real { "MMO real world" } else { "MMO world" },
                s.entities.len(),
                self.last_fps
            ));
            self.frames = 0;
            self.last_frame = Instant::now();
        }
        window.request_redraw();
    }
}

impl Drop for App {
    fn drop(&mut self) {
        if let Some(stop) = &self.mmo_stop {
            stop.store(true, Ordering::Relaxed);
        }
        self.mmo_tick = None;
        if let Some(h) = self.mmo_handle.take() {
            let _ = h.join();
        }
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
        let mut renderer =
            pollster::block_on(Renderer::new(window.clone())).expect("gpu renderer");
        if self.mmo_real {
            renderer.set_realistic(true);
        }
        renderer.upload_meshes(&self.mesh_set);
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

        if self.mmo_world || self.mmo_real {
            let snap = Arc::new(RwLock::new(mmo_world::MmoWorldSnap::default()));
            let stop = Arc::new(AtomicBool::new(false));
            let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
            let handle = if self.mmo_real {
                self.mmo_target = Vec3::new(90.0, 7.0, 30.0);
                self.mmo_pitch = 0.33;
                self.mmo_dist = 150.0;
                mmo_real::spawn_mmo_real_thread(tick_rx, snap.clone(), stop.clone())
            } else {
                mmo_world::spawn_mmo_world_thread(tick_rx, snap.clone(), stop.clone())
            };
            self.mmo_snap = Some(snap);
            self.mmo_tick = Some(tick_tx);
            self.mmo_stop = Some(stop);
            self.mmo_handle = Some(handle);
            self.mmo_ticked_step = 0;
            self.camera = if self.mmo_real {
                mmo_real::default_camera(size.width as f32 / size.height.max(1) as f32)
            } else {
                Camera {
                    eye: Vec3::new(90.0, 56.0, 182.0),
                    target: Vec3::new(90.0, 6.0, 32.0),
                    up: Vec3::Y,
                    fov_y_rad: 0.88,
                    aspect: size.width as f32 / size.height.max(1) as f32,
                    near: 0.1,
                    far: 1200.0,
                }
            };
            return;
        }

        let mut world = krapition_ecs::World::new();
        if self.sandbox && self.room {
            // 部屋シーン: 家具（静的箱）と小物（球）。
            add_room_furniture(&mut world);
            populate_room_items(&mut world);
            self.chunk = Some(Chunk::new(world, [0.0, -9.81, 0.0]));
            self.mode = DisplayMode::Mixed;
            self.camera = Camera {
                eye: Vec3::new(0.0, 30.0, 75.0),
                target: Vec3::new(0.0, 10.0, 0.0),
                up: Vec3::Y,
                fov_y_rad: 0.9,
                aspect: 16.0 / 9.0,
                near: 0.1,
                far: 1000.0,
            };
        } else if self.sandbox && !self.weapon {
            // サンドボックス（リアル指向）: 重力で床に堆積する。薄いスラブなので
            // カーソル平面との交点が安定する
            populate(
                &mut world,
                &generate_particles(
                    0xC0F6_EE42_5EED_0001,
                    &ParticleSpec {
                        count: entity_count(),
                        bounds: ([-40.0, 4.0, -5.0], [40.0, 42.0, 5.0]),
                        speed: (0.0, 1.0),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.15,
                    },
                ),
            );
            self.chunk = Some(Chunk::new(world, [0.0, -9.81, 0.0]));
            self.camera = Camera {
                eye: Vec3::new(0.0, 32.0, 112.0),
                target: Vec3::new(0.0, 24.0, 0.0),
                up: Vec3::Y,
                fov_y_rad: 0.95,
                aspect: 16.0 / 9.0,
                near: 0.1,
                far: 1000.0,
            };
        } else if self.weapon {
            // 武器ゲーム: 床の上にオブジェクトを並べる（武器はキーで組み立てる）
            spawn_initial_objects(&mut world, &mut self.objects);
            self.chunk = Some(Chunk::new(world, [0.0, -9.81, 0.0]));
            self.mode = DisplayMode::Mixed;
            self.camera = Camera {
                eye: Vec3::new(8.0, 24.0, 95.0),
                target: Vec3::new(8.0, 9.0, 0.0),
                up: Vec3::Y,
                fov_y_rad: 0.95,
                aspect: size.width as f32 / size.height.max(1) as f32,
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
                let pos = (position.x as f32, position.y as f32);
                if self.mmo_world {
                    if self.mmo_dragging {
                        if let Some((lx, ly)) = self.mmo_last_cursor {
                            self.mmo_yaw -= (pos.0 - lx) * 0.005;
                            self.mmo_pitch =
                                (self.mmo_pitch - (pos.1 - ly) * 0.005).clamp(0.05, 1.45);
                        }
                    }
                    self.mmo_last_cursor = Some(pos);
                }
                self.sb_point_px = Some(pos);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                match (button, state) {
                    (MouseButton::Left, ElementState::Pressed) => {
                        self.sb_lmb = true;
                        if self.mmo_world {
                            self.mmo_dragging = true;
                            self.mmo_last_cursor = self.sb_point_px;
                        }
                    }
                    (MouseButton::Left, ElementState::Released) => {
                        self.sb_lmb = false;
                        if self.mmo_world {
                            self.mmo_dragging = false;
                        }
                    }
                    (MouseButton::Right, ElementState::Pressed) => self.sb_rmb = true,
                    (MouseButton::Right, ElementState::Released) => self.sb_rmb = false,
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if self.mmo_world {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::KeyW) => self.mmo_keys[0] = pressed,
                        PhysicalKey::Code(KeyCode::KeyS) => self.mmo_keys[1] = pressed,
                        PhysicalKey::Code(KeyCode::KeyA) => self.mmo_keys[2] = pressed,
                        PhysicalKey::Code(KeyCode::KeyD) => self.mmo_keys[3] = pressed,
                        PhysicalKey::Code(KeyCode::KeyQ) => self.mmo_keys[4] = pressed,
                        PhysicalKey::Code(KeyCode::KeyE) => self.mmo_keys[5] = pressed,
                        _ => {}
                    }
                }
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Space) => self.sb_pour_held = pressed,
                    PhysicalKey::Code(KeyCode::KeyE) => self.sb_erase = pressed,
                    PhysicalKey::Code(KeyCode::KeyR) => self.sb_reset = pressed,
                    PhysicalKey::Code(KeyCode::KeyP) => {
                        if pressed {
                            self.sb_pause = !self.sb_pause;
                        }
                    }
                    PhysicalKey::Code(KeyCode::ArrowLeft) => self.sb_pan_keys[0] = pressed,
                    PhysicalKey::Code(KeyCode::ArrowRight) => self.sb_pan_keys[1] = pressed,
                    PhysicalKey::Code(KeyCode::ArrowUp) => self.sb_pan_keys[2] = pressed,
                    PhysicalKey::Code(KeyCode::ArrowDown) => self.sb_pan_keys[3] = pressed,
                    PhysicalKey::Code(KeyCode::Digit1) if pressed && self.weapon => {
                        self.sb_part_req = Some(1)
                    }
                    PhysicalKey::Code(KeyCode::Digit2) if pressed && self.weapon => {
                        self.sb_part_req = Some(2)
                    }
                    PhysicalKey::Code(KeyCode::Digit3) if pressed && self.weapon => {
                        self.sb_part_req = Some(3)
                    }
                    PhysicalKey::Code(KeyCode::Digit4) if pressed && self.weapon => {
                        self.sb_part_req = Some(4)
                    }
                    PhysicalKey::Code(KeyCode::Digit5) if pressed && self.weapon => {
                        self.sb_obj_req = Some(5)
                    }
                    PhysicalKey::Code(KeyCode::Digit6) if pressed && self.weapon => {
                        self.sb_obj_req = Some(6)
                    }
                    PhysicalKey::Code(KeyCode::Digit7) if pressed && self.weapon => {
                        self.sb_obj_req = Some(7)
                    }
                    PhysicalKey::Code(KeyCode::Digit1) if pressed => self.sb_stamp_req = Some(1),
                    PhysicalKey::Code(KeyCode::Digit2) if pressed => self.sb_stamp_req = Some(2),
                    PhysicalKey::Code(KeyCode::Digit3) if pressed => self.sb_stamp_req = Some(3),
                    PhysicalKey::Code(KeyCode::Digit4) if pressed => self.sb_stamp_req = Some(4),
                    PhysicalKey::Code(KeyCode::Digit5) if pressed => self.sb_stamp_req = Some(5),
                    PhysicalKey::Code(KeyCode::Digit6) if pressed => self.sb_machine_req = true,
                    PhysicalKey::Code(KeyCode::Digit7) if pressed => self.sb_castle_req = true,
                    PhysicalKey::Code(KeyCode::KeyA) => self.sb_drive_keys[0] = pressed,
                    PhysicalKey::Code(KeyCode::KeyD) => self.sb_drive_keys[1] = pressed,
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 40.0) as f32,
                };
                if self.mmo_world {
                    self.mmo_dist = (self.mmo_dist * (1.0 - dy * 0.12)).clamp(15.0, 450.0);
                } else {
                    self.sb_zoom = (self.sb_zoom * (1.0 + dy * 0.12)).clamp(0.4, 3.0);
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

/// 武器ゲームの初期オブジェクト（箱2・ダミー・樽）を配置する。
fn spawn_initial_objects(
    world: &mut krapition_ecs::World,
    objects: &mut Vec<weapon::ObjectDef>,
) {
    let layout: [(u8, [f64; 3]); 4] = [
        (5, [14.0, 1.32, 0.0]),
        (5, [24.0, 1.32, 0.0]),
        (7, [34.0, 1.4, 0.0]),
        (6, [41.0, 2.0, 0.0]),
    ];
    for (n, (kind, pos)) in layout.iter().enumerate() {
        let seed = 0x6F00_0000_0000_0001u64.wrapping_add(n as u64);
        objects.push(weapon::spawn_object(world, *kind, *pos, seed));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // KRAPITION_WEB_EXPORT=<dir> でブラウザ版のアセット（meshes.bin / world.json）を書き出す
    if let Ok(dir) = std::env::var("KRAPITION_WEB_EXPORT") {
        if !dir.is_empty() {
            mmo_real::export_web_assets(&dir)?;
            println!("web assets exported to {dir}");
            return Ok(());
        }
    }
    // KRAPITION_WEB_BRIDGE=<port> でブラウザ参加用の WebSocket ブリッジを起動
    // （GPU 不要）。プロセス内に 2 ノードの MMO リアルワールドクラスタを建てて
    // 動かし、WebSocket で接続したブラウザを実クライアントとして参加させる。
    if let Ok(port) = std::env::var("KRAPITION_WEB_BRIDGE") {
        if let Ok(port) = port.parse::<u16>() {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            return rt.block_on(mmo_real::run_web_bridge(port));
        }
    }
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
    if std::env::var("KRAPITION_WEAPON").map(|v| v == "1").unwrap_or(false) {
        return weapon::run_capture_weapon(&dir, frames);
    }
    if std::env::var("KRAPITION_BESIEGE").map(|v| v == "1").unwrap_or(false) {
        return run_capture_besiege(&dir, frames);
    }
    if std::env::var("KRAPITION_SANDBOX").map(|v| v == "1").unwrap_or(false) {
        return run_capture_sandbox(&dir, frames);
    }
    if std::env::var("KRAPITION_ROOM").map(|v| v == "1").unwrap_or(false) {
        return run_capture_room(&dir, frames);
    }
    if std::env::var("KRAPITION_BALANCE").map(|v| v == "1").unwrap_or(false) {
        return balance::run_capture_balance(&dir, frames);
    }
    if std::env::var("KRAPITION_RESIZE").map(|v| v == "1").unwrap_or(false) {
        return resize::run_capture_resize(&dir, frames);
    }
    if std::env::var("KRAPITION_MMO").map(|v| v == "1").unwrap_or(false) {
        return mmo::run_capture_mmo(&dir, frames);
    }
    if std::env::var("KRAPITION_MMO_REAL").map(|v| v == "1").unwrap_or(false) {
        return mmo_real::run_capture_mmo_real(&dir, frames);
    }
    if std::env::var("KRAPITION_MMO_WORLD").map(|v| v == "1").unwrap_or(false) {
        return mmo_world::run_capture_mmo_world(&dir, frames);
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
        let mut frames_done = 0u64;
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
                let bytes = r.render(cols, right.to_array(), up.to_array(), &instances, &[], Some(frame))?;
                use std::io::Write;
                file.write_all(&bytes)?;
                frames_done += 1;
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
                let _t0 = Instant::now();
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
                let bytes = r.render(cols, right.to_array(), up.to_array(), &instances, &[], Some(frame))?;
                use std::io::Write;
                file.write_all(&bytes)?;
                frames_done += 1;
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


// ===== サンドボックス（リアル指向・ゲームデモ） =====
//
// krapition を「ゲームの物理エンジン」として使う最小構成（リアル指向）:
// - 重力は Chunk 側（[0,-9.81,0]）。粒子は落下して床に堆積し、山になる
// - 床と壁は World::confine_box（シーンの当たり判定はゲーム側が持つ）
// - カーソルは力場ではなく「運動する固体球」。World::collide_sphere で
//   位置押し出し + 衝突応答（移動速度も運動量として伝わる）
// - 右クリック: 放射状インパルス（押し出し = 砂の爆発）
// - Space:     上空から砂を注入（落下して山になる。クラスタでは所有ノードに
//   生え、Chunk 境界を跨ぐ分は handoff で自動配布される）

#[derive(Clone, Copy, PartialEq, Debug)]
enum SbMode {
    Idle,
    Push,
    Thrust,
    Pour,
    Erase,
    Stamp,
    Build,
    Drive,
    Swing,
}

impl SbMode {
    fn name(&self) -> &'static str {
        match self {
            SbMode::Idle => "静止",
            SbMode::Push => "干渉（固体球）",
            SbMode::Thrust => "押し出し",
            SbMode::Pour => "注入",
            SbMode::Erase => "削る",
            SbMode::Stamp => "図形を置く",
            SbMode::Build => "組立",
            SbMode::Drive => "走行",
            SbMode::Swing => "攻撃",
        }
    }
    fn color(&self) -> egui::Color32 {
        match self {
            SbMode::Idle => egui::Color32::from_rgba_unmultiplied(200, 205, 215, 180),
            SbMode::Push => egui::Color32::from_rgba_unmultiplied(255, 255, 255, 220),
            SbMode::Thrust => egui::Color32::from_rgba_unmultiplied(255, 150, 90, 230),
            SbMode::Pour => egui::Color32::from_rgba_unmultiplied(140, 230, 160, 230),
            SbMode::Erase => egui::Color32::from_rgba_unmultiplied(255, 130, 170, 230),
            SbMode::Stamp => egui::Color32::from_rgba_unmultiplied(200, 190, 255, 230),
            SbMode::Build => egui::Color32::from_rgba_unmultiplied(170, 220, 255, 230),
            SbMode::Drive => egui::Color32::from_rgba_unmultiplied(150, 255, 170, 230),
            SbMode::Swing => egui::Color32::from_rgba_unmultiplied(255, 210, 120, 230),
        }
    }
    fn by_name(n: &str) -> SbMode {
        match n {
            "干渉（固体球）" => SbMode::Push,
            "押し出し" => SbMode::Thrust,
            "注入" => SbMode::Pour,
            "削る" => SbMode::Erase,
            "図形を置く" => SbMode::Stamp,
            "組立" => SbMode::Build,
            "走行" => SbMode::Drive,
            "攻撃" => SbMode::Swing,
            _ => SbMode::Idle,
        }
    }
}

/// カーソル固体球。World::collide_sphere で衝突応答する。
#[derive(Clone, Copy)]
struct Sandbox {
    point: [f64; 3],
    vel: [f32; 3],
    radius: f64,
}

impl Sandbox {
    fn interact(&self, world: &mut krapition_ecs::World, rest: f32) -> usize {
        world.collide_sphere(self.point, self.radius, self.vel, rest)
    }
}

/// 放射状インパルス（押し出し）。中心から遠いほど弱く（falloff）。
fn sb_thrust(
    world: &mut krapition_ecs::World,
    center: [f64; 3],
    radius: f64,
    strength: f32,
) -> usize {
    let pos = world.col_pos().to_vec();
    let alive = world.col_alive().to_vec();
    let mut touched: Vec<(usize, [f32; 3], f32)> = Vec::new();
    for (i, a) in alive.iter().enumerate() {
        if !*a {
            continue;
        }
        let p = pos[i];
        let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
        let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if d2 > radius * radius || d2 < 1e-9 {
            continue;
        }
        let dist = d2.sqrt();
        let fall = (1.0 - dist / radius) as f32;
        let inv = (1.0 / dist) as f32;
        touched.push((i, [(d[0] as f32) * inv, (d[1] as f32) * inv, (d[2] as f32) * inv], fall));
    }
    let vel = world.col_vel_mut();
    for (i, dir, fall) in &touched {
        let s = strength * fall;
        vel[*i][0] += dir[0] * s;
        vel[*i][1] += dir[1] * s * 0.6; // 真上に飛びすぎないよう垂直成分を減衰
        vel[*i][2] += dir[2] * s;
    }
    touched.len()
}

/// 砂の注入: (x, y_top) の列上空から count 個を落下させる。戻り値は追加した数。
fn sb_pour(
    world: &mut krapition_ecs::World,
    x: f64,
    y_top: f64,
    count: usize,
    pr: f32,
    burst: u64,
) -> usize {
    let spec = ParticleSpec {
        count,
        bounds: ([x - 4.0, y_top, 47.5], [x + 4.0, y_top + 8.0, 52.5]),
        speed: (0.2, 1.0),
        radius: pr,
        mass: 1.0,
        restitution: 0.15,
    };
    let seed = 0x5A00_0000_0000_0001u64.wrapping_add(burst);
    populate(world, &generate_particles(seed, &spec));
    // 追加分に下向き初速（決定的な擬似乱数で揺らす）
    let vel = world.col_vel_mut();
    let n = vel.len();
    for (k, v) in vel[n - count..].iter_mut().enumerate() {
        let h = (k as u32).wrapping_mul(2654435761);
        v[0] = ((h & 0xFF) as f32 / 255.0 - 0.5) * 2.0;
        v[1] = -(4.0 + ((h >> 8) & 0xFF) as f32 / 255.0 * 3.0);
        v[2] = ((h >> 16) & 0xFF) as f32 / 255.0 - 0.5;
    }
    count
}

/// 図形の球オフセット一覧（中心基準の hex 格子）。
/// kind: 1=丸 2=四角 3=三角 4=星 5=ハート
fn shape_points(kind: u8, spacing: f64) -> Vec<[f64; 2]> {
    // 5 角星の頂点（外径 6 / 内径 2.7、尖りが上）
    let star_poly: Vec<[f64; 2]> = (0..10)
        .map(|i| {
            let ang = std::f64::consts::FRAC_PI_2 + (i as f64) * std::f64::consts::TAU / 10.0;
            let r = if i % 2 == 0 { 8.0 } else { 3.4 };
            [ang.cos() * r, ang.sin() * r]
        })
        .collect();
    let point_in_poly = |px: f64, py: f64, poly: &[[f64; 2]]| -> bool {
        let mut inside = false;
        let n = poly.len();
        let mut j = n - 1;
        for i in 0..n {
            let (xi, yi) = (poly[i][0], poly[i][1]);
            let (xj, yj) = (poly[j][0], poly[j][1]);
            if (yi > py) != (yj > py) && px < (xj - xi) * (py - yi) / (yj - yi) + xi {
                inside = !inside;
            }
            j = i;
        }
        inside
    };
    let mut pts = Vec::new();
    let mut row = 0i32;
    let mut y = -8.0f64;
    while y <= 8.0 {
        let x0 = if row % 2 == 0 { 0.0 } else { -spacing * 0.5 };
        let mut x = -8.0f64 + x0;
        while x <= 8.0 {
            let keep = match kind {
                1 => x * x + y * y <= 56.0,
                2 => x.abs() <= 6.5 && y.abs() <= 6.5,
                3 => y >= -6.5 && y <= 6.5 && x.abs() <= (y + 6.5) * 0.95,
                4 => point_in_poly(x, y, &star_poly),
                _ => {
                    // ハート: (u²+v²−1)³ − u²·v³ ≤ 0（ふくらみが上、尖りが下）
                    let u = x / 3.9;
                    let v = y / 3.9 + 0.25;
                    let f = (u * u + v * v - 1.0).powi(3) - u * u * v.powi(3);
                    f <= 0.0
                }
            };
            if keep {
                pts.push([x, y]);
            }
            x += spacing;
        }
        y += spacing * 0.87;
        row += 1;
    }
    pts
}

/// 好きな形の図形を「球の塊 + ボンド」で置く。
/// 戻り値は (追加した球数, ボンド一覧)。ボンド一覧は他ノードにも複製して
/// 使う（EntityId 基準なので、自ノードに実体があるときだけ活性化する）。
fn sb_stamp(
    world: &mut krapition_ecs::World,
    kind: u8,
    center: [f64; 3],
    pr: f32,
    burst: u64,
) -> (usize, Vec<(krapition_ecs::EntityId, krapition_ecs::EntityId, f32)>) {
    let spacing = (pr * 2.0 * 1.15).max(1.15) as f64;
    let pts = shape_points(kind, spacing);
    if pts.is_empty() {
        return (0, Vec::new());
    }
    let seed = 0x5C00_0000_0000_0001u64.wrapping_add(burst);
    let id_of = |i: usize| krapition_ecs::EntityId(((seed as u128) << 64) | (i as u128));
    // 格子どおりの**正確な位置**に球を直接 spawn する（形は出現時から正しい）。
    // ボンドはその形を維持するための距離拘束（PBD）。固めた状態から展開させる
    // のは不安定だったため、この方式にした。
    for (i, [dx, dy]) in pts.iter().enumerate() {
        let _ = world.spawn(
            id_of(i),
            krapition_ecs::Transform {
                position: [center[0] + dx, center[1] + dy, center[2]],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            krapition_ecs::Velocity { linear: [0.0; 3], angular: [0.0; 3] },
            krapition_ecs::RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 0.25,
            },
            pr,
        );
    }
    let n = pts.len();
    let link = (spacing * 1.55) as f32;
    let mut bond_list = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = pts[i][0] - pts[j][0];
            let dy = pts[i][1] - pts[j][1];
            let d = (dx * dx + dy * dy).sqrt();
            if d <= link as f64 {
                let rest = d as f32;
                world.add_bond(id_of(i), id_of(j), rest);
                bond_list.push((id_of(i), id_of(j), rest));
            }
        }
    }
    (n, bond_list)
}

/// 撮影用の演出スクリプト（実時間 1 倍速前提）。カーソル経路は sb_path。
fn sb_path(tt: f64) -> [f64; 3] {
    let lerp = |t0: f64, t1: f64, ax: f64, ay: f64, bx: f64, by: f64| {
        let u = ((tt - t0) / (t1 - t0)).clamp(0.0, 1.0);
        [ax + (bx - ax) * u, ay + (by - ay) * u, 50.0]
    };
    if tt < 0.25 {
        [55.0, 20.0, 50.0]
    } else if tt < 0.75 {
        lerp(0.25, 0.75, 55.0, 20.0, 78.0, 8.0)
    } else if tt < 1.25 {
        lerp(0.75, 1.25, 78.0, 8.0, 50.0, 14.0)
    } else if tt < 2.15 {
        [62.0, 12.0, 50.0]
    } else if tt < 3.2 {
        lerp(2.2, 3.2, 100.0, 14.0, 118.0, 11.0)
    } else if tt < 4.3 {
        [70.0, 18.0, 50.0]
    } else if tt < 5.0 {
        lerp(4.3, 5.0, 70.0, 18.0, 60.0, 10.0)
    } else if tt < 5.9 {
        [60.0, 10.0, 50.0]
    } else if tt < 6.0 {
        // ハート（x=150 の床に落ちた図形）のもとへダッシュ
        lerp(5.9, 6.0, 60.0, 10.0, 150.0, 8.0)
    } else if tt < 7.5 {
        // ハートを掴んで境界 x=100 を越えて引きずる（所有権が移り色が変わる）
        lerp(6.0, 7.5, 150.0, 8.0, 60.0, 8.0)
    } else {
        [60.0, 8.0, 50.0]
    }
}

struct SbCmd {
    cursor: [f64; 3],
    cursor_vel: [f32; 3],
    pour_x: f64,
    pour: usize,
    thrust: bool,
    thrust_point: [f64; 3],
    stamps: Vec<(u8, f64, f64)>,
    mode: SbMode,
}

fn sb_timeline(t: f64, prev_t: f64, dt: f64) -> SbCmd {
    let crossed = |at: f64| prev_t < at && t >= at;
    let cursor = sb_path(t);
    let prev = sb_path(prev_t);
    let cursor_vel = [
        ((cursor[0] - prev[0]) / dt) as f32,
        ((cursor[1] - prev[1]) / dt) as f32,
        0.0,
    ];
    let (pour_x, pour) = if crossed(0.1) {
        (55.0, 2500)
    } else if crossed(2.2) {
        (100.0, 2500)
    } else {
        (0.0, 0)
    };
    // 好きな形を置く（球の塊 + ボンド = ジェリー）
    let stamps = [
        (3.5, 4u8, 55.0, 24.0),  // 星（A 側）
        (3.6, 5u8, 150.0, 24.0), // ハート（B 側。後半で境界を越えて引きずる）
        (4.5, 1u8, 70.0, 30.0),  // 丸
    ]
    .iter()
    .filter(|(at, _, _, _)| crossed(*at))
    .map(|(_, k, x, y)| (*k, *x, *y))
    .collect::<Vec<_>>();
    let (thrust, thrust_point) = if crossed(1.5) {
        (true, [62.0, 8.0, 50.0])
    } else if crossed(3.0) {
        (true, [100.0, 8.0, 50.0])
    } else {
        (false, [0.0; 3])
    };
    let mut mode = SbMode::Idle;
    if thrust {
        mode = SbMode::Thrust;
    } else if pour > 0 {
        mode = SbMode::Pour;
    } else if !stamps.is_empty() {
        mode = SbMode::Stamp;
    } else {
        let sp = (cursor_vel[0] * cursor_vel[0] + cursor_vel[1] * cursor_vel[1]).sqrt();
        if sp > 1.5 {
            mode = SbMode::Push;
        }
    }
    SbCmd {
        cursor,
        cursor_vel,
        pour_x,
        pour,
        thrust,
        thrust_point,
        stamps,
        mode,
    }
}

/// サンドボックス（2ノード）のスナップショット。
#[derive(Default, Clone)]
struct SbSnap {
    a: Vec<[f32; 3]>,
    b: Vec<[f32; 3]>,
    ra: Vec<f32>,
    rb: Vec<f32>,
    handoffs: usize,
    step: usize,
    sim: f64,
    mode: &'static str,
    point: [f32; 3],
    flash_age: f64,
    spawned: usize,
    /// 破断したボンドの数（攻城兵器セグメントの HUD 用）
    broken: usize,
}

fn spawn_sandbox_cluster(
    entities_per_chunk: usize,
    tick_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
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
            // 薄いスラブに初期配置（両ノード半分ずつ）。重力で床に落ちて山になる
            let mut w1 = krapition_ecs::World::new();
            populate(
                &mut w1,
                &generate_particles(
                    0x5B0C_0001,
                    &ParticleSpec {
                        count: entities_per_chunk,
                        bounds: ([15.0, 6.0, 47.0], [85.0, 45.0, 53.0]),
                        speed: (0.2, 1.0),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.15,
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
                        bounds: ([115.0, 6.0, 47.0], [185.0, 45.0, 53.0]),
                        speed: (0.2, 1.0),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.15,
                    },
                ),
            );
            a.add_active_chunk(C1, Chunk::new(w1, [0.0, -9.81, 0.0]), 1).await;
            a.set_bounds(C1, b1).await;
            b.add_active_chunk(C2, Chunk::new(w2, [0.0, -9.81, 0.0]), 1).await;
            b.set_bounds(C2, b2).await;
            a.add_neighbor(C1, Neighbor { chunk: C2, owner: b.my_id(), bounds: b2 }).await;
            b.add_neighbor(C2, Neighbor { chunk: C1, owner: a.my_id(), bounds: b1 }).await;

            // 描画側が 1 フレーム 1 チック送る（動画 30fps = 物理 30 tick/s）。
            // 物理が重くても時間軸はフレームに追従する（動画＝演出どおり進む）
            let dt = 1.0 / 60.0;
            let mut t = 0.0f64;
            let mut prev_t;
            let mut handoffs = 0usize;
            let mut step = 0usize;
            let mut spawned = 0usize;
            let mut last_event_t = -10.0f64;
            let mut tick_rx = tick_rx;
            loop {
                if tick_rx.recv().await.is_none() || stop.load(std::sync::atomic::Ordering::Relaxed)
                {
                    break;
                }
                prev_t = t;
                t += dt;
                step += 1;
                let cmd = sb_timeline(t, prev_t, dt);
                // 生成/押し出し（ステップ前に適用）
                if cmd.pour > 0 {
                    let (owner, cid) = if cmd.pour_x < 100.0 { (&a, C1) } else { (&b, C2) };
                    let px = cmd.pour_x;
                    let n = cmd.pour;
                    let burst = step as u64;
                    owner
                        .with_world_mut(cid, move |w| {
                            sb_pour(w, px, 88.0, n, 0.5, burst);
                        })
                        .await;
                    spawned += cmd.pour;
                }
                if cmd.thrust {
                    let p = cmd.thrust_point;
                    let _ = a.with_world_mut(C1, move |w| {
                        sb_thrust(w, p, 35.0, 55.0);
                    })
                    .await;
                    let _ = b.with_world_mut(C2, move |w| {
                        sb_thrust(w, p, 35.0, 55.0);
                    })
                    .await;
                }
                if !cmd.stamps.is_empty() {
                    // 図形を置く。ボンドは両ノードに複製する（EntityId 基準なので
                    // 自ノードに実体があるときだけ活性化する → 境界を越えても
                    // 形が保たれる。handoff とボンドが連携するデモになる）
                    for (kind, sx, sy) in &cmd.stamps {
                        let (owner, cid, other, ocid) =
                            if *sx < 100.0 { (&a, C1, &b, C2) } else { (&b, C2, &a, C1) };
                        let k = *kind;
                        let p = [*sx, *sy, 50.0];
                        let burst = step as u64;
                        let bonds = owner
                            .with_world_mut(cid, move |w| {
                                sb_stamp(w, k, p, 0.8, burst)
                            })
                            .await;
                        if let Some((_, bond_list)) = bonds {
                            other
                                .with_world_mut(ocid, move |w| {
                                    for (ida, idb, r) in &bond_list {
                                        w.add_bond(*ida, *idb, *r);
                                    }
                                })
                                .await;
                        }
                    }
                    spawned += cmd.stamps.len();
                }
                if cmd.pour > 0 || cmd.thrust || !cmd.stamps.is_empty() {
                    last_event_t = t;
                }
                // 物理ステップ（両ノード）+ ボンド + 粒子間の接触解決（堆積させる）
                let _ = a.step_chunk_until(C1, t).await;
                let _ = b.step_chunk_until(C2, t).await;
                let _ = a.with_world_mut(C1, |w| {
                    w.solve_bonds(6);
                    let c = detect_collisions(w, 1.15);
                    resolve_contacts(w, &c);
                    w.solve_bonds(4);
                })
                .await;
                let _ = b.with_world_mut(C2, |w| {
                    w.solve_bonds(6);
                    let c = detect_collisions(w, 1.15);
                    resolve_contacts(w, &c);
                    w.solve_bonds(4);
                })
                .await;
                // シーン衝突（ゲーム側）: 固体球カーソルと床・壁
                let sb = Sandbox { point: cmd.cursor, vel: cmd.cursor_vel, radius: 8.0 };
                let _ = a
                    .with_world_mut(C1, move |w| {
                        sb.interact(w, 0.2);
                        w.confine_box([0.0, 0.0, 45.0], [200.0, 100.0, 55.0], 0.12, 0.05);
                    })
                    .await;
                let _ = b
                    .with_world_mut(C2, move |w| {
                        sb.interact(w, 0.2);
                        w.confine_box([0.0, 0.0, 45.0], [200.0, 100.0, 55.0], 0.12, 0.05);
                    })
                    .await;
                // 同期（ghost 更新と handoff）
                if let Ok(rep) = a.sync_round(C1, 5.0).await {
                    for (_, o) in &rep.handoffs {
                        if matches!(o, krapition_cluster::boundary::HandoffOutcome::Remote(_)) {
                            handoffs += 1;
                        }
                    }
                }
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
                    mode: cmd.mode.name(),
                    point: [cmd.cursor[0] as f32, cmd.cursor[1] as f32, cmd.cursor[2] as f32],
                    flash_age: t - last_event_t,
                    spawned,
                    ..Default::default()
                };
                if let Some(w) = a.clone_world(C1).await {
                    let pos = w.col_pos();
                    let alive = w.col_alive();
                    let rad = w.col_radius();
                    for (i, al) in alive.iter().enumerate() {
                        if *al {
                            s.a.push([pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32]);
                            s.ra.push(rad[i]);
                        }
                    }
                }
                if let Some(w) = b.clone_world(C2).await {
                    let pos = w.col_pos();
                    let alive = w.col_alive();
                    let rad = w.col_radius();
                    for (i, al) in alive.iter().enumerate() {
                        if *al {
                            s.b.push([pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32]);
                            s.rb.push(rad[i]);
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
/// 物理は 60 step/s（=1倍速）なので、レンダリングを壁時計 30fps に合わせると
/// 動画＝実時間になる。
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
        let camera = Camera {
            eye: Vec3::new(100.0, 38.0, 185.0),
            target: Vec3::new(100.0, 10.0, 50.0),
            up: Vec3::Y,
            fov_y_rad: 1.0,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let snap = std::sync::Arc::new(std::sync::RwLock::new(SbSnap::default()));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_sandbox_cluster(per_chunk, tick_rx, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        let mut frames_done = 0u64;
        let mut sim_time = 0f64;
        let start = Instant::now();
        while frames_done < frames as u64 {
            // 壁時計 30fps に同期（動画＝実時間）
            let target = start + Duration::from_secs_f64(frames_done as f64 / 30.0);
            let now = Instant::now();
            if now < target {
                std::thread::sleep(target - now);
            }
            sim_time += 1.0 / 30.0;
            // このフレームの物理チックを依頼（1 フレーム = 1 チック）
            let _ = tick_tx.send(());
            let (sa, sb_pos, ra, rb, handoffs, step, sim, mode_name, point, flash_age, spawned) = {
                let s = snap.read().unwrap();
                (
                    s.a.clone(),
                    s.b.clone(),
                    s.ra.clone(),
                    s.rb.clone(),
                    s.handoffs,
                    s.step,
                    s.sim,
                    s.mode,
                    s.point,
                    s.flash_age,
                    s.spawned,
                )
            };
            // 小物は実半径で描く（図形スタンプの球が砂より大きく見えて識別できる）
            let pts_a: Vec<([f32; 3], f32)> =
                sa.iter().zip(ra.iter()).map(|(p, r)| (*p, *r)).collect();
            let pts_b: Vec<([f32; 3], f32)> =
                sb_pos.iter().zip(rb.iter()).map(|(p, r)| (*p, *r)).collect();
            let instances = pack_room_instances(&pts_a, &pts_b, &camera, glow);
            let vp = camera.view_proj();
            let fwd = (camera.target - camera.eye).normalize();
            let right = fwd.cross(camera.up).normalize();
            let up = right.cross(fwd).normalize();
            let cols = vp.to_cols_array_2d();
            let total = sa.len() + sb_pos.len();
            let gpu_v = r.adapter_name().to_string();
            // カーソル球の画面投影（中心と x+r の 2 点から半径を求める）
            let project = |p: [f32; 3]| -> Option<(f32, f32)> {
                let clip = vp * Vec4::new(p[0], p[1], p[2], 1.0);
                if clip.w <= 1e-3 {
                    return None;
                }
                let ndc = [clip.x / clip.w, clip.y / clip.w];
                Some((
                    (ndc[0] * 0.5 + 0.5) * cw as f32 / ppp,
                    (1.0 - (ndc[1] * 0.5 + 0.5)) * ch as f32 / ppp,
                ))
            };
            let ball = project(point).and_then(|(cx, cy)| {
                project([point[0] + 8.0, point[1], point[2]]).map(|(ex, _)| (cx, cy, (ex - cx).abs()))
            });
            let mode_c = SbMode::by_name(mode_name);
            let flash = if (0.0..0.45).contains(&flash_age) {
                Some((16.0 + flash_age * 100.0, mode_c.color()))
            } else {
                None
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
                    ui.label("左ドラッグ: 固体球 / 右クリック: 押し出し / Space: 砂を注入");
                });
                if let Some((cx, cy, br)) = ball {
                    let painter = ctx.layer_painter(egui::LayerId::new(
                        egui::Order::Foreground,
                        egui::Id::new("sb_ball"),
                    ));
                    let col = egui::Color32::from_rgba_unmultiplied(235, 235, 245, 160);
                    let rad = br.max(3.0);
                    painter.circle_filled(egui::pos2(cx, cy), rad, col);
                    painter.circle_stroke(
                        egui::pos2(cx, cy),
                        rad,
                        egui::Stroke::new(1.5_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 220)),
                    );
                }
                if let Some((fr, fc)) = flash {
                    let painter = ctx.layer_painter(egui::LayerId::new(
                        egui::Order::Foreground,
                        egui::Id::new("sb_flash"),
                    ));
                    painter.circle_stroke(
                        egui::pos2(
                            ball.map(|b| b.0).unwrap_or(cw as f32 / ppp / 2.0),
                            ball.map(|b| b.1).unwrap_or(ch as f32 / ppp / 2.0),
                        ),
                        fr as f32,
                        egui::Stroke::new(2.5_f32, fc),
                    );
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
            let bytes = r.render(cols, right.to_array(), up.to_array(), &instances, &[], Some(frame))?;
            use std::io::Write;
            file.write_all(&bytes)?;
            frames_done += 1;
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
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

// ===== 攻城兵器（Besiege 風: 兵器を作って城を崩す） =====
//
// 「建造 → 走行 → 破壊」を1本のデモにする:
//   * 兵器は球の塊 + ボンドで剛体化。車輪はハブ中心の距離拘束で自由に
//     回れる（ハブ-リング拘束は回転を妨げないので車輪が転がって見える）
//   * 城はブロック（2×2×2 球の立方体）の積み上げ。ブロック内ボンドは強く、
//     ブロック間ボンドは弱い → 衝撃で弱い側から先に破断して崩れる
//   * 兵器は x=100 の境界を越えて走る（handoff）。ボンドは EntityId 基準で
//     両ノードに複製してあるので、移籍中も形が保たれる

/// 兵器・城の球半径と球間隔
const MR: f64 = 0.85;
const MS: f64 = 1.9;
/// ボンドの破断限界（|dist-rest|/rest の上限。小さいほど脆い）
const MLIMIT: f32 = 0.6; // 兵器（強い）
const WLIMIT: f32 = 0.4; // 城のブロック内
const XLIMIT: f32 = 0.10; // 城のブロック間（衝撃で外れる）
/// 車輪の半径 / ブロックのピッチ（隣接ブロックの球が接する距離 1.9+0.85*2=3.6）
const RING: f64 = 3.0;
const BPITCH: f64 = 3.6;
/// 兵器の組み立て位置（A 側。走行して境界 x=100 を越える）
const MACHINE_ORIGIN: [f64; 3] = [48.0, 0.0, 50.0];

/// ボンド仕様 (a, b, rest, limit)
type BondSpec = (
    krapition_ecs::EntityId,
    krapition_ecs::EntityId,
    f32,
    f32,
);

/// 兵器（車両）の構成 EntityId。走行トルクと車輪の速度ブレンドに使う。
#[derive(Default, Clone)]
struct Machine {
    /// 車体の球（デッキ・上部レール・ハブ・ラム）。駆動力はこちらに掛かる
    chassis: Vec<krapition_ecs::EntityId>,
    /// ハブ（車輪の回転中心。車体から2本のボンドで受ける）
    hubs: Vec<krapition_ecs::EntityId>,
    /// 車輪: (ハブ, リング球一覧, リング半径)
    wheels: Vec<(krapition_ecs::EntityId, Vec<krapition_ecs::EntityId>, f64)>,
}

/// 1 回の組立で追加される部品
#[derive(Default)]
struct MachinePart {
    chassis: Vec<krapition_ecs::EntityId>,
    hubs: Vec<krapition_ecs::EntityId>,
    wheels: Vec<(krapition_ecs::EntityId, Vec<krapition_ecs::EntityId>, f64)>,
    bonds: Vec<BondSpec>,
    balls: usize,
}

fn apply_bond_specs(w: &mut krapition_ecs::World, specs: &[BondSpec]) {
    for (a, b, rest, limit) in specs {
        w.add_bond_limited(*a, *b, *rest, *limit);
    }
}

/// 球を1個 spawn（静止・質量1）。重複 ID は黙って無視。
fn sb_spawn_ball(
    world: &mut krapition_ecs::World,
    id: krapition_ecs::EntityId,
    p: [f64; 3],
) {
    let _ = world.spawn(
        id,
        krapition_ecs::Transform {
            position: p,
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
        krapition_ecs::Velocity {
            linear: [0.0; 3],
            angular: [0.0; 3],
        },
        krapition_ecs::RigidBody {
            inverse_mass: 1.0,
            friction: 0.0,
            restitution: 0.25,
        },
        MR as f32,
    );
}

/// 兵器の一部を生成する。part: 1=車体 2=車輪 3=ラム。
/// 球は格子どおりの正確な位置に spawnし、ボンドは自ノードにも追加しつつ
/// 複製用の仕様も返す（もう一方のノードに貼る）。
/// part は同じ seed で ID 空間を共有する（part3 が part1 の ID を参照するため）。
fn sb_machine_part(
    world: &mut krapition_ecs::World,
    part: u8,
    origin: [f64; 3],
    burst: u64,
    hubs_in: &[krapition_ecs::EntityId],
) -> MachinePart {
    // ID 空間: 1=デッキ 0-8 / 上部レール 9-17 / ハブ 18-19
    //          2=車輪0 リング 20-31 / 車輪1 リング 32-43 / 3=ラム 44-46
    let seed = 0x6B00_0000_0000_0001u64.wrapping_add(burst.wrapping_mul(16));
    let id_of = |i: usize| krapition_ecs::EntityId(((seed as u128) << 64) | i as u128);
    let mut out = MachinePart::default();
    let mut specs: Vec<BondSpec> = Vec::new();
    match part {
        1 => {
            // 車体: デッキ + 上部レール + ハブ（車輪の回転中心）
            for k in 0..9 {
                let x = origin[0] + 1.0 + MS * k as f64;
                sb_spawn_ball(world, id_of(k), [x, origin[1] + 9.0, origin[2]]);
                sb_spawn_ball(world, id_of(9 + k), [x, origin[1] + 11.4, origin[2]]);
                out.chassis.push(id_of(k));
                out.chassis.push(id_of(9 + k));
                out.balls += 2;
            }
            let hub_pos = [
                [origin[0] + 2.9, origin[1] + 3.85, origin[2]],
                [origin[0] + 12.4, origin[1] + 3.85, origin[2]],
            ];
            for (h, p) in hub_pos.iter().enumerate() {
                sb_spawn_ball(world, id_of(18 + h), *p);
                out.chassis.push(id_of(18 + h));
                out.hubs.push(id_of(18 + h));
                out.balls += 1;
            }
            // デッキ/レールの鎖（横方向に並べる）
            for k in 0..8 {
                specs.push((id_of(k), id_of(k + 1), MS as f32, MLIMIT));
                specs.push((id_of(9 + k), id_of(9 + k + 1), MS as f32, MLIMIT));
            }
            // 垂直支柱3本 + 長方形の対角線2本（せん変を止める）
            for k in [0usize, 4, 8] {
                specs.push((id_of(k), id_of(9 + k), 2.4, MLIMIT));
            }
            let diag = ((8.0 * MS).powi(2) + 2.4f64.powi(2)).sqrt() as f32;
            specs.push((id_of(0), id_of(17), diag, MLIMIT));
            specs.push((id_of(8), id_of(9), diag, MLIMIT));
            // ハブ支柱: 各ハブをデッキの2点で受ける → 位置が固定され、
            // リングだけがハブ周りで自由に回れる（車輪になる）
            specs.push((id_of(18), id_of(1), 5.15, MLIMIT));
            specs.push((id_of(18), id_of(2), 5.49, MLIMIT));
            specs.push((id_of(19), id_of(6), 5.15, MLIMIT));
            specs.push((id_of(19), id_of(7), 5.49, MLIMIT));
        }
        2 => {
            // 車輪: リング8球。ハブ↔リング（rest=半径）は回転を妨げないので
            // 車輪はハブ周りで自由に転がる
            let edge = (2.0 * RING * (std::f64::consts::PI / 12.0).sin()) as f32;
            for (w, hub) in hubs_in.iter().enumerate() {
                let Some(hs) = world.slot_of(*hub) else {
                    continue;
                };
                let hp = world.col_pos()[hs];
                let mut ring = Vec::with_capacity(12);
                for i in 0..12 {
                    let ang = std::f64::consts::TAU * i as f64 / 12.0;
                    let p = [
                        hp[0] + RING * ang.cos(),
                        hp[1] + RING * ang.sin(),
                        hp[2],
                    ];
                    let id = id_of(20 + w * 12 + i);
                    sb_spawn_ball(world, id, p);
                    ring.push(id);
                    out.balls += 1;
                }
                for i in 0..12 {
                    specs.push((*hub, ring[i], RING as f32, MLIMIT));
                    specs.push((ring[i], ring[(i + 1) % 12], edge, MLIMIT));
                }
                for i in 0..6 {
                    specs.push((ring[i], ring[i + 6], (2.0 * RING) as f32, MLIMIT));
                }
                out.wheels.push((*hub, ring, RING));
            }
        }
        3 => {
            // ラム（前方の突角）
            for (i, dx) in [18.1, 20.0, 21.9].iter().enumerate() {
                sb_spawn_ball(
                    world,
                    id_of(44 + i),
                    [origin[0] + *dx, origin[1] + 7.9, origin[2]],
                );
                out.chassis.push(id_of(44 + i));
                out.balls += 1;
            }
            specs.push((id_of(8), id_of(44), 2.195, MLIMIT));
            specs.push((id_of(17), id_of(44), 3.98, MLIMIT));
            specs.push((id_of(44), id_of(45), MS as f32, MLIMIT));
            specs.push((id_of(45), id_of(46), MS as f32, MLIMIT));
            specs.push((id_of(8), id_of(45), 3.956, MLIMIT));
        }
        _ => {}
    }
    apply_bond_specs(world, &specs);
    out.bonds = specs;
    out
}

/// 城（ブロックの積み上げ）。ブロック内は強いボンドで立方体を維持し、
/// ブロック間は弱いボンド → 衝撃が入ると外れて崩れる。
/// 戻り値は (追加した球数, もう一方のノードに複製するボンド仕様)。
fn sb_castle(
    world: &mut krapition_ecs::World,
    origin: [f64; 3],
    burst: u64,
) -> (usize, Vec<BondSpec>) {
    let seed = 0x6C00_0000_0000_0001u64.wrapping_add(burst);
    let id_of = |bi: usize, li: usize| {
        krapition_ecs::EntityId(((seed as u128) << 64) | ((bi * 8 + li) as u128))
    };
    // ブロック配置: 壁 6列×4段 + 両端の塔 2列×5段
    let mut blocks: Vec<(i32, i32)> = Vec::new();
    for bx in 0..6 {
        for by in 0..4 {
            blocks.push((bx, by));
        }
    }
    for bx in [-2i32, -1] {
        for by in 0..5 {
            blocks.push((bx, by));
        }
    }
    for bx in [6i32, 7] {
        for by in 0..5 {
            blocks.push((bx, by));
        }
    }
    let mut specs: Vec<BondSpec> = Vec::new();
    let mut balls = 0usize;
    for (bi, &(bx, by)) in blocks.iter().enumerate() {
        let base = [
            origin[0] + bx as f64 * BPITCH,
            // 床に半径ぶん浮かせる（y=0 spawn だと床に押し上げられて
            // ボンドが即破断する）
            origin[1] + MR + by as f64 * BPITCH,
            origin[2],
        ];
        // 8球の立方体 (i,j,k ∈ {0,1}) → li = i*4 + j*2 + k
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let p = [
                        base[0] + i as f64 * MS,
                        base[1] + j as f64 * MS,
                        base[2] + k as f64 * MS,
                    ];
                    sb_spawn_ball(world, id_of(bi, i * 4 + j * 2 + k), p);
                    balls += 1;
                }
            }
        }
        // ブロック内: 辺12本（各軸に1方向ずつ）
        for li in 0..8usize {
            for a in 0..3u8 {
                if li & (1 << a) == 0 {
                    specs.push((id_of(bi, li), id_of(bi, li | (1 << a)), MS as f32, WLIMIT));
                }
            }
        }
        // 面対角線6本 + 体対角線1本（立方体を剛性化）
        let face = (MS * std::f64::consts::SQRT_2) as f32;
        let body = (MS * 3.0f64.sqrt()) as f32;
        for (x, y) in [(0usize, 6usize), (1, 7), (0, 5), (2, 7), (0, 3), (4, 7)] {
            specs.push((id_of(bi, x), id_of(bi, y), face, WLIMIT));
        }
        specs.push((id_of(bi, 0), id_of(bi, 7), body, WLIMIT));
    }
    // ブロック間ボンド（弱い: 衝撃で外れて崩れる）
    let mut index_of = std::collections::HashMap::new();
    for (bi, &(bx, by)) in blocks.iter().enumerate() {
        index_of.insert((bx, by), bi);
    }
    for &(bx, by) in &blocks.clone() {
        // 上段 (bx, by+1): 下面 ↔ 上面 4本
        if let Some(&up) = index_of.get(&(bx, by + 1)) {
            for i in 0..2 {
                for k in 0..2 {
                    specs.push((
                        id_of(index_of[&(bx, by)], i * 4 + 2 + k),
                        id_of(up, i * 4 + k),
                        MS as f32 - 0.2,
                        XLIMIT,
                    ));
                }
            }
        }
        // 右隣 (bx+1, by): 右面 ↔ 左面 4本
        if let Some(&rt) = index_of.get(&(bx + 1, by)) {
            for j in 0..2 {
                for k in 0..2 {
                    specs.push((
                        id_of(index_of[&(bx, by)], 4 + j * 2 + k),
                        id_of(rt, j * 2 + k),
                        MS as f32 - 0.2,
                        XLIMIT,
                    ));
                }
            }
        }
    }
    apply_bond_specs(world, &specs);
    (balls, specs)
}

/// 走行: 車体に駆動力を掛け、車輪のリング球を「転がり」の速度へブレンドする。
/// 目標は v_ring = v_hub + ω×r（ω = -v_hub.x / 半径）で、接地点の対地速度が
/// ほぼ0になるようにする → 車輪が転がって見える。
fn sb_drive(world: &mut krapition_ecs::World, m: &Machine, dir: f64, accel: f64, dt: f64) {
    if dir == 0.0 {
        return;
    }
    let dv = (dir * accel * dt) as f32;
    let mut vx = 0.0f32;
    let mut n = 0u32;
    for id in &m.chassis {
        if let Some(s) = world.slot_of(*id) {
            let vel = world.col_vel_mut();
            // 最高速度で頭打ち（追い越しはしない）
            if vel[s][0].abs() < 20.0 || vel[s][0] * dv < 0.0 {
                vel[s][0] += dv;
            }
            vx += vel[s][0];
            n += 1;
        }
    }
    if n == 0 {
        return;
    }
    vx /= n as f32;
    if vx.abs() < 0.3 {
        return; // 停止中の微小ブレンドはしない
    }
    let k = 0.3f32;
    for (hub, ring, r) in &m.wheels {
        let Some(hs) = world.slot_of(*hub) else {
            continue;
        };
        let hp = world.col_pos()[hs];
        let hv = world.col_vel()[hs];
        let rr = *r as f32;
        for id in ring {
            let Some(s) = world.slot_of(*id) else {
                continue;
            };
            let p = world.col_pos()[s];
            let dx = (p[0] - hp[0]) as f32;
            let dy = (p[1] - hp[1]) as f32;
            // ω_z = -hv.x / r → 接線速度 = (hv.x + hv.x*dy/r, hv.y - hv.x*dx/r)
            let tx = hv[0] + (hv[0] / rr) * dy;
            let ty = hv[1] - (hv[0] / rr) * dx;
            let vel = world.col_vel_mut();
            vel[s][0] += (tx - vel[s][0]) * k;
            vel[s][1] += (ty - vel[s][1]) * k;
        }
    }
}

/// 全球を減衰する。ボンドは位置しか直さないため、支えられた球の速度が
/// 重力で勝手に伸びて揺れが増幅するのを防ぐ（城の自壊防止にも効く）。
fn sb_damp_all(world: &mut krapition_ecs::World, k: f32) {
    let vel = world.col_vel_mut();
    for v in vel.iter_mut() {
        v[0] *= k;
        v[1] *= k;
        v[2] *= k;
    }
}

/// 兵器の速度を減衰する（インタラクティブ用。砂には触らない）。
fn sb_damp_machine(world: &mut krapition_ecs::World, m: &Machine, k: f32) {
    let slots: Vec<usize> = m
        .chassis
        .iter()
        .chain(m.wheels.iter().flat_map(|(_, r, _)| r.iter()))
        .filter_map(|id| world.slot_of(*id))
        .collect();
    if slots.is_empty() {
        return;
    }
    let vel = world.col_vel_mut();
    for s in slots {
        vel[s][0] *= k;
        vel[s][1] *= k;
        vel[s][2] *= k;
    }
}

struct BesCmd {
    build: Vec<u8>,
    drive: f64,
    mode: SbMode,
}

/// 攻城兵器セグメントのタイムライン（sim 秒）。
/// 0.15-0.95 組立（車体→車輪→ラム）→ 1.4-7.2 走行 → 衝突で城壁崩壊 → 9.0 終了
fn sb_besiege_timeline(t: f64, prev_t: f64) -> BesCmd {
    let crossed = |at: f64| prev_t < at && t >= at;
    let mut build = Vec::new();
    if crossed(0.15) {
        build.push(1);
    }
    if crossed(0.55) {
        build.push(2);
    }
    if crossed(0.95) {
        build.push(3);
    }
    let drive = if (1.4..7.2).contains(&t) { 1.0 } else { 0.0 };
    let mode = if !build.is_empty() {
        SbMode::Build
    } else if drive != 0.0 {
        SbMode::Drive
    } else {
        SbMode::Idle
    };
    BesCmd { build, drive, mode }
}

fn spawn_besiege_cluster(
    tick_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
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
            // 砂はいない: 建造と破壊に集中する
            let w1 = krapition_ecs::World::new();
            let mut w2 = krapition_ecs::World::new();
            // 城は最初から B 側に建っている（x108-150 はすべて B）
            let (castle_n, castle_bonds) = sb_castle(&mut w2, [120.0, 0.0, 49.05], 0);
            a.add_active_chunk(C1, Chunk::new(w1, [0.0, -9.81, 0.0]), 1).await;
            a.set_bounds(C1, b1).await;
            b.add_active_chunk(C2, Chunk::new(w2, [0.0, -9.81, 0.0]), 1).await;
            b.set_bounds(C2, b2).await;
            a.add_neighbor(C1, Neighbor { chunk: C2, owner: b.my_id(), bounds: b2 }).await;
            b.add_neighbor(C2, Neighbor { chunk: C1, owner: a.my_id(), bounds: b1 }).await;
            // ボンドは両ノードに複製（デブリが境界を越えても形が保たれる）
            let _ = a
                .with_world_mut(C1, move |w| apply_bond_specs(w, &castle_bonds))
                .await;

            let dt = 1.0 / 60.0;
            let mut t = 0.0f64;
            let mut prev_t;
            let mut prev_drive = 0.0f64;
            let mut handoffs = 0usize;
            let mut step = 0usize;
            let mut spawned = castle_n;
            let mut last_event_t = -10.0f64;
            let mut machine = Machine::default();
            let mut tick_rx = tick_rx;
            loop {
                if tick_rx.recv().await.is_none()
                    || stop.load(std::sync::atomic::Ordering::Relaxed)
                {
                    break;
                }
                prev_t = t;
                t += dt;
                step += 1;
                let cmd = sb_besiege_timeline(t, prev_t);
                // 組立（波ごとに車体→車輪→ラムを追加）
                for part in &cmd.build {
                    let p = *part;
                    let hubs = machine.hubs.clone();
                    let res = a
                        .with_world_mut(C1, move |w| {
                            // build_id は部品間で同じもの（part3 が part1 の
                            // EntityId を参照するため）。step は使わないこと
                            sb_machine_part(w, p, MACHINE_ORIGIN, 0, &hubs)
                        })
                        .await;
                    if let Some(mp) = res {
                        let specs = mp.bonds.clone();
                        let _ = b
                            .with_world_mut(C2, move |w| apply_bond_specs(w, &specs))
                            .await;
                        spawned += mp.balls;
                        machine.chassis.extend(mp.chassis);
                        machine.hubs.extend(mp.hubs);
                        machine.wheels.extend(mp.wheels);
                        last_event_t = t;
                    }
                }
                // 走行（両ノードに掛ける。EntityId 解決なので所有している分だけ効く）
                if cmd.drive != 0.0 {
                    let dir = cmd.drive;
                    let _ = a
                        .with_world_mut(C1, |w| sb_drive(w, &machine, dir, 76.0, dt))
                        .await;
                    let _ = b
                        .with_world_mut(C2, |w| sb_drive(w, &machine, dir, 76.0, dt))
                        .await;
                    if prev_drive == 0.0 {
                        last_event_t = t;
                    }
                }
                prev_drive = cmd.drive;
                // 物理ステップ（両ノード）+ ボンド + 接触解決 + 全球減衰
                // （減衰 0.94: 支えられた球の速度蓄積 vy≈-2.6 → 0.043/チック、
                //   XLIMIT 0.10*1.7=0.17 の内側で城が安定して立つ）
                let _ = a.step_chunk_until(C1, t).await;
                let _ = b.step_chunk_until(C2, t).await;
                let _ = a
                    .with_world_mut(C1, |w| {
                        w.solve_bonds(6);
                        let c = detect_collisions(w, 2.5);
                        resolve_contacts(w, &c);
                        w.solve_bonds(4);
                        sb_damp_all(w, 0.94);
                    })
                    .await;
                let _ = b
                    .with_world_mut(C2, |w| {
                        w.solve_bonds(6);
                        let c = detect_collisions(w, 2.5);
                        resolve_contacts(w, &c);
                        w.solve_bonds(4);
                        sb_damp_all(w, 0.94);
                    })
                    .await;
                // 床・壁（砂と同じ制限ボックス）
                let _ = a
                    .with_world_mut(C1, |w| {
                        w.confine_box([0.0, 0.0, 45.0], [200.0, 100.0, 55.0], 0.12, 0.05);
                    })
                    .await;
                let _ = b
                    .with_world_mut(C2, |w| {
                        w.confine_box([0.0, 0.0, 45.0], [200.0, 100.0, 55.0], 0.12, 0.05);
                    })
                    .await;
                // 同期（ghost 更新と handoff）
                if let Ok(rep) = a.sync_round(C1, 5.0).await {
                    for (_, o) in &rep.handoffs {
                        if matches!(o, krapition_cluster::boundary::HandoffOutcome::Remote(_)) {
                            handoffs += 1;
                        }
                    }
                }
                if let Ok(rep) = b.sync_round(C2, 5.0).await {
                    for (_, o) in &rep.handoffs {
                        if matches!(o, krapition_cluster::boundary::HandoffOutcome::Remote(_)) {
                            handoffs += 1;
                        }
                    }
                }
                let mut broken = 0usize;
                let mut s = SbSnap {
                    handoffs,
                    step,
                    sim: t,
                    mode: cmd.mode.name(),
                    point: [0.0; 3],
                    flash_age: t - last_event_t,
                    spawned,
                    ..Default::default()
                };
                if let Some(w) = a.clone_world(C1).await {
                    broken += w.bond_breaks();
                    let pos = w.col_pos();
                    let alive = w.col_alive();
                    let rad = w.col_radius();
                    for (i, al) in alive.iter().enumerate() {
                        if *al {
                            s.a.push([pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32]);
                            s.ra.push(rad[i]);
                        }
                    }
                }
                if let Some(w) = b.clone_world(C2).await {
                    broken += w.bond_breaks();
                    let pos = w.col_pos();
                    let alive = w.col_alive();
                    let rad = w.col_radius();
                    for (i, al) in alive.iter().enumerate() {
                        if *al {
                            s.b.push([pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32]);
                            s.rb.push(rad[i]);
                        }
                    }
                }
                s.broken = broken;
                *snap.write().unwrap() = s;
            }
            a.shutdown().await;
            b.shutdown().await;
        });
    })
}

/// 画面なし攻城兵器撮影: KRAPITION_CAPTURE=<dir> + KRAPITION_BESIEGE=1。
/// 描画フレームが物理チックを駆動する（1 フレーム = 1 チック = 1/60 sim）。
fn run_capture_besiege(
    dir: &str,
    frames: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let glow = std::env::var("KRAPITION_GLOW").map(|v| v == "1").unwrap_or(false);
    let (cw, ch) = std::env::var("KRAPITION_CAPTURE_SIZE")
        .ok()
        .and_then(|v| {
            let mut it = v.split('x');
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        })
        .unwrap_or((1280, 720));
    let ppp = cw as f32 / 1280.0;
    std::fs::create_dir_all(dir)?;
    pollster::block_on(async move {
        let mut r = OffscreenRenderer::new(cw, ch).await.expect("offscreen renderer");
        let egui_ctx = Renderer::egui_context();
        let camera = Camera {
            eye: Vec3::new(99.0, 30.0, 145.0),
            target: Vec3::new(99.0, 9.0, 50.0),
            up: Vec3::Y,
            fov_y_rad: 1.0,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let snap = std::sync::Arc::new(std::sync::RwLock::new(SbSnap::default()));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_besiege_cluster(tick_rx, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        let mut frames_done = 0u64;
        let mut sim_time = 0f64;
        let start = Instant::now();
        while frames_done < frames as u64 {
            // 壁時計 30fps に同期（動画＝実時間）
            let target = start + Duration::from_secs_f64(frames_done as f64 / 30.0);
            let now = Instant::now();
            if now < target {
                std::thread::sleep(target - now);
            }
            sim_time += 1.0 / 30.0;
            // このフレームの物理チックを依頼（1 フレーム = 1 チック）
            let _ = tick_tx.send(());
            let (sa, sb_pos, ra, rb, handoffs, step, sim, mode_name, spawned, broken) = {
                let s = snap.read().unwrap();
                (
                    s.a.clone(),
                    s.b.clone(),
                    s.ra.clone(),
                    s.rb.clone(),
                    s.handoffs,
                    s.step,
                    s.sim,
                    s.mode,
                    s.spawned,
                    s.broken,
                )
            };
            let pts_a: Vec<([f32; 3], f32)> =
                sa.iter().zip(ra.iter()).map(|(p, r)| (*p, *r)).collect();
            let pts_b: Vec<([f32; 3], f32)> =
                sb_pos.iter().zip(rb.iter()).map(|(p, r)| (*p, *r)).collect();
            let instances = pack_room_instances(&pts_a, &pts_b, &camera, glow);
            let vp = camera.view_proj();
            let fwd = (camera.target - camera.eye).normalize();
            let right = fwd.cross(camera.up).normalize();
            let up = right.cross(fwd).normalize();
            let cols = vp.to_cols_array_2d();
            let total = sa.len() + sb_pos.len();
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
                egui::Window::new("Besiege — 攻城兵器 (2 nodes)").show(ctx, |ui| {
                    ui.label(format!("entities: {total} (+{spawned} spawned)"));
                    ui.label(format!("handoffs: {handoffs}"));
                    ui.label(format!("破壊したボンド: {broken}"));
                    ui.label(format!("sim time: {sim:.2}s / step: {step}"));
                    ui.label(format!("mode: {mode_name}"));
                    ui.label(format!("GPU: {gpu_v}"));
                    ui.separator();
                    ui.label("色 = 所有ノード (A=橙 / B=青)");
                    ui.label("操作: 6 兵器を組立 / 7 城を築く / A・D 走行");
                });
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
            let bytes = r.render(cols, right.to_array(), up.to_array(), &instances, &[], Some(frame))?;
            use std::io::Write;
            file.write_all(&bytes)?;
            frames_done += 1;
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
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

// ===== 部屋シーン（家具と小物のシミュレーション） =====
//
// 家具は「静的な箱」（World::add_static_box、動かないコライダー）、小物は
// 動的な球（ボール・缶・家具の上に載っている物）。ゲーム側がシーンを
// 組み立て、物理エンジンは衝突だけを担当するという一般的な構成。
// 家具の描画はカメラ平面への凸多角形投影（側面寄りの視点で見えるように）。

/// 部屋の家具リスト: (min, max, RGB, 不透明度 0-255。0 は描画しない)。
/// 半透明なので、家具の奥の小物も透けて見える。
fn room_furniture() -> Vec<(([f64; 3], [f64; 3]), [f32; 3], u8)> {
    vec![
        // 部屋の殻: 床（描画する）・奥壁・左右の壁（描画しない）
        (([-25.0, -0.6, -15.0], [25.0, 0.0, 15.0]), [0.16, 0.18, 0.21], 170),
        (([-25.0, 0.0, -15.0], [25.0, 30.0, -14.0]), [0.34, 0.37, 0.42], 110),
        (([-25.0, 0.0, -15.0], [-24.0, 30.0, 15.0]), [0.3, 0.33, 0.38], 110),
        (([24.0, 0.0, -15.0], [25.0, 30.0, 15.0]), [0.3, 0.33, 0.38], 110),
        // テーブル（天板 + 4 脚）。Chunk 境界 x=0 をまたぐ
        (([-9.0, 13.0, -4.0], [3.0, 14.2, 4.0]), [0.55, 0.38, 0.22], 120),
        (([-8.5, 0.0, -3.5], [-7.5, 13.0, -2.5]), [0.45, 0.3, 0.18], 120),
        (([1.5, 0.0, -3.5], [2.5, 13.0, -2.5]), [0.45, 0.3, 0.18], 120),
        (([-8.5, 0.0, 2.5], [-7.5, 13.0, 3.5]), [0.45, 0.3, 0.18], 120),
        (([1.5, 0.0, 2.5], [2.5, 13.0, 3.5]), [0.45, 0.3, 0.18], 120),
        // 棚（右奥）: 板3枚 + 側板 + 背板
        (([16.0, 8.0, -12.0], [24.0, 9.2, -3.0]), [0.5, 0.35, 0.2], 120),
        (([16.0, 15.0, -12.0], [24.0, 16.2, -3.0]), [0.5, 0.35, 0.2], 120),
        (([16.0, 22.0, -12.0], [24.0, 23.2, -3.0]), [0.5, 0.35, 0.2], 120),
        (([16.0, 0.0, -12.0], [17.2, 23.2, -3.0]), [0.42, 0.28, 0.16], 120),
        (([22.8, 0.0, -12.0], [24.0, 23.2, -3.0]), [0.42, 0.28, 0.16], 120),
        (([16.0, 0.0, -12.0], [24.0, 23.2, -10.8]), [0.36, 0.24, 0.14], 0),
        // ソファ（左手前）
        (([-24.0, 0.0, 3.0], [-13.0, 5.0, 13.0]), [0.28, 0.38, 0.52], 120),
        (([-24.0, 5.0, 11.0], [-13.0, 13.0, 13.0]), [0.32, 0.42, 0.58], 120),
        (([-24.0, 5.0, 3.0], [-22.5, 9.0, 13.0]), [0.3, 0.4, 0.55], 120),
        (([-14.5, 5.0, 3.0], [-13.0, 9.0, 13.0]), [0.3, 0.4, 0.55], 120),
        // 木箱（右手前）
        (([8.0, 0.0, 8.0], [16.0, 6.0, 13.0]), [0.6, 0.44, 0.26], 120),
    ]
}

/// 物理コライダーとして家具を登録する（摩擦は接地面で効く）。
fn add_room_furniture(world: &mut krapition_ecs::World) {
    for ((min, max), _, _) in room_furniture() {
        world.add_static_box(min, max, 0.2, 0.12);
    }
}

/// 小物（動的な球）を部屋に配置する。テーブル・棚・ソファ・床・大玉。
fn populate_room_items(world: &mut krapition_ecs::World) {
    let batches: [(&str, u64, ParticleSpec); 6] = [
        (
            "table",
            0x70A1_0001,
            ParticleSpec {
                count: 150,
                bounds: ([-8.0, 14.7, -3.0], [2.0, 15.8, 3.0]),
                speed: (0.0, 0.4),
                radius: 0.45,
                mass: 1.0,
                restitution: 0.3,
            },
        ),
        (
            "shelf1",
            0x70A1_0002,
            ParticleSpec {
                count: 90,
                bounds: ([17.5, 9.7, -10.0], [22.5, 10.6, -4.0]),
                speed: (0.0, 0.3),
                radius: 0.4,
                mass: 1.0,
                restitution: 0.25,
            },
        ),
        (
            "shelf2",
            0x70A1_0003,
            ParticleSpec {
                count: 90,
                bounds: ([17.5, 16.7, -10.0], [22.5, 17.6, -4.0]),
                speed: (0.0, 0.3),
                radius: 0.4,
                mass: 1.0,
                restitution: 0.25,
            },
        ),
        (
            "shelf3",
            0x70A1_0004,
            ParticleSpec {
                count: 90,
                bounds: ([17.5, 23.7, -10.0], [22.5, 24.6, -4.0]),
                speed: (0.0, 0.3),
                radius: 0.4,
                mass: 1.0,
                restitution: 0.25,
            },
        ),
        (
            "floor",
            0x70A1_0005,
            ParticleSpec {
                count: 800,
                bounds: ([-23.0, 0.5, -13.0], [23.0, 2.5, 13.0]),
                speed: (0.0, 0.5),
                radius: 0.6,
                mass: 1.0,
                restitution: 0.3,
            },
        ),
        (
            "sofa",
            0x70A1_0006,
            ParticleSpec {
                count: 150,
                bounds: ([-23.0, 5.5, 4.0], [-14.0, 7.0, 12.0]),
                speed: (0.0, 0.4),
                radius: 0.5,
                mass: 1.0,
                restitution: 0.3,
            },
        ),
    ];
    for (_, seed, spec) in batches {
        populate(world, &generate_particles(seed, &spec));
    }
    // 大玉（転がすと目立つ）
    populate(
        world,
        &generate_particles(
            0x70A1_0007,
            &ParticleSpec {
                count: 60,
                bounds: ([-20.0, 0.6, -12.0], [20.0, 3.0, 12.0]),
                speed: (0.0, 0.5),
                radius: 1.4,
                mass: 2.0,
                restitution: 0.5,
            },
        ),
    );
}

/// 投影ヘルパ: ワールド座標 → egui ポイント座標。
fn room_project(
    vp: &glam::Mat4,
    p: [f32; 3],
    cw: f32,
    ch: f32,
    ppp: f32,
) -> Option<egui::Pos2> {
    let clip = vp * Vec4::new(p[0], p[1], p[2], 1.0);
    if clip.w <= 1e-3 {
        return None;
    }
    let ndc = [clip.x / clip.w, clip.y / clip.w];
    Some(egui::pos2(
        (ndc[0] * 0.5 + 0.5) * cw / ppp,
        (1.0 - (ndc[1] * 0.5 + 0.5)) * ch / ppp,
    ))
}

/// 凸包（モノトーンチェーン）。箱の投影多角形を整形するのに使う。
fn convex_hull(mut pts: Vec<egui::Pos2>) -> Vec<egui::Pos2> {
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let cross =
        |o: &egui::Pos2, a: &egui::Pos2, b: &egui::Pos2| {
            (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
        };
    let mut lower: Vec<egui::Pos2> = Vec::new();
    for p in &pts {
        while lower.len() >= 2 && cross(&lower[lower.len() - 2], &lower[lower.len() - 1], p) <= 0.0
        {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Vec<egui::Pos2> = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(&upper[upper.len() - 2], &upper[upper.len() - 1], p) <= 0.0
        {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// 家具の箱を 1 つ描く（8 頂点を投影して凸多角形で塗る）。
fn room_draw_box(
    painter: &egui::Painter,
    vp: &glam::Mat4,
    min: [f64; 3],
    max: [f64; 3],
    rgb: [f32; 3],
    alpha: u8,
    cw: f32,
    ch: f32,
    ppp: f32,
) {
    let mut pts = Vec::with_capacity(8);
    for i in 0..8 {
        let p = [
            if i & 1 == 0 { min[0] } else { max[0] },
            if i & 2 == 0 { min[1] } else { max[1] },
            if i & 4 == 0 { min[2] } else { max[2] },
        ];
        match room_project(vp, [p[0] as f32, p[1] as f32, p[2] as f32], cw, ch, ppp) {
            Some(q) => pts.push(q),
            None => return,
        }
    }
    let hull = convex_hull(pts);
    if hull.len() >= 3 {
        let fill = egui::Color32::from_rgba_unmultiplied(
            (rgb[0] * 255.0) as u8,
            (rgb[1] * 255.0) as u8,
            (rgb[2] * 255.0) as u8,
            alpha,
        );
        let edge = egui::Color32::from_black_alpha(70);
        painter.add(egui::Shape::convex_polygon(
            hull,
            fill,
            egui::Stroke::new(1.0, edge),
        ));
    }
}

/// 部屋全体（殻 + 家具）を描く。3D 球の上に重ねるので、奥の家具が手前の
/// 小物を隠すことがある（側面寄りの視点で最小限になるようカメラを調整）。
fn room_draw_overlay(painter: &egui::Painter, vp: &glam::Mat4, cw: f32, ch: f32, ppp: f32) {
    for ((min, max), rgb, alpha) in room_furniture() {
        if alpha > 0 {
            room_draw_box(painter, vp, min, max, rgb, alpha, cw, ch, ppp);
        }
    }
}

/// 部屋シーンの演出スクリプト（撮影用・実時間 0.5 倍速）。
fn room_timeline(t: f64, prev_t: f64, dt: f64) -> SbCmd {
    let crossed = |at: f64| prev_t < at && t >= at;
    let lerp = |t0: f64, t1: f64, ax: f64, ay: f64, bx: f64, by: f64| {
        let u = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
        [ax + (bx - ax) * u, ay + (by - ay) * u, 0.0]
    };
    // カーソル経路（部屋座標。z は 0 平面）
    let cursor = if t < 0.3 {
        [-8.0, 16.0, 0.0]
    } else if t < 1.3 {
        lerp(0.3, 1.3, -8.0, 16.0, 2.0, 16.0)
    } else if t < 1.8 {
        [-2.0, 12.0, 0.0]
    } else if t < 2.6 {
        [-2.0, 12.0, 0.0]
    } else if t < 3.6 {
        lerp(2.6, 3.6, -6.0, 4.0, 6.0, 4.0)
    } else if t < 4.0 {
        [-5.0, 20.0, 0.0]
    } else if t < 5.2 {
        [-5.0, 20.0, 0.0]
    } else if t < 5.8 {
        [16.0, 16.0, 0.0]
    } else if t < 6.8 {
        lerp(5.8, 6.8, 14.0, 6.0, 0.0, 6.0)
    } else if t < 7.0 {
        [0.0, 20.0, 0.0]
    } else {
        [5.0, 20.0, 0.0]
    };
    let prev = if prev_t < 0.3 {
        [-8.0, 16.0, 0.0]
    } else if prev_t < 1.3 {
        lerp_at(prev_t, 0.3, 1.3, -8.0, 16.0, 2.0, 16.0)
    } else if prev_t < 2.6 {
        [-2.0, 12.0, 0.0]
    } else if prev_t < 3.6 {
        lerp_at(prev_t, 2.6, 3.6, -6.0, 4.0, 6.0, 4.0)
    } else if prev_t < 5.2 {
        [-5.0, 20.0, 0.0]
    } else if prev_t < 5.8 {
        [16.0, 16.0, 0.0]
    } else if prev_t < 6.8 {
        lerp_at(prev_t, 5.8, 6.8, 14.0, 6.0, 0.0, 6.0)
    } else {
        [5.0, 20.0, 0.0]
    };
    let cursor_vel = [
        ((cursor[0] - prev[0]) / dt) as f32,
        ((cursor[1] - prev[1]) / dt) as f32,
        0.0,
    ];
    let (pour_x, pour) = if crossed(4.0) {
        (-5.0, 300)
    } else if crossed(7.0) {
        (5.0, 300)
    } else {
        (0.0, 0)
    };
    let (thrust, thrust_point) = if crossed(1.8) {
        (true, [-2.0, 15.5, 0.0])
    } else if crossed(5.2) {
        (true, [19.0, 10.0, 0.0])
    } else {
        (false, [0.0; 3])
    };
    let mut mode = SbMode::Idle;
    if thrust {
        mode = SbMode::Thrust;
    } else if pour > 0 {
        mode = SbMode::Pour;
    } else {
        let sp = (cursor_vel[0] * cursor_vel[0] + cursor_vel[1] * cursor_vel[1]).sqrt();
        if sp > 1.5 {
            mode = SbMode::Push;
        }
    }
    SbCmd {
        cursor,
        cursor_vel,
        pour_x,
        pour,
        thrust,
        thrust_point,
        stamps: Vec::new(),
        mode,
    }
}

fn lerp_at(t: f64, t0: f64, t1: f64, ax: f64, ay: f64, bx: f64, by: f64) -> [f64; 3] {
    let u = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
    [ax + (bx - ax) * u, ay + (by - ay) * u, 0.0]
}

/// 部屋シーン（2ノード）のスナップショット。砂と同じ構造を使う。
#[derive(Default, Clone)]
struct RoomSnap {
    a: Vec<[f32; 3]>,
    b: Vec<[f32; 3]>,
    ra: Vec<f32>,
    rb: Vec<f32>,
    handoffs: usize,
    step: usize,
    sim: f64,
    mode: &'static str,
    point: [f32; 3],
    flash_age: f64,
    spawned: usize,
}

fn spawn_room_cluster(
    tick_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
    snap: std::sync::Arc<std::sync::RwLock<RoomSnap>>,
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
            // 部屋の境界（中央 x=0 で 2 ノードに分割）
            let b1 = Bounds { min: [-25.0, 0.0, -15.0], max: [0.0, 30.0, 15.0] };
            let b2 = Bounds { min: [0.0, 0.0, -15.0], max: [25.0, 30.0, 15.0] };
            // 家具は両ノードに登録（静的なので同期不要）
            let mut w1 = krapition_ecs::World::new();
            let mut w2 = krapition_ecs::World::new();
            for world in [&mut w1, &mut w2] {
                add_room_furniture(world);
            }
            // 小物: 左半分（テーブル左・床左・ソファ）と右半分（テーブル右・床右・棚）
            populate(
                &mut w1,
                &generate_particles(
                    0x70A1_0011,
                    &ParticleSpec {
                        count: 80,
                        bounds: ([-8.0, 14.7, -3.0], [-0.5, 15.8, 3.0]),
                        speed: (0.0, 0.4),
                        radius: 0.45,
                        mass: 1.0,
                        restitution: 0.3,
                    },
                ),
            );
            populate(
                &mut w2,
                &generate_particles(
                    0x70A1_0012,
                    &ParticleSpec {
                        count: 70,
                        bounds: ([0.5, 14.7, -3.0], [2.0, 15.8, 3.0]),
                        speed: (0.0, 0.4),
                        radius: 0.45,
                        mass: 1.0,
                        restitution: 0.3,
                    },
                ),
            );
            populate(
                &mut w2,
                &generate_particles(
                    0x70A1_0013,
                    &ParticleSpec {
                        count: 240,
                        bounds: ([17.5, 9.7, -10.0], [22.5, 24.6, -4.0]),
                        speed: (0.0, 0.3),
                        radius: 0.4,
                        mass: 1.0,
                        restitution: 0.25,
                    },
                ),
            );
            populate(
                &mut w1,
                &generate_particles(
                    0x70A1_0014,
                    &ParticleSpec {
                        count: 400,
                        bounds: ([-23.0, 0.5, -13.0], [-0.5, 2.5, 13.0]),
                        speed: (0.0, 0.5),
                        radius: 0.6,
                        mass: 1.0,
                        restitution: 0.3,
                    },
                ),
            );
            populate(
                &mut w2,
                &generate_particles(
                    0x70A1_0015,
                    &ParticleSpec {
                        count: 400,
                        bounds: ([0.5, 0.5, -13.0], [23.0, 2.5, 13.0]),
                        speed: (0.0, 0.5),
                        radius: 0.6,
                        mass: 1.0,
                        restitution: 0.3,
                    },
                ),
            );
            populate(
                &mut w1,
                &generate_particles(
                    0x70A1_0016,
                    &ParticleSpec {
                        count: 140,
                        bounds: ([-23.0, 5.5, 4.0], [-14.0, 7.0, 12.0]),
                        speed: (0.0, 0.4),
                        radius: 0.5,
                        mass: 1.0,
                        restitution: 0.3,
                    },
                ),
            );
            populate(
                &mut w1,
                &generate_particles(
                    0x70A1_0017,
                    &ParticleSpec {
                        count: 30,
                        bounds: ([-20.0, 0.6, -12.0], [-1.0, 3.0, 12.0]),
                        speed: (0.0, 0.5),
                        radius: 1.4,
                        mass: 2.0,
                        restitution: 0.5,
                    },
                ),
            );
            populate(
                &mut w2,
                &generate_particles(
                    0x70A1_0018,
                    &ParticleSpec {
                        count: 30,
                        bounds: ([1.0, 0.6, -12.0], [20.0, 3.0, 12.0]),
                        speed: (0.0, 0.5),
                        radius: 1.4,
                        mass: 2.0,
                        restitution: 0.5,
                    },
                ),
            );
            a.add_active_chunk(C1, Chunk::new(w1, [0.0, -9.81, 0.0]), 1).await;
            a.set_bounds(C1, b1).await;
            b.add_active_chunk(C2, Chunk::new(w2, [0.0, -9.81, 0.0]), 1).await;
            b.set_bounds(C2, b2).await;
            a.add_neighbor(C1, Neighbor { chunk: C2, owner: b.my_id(), bounds: b2 }).await;
            b.add_neighbor(C2, Neighbor { chunk: C1, owner: a.my_id(), bounds: b1 }).await;

            let dt = 1.0 / 60.0;
            let mut t = 0.0f64;
            let mut prev_t = 0.0f64;
            let mut handoffs = 0usize;
            let mut step = 0usize;
            let mut spawned = 0usize;
            let mut last_event_t = -10.0f64;
            let mut tick_rx = tick_rx;
            loop {
                if tick_rx.recv().await.is_none()
                    || stop.load(std::sync::atomic::Ordering::Relaxed)
                {
                    break;
                }
                prev_t = t;
                t += dt;
                step += 1;
                let cmd = room_timeline(t, prev_t, dt);
                if cmd.pour > 0 {
                    let (owner, cid) = if cmd.pour_x < 0.0 { (&a, C1) } else { (&b, C2) };
                    let px = cmd.pour_x;
                    let n = cmd.pour;
                    let burst = step as u64;
                    owner
                        .with_world_mut(cid, move |w| {
                            sb_pour(w, px, 26.0, n, 0.55, burst);
                        })
                        .await;
                    spawned += cmd.pour;
                }
                if cmd.thrust {
                    let p = cmd.thrust_point;
                    let _ = a.with_world_mut(C1, move |w| {
                        sb_thrust(w, p, 12.0, 45.0);
                    })
                    .await;
                    let _ = b.with_world_mut(C2, move |w| {
                        sb_thrust(w, p, 12.0, 45.0);
                    })
                    .await;
                }
                if cmd.pour > 0 || cmd.thrust {
                    last_event_t = t;
                }
                // 物理（両ノード）+ 接触 + 家具衝突 + カーソル + 壁
                let _ = a.step_chunk_until(C1, t).await;
                let _ = b.step_chunk_until(C2, t).await;
                let _ = a.with_world_mut(C1, |w| {
                    let c = detect_collisions(w, 3.0);
                    resolve_contacts(w, &c);
                    let _ = w.collide_static_boxes();
                })
                .await;
                let _ = b.with_world_mut(C2, |w| {
                    let c = detect_collisions(w, 3.0);
                    resolve_contacts(w, &c);
                    let _ = w.collide_static_boxes();
                })
                .await;
                let sb = Sandbox { point: cmd.cursor, vel: cmd.cursor_vel, radius: 2.5 };
                let _ = a
                    .with_world_mut(C1, move |w| {
                        sb.interact(w, 0.2);
                        let _ = w.confine_box([-25.0, 0.0, -15.0], [25.0, 30.0, 15.0], 0.1, 0.05);
                    })
                    .await;
                let _ = b
                    .with_world_mut(C2, move |w| {
                        sb.interact(w, 0.2);
                        let _ = w.confine_box([-25.0, 0.0, -15.0], [25.0, 30.0, 15.0], 0.1, 0.05);
                    })
                    .await;
                if let Ok(rep) = a.sync_round(C1, 5.0).await {
                    for (_, o) in &rep.handoffs {
                        if matches!(o, krapition_cluster::boundary::HandoffOutcome::Remote(_)) {
                            handoffs += 1;
                        }
                    }
                }
                if let Ok(rep) = b.sync_round(C2, 5.0).await {
                    for (_, o) in &rep.handoffs {
                        if matches!(o, krapition_cluster::boundary::HandoffOutcome::Remote(_)) {
                            handoffs += 1;
                        }
                    }
                }
                let mut s = RoomSnap {
                    handoffs,
                    step,
                    sim: t,
                    mode: cmd.mode.name(),
                    point: [cmd.cursor[0] as f32, cmd.cursor[1] as f32, cmd.cursor[2] as f32],
                    flash_age: t - last_event_t,
                    spawned,
                    ..Default::default()
                };
                if let Some(w) = a.clone_world(C1).await {
                    let pos = w.col_pos();
                    let alive = w.col_alive();
                    let rad = w.col_radius();
                    for (i, al) in alive.iter().enumerate() {
                        if *al {
                            s.a.push([pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32]);
                            s.ra.push(rad[i]);
                        }
                    }
                }
                if let Some(w) = b.clone_world(C2).await {
                    let pos = w.col_pos();
                    let alive = w.col_alive();
                    let rad = w.col_radius();
                    for (i, al) in alive.iter().enumerate() {
                        if *al {
                            s.b.push([pos[i][0] as f32, pos[i][1] as f32, pos[i][2] as f32]);
                            s.rb.push(rad[i]);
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

/// 部屋の小物をオーナー色 + 実半径でインスタンス化する。
fn pack_room_instances(
    a: &[([f32; 3], f32)],
    b: &[([f32; 3], f32)],
    camera: &Camera,
    glow: bool,
) -> Vec<Instance> {
    let frustum = Frustum::from_view_proj(camera.view_proj());
    let eye = camera.eye;
    let mut items: Vec<Instance> = Vec::with_capacity(a.len() + b.len());
    let mut push = |pts: &[([f32; 3], f32)], owner_a: bool, items: &mut Vec<Instance>| {
        let col: [f32; 3] = if owner_a { [1.0, 0.55, 0.2] } else { [0.3, 0.8, 1.0] };
        for (p, r) in pts {
            let c = Vec3::new(p[0], p[1], p[2]);
            if !frustum.sphere_visible(c, *r) {
                continue;
            }
            items.push(Instance {
                pos: [c.x, c.y, c.z],
                scale: *r,
                color: col,
                _pad: 0.0,
            });
        }
    };
    push(a, true, &mut items);
    push(b, false, &mut items);
    // 手前から順に描くため距離でソート
    items.sort_by(|x, y| {
        let dx = x.pos[0] - eye.x;
        let dy = x.pos[1] - eye.y;
        let dz = x.pos[2] - eye.z;
        let da = dx * dx + dy * dy + dz * dz;
        let ex = y.pos[0] - eye.x;
        let ey = y.pos[1] - eye.y;
        let ez = y.pos[2] - eye.z;
        let db = ex * ex + ey * ey + ez * ez;
        da.total_cmp(&db)
    });
    let mut out = items;
    if glow {
        for inst in out.iter_mut() {
            inst.color = [inst.color[0] * 0.42, inst.color[1] * 0.42, inst.color[2] * 0.42];
        }
    }
    out
}

/// 画面なし部屋シーン撮影: KRAPITION_CAPTURE=<dir> + KRAPITION_ROOM=1。
fn run_capture_room(dir: &str, frames: usize) -> Result<(), Box<dyn std::error::Error>> {
    let glow = std::env::var("KRAPITION_GLOW").map(|v| v == "1").unwrap_or(false);
    let (cw, ch) = std::env::var("KRAPITION_CAPTURE_SIZE")
        .ok()
        .and_then(|v| {
            let mut it = v.split('x');
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        })
        .unwrap_or((1280u32, 720u32));
    let (cwf, chf) = (cw as f32, ch as f32);
    let ppp = cwf / 1280.0;
    std::fs::create_dir_all(dir)?;
    pollster::block_on(async move {
        let mut r = OffscreenRenderer::new(cw, ch).await.expect("offscreen renderer");
        let egui_ctx = Renderer::egui_context();
        let mut camera = Camera {
            eye: Vec3::new(0.0, 34.0, 80.0),
            target: Vec3::new(0.0, 10.0, 0.0),
            up: Vec3::Y,
            fov_y_rad: 0.85,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let snap = std::sync::Arc::new(std::sync::RwLock::new(RoomSnap::default()));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_room_cluster(tick_rx, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        let mut frames_done = 0u64;
        let mut sim_time = 0f64;
        let start = Instant::now();
        while frames_done < frames as u64 {
            let target = start + Duration::from_secs_f64(frames_done as f64 / 30.0);
            let now = Instant::now();
            if now < target {
                std::thread::sleep(target - now);
            }
            sim_time += 1.0 / 30.0;
            let _ = tick_tx.send(());
            let (sa, sb_pos, ra, rb, handoffs, sim, mode_name, point, flash_age, spawned) = {
                let s = snap.read().unwrap();
                (
                    s.a.clone(),
                    s.b.clone(),
                    s.ra.clone(),
                    s.rb.clone(),
                    s.handoffs,
                    s.sim,
                    s.mode,
                    s.point,
                    s.flash_age,
                    s.spawned,
                )
            };
            let pts_a: Vec<([f32; 3], f32)> =
                sa.iter().zip(ra.iter()).map(|(p, r)| (*p, *r)).collect();
            let pts_b: Vec<([f32; 3], f32)> =
                sb_pos.iter().zip(rb.iter()).map(|(p, r)| (*p, *r)).collect();
            let instances = pack_room_instances(&pts_a, &pts_b, &camera, glow);
            let vp = camera.view_proj();
            let fwd = (camera.target - camera.eye).normalize();
            let right = fwd.cross(camera.up).normalize();
            let up = right.cross(fwd).normalize();
            let cols = vp.to_cols_array_2d();
            let total = sa.len() + sb_pos.len();
            let gpu_v = r.adapter_name().to_string();
            let ball = room_project(&vp, point, cwf, chf, ppp).map(|q| (q.x, q.y));
            let mode_c = SbMode::by_name(mode_name);
            let flash = if flash_age < 0.45 && flash_age >= 0.0 {
                Some((8.0 + flash_age * 40.0, mode_c.color()))
            } else {
                None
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
                // 家具（静的箱）は背景レイヤに描く（HUD より下）
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Background,
                    egui::Id::new("room"),
                ));
                room_draw_overlay(&painter, &vp, cwf, chf, ppp);
                egui::Window::new("Room — 2 nodes").show(ctx, |ui| {
                    ui.label(format!("items: {total} (+{spawned} spawned)"));
                    ui.label(format!("handoffs: {handoffs}"));
                    ui.label(format!("sim time: {sim:.2}s"));
                    ui.label(format!("mode: {mode_name}"));
                    ui.label(format!("GPU: {gpu_v}"));
                    ui.separator();
                    ui.label("色 = 所有ノード (A=橙 / B=青)");
                    ui.label("家具 = 静的箱（テーブル・棚・ソファ・木箱）");
                });
                if let Some((cx, cy)) = ball {
                    let painter = ctx.layer_painter(egui::LayerId::new(
                        egui::Order::Foreground,
                        egui::Id::new("room_ball"),
                    ));
                    let _ = (cx, cy);
                    painter.circle_filled(egui::pos2(cx, cy), 6.0, mode_c.color());
                }
                if let Some((fr, fc)) = flash {
                    if let Some((cx, cy)) = ball {
                        let painter = ctx.layer_painter(egui::LayerId::new(
                            egui::Order::Foreground,
                            egui::Id::new("room_flash"),
                        ));
                        painter.circle_stroke(
                            egui::pos2(cx, cy),
                            fr as f32,
                            egui::Stroke::new(2.0, fc),
                        );
                    }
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
            let bytes = r.render(cols, right.to_array(), up.to_array(), &instances, &[], Some(frame))?;
            use std::io::Write;
            file.write_all(&bytes)?;
            frames_done += 1;
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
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
