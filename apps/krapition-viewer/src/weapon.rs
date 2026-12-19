//! 武器ゲーム: プレイヤーが武器を組み立て、手で握って振り、
//! 3D モデルのオブジェクトを殴って倒す。
//!
//! * 武器 = 球の鎖 + ボンド（距離拘束）。グリップ球は運動学的（inv_mass 0）
//!   で、手（カーソル／撮影スクリプト）の位置に毎チックセットされる。
//!   グリップが急に動くと慣性で武器が遅れ、それをボンドが引き戻す →
//!   バットのように振れる。
//! * オブジェクト = 箱状のボールクラスタ + ボンド。**intact なら OBJ モデル
//!   をフレームごと描画**し、ボンドが切れたらモデルをやめて中のボールを
//!   球として描く（割れる演出）。
//! * 2 ノード構成（境界 x=100）。武器もオブジェクトも handoff で所有権が
//!   移るので色が変わる。ボンドは両ノードに複製してある。

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use krapition_cluster::{Neighbor, Node};
use krapition_ecs::{EntityId, RigidBody, Transform, Velocity, World};
use krapition_physics::{Chunk, detect_collisions, resolve_contacts};
use krapition_renderer::mesh::{MeshInstance, MeshSet, quat_from_axes};
use krapition_renderer::{Camera, Frustum, OffscreenRenderer, gpu::EguiFrame, gpu::Renderer};
use krapition_region::Bounds;
use glam::Vec3;

use crate::{BondSpec, SbMode, apply_bond_specs, pack_room_instances};

// ===== メッシュ（OBJ） =====

pub const M_CRATE: usize = 0;
pub const M_BARREL: usize = 1;
pub const M_DUMMY: usize = 2;
pub const M_HANDLE: usize = 3;
pub const M_BLADE: usize = 4;
pub const M_GUARD: usize = 5;
pub const M_POMMEL: usize = 6;
pub const M_FLOOR: usize = 7;
pub const MESH_COUNT: usize = 8;

const MESH_NAMES: [&str; MESH_COUNT] = [
    "crate.obj",
    "barrel.obj",
    "dummy.obj",
    "handle.obj",
    "blade.obj",
    "guard.obj",
    "pommel.obj",
    "floor.obj",
];

const MESH_SOURCES: [&str; MESH_COUNT] = [
    include_str!("../assets/crate.obj"),
    include_str!("../assets/barrel.obj"),
    include_str!("../assets/dummy.obj"),
    include_str!("../assets/handle.obj"),
    include_str!("../assets/blade.obj"),
    include_str!("../assets/guard.obj"),
    include_str!("../assets/pommel.obj"),
    include_str!("../assets/floor.obj"),
];

/// OBJ セットを読み込む。`KRAPITION_ASSETS_DIR` を指定するとその場の
/// ファイルで差し替えできる（モデルを自分で作り替えるため）。
pub fn mesh_set() -> MeshSet {
    if let Ok(dir) = std::env::var("KRAPITION_ASSETS_DIR") {
        let mut srcs: Vec<String> = Vec::with_capacity(MESH_COUNT);
        for name in MESH_NAMES {
            match std::fs::read_to_string(format!("{dir}/{name}")) {
                Ok(s) => srcs.push(s),
                Err(_) => return MeshSet::from_sources(&MESH_SOURCES),
            }
        }
        let refs: Vec<&str> = srcs.iter().map(|s| s.as_str()).collect();
        return MeshSet::from_sources(&refs);
    }
    MeshSet::from_sources(&MESH_SOURCES)
}

// ===== 定数 =====

/// 武器のボール半径（モデルの中に隠れるサイズ）
const WR: f64 = 0.55;
/// オブジェクトのボール半径
const OR: f64 = 0.62;
/// オブジェクト格子の間隔
const SP: f64 = 1.35;
/// ボンド破断限界（|dist-rest|/rest）。衝撃で割れる側
const OBJ_LIMIT: f32 = 0.35;

const ALBEDO_CRATE: [f32; 3] = [0.62, 0.44, 0.26];
const ALBEDO_BARREL: [f32; 3] = [0.55, 0.34, 0.20];
const ALBEDO_DUMMY: [f32; 3] = [0.78, 0.74, 0.66];
const ALBEDO_HANDLE: [f32; 3] = [0.46, 0.31, 0.19];
const ALBEDO_STEEL: [f32; 3] = [0.76, 0.79, 0.85];
const ALBEDO_BRASS: [f32; 3] = [0.72, 0.62, 0.30];

/// 所有ノードの色（A=橙 / B=青）。描画の色決めに使う。
const OWNER_A: [f32; 3] = [1.0, 0.55, 0.2];
const OWNER_B: [f32; 3] = [0.3, 0.8, 1.0];

/// モデルの色 = アルベドと所有色のミックス（所有権が変わっても素材が見える）。
/// `mix` = 0.0 なら素材の色そのまま（インタラクティブ）、0.35 なら所有色を強く出す。
fn tint(albedo: [f32; 3], owner_a: bool, mix: f32) -> [f32; 4] {
    // 乗算: 素材の色を保ちつつ、所有ノードの色味を足す
    let o = if owner_a { OWNER_A } else { OWNER_B };
    [
        albedo[0] * (1.0 - mix + mix * o[0]),
        albedo[1] * (1.0 - mix + mix * o[1]),
        albedo[2] * (1.0 - mix + mix * o[2]),
        1.0,
    ]
}

fn spawn_ball(
    world: &mut World,
    id: EntityId,
    p: [f64; 3],
    r: f64,
    inv_mass: f32,
    rest: f32,
) {
    let _ = world.spawn(
        id,
        Transform {
            position: p,
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
        Velocity {
            linear: [0.0; 3],
            angular: [0.0; 3],
        },
        RigidBody {
            inverse_mass: inv_mass,
            friction: 0.0,
            restitution: rest,
        },
        r as f32,
    );
}

// ===== オブジェクト（箱状ボールクラスタ + OBJ モデル） =====

#[derive(Clone)]
pub struct ObjectDef {
    pub mesh: usize,
    pub balls: Vec<EntityId>,
    /// フレーム基準: b0→b1 が X、b0→b2 が Y
    pub b0: EntityId,
    pub b1: EntityId,
    pub b2: EntityId,
    /// intact 判定: 中心からの最遠距離（初期値 × 1.4 まで）
    pub intact_span: f64,
    pub albedo: [f32; 3],
    /// 最後に確定した姿勢。intact の間は毎チック更新し、破壊後は凍結
    /// （破片がバラバラの基準球で勝手に回転しないように）
    pub rot: [f32; 4],
    /// 一度割れたら元に戻らない（handoff 中の欠落でモデルが点滅しないため）
    pub broken: bool,
    /// 球が揃わない連続更新回数（欠落が続いてから broken にする）
    missing: u8,
}

/// 2×2×N の箱状ボールクラスタを生成する。各 2×2×2 セルを
/// 辺 + 面対角線 + 体対角線で剛性化する（限界 OBJ_LIMIT）。
fn box_cluster(
    world: &mut World,
    center: [f64; 3],
    layers: usize,
    seed: u64,
) -> (Vec<EntityId>, EntityId, EntityId, EntityId) {
    let id_of = |i: usize| EntityId(((seed as u128) << 64) | i as u128);
    // 添字: i(1bit) + j + k。j が3段でも衝突しないよう stride = 2*layers を使う
    let stride = 2 * layers;
    let mut balls = Vec::new();
    for k in 0..2 {
        for j in 0..layers {
            for i in 0..2 {
                let p = [
                    center[0] + (i as f64 - 0.5) * SP,
                    center[1] + (j as f64 - (layers as f64 - 1.0) * 0.5) * SP,
                    center[2] + (k as f64 - 0.5) * SP,
                ];
                let idx = i + 2 * j + stride * k;
                spawn_ball(world, id_of(idx), p, OR, 1.0, 0.2);
                balls.push(id_of(idx));
            }
        }
    }
    let mut bonds: Vec<BondSpec> = Vec::new();
    let face_pairs: [(usize, usize); 6] = [(0, 6), (1, 7), (0, 5), (2, 7), (0, 3), (4, 7)];
    for jl in 0..(layers - 1) {
        let lid = |li: usize| {
            let i = li & 1;
            let j = (li >> 1) & 1;
            let k = (li >> 2) & 1;
            id_of(i + 2 * (j + jl) + stride * k)
        };
        for li in 0..8usize {
            for a in 0..3u8 {
                if li & (1 << a) == 0 {
                    bonds.push((lid(li), lid(li | (1 << a)), SP as f32, OBJ_LIMIT));
                }
            }
        }
        let face = (SP * std::f64::consts::SQRT_2) as f32;
        let body = (SP * 3.0f64.sqrt()) as f32;
        for (x, y) in face_pairs {
            bonds.push((lid(x), lid(y), face, OBJ_LIMIT));
        }
        bonds.push((lid(0), lid(7), body, OBJ_LIMIT));
    }
    apply_bond_specs(world, &bonds);
    (balls, id_of(0), id_of(1), id_of(2))
}

/// オブジェクトを1体 spawn する。
pub fn spawn_object(world: &mut World, kind: u8, center: [f64; 3], seed: u64) -> ObjectDef {
    let id_of = |i: usize| EntityId(((seed as u128) << 64) | i as u128);
    let (mesh, albedo, balls, b0, b1, b2) = match kind {
        6 => {
            // 樽: 3 段
            let (balls, b0, b1, b2) = box_cluster(world, center, 3, seed);
            (M_BARREL, ALBEDO_BARREL, balls, b0, b1, b2)
        }
        7 => {
            // ダミー: 2 段の胴 + 頭ボール
            let (mut balls, b0, b1, b2) = box_cluster(world, center, 2, seed);
            let head = id_of(8);
            let hp = [center[0], center[1] + 2.0, center[2]];
            spawn_ball(world, head, hp, OR, 1.0, 0.2);
            balls.push(head);
            let mut bonds: Vec<BondSpec> = Vec::new();
            // 頭は上段の4球に繋ぐ（打撃で飛びやすいよう限界は弱め）
            for i in [0usize, 1] {
                for k in [0usize, 1] {
                    let tb = id_of(i + 2 * 1 + 4 * k);
                    let tp = [
                        center[0] + (i as f64 - 0.5) * SP,
                        center[1] + 0.5 * SP,
                        center[2] + (k as f64 - 0.5) * SP,
                    ];
                    let d = [
                        hp[0] - tp[0],
                        hp[1] - tp[1],
                        hp[2] - tp[2],
                    ];
                    let rest = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() as f32;
                    bonds.push((tb, head, rest, 0.35));
                }
            }
            apply_bond_specs(world, &bonds);
            (M_DUMMY, ALBEDO_DUMMY, balls, b0, b1, b2)
        }
        _ => {
            // 箱: 2 段
            let (balls, b0, b1, b2) = box_cluster(world, center, 2, seed);
            (M_CRATE, ALBEDO_CRATE, balls, b0, b1, b2)
        }
    };
    // intact 判定用のスパン（初期の中心からの最遠 × 1.4）
    let mut span = 0.0f64;
    for id in &balls {
        if let Some(s) = world.slot_of(*id) {
            let p = world.col_pos()[s];
            let d = [
                p[0] - center[0],
                p[1] - center[1],
                p[2] - center[2],
            ];
            span = span.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
        }
    }
    ObjectDef {
        mesh,
        balls,
        b0,
        b1,
        b2,
        intact_span: span * 1.4,
        albedo,
        rot: [0.0, 0.0, 0.0, 1.0],
        broken: false,
        missing: 0,
    }
}

// ===== 武器（パーツの組立） =====

#[derive(Clone)]
pub struct PartDef {
    pub mesh: usize,
    pub anchor: EntityId,
    pub albedo: [f32; 3],
}

/// 1 回の組立結果
#[derive(Default, Clone)]
pub struct BuiltPart {
    pub balls: Vec<EntityId>,
    pub bonds: Vec<BondSpec>,
    pub part: Option<PartDef>,
    pub grip: Option<EntityId>,
    pub tip: Option<EntityId>,
    pub guard: Option<(EntityId, EntityId)>,
    /// 剛体制御点: (先端球, グリップからの距離)。手はグリップと先端の
    /// 2 点を駆動して武器を剛体として扱う（柄が垂れ下がらない）。
    pub spine: Option<(EntityId, f64)>,
}

/// 武器の状態（撮影・インタラクティブ共通）
#[derive(Default, Clone)]
pub struct WeaponState {
    pub grip: Option<EntityId>,
    pub tip: Option<EntityId>,
    pub guard: Option<(EntityId, EntityId)>,
    pub spine: Option<(EntityId, f64)>,
    pub parts: Vec<PartDef>,
    pub balls: Vec<EntityId>,
}

impl WeaponState {
    pub fn ingest(&mut self, bp: BuiltPart) {
        self.balls.extend(bp.balls);
        if let Some(g) = bp.grip {
            self.grip = Some(g);
        }
        if let Some(t) = bp.tip {
            self.tip = Some(t);
        }
        if let Some(g) = bp.guard {
            self.guard = Some(g);
        }
        if let Some(sp) = bp.spine {
            self.spine = Some(sp);
        }
        if let Some(p) = bp.part {
            self.parts.push(p);
        }
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// 武器のパーツを1つ組み立てる。kind: 1=柄 2=刃 3=護手 4=杭。
/// `grip_pos` はグリップ位置（組立時点の手の位置）。ID は `seed` 基準で
/// パーツ間で共有する（刃が柄の ID を参照するため）。
pub fn build_part(world: &mut World, kind: u8, grip_pos: [f64; 3], seed: u64) -> BuiltPart {
    let id_of = |i: usize| EntityId(((seed as u128) << 64) | i as u128);
    let g = grip_pos;
    let mut out = BuiltPart::default();
    let mut bonds: Vec<BondSpec> = Vec::new();
    match kind {
        1 => {
            // 柄: 4 球。id0 がグリップ（inv_mass 0 = 手に運動学的に握られる）
            for k in 0..4 {
                let id = id_of(k);
                spawn_ball(
                    world,
                    id,
                    [g[0], g[1] + 1.3 * k as f64, g[2]],
                    WR,
                    if k == 0 { 0.0 } else { 0.4 },
                    0.1,
                );
                out.balls.push(id);
            }
            for k in 0..3u32 {
                bonds.push((id_of(k as usize), id_of(k as usize + 1), 1.3, f32::INFINITY));
            }
            out.grip = Some(id_of(0));
            out.spine = Some((id_of(3), 3.9));
            out.part = Some(PartDef {
                mesh: M_HANDLE,
                anchor: id_of(0),
                albedo: ALBEDO_HANDLE,
            });
        }
        2 => {
            // 刃: 6 球（y 5.2 .. 11.7）
            for k in 0..6 {
                let id = id_of(4 + k);
                spawn_ball(
                    world,
                    id,
                    [g[0], g[1] + 5.2 + 1.3 * k as f64, g[2]],
                    WR,
                    0.4,
                    0.1,
                );
                out.balls.push(id);
            }
            for k in 0..5usize {
                bonds.push((id_of(4 + k), id_of(5 + k), 1.3, f32::INFINITY));
            }
            bonds.push((id_of(3), id_of(4), 1.3, f32::INFINITY));
            out.tip = Some(id_of(9));
            out.spine = Some((id_of(9), 11.7));
            out.part = Some(PartDef {
                mesh: M_BLADE,
                anchor: id_of(4),
                albedo: ALBEDO_STEEL,
            });
        }
        3 => {
            // 護手: 2 球（グリップから ±1.1, y+4.55）
            let lp = [g[0] - 1.1, g[1] + 4.55, g[2]];
            let rp = [g[0] + 1.1, g[1] + 4.55, g[2]];
            spawn_ball(world, id_of(10), lp, WR, 0.4, 0.1);
            spawn_ball(world, id_of(11), rp, WR, 0.4, 0.1);
            out.balls.push(id_of(10));
            out.balls.push(id_of(11));
            let h3 = [g[0], g[1] + 3.9, g[2]];
            let b0 = [g[0], g[1] + 5.2, g[2]];
            let r_lr = dist3(lp, rp) as f32;
            let r_h = dist3(lp, h3) as f32;
            let r_b = dist3(lp, b0) as f32;
            bonds.push((id_of(10), id_of(11), r_lr, f32::INFINITY));
            bonds.push((id_of(10), id_of(3), r_h, f32::INFINITY));
            bonds.push((id_of(11), id_of(3), r_h, f32::INFINITY));
            bonds.push((id_of(10), id_of(4), r_b, f32::INFINITY));
            bonds.push((id_of(11), id_of(4), r_b, f32::INFINITY));
            out.guard = Some((id_of(10), id_of(11)));
            out.part = Some(PartDef {
                mesh: M_GUARD,
                anchor: id_of(10),
                albedo: ALBEDO_STEEL,
            });
        }
        4 => {
            // 杭: グリップ下のスパイク
            spawn_ball(world, id_of(12), [g[0], g[1] - 1.3, g[2]], WR, 0.4, 0.1);
            out.balls.push(id_of(12));
            bonds.push((id_of(0), id_of(12), 1.3, f32::INFINITY));
            out.part = Some(PartDef {
                mesh: M_POMMEL,
                anchor: id_of(12),
                albedo: ALBEDO_BRASS,
            });
        }
        _ => {}
    }
    apply_bond_specs(world, &bonds);
    out.bonds = bonds;
    out
}

/// 武器の向き（グリップ→先端の単位ベクトル）を手の速度に合わせる。
/// 速いときは速度方向へ、速くないときは上向きへ、最短経路で1チック最大
/// 0.30 rad 回す（急転換でも退化しない）。
pub fn update_dir(d: &mut [f64; 3], vel: [f64; 3]) {
    // 手の動きは xy 平面なので、向きも xy 平面内（z=0）の角度で管理する
    let speed = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
    let phi_d = d[1].atan2(d[0]);
    let phi_t = if speed > 2.0 {
        // 下向きすぎると刃が床を突き抜けるので -0.1 rad まで
        vel[1].atan2(vel[0]).max(-0.1)
    } else {
        std::f64::consts::FRAC_PI_2 // 速くないときは上向き
    };
    let mut delta = phi_t - phi_d;
    while delta > std::f64::consts::PI {
        delta -= 2.0 * std::f64::consts::PI;
    }
    while delta < -std::f64::consts::PI {
        delta += 2.0 * std::f64::consts::PI;
    }
    if delta.abs() > std::f64::consts::FRAC_PI_2 {
        // 大きな転換: 弧の中点が下（sin<0）なら、上を通る長い方を選ぶ
        // （刃が床を突き抜けない）
        let mid = phi_d + delta * 0.5;
        if mid.sin() < 0.0 {
            if delta > 0.0 {
                delta -= 2.0 * std::f64::consts::PI;
            } else {
                delta += 2.0 * std::f64::consts::PI;
            }
        }
    }
    let step = delta.clamp(-0.30, 0.30);
    let phi = phi_d + step;
    *d = [phi.cos(), phi.sin(), 0.0];
}

/// 手でグリップと先端の2点を運動学的に駆動する（武器を剛体として扱う）。
/// 位置は正確に置き、速度を与える（接触の運動量に効く）。存在しない
/// エンティティ（他ノード所有）は無視される。
pub fn apply_hand(
    world: &mut World,
    grip: EntityId,
    tip: EntityId,
    grip_pos: [f64; 3],
    tip_pos: [f64; 3],
    vel: [f32; 3],
) {
    if world.set_pos(grip, grip_pos) {
        if let Some(s) = world.slot_of(grip) {
            world.col_vel_mut()[s] = vel;
        }
    }
    if tip != grip && world.set_pos(tip, tip_pos) {
        if let Some(s) = world.slot_of(tip) {
            world.col_vel_mut()[s] = vel;
        }
    }
}

// ===== 手の軌道とタイムライン =====

/// 撮影用の手（グリップ）の軌道。14 秒の演出:
/// 組立 → 振り上げ → 横薙ぎ（右）→ 引き返し → 深い振込み → 最終ターン。
pub fn hand_path(t: f64) -> [f64; 3] {
    // (t0, t1, x0, y0, x1, y1)
    const K: [(f64, f64, f64, f64, f64, f64); 9] = [
        (0.0, 1.0, 78.0, 6.0, 78.0, 6.0),   // 組立（静止・刃は上向き）
        (1.0, 1.35, 78.0, 6.0, 64.0, 5.0),  // 振り上げ1
        (1.35, 2.1, 64.0, 5.0, 108.0, 2.0), // 薙ぎ1 → 箱
        (2.1, 2.7, 108.0, 2.0, 55.0, 5.0),  // 振り上げ2
        (2.7, 3.7, 55.0, 5.0, 132.0, 2.0),  // 振込2 → ダミー
        (3.7, 4.3, 132.0, 2.0, 70.0, 5.0),  // 振り上げ3
        (4.3, 5.4, 70.0, 5.0, 146.0, 2.0),  // 最終撃 → 樽
        (5.4, 7.0, 146.0, 2.0, 146.0, 2.0), // 維持（刃が上に戻る）
        (7.0, 12.0, 146.0, 2.0, 146.0, 2.0),
    ];
    let mut last = [K[0].2, K[0].3, 50.0];
    for (t0, t1, x0, y0, x1, y1) in K {
        if t < t1 {
            let u = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            return [x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, 50.0];
        }
        last = [x1, y1, 50.0];
    }
    last
}

/// 撮影タイムライン: 組立の波とモード表示。
pub struct WCmd {
    pub build: Option<u8>,
    pub mode: SbMode,
}

pub fn weapon_timeline(t: f64, prev_t: f64) -> WCmd {
    let crossed = |at: f64| prev_t < at && t >= at;
    let build = if crossed(0.1) {
        Some(1)
    } else if crossed(0.35) {
        Some(2)
    } else if crossed(0.6) {
        Some(3)
    } else if crossed(0.85) {
        Some(4)
    } else {
        None
    };
    let swinging = (1.0..2.2).contains(&t)
        || (2.7..3.8).contains(&t)
        || (4.3..5.5).contains(&t);
    let mode = if build.is_some() {
        SbMode::Build
    } else if swinging {
        SbMode::Swing
    } else {
        SbMode::Idle
    };
    WCmd { build, mode }
}

// ===== スナップショット構築（撮影・ウィンドウ共通） =====

pub type PositionMap = HashMap<EntityId, ([f64; 3], bool)>;

/// 複数ワールドから EntityId → (位置, A側所有か) のマップを作る。
pub fn position_map(entries: &[(&World, bool)]) -> PositionMap {
    let mut map = PositionMap::new();
    for (world, owner_a) in entries {
        let ids = world.col_ids();
        let pos = world.col_pos();
        let alive = world.col_alive();
        for (i, al) in alive.iter().enumerate() {
            if *al {
                map.insert(ids[i], (pos[i], *owner_a));
            }
        }
    }
    map
}

/// intact → モデル / 破壊 → 球 に振り分ける結果。
#[derive(Default)]
pub struct SceneInstances {
    pub a_spheres: Vec<([f32; 3], f32)>,
    pub b_spheres: Vec<([f32; 3], f32)>,
    pub models: Vec<(usize, MeshInstance)>,
}

fn push_sphere(out: &mut SceneInstances, p: [f64; 3], r: f32, owner_a: bool) {
    let inst = ([p[0] as f32, p[1] as f32, p[2] as f32], r);
    if owner_a {
        out.a_spheres.push(inst);
    } else {
        out.b_spheres.push(inst);
    }
}

/// 武器の描画フレーム（Y = グリップ→tip、X = 護手方向）。
fn weapon_quat(map: &PositionMap, w: &WeaponState) -> Option<([f32; 4], bool)> {
    let (g, g_a) = *map.get(w.grip.as_ref()?)?;
    let (t, _) = *map.get(w.tip.as_ref()?)?;
    let y = [t[0] - g[0], t[1] - g[1], t[2] - g[2]];
    let x = match w.guard {
        Some((l, r)) => {
            let (lp, _) = *map.get(&l)?;
            let (rp, _) = *map.get(&r)?;
            [rp[0] - lp[0], rp[1] - lp[1], rp[2] - lp[2]]
        }
        None => {
            // 護手がまだ無い: Y と上向きの外積で X を決める（刃がカメラを向く）
            let c = [y[1] * 1.0 - y[2] * 0.0, y[2] * 0.0 - y[0] * 1.0, y[0] * 0.0 - y[1] * 0.0];
            if c[0] * c[0] + c[1] * c[1] + c[2] * c[2] < 1e-6 {
                [1.0, 0.0, 0.0]
            } else {
                c
            }
        }
    };
    let q = quat_from_axes(
        [x[0] as f32, x[1] as f32, x[2] as f32],
        [y[0] as f32, y[1] as f32, y[2] as f32],
    );
    Some((q, g_a))
}

/// intact 中は基準3球から姿勢を更新し、スパン超過で割れたら姿勢を凍結する。
/// 一度 broken になったら元に戻らない（復帰によるモデルの点滅を防ぐ）。
/// 球が揃わない連続8回で破壊扱い（handoff 中の一瞬の欠落では割れない）。
pub fn update_object_rotations(objects: &mut [ObjectDef], map: &PositionMap) {
    for o in objects.iter_mut() {
        if o.broken {
            continue;
        }
        let mut c = [0.0f64; 3];
        let mut missing = 0u8;
        for id in &o.balls {
            if let Some(&(p, _)) = map.get(id) {
                c[0] += p[0];
                c[1] += p[1];
                c[2] += p[2];
            } else {
                missing += 1;
            }
        }
        if missing > 0 {
            o.missing = o.missing.saturating_add(1);
            if o.missing > 8 {
                o.broken = true;
            }
            continue;
        }
        o.missing = 0;
        let n = o.balls.len() as f64;
        c = [c[0] / n, c[1] / n, c[2] / n];
        for id in &o.balls {
            let p = map.get(id).map(|&(p, _)| p).unwrap_or(c);
            if dist3(p, c) > o.intact_span {
                o.broken = true;
                break;
            }
        }
        if o.broken {
            continue;
        }
        if let (Some(p0), Some(p1), Some(p2)) =
            (map.get(&o.b0), map.get(&o.b1), map.get(&o.b2))
        {
            let x = [p1.0[0] - p0.0[0], p1.0[1] - p0.0[1], p1.0[2] - p0.0[2]];
            let y = [p2.0[0] - p0.0[0], p2.0[1] - p0.0[1], p2.0[2] - p0.0[2]];
            let lx = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            let ly = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt();
            // 基準球の間隔が初期値(1.35)から不自然に外れたら姿勢を更新しない
            if lx > 0.4 && lx < 4.0 && ly > 0.4 && ly < 4.0 {
                o.rot = quat_from_axes(
                    [x[0] as f32, x[1] as f32, x[2] as f32],
                    [y[0] as f32, y[1] as f32, y[2] as f32],
                );
            }
        }
    }
}

/// 位置マップからオブジェクトと兵器の描画物を作る。
pub fn scene_instances(
    map: &PositionMap,
    objects: &[ObjectDef],
    weapon: &WeaponState,
    mix: f32,
    meshes: &MeshSet,
) -> SceneInstances {
    let mut out = SceneInstances::default();
    // オブジェクト: intact ならモデル1つ、割れたら「自分のモデルの小さな破片」
    // を各球の位置に（粒子の球にはしない。姿勢は破壊時に凍結した値）
    for obj in objects {
        let pts: Vec<([f64; 3], bool)> =
            obj.balls.iter().filter_map(|id| map.get(id).copied()).collect();
        if pts.len() * 2 < obj.balls.len() {
            continue; // 大半が欠落しているフレームは描かない
        }
        let owner_a = map.get(&obj.b0).map(|&(_, a)| a).unwrap_or(true);
        if !obj.broken {
            let n = pts.len() as f64;
            let mut c = [0.0f64; 3];
            for (p, _) in &pts {
                c[0] += p[0];
                c[1] += p[1];
                c[2] += p[2];
            }
            let mut inst = MeshInstance::new(
                [(c[0] / n) as f32, (c[1] / n) as f32, (c[2] / n) as f32],
                [1.0, 1.0, 1.0],
                tint(obj.albedo, owner_a, mix),
            );
            inst.rot = obj.rot;
            out.models.push((obj.mesh, inst));
        } else {
            // 破片: 球間隔(1.35)に収まる大きさに縮めた同じモデル
            let e = meshes.extents(obj.mesh);
            let target = (SP as f32) * 0.96;
            let scale = [
                (target / e[0].max(1e-3)).clamp(0.05, 4.0),
                (target / e[1].max(1e-3)).clamp(0.05, 4.0),
                (target / e[2].max(1e-3)).clamp(0.05, 4.0),
            ];
            for (p, a) in pts {
                let mut inst = MeshInstance::new(
                    [p[0] as f32, p[1] as f32, p[2] as f32],
                    scale,
                    tint(obj.albedo, a, mix),
                );
                inst.rot = obj.rot;
                out.models.push((obj.mesh, inst));
            }
        }
    }
    // 武器: intact ならパーツをモデルで、ダメなら球で
    let mut weapon_models = Vec::new();
    let mut weapon_ok = false;
    if let Some((q, owner_a)) = weapon_quat(map, weapon) {
        let (g, _) = map.get(weapon.grip.as_ref().unwrap()).copied().unwrap();
        let (t, _) = map.get(weapon.tip.as_ref().unwrap()).copied().unwrap();
        if dist3(g, t) < 15.0 {
            weapon_ok = true;
            for part in &weapon.parts {
                if let Some(&(p, _)) = map.get(&part.anchor) {
                    let mut inst = MeshInstance::new(
                        [p[0] as f32, p[1] as f32, p[2] as f32],
                        [1.0, 1.0, 1.0],
                        tint(part.albedo, owner_a, mix),
                    );
                    inst.rot = q;
                    weapon_models.push((part.mesh, inst));
                }
            }
        }
    }
    if weapon_ok {
        out.models.extend(weapon_models);
    } else {
        for id in &weapon.balls {
            if let Some(&(p, a)) = map.get(id) {
                push_sphere(&mut out, p, WR as f32, a);
            }
        }
    }
    out
}

// ===== 2 ノード撮影 =====

/// スナップショット。
#[derive(Default, Clone)]
pub struct WeaponSnap {
    pub a: Vec<([f32; 3], f32)>,
    pub b: Vec<([f32; 3], f32)>,
    pub models: Vec<(usize, MeshInstance)>,
    pub handoffs: usize,
    pub step: usize,
    pub sim: f64,
    pub mode: &'static str,
    pub spawned: usize,
    pub broken: usize,
    pub alive: usize,
}

pub fn spawn_weapon_cluster(
    tick_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
    snap: Arc<RwLock<WeaponSnap>>,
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
            const C1: u64 = 1;
            const C2: u64 = 2;
            let b1 = Bounds { min: [0.0, 0.0, 0.0], max: [100.0, 100.0, 100.0] };
            let b2 = Bounds { min: [100.0, 0.0, 0.0], max: [200.0, 100.0, 100.0] };
            let w1 = World::new();
            let mut w2 = World::new();
            // オブジェクトは B 側（x > 100）に並べる
            let layout: [(u8, [f64; 3]); 6] = [
                (5, [112.0, 1.32, 50.0]),
                (5, [119.5, 1.32, 50.0]),
                (5, [127.0, 1.32, 50.0]),
                (7, [137.0, 1.4, 50.0]),
                (6, [146.0, 2.0, 50.0]),
                (6, [155.0, 2.0, 50.0]),
            ];
            let mut objects = Vec::new();
            for (n, (kind, pos)) in layout.iter().enumerate() {
                let seed = 0x6E00_0000_0000_0001u64.wrapping_add(n as u64);
                objects.push(spawn_object(&mut w2, *kind, *pos, seed));
            }
            // ボンド仕様は B 側に適用済み。A 側にも複製する
            // （デブリが境界を越えても形が保たれる）
            let object_bonds = w2.bond_specs();
            a.add_active_chunk(C1, Chunk::new(w1, [0.0, -9.81, 0.0]), 1).await;
            a.set_bounds(C1, b1).await;
            b.add_active_chunk(C2, Chunk::new(w2, [0.0, -9.81, 0.0]), 1).await;
            b.set_bounds(C2, b2).await;
            a.add_neighbor(C1, Neighbor { chunk: C2, owner: b.my_id(), bounds: b2 }).await;
            b.add_neighbor(C2, Neighbor { chunk: C1, owner: a.my_id(), bounds: b1 }).await;
            let _ = a
                .with_world_mut(C1, move |w| apply_bond_specs(w, &object_bonds))
                .await;

            let dt = 1.0 / 60.0;
            let mut t = 0.0f64;
            let mut prev_t;
            let mut handoffs = 0usize;
            let mut step = 0usize;
            let mut spawned = b.clone_world(C2).await.map(|w| w.alive_count()).unwrap_or(0);
            let mut last_event_t = -10.0f64;
            let weapon_seed = 0x6D00_0000_0000_0001u64;
            // 武器の向き（グリップ→先端）。初期は上向き
            let mut wdir = [0.0f64, 1.0, 0.0];
            let meshes = mesh_set();
            let mut weapon = WeaponState::default();
            let mut tick_rx = tick_rx;
            loop {
                if tick_rx.recv().await.is_none()
                    || stop.load(Ordering::Relaxed)
                {
                    break;
                }
                prev_t = t;
                t += dt;
                step += 1;
                let cmd = weapon_timeline(t, prev_t);
                // 組立（カーソル位置＝手の位置にパーツを追加）
                if let Some(kind) = cmd.build {
                    let g = hand_path(t);
                    let res = a
                        .with_world_mut(C1, move |w| build_part(w, kind, g, weapon_seed))
                        .await;
                    if let Some(bp) = res {
                        let specs = bp.bonds.clone();
                        let _ = b
                            .with_world_mut(C2, move |w| apply_bond_specs(w, &specs))
                            .await;
                        spawned += bp.balls.len();
                        weapon.ingest(bp);
                        last_event_t = t;
                    }
                }
                // 手: グリップと先端の2点を駆動して武器を剛体として振る
                if let (Some(grip), Some((top, len))) = (weapon.grip, weapon.spine) {
                    let target = hand_path(t);
                    let prev = hand_path(prev_t);
                    let hv64 = [
                        (target[0] - prev[0]) / dt,
                        (target[1] - prev[1]) / dt,
                        0.0,
                    ];
                    let d_old = wdir;
                    update_dir(&mut wdir, hv64);
                    let hv = [hv64[0] as f32, hv64[1] as f32, 0.0];
                    let tip_pos = [
                        target[0] + wdir[0] * len,
                        target[1] + wdir[1] * len,
                        target[2] + wdir[2] * len,
                    ];
                    let tip_prev = [
                        prev[0] + d_old[0] * len,
                        prev[1] + d_old[1] * len,
                        prev[2] + d_old[2] * len,
                    ];
                    let tip_vel = [
                        ((tip_pos[0] - tip_prev[0]) / dt) as f32,
                        ((tip_pos[1] - tip_prev[1]) / dt) as f32,
                        0.0,
                    ];
                    let _ = a
                        .with_world_mut(C1, move |w| {
                            apply_hand(w, grip, top, target, tip_pos, hv);
                            if let Some(s) = w.slot_of(top) {
                                w.col_vel_mut()[s] = tip_vel;
                            }
                        })
                        .await;
                    let _ = b
                        .with_world_mut(C2, move |w| {
                            apply_hand(w, grip, top, target, tip_pos, hv);
                            if let Some(s) = w.slot_of(top) {
                                w.col_vel_mut()[s] = tip_vel;
                            }
                        })
                        .await;
                }
                // 物理ステップ（両ノード）+ ボンド + 接触解決
                let _ = a.step_chunk_until(C1, t).await;
                let _ = b.step_chunk_until(C2, t).await;
                let _ = a
                    .with_world_mut(C1, |w| {
                        w.solve_bonds(6);
                        let c = detect_collisions(w, 2.5);
                        resolve_contacts(w, &c);
                        w.solve_bonds(4);
                    })
                    .await;
                let _ = b
                    .with_world_mut(C2, |w| {
                        w.solve_bonds(6);
                        let c = detect_collisions(w, 2.5);
                        resolve_contacts(w, &c);
                        w.solve_bonds(4);
                    })
                    .await;
                // 床・壁
                let _ = a
                    .with_world_mut(C1, |w| {
                        w.confine_box([0.0, 0.0, 45.0], [168.0, 100.0, 55.0], 0.1, 0.15);
                    })
                    .await;
                let _ = b
                    .with_world_mut(C2, |w| {
                        w.confine_box([0.0, 0.0, 45.0], [168.0, 100.0, 55.0], 0.1, 0.15);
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
                // スナップショット: 位置マップ → intact=モデル / 破壊=球
                let wa = a.clone_world(C1).await;
                let wb = b.clone_world(C2).await;
                let mut broken = wa.as_ref().map(|w| w.bond_breaks()).unwrap_or(0)
                    + wb.as_ref().map(|w| w.bond_breaks()).unwrap_or(0);
                let mut entries: Vec<(&World, bool)> = Vec::new();
                if let Some(w) = &wa {
                    entries.push((w, true));
                }
                if let Some(w) = &wb {
                    entries.push((w, false));
                }
                let map = position_map(&entries);
                update_object_rotations(&mut objects, &map);
                let alive = map.len();
                let scene = scene_instances(&map, &objects, &weapon, 0.5, &meshes);
                let s = WeaponSnap {
                    a: scene.a_spheres,
                    b: scene.b_spheres,
                    models: scene.models,
                    handoffs,
                    step,
                    sim: t,
                    mode: cmd.mode.name(),
                    spawned,
                    broken,
                    alive,
                };
                *snap.write().unwrap() = s;
            }
            a.shutdown().await;
            b.shutdown().await;
        });
    })
}

/// 画面なし武器ゲーム撮影: KRAPITION_CAPTURE=<dir> + KRAPITION_WEAPON=1。
pub fn run_capture_weapon(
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
    let mesh_set = mesh_set();
    pollster::block_on(async move {
        let mut r = OffscreenRenderer::new(cw, ch).await.expect("offscreen renderer");
        r.upload_meshes(&mesh_set);
        let egui_ctx = Renderer::egui_context();
        let camera = Camera {
            eye: Vec3::new(104.0, 22.0, 133.0),
            target: Vec3::new(104.0, 7.0, 50.0),
            up: Vec3::Y,
            fov_y_rad: 1.0,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let snap = Arc::new(RwLock::new(WeaponSnap::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_weapon_cluster(tick_rx, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        let mut frames_done = 0u64;
        let mut sim_time = 0f64;
        let start = Instant::now();
        // 床（所有色を付けない静的モデル）
        let floor = {
            let mut f = MeshInstance::new(
                [103.0, 0.0, 50.0],
                [1.0, 1.0, 1.0],
                [0.14, 0.15, 0.18, 1.0],
            );
            f.rot = [0.0, 0.0, 0.0, 1.0];
            f
        };
        while frames_done < frames as u64 {
            let target = start + Duration::from_secs_f64(frames_done as f64 / 30.0);
            let now = Instant::now();
            if now < target {
                std::thread::sleep(target - now);
            }
            sim_time += 1.0 / 30.0;
            let _ = tick_tx.send(());
            let (sa, sb, models, handoffs, step, sim, mode_name, spawned, broken, alive) = {
                let s = snap.read().unwrap();
                (
                    s.a.clone(),
                    s.b.clone(),
                    s.models.clone(),
                    s.handoffs,
                    s.step,
                    s.sim,
                    s.mode,
                    s.spawned,
                    s.broken,
                    s.alive,
                )
            };
            let instances = pack_room_instances(&sa, &sb, &camera, glow);
            // メッシュはメッシュ ID ごとに束ねてフランスタムカリング
            let frustum = Frustum::from_view_proj(camera.view_proj());
            let mut by_mesh: Vec<Vec<MeshInstance>> = vec![Vec::new(); mesh_set.len()];
            by_mesh[M_FLOOR].push(floor);
            for (id, inst) in &models {
                let bound = mesh_set.radius(*id)
                    * inst.scale[0].max(inst.scale[1]).max(inst.scale[2]);
                if frustum.sphere_visible(Vec3::from(inst.pos), bound) {
                    by_mesh[*id].push(*inst);
                }
            }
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
                egui::Window::new("Weapon — 武器ゲーム (2 nodes)").show(ctx, |ui| {
                    ui.label(format!("entities: {alive} (+{spawned} spawned)"));
                    ui.label(format!("handoffs: {handoffs}"));
                    ui.label(format!("割れたボンド: {broken}"));
                    ui.label(format!("sim time: {sim:.2}s / step: {step}"));
                    ui.label(format!("mode: {mode_name}"));
                    ui.label(format!("GPU: {gpu_v}"));
                    ui.separator();
                    ui.label("色 = 所有ノード (A=橙 / B=青)");
                    ui.label("操作: 1-4 武器のパーツ / マウスで振り殴る");
                    ui.label("　　  5 箱 / 6 樽 / 7 ダミー を配置");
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
            let bytes =
                r.render(cols, right.to_array(), up.to_array(), &instances, &by_mesh, Some(frame))?;
            use std::io::Write;
            file.write_all(&bytes)?;
            frames_done += 1;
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
