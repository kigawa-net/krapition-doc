//! MMO リアルワールドのデモ: 高さフィールド地形・空グラデーション・霧・
//! 頂点カラーのある詳細モデル（家・塔・木・岩・水晶・人物など）で、
//! krapition の MMO クライアント配信（near/mid/far 間引き）を描く。
//!
//! 世界は 3 チャンク / 2 ノード（A=C1 村 + C2 森/湖、B=C3 遺跡/山）で、
//! 描画はサーバ側ワールドではなく、実 TCP クライアントが受信した最新の
//! `ClientSnapshot`（エンティティ ID・位置・速度）から組み立てる。
//! エンティティ ID の下位 8bit にモデル種別、次の 8bit に yaw を埋め込む。
//!
//! 撮影: `KRAPITION_MMO_REAL=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=720`
//! ツアー: さらに `KRAPITION_MMO_TOUR=1`（24 秒の自動カメラ）
//! ウィンドウ: `KRAPITION_MMO_REAL=1`（KRAPITION_CAPTURE なし）
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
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
use krapition_renderer::mesh::{Mesh, MeshInstance, MeshSet, MeshVertex};
use krapition_renderer::{Camera, Frustum, OffscreenRenderer};

use crate::mmo_world::{tier_color, tier_rate, ChunkHud, MmoWorldSnap};

const C1: u64 = 1;
const C2: u64 = 2;
const C3: u64 = 3;
const CHUNKS: [u64; 3] = [C1, C2, C3];
const DT: f64 = 1.0 / 60.0;
const VIEWPOINT: [f64; 3] = [15.0, 12.0, 30.0];
const CHUNK_W: f64 = 60.0;
const TAU: f32 = std::f32::consts::TAU;
const LAKE_CX: f32 = 104.0;
const LAKE_CZ: f32 = 39.0;
const LAKE_RX: f32 = 10.0;
const LAKE_RZ: f32 = 8.0;
const WATER_Y: f32 = -0.38;

// ===== メッシュ ID =====

const M_TERRAIN: usize = 0;
const M_WATER: usize = 1;
const M_SKY: usize = 2;
const M_SUN: usize = 3;
const M_CLOUD: usize = 4;
const M_HOUSE_A: usize = 5;
const M_HOUSE_B: usize = 6;
const M_HOUSE_C: usize = 7;
const M_TOWER: usize = 8;
const M_SPIRE: usize = 9;
const M_RUIN_WALL: usize = 10;
const M_RUIN_COLUMN: usize = 11;
const M_WELL: usize = 12;
const M_STALL: usize = 13;
const M_DOCK: usize = 14;
const M_TREE_BROAD_A: usize = 15;
const M_TREE_BROAD_B: usize = 16;
const M_TREE_PINE_A: usize = 17;
const M_TREE_PINE_B: usize = 18;
const M_ROCK_A: usize = 19;
const M_ROCK_B: usize = 20;
const M_ROCK_C: usize = 21;
const M_CRYSTAL_A: usize = 22;
const M_CRYSTAL_B: usize = 23;
const M_CRYSTAL_C: usize = 24;
const M_LANTERN: usize = 25;
const M_BUSH_A: usize = 26;
const M_BUSH_B: usize = 27;
const M_GRASS: usize = 28;
const M_FENCE: usize = 29;
const M_CHAR_BASE: usize = 30;
const CHAR_VARIANTS: usize = 6;
const M_COUNT: usize = M_CHAR_BASE + CHAR_VARIANTS;

// ===== エンティティ種別 =====

const K_HOUSE: u8 = 1;
const K_TOWER: u8 = 2;
const K_SPIRE: u8 = 3;
const K_RUIN_WALL: u8 = 4;
const K_RUIN_COLUMN: u8 = 5;
const K_WELL: u8 = 6;
const K_STALL: u8 = 7;
const K_DOCK: u8 = 8;
const K_TREE_BROAD: u8 = 9;
const K_TREE_PINE: u8 = 10;
const K_ROCK: u8 = 11;
const K_CRYSTAL: u8 = 12;
const K_LANTERN: u8 = 13;
const K_BUSH: u8 = 14;
const K_GRASS: u8 = 15;
const K_FENCE: u8 = 16;
const K_CHAR: u8 = 17;

// ===== 基本数学・色・ノイズ =====

#[inline]
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if l > 1e-9 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}
#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
#[inline]
fn sstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
#[inline]
fn c4(rgb: [f32; 3]) -> [f32; 4] {
    [rgb[0], rgb[1], rgb[2], 1.0]
}
#[inline]
fn lit(r: f32, g: f32, b: f32) -> [f32; 4] {
    [r, g, b, 1.0]
}
/// 発光・空（ライティングとフォグを掛けない）色。
#[inline]
fn emit(r: f32, g: f32, b: f32) -> [f32; 4] {
    [r, g, b, 0.0]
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

fn hash3(seed: u32, x: i32, y: i32) -> f32 {
    let mut h = seed
        .wrapping_add((x as u32).wrapping_mul(374_761_393))
        .wrapping_add((y as u32).wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0xFFFF) as f32 / 65535.0
}

fn vnoise(x: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sz = fz * fz * (3.0 - 2.0 * fz);
    let a = hash3(seed, ix, iz);
    let b = hash3(seed, ix + 1, iz);
    let c = hash3(seed, ix, iz + 1);
    let d = hash3(seed, ix + 1, iz + 1);
    let ab = a + (b - a) * sx;
    let cd = c + (d - c) * sx;
    ab + (cd - ab) * sz
}

fn fbm(x: f32, z: f32, seed: u32) -> f32 {
    0.6 * vnoise(x, z, seed)
        + 0.28 * vnoise(x * 2.13 + 3.1, z * 2.13 - 1.7, seed.wrapping_add(1))
        + 0.12 * vnoise(x * 4.3 - 2.0, z * 4.3 + 4.0, seed.wrapping_add(2))
}

// ===== 地形・道・湖 =====

fn path_z(x: f32) -> f32 {
    29.0 + 3.5 * ((x - 8.0) * 0.045).sin() + 1.7 * (x * 0.12 + 0.5).sin()
}

fn lake_dist(x: f32, z: f32) -> f32 {
    (((x - LAKE_CX) / LAKE_RX).powi(2) + ((z - LAKE_CZ) / LAKE_RZ).powi(2)).sqrt()
}

/// 世界の高さ（基底 0 の谷 + 後方の山並み + 左右の丘 + C3 の峰 + 湖の窪み）。
fn world_h(x: f32, z: f32) -> f32 {
    let xf = sstep(0.0, 16.0, x) * (1.0 - sstep(164.0, 182.0, x));
    let zf = sstep(4.0, 16.0, z) * (1.0 - sstep(50.0, 64.0, z));
    let core = xf * zf;
    let micro =
        0.16 * (x * 0.33).sin() * (z * 0.41).cos() + 0.07 * (x * 0.87 + z * 0.63).sin();
    let mut h = micro * core;
    // 後方の山並み
    let back = sstep(10.0, -95.0, z);
    if back > 0.0 {
        let ridge = 25.0
            + 11.0 * (x * 0.042 + 0.6).sin()
            + 6.0 * (x * 0.095 + 1.7).sin()
            + 3.5 * (x * 0.21 + z * 0.045).sin()
            + 2.5 * vnoise(x * 0.15, z * 0.15, 7);
        h += back * back * ridge.max(0.0);
    }
    // 左右の丘
    let side = sstep(8.0, -45.0, x) + sstep(172.0, 225.0, x);
    if side > 0.0 {
        let ridge = 9.0
            + 5.0 * (z * 0.11 + x * 0.03).sin()
            + 3.0 * vnoise(x * 0.1, z * 0.1, 11);
        h += side * side * ridge.max(0.0);
    }
    // 前面のゆるい丘
    let front = sstep(62.0, 130.0, z);
    if front > 0.0 {
        h += front * (5.0 + 2.5 * (x * 0.07).sin());
    }
    // C3 の山（3 峰）
    let peaks = [
        (166.0f32, 8.0f32, 14.0f32, 10.0f32, 24.0f32),
        (152.0, 7.0, 11.0, 8.0, 13.0),
        (180.0, 10.0, 13.0, 11.0, 16.0),
    ];
    for &(px, pz, rx, rz, ph) in &peaks {
        let d = ((x - px) / rx).powi(2) + ((z - pz) / rz).powi(2);
        if d < 6.0 {
            h += ph * (-d * 1.15).exp();
        }
    }
    // 湖の窪み
    let ld = lake_dist(x, z);
    if ld < 1.1 {
        let basin = 1.0 - sstep(0.70, 1.02, ld);
        h -= 2.4 * basin;
    }
    h
}

fn terrain_normal(x: f32, z: f32) -> [f32; 3] {
    let e = 0.9;
    let dx = world_h(x + e, z) - world_h(x - e, z);
    let dz = world_h(x, z + e) - world_h(x, z - e);
    norm([-dx / (2.0 * e), 1.0, -dz / (2.0 * e)])
}

// ===== 配置 =====

struct Placement {
    kind: u8,
    x: f32,
    z: f32,
    yaw_q: u8,
}

fn yq(deg: f32) -> u8 {
    ((deg.rem_euclid(360.0) / 360.0) * 256.0).round() as u8
}

fn scatter(
    v: &mut Vec<Placement>,
    kind: u8,
    count: usize,
    seed: u64,
    xr: (f32, f32),
    zr: (f32, f32),
    min_dist: f32,
    path_clear: f32,
    lake_clear: f32,
    hmax: f32,
) {
    let mut rng = Lcg(seed);
    let mut placed = 0usize;
    let mut tries = 0usize;
    let random_yaw = matches!(
        kind,
        K_TREE_BROAD | K_TREE_PINE | K_ROCK | K_BUSH | K_CRYSTAL | K_GRASS
    );
    while placed < count && tries < count * 80 {
        tries += 1;
        let x = rng.range(xr.0 as f64, xr.1 as f64) as f32;
        let z = rng.range(zr.0 as f64, zr.1 as f64) as f32;
        if (z - path_z(x)).abs() < path_clear {
            continue;
        }
        if lake_clear > 0.0 && lake_dist(x, z) < lake_clear {
            continue;
        }
        if world_h(x, z) > hmax {
            continue;
        }
        let mut ok = true;
        for p in v.iter() {
            let dx = p.x - x;
            let dz = p.z - z;
            if dx * dx + dz * dz < min_dist * min_dist {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let yaw = if random_yaw {
            yq(rng.range(0.0, 360.0) as f32)
        } else {
            0
        };
        v.push(Placement { kind, x, z, yaw_q: yaw });
        placed += 1;
    }
}

fn placements(chunk: u64) -> Vec<Placement> {
    let mut v: Vec<Placement> = Vec::new();
    let add = |v: &mut Vec<Placement>, kind: u8, x: f32, z: f32, yaw_deg: f32| {
        v.push(Placement {
            kind,
            x,
            z,
            yaw_q: yq(yaw_deg),
        });
    };
    match chunk {
        C1 => {
            for &(x, z, yaw) in &[
                (13.0f32, 15.0f32, 0.0f32),
                (29.0, 14.0, 0.0),
                (46.0, 17.0, 0.0),
                (12.0, 47.0, 180.0),
                (30.0, 49.0, 180.0),
                (47.0, 46.0, 180.0),
            ] {
                add(&mut v, K_HOUSE, x, z, yaw);
            }
            add(&mut v, K_TOWER, 52.0, 33.0, 0.0);
            add(&mut v, K_WELL, 27.0, 37.0, 0.0);
            add(&mut v, K_STALL, 36.0, 39.0, 180.0);
            add(&mut v, K_STALL, 19.0, 39.0, 180.0);
            add(&mut v, K_STALL, 43.0, 38.0, 160.0);
            for (i, x) in [7.0f32, 15.0, 23.0, 31.0, 39.0, 47.0, 55.0]
                .iter()
                .enumerate()
            {
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                add(&mut v, K_LANTERN, *x, path_z(*x) + side * 2.9, 0.0);
            }
            for i in 0..10 {
                add(&mut v, K_FENCE, 6.0 + i as f32 * 3.4, 55.0, 0.0);
            }
            scatter(
                &mut v,
                K_TREE_BROAD,
                16,
                0x11AA,
                (5.0, 56.0),
                (8.0, 54.0),
                5.6,
                3.6,
                0.0,
                8.5,
            );
            scatter(
                &mut v,
                K_TREE_PINE,
                5,
                0x22BB,
                (5.0, 56.0),
                (5.0, 24.0),
                4.8,
                4.0,
                0.0,
                13.0,
            );
            scatter(
                &mut v,
                K_ROCK,
                6,
                0x33CC,
                (5.0, 56.0),
                (8.0, 54.0),
                3.2,
                3.0,
                0.0,
                12.0,
            );
            scatter(
                &mut v,
                K_BUSH,
                16,
                0x44DD,
                (5.0, 56.0),
                (8.0, 54.0),
                2.2,
                2.4,
                0.0,
                7.0,
            );
            scatter(
                &mut v,
                K_GRASS,
                90,
                0x55EE,
                (4.0, 57.0),
                (6.0, 56.0),
                0.9,
                1.9,
                0.0,
                6.5,
            );
        }
        C2 => {
            for &(x, z, yaw) in &[
                (67.0f32, 15.0f32, 0.0f32),
                (83.0, 14.0, 0.0),
                (67.0, 48.0, 180.0),
                (84.0, 47.0, 180.0),
            ] {
                add(&mut v, K_HOUSE, x, z, yaw);
            }
            add(&mut v, K_TOWER, 116.0, 22.0, 0.0);
            add(&mut v, K_STALL, 72.0, 35.0, 180.0);
            add(&mut v, K_STALL, 79.0, 36.0, 180.0);
            add(&mut v, K_DOCK, 103.0, 30.6, 0.0);
            for &(x, z) in &[
                (90.5f32, 29.0f32),
                (97.5, 29.6),
                (110.0, 29.0),
                (116.5, 34.0),
                (116.0, 42.0),
                (110.0, 48.3),
                (96.5, 48.2),
                (90.0, 41.5),
                (87.5, 32.5),
            ] {
                add(&mut v, K_CRYSTAL, x, z, 0.0);
            }
            for (i, x) in [64.0f32, 72.0, 80.0, 88.0, 96.0, 104.0, 112.0, 118.0]
                .iter()
                .enumerate()
            {
                let side = if i % 2 == 0 { -1.0 } else { 1.0 };
                add(&mut v, K_LANTERN, *x, path_z(*x) + side * 2.9, 0.0);
            }
            for i in 0..6 {
                add(&mut v, K_FENCE, 65.0 + i as f32 * 3.4, 55.0, 0.0);
            }
            scatter(
                &mut v,
                K_TREE_BROAD,
                18,
                0x66AA,
                (62.0, 92.0),
                (8.0, 54.0),
                5.0,
                3.4,
                0.0,
                9.0,
            );
            scatter(
                &mut v,
                K_TREE_BROAD,
                5,
                0x66AB,
                (113.0, 118.0),
                (18.0, 56.0),
                4.2,
                3.4,
                1.30,
                10.0,
            );
            scatter(
                &mut v,
                K_TREE_PINE,
                10,
                0x77BB,
                (62.0, 92.0),
                (5.0, 30.0),
                4.6,
                4.0,
                0.0,
                13.0,
            );
            scatter(
                &mut v,
                K_ROCK,
                8,
                0x88CC,
                (62.0, 118.0),
                (6.0, 55.0),
                2.8,
                3.0,
                1.12,
                16.0,
            );
            scatter(
                &mut v,
                K_BUSH,
                14,
                0x99DD,
                (62.0, 118.0),
                (6.0, 55.0),
                2.4,
                2.4,
                0.98,
                8.0,
            );
            scatter(
                &mut v,
                K_GRASS,
                70,
                0xAAEE,
                (62.0, 118.5),
                (6.0, 56.0),
                0.9,
                1.9,
                1.01,
                7.5,
            );
        }
        C3 => {
            add(&mut v, K_SPIRE, 150.0, 22.0, 0.0);
            add(&mut v, K_TOWER, 128.0, 20.0, 0.0);
            for &(x, z) in &[
                (140.0f32, 19.0f32),
                (145.0, 17.0),
                (158.0, 18.0),
                (163.0, 24.0),
                (138.0, 35.0),
                (160.0, 39.0),
                (146.0, 43.0),
                (154.0, 45.0),
                (133.0, 30.0),
                (169.0, 24.0),
            ] {
                add(&mut v, K_RUIN_COLUMN, x, z, 0.0);
            }
            for &(x, z, yaw) in &[
                (136.0f32, 21.0f32, 10.0f32),
                (143.0, 30.0, 5.0),
                (160.0, 27.0, 15.0),
                (165.0, 37.0, 90.0),
                (147.0, 35.0, 0.0),
                (131.0, 40.0, 40.0),
                (163.0, 45.0, 0.0),
                (139.0, 42.0, 0.0),
                (156.0, 17.0, 0.0),
            ] {
                add(&mut v, K_RUIN_WALL, x, z, yaw);
            }
            for &(x, z) in &[
                (156.0f32, 17.0f32),
                (161.0, 22.0),
                (145.0, 17.0),
                (135.0, 31.0),
                (168.0, 29.0),
                (152.0, 37.0),
                (169.0, 37.0),
                (131.0, 44.0),
                (159.0, 48.0),
                (143.0, 46.0),
                (127.0, 33.0),
                (170.0, 46.0),
            ] {
                add(&mut v, K_CRYSTAL, x, z, 0.0);
            }
            for (i, x) in [126.0f32, 136.0, 146.0, 156.0, 166.0, 174.0]
                .iter()
                .enumerate()
            {
                let side = if i % 2 == 0 { -1.0 } else { 1.0 };
                add(&mut v, K_LANTERN, *x, path_z(*x) + side * 2.9, 0.0);
            }
            scatter(
                &mut v,
                K_TREE_PINE,
                14,
                0xBBAA,
                (123.0, 176.0),
                (6.0, 54.0),
                5.0,
                3.6,
                0.0,
                15.0,
            );
            scatter(
                &mut v,
                K_ROCK,
                14,
                0xBCCC,
                (123.0, 176.0),
                (5.0, 55.0),
                2.8,
                3.2,
                0.0,
                30.0,
            );
            scatter(
                &mut v,
                K_BUSH,
                8,
                0xBDDD,
                (123.0, 176.0),
                (8.0, 54.0),
                2.4,
                2.6,
                0.0,
                10.0,
            );
            scatter(
                &mut v,
                K_GRASS,
                45,
                0xBEEE,
                (123.0, 176.0),
                (8.0, 56.0),
                0.9,
                1.9,
                0.0,
                11.0,
            );
        }
        _ => {}
    }
    v
}

fn casters(chunk: u64) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    for p in placements(chunk) {
        let (r, h) = match p.kind {
            K_HOUSE => (5.2, 6.0),
            K_TOWER => (3.0, 10.5),
            K_SPIRE => (2.6, 14.0),
            K_RUIN_WALL => (2.8, 2.5),
            K_RUIN_COLUMN => (1.2, 4.0),
            K_WELL => (1.8, 2.5),
            K_STALL => (2.4, 2.6),
            K_TREE_BROAD => (2.8, 7.0),
            K_TREE_PINE => (2.3, 8.0),
            K_ROCK => (1.7, 1.5),
            _ => (0.0, 0.0),
        };
        if r > 0.0 {
            out.push([p.x, p.z, r, h]);
        }
    }
    out
}

// ===== メッシュビルダー =====

struct Mb {
    v: Vec<MeshVertex>,
}

impl Mb {
    fn new() -> Self {
        Self { v: Vec::new() }
    }

    #[inline]
    fn push(&mut self, p: [f32; 3], n: [f32; 3], c: [f32; 4]) {
        self.v.push(MeshVertex {
            position: p,
            normal: n,
            color: c,
        });
    }

    fn tri_hint(&mut self, a: [f32; 3], b: [f32; 3], c: [f32; 3], hint: [f32; 3], col: [f32; 4]) {
        let mut n = norm(cross(sub(b, a), sub(c, a)));
        if dot(n, hint) < 0.0 {
            n = scale3(n, -1.0);
        }
        for p in [a, b, c] {
            self.push(p, n, col);
        }
    }

    fn quad_hint(
        &mut self,
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        d: [f32; 3],
        hint: [f32; 3],
        col: [f32; 4],
    ) {
        let mut n = norm(cross(sub(b, a), sub(c, a)));
        if dot(n, hint) < 0.0 {
            n = scale3(n, -1.0);
        }
        for p in [a, b, c, a, c, d] {
            self.push(p, n, col);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn quad_smooth(
        &mut self,
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        d: [f32; 3],
        na: [f32; 3],
        nb: [f32; 3],
        nc: [f32; 3],
        nd: [f32; 3],
        ca: [f32; 4],
        cb: [f32; 4],
        cc: [f32; 4],
        cd: [f32; 4],
    ) {
        self.push(a, na, ca);
        self.push(b, nb, cb);
        self.push(c, nc, cc);
        self.push(a, na, ca);
        self.push(c, nc, cc);
        self.push(d, nd, cd);
    }

    fn box_(&mut self, c: [f32; 3], size: [f32; 3], col: [f32; 4]) {
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let (cx, cy, cz) = (c[0], c[1], c[2]);
        let (x0, x1) = (cx - hx, cx + hx);
        let (y0, y1) = (cy - hy, cy + hy);
        let (z0, z1) = (cz - hz, cz + hz);
        self.quad_hint([x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [0.0, 0.0, -1.0], col);
        self.quad_hint([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0.0, 0.0, 1.0], col);
        self.quad_hint([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1.0, 0.0, 0.0], col);
        self.quad_hint([x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0], [1.0, 0.0, 0.0], col);
        self.quad_hint([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [0.0, 1.0, 0.0], col);
        self.quad_hint([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0.0, -1.0, 0.0], col);
    }

    #[allow(clippy::too_many_arguments)]
    fn box_y(&mut self, cx: f32, y0: f32, cz: f32, sx: f32, sy: f32, sz: f32, col: [f32; 4]) {
        self.box_([cx, y0 + sy * 0.5, cz], [sx, sy, sz], col);
    }

    /// 向きを持った角柱（梁）。幅 width（右方向）・高さ height（上方向）。
    fn beam(&mut self, p0: [f32; 3], p1: [f32; 3], width: f32, height: f32, col: [f32; 4]) {
        let d = sub(p1, p0);
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len < 1e-5 {
            return;
        }
        let dir = scale3(d, 1.0 / len);
        let up_ref = if dir[1].abs() > 0.95 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let right = norm(cross(dir, up_ref));
        let up = cross(right, dir);
        let hw = width * 0.5;
        let hh = height * 0.5;
        let corner = |p: [f32; 3], sr: f32, su: f32| {
            add(add(p, scale3(right, sr * hw)), scale3(up, su * hh))
        };
        let a = [
            corner(p0, -1.0, -1.0),
            corner(p0, 1.0, -1.0),
            corner(p0, 1.0, 1.0),
            corner(p0, -1.0, 1.0),
        ];
        let b = [
            corner(p1, -1.0, -1.0),
            corner(p1, 1.0, -1.0),
            corner(p1, 1.0, 1.0),
            corner(p1, -1.0, 1.0),
        ];
        let nd = scale3(dir, -1.0);
        self.quad_hint(a[0], a[1], a[2], a[3], nd, col);
        self.quad_hint(b[0], b[1], b[2], b[3], dir, col);
        let nu = scale3(up, -1.0);
        self.quad_hint(a[0], a[1], b[1], b[0], nu, col);
        self.quad_hint(a[3], a[2], b[2], b[3], up, col);
        let nr = scale3(right, -1.0);
        self.quad_hint(a[0], b[0], b[3], a[3], nr, col);
        self.quad_hint(a[1], b[1], b[2], a[2], right, col);
    }

    /// ノイズで歪めた楕円体（木の葉・岩・雲・頭）。滑らかな法線と頂点色。
    #[allow(clippy::too_many_arguments)]
    fn sphere(
        &mut self,
        c: [f32; 3],
        r: [f32; 3],
        segs: usize,
        rings: usize,
        base: [f32; 3],
        seed: u32,
        lumpy: f32,
        var: f32,
        alpha: f32,
        top_blend: Option<[f32; 3]>,
    ) {
        let vertex = |pi: usize, ri: usize| -> ([f32; 3], [f32; 3], [f32; 4]) {
            let pidx = pi % segs;
            let phi = pi as f32 / segs as f32 * TAU;
            let theta = ri as f32 / rings as f32 * std::f32::consts::PI;
            let st = theta.sin();
            let ct = theta.cos();
            let d = [st * phi.cos(), ct, st * phi.sin()];
            let h = hash3(seed, pidx as i32, ri as i32);
            let rad = 1.0 + lumpy * (h * 2.0 - 1.0);
            let p = [
                c[0] + d[0] * r[0] * rad,
                c[1] + d[1] * r[1] * rad,
                c[2] + d[2] * r[2] * rad,
            ];
            let n = norm([d[0] / r[0], d[1] / r[1], d[2] / r[2]]);
            let shade = 0.82 + 0.28 * (d[1] * 0.5 + 0.5);
            let tone = 1.0 + var * (h * 2.0 - 1.0);
            let mut rgb = [
                base[0] * shade * tone,
                base[1] * shade * tone,
                base[2] * shade * tone,
            ];
            if let Some(tc) = top_blend {
                let w = sstep(0.15, 0.85, d[1]) * (0.30 + 0.55 * h);
                rgb = lerp3(rgb, tc, w);
            }
            (p, n, [rgb[0], rgb[1], rgb[2], alpha])
        };
        for ri in 0..rings {
            for pi in 0..segs {
                let (p00, n00, c00) = vertex(pi, ri);
                let (p10, n10, c10) = vertex(pi + 1, ri);
                let (p01, n01, c01) = vertex(pi, ri + 1);
                let (p11, n11, c11) = vertex(pi + 1, ri + 1);
                self.quad_smooth(
                    p00, p10, p11, p01, n00, n10, n11, n01, c00, c10, c11, c01,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cylinder(
        &mut self,
        cx: f32,
        cz: f32,
        y0: f32,
        y1: f32,
        r0: f32,
        r1: f32,
        segs: usize,
        base: [f32; 3],
        seed: u32,
        var: f32,
        alpha: f32,
        cap: bool,
    ) {
        let levels = 3usize;
        let vcol = |i: usize, lv: usize| -> [f32; 4] {
            let h = hash3(seed, (i % segs) as i32, lv as i32);
            let tone = 1.0 + var * (h * 2.0 - 1.0);
            [base[0] * tone, base[1] * tone, base[2] * tone, alpha]
        };
        for lv in 0..levels {
            let ta = lv as f32 / levels as f32;
            let tb = (lv + 1) as f32 / levels as f32;
            let ya = y0 + (y1 - y0) * ta;
            let yb = y0 + (y1 - y0) * tb;
            let ra = r0 + (r1 - r0) * ta;
            let rb = r0 + (r1 - r0) * tb;
            for i in 0..segs {
                let a0 = i as f32 / segs as f32 * TAU;
                let a1 = (i + 1) as f32 / segs as f32 * TAU;
                let n0 = [a0.cos(), 0.0, a0.sin()];
                let n1 = [a1.cos(), 0.0, a1.sin()];
                let p00 = [cx + ra * a0.cos(), ya, cz + ra * a0.sin()];
                let p10 = [cx + ra * a1.cos(), ya, cz + ra * a1.sin()];
                let p01 = [cx + rb * a0.cos(), yb, cz + rb * a0.sin()];
                let p11 = [cx + rb * a1.cos(), yb, cz + rb * a1.sin()];
                self.quad_smooth(
                    p00,
                    p10,
                    p11,
                    p01,
                    n0,
                    n1,
                    n1,
                    n0,
                    vcol(i, lv),
                    vcol(i + 1, lv),
                    vcol(i + 1, lv + 1),
                    vcol(i, lv + 1),
                );
            }
        }
        if cap {
            let ctop = [base[0] * 1.04, base[1] * 1.04, base[2] * 1.04, alpha];
            for i in 0..segs {
                let a0 = i as f32 / segs as f32 * TAU;
                let a1 = (i + 1) as f32 / segs as f32 * TAU;
                let p0 = [cx + r1 * a0.cos(), y1, cz + r1 * a0.sin()];
                let p1 = [cx + r1 * a1.cos(), y1, cz + r1 * a1.sin()];
                let a = [cx, y1, cz];
                self.push(a, [0.0, 1.0, 0.0], ctop);
                self.push(p0, [0.0, 1.0, 0.0], ctop);
                self.push(p1, [0.0, 1.0, 0.0], ctop);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cone(
        &mut self,
        cx: f32,
        cz: f32,
        y0: f32,
        r: f32,
        h: f32,
        segs: usize,
        base: [f32; 3],
        seed: u32,
        var: f32,
        alpha: f32,
    ) {
        let levels = 3usize;
        let apex = [cx, y0 + h, cz];
        let vcol = |i: usize, lv: usize| -> [f32; 4] {
            let hsh = hash3(seed, (i % segs) as i32, lv as i32);
            let shade = 0.86 + 0.16 * (lv as f32 / levels as f32);
            let tone = 1.0 + var * (hsh * 2.0 - 1.0);
            [
                base[0] * shade * tone,
                base[1] * shade * tone,
                base[2] * shade * tone,
                alpha,
            ]
        };
        let slope_n = |a: f32| -> [f32; 3] { norm([a.cos() * h, r, a.sin() * h]) };
        for lv in 0..levels {
            let ta = lv as f32 / levels as f32;
            let tb = (lv + 1) as f32 / levels as f32;
            let ya = y0 + h * ta;
            let yb = y0 + h * tb;
            let ra = r * (1.0 - ta);
            let rb = r * (1.0 - tb);
            for i in 0..segs {
                let a0 = i as f32 / segs as f32 * TAU;
                let a1 = (i + 1) as f32 / segs as f32 * TAU;
                let n0 = slope_n(a0);
                let n1 = slope_n(a1);
                let p00 = [cx + ra * a0.cos(), ya, cz + ra * a0.sin()];
                let p10 = [cx + ra * a1.cos(), ya, cz + ra * a1.sin()];
                let c00 = vcol(i, lv);
                let c10 = vcol(i + 1, lv);
                if rb < 0.03 {
                    let ca = vcol(i, levels);
                    let cb = vcol(i + 1, levels);
                    let ctop = [
                        (ca[0] + cb[0]) * 0.5,
                        (ca[1] + cb[1]) * 0.5,
                        (ca[2] + cb[2]) * 0.5,
                        ca[3],
                    ];
                    self.push(p00, n0, c00);
                    self.push(p10, n1, c10);
                    self.push(apex, n0, ctop);
                } else {
                    let p01 = [cx + rb * a0.cos(), yb, cz + rb * a0.sin()];
                    let p11 = [cx + rb * a1.cos(), yb, cz + rb * a1.sin()];
                    self.quad_smooth(
                        p00,
                        p10,
                        p11,
                        p01,
                        n0,
                        n1,
                        n1,
                        n0,
                        c00,
                        c10,
                        vcol(i + 1, lv + 1),
                        vcol(i, lv + 1),
                    );
                }
            }
        }
    }
}

impl std::ops::Deref for Mb {
    type Target = Vec<MeshVertex>;
    fn deref(&self) -> &Self::Target {
        &self.v
    }
}

fn finish(mb: Mb) -> Mesh {
    Mesh::from_vertices(mb.v)
}

// ===== 地形・水・空・雲 =====

fn terrain_color(x: f32, z: f32, h: f32, n: [f32; 3], casters: &[[f32; 4]]) -> [f32; 4] {
    let n1 = fbm(x * 0.11, z * 0.11, 3);
    let n2 = vnoise(x * 0.45, z * 0.45, 9);
    let mut rgb = lerp3([0.16, 0.29, 0.11], [0.29, 0.43, 0.16], n1 * 0.7 + n2 * 0.3);
    let dry = sstep(0.60, 0.82, vnoise(x * 0.07 + 11.0, z * 0.07 + 5.0, 17));
    rgb = lerp3(rgb, [0.40, 0.42, 0.22], dry * 0.40);
    // 細かい草原のまだら
    let fine = vnoise(x * 0.85 + 3.0, z * 0.85 - 7.0, 41);
    rgb = lerp3(rgb, [0.20, 0.35, 0.13], (fine - 0.5).max(0.0) * 0.30);
    // 道と村の広場
    let dist = (z - path_z(x)).abs();
    let halfw = 2.1 + 0.35 * (x * 0.21).sin();
    let mut pm = 1.0 - sstep(halfw - 0.7, halfw + 0.9, dist);
    let dplaza = (((x - 33.0) / 9.0).powi(2) + ((z - 37.5) / 4.5).powi(2)).sqrt();
    pm = pm.max(1.0 - sstep(0.85, 1.15, dplaza));
    let dirt = lerp3([0.40, 0.33, 0.24], [0.53, 0.44, 0.31], n2);
    rgb = lerp3(rgb, dirt, pm * 0.92);
    // 湖の浜と湖底
    let ld = lake_dist(x, z);
    if ld < 1.4 {
        let sand = 1.0 - sstep(1.02, 1.34, ld);
        rgb = lerp3(
            rgb,
            lerp3([0.62, 0.55, 0.39], [0.52, 0.48, 0.36], n2),
            sand * 0.9,
        );
        if h < -0.22 {
            let bed = sstep(-0.22, -0.85, h);
            rgb = lerp3(rgb, [0.16, 0.25, 0.23], bed * 0.85);
        }
    }
    // 斜面の岩
    let rock = sstep(0.72, 0.52, n[1]);
    if rock > 0.0 {
        let rcol = lerp3([0.37, 0.35, 0.32], [0.48, 0.45, 0.40], n2);
        rgb = lerp3(rgb, rcol, rock * 0.9);
    }
    // 高い所の雪
    let snow_line = 18.5 + 2.5 * vnoise(x * 0.09, z * 0.09, 23);
    let snow = sstep(snow_line, snow_line + 5.0, h) * sstep(0.35, 0.55, n[1] + 0.25);
    if snow > 0.0 {
        rgb = lerp3(rgb, [0.82, 0.86, 0.90], snow.min(1.0));
    }
    // 建物・木の接地影と AO
    let mut shade = 1.0f32;
    for c in casters {
        let (cx, cz, r, ht) = (c[0], c[1], c[2], c[3]);
        let dx = x - cx;
        let dz = z - cz;
        let d2 = dx * dx + dz * dz;
        let ao_r = r * 0.95;
        if d2 < ao_r * ao_r {
            let t = 1.0 - d2.sqrt() / ao_r;
            shade = shade.min(1.0 - 0.30 * t * t);
        }
        let sx = cx - 0.42 / 0.86 * ht * 0.55;
        let sz = cz - 0.48 / 0.86 * ht * 0.55;
        let dx2 = x - sx;
        let dz2 = z - sz;
        let sr = r * 0.85 + ht * 0.10;
        let dd = dx2 * dx2 + dz2 * dz2;
        if dd < sr * sr {
            let t = 1.0 - dd.sqrt() / sr;
            shade = shade.min(1.0 - 0.24 * t);
        }
    }
    [rgb[0] * shade, rgb[1] * shade, rgb[2] * shade, 1.0]
}

fn build_terrain_mesh(casters: &[[f32; 4]]) -> Mesh {
    let mut mb = Mb::new();
    let x0 = -120.0f32;
    let z0 = -160.0f32;
    let step = 3.0f32;
    let nx = 420usize / 3; // -120..300
    let nz = 360usize / 3; // -160..200
    let mut pos = vec![[0.0f32; 3]; (nx + 1) * (nz + 1)];
    let mut nrm = vec![[0.0f32; 3]; (nx + 1) * (nz + 1)];
    let mut col = vec![[0.0f32; 4]; (nx + 1) * (nz + 1)];
    for iz in 0..=nz {
        for ix in 0..=nx {
            let x = x0 + ix as f32 * step;
            let z = z0 + iz as f32 * step;
            let h = world_h(x, z);
            let n = terrain_normal(x, z);
            let c = terrain_color(x, z, h, n, casters);
            let i = iz * (nx + 1) + ix;
            pos[i] = [x, h, z];
            nrm[i] = n;
            col[i] = c;
        }
    }
    for iz in 0..nz {
        for ix in 0..nx {
            let i00 = iz * (nx + 1) + ix;
            let i10 = i00 + 1;
            let i01 = i00 + (nx + 1);
            let i11 = i01 + 1;
            mb.quad_smooth(
                pos[i00], pos[i01], pos[i11], pos[i10], nrm[i00], nrm[i01], nrm[i11], nrm[i10],
                col[i00], col[i01], col[i11], col[i10],
            );
        }
    }
    Mesh::from_vertices(mb.v)
}

fn build_water_mesh() -> Mesh {
    let mut mb = Mb::new();
    let wave = |x: f32, z: f32| -> f32 {
        0.05 * (x * 0.9 + 1.2).sin() + 0.04 * (z * 1.3 + 0.4).sin()
    };
    let wnormal = |x: f32, z: f32| -> [f32; 3] {
        let e = 0.4;
        let dx = wave(x + e, z) - wave(x - e, z);
        let dz = wave(x, z + e) - wave(x, z - e);
        norm([-dx / (2.0 * e), 1.0, -dz / (2.0 * e)])
    };
    let step = 1.25f32;
    let nx = ((LAKE_RX * 2.0) / step).ceil() as usize;
    let nz = ((LAKE_RZ * 2.0) / step).ceil() as usize;
    let point = |ix: usize, iz: usize| -> ([f32; 3], [f32; 3], [f32; 4]) {
        let x = LAKE_CX - LAKE_RX + ix as f32 * step;
        let z = LAKE_CZ - LAKE_RZ + iz as f32 * step;
        let ld = lake_dist(x, z);
        let y = WATER_Y + wave(x, z);
        let deep = lerp3([0.07, 0.22, 0.30], [0.03, 0.12, 0.21], sstep(0.15, 0.85, 1.0 - ld));
        let edge = lerp3(deep, [0.18, 0.36, 0.36], sstep(0.62, 1.0, ld) * 0.72);
        ([x, y, z], wnormal(x, z), [edge[0], edge[1], edge[2], 1.0])
    };
    for iz in 0..nz {
        for ix in 0..nx {
            let (p00, n00, c00) = point(ix, iz);
            let (p10, n10, c10) = point(ix + 1, iz);
            let (p01, n01, c01) = point(ix, iz + 1);
            let (p11, n11, c11) = point(ix + 1, iz + 1);
            let inside = |p: [f32; 3]| lake_dist(p[0], p[2]) <= 1.0;
            if inside(p00) || inside(p10) || inside(p01) || inside(p11) {
                let all = inside(p00) && inside(p10) && inside(p01) && inside(p11);
                if all {
                    mb.quad_smooth(
                        p00, p01, p11, p10, n00, n01, n11, n10, c00, c01, c11, c10,
                    );
                } else {
                    // 端のセルは中心でクリップした三角形だけ足す
                    let c = [
                        (p00[0] + p10[0] + p01[0] + p11[0]) * 0.25,
                        WATER_Y,
                        (p00[2] + p10[2] + p01[2] + p11[2]) * 0.25,
                    ];
                    for (a, na, ca, b, nb, cb) in [
                        (p00, n00, c00, p10, n10, c10),
                        (p10, n10, c10, p11, n11, c11),
                        (p11, n11, c11, p01, n01, c01),
                        (p01, n01, c01, p00, n00, c00),
                    ] {
                        if lake_dist(a[0], a[2]) <= 1.0 && lake_dist(b[0], b[2]) <= 1.0 {
                            let edge_col = [0.19, 0.37, 0.36, 1.0];
                            mb.push(a, na, ca);
                            mb.push(b, nb, cb);
                            mb.push(c, [0.0, 1.0, 0.0], edge_col);
                        }
                    }
                }
            }
        }
    }
    Mesh::from_vertices(mb.v)
}

fn build_sky_mesh() -> Mesh {
    let mut mb = Mb::new();
    let center = [90.0f32, 0.0, 30.0];
    let rad = 900.0f32;
    let segs = 40usize;
    let rings = 18usize;
    let horizon = [0.80f32, 0.86f32, 0.90f32];
    let mid = [0.44, 0.63, 0.87];
    let zenith = [0.14, 0.32, 0.66];
    let below = [0.68, 0.76, 0.82];
    let sky_col = |d: [f32; 3]| -> [f32; 4] {
        let rgb = if d[1] <= 0.0 {
            lerp3(horizon, below, (-d[1]).min(1.0) * 0.8)
        } else if d[1] < 0.42 {
            lerp3(horizon, mid, sstep(0.0, 0.42, d[1]))
        } else {
            lerp3(mid, zenith, sstep(0.42, 1.0, d[1]))
        };
        [rgb[0], rgb[1], rgb[2], 0.0]
    };
    let vertex = |pi: usize, ri: usize| -> ([f32; 3], [f32; 3], [f32; 4]) {
        let phi = pi as f32 / segs as f32 * TAU;
        let theta = ri as f32 / rings as f32 * std::f32::consts::PI;
        let d = [theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin()];
        let p = [
            center[0] + d[0] * rad,
            center[1] + d[1] * rad,
            center[2] + d[2] * rad,
        ];
        (p, d, sky_col(d))
    };
    for ri in 0..rings {
        for pi in 0..segs {
            let (p00, n00, c00) = vertex(pi, ri);
            let (p10, n10, c10) = vertex(pi + 1, ri);
            let (p01, n01, c01) = vertex(pi, ri + 1);
            let (p11, n11, c11) = vertex(pi + 1, ri + 1);
            mb.quad_smooth(
                p00, p10, p11, p01, n00, n10, n11, n01, c00, c10, c11, c01,
            );
        }
    }
    Mesh::from_vertices(mb.v)
}

fn build_sun_mesh() -> Mesh {
    let mut mb = Mb::new();
    let l = norm([0.42, 0.86, 0.48]);
    let center = [
        90.0 + l[0] * 850.0,
        l[1] * 850.0,
        30.0 + l[2] * 850.0,
    ];
    mb.sphere(
        center,
        [26.0, 26.0, 26.0],
        12,
        8,
        [1.0, 0.94, 0.78],
        77,
        0.0,
        0.02,
        0.0,
        None,
    );
    Mesh::from_vertices(mb.v)
}

fn cloud_mesh() -> Mesh {
    let mut mb = Mb::new();
    mb.sphere(
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        12,
        8,
        [0.97, 0.97, 1.0],
        31,
        0.10,
        0.05,
        1.0,
        None,
    );
    Mesh::from_vertices(mb.v)
}

// ===== モデル生成 =====

fn add_window(mb: &mut Mb, cx: f32, cy: f32, cz: f32, x_axis: bool, ww: f32, wh: f32) {
    let frame = lit(0.23, 0.16, 0.11);
    let pane = emit(0.98, 0.80, 0.45);
    let (fs, ps, bs) = if x_axis {
        (
            [0.10, wh + 0.26, ww + 0.26],
            [0.12, wh, ww],
            ([0.15, wh, 0.09], [0.15, 0.09, ww]),
        )
    } else {
        (
            [ww + 0.26, wh + 0.26, 0.10],
            [ww, wh, 0.12],
            ([0.09, wh, 0.15], [ww, 0.09, 0.15]),
        )
    };
    mb.box_([cx, cy, cz], fs, frame);
    mb.box_([cx, cy, cz], ps, pane);
    mb.box_([cx, cy, cz], bs.0, frame);
    mb.box_([cx, cy, cz], bs.1, frame);
}

fn mesh_house(roof: [f32; 3], wall: [f32; 3], timber: [f32; 3], seed: u32) -> Mesh {
    let mut m = Mb::new();
    let w = 8.0f32;
    let d = 6.0f32;
    let base_h = 0.85f32;
    let wall_h = 3.9f32;
    let top = base_h + wall_h;
    let roof_h = 2.9f32;
    let stone = [0.46, 0.45, 0.43];
    let stone_dark = [0.34, 0.33, 0.32];
    m.box_y(0.0, 0.0, 0.0, w + 0.4, base_h * 0.55, d + 0.4, lit(stone_dark[0], stone_dark[1], stone_dark[2]));
    m.box_y(0.0, base_h * 0.55, 0.0, w + 0.22, base_h * 0.45, d + 0.22, lit(stone[0], stone[1], stone[2]));
    m.box_y(0.0, base_h, 0.0, w, wall_h, d, lit(wall[0], wall[1], wall[2]));
    let t = 0.22f32;
    let tcol = lit(timber[0], timber[1], timber[2]);
    let tdcol = lit(timber[0] * 0.75, timber[1] * 0.75, timber[2] * 0.75);
    // 角柱と横梁
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            m.beam(
                [sx * w * 0.5 * 0.98, base_h, sz * d * 0.5 * 0.98],
                [sx * w * 0.5 * 0.98, top, sz * d * 0.5 * 0.98],
                t,
                t,
                tcol,
            );
        }
    }
    for y in [base_h + 0.06, top - 0.09] {
        m.beam([-w * 0.5, y, d * 0.5 + 0.02], [w * 0.5, y, d * 0.5 + 0.02], t, t * 0.85, tcol);
        m.beam([-w * 0.5, y, -d * 0.5 - 0.02], [w * 0.5, y, -d * 0.5 - 0.02], t, t * 0.85, tcol);
        m.beam([w * 0.5 + 0.02, y, -d * 0.5], [w * 0.5 + 0.02, y, d * 0.5], t * 0.85, t, tcol);
        m.beam([-w * 0.5 - 0.02, y, -d * 0.5], [-w * 0.5 - 0.02, y, d * 0.5], t * 0.85, t, tcol);
    }
    // 側面の斜め筋交い
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            m.beam(
                [sx * (w * 0.5 + 0.03), base_h + 0.25, sz * d * 0.5 * 0.62],
                [sx * (w * 0.5 + 0.03), top - 0.25, sz * d * 0.5 * 0.18],
                0.15,
                0.15,
                tdcol,
            );
        }
    }
    // 切妻屋根（棟は x 方向、三角の妻は ±x）
    let ex = w * 0.5 + 0.55;
    let ez = d * 0.5 + 0.52;
    let ey = top - 0.15;
    let ry = top + roof_h;
    let rcol = lit(roof[0], roof[1], roof[2]);
    let rdcol = lit(roof[0] * 0.68, roof[1] * 0.68, roof[2] * 0.68);
    m.quad_hint(
        [-ex, ey, ez],
        [ex, ey, ez],
        [ex, ry, 0.0],
        [-ex, ry, 0.0],
        [0.0, 0.7, 0.7],
        rcol,
    );
    m.quad_hint(
        [-ex, ey, -ez],
        [ex, ey, -ez],
        [ex, ry, 0.0],
        [-ex, ry, 0.0],
        [0.0, 0.7, -0.7],
        rcol,
    );
    m.beam([-ex, ey - 0.07, ez], [ex, ey - 0.07, ez], 0.14, 0.20, rdcol);
    m.beam([-ex, ey - 0.07, -ez], [ex, ey - 0.07, -ez], 0.14, 0.20, rdcol);
    m.beam([-ex - 0.08, ry + 0.04, 0.0], [ex + 0.08, ry + 0.04, 0.0], 0.34, 0.22, rdcol);
    // 妻壁（三角形）と梁
    let gw = w * 0.5;
    let gz = d * 0.5;
    let gwall = lit(wall[0] * 0.86, wall[1] * 0.86, wall[2] * 0.86);
    m.tri_hint([gw, top, -gz], [gw, top, gz], [gw, ry, 0.0], [1.0, 0.0, 0.0], gwall);
    m.tri_hint([-gw, top, -gz], [-gw, top, gz], [-gw, ry, 0.0], [-1.0, 0.0, 0.0], gwall);
    for sx in [-1.0f32, 1.0] {
        let x = sx * (gw + 0.03);
        m.beam([x, top, 0.0], [x, ry - 0.18, 0.0], 0.16, 0.18, tcol);
        m.beam([x, top + roof_h * 0.30, -gz * 0.62], [x, top + roof_h * 0.30, gz * 0.62], 0.14, 0.14, tcol);
        m.beam([x, top + 0.15, -gz * 0.70], [x, top + roof_h * 0.72, 0.0], 0.13, 0.13, tdcol);
        m.beam([x, top + 0.15, gz * 0.70], [x, top + roof_h * 0.72, 0.0], 0.13, 0.13, tdcol);
    }
    // 扉（+z 側）
    let dx = -w * 0.20;
    let door_w = 1.35f32;
    let door_h = 2.35f32;
    let dcol = lit(timber[0] * 0.55, timber[1] * 0.55, timber[2] * 0.55);
    m.box_([dx, base_h + door_h * 0.5, d * 0.5 + 0.06], [door_w + 0.30, door_h + 0.22, 0.12], dcol);
    m.box_([dx, base_h + door_h * 0.5, d * 0.5 + 0.10], [door_w, door_h, 0.12], lit(0.30, 0.19, 0.11));
    m.box_([dx + 0.32, base_h + door_h * 0.5, d * 0.5 + 0.17], [0.10, 0.10, 0.06], lit(0.78, 0.66, 0.32));
    m.box_y(dx, 0.0, d * 0.5 + 0.45, door_w + 0.65, 0.22, 0.62, lit(stone[0], stone[1], stone[2]));
    // 窓（暖かい灯り）
    add_window(&mut m, -3.05, base_h + 1.95, d * 0.5 + 0.05, false, 0.80, 1.0);
    add_window(&mut m, 1.05, base_h + 1.95, d * 0.5 + 0.05, false, 0.85, 1.05);
    add_window(&mut m, 2.75, base_h + 1.95, d * 0.5 + 0.05, false, 0.85, 1.05);
    add_window(&mut m, w * 0.5 + 0.05, base_h + 1.95, -d * 0.22, true, 0.85, 1.0);
    add_window(&mut m, w * 0.5 + 0.05, base_h + 1.95, d * 0.22, true, 0.85, 1.0);
    add_window(&mut m, -w * 0.5 - 0.05, base_h + 1.95, 0.0, true, 0.85, 1.0);
    add_window(&mut m, 0.0, top + 0.95, -d * 0.5 - 0.05, false, 0.62, 0.72);
    m.box_([0.0, top + 0.95, gz + 0.02], [0.55, 0.62, 0.10], emit(0.98, 0.80, 0.45));
    // 煙突
    let chx = w * 0.27;
    let chz = -d * 0.18;
    m.box_y(chx, top + 0.1, chz, 0.85, roof_h + 1.15, 0.85, lit(stone[0] * 0.9, stone[1] * 0.9, stone[2] * 0.9));
    m.box_([chx, top + roof_h + 1.30, chz], [1.05, 0.18, 1.05], lit(stone_dark[0] * 1.1, stone_dark[1] * 1.1, stone_dark[2] * 1.1));
    let _ = seed;
    finish(m)
}

fn mesh_tower(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let stone = [0.50, 0.49, 0.46];
    let stone_d = [0.38, 0.37, 0.35];
    let stone_l = [0.60, 0.59, 0.55];
    m.cylinder(0.0, 0.0, 0.0, 1.2, 2.65, 2.5, 12, stone_d, seed, 0.08, 1.0, true);
    m.cylinder(0.0, 0.0, 1.2, 10.2, 2.45, 2.12, 12, stone, seed + 1, 0.05, 1.0, false);
    // 石積みの帯
    m.cylinder(0.0, 0.0, 3.6, 4.0, 2.36, 2.34, 12, stone_l, seed + 2, 0.05, 1.0, false);
    m.cylinder(0.0, 0.0, 6.6, 7.0, 2.26, 2.24, 12, stone_l, seed + 3, 0.05, 1.0, false);
    // 張り出し（コーベル）と胸壁
    m.cylinder(0.0, 0.0, 10.1, 10.65, 2.10, 2.70, 12, stone_l, seed + 4, 0.05, 1.0, true);
    for i in 0..12 {
        let a = i as f32 / 12.0 * TAU;
        let x = a.cos() * 2.36;
        let z = a.sin() * 2.36;
        m.box_y(x, 10.65, z, 0.62, 0.75, 0.62, lit(stone[0] * 0.95, stone[1] * 0.95, stone[2] * 0.95));
    }
    // 扉
    m.box_([0.0, 1.85, 2.48], [1.35, 2.3, 0.22], lit(0.28, 0.18, 0.11));
    m.box_([0.0, 3.05, 2.56], [1.65, 0.25, 0.28], lit(0.24, 0.16, 0.10));
    // 窓（細いスリット）
    for (y, ang) in [(5.2f32, 0.0f32), (7.8, 0.5), (5.6, 2.6), (8.2, 3.6)] {
        let r = 2.32;
        let x = ang.sin() * r;
        let z = ang.cos() * r;
        let c = emit(0.98, 0.78, 0.42);
        if ang.cos().abs() > 0.5 {
            let zs = if ang.cos() > 0.0 { 1.0 } else { -1.0 };
            m.box_([x, y, zs * (r + 0.02)], [0.32, 0.75, 0.12], c);
        } else {
            let xs = if ang.sin() > 0.0 { 1.0 } else { -1.0 };
            m.box_([xs * (r + 0.02), y, z], [0.12, 0.75, 0.32], c);
        }
    }
    // 円錐屋根
    m.cone(0.0, 0.0, 10.75, 3.05, 4.4, 14, [0.20, 0.25, 0.33], seed + 5, 0.08, 1.0);
    m.beam([0.0, 15.05, 0.0], [0.0, 17.0, 0.0], 0.12, 0.12, lit(0.2, 0.17, 0.14));
    // 旗
    m.quad_hint(
        [0.06, 16.05, 0.0],
        [0.06, 16.80, 0.0],
        [1.35, 16.45, 0.0],
        [1.35, 16.45, 0.0],
        [0.0, 0.0, 1.0],
        lit(0.70, 0.16, 0.13),
    );
    finish(m)
}

fn mesh_spire(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let stone_d = [0.30, 0.32, 0.38];
    let stone = [0.40, 0.42, 0.47];
    let stone_l = [0.50, 0.52, 0.56];
    m.box_y(0.0, 0.0, 0.0, 5.0, 0.8, 5.0, lit(stone_d[0], stone_d[1], stone_d[2]));
    m.box_y(0.0, 0.8, 0.0, 3.8, 0.9, 3.8, lit(stone[0], stone[1], stone[2]));
    m.box_y(0.0, 1.7, 0.0, 2.9, 0.7, 2.9, lit(stone_l[0], stone_l[1], stone_l[2]));
    // 上にすぼまる角柱（4 面の台形）
    let hb = 1.55f32;
    let ht = 0.85f32;
    let y0 = 2.4f32;
    let y1 = 12.6f32;
    let col = lit(stone[0], stone[1], stone[2]);
    for (sx, sz) in [
        (1.0f32, 0.0f32),
        (-1.0f32, 0.0f32),
        (0.0f32, 1.0f32),
        (0.0f32, -1.0f32),
    ] {
        let p = |h: f32, y: f32, s: f32| -> [f32; 3] {
            if sx != 0.0 {
                [sx * h, y, s * h]
            } else {
                [s * h, y, sz * h]
            }
        };
        m.quad_hint(p(hb, y0, -1.0), p(hb, y0, 1.0), p(ht, y1, 1.0), p(ht, y1, -1.0), [sx, 0.2, sz], col);
    }
    // 帯と発光ルーン
    m.box_y(0.0, 4.6, 0.0, 2.6, 0.35, 2.6, lit(stone_l[0], stone_l[1], stone_l[2]));
    m.box_y(0.0, 8.2, 0.0, 2.0, 0.30, 2.0, lit(stone_l[0], stone_l[1], stone_l[2]));
    for y in [3.4f32, 6.2, 9.8] {
        let hw = hb + (ht - hb) * ((y - y0) / (y1 - y0));
        let c = emit(0.45, 0.90, 1.0);
        m.box_([0.0, y, hw + 0.03], [0.35, 1.1, 0.08], c);
        m.box_([0.0, y, -hw - 0.03], [0.35, 1.1, 0.08], c);
        m.box_([hw + 0.03, y, 0.0], [0.08, 1.1, 0.35], c);
        m.box_([-hw - 0.03, y, 0.0], [0.08, 1.1, 0.35], c);
    }
    // 頂上の水晶と周囲の小水晶
    add_crystal(&mut m, [0.0, 12.5, 0.0], [0.0, 1.0, 0.0], 0.75, 3.2, 6, emit(0.50, 0.92, 1.0));
    for i in 0..4 {
        let a = i as f32 / 4.0 * TAU + 0.6;
        let x = a.cos() * 2.0;
        let z = a.sin() * 2.0;
        add_crystal(
            &mut m,
            [x, 0.8, z],
            [a.cos() * 0.35, 1.0, a.sin() * 0.35],
            0.34,
            1.5,
            5,
            emit(0.50, 0.92, 1.0),
        );
    }
    let _ = seed;
    finish(m)
}

fn mesh_ruin_wall(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let mut rng = Lcg(seed as u64 * 7919 + 13);
    let stone = [0.44, 0.43, 0.40];
    let moss = [0.28, 0.36, 0.22];
    let rows = 3usize;
    for r in 0..rows {
        let y0 = r as f32 * 0.95;
        let cols = 5usize;
        for c in 0..cols {
            let rf = rng.f() as f32;
            if r == rows - 1 && rf < 0.35 {
                continue;
            }
            if r == 1 && rf < 0.12 {
                continue;
            }
            let w = 0.95 + rng.f() as f32 * 0.25;
            let h = 0.82 + rng.f() as f32 * 0.20;
            let x = -2.2 + c as f32 * 1.1 + (rng.f() as f32 - 0.5) * 0.12;
            let z = (rng.f() as f32 - 0.5) * 0.18;
            let t = rng.f() as f32;
            let col = lerp3(stone, moss, if t > 0.72 { 0.45 } else { t * 0.18 });
            let xoff = if r % 2 == 1 { 0.55 } else { 0.0 };
            if x + xoff > 2.7 || x + xoff < -2.7 {
                continue;
            }
            m.box_y(x + xoff, y0, z, w, h, 0.72, lit(col[0], col[1], col[2]));
        }
    }
    m.box_y(0.0, 0.0, 0.0, 5.6, 0.25, 1.0, lit(0.34, 0.33, 0.31));
    finish(m)
}

fn mesh_ruin_column(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let stone = [0.46, 0.45, 0.42];
    let moss = [0.29, 0.37, 0.23];
    m.box_y(0.0, 0.0, 0.0, 1.5, 0.35, 1.5, lit(0.34, 0.33, 0.31));
    m.cylinder(0.0, 0.0, 0.35, 2.3, 0.55, 0.50, 10, moss, seed, 0.10, 1.0, false);
    m.cylinder(0.0, 0.0, 2.3, 4.4, 0.50, 0.46, 10, stone, seed + 1, 0.06, 1.0, true);
    // 折れた上部
    m.box_([0.12, 4.55, -0.05], [0.85, 0.35, 0.78], lit(stone[0] * 0.9, stone[1] * 0.9, stone[2] * 0.9));
    finish(m)
}

fn mesh_well(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let stone = [0.44, 0.43, 0.40];
    m.cylinder(0.0, 0.0, 0.0, 0.95, 1.35, 1.28, 12, stone, seed, 0.08, 1.0, true);
    m.cylinder(0.0, 0.0, 0.80, 0.84, 1.0, 1.0, 12, [0.08, 0.16, 0.18], seed + 1, 0.02, 1.0, true);
    let wood = lit(0.34, 0.24, 0.15);
    for sx in [-1.0f32, 1.0] {
        m.beam([sx * 1.25, 0.4, 0.0], [sx * 1.25, 2.75, 0.0], 0.18, 0.18, wood);
    }
    m.beam([-1.35, 2.6, 0.0], [1.35, 2.6, 0.0], 0.16, 0.16, wood);
    m.beam([0.0, 2.55, 0.0], [0.0, 1.6, 0.0], 0.06, 0.06, lit(0.55, 0.48, 0.35));
    m.box_([0.0, 1.45, 0.0], [0.40, 0.42, 0.40], lit(0.36, 0.26, 0.16));
    // 屋根
    let rc = lit(0.34, 0.20, 0.14);
    m.quad_hint([-1.6, 2.78, 0.95], [1.6, 2.78, 0.95], [1.6, 3.55, 0.0], [-1.6, 3.55, 0.0], [0.0, 0.7, 0.7], rc);
    m.quad_hint([-1.6, 2.78, -0.95], [1.6, 2.78, -0.95], [1.6, 3.55, 0.0], [-1.6, 3.55, 0.0], [0.0, 0.7, -0.7], rc);
    finish(m)
}

fn mesh_stall(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let wood = lit(0.38, 0.27, 0.17);
    let dark = lit(0.26, 0.18, 0.11);
    for (sx, sz) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        m.beam([sx * 2.0, 0.0, sz * 1.1], [sx * 2.0, 2.75, sz * 1.1], 0.16, 0.16, dark);
    }
    m.box_([0.0, 1.0, 0.55], [4.1, 0.85, 1.1], wood);
    m.box_([0.0, 1.46, 0.55], [4.3, 0.14, 1.3], lit(0.30, 0.21, 0.13));
    // 商品
    let goods = [
        ([0.24, 0.62, 0.18], -1.45f32, 0.55f32),
        ([0.72, 0.46, 0.14], -0.85, 0.58),
        ([0.28, 0.48, 0.20], -0.2, 0.54),
        ([0.72, 0.60, 0.20], 0.45, 0.58),
        ([0.56, 0.34, 0.18], 1.1, 0.56),
        ([0.62, 0.16, 0.14], 1.55, 0.50),
    ];
    for (gc, x, z) in goods {
        m.box_([x, 1.73, z], [0.42, 0.35, 0.42], lit(gc[0], gc[1], gc[2]));
    }
    // 縞の日除け
    let red = lit(0.66, 0.14, 0.12);
    let cream = lit(0.86, 0.80, 0.66);
    let strips = 6usize;
    let x0 = -2.3f32;
    let x1 = 2.3f32;
    for i in 0..strips {
        let xa = x0 + (x1 - x0) * i as f32 / strips as f32;
        let xb = x0 + (x1 - x0) * (i + 1) as f32 / strips as f32;
        let col = if i % 2 == 0 { red } else { cream };
        m.quad_hint(
            [xa, 3.25, -1.45],
            [xb, 3.25, -1.45],
            [xb, 2.55, 1.35],
            [xa, 2.55, 1.35],
            [0.0, 1.0, 0.25],
            col,
        );
    }
    m.beam([-2.32, 3.24, -1.45], [2.32, 3.24, -1.45], 0.14, 0.10, dark);
    m.beam([-2.32, 2.54, 1.35], [2.32, 2.54, 1.35], 0.14, 0.10, dark);
    let _ = seed;
    finish(m)
}

fn mesh_dock(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let mut rng = Lcg(seed as u64 + 77);
    for i in 0..11 {
        let z = 0.35 + i as f32 * 0.54;
        let tone = 0.85 + rng.f() * 0.30;
        let col = lit(0.42 * tone as f32, 0.30 * tone as f32, 0.19 * tone as f32);
        m.box_([0.0, 0.18 + (rng.f() - 0.5) as f32 * 0.02, z], [2.5, 0.13, 0.46], col);
    }
    let dark = lit(0.26, 0.18, 0.11);
    for sx in [-1.0f32, 1.0] {
        for z in [0.5f32, 2.3, 4.1, 5.9] {
            m.beam([sx * 1.05, -0.9, z], [sx * 1.05, 0.65, z], 0.20, 0.20, dark);
        }
    }
    m.beam([-1.05, 0.10, 0.5], [-1.05, 0.10, 5.9], 0.14, 0.16, dark);
    m.beam([1.05, 0.10, 0.5], [1.05, 0.10, 5.9], 0.14, 0.16, dark);
    finish(m)
}

fn mesh_tree_broad(variant: u32) -> Mesh {
    let mut m = Mb::new();
    let seed = 100 + variant * 37;
    let trunk = [0.32, 0.22, 0.13];
    m.cylinder(0.0, 0.0, 0.0, 0.6, 0.62, 0.48, 8, [trunk[0] * 0.85, trunk[1] * 0.85, trunk[2] * 0.85], seed, 0.08, 1.0, false);
    m.cylinder(0.0, 0.0, 0.6, 3.5, 0.46, 0.26, 8, trunk, seed + 1, 0.10, 1.0, false);
    let leaf = if variant == 0 {
        [0.20, 0.42, 0.16]
    } else {
        [0.27, 0.45, 0.17]
    };
    let leaf_d = [leaf[0] * 0.78, leaf[1] * 0.82, leaf[2] * 0.80];
    // 枝
    let branches = [
        ([0.0, 2.6, 0.0], [1.0, 4.6, 0.4]),
        ([0.0, 2.8, 0.0], [-0.9, 4.8, -0.5]),
        ([0.0, 3.0, 0.0], [0.1, 5.0, 0.9]),
    ];
    for &(a, b) in &branches {
        m.beam(a, b, 0.22, 0.20, lit(trunk[0] * 0.9, trunk[1] * 0.9, trunk[2] * 0.9));
    }
    // 葉の塊（ノイズ球を重ねる）
    let blobs: [([f32; 3], [f32; 3], u32); 6] = if variant == 0 {
        [
            ([0.0, 6.0, 0.0], [2.45, 2.10, 2.35], 1),
            ([1.65, 5.4, 0.55], [1.85, 1.60, 1.75], 2),
            ([-1.6, 5.6, -0.35], [1.75, 1.55, 1.80], 3),
            ([0.35, 5.1, 1.55], [1.60, 1.40, 1.55], 4),
            ([-0.25, 5.0, -1.55], [1.55, 1.35, 1.50], 5),
            ([0.15, 7.25, 0.1], [1.55, 1.35, 1.55], 6),
        ]
    } else {
        [
            ([0.0, 6.15, 0.0], [2.35, 2.35, 2.25], 1),
            ([1.75, 5.2, -0.45], [1.70, 1.45, 1.70], 2),
            ([-1.5, 5.5, 0.55], [1.80, 1.50, 1.65], 3),
            ([0.45, 4.95, -1.5], [1.50, 1.30, 1.50], 4),
            ([-0.2, 5.15, 1.6], [1.55, 1.35, 1.55], 5),
            ([-0.1, 7.35, 0.0], [1.45, 1.40, 1.45], 6),
        ]
    };
    for (c, r, s) in blobs {
        m.sphere(
            c,
            r,
            10,
            7,
            if s % 3 == 0 { leaf_d } else { leaf },
            seed + s * 11,
            0.16,
            0.14,
            1.0,
            None,
        );
    }
    finish(m)
}

fn mesh_tree_pine(variant: u32) -> Mesh {
    let mut m = Mb::new();
    let seed = 200 + variant * 41;
    let trunk = [0.30, 0.21, 0.13];
    m.cylinder(0.0, 0.0, 0.0, 3.2, 0.38, 0.20, 8, trunk, seed, 0.09, 1.0, false);
    let leaf = if variant == 0 {
        [0.13, 0.29, 0.15]
    } else {
        [0.15, 0.32, 0.19]
    };
    let layers = [
        (2.1f32, 2.75f32, 3.1f32),
        (3.75, 2.35, 3.0),
        (5.25, 1.85, 2.8),
        (6.65, 1.30, 2.6),
    ];
    for (i, (y, r, h)) in layers.iter().enumerate() {
        let shade = 0.92 + i as f32 * 0.04;
        m.cone(
            0.0,
            0.0,
            *y,
            *r,
            *h,
            10,
            [leaf[0] * shade, leaf[1] * shade, leaf[2] * shade],
            seed + i as u32 * 13,
            0.12,
            1.0,
        );
    }
    finish(m)
}

fn mesh_rock(variant: u32) -> Mesh {
    let mut m = Mb::new();
    let (radii, lumpy, base, moss) = match variant % 3 {
        0 => ([1.75f32, 1.05f32, 1.40f32], 0.26, [0.43, 0.41, 0.37], Some([0.27, 0.37, 0.18])),
        1 => ([1.25, 0.85, 1.55], 0.30, [0.39, 0.38, 0.36], Some([0.25, 0.34, 0.17])),
        _ => ([2.10, 1.35, 1.70], 0.24, [0.47, 0.44, 0.39], Some([0.30, 0.39, 0.20])),
    };
    m.sphere(
        [0.0, radii[1] * 0.60, 0.0],
        radii,
        9,
        6,
        base,
        300 + variant * 17,
        lumpy,
        0.16,
        1.0,
        moss,
    );
    finish(m)
}

fn add_crystal(
    m: &mut Mb,
    base: [f32; 3],
    axis: [f32; 3],
    radius: f32,
    height: f32,
    sides: usize,
    col: [f32; 4],
) {
    let dir = norm(axis);
    let up_ref = if dir[1].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let right = norm(cross(dir, up_ref));
    let fwd = cross(right, dir);
    let ring = |t: f32, rr: f32, i: usize| -> [f32; 3] {
        let a = i as f32 / sides as f32 * TAU;
        let off = add(scale3(right, a.cos() * rr), scale3(fwd, a.sin() * rr));
        add(add(base, scale3(dir, height * t)), off)
    };
    let base_c = [col[0] * 0.72, col[1] * 0.72, col[2] * 0.72, col[3]];
    let shoulder_c = col;
    for i in 0..sides {
        let j = (i + 1) % sides;
        let a = i as f32 / sides as f32 * TAU;
        let hint = add(scale3(right, a.cos()), scale3(fwd, a.sin()));
        let p0 = ring(0.0, radius * 0.72, i);
        let p1 = ring(0.0, radius * 0.72, j);
        let p2 = ring(0.30, radius, j);
        let p3 = ring(0.30, radius, i);
        let p4 = ring(0.72, radius * 0.88, j);
        let p5 = ring(0.72, radius * 0.88, i);
        let apex = add(base, scale3(dir, height));
        // 面ごとに少し明暗を付ける
        let tone = 0.86 + 0.20 * hash3(base[0].to_bits() ^ i as u32, i as i32, sides as i32);
        let c0 = [base_c[0] * tone, base_c[1] * tone, base_c[2] * tone, col[3]];
        let c1 = [shoulder_c[0] * tone, shoulder_c[1] * tone, shoulder_c[2] * tone, col[3]];
        m.quad_hint(p0, p1, p2, p3, hint, c0);
        m.quad_hint(p3, p2, p4, p5, hint, c1);
        m.tri_hint(p5, p4, apex, hint, c1);
    }
}

fn mesh_crystal(variant: u32) -> Mesh {
    let mut m = Mb::new();
    let col = match variant % 3 {
        0 => emit(0.44, 0.88, 0.98),
        1 => emit(0.66, 0.48, 0.98),
        _ => emit(0.96, 0.52, 0.76),
    };
    let c = [col[0], col[1], col[2], 0.82];
    let shards = [
        ([0.0f32, 0.0, 0.0], [0.10f32, 1.0, 0.05f32], 0.62f32, 3.2f32),
        ([0.55, 0.0, 0.25], [0.55, 1.0, 0.25], 0.34, 2.0),
        ([-0.45, 0.0, 0.35], [-0.55, 1.0, 0.30], 0.30, 1.7),
        ([0.10, 0.0, -0.55], [0.15, 1.0, -0.65], 0.26, 1.4),
    ];
    for (base, axis, r, h) in shards {
        add_crystal(&mut m, base, axis, r, h, 6, c);
    }
    finish(m)
}

fn mesh_lantern(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let wood = lit(0.28, 0.20, 0.13);
    let stone = lit(0.42, 0.41, 0.38);
    m.box_y(0.0, 0.0, 0.0, 0.62, 0.34, 0.62, stone);
    m.beam([0.0, 0.3, 0.0], [0.0, 3.05, 0.0], 0.17, 0.17, wood);
    m.beam([0.0, 2.92, 0.0], [0.62, 2.92, 0.0], 0.14, 0.14, wood);
    let iron = lit(0.16, 0.15, 0.15);
    m.box_([0.62, 2.55, 0.0], [0.50, 0.72, 0.50], iron);
    m.box_([0.62, 2.55, 0.0], [0.34, 0.52, 0.34], emit(1.0, 0.78, 0.38));
    m.box_([0.62, 2.96, 0.0], [0.62, 0.12, 0.62], iron);
    m.box_([0.62, 2.14, 0.0], [0.56, 0.10, 0.56], iron);
    let _ = seed;
    finish(m)
}

fn mesh_bush(variant: u32) -> Mesh {
    let mut m = Mb::new();
    let leaf = if variant == 0 {
        [0.19, 0.39, 0.15]
    } else {
        [0.25, 0.42, 0.16]
    };
    let blobs = [
        ([0.0f32, 0.55f32, 0.0f32], [1.05f32, 0.72f32, 0.95f32], 1u32),
        ([0.72, 0.40, 0.25], [0.72, 0.55, 0.68], 2),
        ([-0.62, 0.42, -0.18], [0.78, 0.60, 0.72], 3),
        ([0.12, 0.35, -0.68], [0.68, 0.50, 0.65], 4),
    ];
    for (c, r, s) in blobs {
        m.sphere(
            c,
            r,
            7,
            5,
            if s % 2 == 0 { [leaf[0] * 0.82, leaf[1] * 0.88, leaf[2] * 0.82] } else { leaf },
            500 + variant * 19 + s * 7,
            0.18,
            0.16,
            1.0,
            None,
        );
    }
    finish(m)
}

fn mesh_grass(seed: u32) -> Mesh {
    let mut m = Mb::new();
    let mut rng = Lcg(seed as u64 * 131 + 7);
    for i in 0..9 {
        let ang = i as f32 / 9.0 * TAU + rng.f() as f32 * 0.4;
        let r = 0.15 + rng.f() as f32 * 0.28;
        let bx = ang.cos() * r;
        let bz = ang.sin() * r;
        let h = 0.45 + rng.f() as f32 * 0.38;
        let lean = 0.12 + rng.f() as f32 * 0.16;
        let tx = bx + ang.cos() * lean;
        let tz = bz + ang.sin() * lean;
        let side = 0.07 + rng.f() as f32 * 0.04;
        let px = -ang.sin() * side;
        let pz = ang.cos() * side;
        let g = 0.38 + rng.f() as f32 * 0.18;
        let col = lit(0.22 + rng.f() as f32 * 0.10, g, 0.14);
        let a = [bx - px, 0.0, bz - pz];
        let b = [bx + px, 0.0, bz + pz];
        let c = [tx, h, tz];
        let n = norm([ang.cos() * 0.3, 1.0, ang.sin() * 0.3]);
        m.push(a, n, col);
        m.push(b, n, col);
        m.push(c, n, [col[0] * 1.2, col[1] * 1.15, col[2] * 1.1, 1.0]);
    }
    finish(m)
}

fn mesh_fence() -> Mesh {
    let mut m = Mb::new();
    let wood = lit(0.36, 0.28, 0.19);
    let dark = lit(0.27, 0.20, 0.13);
    for x in [-1.5f32, 0.0, 1.5] {
        m.beam([x, 0.0, 0.0], [x, 1.15, 0.0], 0.16, 0.16, dark);
    }
    m.beam([-1.72, 0.48, 0.02], [1.72, 0.48, 0.02], 0.10, 0.15, wood);
    m.beam([-1.72, 0.88, 0.02], [1.72, 0.88, 0.02], 0.10, 0.14, wood);
    finish(m)
}

fn mesh_char(outfit: [f32; 3], pants: [f32; 3], hair: [f32; 3], seed: u32) -> Mesh {
    let mut m = Mb::new();
    let skin = [0.86, 0.68, 0.52];
    let boot = lit(0.20, 0.14, 0.10);
    let pcol = lit(pants[0], pants[1], pants[2]);
    let ocol = lit(outfit[0], outfit[1], outfit[2]);
    // 脚とブーツ
    for sx in [-1.0f32, 1.0] {
        m.box_y(sx * 0.30, 0.0, 0.04, 0.42, 0.34, 0.58, boot);
        m.box_y(sx * 0.30, 0.30, 0.0, 0.40, 1.05, 0.46, pcol);
    }
    // 腰ベルト
    m.box_([0.0, 1.42, 0.0], [1.02, 0.18, 0.58], lit(0.18, 0.13, 0.09));
    m.box_([0.0, 1.42, 0.31], [0.20, 0.16, 0.08], lit(0.78, 0.64, 0.28));
    // 胴体（裾広がりのチュニック）
    m.box_([0.0, 1.86, 0.0], [0.98, 0.78, 0.56], ocol);
    m.box_([0.0, 2.28, 0.0], [1.12, 0.36, 0.62], ocol);
    // 腕と手
    for sx in [-1.0f32, 1.0] {
        m.beam(
            [sx * 0.62, 2.32, 0.0],
            [sx * 0.78, 1.38, 0.06],
            0.34,
            0.40,
            ocol,
        );
        m.sphere(
            [sx * 0.80, 1.24, 0.08],
            [0.17, 0.20, 0.17],
            7,
            5,
            skin,
            seed + 30 + sx as u32,
            0.04,
            0.04,
            1.0,
            None,
        );
    }
    // 首と頭
    m.cylinder(0.0, 0.0, 2.38, 2.58, 0.20, 0.18, 8, skin, seed + 3, 0.03, 1.0, false);
    m.sphere(
        [0.0, 2.72, 0.02],
        [0.34, 0.38, 0.34],
        10,
        7,
        skin,
        seed + 4,
        0.03,
        0.05,
        1.0,
        None,
    );
    // 髪（頭頂と後頭部）
    m.sphere(
        [0.0, 2.88, -0.07],
        [0.37, 0.27, 0.36],
        10,
        6,
        hair,
        seed + 5,
        0.10,
        0.10,
        1.0,
        None,
    );
    // 前髪
    m.box_([0.0, 2.99, 0.20], [0.62, 0.14, 0.24], lit(hair[0] * 0.9, hair[1] * 0.9, hair[2] * 0.9));
    finish(m)
}

#[derive(Clone, Copy)]
struct Ambient {
    kind: u8,
    x: f32,
    z: f32,
    yaw_q: u8,
    scale: f32,
}

fn scatter_ambient(
    v: &mut Vec<Ambient>,
    kind: u8,
    count: usize,
    seed: u64,
    xr: (f32, f32),
    zr: (f32, f32),
    min_dist: f32,
    path_clear: f32,
    lake_clear: f32,
    hmin: f32,
    hmax: f32,
    smin: f32,
    smax: f32,
) {
    let mut rng = Lcg(seed);
    let mut placed = 0usize;
    let mut tries = 0usize;
    while placed < count && tries < count * 80 {
        tries += 1;
        let x = rng.range(xr.0 as f64, xr.1 as f64) as f32;
        let z = rng.range(zr.0 as f64, zr.1 as f64) as f32;
        if path_clear > 0.0 && (z - path_z(x)).abs() < path_clear {
            continue;
        }
        if lake_clear > 0.0 && lake_dist(x, z) < lake_clear {
            continue;
        }
        let h = world_h(x, z);
        if h < hmin || h > hmax {
            continue;
        }
        let mut ok = true;
        for p in v.iter() {
            let dx = p.x - x;
            let dz = p.z - z;
            if dx * dx + dz * dz < min_dist * min_dist {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let yaw_q = if matches!(kind, K_TREE_BROAD | K_TREE_PINE | K_ROCK | K_BUSH | K_GRASS) {
            yq(rng.range(0.0, 360.0) as f32)
        } else {
            0
        };
        v.push(Ambient {
            kind,
            x,
            z,
            yaw_q,
            scale: rng.range(smin as f64, smax as f64) as f32,
        });
        placed += 1;
    }
}

/// チャンク外（手前の草原・背後の山裾・左右の丘）のクライアント専用の植生。
fn ambient_decor() -> &'static Vec<Ambient> {
    static DECOR: OnceLock<Vec<Ambient>> = OnceLock::new();
    DECOR.get_or_init(|| {
        let mut v: Vec<Ambient> = Vec::new();
        // 手前の草原（z 58..140）: 広葉樹・松・岩・茂み・草（村の手前は開けた草原）
        scatter_ambient(&mut v, K_TREE_BROAD, 34, 0xA101, (-60.0, 240.0), (66.0, 138.0), 10.0, 4.5, 0.0, -5.0, 9.0, 0.9, 1.35);
        scatter_ambient(&mut v, K_TREE_PINE, 22, 0xA102, (-60.0, 240.0), (66.0, 140.0), 9.0, 4.5, 0.0, -5.0, 10.0, 0.85, 1.35);
        scatter_ambient(&mut v, K_ROCK, 22, 0xA103, (-60.0, 240.0), (62.0, 140.0), 7.0, 3.5, 0.0, -5.0, 10.0, 0.8, 1.5);
        scatter_ambient(&mut v, K_BUSH, 40, 0xA104, (-50.0, 230.0), (60.0, 130.0), 4.0, 3.0, 0.0, -5.0, 10.0, 0.8, 1.3);
        scatter_ambient(&mut v, K_GRASS, 140, 0xA105, (-40.0, 220.0), (58.0, 115.0), 1.6, 2.0, 0.0, -5.0, 9.0, 0.8, 1.4);
        // 背後の山裾・丘陵（雪の線より下に植生）
        scatter_ambient(&mut v, K_TREE_PINE, 120, 0xA201, (-80.0, 260.0), (-120.0, 8.0), 7.0, 4.5, 0.0, 0.8, 14.0, 0.85, 1.4);
        scatter_ambient(&mut v, K_TREE_BROAD, 34, 0xA202, (-70.0, 250.0), (-40.0, 9.0), 8.0, 4.5, 0.0, 0.4, 8.0, 0.85, 1.3);
        scatter_ambient(&mut v, K_ROCK, 40, 0xA203, (-80.0, 260.0), (-130.0, 10.0), 8.0, 4.0, 0.0, 1.5, 16.0, 0.8, 1.5);
        // 左右の丘
        scatter_ambient(&mut v, K_TREE_PINE, 36, 0xA301, (-115.0, 4.0), (0.0, 110.0), 7.0, 4.0, 2.0, 0.4, 14.0, 0.85, 1.4);
        scatter_ambient(&mut v, K_TREE_BROAD, 22, 0xA302, (-115.0, 4.0), (0.0, 110.0), 8.0, 4.0, 2.0, 0.0, 9.0, 0.85, 1.3);
        scatter_ambient(&mut v, K_TREE_PINE, 36, 0xA303, (176.0, 290.0), (0.0, 115.0), 7.0, 4.0, 2.0, 0.4, 14.0, 0.85, 1.4);
        scatter_ambient(&mut v, K_TREE_BROAD, 22, 0xA304, (176.0, 290.0), (0.0, 115.0), 8.0, 4.0, 2.0, 0.0, 9.0, 0.85, 1.3);
        // 湖の岸の葦（草）
        let mut rng = Lcg(0xA401);
        for _ in 0..34 {
            let a = rng.range(0.0, TAU as f64) as f32;
            let r = rng.range(1.01, 1.10) as f32;
            let x = LAKE_CX + LAKE_RX * r * a.cos();
            let z = LAKE_CZ + LAKE_RZ * r * a.sin();
            v.push(Ambient {
                kind: K_GRASS,
                x,
                z,
                yaw_q: yq(rng.range(0.0, 360.0) as f32),
                scale: rng.range(1.0, 1.5) as f32,
            });
        }
        v
    })
}

fn mesh_set() -> MeshSet {
    // 地形の影・AO 用に全チャンクのキャスターを集める
    let mut all_casters = Vec::new();
    for c in CHUNKS {
        all_casters.extend(casters(c));
    }
    for a in ambient_decor() {
        let (r, h) = match a.kind {
            K_TREE_BROAD => (2.8 * a.scale, 7.0 * a.scale),
            K_TREE_PINE => (2.3 * a.scale, 8.0 * a.scale),
            K_ROCK => (1.6 * a.scale, 1.4 * a.scale),
            _ => (0.0, 0.0),
        };
        if r > 0.0 {
            all_casters.push([a.x, a.z, r, h]);
        }
    }
    let mut meshes: Vec<Mesh> = Vec::with_capacity(M_COUNT);
    meshes.push(build_terrain_mesh(&all_casters)); // M_TERRAIN
    meshes.push(build_water_mesh()); // M_WATER
    meshes.push(build_sky_mesh()); // M_SKY
    meshes.push(build_sun_mesh()); // M_SUN
    meshes.push(cloud_mesh()); // M_CLOUD
    meshes.push(mesh_house([0.52, 0.21, 0.15], [0.82, 0.76, 0.64], [0.25, 0.17, 0.11], 1)); // M_HOUSE_A
    meshes.push(mesh_house([0.24, 0.30, 0.38], [0.74, 0.72, 0.66], [0.24, 0.17, 0.11], 2)); // M_HOUSE_B
    meshes.push(mesh_house([0.38, 0.29, 0.19], [0.73, 0.65, 0.51], [0.27, 0.18, 0.11], 3)); // M_HOUSE_C
    meshes.push(mesh_tower(10)); // M_TOWER
    meshes.push(mesh_spire(11)); // M_SPIRE
    meshes.push(mesh_ruin_wall(12)); // M_RUIN_WALL
    meshes.push(mesh_ruin_column(13)); // M_RUIN_COLUMN
    meshes.push(mesh_well(14)); // M_WELL
    meshes.push(mesh_stall(15)); // M_STALL
    meshes.push(mesh_dock(16)); // M_DOCK
    meshes.push(mesh_tree_broad(0)); // M_TREE_BROAD_A
    meshes.push(mesh_tree_broad(1)); // M_TREE_BROAD_B
    meshes.push(mesh_tree_pine(0)); // M_TREE_PINE_A
    meshes.push(mesh_tree_pine(1)); // M_TREE_PINE_B
    meshes.push(mesh_rock(0)); // M_ROCK_A
    meshes.push(mesh_rock(1)); // M_ROCK_B
    meshes.push(mesh_rock(2)); // M_ROCK_C
    meshes.push(mesh_crystal(0)); // M_CRYSTAL_A
    meshes.push(mesh_crystal(1)); // M_CRYSTAL_B
    meshes.push(mesh_crystal(2)); // M_CRYSTAL_C
    meshes.push(mesh_lantern(20)); // M_LANTERN
    meshes.push(mesh_bush(0)); // M_BUSH_A
    meshes.push(mesh_bush(1)); // M_BUSH_B
    meshes.push(mesh_grass(21)); // M_GRASS
    meshes.push(mesh_fence()); // M_FENCE
    let outfits = [
        ([0.62, 0.16, 0.14], [0.22, 0.24, 0.32], [0.16, 0.11, 0.08]),
        ([0.16, 0.34, 0.58], [0.30, 0.27, 0.21], [0.30, 0.19, 0.10]),
        ([0.18, 0.44, 0.24], [0.20, 0.20, 0.24], [0.12, 0.10, 0.09]),
        ([0.66, 0.46, 0.14], [0.26, 0.22, 0.30], [0.42, 0.28, 0.12]),
        ([0.40, 0.24, 0.54], [0.18, 0.20, 0.22], [0.10, 0.08, 0.07]),
        ([0.14, 0.44, 0.46], [0.32, 0.26, 0.20], [0.25, 0.16, 0.09]),
    ];
    for (i, (o, p, h)) in outfits.iter().enumerate() {
        meshes.push(mesh_char(*o, *p, *h, 60 + i as u32 * 7)); // M_CHAR_BASE + i
    }
    assert_eq!(meshes.len(), M_COUNT, "mesh count mismatch");
    MeshSet::from_meshes(meshes)
}

// ===== ID・スナップショット・シミュレーションスレッド =====

fn make_id(chunk: u64, seq: u64, kind: u8, yaw_q: u8) -> u128 {
    ((chunk as u128) << 64) | ((seq as u128) << 16) | ((yaw_q as u128) << 8) | kind as u128
}
fn id_kind(id: u128) -> u8 {
    (id & 0xFF) as u8
}
fn id_yaw(id: u128) -> f32 {
    (((id >> 8) & 0xFF) as u32 as f32 / 256.0) * TAU
}
fn id_var(id: u128) -> u32 {
    ((id >> 16) & 0xFFFF) as u32
}
fn entity_hash(id: u128) -> u32 {
    (id as u32) ^ ((id >> 32) as u32).wrapping_mul(2_654_435_761)
}

fn bounds_of(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * CHUNK_W;
    Bounds {
        min: [x0, 0.0, 0.0],
        max: [x0 + CHUNK_W, 60.0, 60.0],
    }
}

fn inner_bounds(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * CHUNK_W;
    match chunk {
        C1 => Bounds {
            min: [x0 + 4.0, 0.0, 6.0],
            max: [x0 + 56.0, 4.0, 54.0],
        },
        C2 => Bounds {
            min: [x0 + 4.0, 0.0, 6.0],
            max: [x0 + 32.0, 4.0, 54.0],
        },
        _ => Bounds {
            min: [x0 + 4.0, 0.0, 24.0],
            max: [x0 + 56.0, 4.0, 54.0],
        },
    }
}

fn owner_is_a(chunk: u64) -> bool {
    chunk == C1 || chunk == C2
}

fn tier_of(chunk: u64) -> DeliveryTier {
    tier_for_distance(distance_to_bounds(VIEWPOINT, &bounds_of(chunk)))
}

fn static_chars(chunk: u64) -> Vec<(f32, f32, u8)> {
    match chunk {
        C1 => vec![
            (24.0, 36.0, yq(150.0)),
            (35.0, 36.5, yq(210.0)),
            (31.0, 41.5, yq(90.0)),
            (43.0, 36.0, yq(270.0)),
        ],
        C2 => vec![(72.0, 32.5, yq(180.0)), (79.0, 33.5, yq(200.0))],
        _ => vec![(148.0, 27.5, yq(180.0)), (138.0, 26.5, yq(120.0))],
    }
}

// ===== 物理マテリアル（硬さ・柔らかさ・柔軟性） =====
//
// 物体・人物の衝突応答は名前付きマテリアルで決まる。
// 既定値は下の default_materials_map。環境変数 KRAPITION_MATERIALS に
// JSON ファイルのパスを渡すと、項目ごとに上書きできる:
//   { "house": { "hardness": 0.8, "softness": 0.05, "flexibility": 0.1, "friction": 0.9 } }
#[derive(Clone, Copy, Debug)]
struct Material {
    /// 硬さ (0..1): 高いほど弾み、押し戻しが強い
    hardness: f64,
    /// 柔らかさ (0..1): 高いほど衝突能量を吸収する
    softness: f64,
    /// 柔軟性 (0..1): 高いほど表面を滑り/たわみ、摩擦を減らす
    flexibility: f64,
    /// 摩擦 (0..1)
    friction: f64,
}

fn default_materials_map() -> HashMap<String, Material> {
    let mut m = HashMap::new();
    m.insert("house".to_string(), Material { hardness: 0.55, softness: 0.15, flexibility: 0.15, friction: 0.7 });
    m.insert("stone".to_string(), Material { hardness: 0.95, softness: 0.02, flexibility: 0.02, friction: 0.6 });
    m.insert("wood".to_string(), Material { hardness: 0.65, softness: 0.10, flexibility: 0.20, friction: 0.5 });
    m.insert("tree".to_string(), Material { hardness: 0.55, softness: 0.35, flexibility: 0.60, friction: 0.4 });
    m.insert("rock".to_string(), Material { hardness: 0.90, softness: 0.02, flexibility: 0.05, friction: 0.7 });
    m.insert("crystal".to_string(), Material { hardness: 0.85, softness: 0.05, flexibility: 0.10, friction: 0.2 });
    m.insert("bush".to_string(), Material { hardness: 0.30, softness: 0.70, flexibility: 0.90, friction: 0.8 });
    m.insert("char".to_string(), Material { hardness: 0.75, softness: 0.15, flexibility: 0.40, friction: 0.3 });
    m.insert("player".to_string(), Material { hardness: 0.75, softness: 0.10, flexibility: 0.30, friction: 0.2 });
    m
}

fn materials() -> &'static HashMap<String, Material> {
    static M: OnceLock<HashMap<String, Material>> = OnceLock::new();
    M.get_or_init(|| {
        let mut map = default_materials_map();
        if let Ok(path) = std::env::var("KRAPITION_MATERIALS") {
            if let Ok(txt) = std::fs::read_to_string(&path) {
                if let Ok(serde_json::Value::Object(obj)) =
                    serde_json::from_str::<serde_json::Value>(&txt)
                {
                    let fallback = Material { hardness: 0.5, softness: 0.2, flexibility: 0.2, friction: 0.5 };
                    for (name, v) in obj {
                        let base = map.get(&name).copied().unwrap_or(fallback);
                        let num = |key: &str, cur: f64| -> f64 {
                            v.get(key).and_then(|x| x.as_f64()).map(|x| x.clamp(0.0, 1.0)).unwrap_or(cur)
                        };
                        map.insert(name, Material {
                            hardness: num("hardness", base.hardness),
                            softness: num("softness", base.softness),
                            flexibility: num("flexibility", base.flexibility),
                            friction: num("friction", base.friction),
                        });
                    }
                }
            }
        }
        map
    })
}

fn material(name: &str) -> Material {
    materials().get(name).copied().unwrap_or(Material { hardness: 0.5, softness: 0.2, flexibility: 0.2, friction: 0.5 })
}

fn material_name(kind: u8) -> Option<&'static str> {
    match kind {
        K_HOUSE => Some("house"),
        K_TOWER | K_SPIRE | K_RUIN_WALL | K_RUIN_COLUMN | K_WELL => Some("stone"),
        K_STALL | K_DOCK | K_LANTERN | K_FENCE => Some("wood"),
        K_TREE_BROAD | K_TREE_PINE => Some("tree"),
        K_ROCK => Some("rock"),
        K_CRYSTAL => Some("crystal"),
        K_BUSH => Some("bush"),
        K_CHAR => Some("char"),
        _ => None,
    }
}

fn combine_materials(a: Material, b: Material) -> Material {
    Material {
        hardness: (a.hardness + b.hardness) * 0.5,
        softness: (a.softness + b.softness) * 0.5,
        flexibility: (a.flexibility + b.flexibility) * 0.5,
        friction: (a.friction + b.friction) * 0.5,
    }
}
fn restitution_of(m: Material) -> f64 {
    (m.hardness * (1.0 - 0.85 * m.softness)).clamp(0.0, 1.0)
}
fn correction_of(m: Material) -> f64 {
    // 柔らかい物体でもめり込みすぎないよう下限を 0.55 にしつつ、
    // 硬い物体ほど強く押し戻す（剛性の違いとして効く）
    (0.55 + 0.45 * m.hardness * (1.0 - 0.5 * m.softness)).clamp(0.55, 1.0)
}
fn friction_of(m: Material) -> f64 {
    (m.friction * (1.0 - 0.6 * m.flexibility)).clamp(0.0, 0.95)
}

// ===== 見た目一致の形状コライダー（2D: XZ 平面の OBB / 円） =====

/// キャラクターメッシュ（char_0..5）の XZ バウンディング半寸法
const CHAR_HX: f64 = 0.956_237_55;
const CHAR_HZ: f64 = 0.377_101_3;

#[derive(Clone, Copy, Debug)]
enum Shape {
    Box { hx: f64, hz: f64, yaw: f64 },
    Circle { r: f64 },
}

#[derive(Clone, Copy, Debug)]
struct Collider {
    shape: Shape,
    x: f64,
    z: f64,
    mat_name: &'static str,
    mat: Material,
}

/// プレイヤー（ブラウザ）の当たり判定ボディ（ブリッジの NPC 物理用）。
#[derive(Clone, Copy, Debug)]
struct PlayerBody {
    x: f64,
    z: f64,
    /// キャラクターメッシュの向き（yaw 回転規約）
    yaw: f64,
}

/// ブリッジが保持する接続中クライアントの状態。
#[derive(Clone, Debug)]
struct ClientPlayer {
    id: u64,
    x: f64,
    z: f64,
    yaw: f64,
}

struct MeshBounds {
    minx: f32,
    maxx: f32,
    minz: f32,
    maxz: f32,
}

fn mesh_xz_bounds() -> &'static Vec<MeshBounds> {
    static BOUNDS: OnceLock<Vec<MeshBounds>> = OnceLock::new();
    BOUNDS.get_or_init(|| {
        let ms = mesh_set();
        ms.meshes
            .iter()
            .map(|m| {
                let mut minx = f32::INFINITY;
                let mut maxx = f32::NEG_INFINITY;
                let mut minz = f32::INFINITY;
                let mut maxz = f32::NEG_INFINITY;
                for v in &m.vertices {
                    let p = v.position;
                    minx = minx.min(p[0]);
                    maxx = maxx.max(p[0]);
                    minz = minz.min(p[2]);
                    maxz = maxz.max(p[2]);
                }
                MeshBounds { minx, maxx, minz, maxz }
            })
            .collect()
    })
}

fn collider_for_instance(mesh: usize, inst: &MeshInstance, kind: u8) -> Option<Collider> {
    let mat_name = material_name(kind)?;
    let mat = material(mat_name);
    let b = &mesh_xz_bounds()[mesh];
    let sx = inst.scale[0] as f64;
    let sz = inst.scale[2] as f64;
    let yaw = 2.0 * (inst.rot[1] as f64).atan2(inst.rot[3] as f64);
    if matches!(kind, K_TREE_BROAD | K_TREE_PINE) {
        let r = if kind == K_TREE_BROAD { 0.62 * sx } else { 0.40 * sx };
        return Some(Collider {
            shape: Shape::Circle { r },
            x: inst.pos[0] as f64,
            z: inst.pos[2] as f64,
            mat_name,
            mat,
        });
    }
    let cx = ((b.minx + b.maxx) * 0.5) as f64 * sx;
    let cz = ((b.minz + b.maxz) * 0.5) as f64 * sz;
    let (s, c) = yaw.sin_cos();
    let wx = inst.pos[0] as f64 + cx * c + cz * s;
    let wz = inst.pos[2] as f64 - cx * s + cz * c;
    let hx = ((b.maxx - b.minx) * 0.5) as f64 * sx;
    let hz = ((b.maxz - b.minz) * 0.5) as f64 * sz;
    if matches!(kind, K_TOWER | K_WELL) {
        return Some(Collider {
            shape: Shape::Circle { r: hx.max(hz) },
            x: wx,
            z: wz,
            mat_name,
            mat,
        });
    }
    Some(Collider {
        shape: Shape::Box { hx, hz, yaw },
        x: wx,
        z: wz,
        mat_name,
        mat,
    })
}

fn chunk_colliders(chunk: u64) -> &'static [Collider] {
    static CACHE: OnceLock<HashMap<u64, Vec<Collider>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| {
        let mut map = HashMap::new();
        for &ch in &CHUNKS {
            let mut list = Vec::new();
            let mut seq = 0u64;
            for p in placements(ch) {
                let id = make_id(ch, seq, p.kind, p.yaw_q);
                let (mesh, inst) = emit_one(id, [p.x, 0.0, p.z], [0.0; 3], 0.0);
                if let Some(c) = collider_for_instance(mesh, &inst, p.kind) {
                    list.push(c);
                }
                seq += 1;
            }
            for (x, z, yaw_q) in static_chars(ch) {
                let id = make_id(ch, seq, K_CHAR, yaw_q);
                let (mesh, inst) = emit_one(id, [x, 0.0, z], [0.0; 3], 0.0);
                if let Some(c) = collider_for_instance(mesh, &inst, K_CHAR) {
                    list.push(c);
                }
                seq += 1;
            }
            map.insert(ch, list);
        }
        map
    });
    map.get(&chunk).map(|v| v.as_slice()).unwrap_or(&[])
}

/// キャラクターの見た目スケール（emit_entity の K_CHAR と同じ式）
fn char_scale(id: u128) -> f64 {
    let h = entity_hash(id);
    0.98 + ((h >> 9) % 13) as f64 / 12.0 * 0.10
}

/// 形状同士の接触。戻り値は (A→B の法線 nx,nz, めり込み pen)。
fn shape_contact(
    a: Shape,
    ax: f64,
    az: f64,
    b: Shape,
    bx: f64,
    bz: f64,
) -> Option<(f64, f64, f64)> {
    match (a, b) {
        (Shape::Circle { r: ra }, Shape::Circle { r: rb }) => {
            let dx = bx - ax;
            let dz = bz - az;
            let rr = ra + rb;
            let d2 = dx * dx + dz * dz;
            if d2 >= rr * rr {
                return None;
            }
            if d2 > 1e-12 {
                let d = d2.sqrt();
                Some((dx / d, dz / d, rr - d))
            } else {
                Some((1.0, 0.0, rr))
            }
        }
        (Shape::Box { hx, hz, yaw }, Shape::Circle { r }) => {
            box_circle_contact(hx, hz, yaw, ax, az, bx, bz, r)
        }
        (Shape::Circle { r }, Shape::Box { hx, hz, yaw }) => {
            box_circle_contact(hx, hz, yaw, bx, bz, ax, az, r).map(|(nx, nz, p)| (-nx, -nz, p))
        }
        (
            Shape::Box { hx: ahx, hz: ahz, yaw: ayaw },
            Shape::Box { hx: bhx, hz: bhz, yaw: byaw },
        ) => {
            let (as_, ac) = ayaw.sin_cos();
            let (bs, bc) = byaw.sin_cos();
            let ua = (ac, -as_);
            let va = (as_, ac);
            let ub = (bc, -bs);
            let vb = (bs, bc);
            let dx = bx - ax;
            let dz = bz - az;
            let mut best = f64::INFINITY;
            let mut best_n = (0.0, 0.0);
            for axis in [ua, va, ub, vb] {
                let ra = ahx * (ua.0 * axis.0 + ua.1 * axis.1).abs()
                    + ahz * (va.0 * axis.0 + va.1 * axis.1).abs();
                let rb = bhx * (ub.0 * axis.0 + ub.1 * axis.1).abs()
                    + bhz * (vb.0 * axis.0 + vb.1 * axis.1).abs();
                let dist = dx * axis.0 + dz * axis.1;
                let overlap = ra + rb - dist.abs();
                if overlap <= 0.0 {
                    return None;
                }
                if overlap < best {
                    best = overlap;
                    let sign = if dist >= 0.0 { 1.0 } else { -1.0 };
                    best_n = (axis.0 * sign, axis.1 * sign);
                }
            }
            Some((best_n.0, best_n.1, best))
        }
    }
}

/// 箱（中心 bx,bz / yaw）と円（中心 cx,cz / 半径 cr）。法線は箱→円。
fn box_circle_contact(
    hx: f64,
    hz: f64,
    yaw: f64,
    bx: f64,
    bz: f64,
    cx: f64,
    cz: f64,
    cr: f64,
) -> Option<(f64, f64, f64)> {
    let (s, co) = yaw.sin_cos();
    let dx = cx - bx;
    let dz = cz - bz;
    let lx = dx * co - dz * s;
    let lz = dx * s + dz * co;
    let clx = lx.clamp(-hx, hx);
    let clz = lz.clamp(-hz, hz);
    let ddx = lx - clx;
    let ddz = lz - clz;
    let d2 = ddx * ddx + ddz * ddz;
    if d2 >= cr * cr {
        return None;
    }
    let (nlx, nlz, pen) = if d2 > 1e-12 {
        let d = d2.sqrt();
        (ddx / d, ddz / d, cr - d)
    } else {
        let fx = hx - lx.abs();
        let fz = hz - lz.abs();
        if fx < fz {
            (if lx >= 0.0 { 1.0 } else { -1.0 }, 0.0, cr + fx)
        } else {
            (0.0, if lz >= 0.0 { 1.0 } else { -1.0 }, cr + fz)
        }
    };
    Some((nlx * co + nlz * s, -nlx * s + nlz * co, pen))
}

/// 動的ボディの衝突応答（静的物体・プレイヤーに対して）。速度・位置を更新。
#[allow(clippy::too_many_arguments)]
fn respond_dynamic_vs_static(
    px: &mut f64,
    pz: &mut f64,
    vx: &mut f64,
    vz: &mut f64,
    nx: f64,
    nz: f64,
    pen: f64,
    m: Material,
) {
    let corr = correction_of(m);
    *px -= nx * pen * corr;
    *pz -= nz * pen * corr;
    let vn = *vx * nx + *vz * nz;
    if vn > 0.0 {
        let e = restitution_of(m);
        let jn = (1.0 + e) * vn;
        *vx -= jn * nx;
        *vz -= jn * nz;
        let rem_n = *vx * nx + *vz * nz;
        let tx = *vx - rem_n * nx;
        let tz = *vz - rem_n * nz;
        let f = friction_of(m);
        *vx -= tx * f;
        *vz -= tz * f;
    }
}

/// 2 つの動的ボディ（人物同士）の衝突応答。法線は A→B。
#[allow(clippy::too_many_arguments)]
fn respond_dynamic_vs_dynamic(
    ax: &mut f64,
    az: &mut f64,
    avx: &mut f64,
    avz: &mut f64,
    bx: &mut f64,
    bz: &mut f64,
    bvx: &mut f64,
    bvz: &mut f64,
    nx: f64,
    nz: f64,
    pen: f64,
    ima: f64,
    imb: f64,
    m: Material,
) {
    let total = ima + imb;
    if total <= 0.0 {
        return;
    }
    let corr = correction_of(m);
    let ca = pen * corr * (ima / total);
    let cb = pen * corr * (imb / total);
    *ax -= nx * ca;
    *az -= nz * ca;
    *bx += nx * cb;
    *bz += nz * cb;
    let vn = (*avx - *bvx) * nx + (*avz - *bvz) * nz;
    if vn > 0.0 {
        let e = restitution_of(m);
        let jimp = (1.0 + e) * vn / total;
        *avx -= nx * jimp * ima;
        *avz -= nz * jimp * ima;
        *bvx += nx * jimp * imb;
        *bvz += nz * jimp * imb;
        let rvx = *avx - *bvx;
        let rvz = *avz - *bvz;
        let rn = rvx * nx + rvz * nz;
        let tx = rvx - rn * nx;
        let tz = rvz - rn * nz;
        let f = friction_of(m) * 0.5;
        *avx -= tx * f;
        *avz -= tz * f;
        *bvx += tx * f;
        *bvz += tz * f;
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_entity(
    w: &mut World,
    chunk: u64,
    seq: u64,
    kind: u8,
    x: f64,
    z: f64,
    vel: [f32; 3],
    inv_mass: f32,
    yaw_q: u8,
) {
    let y = 0.5;
    let id = EntityId(make_id(chunk, seq, kind, yaw_q));
    let _ = w.spawn(
        id,
        Transform {
            position: [x, y, z],
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
        Velocity {
            linear: vel,
            angular: [0.0; 3],
        },
        RigidBody {
            inverse_mass: inv_mass,
            friction: 0.0,
            restitution: 1.0,
        },
        if inv_mass > 0.0 { 0.5 } else { 0.0 },
    );
}

/// チャンクの物理更新（XZ 平面の見た目一致形状 + マテリアル）。
/// 人物は見た目どおりの OBB（char メッシュのバウンディング）で、
/// 静的物体は OBB/円、プレイヤーは他の接続クライアントが与える OBB と衝突する。
/// ブリッジとビューアで同じ処理を使う。
fn collide_chunk(w: &mut World, ib: Bounds, chunk: u64, players: &[PlayerBody]) -> usize {
    let inv = w.col_inv_mass().to_vec();
    let n = w.slot_count();
    let char_mat = material("char");
    let player_mat = material("player");
    let colliders = chunk_colliders(chunk);
    let mut total = 0usize;
    for _iter in 0..3 {
        // 1) 動く NPC vs 静的物体 / プレイヤー
        for s in 0..n {
            if inv[s] == 0.0 || !w.col_alive()[s] {
                continue;
            }
            let id = w.col_ids()[s].0;
            let p = w.col_pos()[s];
            let v = w.col_vel()[s];
            let mut px = p[0];
            let mut pz = p[2];
            let mut vx = v[0] as f64;
            let mut vz = v[2] as f64;
            let speed = vx.hypot(vz);
            let yaw = if speed > 1e-4 { vx.atan2(vz) } else { 0.0 };
            let sc = char_scale(id);
            let shape = Shape::Box { hx: CHAR_HX * sc, hz: CHAR_HZ * sc, yaw };
            let mut hit = false;
            for c in colliders {
                if let Some((nx, nz, pen)) = shape_contact(shape, px, pz, c.shape, c.x, c.z) {
                    let m = combine_materials(char_mat, c.mat);
                    respond_dynamic_vs_static(&mut px, &mut pz, &mut vx, &mut vz, nx, nz, pen, m);
                    hit = true;
                }
            }
            for pl in players {
                let pshape = Shape::Box { hx: CHAR_HX, hz: CHAR_HZ, yaw: pl.yaw };
                if let Some((nx, nz, pen)) = shape_contact(shape, px, pz, pshape, pl.x, pl.z) {
                    let m = combine_materials(char_mat, player_mat);
                    respond_dynamic_vs_static(&mut px, &mut pz, &mut vx, &mut vz, nx, nz, pen, m);
                    hit = true;
                }
            }
            if hit {
                total += 1;
                {
                    let pos = w.col_pos_mut();
                    pos[s][0] = px;
                    pos[s][2] = pz;
                }
                {
                    let vel = w.col_vel_mut();
                    vel[s][0] = vx as f32;
                    vel[s][2] = vz as f32;
                }
            }
        }
        // 2) 動く NPC 同士
        for i in 0..n {
            if inv[i] == 0.0 || !w.col_alive()[i] {
                continue;
            }
            for j in (i + 1)..n {
                if inv[j] == 0.0 || !w.col_alive()[j] {
                    continue;
                }
                let pi = w.col_pos()[i];
                let pj = w.col_pos()[j];
                let vi = w.col_vel()[i];
                let vj = w.col_vel()[j];
                let mut ax = pi[0];
                let mut az = pi[2];
                let mut avx = vi[0] as f64;
                let mut avz = vi[2] as f64;
                let mut bx = pj[0];
                let mut bz = pj[2];
                let mut bvx = vj[0] as f64;
                let mut bvz = vj[2] as f64;
                let sp_a = avx.hypot(avz);
                let sp_b = bvx.hypot(bvz);
                let ya = if sp_a > 1e-4 { avx.atan2(avz) } else { 0.0 };
                let yb = if sp_b > 1e-4 { bvx.atan2(bvz) } else { 0.0 };
                let sa = char_scale(w.col_ids()[i].0);
                let sb = char_scale(w.col_ids()[j].0);
                let shape_a = Shape::Box { hx: CHAR_HX * sa, hz: CHAR_HZ * sa, yaw: ya };
                let shape_b = Shape::Box { hx: CHAR_HX * sb, hz: CHAR_HZ * sb, yaw: yb };
                if let Some((nx, nz, pen)) = shape_contact(shape_a, ax, az, shape_b, bx, bz) {
                    total += 1;
                    let m = combine_materials(char_mat, char_mat);
                    let ima = inv[i] as f64;
                    let imb = inv[j] as f64;
                    respond_dynamic_vs_dynamic(
                        &mut ax, &mut az, &mut avx, &mut avz, &mut bx, &mut bz, &mut bvx, &mut bvz,
                        nx, nz, pen, ima, imb, m,
                    );
                    {
                        let pos = w.col_pos_mut();
                        pos[i][0] = ax;
                        pos[i][2] = az;
                        pos[j][0] = bx;
                        pos[j][2] = bz;
                    }
                    {
                        let vel = w.col_vel_mut();
                        vel[i][0] = avx as f32;
                        vel[i][2] = avz as f32;
                        vel[j][0] = bvx as f32;
                        vel[j][2] = bvz as f32;
                    }
                }
            }
        }
    }
    // 反発 1.0（減衰なし）: 常時稼働でも歩く人物が止まらない
    w.confine_box(ib.min, ib.max, 1.0, 0.0);
    // 衝突で極端に遅くなった（止まって見える）人物がいたら最低速度 2.0 m/s を
    // 保つ。速くなりすぎないよう上限も設ける。
    const MIN_SPEED: f64 = 2.0;
    const MAX_SPEED: f64 = 5.5;
    {
        let vel = w.col_vel_mut();
        for s in 0..vel.len() {
            if inv[s] == 0.0 {
                continue;
            }
            let sp = ((vel[s][0] as f64).powi(2) + (vel[s][2] as f64).powi(2)).sqrt();
            if sp < MIN_SPEED {
                if sp > 1e-4 {
                    let k = MIN_SPEED / sp;
                    vel[s][0] = (vel[s][0] as f64 * k) as f32;
                    vel[s][2] = (vel[s][2] as f64 * k) as f32;
                } else {
                    let a = (s as f64 * 2.399963229728653) % std::f64::consts::TAU;
                    vel[s][0] = (a.cos() * MIN_SPEED) as f32;
                    vel[s][2] = (a.sin() * MIN_SPEED) as f32;
                }
            } else if sp > MAX_SPEED {
                let k = MAX_SPEED / sp;
                vel[s][0] = (vel[s][0] as f64 * k) as f32;
                vel[s][2] = (vel[s][2] as f64 * k) as f32;
            }
        }
    }
    total
}

fn build_chunk_world(chunk: u64) -> World {
    let mut w = World::new();
    let mut seq = 0u64;
    // placements / static_chars は絶対座標（ワールド x）を返す
    for p in placements(chunk) {
        spawn_entity(
            &mut w,
            chunk,
            seq,
            p.kind,
            p.x as f64,
            p.z as f64,
            [0.0; 3],
            0.0,
            p.yaw_q,
        );
        seq += 1;
    }
    for (x, z, yaw_q) in static_chars(chunk) {
        spawn_entity(
            &mut w,
            chunk,
            seq,
            K_CHAR,
            x as f64,
            z as f64,
            [0.0; 3],
            0.0,
            yaw_q,
        );
        seq += 1;
    }
    // 歩き回るキャラクター
    let mut rng = Lcg(0x5245_414C_0000_0001u64 ^ chunk.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let n_chars = match chunk {
        C1 => 7,
        C2 => 6,
        _ => 5,
    };
    let (xmin, xmax, zmin, zmax) = match chunk {
        C1 => (10.0f64, 50.0f64, 14.0f64, 50.0f64),
        C2 => (64.0f64, 92.0f64, 10.0f64, 50.0f64),
        _ => (126.0f64, 172.0f64, 24.0f64, 50.0f64),
    };
    for _ in 0..n_chars {
        let x = rng.range(xmin, xmax);
        let z = rng.range(zmin, zmax);
        let ang = rng.range(0.0, std::f64::consts::TAU);
        let speed = rng.range(2.6, 4.4);
        let vel = [
            (ang.cos() * speed) as f32,
            0.0,
            (ang.sin() * speed) as f32,
        ];
        spawn_entity(&mut w, chunk, seq, K_CHAR, x, z, vel, 1.0, 0);
        seq += 1;
    }
    w
}

#[derive(Clone)]
struct ReceivedChunk {
    round: u64,
    /// このクライアントの視点に対する配信 tier（0=near, 1=mid, 2=far）。
    tier: u8,
    /// スナップショット時点のサーバシミュレーション時間（歩行ボブの位相）。
    time: f64,
    count: u64,
    entities: Vec<(u128, [f32; 3])>,
    velocities: Vec<[f32; 3]>,
}

#[derive(Default)]
struct RecvState {
    chunks: HashMap<u64, ReceivedChunk>,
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
            tier: payload.tier,
            time: payload.time,
            count,
            entities,
            velocities,
        },
    );
}

pub fn spawn_mmo_real_thread(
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
                            collide_chunk(w, ib, c, &[]);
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

// ===== インスタンス構築 =====

fn yaw_quat(yaw: f32) -> [f32; 4] {
    [0.0, (yaw * 0.5).sin(), 0.0, (yaw * 0.5).cos()]
}

#[allow(clippy::too_many_arguments)]
fn push_mesh(
    by_mesh: &mut [Vec<MeshInstance>],
    mesh: usize,
    pos: [f32; 3],
    scale: [f32; 3],
    yaw: f32,
    color: [f32; 4],
) {
    let mut inst = MeshInstance::new(pos, scale, color);
    inst.rot = yaw_quat(yaw);
    by_mesh[mesh].push(inst);
}

fn emit_entity(
    by_mesh: &mut [Vec<MeshInstance>],
    id: u128,
    pos: [f32; 3],
    vel: [f32; 3],
    time: f64,
) {
    let kind = id_kind(id);
    let var = id_var(id);
    let h = entity_hash(id);
    let yaw0 = id_yaw(id);
    // 地面はクライアント側の高さフィールドに合わせる
    let gy = world_h(pos[0], pos[2]);
    let base = [pos[0], gy + 0.02, pos[2]];
    let svar = 0.86 + ((h >> 8) % 41) as f32 / 40.0 * 0.32;
    let white = [1.0, 1.0, 1.0, 1.0];
    match kind {
        K_HOUSE => {
            let m = M_HOUSE_A + (var as usize % 3);
            let s = 0.92 + ((h >> 4) % 17) as f32 / 16.0 * 0.14;
            push_mesh(by_mesh, m, base, [s, s, s], yaw0, white);
        }
        K_TOWER => {
            let s = if (var % 3) == 0 { 0.72 } else { 1.0 };
            push_mesh(by_mesh, M_TOWER, base, [s, s, s], yaw0, white);
        }
        K_SPIRE => push_mesh(by_mesh, M_SPIRE, base, [1.0, 1.0, 1.0], yaw0, white),
        K_RUIN_WALL => {
            let s = 0.9 + ((h >> 5) % 21) as f32 / 20.0 * 0.3;
            push_mesh(by_mesh, M_RUIN_WALL, base, [s, s, s], yaw0, white);
        }
        K_RUIN_COLUMN => {
            let sy = 0.8 + ((h >> 6) % 15) as f32 / 14.0 * 0.55;
            push_mesh(by_mesh, M_RUIN_COLUMN, base, [sy, sy, sy], yaw0, white);
        }
        K_WELL => push_mesh(by_mesh, M_WELL, base, [1.0, 1.0, 1.0], yaw0, white),
        K_STALL => push_mesh(by_mesh, M_STALL, base, [1.0, 1.0, 1.0], yaw0, white),
        K_DOCK => push_mesh(by_mesh, M_DOCK, [base[0], gy + 0.02, base[2]], [1.0, 1.0, 1.0], yaw0, white),
        K_TREE_BROAD => {
            let m = M_TREE_BROAD_A + (var as usize % 2);
            let s = svar * 1.08;
            push_mesh(by_mesh, m, base, [s, s * (0.94 + ((h >> 12) % 13) as f32 / 12.0 * 0.14), s], yaw0, white);
        }
        K_TREE_PINE => {
            let m = M_TREE_PINE_A + (var as usize % 2);
            let s = svar * 1.02;
            push_mesh(by_mesh, m, base, [s, s * (0.92 + ((h >> 12) % 11) as f32 / 10.0 * 0.18), s], yaw0, white);
        }
        K_ROCK => {
            let m = M_ROCK_A + (var as usize % 3);
            let s = 0.7 + ((h >> 7) % 33) as f32 / 32.0 * 0.75;
            push_mesh(by_mesh, m, base, [s * 1.1, s * 0.9, s * 1.0], yaw0, white);
        }
        K_CRYSTAL => {
            let m = M_CRYSTAL_A + (var as usize % 3);
            let s = 0.65 + ((h >> 7) % 29) as f32 / 28.0 * 0.65;
            push_mesh(by_mesh, m, base, [s, s * (0.9 + ((h >> 13) % 11) as f32 / 10.0 * 0.35), s], yaw0, white);
        }
        K_LANTERN => push_mesh(by_mesh, M_LANTERN, base, [1.0, 1.0, 1.0], yaw0, white),
        K_BUSH => {
            let m = M_BUSH_A + (var as usize % 2);
            let s = 0.8 + ((h >> 7) % 25) as f32 / 24.0 * 0.55;
            push_mesh(by_mesh, m, base, [s, s, s], yaw0, white);
        }
        K_GRASS => {
            let s = 0.75 + ((h >> 7) % 25) as f32 / 24.0 * 0.6;
            push_mesh(by_mesh, M_GRASS, base, [s, s, s], yaw0, white);
        }
        K_FENCE => push_mesh(by_mesh, M_FENCE, base, [1.0, 1.0, 1.0], yaw0, white),
        K_CHAR => {
            let m = M_CHAR_BASE + (var as usize % CHAR_VARIANTS);
            let speed = (vel[0] * vel[0] + vel[2] * vel[2]).sqrt();
            let yaw = if speed > 0.15 {
                vel[0].atan2(vel[2])
            } else {
                yaw0
            };
            let s = 0.98 + ((h >> 9) % 13) as f32 / 12.0 * 0.10;
            let bob = if speed > 0.15 {
                0.05 * ((time as f32 * 7.5 + pos[0] * 0.7 + pos[2] * 0.5).sin().abs())
            } else {
                0.0
            };
            let p = [base[0], base[1] + bob, base[2]];
            push_mesh(by_mesh, m, p, [s, s, s], yaw, white);
        }
        _ => {}
    }
}

/// クライアント側の地形・空・水・雲と、受信スナップショットのエンティティモデル。
pub fn build_by_mesh(
    mesh_len: usize,
    snap: &MmoWorldSnap,
    frustum: &Frustum,
    time: f64,
) -> Vec<Vec<MeshInstance>> {
    let mut by_mesh: Vec<Vec<MeshInstance>> = vec![Vec::new(); mesh_len];
    if mesh_len >= M_COUNT {
        let id = MeshInstance::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        by_mesh[M_TERRAIN].push(id);
        by_mesh[M_WATER].push(id);
        by_mesh[M_SKY].push(id);
        by_mesh[M_SUN].push(id);
        // 雲（ゆっくり流れる）
        let cloud_bases: [([f32; 3], u32); 7] = [
            ([22.0, 92.0, -40.0], 1),
            ([74.0, 108.0, -90.0], 2),
            ([132.0, 96.0, -55.0], 3),
            ([178.0, 112.0, -110.0], 4),
            ([52.0, 120.0, 32.0], 5),
            ([116.0, 116.0, 40.0], 6),
            ([158.0, 124.0, 20.0], 7),
        ];
        for (ci, (b, seed)) in cloud_bases.iter().enumerate() {
            let drift = ((time * 0.8 + ci as f64 * 31.0) % 300.0 - 60.0) as f32;
            let cx = b[0] + drift * 0.25;
            let mut rng = Lcg(*seed as u64 * 9973 + 5);
            for k in 0..5 {
                let ox = (k as f32 - 2.0) * 11.0 + (rng.f() as f32 - 0.5) * 6.0;
                let oz = (rng.f() as f32 - 0.5) * 16.0;
                let oy = (rng.f() as f32 - 0.5) * 4.0;
                let sx = 12.0 + rng.f() as f32 * 10.0;
                let sy = 4.5 + rng.f() as f32 * 3.5;
                let sz = 8.0 + rng.f() as f32 * 7.0;
                let tint = 0.95 + rng.f() as f32 * 0.05;
                push_mesh(
                    &mut by_mesh,
                    M_CLOUD,
                    [cx + ox, b[1] + oy, b[2] + oz],
                    [sx, sy, sz],
                    0.0,
                    [tint, tint, tint * 1.02, 1.0],
                );
            }
        }
    }
    // チャンク外のクライアント専用の植生（手前の草原・山裾・丘）
    for a in ambient_decor() {
        let gy = world_h(a.x, a.z);
        let bound = if matches!(a.kind, K_TREE_BROAD | K_TREE_PINE) { 12.0 } else { 5.0 };
        if !frustum.sphere_visible(Vec3::new(a.x, gy + bound * 0.35, a.z), bound) {
            continue;
        }
        let base = [a.x, gy + 0.02, a.z];
        let yaw = ((a.yaw_q as f32) / 256.0) * TAU;
        let s = a.scale;
        let white = [1.0, 1.0, 1.0, 1.0];
        let hsh = (a.x * 73.1 + a.z * 41.7) as u32;
        match a.kind {
            K_TREE_BROAD => {
                let m = M_TREE_BROAD_A + (hsh as usize % 2);
                push_mesh(&mut by_mesh, m, base, [s, s, s], yaw, white);
            }
            K_TREE_PINE => {
                let m = M_TREE_PINE_A + (hsh as usize % 2);
                push_mesh(&mut by_mesh, m, base, [s, s, s], yaw, white);
            }
            K_ROCK => {
                let m = M_ROCK_A + (hsh as usize % 3);
                push_mesh(&mut by_mesh, m, base, [s * 1.1, s * 0.9, s], yaw, white);
            }
            K_BUSH => {
                let m = M_BUSH_A + (hsh as usize % 2);
                push_mesh(&mut by_mesh, m, base, [s, s, s], yaw, white);
            }
            K_GRASS => push_mesh(&mut by_mesh, M_GRASS, base, [s, s, s], yaw, white),
            _ => {}
        }
    }
    let n = snap.entities.len().min(snap.velocities.len());
    for i in 0..n {
        let (id, pos) = snap.entities[i];
        let vel = snap.velocities[i];
        let kind = id_kind(id);
        let bound = if matches!(kind, K_TOWER | K_SPIRE) { 16.0 } else { 11.0 };
        if !frustum.sphere_visible(Vec3::new(pos[0], pos[1] + bound * 0.4, pos[2]), bound) {
            continue;
        }
        emit_entity(&mut by_mesh, id, pos, vel, time);
    }
    by_mesh
}

// ===== オーバーレイ（HUD） =====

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
        egui::Id::new("mmo_real_labels"),
    ));
    for c in &snap.chunks {
        let tier = DeliveryTier::from_u8(c.tier).unwrap_or(DeliveryTier::Near);
        let cx = ((c.min_x + c.max_x) / 2.0) as f32;
        if let Some(q) = crate::room_project(
            vp,
            [cx, 0.4, 58.0],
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
        [VIEWPOINT[0] as f32, 0.6, VIEWPOINT[2] as f32],
        screen_w as f32,
        screen_h as f32,
        ppp,
    ) {
        let col = egui::Color32::from_rgb(255, 255, 255);
        painter.circle_stroke(q, 10.0, egui::Stroke::new(2.0_f32, col));
        painter.line_segment(
            [q + egui::vec2(-15.0, 0.0), q + egui::vec2(15.0, 0.0)],
            egui::Stroke::new(1.0_f32, col),
        );
        painter.line_segment(
            [q + egui::vec2(0.0, -15.0), q + egui::vec2(0.0, 15.0)],
            egui::Stroke::new(1.0_f32, col),
        );
        painter.text(
            q + egui::vec2(14.0, -12.0),
            egui::Align2::LEFT_BOTTOM,
            "視点",
            egui::FontId::proportional(16.0),
            col,
        );
    }

    let own = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("mmo_real_own"),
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

    egui::Window::new("MMO real world — リアルな世界とモデル表示")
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
                ui.label("描画 = 実 TCP クライアント受信スナップショットから生成");
                ui.label("地形=高さフィールド/滑らか法線/頂点色、空=グラデーションドーム、霧、暖色の太陽光");
                ui.label("モデル=切妻屋根の家・石塔・遺跡・広葉樹/松・岩・水晶・詳細な人物");
            }
            ui.label(format!("GPU: {gpu}"));
        });
}

// ===== 自動カメラツアー（撮影用） =====

const TOUR_KEYS: [[f32; 6]; 7] = [
    [90.0, 7.0, 30.0, -0.42, 0.31, 158.0],
    [70.0, 6.0, 30.0, -0.10, 0.29, 115.0],
    [30.0, 4.5, 30.0, 0.34, 0.24, 44.0],
    [33.0, 4.5, 30.0, -0.55, 0.25, 42.0],
    [92.0, 4.0, 33.0, 0.05, 0.23, 58.0],
    [142.0, 8.0, 27.0, 0.24, 0.22, 78.0],
    [90.0, 7.0, 28.0, 0.44, 0.36, 162.0],
];

fn catmull(p0: f32, p1: f32, p2: f32, p3: f32, u: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
}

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
    let pitch = v[4].clamp(0.06, 1.3);
    let dist = v[5].max(10.0);
    let cp = pitch.cos();
    let eye = target + Vec3::new(cp * yaw.sin(), pitch.sin(), cp * yaw.cos()) * dist;
    Camera {
        eye,
        target,
        up: Vec3::Y,
        fov_y_rad: 0.84,
        aspect,
        near: 0.1,
        far: 1400.0,
    }
}

fn cam_info(camera: &Camera) -> String {
    let dist = (camera.eye - camera.target).length();
    format!(
        "カメラ 注視点 ({:.0}, {:.0}, {:.0}) / 距離 {:.0}m / 高さ {:.0}",
        camera.target.x, camera.target.y, camera.target.z, dist, camera.eye.y
    )
}

// ===== 画面なし撮影 =====

pub fn run_capture_mmo_real(dir: &str, frames: usize) -> Result<(), Box<dyn std::error::Error>> {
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
        let mut r = OffscreenRenderer::new(cw, ch)
            .await
            .expect("offscreen renderer");
        r.set_realistic(true);
        r.upload_meshes(&mset);
        let egui_ctx = Renderer::egui_context();
        let tour = std::env::var("KRAPITION_MMO_TOUR")
            .map(|v| v == "1")
            .unwrap_or(false);
        let make_camera = |sway: f32| -> Camera {
            let target = Vec3::new(90.0, 7.0, 30.0);
            let eye = target + Vec3::new(sway.sin() * 150.0, 66.0, sway.cos() * 150.0);
            Camera {
                eye,
                target,
                up: Vec3::Y,
                fov_y_rad: 0.84,
                aspect: cw as f32 / ch as f32,
                near: 0.1,
                far: 1400.0,
            }
        };
        let snap = Arc::new(RwLock::new(MmoWorldSnap::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_mmo_real_thread(tick_rx, snap.clone(), stop.clone());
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
                make_camera((sim_time * 0.55).sin() as f32 * 0.14)
            };
            let cam_line = if tour { Some(cam_info(&camera)) } else { None };
            let frustum = Frustum::from_view_proj(camera.view_proj());
            let by_mesh = build_by_mesh(mset.len(), &s, &frustum, sim_time);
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

// ===== ブラウザ版アセット書き出し（KRAPITION_WEB_EXPORT） =====

fn emit_one(id: u128, pos: [f32; 3], vel: [f32; 3], time: f64) -> (usize, MeshInstance) {
    let mut by = vec![Vec::new(); M_COUNT];
    emit_entity(&mut by, id, pos, vel, time);
    for (mi, list) in by.iter().enumerate() {
        if let Some(inst) = list.first() {
            return (mi, *inst);
        }
    }
    panic!("emit_one: no instance");
}

fn inst_json(mesh: usize, inst: &MeshInstance) -> serde_json::Value {
    serde_json::json!({
        "mesh": mesh,
        "pos": [inst.pos[0], inst.pos[1], inst.pos[2]],
        "scale": [inst.scale[0], inst.scale[1], inst.scale[2]],
        "rot": [inst.rot[0], inst.rot[1], inst.rot[2], inst.rot[3]],
        "color": [inst.color[0], inst.color[1], inst.color[2], inst.color[3]],
    })
}

/// ブラウザ版（WebGL2）用に、メッシュの頂点バッファと配置・世界設定を書き出す。
pub fn export_web_assets(dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::json;
    std::fs::create_dir_all(dir)?;
    let mset = mesh_set();
    // meshes.bin: 全メッシュの頂点を連結（1 頂点 = pos3 + normal3 + color4 = 10 f32）
    let mut bin: Vec<u8> = Vec::new();
    let mut mesh_counts: Vec<usize> = Vec::with_capacity(mset.meshes.len());
    for m in &mset.meshes {
        mesh_counts.push(m.vertices.len());
        for v in &m.vertices {
            let vals = [
                v.position[0],
                v.position[1],
                v.position[2],
                v.normal[0],
                v.normal[1],
                v.normal[2],
                v.color[0],
                v.color[1],
                v.color[2],
                v.color[3],
            ];
            for f in vals {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
    std::fs::write(format!("{dir}/meshes.bin"), &bin)?;

    let mesh_names: Vec<&str> = vec![
        "terrain", "water", "sky", "sun", "cloud", "house_a", "house_b", "house_c", "tower",
        "spire", "ruin_wall", "ruin_column", "well", "stall", "dock", "tree_broad_a",
        "tree_broad_b", "tree_pine_a", "tree_pine_b", "rock_a", "rock_b", "rock_c",
        "crystal_a", "crystal_b", "crystal_c", "lantern", "bush_a", "bush_b", "grass", "fence",
        "char_0", "char_1", "char_2", "char_3", "char_4", "char_5",
    ];
    assert_eq!(mesh_names.len(), mset.meshes.len());

    let mut chunks_json = Vec::new();
    let mut statics_json = serde_json::Map::new();
    let mut moving_json = serde_json::Map::new();
    for &chunk in &CHUNKS {
        let b = bounds_of(chunk);
        let ib = inner_bounds(chunk);
        let dist = distance_to_bounds(VIEWPOINT, &b);
        let tier = tier_for_distance(dist);
        chunks_json.push(json!({
            "id": chunk,
            "owner": if owner_is_a(chunk) { 0 } else { 1 },
            "min": [b.min[0], b.min[1], b.min[2]],
            "max": [b.max[0], b.max[1], b.max[2]],
            "innerMin": [ib.min[0], ib.min[1], ib.min[2]],
            "innerMax": [ib.max[0], ib.max[1], ib.max[2]],
            "distance": dist,
            "tier": tier as u8,
        }));

        let mut seq = 0u64;
        let mut statics = Vec::new();
        for p in placements(chunk) {
            let id = make_id(chunk, seq, p.kind, p.yaw_q);
            let (mesh, inst) = emit_one(id, [p.x, 0.0, p.z], [0.0; 3], 0.0);
            statics.push(inst_json(mesh, &inst));
            seq += 1;
        }
        for (x, z, yaw_q) in static_chars(chunk) {
            let id = make_id(chunk, seq, K_CHAR, yaw_q);
            let (mesh, inst) = emit_one(id, [x, 0.0, z], [0.0; 3], 0.0);
            statics.push(inst_json(mesh, &inst));
            seq += 1;
        }
        statics_json.insert(chunk.to_string(), json!(statics));

        // 歩くキャラクター（サーバ側の初期配置と同じ乱数・順序）
        let mut rng = Lcg(0x5245_414C_0000_0001u64 ^ chunk.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let n_chars = match chunk {
            C1 => 7,
            C2 => 6,
            _ => 5,
        };
        let (xmin, xmax, zmin, zmax) = match chunk {
            C1 => (10.0f64, 50.0f64, 14.0f64, 50.0f64),
            C2 => (64.0f64, 92.0f64, 10.0f64, 50.0f64),
            _ => (126.0f64, 172.0f64, 24.0f64, 50.0f64),
        };
        let mut movings = Vec::new();
        for _ in 0..n_chars {
            let x = rng.range(xmin, xmax) as f32;
            let z = rng.range(zmin, zmax) as f32;
            let ang = rng.range(0.0, std::f64::consts::TAU);
            let speed = rng.range(2.6, 4.4);
            let vel = [
                (ang.cos() * speed) as f32,
                0.0,
                (ang.sin() * speed) as f32,
            ];
            let id = make_id(chunk, seq, K_CHAR, 0);
            let (mesh, inst) = emit_one(id, [x, world_h(x, z), z], vel, 0.0);
            movings.push(json!({
                "mesh": mesh,
                "x": x,
                "baseY": world_h(x, z) + 0.02,
                "z": z,
                "vx": vel[0],
                "vz": vel[2],
                "scale": [inst.scale[0], inst.scale[1], inst.scale[2]],
                "color": [inst.color[0], inst.color[1], inst.color[2], inst.color[3]],
            }));
            seq += 1;
        }
        moving_json.insert(chunk.to_string(), json!(movings));
    }

    // クライアント専用の周囲植生
    let mut ambient = Vec::new();
    for a in ambient_decor() {
        let gy = world_h(a.x, a.z);
        let base = [a.x, gy + 0.02, a.z];
        let yaw = ((a.yaw_q as f32) / 256.0) * TAU;
        let s = a.scale;
        let hsh = (a.x * 73.1 + a.z * 41.7) as u32;
        let (mesh, scale) = match a.kind {
            K_TREE_BROAD => (
                M_TREE_BROAD_A + (hsh as usize % 2),
                [s, s, s],
            ),
            K_TREE_PINE => (M_TREE_PINE_A + (hsh as usize % 2), [s, s, s]),
            K_ROCK => (M_ROCK_A + (hsh as usize % 3), [s * 1.1, s * 0.9, s]),
            K_BUSH => (M_BUSH_A + (hsh as usize % 2), [s, s, s]),
            K_GRASS => (M_GRASS, [s, s, s]),
            _ => continue,
        };
        let mut inst = MeshInstance::new(base, scale, [1.0, 1.0, 1.0, 1.0]);
        inst.rot = yaw_quat(yaw);
        ambient.push(inst_json(mesh, &inst));
    }

    // 雲（クラスタ中心とパフの局部オフセット。流れは JS 側で計算）
    let cloud_bases: [([f32; 3], u32); 7] = [
        ([22.0, 92.0, -40.0], 1),
        ([74.0, 108.0, -90.0], 2),
        ([132.0, 96.0, -55.0], 3),
        ([178.0, 112.0, -110.0], 4),
        ([52.0, 120.0, 32.0], 5),
        ([116.0, 116.0, 40.0], 6),
        ([158.0, 124.0, 20.0], 7),
    ];
    let mut clouds = Vec::new();
    for (b, seed) in cloud_bases.iter() {
        let mut rng = Lcg(*seed as u64 * 9973 + 5);
        let mut puffs = Vec::new();
        for _ in 0..5 {
            let idx = puffs.len() as f32;
            let ox = (idx - 2.0) * 11.0 + (rng.f() as f32 - 0.5) * 6.0;
            let oz = (rng.f() as f32 - 0.5) * 16.0;
            let oy = (rng.f() as f32 - 0.5) * 4.0;
            let sx = 12.0 + rng.f() as f32 * 10.0;
            let sy = 4.5 + rng.f() as f32 * 3.5;
            let sz = 8.0 + rng.f() as f32 * 7.0;
            let tint = 0.95 + rng.f() as f32 * 0.05;
            puffs.push(json!({
                "o": [ox, oy, oz],
                "scale": [sx, sy, sz],
                "color": [tint, tint, tint * 1.02, 1.0],
            }));
        }
        clouds.push(json!({"center": [b[0], b[1], b[2]], "puffs": puffs}));
    }

    // 静的物体の当たり判定（ブラウザのプレイヤー移動・ローカル再現用）。
    // Rust 側の collide_chunk と同じインスタンス（emit_one）から作る。
    let mut colliders_json = serde_json::Map::new();
    for &chunk in &CHUNKS {
        let list: Vec<serde_json::Value> = chunk_colliders(chunk)
            .iter()
            .map(|c| match c.shape {
                Shape::Circle { r } => json!({
                    "t": "c",
                    "x": c.x,
                    "z": c.z,
                    "r": r,
                    "mat": c.mat_name,
                }),
                Shape::Box { hx, hz, yaw } => json!({
                    "t": "b",
                    "x": c.x,
                    "z": c.z,
                    "yaw": yaw,
                    "hx": hx,
                    "hz": hz,
                    "mat": c.mat_name,
                }),
            })
            .collect();
        colliders_json.insert(chunk.to_string(), json!(list));
    }

    let tour_keys: Vec<[f32; 6]> = TOUR_KEYS.to_vec();
    let world = json!({
        "version": 1,
        "viewpoint": [VIEWPOINT[0], VIEWPOINT[1], VIEWPOINT[2]],
        "chunkWidth": CHUNK_W,
        "chunks": chunks_json,
        "meshNames": mesh_names,
        "meshVertexCounts": mesh_counts,
        "alwaysDraw": [M_TERRAIN, M_WATER, M_SKY, M_SUN],
        "cloudMesh": M_CLOUD,
        "staticByChunk": statics_json,
        "movingByChunk": moving_json,
        "collidersByChunk": colliders_json,
        "materials": materials().iter().map(|(k, m)| {
            (k.clone(), json!({
                "hardness": m.hardness,
                "softness": m.softness,
                "flexibility": m.flexibility,
                "friction": m.friction,
            }))
        }).collect::<serde_json::Map<String, serde_json::Value>>(),
        "charShape": { "hx": CHAR_HX, "hz": CHAR_HZ },
        "ambient": ambient,
        "clouds": clouds,
        "tourKeys": tour_keys,
        "fog": {"start": 70.0, "end": 470.0, "strength": 0.78, "color": [0.68, 0.78, 0.89]},
    });
    let f = std::fs::File::create(format!("{dir}/world.json"))?;
    let mut w = std::io::BufWriter::new(f);
    serde_json::to_writer(&mut w, &world)?;
    use std::io::Write;
    w.write_all(b"\n")?;
    Ok(())
}

/// 対話ウィンドウ用にメッシュセットを返す。
pub fn mesh_set_public() -> MeshSet {
    mesh_set()
}

/// 対話ウィンドウ・ツアー両方のカメラヘルパ。
pub fn default_camera(aspect: f32) -> Camera {
    Camera {
        eye: Vec3::new(90.0, 72.0, 172.0),
        target: Vec3::new(90.0, 7.0, 30.0),
        up: Vec3::Y,
        fov_y_rad: 0.84,
        aspect,
        near: 0.1,
        far: 1400.0,
    }
}

/// 撮影でも対話でも使うカメラ情報文字列。
pub fn camera_info(camera: &Camera) -> String {
    cam_info(camera)
}

// ===== ブラウザ参加用 WebSocket ブリッジ（KRAPITION_WEB_BRIDGE=<port>） =====
//
// プロセス内に MMO リアルワールドの 2 ノードクラスタを建てて動かし、
// WebSocket で接続してきたブラウザを「実クライアント」として参加させる。
// - 接続ごとに固有のクライアント ID を払い出し、両ノードへ Viewpoint を送る。
//   視点はブラウザから受信したカメラ注視点で、ノードはこれで near/mid/far を
//   判定してスナップショットを間引く（ユーザーごとに配信が独立する）。
// - ノードからの ClientSnapshot はエンティティ ID → モデルインスタンス
//   （`export_web_assets` と同じ emit_one 写像）に変換して JSON で返す。
//   静的エンティティはチャンクごとに初回 `full` で送り、以後は動いている
//   エンティティ（速度 ≠ 0）だけを 15Hz の `tick` で送る。
// - `/healthz` は k8s のプローブ用に 200 を返す。

static BRIDGE_CLIENT_SEQ: AtomicU64 = AtomicU64::new(1);

fn bridge_next_client() -> (NodeId, u64) {
    let n = BRIDGE_CLIENT_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut bytes = [0xCCu8; 32];
    bytes[24..].copy_from_slice(&n.to_be_bytes());
    (NodeId(bytes), n)
}

fn bridge_find_head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

async fn bridge_send_viewpoint(
    wa: &mut tokio::net::tcp::OwnedWriteHalf,
    wb: &mut tokio::net::tcp::OwnedWriteHalf,
    client: NodeId,
    pos: [f64; 3],
) {
    let msg = Message::Viewpoint {
        source: client.0,
        payload: ViewpointPayload { position: pos },
    };
    let _ = krapition_cluster::transport::write_message(wa, client.0, 0, 0, &msg).await;
    let _ = krapition_cluster::transport::write_message(wb, client.0, 0, 0, &msg).await;
}

async fn bridge_conn(
    stream: tokio::net::TcpStream,
    a: Arc<Node>,
    b: Arc<Node>,
    clients: Arc<AtomicUsize>,
    players: Arc<RwLock<HashMap<u64, ClientPlayer>>>,
) {
    use futures_util::{SinkExt as _, StreamExt as _};
    use tokio::io::AsyncWriteExt as _;
    use tokio_tungstenite::tungstenite::Message as WsMessage;

    // WebSocket Upgrade か /healthz かを peek で判別する（バイトは消費しない）
    let mut probe = [0u8; 4096];
    let mut seen = 0usize;
    let head_end = loop {
        let n = match stream.peek(&mut probe[seen..]).await {
            Ok(n) => n,
            Err(_) => return,
        };
        if n == seen {
            return; // EOF
        }
        seen = n;
        if let Some(pos) = bridge_find_head_end(&probe[..seen]) {
            break pos;
        }
        if seen == probe.len() {
            return;
        }
    };
    let head = String::from_utf8_lossy(&probe[..head_end]).to_ascii_lowercase();
    if head.starts_with("get /healthz") {
        let mut s = stream;
        let _ = s
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\
                  Connection: close\r\n\r\nok",
            )
            .await;
        return;
    }
    if !head.contains("upgrade: websocket") {
        return;
    }
    let ws = match tokio_tungstenite::accept_async(stream).await {
        Ok(ws) => ws,
        Err(e) => {
            println!("web bridge: handshake failed: {e}");
            return;
        }
    };

    let (client, cid) = bridge_next_client();
    let sa = match tokio::net::TcpStream::connect(a.addr()).await {
        Ok(s) => s,
        Err(e) => {
            println!("web bridge: node A connect failed: {e}");
            return;
        }
    };
    let sb = match tokio::net::TcpStream::connect(b.addr()).await {
        Ok(s) => s,
        Err(e) => {
            println!("web bridge: node B connect failed: {e}");
            return;
        }
    };
    let (ra, mut wa) = sa.into_split();
    let (rb, mut wb) = sb.into_split();
    bridge_send_viewpoint(&mut wa, &mut wb, client, VIEWPOINT).await;
    // 両ノードに視点が登録されるまで待つ（viewer の spawn スレッドと同じ）
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let ok = a.viewpoints().await.iter().any(|(id, _)| *id == client)
            && b.viewpoints().await.iter().any(|(id, _)| *id == client);
        if ok || Instant::now() > deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // ノード → このクライアントの受信状態（視点ごとに独立）
    let recv: Arc<RwLock<RecvState>> = Arc::new(RwLock::new(RecvState::default()));
    for mut half in [ra, rb] {
        let recv = recv.clone();
        tokio::spawn(async move {
            loop {
                match krapition_cluster::transport::read_message(&mut half).await {
                    Ok(Message::ClientSnapshot { payload, .. }) => apply_snapshot(&recv, payload),
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
        });
    }

    clients.fetch_add(1, Ordering::Relaxed);
    players.write().unwrap().insert(
        cid,
        ClientPlayer {
            id: cid,
            x: VIEWPOINT[0],
            z: VIEWPOINT[2],
            yaw: 0.0,
        },
    );
    let (mut sink, mut src) = ws.split();
    let hello = serde_json::json!({
        "type": "hello",
        "id": cid,
        "viewpoint": [VIEWPOINT[0], VIEWPOINT[1], VIEWPOINT[2]],
        "clients": clients.load(Ordering::Relaxed),
    });
    if sink.send(WsMessage::Text(hello.to_string())).await.is_err() {
        clients.fetch_sub(1, Ordering::Relaxed);
        players.write().unwrap().remove(&cid);
        return;
    }
    println!(
        "web bridge: client joined ({} connected)",
        clients.load(Ordering::Relaxed)
    );

    let mut tick = tokio::time::interval(Duration::from_millis(66));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut full_sent: std::collections::HashSet<u64> = std::collections::HashSet::new();
    loop {
        tokio::select! {
            maybe = src.next() => {
                match maybe {
                    Some(Ok(WsMessage::Text(text))) => {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                            if v.get("type").and_then(|t| t.as_str()) == Some("vp") {
                                let get = |i: usize| {
                                    v.get("pos").and_then(|p| p.get(i)).and_then(|x| x.as_f64())
                                };
                                if let (Some(px), Some(py), Some(pz)) = (get(0), get(1), get(2)) {
                                    let yaw = v.get("yaw").and_then(|y| y.as_f64()).unwrap_or(0.0);
                                    if let Some(p) = players.write().unwrap().get_mut(&cid) {
                                        p.x = px;
                                        p.z = pz;
                                        p.yaw = yaw;
                                    }
                                    bridge_send_viewpoint(&mut wa, &mut wb, client, [px, py, pz])
                                        .await;
                                }
                            }
                        }
                    }
                    Some(Ok(WsMessage::Ping(p))) => {
                        let _ = sink.send(WsMessage::Pong(p)).await;
                    }
                    Some(Ok(_)) => {}
                    _ => break,
                }
            }
            _ = tick.tick() => {
                // 初回 full: チャンクの静的エンティティ（速度 0）を全部送る
                let to_full: Vec<u64> = {
                    let st = recv.read().unwrap();
                    st.chunks
                        .keys()
                        .copied()
                        .filter(|c| !full_sent.contains(c))
                        .collect()
                };
                let mut broke = false;
                for chunk in to_full {
                    let msg = {
                        let st = recv.read().unwrap();
                        let Some(c) = st.chunks.get(&chunk) else {
                            continue;
                        };
                        let entities: Vec<serde_json::Value> = c
                            .entities
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &(id, pos))| {
                                let vel = c.velocities[i];
                                if vel.iter().any(|&v| v.abs() > 1e-6) {
                                    return None; // 動くものは tick で送るので full には入れない
                                }
                                let (mesh, inst) = emit_one(id, pos, vel, c.time);
                                Some(inst_json(mesh, &inst))
                            })
                            .collect();
                        serde_json::json!({
                            "type": "full",
                            "chunk": chunk,
                            "round": c.round,
                            "tier": c.tier,
                            "count": c.entities.len(),
                            "entities": entities,
                        })
                    };
                    full_sent.insert(chunk);
                    if sink.send(WsMessage::Text(msg.to_string())).await.is_err() {
                        broke = true;
                        break;
                    }
                }
                if broke {
                    break;
                }
                // 定期 tick: 動いているエンティティだけ（静的は full 済み）
                let msg = {
                    let st = recv.read().unwrap();
                    let mut chunks = serde_json::Map::new();
                    let mut max_round = 0u64;
                    let mut max_time = 0.0f64;
                    for (chunk, c) in st.chunks.iter() {
                        max_round = max_round.max(c.round);
                        max_time = max_time.max(c.time);
                        let mut moving = Vec::new();
                        for (i, &(id, pos)) in c.entities.iter().enumerate() {
                            let vel = c.velocities[i];
                            if !vel.iter().any(|&v| v.abs() > 1e-6) {
                                continue;
                            }
                            let (mesh, inst) = emit_one(id, pos, vel, c.time);
                            let mut v = inst_json(mesh, &inst);
                            // ブラウザ側で同一エンティティを追跡して補間するための ID
                            v["id"] = serde_json::json!(id.to_string());
                            moving.push(v);
                        }
                        chunks.insert(
                            chunk.to_string(),
                            serde_json::json!({
                                "round": c.round,
                                "tier": c.tier,
                                "time": c.time,
                                "recv": c.count,
                                "count": c.entities.len(),
                                "moving": moving,
                            }),
                        );
                    }
                    let player_list: Vec<serde_json::Value> = {
                        let map = players.read().unwrap();
                        let mut list: Vec<&ClientPlayer> = map.values().collect();
                        list.sort_by_key(|p| p.id);
                        list.iter()
                            .map(|p| serde_json::json!({
                                "id": p.id,
                                "x": p.x,
                                "z": p.z,
                                "yaw": p.yaw,
                            }))
                            .collect()
                    };
                    serde_json::json!({
                        "type": "tick",
                        "round": max_round,
                        "time": max_time,
                        "clients": clients.load(Ordering::Relaxed),
                        "chunks": chunks,
                        "players": player_list,
                    })
                };
                if sink.send(WsMessage::Text(msg.to_string())).await.is_err() {
                    break;
                }
            }
        }
    }
    clients.fetch_sub(1, Ordering::Relaxed);
    players.write().unwrap().remove(&cid);
    println!(
        "web bridge: client left ({} connected)",
        clients.load(Ordering::Relaxed)
    );
}

/// ブラウザ参加用ブリッジを起動する。戻らない（プロセスがサーバになる）。
pub async fn run_web_bridge(port: u16) -> Result<(), Box<dyn std::error::Error>> {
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
        node.add_active_chunk(chunk, Chunk::new(w, [0.0; 3]), 1).await;
        node.set_bounds(chunk, bounds_of(chunk)).await;
    }
    // 表示前のウォームアップ配信（ラウンド 0..=3。viewer と同じ）
    for round in 0..=3u64 {
        let _ = a.deliver_client_snapshots(round).await;
        let _ = b.deliver_client_snapshots(round).await;
    }

    // 接続中クライアントのプレイヤー位置（NPC 物理の当たり判定・他プレイヤー表示用）
    let players: Arc<RwLock<HashMap<u64, ClientPlayer>>> =
        Arc::new(RwLock::new(HashMap::new()));
    // 共有ステッピングループ（60Hz・回転順で 3 チャンクをステップ → 配信）
    let a2 = a.clone();
    let b2 = b.clone();
    let players_sim = players.clone();
    tokio::spawn(async move {
        let mut wall = tokio::time::interval(Duration::from_millis(16));
        wall.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut t = 0.0f64;
        let mut step = 0usize;
        let mut round = 3u64;
        loop {
            wall.tick().await;
            t += DT;
            step += 1;
            round += 1;
            let n = CHUNKS.len();
            let off = step % n;
            let player_bodies: Vec<PlayerBody> = {
                let map = players_sim.read().unwrap();
                map.values()
                    .map(|p| PlayerBody { x: p.x, z: p.z, yaw: p.yaw })
                    .collect()
            };
            for k in 0..n {
                let c = CHUNKS[(off + k) % n];
                let node = if owner_is_a(c) { &a2 } else { &b2 };
                let _ = node.step_chunk_until(c, t).await;
                let ib = inner_bounds(c);
                let pb = &player_bodies;
                let _ = node
                    .with_world_mut(c, move |w| {
                        collide_chunk(w, ib, c, pb);
                    })
                    .await;
            }
            let _ = a2.deliver_client_snapshots(round).await;
            let _ = b2.deliver_client_snapshots(round).await;
        }
    });

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await?;
    println!("web bridge: listening on 0.0.0.0:{port} (ws://<host>:{port}/ws, /healthz)");
    let clients = Arc::new(AtomicUsize::new(0));
    loop {
        let (stream, _peer) = listener.accept().await?;
        tokio::spawn(bridge_conn(
            stream,
            a.clone(),
            b.clone(),
            clients.clone(),
            players.clone(),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MMO シーンの物理ステップで、動く人物が静的な物体や他の人物と
    /// 衝突して押し戻され、静的物体は動かないことを確認する。
    #[test]
    fn chunk_physics_resolves_object_collisions() {
        for chunk in CHUNKS {
            let mut w = build_chunk_world(chunk);
            let ib = inner_bounds(chunk);
            let init_pos = w.col_pos().to_vec();
            let init_inv = w.col_inv_mass().to_vec();
            let mut moving_contacts = 0usize;
            let mut max_pen = 0.0f64;
            let mut worst_desc = String::new();
            let colliders = chunk_colliders(chunk);
            for _ in 0..600 {
                w.integrate(DT, [0.0; 3]);
                {
                    let pos = w.col_pos();
                    let ids = w.col_ids();
                    for i in 0..w.slot_count() {
                        if init_inv[i] == 0.0 {
                            continue;
                        }
                        let sc = char_scale(ids[i].0);
                        let shape = Shape::Box { hx: CHAR_HX * sc, hz: CHAR_HZ * sc, yaw: 0.0 };
                        for c in colliders {
                            if shape_contact(shape, pos[i][0], pos[i][2], c.shape, c.x, c.z).is_some() {
                                moving_contacts += 1;
                            }
                        }
                        for j in (i + 1)..w.slot_count() {
                            if init_inv[j] == 0.0 {
                                continue;
                            }
                            let scj = char_scale(ids[j].0);
                            let shapej = Shape::Box { hx: CHAR_HX * scj, hz: CHAR_HZ * scj, yaw: 0.0 };
                            if shape_contact(shape, pos[i][0], pos[i][2], shapej, pos[j][0], pos[j][2]).is_some() {
                                moving_contacts += 1;
                            }
                        }
                    }
                }
                collide_chunk(&mut w, ib, chunk, &[]);
                let pos = w.col_pos();
                let alive = w.col_alive();
                let ids = w.col_ids();
                for i in 0..w.slot_count() {
                    if !alive[i] || init_inv[i] == 0.0 {
                        continue;
                    }
                    let vi = w.col_vel()[i];
                    let yawi = if (vi[0] as f64).hypot(vi[2] as f64) > 1e-4 {
                        (vi[0] as f64).atan2(vi[2] as f64)
                    } else { 0.0 };
                    let sc = char_scale(ids[i].0);
                    let shape = Shape::Box { hx: CHAR_HX * sc, hz: CHAR_HZ * sc, yaw: yawi };
                    for c in colliders {
                        if let Some((_, _, pen)) = shape_contact(shape, pos[i][0], pos[i][2], c.shape, c.x, c.z) {
                            if pen > max_pen {
                                max_pen = pen;
                                worst_desc = format!("static collider kind {} pos ({:.2},{:.2})", id_kind(ids[i].0), pos[i][0], pos[i][2]);
                            }
                        }
                    }
                    for j in (i + 1)..w.slot_count() {
                        if !alive[j] || init_inv[j] == 0.0 {
                            continue;
                        }
                        let vj = w.col_vel()[j];
                        let yawj = if (vj[0] as f64).hypot(vj[2] as f64) > 1e-4 {
                            (vj[0] as f64).atan2(vj[2] as f64)
                        } else { 0.0 };
                        let scj = char_scale(ids[j].0);
                        let shapej = Shape::Box { hx: CHAR_HX * scj, hz: CHAR_HZ * scj, yaw: yawj };
                        if let Some((_, _, pen)) = shape_contact(shape, pos[i][0], pos[i][2], shapej, pos[j][0], pos[j][2]) {
                            if pen > max_pen {
                                max_pen = pen;
                                worst_desc = format!("npc pair pos ({:.2},{:.2}) ({:.2},{:.2})", pos[i][0], pos[i][2], pos[j][0], pos[j][2]);
                            }
                        }
                    }
                }
            }
            assert!(
                moving_contacts > 0,
                "chunk {chunk}: 動く物体の衝突が発生しなかった"
            );
            assert!(
                max_pen < 0.1,
                "chunk {chunk}: めり込みが大きすぎる ({max_pen:.3}) worst={worst_desc}"
            );
            let pos = w.col_pos();
            for i in 0..w.slot_count() {
                if init_inv[i] == 0.0 {
                    let moved = ((pos[i][0] - init_pos[i][0]).powi(2)
                        + (pos[i][1] - init_pos[i][1]).powi(2)
                        + (pos[i][2] - init_pos[i][2]).powi(2))
                        .sqrt();
                    assert!(moved < 1e-9, "chunk {chunk}: 静的物体 {i} が動いた ({moved})");
                }
            }
        }
    }

    /// 衝突を繰り返しても運動エネルギーが保存され、人物が止まらないこと
    /// （60 秒 = 3600 ステップ、全チャンク）。
    #[test]
    fn chunk_physics_preserves_motion() {
        for chunk in CHUNKS {
            let mut w = build_chunk_world(chunk);
            let ib = inner_bounds(chunk);
            let inv = w.col_inv_mass().to_vec();
            let ke = |w: &World| -> f64 {
                let v = w.col_vel();
                (0..w.slot_count())
                    .filter(|&i| inv[i] > 0.0)
                    .map(|i| {
                        let s = (v[i][0] as f64).powi(2)
                            + (v[i][1] as f64).powi(2)
                            + (v[i][2] as f64).powi(2);
                        s
                    })
                    .sum()
            };
            let ke0 = ke(&w);
            let mut traj: Vec<Vec<[f64; 3]>> = vec![Vec::new(); w.slot_count()];
            for _ in 0..3600 {
                w.integrate(DT, [0.0; 3]);
                collide_chunk(&mut w, ib, chunk, &[]);
                for i in 0..w.slot_count() {
                    if inv[i] > 0.0 {
                        traj[i].push(w.col_pos()[i]);
                    }
                }
            }
            let ke1 = ke(&w);
            // 全員停止していないこと（マテリアルで減衰はするが最低速度クランプで
            // 2.0 m/s を保つため、KE が 0 に近づかない）
            let nd = inv.iter().filter(|&&i| i > 0.0).count() as f64;
            assert!(
                ke1 >= nd * 4.0 * 0.9,
                "chunk {chunk}: 運動エネルギーが減衰した ({ke0:.2} -> {ke1:.2})"
            );
            // 各人物が 5 秒ごとの全区間で歩き続けていること（途中で止まらない）
            for i in 0..w.slot_count() {
                if inv[i] == 0.0 {
                    continue;
                }
                let pts = &traj[i];
                let n = pts.len();
                for w0 in 0..12 {
                    let a = w0 * 300;
                    let mut path = 0.0;
                    for k in a + 1..a + 300 {
                        path += ((pts[k][0] - pts[k - 1][0]).powi(2)
                            + (pts[k][2] - pts[k - 1][2]).powi(2))
                            .sqrt();
                    }
                    let speed = path / (300.0 * DT);
                    assert!(
                        speed > 1.8,
                        "chunk {chunk}: 人物 slot {i} が {w0}0..{}秒で止まった (平均 {speed:.2} m/s)",
                        (w0 + 1) * 5
                    );
                }
            }
        }
    }
    /// キャラクターの当たり判定が描画メッシュの外形と一致していること。
    #[test]
    fn char_hitbox_matches_mesh_bounds() {
        let b = &mesh_xz_bounds()[M_CHAR_BASE];
        let hx = ((b.maxx - b.minx) * 0.5) as f64;
        let hz = ((b.maxz - b.minz) * 0.5) as f64;
        assert!((hx - CHAR_HX).abs() < 1e-3, "hx mesh={hx} const={CHAR_HX}");
        assert!((hz - CHAR_HZ).abs() < 1e-3, "hz mesh={hz} const={CHAR_HZ}");
    }

    /// 動く NPC がプレイヤーの当たり判定（キャラクターと同じ OBB）と衝突し、
    /// めり込まずに押し返されること。
    #[test]
    fn chunk_physics_npc_collides_with_player_body() {
        for chunk in CHUNKS {
            let mut w = build_chunk_world(chunk);
            let ib = inner_bounds(chunk);
            let inv = w.col_inv_mass().to_vec();
            let slot = (0..w.slot_count())
                .find(|&i| inv[i] > 0.0 && w.col_alive()[i])
                .expect("dynamic npc");
            w.integrate(DT, [0.0; 3]);
            let p = w.col_pos()[slot];
            let v = w.col_vel()[slot];
            let sp = (v[0] as f64).hypot(v[2] as f64);
            let yaw = (v[0] as f64).atan2(v[2] as f64);
            let dx = v[0] as f64 / sp;
            let dz = v[2] as f64 / sp;
            // 進行方向の少し先にプレイヤー（同じキャラクター OBB）を置く
            let player = PlayerBody {
                x: p[0] + dx * 0.6,
                z: p[2] + dz * 0.6,
                yaw,
            };
            let before = (v[0], v[2]);
            for _ in 0..20 {
                collide_chunk(&mut w, ib, chunk, &[player]);
            }
            let p2 = w.col_pos()[slot];
            let v2 = w.col_vel()[slot];
            let sp2 = (v2[0] as f64).hypot(v2[2] as f64);
            let yaw2 = if sp2 > 1e-4 { (v2[0] as f64).atan2(v2[2] as f64) } else { 0.0 };
            let sc = char_scale(w.col_ids()[slot].0);
            let npc_shape = Shape::Box { hx: CHAR_HX * sc, hz: CHAR_HZ * sc, yaw: yaw2 };
            let pl_shape = Shape::Box { hx: CHAR_HX, hz: CHAR_HZ, yaw: player.yaw };
            if let Some((_, _, pen)) = shape_contact(npc_shape, p2[0], p2[2], pl_shape, player.x, player.z) {
                assert!(pen < 0.05, "chunk {chunk}: NPC がプレイヤーにめり込んだ ({pen:.3})");
            }
            assert!(
                (v2[0] - before.0).abs() > 1e-3 || (v2[2] - before.1).abs() > 1e-3,
                "chunk {chunk}: NPC がプレイヤーと衝突して速度が変わらなかった"
            );
        }
    }

}
