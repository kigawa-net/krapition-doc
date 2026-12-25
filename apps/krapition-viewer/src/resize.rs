//! 動的リサイズ（チャンクの分割・統合）デモ: 2 チャンク / 2 ノード。
//!
//! 負荷均衡（担当変更）に続く第 2 段。v0.2 設計 §4 の「Chunk のサイズは動的。
//! 負荷に応じて分割・統合・移譲する。分割・統合にはヒステリシスとクールダウンを
//! 設ける」を実演する。
//!
//! 流れ:
//! 1. 起動: A=C1[0,90]、B=C2[90,180]（1 ノード 1 チャンク）
//! 2. ホットスポットが C1 の左寄りを加熱 → 最熱チャンクが他より `SPLIT_FACTOR` 倍重い
//!    → `split_chunk` で C1 を 2 つに分割（C1[0,45] + C3[45,90]、両方 A）
//! 3. 次の判定で `rebalance::decide` が軽い半分 C3 を B へ移譲（A=C1 のみ、B=C3+C2）
//! 4. ホットスポット終了 → 冷却 → `merge_candidate` が真 → C3 を C1 のノードへ寄せて
//!    `merge_chunks` で C1 に戻す（元の 2 チャンク構成に復帰）
//! 5. 同様に C2 側でも分割→移譲→冷却→統合
//!
//! 撮影: `KRAPITION_RESIZE=1 KRAPITION_CAPTURE=<dir> KRAPITION_CAPTURE_FRAMES=720`

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use glam::Vec3;
use krapition_cluster::rebalance::{
    LoadSample, ResizeCooldown, decide, merge_candidate, split_candidate,
};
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
/// 初期チャンクあたりの粒子数
const PER_CHUNK: usize = 4000;
const DT: f64 = 1.0 / 60.0;
/// 判定の間隔（tick）。30 = 1 秒（動画の 1 秒）
const DECIDE_EVERY: usize = 30;
/// 移譲の閾値（不均衡度 = 最熱ノード / 最冷ノード）。
/// 2 チャンクを 1 ノードずつ持つ均一な状態では比が約 1.0 なので低めでよい。
const MIGRATE_THRESHOLD: f32 = 1.6;
/// 分割の閾値: 最熱チャンクの 1 エンティティあたり負荷が他の平均のこの倍率以上で分割
const SPLIT_FACTOR: f32 = 1.6;
/// 統合の閾値（ヒステリシス）: 兄弟チャンクの 1 エンティティあたり負荷が
/// 他のチャンク平均のこの倍率以下になったら統合する
const MERGE_FACTOR: f32 = 1.25;
/// 分割・統合のクールダウン（4 秒）
const COOLDOWN_NS: u64 = 4_000_000_000;
const NANOS_PER_TICK: u64 = 1_000_000_000 / 30;
/// これ未満のエンティティ数・幅のチャンクは分割しない（細分化の歯止め）
const MIN_SPLIT_ENTITIES: usize = 2500;
const MIN_SPLIT_SPAN: f64 = 40.0;
/// ホットスポット区間（tick）。1.0s–7.0s と 10.0s–16.0s
const HOT1: (usize, usize) = (30, 210);
const HOT2: (usize, usize) = (300, 480);

// ===== 形状 =====

/// 初期チャンクの全面境界（C1: [0,90], C2: [90,180]）
fn bounds_of(chunk: u64) -> Bounds {
    let x0 = (chunk - 1) as f64 * 90.0;
    Bounds {
        min: [x0, 0.0, 0.0],
        max: [x0 + 90.0, 60.0, 60.0],
    }
}

/// 粒子を閉じ込める薄いスラブ（x はチャンク幅に追従、y/z は中央の薄い層）
const SLAB_Y: (f64, f64) = (6.0, 54.0);
const SLAB_Z: (f64, f64) = (24.0, 36.0);

fn slab_of(b: &Bounds) -> Bounds {
    Bounds {
        min: [b.min[0] + 2.0, SLAB_Y.0, SLAB_Z.0],
        max: [b.max[0] - 2.0, SLAB_Y.1, SLAB_Z.1],
    }
}

fn union(a: Bounds, b: Bounds) -> Bounds {
    Bounds {
        min: [
            a.min[0].min(b.min[0]),
            a.min[1].min(b.min[1]),
            a.min[2].min(b.min[2]),
        ],
        max: [
            a.max[0].max(b.max[0]),
            a.max[1].max(b.max[1]),
            a.max[2].max(b.max[2]),
        ],
    }
}

/// 2 つの境界が面で接しているか（隣接判定）。x 方向の帯なので x の突き合わせで足りる。
fn adjacent(a: &Bounds, b: &Bounds) -> bool {
    const EPS: f64 = 1e-6;
    (a.max[0] - b.min[0]).abs() < EPS || (b.max[0] - a.min[0]).abs() < EPS
}

fn hotspot_at(step: usize) -> Option<[f64; 3]> {
    if (HOT1.0..HOT1.1).contains(&step) {
        Some([20.0, 30.0, 30.0]) // C1 の左寄り
    } else if (HOT2.0..HOT2.1).contains(&step) {
        Some([160.0, 30.0, 30.0]) // C2 の右寄り
    } else {
        None
    }
}

// ===== スナップショット（スレッド → 描画） =====

#[derive(Clone)]
pub struct ChunkHud {
    pub id: u64,
    /// 0 = A（橙） / 1 = B（青）
    pub owner: u8,
    pub entities: usize,
    pub work_ns: u64,
    pub min_x: f64,
    pub max_x: f64,
}

#[derive(Default, Clone)]
pub struct ResizeSnap {
    pub a: Vec<[f32; 3]>,
    pub b: Vec<[f32; 3]>,
    pub step: usize,
    pub chunks: Vec<ChunkHud>,
    pub imbalance: f32,
    pub phase: String,
    pub last_action: String,
    pub splits: usize,
    pub merges: usize,
    pub migrations: usize,
}

// ===== ホットスポット =====

/// 半径 R 以内の粒子を中心へ引き寄せる（速度上限つき）。
/// 粒子が 1 箇所に集中し、そのチャンクの接触解法の負荷が上がる。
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

/// 現在の所有関係で不均衡度（最熱ノード / 最冷ノード）を計算する。
/// サンプルの owner は取得時点なので、現在の `owners` で読み替える。
fn imbalance_with(
    samples: &[LoadSample],
    owners: &HashMap<u64, NodeId>,
    id_a: NodeId,
    id_b: NodeId,
) -> f32 {
    let (mut ta, mut tb) = (0u64, 0u64);
    for s in samples {
        let Some(&o) = owners.get(&s.chunk) else {
            continue;
        };
        if o == id_a {
            ta += s.work_ns;
        } else if o == id_b {
            tb += s.work_ns;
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

// ===== 隣接の張り直し =====

/// topology（bounds）から全チャンクの隣接リストを作り直す。
/// 消えたチャンクの項目は両ノードから除去する。
async fn wire(
    a: &Node,
    b: &Node,
    owners: &HashMap<u64, NodeId>,
    bounds: &HashMap<u64, Bounds>,
    all_ids: &[u64],
) {
    for &c in all_ids {
        let Some(&owner) = owners.get(&c) else {
            a.set_neighbors(c, Vec::new()).await;
            b.set_neighbors(c, Vec::new()).await;
            continue;
        };
        let list: Vec<Neighbor> = all_ids
            .iter()
            .filter(|&&o| o != c && owners.contains_key(&o))
            .filter(|&&o| adjacent(&bounds[&c], &bounds[&o]))
            .map(|&o| Neighbor {
                chunk: o,
                owner: owners[&o],
                bounds: bounds[&o],
            })
            .collect();
        if owner == a.my_id() {
            a.set_neighbors(c, list).await;
        } else {
            b.set_neighbors(c, list).await;
        }
    }
}

// ===== メインスレッド =====

/// 2 チャンク / 2 ノードの動的リサイズを動かし、スナップショットへ書き続ける。
pub fn spawn_resize_thread(
    tick_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
    snap: Arc<RwLock<ResizeSnap>>,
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

            // 初期状態: A = C1[0,90]、B = C2[90,180]
            let mut owners: HashMap<u64, NodeId> = HashMap::from([(C1, id_a), (C2, id_b)]);
            let mut bounds: HashMap<u64, Bounds> =
                HashMap::from([(C1, bounds_of(C1)), (C2, bounds_of(C2))]);
            let mut all_ids: Vec<u64> = vec![C1, C2];
            // 分割で生まれた兄弟 (keep, absorb)。統合の候補になる。
            let mut pairs: Vec<(u64, u64)> = Vec::new();
            let mut next_id: u64 = 3;
            let mut cooldown = ResizeCooldown::new(COOLDOWN_NS);
            let mut splits = 0usize;
            let mut merges = 0usize;
            let mut migrations = 0usize;

            for c in [C1, C2] {
                let bnd = bounds[&c];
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
                let node = if owners[&c] == id_a { &a } else { &b };
                node.add_active_chunk(c, Chunk::new(w, [0.0, 0.0, 0.0]), 1)
                    .await;
                node.set_bounds(c, bnd).await;
            }
            wire(&a, &b, &owners, &bounds, &all_ids).await;

            let mut tick_rx = tick_rx;
            let mut t = 0.0f64;
            let mut step = 0usize;
            let mut last_work: HashMap<u64, u64> = HashMap::new();
            // 負荷の指数移動平均（ノイズ対策）。判定と HUD はこの値を使う。
            let mut ema: HashMap<u64, u64> = HashMap::new();
            // step15 の分（判定には使わない。step30 で加算して30ステップ窓にする）
            let mut pending: HashMap<u64, u64> = HashMap::new();
            let mut imbalance = 1.0f32;
            let mut last_action = String::new();

            loop {
                if tick_rx.recv().await.is_none() || stop.load(Ordering::Relaxed) {
                    break;
                }
                t += DT;
                step += 1;
                let hotspot = hotspot_at(step);

                // 存在するチャンクを step → 物理（ホットスポット + 接触）→ 同期
                let live_ids: Vec<u64> = all_ids
                    .iter()
                    .copied()
                    .filter(|c| owners.contains_key(c))
                    .collect();
                // 先頭のチャンクだけが起動/キャッシュの冷たさを払う偏りを消すため、
                // 処理順を tick ごとに回す（負荷計測の公平性）。
                let n_live = live_ids.len();
                let off = if n_live > 0 { step % n_live } else { 0 };
                for k in 0..n_live {
                    let c = live_ids[(off + k) % n_live];
                    let owner = owners[&c];
                    let node = if owner == id_a { &a } else { &b };
                    let _ = node.step_chunk_until(c, t).await;
                    let bnd = bounds[&c];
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

                // 負荷サンプルを取得してリサイズ／移譲を決める（DECIDE_EVERY ごと）。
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
                        for s in &samples {
                            pending.insert(s.chunk, s.work_ns);
                        }
                    }
                    let scale = if step == 15 { 2 } else { 1 };
                    let do_decide = step % DECIDE_EVERY == 0;
                    // 判定用の負荷は指数移動平均でならす（単一区間のノイズで
                    // 分割・統合が暴発しないように）。step15 は HUD 用のみ。
                    if do_decide {
                        ema.retain(|c, _| owners.contains_key(c));
                        for s in &mut samples {
                            let v = match ema.get(&s.chunk).copied() {
                                Some(prev) => (prev + s.work_ns) / 2,
                                None => s.work_ns,
                            };
                            ema.insert(s.chunk, v);
                            s.work_ns = v;
                        }
                    }
                    last_work = samples
                        .iter()
                        .map(|s| (s.chunk, s.work_ns * scale))
                        .collect();
                    imbalance = imbalance_with(&samples, &owners, id_a, id_b);
                    let now_ns = step as u64 * NANOS_PER_TICK;
                    if do_decide && std::env::var("KRAPITION_DIAG").is_ok() {
                        let mut parts: Vec<String> = samples
                            .iter()
                            .map(|s| {
                                format!(
                                    "C{}:{}({}ms/{}e)",
                                    s.chunk,
                                    node_label(&s.owner, &id_a),
                                    s.work_ns / 1_000_000,
                                    s.entities
                                )
                            })
                            .collect();
                        parts.sort();
                        eprintln!("[dec] step={step} imb={imbalance:.2} {}", parts.join(" "));
                    }
                    let mut acted = false;

                    if do_decide {
                        // 1) 統合: 冷却した兄弟チャンクを 1 つに戻す
                        let pair = pairs.iter().copied().find(|(keep, absorb)| {
                            owners.contains_key(keep)
                                && owners.contains_key(absorb)
                                && cooldown.allows(*keep, now_ns)
                                && cooldown.allows(*absorb, now_ns)
                                && merge_candidate(*keep, *absorb, &samples, MERGE_FACTOR)
                        });
                        if let Some((keep, absorb)) = pair {
                            // 統合先は「チャンク数が少ないノード」。同数なら負荷の低い方。
                            let ca = owners.values().filter(|o| **o == id_a).count();
                            let cb = owners.len() - ca;
                            let total = |id: NodeId| -> u64 {
                                samples
                                    .iter()
                                    .filter(|s| s.owner == id)
                                    .map(|s| s.work_ns)
                                    .sum()
                            };
                            let target = if ca < cb {
                                id_a
                            } else if cb < ca {
                                id_b
                            } else if total(id_a) <= total(id_b) {
                                id_a
                            } else {
                                id_b
                            };
                            // 別ノードにある兄弟を target へ寄せる
                            if owners[&keep] != owners[&absorb] {
                                let moving = if owners[&keep] == target { absorb } else { keep };
                                let src = if owners[&moving] == id_a { &a } else { &b };
                                if src.migrate_chunk_to(moving, target).await.unwrap_or(false) {
                                    owners.insert(moving, target);
                                }
                            }
                            if owners[&keep] == owners[&absorb] {
                                let node = if owners[&keep] == id_a { &a } else { &b };
                                if let Ok(rep) = node.merge_chunks(keep, absorb).await {
                                    let min_x = bounds[&keep].min[0].min(bounds[&absorb].min[0]);
                                    let max_x = bounds[&keep].max[0].max(bounds[&absorb].max[0]);
                                    bounds.insert(keep, union(bounds[&keep], bounds[&absorb]));
                                    bounds.remove(&absorb);
                                    owners.remove(&absorb);
                                    pairs.retain(|p| p.0 != keep && p.1 != absorb);
                                    cooldown.mark(&[keep], now_ns);
                                    wire(&a, &b, &owners, &bounds, &all_ids).await;
                                    merges += 1;
                                    last_action = format!(
                                        "統合: C{absorb} を C{keep} に統合（幅 {:.0}・{} e）",
                                        max_x - min_x,
                                        rep.entities
                                    );
                                    eprintln!(
                                        "[act] step={step} merge C{absorb}->C{keep} entities={}",
                                        rep.entities
                                    );
                                    acted = true;
                                }
                            }
                        }

                        // 2) 分割: 最熱チャンクが他より極端に重い → 中央で 2 つに割る
                        if !acted {
                            if let Some(hot) = split_candidate(&samples, SPLIT_FACTOR) {
                                if owners.contains_key(&hot) && cooldown.allows(hot, now_ns) {
                                    let bnd = bounds[&hot];
                                    let span_x = bnd.max[0] - bnd.min[0];
                                    let ents = samples
                                        .iter()
                                        .find(|s| s.chunk == hot)
                                        .map(|s| s.entities)
                                        .unwrap_or(0);
                                    if span_x >= MIN_SPLIT_SPAN && ents >= MIN_SPLIT_ENTITIES {
                                        let axis = 0usize;
                                        let coord = (bnd.min[axis] + bnd.max[axis]) / 2.0;
                                        let new_id = next_id;
                                        let owner = owners[&hot];
                                        let node = if owner == id_a { &a } else { &b };
                                        if node
                                            .split_chunk(hot, new_id, axis, coord)
                                            .await
                                            .is_ok()
                                        {
                                            next_id += 1;
                                            all_ids.push(new_id);
                                            let mut lo = bnd;
                                            lo.max[axis] = coord;
                                            let mut hi = bnd;
                                            hi.min[axis] = coord;
                                            bounds.insert(hot, lo);
                                            bounds.insert(new_id, hi);
                                            owners.insert(new_id, owner);
                                            pairs.push((hot, new_id));
                                            cooldown.mark(&[hot, new_id], now_ns);
                                            wire(&a, &b, &owners, &bounds, &all_ids).await;
                                            splits += 1;
                                            last_action = format!(
                                                "分割: C{hot} → C{hot} + C{new_id}（各幅 {:.0}・{} e）",
                                                span_x / 2.0,
                                                ents / 2
                                            );
                                            eprintln!(
                                                "[act] step={step} split C{hot} -> C{hot}+C{new_id} ents={ents} span={span_x}"
                                            );
                                            acted = true;
                                        }
                                    }
                                }
                            }
                        }

                        // 3) 移譲: 既存の負荷均衡（軽い方を冷側ノードへ）
                        if !acted {
                            if let Some((chunk, from, to)) = decide(&samples, MIGRATE_THRESHOLD) {
                                let src = if from == id_a { &a } else { &b };
                                if src.migrate_chunk_to(chunk, to).await.unwrap_or(false) {
                                    owners.insert(chunk, to);
                                    wire(&a, &b, &owners, &bounds, &all_ids).await;
                                    migrations += 1;
                                    last_action = format!(
                                        "移譲: C{chunk} を ノード{} → ノード{} へ",
                                        node_label(&from, &id_a),
                                        node_label(&to, &id_a),
                                    );
                                    eprintln!(
                                        "[act] step={step} migrate C{chunk} {}->{}",
                                        node_label(&from, &id_a),
                                        node_label(&to, &id_a)
                                    );
                                    acted = true;
                                }
                            }
                        }
                        if acted {
                            imbalance = imbalance_with(&samples, &owners, id_a, id_b);
                        }
                    }


                }
                // スナップショット（所有ノードごとに色分け）
                let phase = if step < HOT1.0 {
                    if splits == 0 {
                        "起動 — 2チャンクを 1ノードずつ担当（A=C1, B=C2）".to_string()
                    } else {
                        "均衡".to_string()
                    }
                } else if (HOT1.0..HOT1.1).contains(&step) {
                    let owner = node_label(&owners[&C1], &id_a);
                    format!("ホットスポット C1 — ノード{owner}の負荷が上昇")
                } else if step < HOT2.0 {
                    if splits > 0 && merges == 0 {
                        "冷却中 — 分割した兄弟チャンクを統合できるか判定中".to_string()
                    } else {
                        "均衡".to_string()
                    }
                } else if (HOT2.0..HOT2.1).contains(&step) {
                    let owner = node_label(&owners[&C2], &id_a);
                    format!("ホットスポット C2 — ノード{owner}の負荷が上昇")
                } else if merges >= 2 {
                    "均衡状態（分割と統合が一巡）".to_string()
                } else {
                    "冷却中".to_string()
                };

                let mut s = ResizeSnap {
                    step,
                    imbalance,
                    phase,
                    last_action: last_action.clone(),
                    splits,
                    merges,
                    migrations,
                    ..Default::default()
                };
                for &c in &all_ids {
                    let Some(&owner) = owners.get(&c) else {
                        continue;
                    };
                    let node = if owner == id_a { &a } else { &b };
                    let entities = match node.clone_world(c).await {
                        Some(w) => {
                            let pos = w.col_pos();
                            let alive = w.col_alive();
                            let mut n = 0usize;
                            for (i, al) in alive.iter().enumerate() {
                                if *al {
                                    let p = [
                                        pos[i][0] as f32,
                                        pos[i][1] as f32,
                                        pos[i][2] as f32,
                                    ];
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
                    let bnd = bounds[&c];
                    s.chunks.push(ChunkHud {
                        id: c,
                        owner: if owner == id_a { 0 } else { 1 },
                        entities,
                        work_ns: *last_work.get(&c).unwrap_or(&0),
                        min_x: bnd.min[0],
                        max_x: bnd.max[0],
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

/// 動的リサイズデモの撮影: KRAPITION_RESIZE=1 + KRAPITION_CAPTURE=<dir>。
pub fn run_capture_resize(dir: &str, frames: usize) -> Result<(), Box<dyn std::error::Error>> {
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
            eye: Vec3::new(90.0, 62.0, 155.0),
            target: Vec3::new(90.0, 52.0, 30.0),
            up: Vec3::Y,
            fov_y_rad: 0.81,
            aspect: cw as f32 / ch as f32,
            near: 0.1,
            far: 1200.0,
        };
        let snap = Arc::new(RwLock::new(ResizeSnap::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tick_tx, tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let handle = spawn_resize_thread(tick_rx, snap.clone(), stop.clone());
        let cap = std::fs::File::create(format!("{dir}/capture.bgra"))?;
        let mut file = std::io::BufWriter::new(cap);
        // egui は初回描画でウィンドウが出ず、2回目でテキストが揃う（フォント
        // アトラスの初回アップロードのため）。この2フレームは捨てる。
        const WARMUP: u64 = 2;
        let mut rendered = 0u64;
        let mut frames_done = 0u64;
        let mut sim_time = 0f64;
        // sim の起動と最初の 1 ステップを待ってから映像ループに入る（先頭の
        // 空フレームを混ぜず、フレーム N がステップ N+1 に対応するように）。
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
            let (sa, sb, step, chunks, imbalance, phase, last_action, splits, merges, migrations) = {
                let s = snap.read().unwrap();
                (
                    s.a.clone(),
                    s.b.clone(),
                    s.step,
                    s.chunks.clone(),
                    s.imbalance,
                    s.phase.clone(),
                    s.last_action.clone(),
                    s.splits,
                    s.merges,
                    s.migrations,
                )
            };
            let instances = pack_owner_instances(&sa, &sb, &camera, PER_CHUNK * 4, false, 1.0);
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
                // チャンク境界とラベルは背景レイヤ（HUD より下）
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Background,
                    egui::Id::new("resize_chunks"),
                ));
                let mut xs: Vec<f32> = chunks
                    .iter()
                    .flat_map(|c| [c.min_x as f32, c.max_x as f32])
                    .filter(|x| *x > 0.5 && *x < 179.5)
                    .collect();
                xs.sort_by(|a, b| a.total_cmp(b));
                xs.dedup_by(|a, b| (*a - *b).abs() < 0.01);
                for x in xs {
                    let p0 = crate::room_project(&vp, [x, 0.0, 30.0], cw as f32, ch as f32, ppp);
                    let p1 = crate::room_project(&vp, [x, 62.0, 30.0], cw as f32, ch as f32, ppp);
                    if let (Some(p0), Some(p1)) = (p0, p1) {
                        painter.line_segment(
                            [p0, p1],
                            egui::Stroke::new(2.0, egui::Color32::from_gray(165)),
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

                // 所有関係の要約（右上）
                let own = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Foreground,
                    egui::Id::new("resize_own"),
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

                egui::Window::new("Dynamic resize — 負荷に応じたチャンクの分割・統合")
                    .fixed_pos(egui::pos2(16.0, 16.0))
                    .show(ctx, |ui| {
                        ui.label(format!(
                            "chunks: {} / nodes: 2    step {step} / sim {:.2}s",
                            chunks.len(),
                            sim_time
                        ));
                        ui.separator();
                        let max_work = chunks.iter().map(|c| c.work_ns).max().unwrap_or(1).max(1);
                        for c in &chunks {
                            let owner = if c.owner == 0 { "A" } else { "B" };
                            let frac = c.work_ns as f32 / max_work as f32;
                            ui.horizontal(|ui| {
                                ui.label(format!("C{} [{owner}]", c.id));
                                ui.label(format!("幅{:.0}", c.max_x - c.min_x));
                                let bar_txt = if c.work_ns == 0 {
                                    "—".to_string()
                                } else {
                                    format!("{:.1} ms", c.work_ns as f32 / 1e6)
                                };
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .desired_width(150.0)
                                        .text(bar_txt),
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
                            "不均衡度（最熱/最冷）: {imb_txt}   移譲閾値 {MIGRATE_THRESHOLD} / 分割閾値 {SPLIT_FACTOR}倍"
                        ));
                        ui.label(format!("状態: {phase}"));
                        if !last_action.is_empty() {
                            ui.colored_label(egui::Color32::from_rgb(255, 210, 120), &last_action);
                        }
                        ui.label(format!(
                            "累計: 分割 {splits} / 統合 {merges} / 移譲 {migrations}"
                        ));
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
            // 次の sim tick を送ってから待機する（描画中は sim を止め、負荷計測が
            // 描画の CPU 使用と競合しないようにする）。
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
