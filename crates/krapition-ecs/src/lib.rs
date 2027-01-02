//! ECS storage for Krapition Phase 0.
//!
//! v0.2-design.md §6: data is ECS / SoA. The physics loop uses fixed-size
//! IDs and local indices, never URI strings.

use std::collections::HashMap;

/// Stable entity identifier (v0.1 §7.1: `EntityId(pub u128)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct EntityId(pub u128);

/// Position (f64) + orientation quaternion (f32), per v0.1 §7.1.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Transform {
    pub position: [f64; 3],
    pub rotation: [f32; 4],
}

/// Linear + angular velocity (f32), per v0.1 §7.1.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Velocity {
    pub linear: [f32; 3],
    pub angular: [f32; 3],
}

/// Mass and contact properties (v0.1 §7.1). Zero `inverse_mass` = static.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct RigidBody {
    pub inverse_mass: f32,
    pub friction: f32,
    pub restitution: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpawnError {
    Duplicate(EntityId),
}

impl std::fmt::Display for SpawnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpawnError::Duplicate(id) => write!(f, "duplicate entity {:?}", id.0),
        }
    }
}

impl std::error::Error for SpawnError {}

/// Structure-of-Arrays world: one column per attribute, indexed by slot.
/// Slots are densely packed via swap-remove; `EntityId -> slot` map stays valid.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct World {
    ids: Vec<EntityId>,
    index: HashMap<EntityId, usize>,
    pos: Vec<[f64; 3]>,
    rot: Vec<[f32; 4]>,
    vel: Vec<[f32; 3]>,
    ang: Vec<[f32; 3]>,
    inv_mass: Vec<f32>,
    restitution: Vec<f32>,
    radius: Vec<f32>,
    alive: Vec<bool>,
    /// 静的な箱（部屋の壁・家具・棚など）。ゲーム側が登録し、衝突だけを行う。
    // NOTE: no `skip_serializing_if` here (or on `bonds`). postcard is not
    // self-describing: a skipped trailing field leaves the decoder without an
    // end-of-struct marker and it fails with `DeserializeUnexpectedEnd`,
    // breaking every SnapshotData on the wire. See the regression test in
    // krapition-protocol (`snapshot_payload_roundtrips_with_empty_world`).
    #[serde(default)]
    static_boxes: Vec<StaticBox>,
    /// 距離拘束（ボンド）。球の集まりで好きな形の塊（ジェリー）を作る。
    /// **EntityId 基準**にすることで、handoff による despawn（swap_remove で
    /// スロットが詰まる）や領域移動があっても追従できる。
    // NOTE: no `skip_serializing_if` here (or on `bond_breaks`): postcard is
    // not self-describing — a skipped trailing field breaks SnapshotData
    // decode. See the NOTE on `static_boxes` above.
    #[serde(default)]
    bonds: Vec<Bond>,
    /// 破断したボンドの累計（HUD 表示・デモ用）。
    #[serde(default)]
    bond_breaks: usize,
    /// ボンドの速度更新に使うタイムステップ（既定 1/60）。
    #[serde(default = "default_bond_dt")]
    bond_dt: f64,
}

fn default_bond_dt() -> f64 {
    1.0 / 60.0
}

/// 距離拘束 1 本。`limit` は相対伸長の破断限界（|dist-rest| / rest）。
/// `f32::INFINITY` なら破断しない（図形ジェリー用）。城壁のように衝撃で
/// 崩れる構造には小さな limit を与える（弱いボンドから先に切れる）。
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Bond {
    pub a: EntityId,
    pub b: EntityId,
    pub rest: f32,
    pub limit: f32,
}

/// 静的な箱コライダー（家具・小物の受け皿）。ゲーム側で `add_static_box` する。
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StaticBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// 法線方向の反発（0..1）
    pub restitution: f32,
    /// 接触時の接線摩擦（0..1）
    pub friction: f32,
}

impl World {
    pub fn new() -> Self {
        let mut w = Self::default();
        // derive(Default) だと bond_dt が 0 になるので明示的に初期化する
        // （0 だと速度補正の 1/dt が無限大になり NaN になる）
        w.bond_dt = default_bond_dt();
        w
    }

    pub fn spawn(
        &mut self,
        id: EntityId,
        transform: Transform,
        velocity: Velocity,
        body: RigidBody,
        radius: f32,
    ) -> Result<(), SpawnError> {
        if self.index.contains_key(&id) {
            return Err(SpawnError::Duplicate(id));
        }
        let slot = self.ids.len();
        self.ids.push(id);
        self.index.insert(id, slot);
        self.pos.push(transform.position);
        self.rot.push(transform.rotation);
        self.vel.push(velocity.linear);
        self.ang.push(velocity.angular);
        self.inv_mass.push(body.inverse_mass);
        self.restitution.push(body.restitution);
        self.radius.push(radius);
        self.alive.push(true);
        Ok(())
    }

    pub fn despawn(&mut self, id: EntityId) -> bool {
        let Some(&slot) = self.index.get(&id) else {
            return false;
        };
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.pos.swap_remove(slot);
        self.rot.swap_remove(slot);
        self.vel.swap_remove(slot);
        self.ang.swap_remove(slot);
        self.inv_mass.swap_remove(slot);
        self.restitution.swap_remove(slot);
        self.radius.swap_remove(slot);
        self.alive.swap_remove(slot);
        self.index.remove(&id);
        if slot != last {
            let moved = self.ids[slot];
            self.index.insert(moved, slot);
        }
        true
    }

    /// 平面 `pos[axis] = coord` でエンティティを 2 つに分ける（動的チャンク分割の土台）。
    ///
    /// `coord` 以上側の生きているエンティティを新しい [`World`] に移して返す。
    /// `self` には `coord` 未満が残る。
    /// - 静的箱は両方の World に複製する（シーン形状はどちらのチャンクにも要る）
    /// - ボンドは両端が同じ側にあるものだけ残し、平面をまたぐものは切る
    ///   （戻り値の 2 番目 = 切った本数）
    pub fn split_by_plane(&mut self, axis: usize, coord: f64) -> (World, usize) {
        assert!(axis < 3, "axis must be 0..=2");
        let mut child = World::new();
        child.bond_dt = self.bond_dt;
        child.static_boxes = self.static_boxes.clone();

        // 移動対象を先に確定する（despawn は swap_remove でスロットを詰めるため）。
        let mut moving: Vec<(EntityId, Transform, Velocity, RigidBody, f32)> = Vec::new();
        for slot in 0..self.ids.len() {
            if self.alive[slot] && self.pos[slot][axis] >= coord {
                moving.push((
                    self.ids[slot],
                    Transform {
                        position: self.pos[slot],
                        rotation: self.rot[slot],
                    },
                    Velocity {
                        linear: self.vel[slot],
                        angular: self.ang[slot],
                    },
                    RigidBody {
                        inverse_mass: self.inv_mass[slot],
                        friction: 0.0,
                        restitution: self.restitution[slot],
                    },
                    self.radius[slot],
                ));
            }
        }
        let moved: std::collections::HashSet<EntityId> =
            moving.iter().map(|(id, ..)| *id).collect();
        for (id, transform, velocity, body, radius) in moving {
            child
                .spawn(id, transform, velocity, body, radius)
                .expect("split ids are unique");
            self.despawn(id);
        }

        // ボンド: 両端が同じ側のものだけ残す。またぐものは切る。
        let mut stay_bonds = Vec::new();
        let mut moved_bonds = Vec::new();
        let mut cut = 0usize;
        for b in self.bonds.drain(..) {
            match (moved.contains(&b.a), moved.contains(&b.b)) {
                (true, true) => moved_bonds.push(b),
                (false, false) => stay_bonds.push(b),
                _ => cut += 1,
            }
        }
        self.bonds = stay_bonds;
        child.bonds = moved_bonds;
        (child, cut)
    }

    /// 別の [`World`] の全エンティティ・ボンド・静的箱を取り込む（チャンク統合の土台）。
    /// 既に同じ ID があるエンティティはスキップする。戻り値は取り込んだエンティティ数。
    pub fn absorb(&mut self, other: &World) -> usize {
        let mut n = 0usize;
        for slot in 0..other.ids.len() {
            if !other.alive[slot] || self.index.contains_key(&other.ids[slot]) {
                continue;
            }
            let transform = Transform {
                position: other.pos[slot],
                rotation: other.rot[slot],
            };
            let velocity = Velocity {
                linear: other.vel[slot],
                angular: other.ang[slot],
            };
            let body = RigidBody {
                inverse_mass: other.inv_mass[slot],
                friction: 0.0,
                restitution: other.restitution[slot],
            };
            if self
                .spawn(other.ids[slot], transform, velocity, body, other.radius[slot])
                .is_ok()
            {
                n += 1;
            }
        }
        for b in &other.bonds {
            let known = self.bonds.iter().any(|x| x.a == b.a && x.b == b.b);
            if !known && self.index.contains_key(&b.a) && self.index.contains_key(&b.b) {
                self.bonds.push(*b);
            }
        }
        for sb in &other.static_boxes {
            let dup = self.static_boxes.iter().any(|x| {
                x.min == sb.min
                    && x.max == sb.max
                    && x.restitution == sb.restitution
                    && x.friction == sb.friction
            });
            if !dup {
                self.static_boxes.push(sb.clone());
            }
        }
        self.bond_breaks += other.bond_breaks;
        n
    }

    pub fn slot_of(&self, id: EntityId) -> Option<usize> {
        self.index.get(&id).copied()
    }

    /// EntityId の位置を直接置き換える（運動学的なグリップ＝手など）。
    /// 存在しないければ false。
    pub fn set_pos(&mut self, id: EntityId, p: [f64; 3]) -> bool {
        match self.index.get(&id) {
            Some(&s) if self.alive[s] => {
                self.pos[s] = p;
                true
            }
            _ => false,
        }
    }

    /// ボンドの速度更新に使う dt を設定する（既定 1/60）。
    pub fn set_bond_dt(&mut self, dt: f64) {
        if dt > 0.0 && dt.is_finite() {
            self.bond_dt = dt;
        }
    }

    pub fn slot_count(&self) -> usize {
        self.ids.len()
    }

    pub fn alive_count(&self) -> usize {
        self.alive.iter().filter(|&&a| a).count()
    }

    pub fn is_slot_alive(&self, slot: usize) -> bool {
        self.alive[slot]
    }

    pub fn id_at(&self, slot: usize) -> EntityId {
        self.ids[slot]
    }

    // Column accessors for the physics loop (SoA traversal).
    pub fn col_pos(&self) -> &[[f64; 3]] {
        &self.pos
    }

    pub fn col_pos_mut(&mut self) -> &mut [[f64; 3]] {
        &mut self.pos
    }
    pub fn col_vel(&self) -> &[[f32; 3]] {
        &self.vel
    }
    pub fn col_vel_mut(&mut self) -> &mut [[f32; 3]] {
        &mut self.vel
    }
    pub fn col_inv_mass(&self) -> &[f32] {
        &self.inv_mass
    }
    pub fn col_restitution(&self) -> &[f32] {
        &self.restitution
    }
    pub fn col_radius(&self) -> &[f32] {
        &self.radius
    }
    /// スロット順の EntityId 一覧（スナップショット構築で位置と突き合わせる）。
    pub fn col_ids(&self) -> &[EntityId] {
        &self.ids
    }

    pub fn col_alive(&self) -> &[bool] {
        &self.alive
    }

    /// Deterministic canonical bytes of the physical world state, used by
    /// `krapition-physics` state commitments (verifiable delivery).
    ///
    /// Alive entities are sorted by `EntityId` (slot order never affects
    /// the digest), dead slots are omitted, and static boxes / bonds are
    /// sorted too. Floating-point values are encoded by their bit patterns
    /// so two replicas of the same simulation hash identically.
    pub fn write_canonical(&self, out: &mut Vec<u8>) {
        fn put_f64(out: &mut Vec<u8>, v: f64) {
            out.extend_from_slice(&v.to_bits().to_be_bytes());
        }
        fn put_f32(out: &mut Vec<u8>, v: f32) {
            out.extend_from_slice(&v.to_bits().to_be_bytes());
        }
        let mut slots: Vec<usize> = (0..self.ids.len())
            .filter(|&s| self.alive[s])
            .collect();
        slots.sort_by_key(|&s| self.ids[s].0);
        out.extend_from_slice(&(slots.len() as u64).to_be_bytes());
        for s in slots {
            out.extend_from_slice(&self.ids[s].0.to_be_bytes());
            for v in self.pos[s] {
                put_f64(out, v);
            }
            for v in self.rot[s] {
                put_f32(out, v);
            }
            for v in self.vel[s] {
                put_f32(out, v);
            }
            for v in self.ang[s] {
                put_f32(out, v);
            }
            put_f32(out, self.inv_mass[s]);
            put_f32(out, self.restitution[s]);
            put_f32(out, self.radius[s]);
        }
        let mut boxes: Vec<Vec<u8>> = self
            .static_boxes
            .iter()
            .map(|b| {
                let mut v = Vec::with_capacity(56);
                for x in b.min {
                    put_f64(&mut v, x);
                }
                for x in b.max {
                    put_f64(&mut v, x);
                }
                put_f32(&mut v, b.restitution);
                put_f32(&mut v, b.friction);
                v
            })
            .collect();
        boxes.sort();
        out.extend_from_slice(&(boxes.len() as u64).to_be_bytes());
        for b in boxes {
            out.extend_from_slice(&b);
        }
        let mut bonds: Vec<[u8; 40]> = self
            .bonds
            .iter()
            .map(|b| {
                let mut v = [0u8; 40];
                v[0..16].copy_from_slice(&b.a.0.to_be_bytes());
                v[16..32].copy_from_slice(&b.b.0.to_be_bytes());
                v[32..36].copy_from_slice(&b.rest.to_bits().to_be_bytes());
                v[36..40].copy_from_slice(&b.limit.to_bits().to_be_bytes());
                v
            })
            .collect();
        bonds.sort();
        out.extend_from_slice(&(bonds.len() as u64).to_be_bytes());
        for b in bonds {
            out.extend_from_slice(&b);
        }
        put_f64(out, self.bond_dt);
        out.extend_from_slice(&(self.bond_breaks as u64).to_be_bytes());
    }

    pub fn inv_mass_at(&self, slot: usize) -> f32 {
        self.inv_mass[slot]
    }

    pub fn restitution_at(&self, slot: usize) -> f32 {
        self.restitution[slot]
    }

    /// One-sided impulse against an external (ghost) body: only this
    /// entity moves. Both sides compute the same impulse from shared
    /// inputs, so the outcome matches within float tolerance (v0.2 §5.1).
    /// `ext` carries the ghost's inverse mass, velocity and restitution.
    pub fn resolve_vs_external(
        &mut self,
        slot: usize,
        ext_inv_mass: f32,
        ext_vel: [f32; 3],
        ext_restitution: f32,
        normal: [f64; 3],
        penetration: f64,
    ) {
        if slot >= self.ids.len() || !self.alive[slot] {
            return;
        }
        let ima = self.inv_mass[slot] as f64;
        let imb = ext_inv_mass as f64;
        let total = ima + imb;
        if total <= 0.0 {
            return;
        }
        let rvx = self.vel[slot][0] as f64 - ext_vel[0] as f64;
        let rvy = self.vel[slot][1] as f64 - ext_vel[1] as f64;
        let rvz = self.vel[slot][2] as f64 - ext_vel[2] as f64;
        let vn = rvx * normal[0] + rvy * normal[1] + rvz * normal[2];
        if vn > 0.0 {
            let e = self.restitution[slot].min(ext_restitution) as f64;
            let jimp = (1.0 + e) * vn / total;
            self.vel[slot][0] = (self.vel[slot][0] as f64 - jimp * normal[0] * ima) as f32;
            self.vel[slot][1] = (self.vel[slot][1] as f64 - jimp * normal[1] * ima) as f32;
            self.vel[slot][2] = (self.vel[slot][2] as f64 - jimp * normal[2] * ima) as f32;
        }
        let corr = (penetration * 0.8) / total;
        self.pos[slot][0] -= normal[0] * corr * ima;
        self.pos[slot][1] -= normal[1] * corr * ima;
        self.pos[slot][2] -= normal[2] * corr * ima;
    }

    /// Semi-implicit Euler integration of all live entities:
    /// v += g·dt, then x += v_new·dt. Static entities still drift with
    /// their current velocity but ignore gravity.
    pub fn integrate(&mut self, dt: f64, gravity: [f64; 3]) {
        let (gx, gy, gz) = (gravity[0], gravity[1], gravity[2]);
        for i in 0..self.ids.len() {
            if !self.alive[i] {
                continue;
            }
            if self.inv_mass[i] != 0.0 {
                self.vel[i][0] = (self.vel[i][0] as f64 + gx * dt) as f32;
                self.vel[i][1] = (self.vel[i][1] as f64 + gy * dt) as f32;
                self.vel[i][2] = (self.vel[i][2] as f64 + gz * dt) as f32;
            }
            self.pos[i][0] += self.vel[i][0] as f64 * dt;
            self.pos[i][1] += self.vel[i][1] as f64 * dt;
            self.pos[i][2] += self.vel[i][2] as f64 * dt;
        }
    }

    /// Instantaneous impulse: v += impulse · inverse_mass. No-op for
    /// static or dead slots (caller checks liveness; double-guarded here).
    /// ゲーム統合用: 軸並びボックス（min..max）の内側へ全エンティティを拘束する。
    /// 床（y = min.1）は反発 `rest` と摩擦 `floor_friction`（0..1）を、
    /// 天井と壁は反発だけ適用する。戻り値は接触したエンティティ数。
    /// シーンの床・壁は物理コアではなくゲーム側が持つ（そのままゲーム統合に使える）。
    pub fn confine_box(
        &mut self,
        min: [f64; 3],
        max: [f64; 3],
        rest: f32,
        floor_friction: f32,
    ) -> usize {
        let mut hit = 0usize;
        for s in 0..self.pos.len() {
            // 静的物体（逆質量 0）は動かさない。大きなコライダー半径を持つ
            // 建物などを床・天井のクランプで動かしてしまわないため。
            if !self.alive[s] || self.inv_mass[s] == 0.0 {
                continue;
            }
            let r = self.radius[s] as f64;
            let p = &mut self.pos[s];
            let v = &mut self.vel[s];
            let mut touched = false;
            // 床（摩擦つき）
            if p[1] - r < min[1] {
                p[1] = min[1] + r;
                if v[1] < 0.0 {
                    v[1] = -v[1] * rest;
                }
                v[0] *= 1.0 - floor_friction;
                v[2] *= 1.0 - floor_friction;
                touched = true;
            }
            // 天井
            if p[1] + r > max[1] {
                p[1] = max[1] - r;
                if v[1] > 0.0 {
                    v[1] = -v[1] * rest;
                }
                touched = true;
            }
            // x 壁
            if p[0] - r < min[0] {
                p[0] = min[0] + r;
                if v[0] < 0.0 {
                    v[0] = -v[0] * rest;
                }
                touched = true;
            }
            if p[0] + r > max[0] {
                p[0] = max[0] - r;
                if v[0] > 0.0 {
                    v[0] = -v[0] * rest;
                }
                touched = true;
            }
            // z 壁
            if p[2] - r < min[2] {
                p[2] = min[2] + r;
                if v[2] < 0.0 {
                    v[2] = -v[2] * rest;
                }
                touched = true;
            }
            if p[2] + r > max[2] {
                p[2] = max[2] - r;
                if v[2] > 0.0 {
                    v[2] = -v[2] * rest;
                }
                touched = true;
            }
            if touched {
                hit += 1;
            }
        }
        hit
    }

    /// ゲーム統合用: 運動する固体球（プレイヤーの手・押し道具など）と粒子の衝突応答。
    /// 侵入していたら球面上へ押し出し、相対速度が近づき方向なら反射する。
    /// `center_vel` は球の移動速度（カーソルの移動を運動量として伝える）。
    pub fn collide_sphere(
        &mut self,
        center: [f64; 3],
        radius: f64,
        center_vel: [f32; 3],
        rest: f32,
    ) -> usize {
        let mut hit = 0usize;
        for s in 0..self.pos.len() {
            if !self.alive[s] {
                continue;
            }
            let pr = self.radius[s] as f64;
            let rr = radius + pr;
            let d = [
                self.pos[s][0] - center[0],
                self.pos[s][1] - center[1],
                self.pos[s][2] - center[2],
            ];
            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if d2 >= rr * rr || d2 < 1e-12 {
                continue;
            }
            let dist = d2.sqrt();
            let n = [(d[0] / dist) as f32, (d[1] / dist) as f32, (d[2] / dist) as f32];
            let pen = rr - dist;
            self.pos[s][0] += (n[0] as f64) * pen;
            self.pos[s][1] += (n[1] as f64) * pen;
            self.pos[s][2] += (n[2] as f64) * pen;
            let v = &mut self.vel[s];
            let rel = [
                v[0] - center_vel[0],
                v[1] - center_vel[1],
                v[2] - center_vel[2],
            ];
            let vn = rel[0] * n[0] + rel[1] * n[1] + rel[2] * n[2];
            if vn < 0.0 {
                let j = -(1.0 + rest) * vn;
                v[0] += n[0] * j;
                v[1] += n[1] * j;
                v[2] += n[2] * j;
            }
            hit += 1;
        }
        hit
    }

    /// ゲーム統合用: 中心から `radius`（+粒子半径）以内のエンティティを消す
    /// （サンドボックスの消しゴム）。戻り値は消した数。
    /// alive フラグを落とすだけなので、物理・描画ともに即座に消える。
    pub fn remove_radius(&mut self, center: [f64; 3], radius: f64) -> usize {
        let mut n = 0usize;
        for s in 0..self.pos.len() {
            if !self.alive[s] {
                continue;
            }
            let p = self.pos[s];
            let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
            let pr = self.radius[s] as f64;
            let rr = radius + pr;
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= rr * rr {
                self.alive[s] = false;
                n += 1;
            }
        }
        n
    }

    /// ゲーム統合用: 静的な箱（家具・棚・小物の受け皿）を登録する。
    pub fn add_static_box(&mut self, min: [f64; 3], max: [f64; 3], rest: f32, friction: f32) {
        self.static_boxes.push(StaticBox {
            min,
            max,
            restitution: rest,
            friction,
        });
    }

    /// 登録済みの静的箱一覧（描画側が家具を描くのに使う）。
    pub fn static_boxes(&self) -> &[StaticBox] {
        &self.static_boxes
    }

    /// ボンド（距離拘束）を追加する。EntityId 基準なので handoff や
    /// swap_remove があっても壊れない。破断しないボンド（図形ジェリー用）。
    pub fn add_bond(&mut self, id_a: EntityId, id_b: EntityId, rest: f32) {
        self.add_bond_limited(id_a, id_b, rest, f32::INFINITY);
    }

    /// 破断限界つきボンド。伸長が rest * limit を超えるとボンドが切れる
    /// （城壁など「衝撃で崩れる」構造用）。limit が小さいほど脆い。
    pub fn add_bond_limited(&mut self, id_a: EntityId, id_b: EntityId, rest: f32, limit: f32) {
        self.bonds.push(Bond { a: id_a, b: id_b, rest, limit });
    }

    /// ボンド数（デバッグ・表示用）。
    pub fn bond_count(&self) -> usize {
        self.bonds.len()
    }

    /// 全ボンドの仕様 (a, b, rest, limit) を取得する。
    /// 他ノードに同じ拘束を複製する（handoff 後も形が保つ）ときに使う。
    pub fn bond_specs(&self) -> Vec<(EntityId, EntityId, f32, f32)> {
        self.bonds
            .iter()
            .map(|b| (b.a, b.b, b.rest, b.limit))
            .collect()
    }

    /// 破断したボンドの累計。
    pub fn bond_breaks(&self) -> usize {
        self.bond_breaks
    }

    /// 距離拘束を緩和する（PBD 方式: inv_mass で重みづけした補正）。
    /// limit が有限のボンドは最初のパスで伸長を調べ、超えたら**破断**する。
    /// 死んでいるスロットのボンドは飛ばす。戻り値は処理したボンド数。
    pub fn solve_bonds(&mut self, iterations: usize) -> usize {
        // 破断判定: 有限 limit のボンドが1本でもあれば位置を検査して除去する
        if self.bonds.iter().any(|b| b.limit.is_finite()) {
            let bonds = std::mem::take(&mut self.bonds);
            let mut kept = Vec::with_capacity(bonds.len());
            for b in bonds {
                let mut broken = false;
                if b.limit.is_finite() {
                    if let (Some(sa), Some(sb)) =
                        (self.index.get(&b.a), self.index.get(&b.b))
                    {
                        let (sa, sb) = (*sa, *sb);
                        if self.alive[sa] && self.alive[sb] {
                            let pa = self.pos[sa];
                            let pb = self.pos[sb];
                            let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                            if dist > 0.0
                                && (dist - b.rest as f64).abs()
                                    > b.rest as f64 * b.limit as f64
                            {
                                broken = true;
                                self.bond_breaks += 1;
                            }
                        }
                    }
                }
                if !broken {
                    kept.push(b);
                }
            }
            self.bonds = kept;
        }
        // 位置補正を速度に反映するため、補正前の位置を控えておく（PBD の
        // 速度更新）。これがないと、ボンドで支えられた球の速度が重力のまま
        // 蓄積して「幽霊速度」になり、構造が時間経過で自壊する。
        let before = self.pos.clone();
        let mut solved = 0usize;
        for _ in 0..iterations {
            // EntityId → slot は都度解決する（swap_remove で slot は動くため）
            for b in &self.bonds {
                let (Some(sa), Some(sb)) =
                    (self.index.get(&b.a), self.index.get(&b.b))
                else {
                    continue; // 移籍中 / 未存在
                };
                let (a, c) = (*sa, *sb);
                if !self.alive[a] || !self.alive[c] {
                    continue;
                }
                let wa = self.inv_mass[a] as f64;
                let wb = self.inv_mass[c] as f64;
                let wsum = wa + wb;
                if wsum <= 0.0 {
                    continue;
                }
                let pa = self.pos[a];
                let pb = self.pos[c];
                let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if dist < 1e-6 {
                    continue;
                }
                let diff = (dist - b.rest as f64) / dist;
                let wa_w = wa / wsum;
                let wb_w = wb / wsum;
                self.pos[a] = [
                    pa[0] + d[0] * wa_w * diff,
                    pa[1] + d[1] * wa_w * diff,
                    pa[2] + d[2] * wa_w * diff,
                ];
                self.pos[c] = [
                    pb[0] - d[0] * wb_w * diff,
                    pb[1] - d[1] * wb_w * diff,
                    pb[2] - d[2] * wb_w * diff,
                ];
                solved += 1;
            }
        }
        // v += Δx / dt（この solve で動かした分だけ速度に加える）
        let inv_dt = if self.bond_dt > 0.0 && self.bond_dt.is_finite() {
            1.0 / self.bond_dt
        } else {
            60.0
        };
        for s in 0..self.pos.len() {
            if !self.alive[s] {
                continue;
            }
            let d = [
                self.pos[s][0] - before[s][0],
                self.pos[s][1] - before[s][1],
                self.pos[s][2] - before[s][2],
            ];
            if d[0] != 0.0 || d[1] != 0.0 || d[2] != 0.0 {
                self.vel[s][0] += (d[0] * inv_dt) as f32;
                self.vel[s][1] += (d[1] * inv_dt) as f32;
                self.vel[s][2] += (d[2] * inv_dt) as f32;
            }
        }
        solved
    }

    /// ゲーム統合用: 全エンティティと静的箱（家具）の衝突を解決する。
    /// 球 vs AABB: 最近接点への押し出し + 反発 + 接線摩擦。
    /// 戻り値は接触したエンティティ数。
    pub fn collide_static_boxes(&mut self) -> usize {
        if self.static_boxes.is_empty() {
            return 0;
        }
        let boxes = self.static_boxes.clone();
        let mut hit = 0usize;
        for s in 0..self.pos.len() {
            if !self.alive[s] {
                continue;
            }
            let pr = self.radius[s] as f64;
            for b in &boxes {
                let p = self.pos[s];
                // 箱の表面の最近接点
                let c = [
                    p[0].clamp(b.min[0], b.max[0]),
                    p[1].clamp(b.min[1], b.max[1]),
                    p[2].clamp(b.min[2], b.max[2]),
                ];
                let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let (n, pen) = if d2 > 1e-12 {
                    let dist = d2.sqrt();
                    if dist >= pr {
                        continue; // 非接触
                    }
                    (
                        [(d[0] / dist) as f32, (d[1] / dist) as f32, (d[2] / dist) as f32],
                        (pr - dist) as f32,
                    )
                } else {
                    // 球心が箱の内部: 最も薄い軸から押し出す
                    let mut axis = 0usize;
                    let mut pen_min = f64::MAX;
                    let mut sign = 1.0f64;
                    for a in 0..3 {
                        let to_min = p[a] - b.min[a];
                        let to_max = b.max[a] - p[a];
                        if to_min < pen_min {
                            pen_min = to_min;
                            axis = a;
                            sign = -1.0;
                        }
                        if to_max < pen_min {
                            pen_min = to_max;
                            axis = a;
                            sign = 1.0;
                        }
                    }
                    let mut n = [0.0f32; 3];
                    n[axis] = sign as f32;
                    (n, (pr + pen_min) as f32)
                };
                // 位置押し出し
                let pen = pen as f64;
                self.pos[s][0] += (n[0] as f64) * pen;
                self.pos[s][1] += (n[1] as f64) * pen;
                self.pos[s][2] += (n[2] as f64) * pen;
                // 速度応答
                let v = &mut self.vel[s];
                let vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
                if vn < 0.0 {
                    let j = -(1.0 + b.restitution) * vn;
                    v[0] += n[0] * j;
                    v[1] += n[1] * j;
                    v[2] += n[2] * j;
                }
                // 接線摩擦
                let vn2 = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
                let t = [
                    v[0] - n[0] * vn2,
                    v[1] - n[1] * vn2,
                    v[2] - n[2] * vn2,
                ];
                v[0] -= t[0] * b.friction;
                v[1] -= t[1] * b.friction;
                v[2] -= t[2] * b.friction;
                hit += 1;
            }
        }
        hit
    }

    pub fn apply_impulse(&mut self, slot: usize, impulse: [f32; 3]) {
        if slot < self.ids.len() && self.alive[slot] {
            let inv = self.inv_mass[slot];
            if inv != 0.0 {
                self.vel[slot][0] += impulse[0] * inv;
                self.vel[slot][1] += impulse[1] * inv;
                self.vel[slot][2] += impulse[2] * inv;
            }
        }
    }

    /// Impulse + split positional correction for one contact.
    /// `normal` points from A to B; bodies approach iff
    /// ((vA - vB) . normal) > 0. Static entities (`inverse_mass == 0`)
    /// are never moved.
    pub fn resolve_contact(&mut self, a: usize, b: usize, normal: [f64; 3], penetration: f64) {
        let ima = self.inv_mass[a] as f64;
        let imb = self.inv_mass[b] as f64;
        let total = ima + imb;
        if total <= 0.0 {
            return;
        }
        let rvx = self.vel[a][0] as f64 - self.vel[b][0] as f64;
        let rvy = self.vel[a][1] as f64 - self.vel[b][1] as f64;
        let rvz = self.vel[a][2] as f64 - self.vel[b][2] as f64;
        let vn = rvx * normal[0] + rvy * normal[1] + rvz * normal[2];
        if vn > 0.0 {
            let e = self.restitution[a].min(self.restitution[b]) as f64;
            let jimp = (1.0 + e) * vn / total;
            let (jx, jy, jz) = (jimp * normal[0], jimp * normal[1], jimp * normal[2]);
            self.vel[a][0] = (self.vel[a][0] as f64 - jx * ima) as f32;
            self.vel[a][1] = (self.vel[a][1] as f64 - jy * ima) as f32;
            self.vel[a][2] = (self.vel[a][2] as f64 - jz * ima) as f32;
            self.vel[b][0] = (self.vel[b][0] as f64 + jx * imb) as f32;
            self.vel[b][1] = (self.vel[b][1] as f64 + jy * imb) as f32;
            self.vel[b][2] = (self.vel[b][2] as f64 + jz * imb) as f32;
        }
        let corr = (penetration * 0.8) / total;
        self.pos[a][0] -= normal[0] * corr * ima;
        self.pos[a][1] -= normal[1] * corr * ima;
        self.pos[a][2] -= normal[2] * corr * ima;
        self.pos[b][0] += normal[0] * corr * imb;
        self.pos[b][1] += normal[1] * corr * imb;
        self.pos[b][2] += normal[2] * corr * imb;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(id: u128) -> (EntityId, Transform, Velocity, RigidBody) {
        (
            EntityId(id),
            Transform {
                position: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            Velocity {
                linear: [0.0; 3],
                angular: [0.0; 3],
            },
            RigidBody {
                inverse_mass: 1.0,
                friction: 0.0,
                restitution: 0.5,
            },
        )
    }

    #[test]
    fn spawn_and_lookup() {
        let mut w = World::new();
        let (id, t, v, b) = sample(7);
        w.spawn(id, t, v, b, 1.0).unwrap();
        assert_eq!(w.slot_of(id), Some(0));
        assert_eq!(w.alive_count(), 1);
    }

    #[test]
    fn duplicate_spawn_fails() {
        let mut w = World::new();
        let (id, t, v, b) = sample(7);
        w.spawn(id, t, v, b, 1.0).unwrap();
        assert_eq!(w.spawn(id, t, v, b, 1.0), Err(SpawnError::Duplicate(id)));
    }

    #[test]
    fn despawn_swap_keeps_index_valid() {
        let mut w = World::new();
        for id in 1..=3u128 {
            let (_, t, v, b) = sample(id);
            w.spawn(EntityId(id), t, v, b, 1.0).unwrap();
        }
        assert!(w.despawn(EntityId(1)));
        assert_eq!(w.slot_of(EntityId(1)), None);
        assert_eq!(w.alive_count(), 2);
        // Moved entity still resolves to a live slot with a valid id.
        let slot = w.slot_of(EntityId(3)).unwrap();
        assert!(w.is_slot_alive(slot));
        assert_eq!(w.id_at(slot), EntityId(3));
    }

    #[test]
    fn split_by_plane_partitions_and_preserves_state() {
        let mut w = World::new();
        for i in 1..=4u128 {
            let (id, mut t, mut v, b) = sample(i);
            t.position = [i as f64 * 10.0, 1.0, 2.0];
            v.linear = [i as f32, 0.0, 0.0];
            v.angular = [0.0, i as f32, 0.0];
            w.spawn(id, t, v, b, 0.5).unwrap();
        }
        w.add_static_box([0.0, 0.0, 0.0], [100.0, 5.0, 5.0], 0.5, 0.2);
        w.add_bond(EntityId(1), EntityId(2), 1.0);
        w.add_bond(EntityId(2), EntityId(3), 2.0); // 平面をまたぐ
        w.add_bond(EntityId(3), EntityId(4), 3.0);

        let (child, cut) = w.split_by_plane(0, 25.0); // 25 以上 → 3, 4 が移る
        assert_eq!(cut, 1, "またぐボンドは 1 本だけ");
        assert_eq!(w.alive_count(), 2);
        assert_eq!(child.alive_count(), 2);
        assert_eq!(w.bond_count(), 1);
        assert_eq!(child.bond_count(), 1);
        // 静的な箱は両方に複製される
        assert_eq!(w.static_boxes().len(), 1);
        assert_eq!(child.static_boxes().len(), 1);
        // 位置・速度・半径が保たれる
        let s3 = child.slot_of(EntityId(3)).unwrap();
        assert_eq!(child.col_pos()[s3], [30.0, 1.0, 2.0]);
        assert_eq!(child.col_vel()[s3], [3.0, 0.0, 0.0]);
        assert_eq!(child.col_radius()[s3], 0.5);
        assert_eq!(child.col_restitution()[s3], 0.5);
        // 元側は残った側だけ
        assert!(w.slot_of(EntityId(1)).is_some());
        assert_eq!(w.slot_of(EntityId(3)), None);
    }

    #[test]
    fn absorb_merges_split_back_and_dedups_boxes() {
        let mut w = World::new();
        for i in 1..=4u128 {
            let (id, mut t, _, b) = sample(i);
            t.position = [i as f64 * 10.0, 1.0, 2.0];
            w.spawn(id, t, Velocity { linear: [0.0; 3], angular: [0.0; 3] }, b, 0.5)
                .unwrap();
        }
        w.add_static_box([0.0; 3], [1.0; 3], 0.5, 0.1);
        w.add_bond(EntityId(1), EntityId(2), 1.0);
        w.add_bond(EntityId(3), EntityId(4), 2.0);

        let (child, _) = w.split_by_plane(0, 25.0);
        let n = w.absorb(&child);
        assert_eq!(n, 2);
        assert_eq!(w.alive_count(), 4);
        // 箱は複製されていたので重複追加されない
        assert_eq!(w.static_boxes().len(), 1);
        // ボンドは両側のものが揃う
        assert_eq!(w.bond_count(), 2);
        // 同じ child をもう一度吸収しても増えない（重複 ID はスキップ）
        assert_eq!(w.absorb(&child), 0);
        assert_eq!(w.alive_count(), 4);
    }
}

#[cfg(test)]
mod bond_tests {
    use super::*;

    fn ball(w: &mut World, id: u128, p: [f64; 3]) -> EntityId {
        let id = EntityId(id);
        w.spawn(
            id,
            Transform { position: p, rotation: [0.0; 4] },
            Velocity { linear: [0.0; 3], angular: [0.0; 3] },
            RigidBody { inverse_mass: 1.0, friction: 0.0, restitution: 0.0 },
            0.5,
        )
        .unwrap();
        id
    }

    /// 正方形のボンドで形が維持されるか（乱れを修正する検証）。
    #[test]
    fn bonds_hold_square() {
        let mut w = World::new();
        // 正方形の角に配置（少し乱す）
        let corners = [
            [-2.5, -2.5, 0.0],
            [2.5, -2.5, 0.0],
            [2.5, 2.5, 0.0],
            [-2.5, 2.5, 0.0],
        ];
        let ids: Vec<EntityId> = corners
            .iter()
            .enumerate()
            .map(|(i, p)| {
                ball(&mut w, 100 + i as u128, [p[0], p[1] + 0.3 * i as f64, p[2]])
            })
            .collect();
        let s = 5.0f32;
        w.add_bond(ids[0], ids[1], s);
        w.add_bond(ids[1], ids[2], s);
        w.add_bond(ids[2], ids[3], s);
        w.add_bond(ids[3], ids[0], s);
        // spawn 時に少し乱している（+0.3*i）ので、ボンドがそれを修正する
        for _ in 0..50 {
            w.solve_bonds(4);
        }
        let pos = w.col_pos();
        let d01 = dist(pos[0], pos[1]);
        let d12 = dist(pos[1], pos[2]);
        let d23 = dist(pos[2], pos[3]);
        let d03 = dist(pos[0], pos[3]);
        // すべての拘束距離が rest に戻っている
        assert!((d01 - 5.0).abs() < 0.5, "d01={d01}");
        assert!((d12 - 5.0).abs() < 0.5, "d12={d12}");
        assert!((d23 - 5.0).abs() < 0.5, "d23={d23}");
        assert!((d03 - 5.0).abs() < 0.5, "d03={d03}");
    }

    fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    }

    /// 死んだスロットのボンドはスキップされる（パニックしない）。
    #[test]
    fn bonds_skip_dead_slots() {
        let mut w = World::new();
        let a = ball(&mut w, 1, [0.0, 0.0, 0.0]);
        let b = ball(&mut w, 2, [1.0, 0.0, 0.0]);
        w.add_bond(a, b, 5.0);
        w.remove_radius([0.0, 0.0, 0.0], 1.0);
        let n = w.solve_bonds(3);
        assert_eq!(n, 0);
    }

    /// 伸長が限界を超えるとボンドが破断する（城壁崩壊の検証）。
    #[test]
    fn bonds_break_when_stretched() {
        let mut w = World::new();
        let a = ball(&mut w, 1, [0.0, 0.0, 0.0]);
        let b = ball(&mut w, 2, [8.0, 0.0, 0.0]); // rest 5.0 → 60% 伸長
        w.add_bond_limited(a, b, 5.0, 0.1); // 10% で切れる
        assert_eq!(w.bond_count(), 1);
        let n = w.solve_bonds(1);
        assert_eq!(w.bond_count(), 0, "限界を超えたボンドは破断する");
        assert_eq!(w.bond_breaks(), 1);
        assert_eq!(n, 0, "破断したボンドは解決されない");
        // 破断後は solve が何もしない
        assert_eq!(w.solve_bonds(4), 0);
        assert_eq!(w.bond_count(), 0);
    }

    /// 定格距離なら有限 limit のボンドも破断しない（城が立ったまま維持される）。
    #[test]
    fn limited_bond_survives_at_rest() {
        let mut w = World::new();
        let a = ball(&mut w, 1, [0.0, 0.0, 0.0]);
        let b = ball(&mut w, 2, [5.0, 0.0, 0.0]);
        w.add_bond_limited(a, b, 5.0, 0.1);
        for _ in 0..50 {
            w.solve_bonds(2);
        }
        assert_eq!(w.bond_count(), 1);
        assert_eq!(w.bond_breaks(), 0);
    }

    #[test]
    fn canonical_bytes_ignore_slot_order_and_dead_slots() {
        let mut a = World::new();
        let mut b = World::new();
        let mk = |id: EntityId, x: f64| (id, x);
        for (id, x) in [mk(EntityId(1), 1.0), mk(EntityId(2), 2.0)] {
            a.spawn(
                id,
                Transform { position: [x, 0.0, 0.0], rotation: [0.0; 4] },
                Velocity { linear: [0.0; 3], angular: [0.0; 3] },
                RigidBody { inverse_mass: 1.0, friction: 0.0, restitution: 0.0 },
                0.5,
            )
            .unwrap();
        }
        // Spawn in reverse, plus a dead entity that must be ignored.
        for (id, x) in [mk(EntityId(9), 9.0), mk(EntityId(2), 2.0), mk(EntityId(1), 1.0)] {
            b.spawn(
                id,
                Transform { position: [x, 0.0, 0.0], rotation: [0.0; 4] },
                Velocity { linear: [0.0; 3], angular: [0.0; 3] },
                RigidBody { inverse_mass: 1.0, friction: 0.0, restitution: 0.0 },
                0.5,
            )
            .unwrap();
        }
        b.despawn(EntityId(9));
        let (mut ca, mut cb) = (Vec::new(), Vec::new());
        a.write_canonical(&mut ca);
        b.write_canonical(&mut cb);
        assert_eq!(ca, cb);
        // Any physical change changes the bytes.
        a.set_pos(EntityId(2), [2.5, 0.0, 0.0]);
        let mut ca2 = Vec::new();
        a.write_canonical(&mut ca2);
        assert_ne!(ca2, ca);
    }

    /// 支えられた球の速度が重力で蓄積しない（PBD 速度補正の検証）。
    #[test]
    fn bonds_do_not_accumulate_phantom_velocity() {
        let mut w = World::new();
        // 固定アンカー（inv_mass 0）から1m下の球をボンドで吊るす
        let anchor = EntityId(1);
        w.spawn(
            anchor,
            Transform { position: [0.0, 5.0, 0.0], rotation: [0.0; 4] },
            Velocity { linear: [0.0; 3], angular: [0.0; 3] },
            RigidBody { inverse_mass: 0.0, friction: 0.0, restitution: 0.0 },
            0.5,
        )
        .unwrap();
        let b = ball(&mut w, 2, [0.0, 4.0, 0.0]);
        w.add_bond(anchor, b, 1.0);
        // 重力 + 積分 + ボンド解決を繰り返す（実行中のチックを模擬）
        for _ in 0..300 {
            w.integrate(1.0 / 60.0, [0.0, -9.81, 0.0]);
            w.solve_bonds(4);
        }
        let slot = w.slot_of(b).unwrap();
        let vy = w.col_vel()[slot][1];
        // 速度補正がなければ vy = -9.81/60 * 300 ≈ -49 まで蓄積する
        assert!(vy.abs() < 1.0, "幽霊速度が蓄積している vy={vy}");
        // 位置もアンカー下1m付近に保たれる
        let p = w.col_pos()[slot];
        assert!((p[1] - 4.0).abs() < 0.3, "位置が飛んだ {:?}", p[1]);
    }

}
