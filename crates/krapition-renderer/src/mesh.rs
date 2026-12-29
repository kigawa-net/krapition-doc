//! 3D メッシュ（OBJ）のロードとインスタンス描画のデータ側。
//!
//! OBJ は `v` / `f` のみを扱う最小パーサ（`vt`/`vn`/`usemtl` は無視、
//! `f` は扇形で三角形化、負インデックス対応）。法線は面法線を毎頂点に
//! 計算するフラットシェーディング（低ポリの見た目に合う）。
//!
//! 描画は wgpu のメッシュパイプライン（`gpu` / `offscreen`）が担う。
//! インスタンスは「平行移動 + 回転クォータニオン + 非一様スケール + 色」。

use bytemuck::{Pod, Zeroable};

/// 頂点（位置 + 法線 + 頂点色）。非インデックスの三角形リスト。
/// `color.a` は発光フラグ（1.0 = 通常のライティング、0.0 = 空・発光など
/// ライティングとフォグを掛けない）。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// 読み込んだメッシュ。`radius` は原点からの最遠距離（バウンディング用）。
#[derive(Debug, Clone)]
pub struct Mesh {
    pub vertices: Vec<MeshVertex>,
    pub radius: f32,
}

impl Mesh {
    /// OBJ テキストをパースする。
    pub fn from_obj(src: &str) -> Mesh {
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut vertices: Vec<MeshVertex> = Vec::new();
        let mut radius = 0.0f32;
        for line in src.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("v ") {
                let mut it = rest.split_whitespace();
                let x: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                positions.push([x, y, z]);
                radius = radius.max((x * x + y * y + z * z).sqrt());
            } else if let Some(rest) = line.strip_prefix("f ") {
                // 面の頂点参照を收集（"1" / "1/2" / "1//3" / "1/2/3"、負は末尾から）
                let idx: Vec<i64> = rest
                    .split_whitespace()
                    .map(|tok| {
                        let n = tok.split('/').next().unwrap_or("0");
                        let v: i64 = n.parse().unwrap_or(0);
                        if v < 0 {
                            positions.len() as i64 + v
                        } else {
                            v - 1
                        }
                    })
                    .filter(|&i| i >= 0 && (i as usize) < positions.len())
                    .collect();
                if idx.len() < 3 {
                    continue;
                }
                // 扇形で三角形化
                for k in 1..idx.len() - 1 {
                    let p0 = positions[idx[0] as usize];
                    let p1 = positions[idx[k] as usize];
                    let p2 = positions[idx[k + 1] as usize];
                    let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                    let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                    let n = [
                        u[1] * v[2] - u[2] * v[1],
                        u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0],
                    ];
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    let n = if len > 1e-12 {
                        [n[0] / len, n[1] / len, n[2] / len]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    for p in [p0, p1, p2] {
                        vertices.push(MeshVertex {
                            position: p,
                            normal: n,
                            color: [1.0, 1.0, 1.0, 1.0],
                        });
                    }
                }
            }
        }
        Mesh { vertices, radius }
    }

    /// 直接生成した頂点リストからメッシュを作る（プロシージャル生成用）。
    pub fn from_vertices(vertices: Vec<MeshVertex>) -> Mesh {
        let mut radius = 0.0f32;
        for v in &vertices {
            let p = v.position;
            radius = radius.max((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt());
        }
        Mesh { vertices, radius }
    }
}

/// 複数の OBJ を1つの頂点バッファに連結するためのセット。
/// 描画はメッシュごとに1ドロー（インスタンスはメッシュ単位で束ねる）。
#[derive(Debug, Clone)]
pub struct MeshSet {
    pub meshes: Vec<Mesh>,
    /// (先頭頂点, 頂点数) — メッシュ ID と対応
    pub ranges: Vec<(u32, u32)>,
}

impl MeshSet {
    pub fn from_sources(sources: &[&str]) -> MeshSet {
        let meshes: Vec<Mesh> = sources.iter().map(|s| Mesh::from_obj(s)).collect();
        MeshSet::from_meshes(meshes)
    }

    /// 直接生成したメッシュ群からセットを作る。
    pub fn from_meshes(meshes: Vec<Mesh>) -> MeshSet {
        let mut ranges = Vec::with_capacity(meshes.len());
        let mut offset = 0u32;
        for m in &meshes {
            let n = m.vertices.len() as u32;
            ranges.push((offset, n));
            offset += n;
        }
        MeshSet { meshes, ranges }
    }

    /// メッシュ ID 数。
    pub fn len(&self) -> usize {
        self.meshes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    /// 全頂点を連結した配列（GPU アップロード用）。
    pub fn vertex_data(&self) -> Vec<MeshVertex> {
        self.meshes
            .iter()
            .flat_map(|m| m.vertices.iter().copied())
            .collect()
    }

    /// メッシュのバウンディング半径（原点から最遠）。
    /// 各軸のフルエクステント（幅・高さ・奥行き）。破片のスケール計算に使う。
    pub fn extents(&self, id: usize) -> [f32; 3] {
        let mut mn = [f32::MAX; 3];
        let mut mx = [f32::MIN; 3];
        for v in &self.meshes[id].vertices {
            for a in 0..3 {
                let x = v.position[a];
                if x < mn[a] {
                    mn[a] = x;
                }
                if x > mx[a] {
                    mx[a] = x;
                }
            }
        }
        [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]]
    }

    pub fn radius(&self, id: usize) -> f32 {
        self.meshes.get(id).map(|m| m.radius).unwrap_or(0.0)
    }
}

/// メッシュのインスタンス（GPU にそのまま載る）。
///
/// ローカル軸の+Y を回転で `rot` の方向に向け、`pos` に配置する。
/// 非一様スケール（刃の幅と長さを独立に決める等）に対応する。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MeshInstance {
    pub pos: [f32; 3],
    pub scale: [f32; 3],
    /// クォータニオン (x, y, z, w)
    pub rot: [f32; 4],
    pub color: [f32; 4],
}

impl MeshInstance {
    /// 単位スケール・単位回転のインスタンスを作る。
    pub fn new(pos: [f32; 3], scale: [f32; 3], color: [f32; 4]) -> Self {
        Self {
            pos,
            scale,
            rot: [0.0, 0.0, 0.0, 1.0],
            color,
        }
    }

    /// ローカル +Y 軸を `dir`（正規化不要）へ向けるクォータニオンを設定する。
    pub fn orient_y(&mut self, dir: [f32; 3]) {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if len < 1e-9 {
            return;
        }
        let d = [dir[0] / len, dir[1] / len, dir[2] / len];
        // 最短回転: (0,1,0) → d
        let dot = d[1].clamp(-1.0, 1.0);
        if dot > 0.9999 {
            self.rot = [0.0, 0.0, 0.0, 1.0];
        } else if dot < -0.9999 {
            // 180 度: 任意の直交軸まわり
            self.rot = [1.0, 0.0, 0.0, 0.0]; // X 軸まわり 180°（+Y → -Y）
        } else {
            // 軸 = (0,1,0) × d、sin(theta/2) = |cross|/2, cos = (1+dot)/2
            let c = [d[2], 0.0, -d[0]]; // (0,1,0) × d
            let s = ((1.0 + dot) * 0.5).sqrt();
            self.rot = [
                c[0] / (2.0 * s),
                c[1] / (2.0 * s),
                c[2] / (2.0 * s),
                s,
            ];
        }
    }
}

/// 2本の軸から回転クォータニオンを作る（Gram-Schmidt 直交化して
/// 右手系フレームの列 = (x, y, z) になるようにする）。
/// オブジェクトの「ボンドから導いた向き」に使う。
pub fn quat_from_axes(x: [f32; 3], y: [f32; 3]) -> [f32; 4] {
    let norm = |v: [f32; 3]| -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 1e-9 {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            [0.0, 0.0, 0.0]
        }
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let mut ax = norm(x);
    if ax == [0.0, 0.0, 0.0] {
        ax = [1.0, 0.0, 0.0];
    }
    let y0 = norm(y);
    let mut ay = if y0 == [0.0, 0.0, 0.0] {
        [0.0, 1.0, 0.0]
    } else {
        let d = dot(ax, y0);
        norm([y0[0] - ax[0] * d, y0[1] - ax[1] * d, y0[2] - ax[2] * d])
    };
    if ay == [0.0, 0.0, 0.0] {
        // x と y が平行だった: x に直交する適当な軸を選ぶ
        let cand = if ax[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let d = dot(ax, cand);
        ay = norm([cand[0] - ax[0] * d, cand[1] - ax[1] * d, cand[2] - ax[2] * d]);
    }
    let az = cross(ax, ay);
    // 回転行列（列 = ax, ay, az）→ クォータニオン（Shepperd）
    let (m00, m01, m02) = (ax[0], ay[0], az[0]);
    let (m10, m11, m12) = (ax[1], ay[1], az[1]);
    let (m20, m21, m22) = (ax[2], ay[2], az[2]);
    let tr = m00 + m11 + m22;
    if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [ (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s ]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [ 0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s ]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [ (m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s ]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [ (m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s ]
    }
}

/// インスタンスのモデル行列（CPU側・テスト用）。col-major 4x4。
pub fn model_matrix(inst: &MeshInstance) -> [[f32; 4]; 4] {
    let [qx, qy, qz, qw] = inst.rot;
    // クォータニオン回転行列
    let (xx, yy, zz) = (qx * qx, qy * qy, qz * qz);
    let (xy, xz, yz) = (qx * qy, qx * qz, qy * qz);
    let (wx, wy, wz) = (qw * qx, qw * qy, qw * qz);
    let r = [
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
        ],
        [
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
        ],
        [
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ],
    ];
    let s = inst.scale;
    let t = inst.pos;
    // 列ベクトル: 列 j = (R[0][j], R[1][j], R[2][j]) * s[j]
    [
        [r[0][0] * s[0], r[1][0] * s[0], r[2][0] * s[0], 0.0],
        [r[0][1] * s[1], r[1][1] * s[1], r[2][1] * s[1], 0.0],
        [r[0][2] * s[2], r[1][2] * s[2], r[2][2] * s[2], 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

/// メッシュ描画のシェーダ（インスタンス変換 + ランバート照明）。
pub const MESH_SHADER: &str = r#"
struct Uniforms {
    vp: mat4x4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    light: vec4<f32>,
    // x=フォグ開始距離 y=終了距離 z=強さ w=リアル照明(0/1)
    fog: vec4<f32>,
    fog_col: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) ipos: vec3<f32>,
    @location(4) iscale: vec3<f32>,
    @location(5) irot: vec4<f32>,
    @location(6) icol: vec4<f32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) depth: f32,
    @location(2) fog_enabled: f32,
};

fn qrot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    // v + 2 * q.xyz × (q.xyz × v + q.w * v)
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

@vertex
fn vs(in: VsIn) -> VsOut {
    let local = in.pos * in.iscale;
    let world = qrot(in.irot, local) + in.ipos;
    var out: VsOut;
    out.clip = u.vp * vec4<f32>(world, 1.0);
    out.depth = out.clip.w;
    let n = normalize(qrot(in.irot, in.normal));
    let l = normalize(u.light.xyz);
    let diff = max(dot(n, l), 0.0);
    let base = in.color.rgb * in.icol.rgb;
    // 頂点色の alpha は発光フラグ（0 でライティングなし = 空・灯り）
    let unlit = clamp(1.0 - in.color.a * in.icol.a, 0.0, 1.0);
    out.fog_enabled = 1.0 - unlit;
    // 既存シーンと同じランバート
    let amb_old = 0.40 + 0.12 * n.y;
    let lit_old = amb_old + 0.62 * diff;
    // リアル照明: 暖かい太陽 + 青い空の環境光
    let sky = vec3<f32>(0.62, 0.74, 0.92);
    let sun = vec3<f32>(1.04, 0.96, 0.84);
    let lit_new = sky * (0.25 + 0.22 * max(n.y, 0.0)) + sun * (0.74 * diff) + vec3<f32>(0.02);
    let shade = mix(vec3<f32>(lit_old), lit_new, u.fog.w);
    out.color = mix(base * max(shade, vec3<f32>(0.0)), base, unlit);
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let span = max(u.fog.y - u.fog.x, 1.0);
    let fog_t = clamp((in.depth - u.fog.x) / span, 0.0, 1.0)
        * u.fog.z * u.fog.w * in.fog_enabled;
    return vec4<f32>(mix(in.color, u.fog_col.rgb, fog_t), 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obj_triangle_fan_and_normals() {
        let src = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
        let m = Mesh::from_obj(src);
        assert_eq!(m.vertices.len(), 6, "四角形は2三角形");
        // 法線は +Z（反時計回り）
        assert!((m.vertices[0].normal[2] - 1.0).abs() < 1e-5);
        assert!(m.radius > 1.4 && m.radius < 1.5);
    }

    #[test]
    fn obj_vertices_default_to_lit_white_and_from_meshes() {
        let src = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        let m = Mesh::from_obj(src);
        assert_eq!(m.vertices[0].color, [1.0, 1.0, 1.0, 1.0]);
        let set = MeshSet::from_meshes(vec![m]);
        assert_eq!(set.len(), 1);
        assert_eq!(set.ranges[0], (0, 3));
    }

    #[test]
    fn obj_handles_slash_forms_and_negative() {
        let src = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//1 2//1 3//1\nf -3 -2 -1\n";
        let m = Mesh::from_obj(src);
        assert_eq!(m.vertices.len(), 6, "スラッシュ形式と負インデックス");
    }

    #[test]
    fn orient_y_points_up_and_sideways() {
        let mut i = MeshInstance::new([0.0; 3], [1.0; 3], [1.0; 4]);
        i.orient_y([0.0, 1.0, 0.0]);
        assert!((i.rot[3] - 1.0).abs() < 1e-5, "既に +Y → 単位回転");
        i.orient_y([1.0, 0.0, 0.0]);
        // クォータニオンで +Y → +X になること（model_matrix の列1 = 変換後の +Y）
        let m = model_matrix(&i);
        let y_axis = [m[1][0], m[1][1], m[1][2]];
        assert!((y_axis[0] - 1.0).abs() < 1e-4, "y_axis={y_axis:?}");
        assert!(y_axis[1].abs() < 1e-4);
    }

    #[test]
    fn orient_y_down() {
        let mut i = MeshInstance::new([0.0; 3], [1.0; 3], [1.0; 4]);
        i.orient_y([0.0, -1.0, 0.0]);
        let m = model_matrix(&i);
        let y_axis = [m[1][0], m[1][1], m[1][2]];
        assert!(y_axis[1] + 1.0 < 1e-4, "y_axis={y_axis:?}");
    }

    #[test]
    fn quat_from_axes_reconstructs_frame() {
        // (x, y) フレームから作ったクォータニオンで両軸が再現されること
        let q = quat_from_axes([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!((q[3] - 1.0).abs() < 1e-5, "identity: {q:?}");
        let mut i = MeshInstance::new([0.0; 3], [1.0; 3], [1.0; 4]);
        i.rot = quat_from_axes([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]); // Z=X', Y=Y'
        let m = model_matrix(&i);
        // 列0 = 変換後の +X = (0,0,1)、列1 = +Y = (0,1,0)
        assert!((m[0][2] - 1.0).abs() < 1e-4, "x -> {:?}", [m[0][0], m[0][1], m[0][2]]);
        assert!((m[1][1] - 1.0).abs() < 1e-4, "y -> {:?}", [m[1][0], m[1][1], m[1][2]]);
        // 斜めの軸でも直交フレームになること
        let q = quat_from_axes([1.0, 1.0, 0.0], [0.0, 1.0, 1.0]);
        assert!((q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - 1.0).abs() < 1e-5);
        // 平行な軸でも安定すること（フォールバック）
        let q = quat_from_axes([0.0, 1.0, 0.0], [0.0, 2.0, 0.0]);
        assert!((q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn model_matrix_non_uniform_scale() {
        let mut i = MeshInstance::new([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [1.0; 4]);
        i.orient_y([0.0, 1.0, 0.0]); // 単位回転
        let m = model_matrix(&i);
        // ローカル (1,0,0) → 世界 (2,0,0) + t（スケールは列ごと）
        let x = [
            m[0][0] * 1.0 + m[1][0] * 0.0 + m[2][0] * 0.0 + m[3][0],
            m[0][1] * 1.0 + m[1][1] * 0.0 + m[2][1] * 0.0 + m[3][1],
            m[0][2] * 1.0 + m[1][2] * 0.0 + m[2][2] * 0.0 + m[3][2],
        ];
        assert!((x[0] - 3.0).abs() < 1e-5, "x={x:?}");
        assert!((x[1] - 2.0).abs() < 1e-5);
        assert!((x[2] - 3.0).abs() < 1e-5);
        // ローカル +Y → 世界 y 方向に 3 倍
        assert!((m[1][1] - 3.0).abs() < 1e-5, "sy={}", m[1][1]);
    }
}
