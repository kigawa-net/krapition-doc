// Krapition MMO リアルワールド — ブラウザ版（WebGL2）
// Rust 版 viewer の mmo_real シーンを、書き出したメッシュ・配置データ
// （meshes.bin / world.json）から描画し、クライアント配信（near/mid/far の
// 間引き）をブラウザ内で再現する。

const $ = (id) => document.getElementById(id);
const canvas = $('gl');
const loading = $('loading');
const hudBody = $('hud-body');
const labelsRoot = $('labels');

const TIERS = ['near', 'mid', 'far'];
const RATE = ['毎回', '1/3', '1/10'];
const STAGGER = [1, 3, 10];
const LIGHT = [0.42, 0.86, 0.48];
const TOUR_LEN = 24;
const TOUR_SEG_LEN = 4;

// ===== ベクトル・行列 =====

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-9 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 1, 0];
};

// ===== 地形の高さ（Rust 版 mmo_real::world_h の移植） =====
// 1人称で歩くときの足元・目の高さに使う。
function sstep(a, b, x) {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}
function hash3(seed, x, y) {
  let h = (seed + Math.imul(x, 374761393) + Math.imul(y, 668265263)) >>> 0;
  h = Math.imul((h ^ (h >>> 13)) >>> 0, 1274126177) >>> 0;
  h ^= h >>> 16;
  return (h & 0xffff) / 65535;
}
function vnoise(x, z, seed) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const sx = fx * fx * (3 - 2 * fx);
  const sz = fz * fz * (3 - 2 * fz);
  const a = hash3(seed, ix, iz);
  const b = hash3(seed, ix + 1, iz);
  const c = hash3(seed, ix, iz + 1);
  const d = hash3(seed, ix + 1, iz + 1);
  const ab = a + (b - a) * sx;
  const cd = c + (d - c) * sx;
  return ab + (cd - ab) * sz;
}
function worldH(x, z) {
  const xf = sstep(0, 16, x) * (1 - sstep(164, 182, x));
  const zf = sstep(4, 16, z) * (1 - sstep(50, 64, z));
  const core = xf * zf;
  const micro = 0.16 * Math.sin(x * 0.33) * Math.cos(z * 0.41)
    + 0.07 * Math.sin(x * 0.87 + z * 0.63);
  let h = micro * core;
  const back = sstep(10, -95, z);
  if (back > 0) {
    const ridge = 25 + 11 * Math.sin(x * 0.042 + 0.6) + 6 * Math.sin(x * 0.095 + 1.7)
      + 3.5 * Math.sin(x * 0.21 + z * 0.045) + 2.5 * vnoise(x * 0.15, z * 0.15, 7);
    h += back * back * Math.max(ridge, 0);
  }
  const side = sstep(8, -45, x) + sstep(172, 225, x);
  if (side > 0) {
    const ridge = 9 + 5 * Math.sin(z * 0.11 + x * 0.03) + 3 * vnoise(x * 0.1, z * 0.1, 11);
    h += side * side * Math.max(ridge, 0);
  }
  const front = sstep(62, 130, z);
  if (front > 0) h += front * (5 + 2.5 * Math.sin(x * 0.07));
  const peaks = [
    [166, 8, 14, 10, 24],
    [152, 7, 11, 8, 13],
    [180, 10, 13, 11, 16],
  ];
  for (const [px, pz, rx, rz, ph] of peaks) {
    const d = ((x - px) / rx) ** 2 + ((z - pz) / rz) ** 2;
    if (d < 6) h += ph * Math.exp(-d * 1.15);
  }
  const ld = Math.hypot((x - 104) / 10, (z - 39) / 8);
  if (ld < 1.1) {
    const basin = 1 - sstep(0.70, 1.02, ld);
    h -= 2.4 * basin;
  }
  return h;
}
// 足元の高さ（湖は水面 -0.30 で歩ける）
function groundY(x, z) {
  return Math.max(worldH(x, z), -0.30);
}

function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
  }
  return o;
}

// WebGL 用の右手系パースペクティブ（NDC z は -1..1）
function perspectiveGL(fovY, aspect, near, far) {
  const f = 1 / Math.tan(0.5 * fovY);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) / (near - far), -1,
    0, 0, (2 * far * near) / (near - far), 0,
  ]);
}

// カメラ姿勢（eye / target / yaw / pitch / dist / fov）→ view-projection
// 1人称は pose.eye（目の位置）と pose.target（目の前の点）を直接指定する。
function buildViewProj(pose, aspect) {
  let eye;
  if (pose.eye) {
    eye = pose.eye;
  } else {
    const cp = Math.cos(pose.pitch);
    const sp = Math.sin(pose.pitch);
    eye = [
      pose.target[0] + pose.dist * cp * Math.sin(pose.yaw),
      pose.target[1] + pose.dist * sp,
      pose.target[2] + pose.dist * cp * Math.cos(pose.yaw),
    ];
  }
  const f = norm(sub(pose.target, eye));
  const s = norm(cross(f, [0, 1, 0]));
  const u = cross(s, f);
  const view = new Float32Array([
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -dot(s, eye), -dot(u, eye), dot(f, eye), 1,
  ]);
  const proj = perspectiveGL(pose.fov, aspect, 0.1, 1400);
  const vp = mat4Mul(proj, view);
  return { vp, eye, eyeY: eye[1] };
}

function projectPoint(vp, p, w, h) {
  const x = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
  const y = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
  const cw = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
  if (cw <= 0.001) return null;
  return [
    (x / cw * 0.5 + 0.5) * w,
    (1 - (y / cw * 0.5 + 0.5)) * h,
  ];
}

// ===== シェーダ（Rust 版 MESH_SHADER と同じ照明・フォグ・頂点色） =====

const VERT_SRC = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec4 aColor;
layout(location=3) in vec3 iPos;
layout(location=4) in vec3 iScale;
layout(location=5) in vec4 iRot;
layout(location=6) in vec4 iColor;
uniform mat4 uVP;
uniform vec3 uLight;
uniform vec4 uFog;
out vec3 vColor;
out float vDepth;
out float vFog;
vec3 qrot(vec4 q, vec3 v) {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
void main() {
  vec3 local = aPos * iScale;
  vec3 world = qrot(iRot, local) + iPos;
  vec4 clip = uVP * vec4(world, 1.0);
  gl_Position = clip;
  vDepth = clip.w;
  vec3 n = normalize(qrot(iRot, aNormal));
  vec3 l = normalize(uLight);
  float diff = max(dot(n, l), 0.0);
  vec3 base = aColor.rgb * iColor.rgb;
  float unlit = clamp(1.0 - aColor.a * iColor.a, 0.0, 1.0);
  vFog = 1.0 - unlit;
  float litOld = 0.40 + 0.12 * n.y + 0.62 * diff;
  vec3 sky = vec3(0.62, 0.74, 0.92);
  vec3 sun = vec3(1.04, 0.96, 0.84);
  vec3 litNew = sky * (0.25 + 0.22 * max(n.y, 0.0)) + sun * (0.74 * diff) + vec3(0.02);
  vec3 shade = mix(vec3(litOld), litNew, uFog.w);
  vColor = mix(base * max(shade, vec3(0.0)), base, unlit);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec3 vColor;
in float vDepth;
in float vFog;
uniform vec4 uFog;
uniform vec3 uFogColor;
out vec4 outColor;
vec3 srgb(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}
void main() {
  float span = max(uFog.y - uFog.x, 1.0);
  float fogT = clamp((vDepth - uFog.x) / span, 0.0, 1.0) * uFog.z * uFog.w * vFog;
  vec3 c = mix(vColor, uFogColor, fogT);
  outColor = vec4(srgb(c), 1.0);
}
`;

// ===== グローバル状態 =====

let world = null;
let floats = null;
let gl = null;
let program = null;
let uniforms = {};
let meshes = [];
let alwaysByMesh = [];
let ambientByMesh = [];
let sim = null;
let gpuName = 'WebGL2';
let hudTimer = 0;
let lastNow = 0;
let renderedMoving = []; // デバッグ・検証用: 直近フレームで描画した移動エンティティの位置
let npcColliders = []; // プレイヤーとの当たり判定用（直近フレームの NPC 形状）
let otherPlayers = []; // 他の接続プレイヤーの当たり判定形状
let worldColliders = []; // 全チャンクの静的コライダー（world.json から）
let worldCollidersByChunk = new Map();
let charMeshBase = 30;
let CHAR_SHAPE = { hx: 0.955, hz: 0.375 };
let gameMaterials = {};
const DEFAULT_MATERIAL = { hardness: 0.5, softness: 0.2, flexibility: 0.2, friction: 0.5 };

const cam = {
  target: [90, 7, 30],
  yaw: 0,
  pitch: 0.33,
  dist: 150,
  fov: 0.88,
};
// 1人称（ユーザー自身の視点）: 地形の上を歩き、目線で見る。
// 向きの規約は 3人称と同じ（yaw=0 で -z を向く）。pitch は正で見上げる。
const FP = { x: 70, z: 30, yaw: -Math.PI / 2, pitch: 0.0, fov: 1.0, eyeH: 1.7 };
let fp = { ...FP };
let viewMode = 'fp'; // 'fp'（1人称・既定） | 'tp'（3人称オービット）
const KEYS = [false, false, false, false, false, false]; // W S A D Q E
const keys = KEYS;
let dragging = false;
let dragX = 0;
let dragY = 0;

const tour = { active: false, t: 0 };

// ===== 実クラスタ接続（WebSocket ブリッジ） =====
// 接続できればブラウザは「実クライアント」として参加する: 視点（カメラ注視点）
// をサーバへ送り、サーバが near/mid/far を判定して間引いた ClientSnapshot
// のみを描画する。接続できない場合は従来どおりローカルシミュレーションで再現。
const server = {
  ws: null,
  status: 'closed', // closed | connecting | open | error | disabled
  round: 0,
  time: 0,
  clients: 0,
  chunks: {}, // id -> {round, tier, recv, count, statics: [{mesh, flat}], moving: [{mesh, flat}]}
  lastVpSent: 0,
  reconnectAt: 0,
  clockOffsetMs: 0, // サーバ時刻(ms) - performance.now()
  playerId: null, // 自分のクライアント ID（hello で払い出し）
  players: [], // 他の接続プレイヤー（最新）
  playerInterp: new Map(), // id -> 補間サンプル
};

function serverWsUrl() {
  const q = new URLSearchParams(location.search);
  if (q.has('ws')) return q.get('ws');
  if (q.get('server') === '0') return null;
  const h = location.hostname;
  if (h === 'localhost' || h === '127.0.0.1') return `ws://${h}:8090/ws`;
  return 'wss://krapition-ws.kigawa.net/ws';
}

function instToFlat(o) {
  return [
    o.pos[0], o.pos[1], o.pos[2],
    o.scale[0], o.scale[1], o.scale[2],
    o.rot[0], o.rot[1], o.rot[2], o.rot[3],
    o.color[0], o.color[1], o.color[2], o.color[3],
  ];
}

function handleServerMsg(msg) {
  if (msg.type === 'hello') {
    server.clients = msg.clients || 1;
    if (msg.id != null) server.playerId = String(msg.id);
    return;
  }
  if (msg.type === 'full') {
    const rec = server.chunks[msg.chunk] || (server.chunks[msg.chunk] = {});
    rec.statics = (msg.entities || []).map((o) => ({ mesh: o.mesh, flat: instToFlat(o) }));
    rec.round = msg.round;
    rec.tier = msg.tier;
    rec.count = msg.count || rec.statics.length;
    return;
  }
  if (msg.type === 'tick') {
    server.round = msg.round;
    server.time = msg.time;
    server.clients = msg.clients;
    const tNow = performance.now();
    // サーバ時刻（秒）を計算したクライアント時計のオフセット。
    // 受信タイミングのジッタではなくサーバのシミュレーション時刻で補間する。
    if (Number.isFinite(msg.time) && msg.time > 0) {
      server.clockOffsetMs = msg.time * 1000 - tNow;
    }
    for (const [id, c] of Object.entries(msg.chunks || {})) {
      const rec = server.chunks[id] || (server.chunks[id] = {});
      if (!rec.interp) rec.interp = new Map();
      const seen = new Set();
      const sampleT = Number.isFinite(c.time) ? c.time * 1000 : tNow;
      rec.moving = (c.moving || []).map((o) => {
        const key = o.id != null ? String(o.id) : `${o.mesh}:${o.pos[0].toFixed(2)}:${o.pos[2].toFixed(2)}`;
        seen.add(key);
        let st = rec.interp.get(key);
        if (!st) {
          st = { samples: [] };
          rec.interp.set(key, st);
        }
        // 15Hz のスナップショット履歴（最新 5 点）を保持。
        // 同じサーバ時刻の重複サンプルは位置だけ更新する。
        const last = st.samples[st.samples.length - 1];
        if (last && Math.abs(last.t - sampleT) < 0.5) {
          last.x = o.pos[0];
          last.y = o.pos[1];
          last.z = o.pos[2];
        } else if (!last || sampleT > last.t) {
          st.samples.push({ t: sampleT, x: o.pos[0], y: o.pos[1], z: o.pos[2] });
          if (st.samples.length > 5) st.samples.shift();
        }
        return { id: key, mesh: o.mesh, flat: instToFlat(o) };
      });
      for (const key of [...rec.interp.keys()]) {
        if (!seen.has(key)) rec.interp.delete(key);
      }
      rec.round = c.round;
      rec.tier = c.tier;
      rec.time = c.time;
      rec.recv = c.recv;
      rec.count = c.count;
    }
    // 他のプレイヤーの位置（サーバ時刻で補間するため履歴を保持）
    const players = msg.players || [];
    server.players = players.map((p) => ({ id: String(p.id), x: p.x, z: p.z, yaw: p.yaw || 0 }));
    if (!server.playerInterp) server.playerInterp = new Map();
    const seenP = new Set();
    const pSampleT = Number.isFinite(msg.time) && msg.time > 0 ? msg.time * 1000 : tNow;
    for (const p of server.players) {
      seenP.add(p.id);
      let st = server.playerInterp.get(p.id);
      if (!st) {
        st = { samples: [] };
        server.playerInterp.set(p.id, st);
      }
      const last = st.samples[st.samples.length - 1];
      if (last && Math.abs(last.t - pSampleT) < 0.5) {
        last.x = p.x;
        last.z = p.z;
        last.yaw = p.yaw;
      } else if (!last || pSampleT > last.t) {
        st.samples.push({ t: pSampleT, x: p.x, z: p.z, yaw: p.yaw });
        if (st.samples.length > 5) st.samples.shift();
      }
    }
    for (const k of [...server.playerInterp.keys()]) {
      if (!seenP.has(k)) server.playerInterp.delete(k);
    }
  }
}

// 15Hz の移動エンティティを描画時刻（サーバ時計 ms）で補間（足りなければ短時間外挿）。
// 直近 2 サンプル間を線形補間し、サンプルが途切れた時は最大 250ms まで
// 速度を延長する（far チャンクは更新が 10 ラウンドごとなので長め）。
// INTERP_DELAY は 1 tick 強ぶん遅らせて次サンプル到着を待つ。
const INTERP_DELAY = 120;
function interpMoving(st, renderMs) {
  const s = st && st.samples;
  if (!s || s.length === 0) return null;
  const a = s[0];
  if (s.length === 1 || renderMs <= a.t) return [a.x, a.y, a.z];
  const b = s[s.length - 1];
  if (renderMs >= b.t) {
    const p = s[s.length - 2];
    const span = b.t - p.t;
    const extra = Math.min(renderMs - b.t, 250);
    const k = span > 0.5 ? extra / span : 0;
    return [b.x + (b.x - p.x) * k, b.y + (b.y - p.y) * k, b.z + (b.z - p.z) * k];
  }
  for (let i = s.length - 2; i >= 0; i--) {
    const p = s[i];
    const q = s[i + 1];
    if (renderMs >= p.t && renderMs <= q.t) {
      const k = q.t > p.t ? (renderMs - p.t) / (q.t - p.t) : 0;
      return [p.x + (q.x - p.x) * k, p.y + (q.y - p.y) * k, p.z + (q.z - p.z) * k];
    }
  }
  return [b.x, b.y, b.z];
}

// プレイヤーの補間（位置 + 向き）。yaw は最短角で補間する。
function lerpAngle(a, b, k) {
  let d = b - a;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return a + d * k;
}
function interpPlayer(st, renderMs) {
  const s = st && st.samples;
  if (!s || s.length === 0) return null;
  const a = s[0];
  if (s.length === 1 || renderMs <= a.t) return [a.x, a.z, a.yaw];
  const b = s[s.length - 1];
  if (renderMs >= b.t) {
    const p = s[s.length - 2];
    const span = b.t - p.t;
    const extra = Math.min(renderMs - b.t, 250);
    const k = span > 0.5 ? extra / span : 0;
    return [b.x + (b.x - p.x) * k, b.z + (b.z - p.z) * k, lerpAngle(p.yaw, b.yaw, 1 + k)];
  }
  for (let i = s.length - 2; i >= 0; i--) {
    const p = s[i];
    const q = s[i + 1];
    if (renderMs >= p.t && renderMs <= q.t) {
      const k = q.t > p.t ? (renderMs - p.t) / (q.t - p.t) : 0;
      return [p.x + (q.x - p.x) * k, p.z + (q.z - p.z) * k, lerpAngle(p.yaw, q.yaw, k)];
    }
  }
  return [b.x, b.z, b.yaw];
}

function connectServer() {
  const url = serverWsUrl();
  if (!url) {
    server.status = 'disabled';
    return;
  }
  if (server.ws && (server.ws.readyState === 0 || server.ws.readyState === 1)) return;
  server.status = 'connecting';
  try {
    server.ws = new WebSocket(url);
  } catch (_) {
    server.status = 'error';
    server.reconnectAt = performance.now() + 5000;
    return;
  }
  server.ws.onopen = () => {
    server.status = 'open';
  };
  server.ws.onmessage = (ev) => {
    try {
      handleServerMsg(JSON.parse(ev.data));
    } catch (_) {
      // malformed frame は無視
    }
  };
  server.ws.onclose = () => {
    if (server.status === 'open') server.status = 'closed';
    server.chunks = {};
    server.reconnectAt = performance.now() + 5000;
  };
  server.ws.onerror = () => {
    server.status = 'error';
  };
}

function sendServerViewpoint(now) {
  if (server.status !== 'open' || !server.ws) return;
  if (now - server.lastVpSent < 120) return;
  server.lastVpSent = now;
  try {
    server.ws.send(JSON.stringify({
      type: 'vp',
      pos: userPosition(),
      yaw: userYaw(),
    }));
  } catch (_) {
    // 切断中は無視（onclose でフォールバック）
  }
}

// サーバへ送る「ユーザーの視点」。1人称では目の位置、3人称では注視点。
function userPosition() {
  if (!tour.active && viewMode === 'fp') {
    return [fp.x, groundY(fp.x, fp.z) + FP.eyeH, fp.z];
  }
  const p = currentPose();
  return [p.target[0], p.target[1] ?? 0, p.target[2]];
}

// キャラクターメッシュの向き（ローカル +z が前）。1人称の視線は -z なので +π。
function userYaw() {
  if (!tour.active && viewMode === 'fp') return fp.yaw + Math.PI;
  const p = currentPose();
  return (p.yaw || 0) + Math.PI;
}

// ===== ツアーカメラ =====

function catmull(p0, p1, p2, p3, u) {
  const u2 = u * u;
  const u3 = u2 * u;
  return 0.5 * (
    2 * p1 +
    (-p0 + p2) * u +
    (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
    (-p0 + 3 * p1 - 3 * p2 + p3) * u3
  );
}

function tourPose(t) {
  const keysArr = world.tourKeys;
  const n = keysArr.length;
  const tt = clamp(t, 0, TOUR_SEG_LEN * (n - 1));
  const seg = Math.min(Math.floor(tt / TOUR_SEG_LEN), n - 2);
  const u = (tt - seg * TOUR_SEG_LEN) / TOUR_SEG_LEN;
  const i0 = Math.max(seg - 1, 0);
  const i1 = seg;
  const i2 = seg + 1;
  const i3 = Math.min(seg + 2, n - 1);
  const v = [0, 0, 0, 0, 0, 0];
  for (let j = 0; j < 6; j++) {
    v[j] = catmull(keysArr[i0][j], keysArr[i1][j], keysArr[i2][j], keysArr[i3][j], u);
  }
  return {
    target: [v[0], v[1], v[2]],
    yaw: v[3],
    pitch: clamp(v[4], 0.06, 1.3),
    dist: Math.max(v[5], 10),
    fov: 0.84,
  };
}

function startTour(t0 = 0) {
  if (viewMode !== 'tp') setViewMode('tp');
  tour.active = true;
  tour.t = ((t0 % TOUR_LEN) + TOUR_LEN) % TOUR_LEN;
  updateTourButton();
}

function stopTour() {
  if (!tour.active) return;
  const p = tourPose(tour.t);
  cam.target = [p.target[0], p.target[1], p.target[2]];
  cam.yaw = p.yaw;
  cam.pitch = p.pitch;
  cam.dist = p.dist;
  tour.active = false;
  updateTourButton();
}

function updateTourButton() {
  const btn = $('btn-tour');
  if (btn) {
    btn.textContent = tour.active ? '■ ツアー停止' : '▶ 自動ツアー';
    btn.classList.toggle('active', tour.active);
  }
  updateViewButton();
}

// 1人称のカメラ姿勢（目の位置と注視点）
function fpPose() {
  const eye = [fp.x, groundY(fp.x, fp.z) + FP.eyeH, fp.z];
  const cp = Math.cos(fp.pitch);
  const sp = Math.sin(fp.pitch);
  const fwd = [-cp * Math.sin(fp.yaw), sp, -cp * Math.cos(fp.yaw)];
  return {
    eye,
    target: [eye[0] + fwd[0], eye[1] + fwd[1], eye[2] + fwd[2]],
    yaw: fp.yaw,
    pitch: fp.pitch,
    dist: 0,
    fov: fp.fov,
    fp: true,
  };
}

function updateViewButton() {
  const btn = $('btn-view');
  const fpActive = viewMode === 'fp' && !tour.active;
  if (btn) {
    btn.textContent = fpActive ? '👁 3人称' : '👁 1人称';
    btn.classList.toggle('active', fpActive);
  }
  const ch = $('crosshair');
  if (ch) ch.classList.toggle('on', fpActive);
}

function setViewMode(mode) {
  if (mode !== 'fp' && mode !== 'tp') return;
  if (mode === viewMode) {
    updateViewButton();
    return;
  }
  if (mode === 'fp') {
    // 3人称の注視点・向きを 1人称の位置・向きへ引き継ぐ
    fp.x = cam.target[0];
    fp.z = cam.target[2];
    fp.yaw = cam.yaw;
    fp.pitch = clamp(-cam.pitch, -1.25, 1.25);
    fp.fov = FP.fov;
  } else {
    cam.target = [fp.x, groundY(fp.x, fp.z) + 2, fp.z];
    cam.yaw = fp.yaw;
    cam.pitch = clamp(-fp.pitch, 0.05, 1.45);
  }
  viewMode = mode;
  updateViewButton();
}

// ===== アセット読み込み =====

async function loadAssets() {
  const [wRes, bRes] = await Promise.all([fetch('world.json'), fetch('meshes.bin')]);
  if (!wRes.ok) throw new Error(`world.json: HTTP ${wRes.status}`);
  if (!bRes.ok) throw new Error(`meshes.bin: HTTP ${bRes.status}`);
  const w = await wRes.json();
  const buf = await bRes.arrayBuffer();
  const f = new Float32Array(buf);
  const total = w.meshVertexCounts.reduce((a, b) => a + b, 0);
  if (f.length !== total * 10) {
    throw new Error(`meshes.bin のサイズが一致しません (${f.length} floats / 期待 ${total * 10})`);
  }
  return { w, f };
}

function compileShader(type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error('シェーダのコンパイルに失敗:\n' + gl.getShaderInfoLog(sh));
  }
  return sh;
}

function describeGpu(raw) {
  if (/SwiftShader/i.test(raw)) return 'WebGL2 (SwiftShader)';
  const m = raw.match(/ANGLE \([^,]+, ([^(]+?)(?: \(0x| \(|,)/);
  if (m) return `WebGL2 (${m[1].trim()})`;
  return `WebGL2 (${raw.length > 48 ? raw.slice(0, 48) + '…' : raw})`;
}

function initGL() {
  gl = canvas.getContext('webgl2', {
    antialias: true,
    alpha: false,
    depth: true,
    powerPreference: 'high-performance',
  });
  if (!gl) throw new Error('このブラウザは WebGL2 に対応していません');
  const vs = compileShader(gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl.FRAGMENT_SHADER, FRAG_SRC);
  program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error('シェーダのリンクに失敗:\n' + gl.getProgramInfoLog(program));
  }
  uniforms = {
    vp: gl.getUniformLocation(program, 'uVP'),
    light: gl.getUniformLocation(program, 'uLight'),
    fog: gl.getUniformLocation(program, 'uFog'),
    fogColor: gl.getUniformLocation(program, 'uFogColor'),
  };
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.disable(gl.CULL_FACE);
  gl.disable(gl.BLEND);
  gl.clearColor(0.02, 0.03, 0.05, 1.0);

  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  if (dbg) {
    const r = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
    if (r) gpuName = describeGpu(String(r));
  }
}

function buildMeshes() {
  const meshCount = world.meshVertexCounts.length;
  let offset = 0;
  meshes = [];
  for (let i = 0; i < meshCount; i++) {
    const count = world.meshVertexCounts[i];
    const data = floats.subarray(offset * 10, (offset + count) * 10);
    offset += count;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    // 頂点: pos3 + normal3 + color4 = 10 floats (40 bytes)
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 40, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 40, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 40, 24);
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ARRAY_BUFFER, 56 * 4, gl.DYNAMIC_DRAW);
    // インスタンス: pos3 + scale3 + rot4 + color4 = 14 floats (56 bytes)
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 56, 0);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 3, gl.FLOAT, false, 56, 12);
    gl.vertexAttribDivisor(4, 1);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 4, gl.FLOAT, false, 56, 24);
    gl.vertexAttribDivisor(5, 1);
    gl.enableVertexAttribArray(6);
    gl.vertexAttribPointer(6, 4, gl.FLOAT, false, 56, 40);
    gl.vertexAttribDivisor(6, 1);
    meshes.push({ vao, vbo, ibo, count });
  }
  gl.bindVertexArray(null);

  const meshCount2 = world.meshVertexCounts.length;
  alwaysByMesh = new Array(meshCount2).fill(null);
  for (const m of world.alwaysDraw) {
    alwaysByMesh[m] = [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1];
  }
  ambientByMesh = flattenInstances(world.ambient, meshCount2);
}

function flattenInstances(arr, meshCount) {
  const byMesh = new Array(meshCount).fill(null);
  for (const it of arr) {
    let a = byMesh[it.mesh];
    if (!a) {
      a = [];
      byMesh[it.mesh] = a;
    }
    a.push(
      it.pos[0], it.pos[1], it.pos[2],
      it.scale[0], it.scale[1], it.scale[2],
      it.rot[0], it.rot[1], it.rot[2], it.rot[3],
      it.color[0], it.color[1], it.color[2], it.color[3],
    );
  }
  return byMesh;
}

// ===== クライアント配信のローカルシミュレーション =====

// ===== マテリアル（硬さ・柔らかさ・柔軟性・摩擦） =====
function matOf(name) {
  return gameMaterials[name] || DEFAULT_MATERIAL;
}
function combineMat(a, b) {
  return {
    hardness: (a.hardness + b.hardness) * 0.5,
    softness: (a.softness + b.softness) * 0.5,
    flexibility: (a.flexibility + b.flexibility) * 0.5,
    friction: (a.friction + b.friction) * 0.5,
  };
}
function restitutionOf(m) {
  return clamp(m.hardness * (1 - 0.85 * m.softness), 0, 1);
}
function correctionOf(m) {
  return clamp(0.55 + 0.45 * m.hardness * (1 - 0.5 * m.softness), 0.55, 1);
}
function frictionOf(m) {
  return clamp(m.friction * (1 - 0.6 * m.flexibility), 0, 0.95);
}

// 形状（XZ 平面の OBB / 円）。t='b' は hx,hz,yaw（cos/sin 付き）、t='c' は r。
function makeBoxShape(hx, hz, yaw) {
  const cos = Math.cos(yaw);
  const sin = Math.sin(yaw);
  return { t: 'b', hx, hz, yaw, cos, sin };
}
function makeCircleShape(r) {
  return { t: 'c', r };
}

// 静的コライダー（world.json の collidersByChunk）。Rust の collide_chunk と同じ
// 形状・マテリアルで、描画メッシュの外形に一致する。
function initWorldColliders() {
  worldColliders = [];
  worldCollidersByChunk = new Map();
  gameMaterials = world.materials || {};
  CHAR_SHAPE = world.charShape || { hx: 0.955, hz: 0.375 };
  charMeshBase = world.meshNames.indexOf('char_0');
  for (const ch of world.chunks) {
    const raw = (world.collidersByChunk && world.collidersByChunk[String(ch.id)]) || [];
    const list = raw.map((c) => {
      const yaw = c.yaw || 0;
      let shape;
      if (c.t === 'c') {
        shape = makeCircleShape(c.r || 0);
      } else {
        shape = makeBoxShape(c.hx || 0, c.hz || 0, yaw);
      }
      return { ...shape, x: c.x, z: c.z, matName: c.mat || 'stone', mat: matOf(c.mat || 'stone') };
    });
    worldCollidersByChunk.set(ch.id, list);
    for (const c of list) worldColliders.push(c);
  }
}

// 形状 A（中心 ax,az）と形状 B（中心 bx,bz）の接触。戻り値 [nx,nz,pen]（A→B）。
function shapeContact(a, ax, az, b, bx, bz) {
  if (a.t === 'c' && b.t === 'c') {
    const dx = bx - ax;
    const dz = bz - az;
    const rr = a.r + b.r;
    const d2 = dx * dx + dz * dz;
    if (d2 >= rr * rr) return null;
    if (d2 > 1e-12) {
      const d = Math.sqrt(d2);
      return [dx / d, dz / d, rr - d];
    }
    return [1, 0, rr];
  }
  if (a.t === 'b' && b.t === 'c') {
    return boxCircleContact(a, ax, az, bx, bz, b.r);
  }
  if (a.t === 'c' && b.t === 'b') {
    const r = boxCircleContact(b, bx, bz, ax, az, a.r);
    return r ? [-r[0], -r[1], r[2]] : null;
  }
  // Box vs Box (SAT)
  const ua = [a.cos, -a.sin];
  const va = [a.sin, a.cos];
  const ub = [b.cos, -b.sin];
  const vb = [b.sin, b.cos];
  const dx = bx - ax;
  const dz = bz - az;
  let best = Infinity;
  let bnx = 0;
  let bnz = 0;
  for (const axis of [ua, va, ub, vb]) {
    const ra = a.hx * Math.abs(ua[0] * axis[0] + ua[1] * axis[1])
      + a.hz * Math.abs(va[0] * axis[0] + va[1] * axis[1]);
    const rb = b.hx * Math.abs(ub[0] * axis[0] + ub[1] * axis[1])
      + b.hz * Math.abs(vb[0] * axis[0] + vb[1] * axis[1]);
    const dist = dx * axis[0] + dz * axis[1];
    const overlap = ra + rb - Math.abs(dist);
    if (overlap <= 0) return null;
    if (overlap < best) {
      best = overlap;
      const sign = dist >= 0 ? 1 : -1;
      bnx = axis[0] * sign;
      bnz = axis[1] * sign;
    }
  }
  return [bnx, bnz, best];
}

// 箱（中心 bx,bz / yaw）と円（中心 cx,cz / 半径 cr）。法線は箱→円。
function boxCircleContact(box, bx, bz, cx, cz, cr) {
  const dx = cx - bx;
  const dz = cz - bz;
  const lx = dx * box.cos - dz * box.sin;
  const lz = dx * box.sin + dz * box.cos;
  const clx = clamp(lx, -box.hx, box.hx);
  const clz = clamp(lz, -box.hz, box.hz);
  const ddx = lx - clx;
  const ddz = lz - clz;
  const d2 = ddx * ddx + ddz * ddz;
  if (d2 >= cr * cr) return null;
  let nlx;
  let nlz;
  let pen;
  if (d2 > 1e-12) {
    const d = Math.sqrt(d2);
    nlx = ddx / d;
    nlz = ddz / d;
    pen = cr - d;
  } else {
    const fx = box.hx - Math.abs(lx);
    const fz = box.hz - Math.abs(lz);
    if (fx < fz) {
      nlx = lx >= 0 ? 1 : -1;
      nlz = 0;
      pen = cr + fx;
    } else {
      nlx = 0;
      nlz = lz >= 0 ? 1 : -1;
      pen = cr + fz;
    }
  }
  return [nlx * box.cos + nlz * box.sin, -nlx * box.sin + nlz * box.cos, pen];
}

// 動的ボディ（NPC）の衝突応答（静的物体・プレイヤーに対して）。Rust と同じ式。
function respondDynamicVsStatic(m, nx, nz, pen, mat) {
  const corr = correctionOf(mat);
  m.x -= nx * pen * corr;
  m.z -= nz * pen * corr;
  const vn = m.vx * nx + m.vz * nz;
  if (vn > 0) {
    const e = restitutionOf(mat);
    const jn = (1 + e) * vn;
    m.vx -= jn * nx;
    m.vz -= jn * nz;
    const remN = m.vx * nx + m.vz * nz;
    const tx = m.vx - remN * nx;
    const tz = m.vz - remN * nz;
    const f = frictionOf(mat);
    m.vx -= tx * f;
    m.vz -= tz * f;
  }
}

// 動的ボディ同士（NPC vs NPC）。法線は A→B、等質量 (ima=imb=1)。
function respondDynamicVsDynamic(a, b, nx, nz, pen, mat) {
  const total = 2;
  const corr = correctionOf(mat);
  const c = pen * corr * 0.5;
  a.x -= nx * c;
  a.z -= nz * c;
  b.x += nx * c;
  b.z += nz * c;
  const vn = (a.vx - b.vx) * nx + (a.vz - b.vz) * nz;
  if (vn > 0) {
    const e = restitutionOf(mat);
    const j = (1 + e) * vn / total;
    a.vx -= nx * j;
    a.vz -= nz * j;
    b.vx += nx * j;
    b.vz += nz * j;
    const rvx = a.vx - b.vx;
    const rvz = a.vz - b.vz;
    const rn = rvx * nx + rvz * nz;
    const tx = rvx - rn * nx;
    const tz = rvz - rn * nz;
    const f = frictionOf(mat) * 0.5;
    a.vx -= tx * f;
    a.vz -= tz * f;
    b.vx += tx * f;
    b.vz += tz * f;
  }
}

// ローカル再現: 人物 vs 静的物体（OBB/円）と人物同士の衝突（マテリアル対応）
function collideLocalChunk(list, statics, ch) {
  const minx = ch.innerMin[0] + 0.5;
  const maxx = ch.innerMax[0] - 0.5;
  const minz = ch.innerMin[2] + 0.5;
  const maxz = ch.innerMax[2] - 0.5;
  const charMat = matOf('char');
  for (let iter = 0; iter < 3; iter++) {
    // 人物 vs 静的物体
    for (const m of list) {
      const sc = m.scale ? m.scale[0] : 1;
      const sp = Math.hypot(m.vx, m.vz);
      const yaw = sp > 1e-4 ? Math.atan2(m.vx, m.vz) : 0;
      const shape = makeBoxShape(CHAR_SHAPE.hx * sc, CHAR_SHAPE.hz * sc, yaw);
      for (const c of statics) {
        const hit = shapeContact(shape, m.x, m.z, c, c.x, c.z);
        if (!hit) continue;
        const mat = combineMat(charMat, c.mat);
        respondDynamicVsStatic(m, hit[0], hit[1], hit[2], mat);
      }
    }
    // 人物同士
    for (let i = 0; i < list.length; i++) {
      const a = list[i];
      for (let j = i + 1; j < list.length; j++) {
        const b = list[j];
        const sa = a.scale ? a.scale[0] : 1;
        const sb = b.scale ? b.scale[0] : 1;
        const yawA = Math.hypot(a.vx, a.vz) > 1e-4 ? Math.atan2(a.vx, a.vz) : 0;
        const yawB = Math.hypot(b.vx, b.vz) > 1e-4 ? Math.atan2(b.vx, b.vz) : 0;
        const shapeA = makeBoxShape(CHAR_SHAPE.hx * sa, CHAR_SHAPE.hz * sa, yawA);
        const shapeB = makeBoxShape(CHAR_SHAPE.hx * sb, CHAR_SHAPE.hz * sb, yawB);
        const hit = shapeContact(shapeA, a.x, a.z, shapeB, b.x, b.z);
        if (!hit) continue;
        respondDynamicVsDynamic(a, b, hit[0], hit[1], hit[2], combineMat(charMat, charMat));
      }
    }
  }
  // 境界の反射 + 最低速度・最高速度のクランプ（Rust 版と同じ）
  for (const m of list) {
    if (m.x < minx) {
      m.x = minx;
      if (m.vx < 0) m.vx = -m.vx;
    } else if (m.x > maxx) {
      m.x = maxx;
      if (m.vx > 0) m.vx = -m.vx;
    }
    if (m.z < minz) {
      m.z = minz;
      if (m.vz < 0) m.vz = -m.vz;
    } else if (m.z > maxz) {
      m.z = maxz;
      if (m.vz > 0) m.vz = -m.vz;
    }
    const sp = Math.hypot(m.vx, m.vz);
    if (sp < 2.0) {
      if (sp > 1e-4) {
        m.vx *= 2.0 / sp;
        m.vz *= 2.0 / sp;
      } else {
        m.vx = 2.0;
        m.vz = 0;
      }
    } else if (sp > 5.5) {
      m.vx *= 5.5 / sp;
      m.vz *= 5.5 / sp;
    }
  }
}

// プレイヤー（1人称）の移動先を、静的物体・NPC・他プレイヤーと衝突しない
// 位置に補正する。壁に沿って滑れるよう押し出しのみ行う。
function resolvePlayerMove(fromX, fromZ, dx, dz, yaw = 0) {
  const total = Math.hypot(dx, dz);
  if (total <= 1e-9) return [fromX, fromZ];
  const steps = Math.max(1, Math.ceil(total / 0.12));
  let x = fromX;
  let z = fromZ;
  const sx = dx / steps;
  const sz = dz / steps;
  const playerMat = matOf('player');
  for (let st = 0; st < steps; st++) {
    x += sx;
    z += sz;
    const playerShape = makeBoxShape(CHAR_SHAPE.hx, CHAR_SHAPE.hz, yaw);
    for (let pass = 0; pass < 4; pass++) {
      let hit = false;
      for (const c of worldColliders) {
        const r = shapeContact(playerShape, x, z, c, c.x, c.z);
        if (r) {
          const corr = correctionOf(combineMat(playerMat, c.mat));
          x -= r[0] * r[2] * corr;
          z -= r[1] * r[2] * corr;
          hit = true;
        }
      }
      for (const n of npcColliders) {
        const r = shapeContact(playerShape, x, z, n.shape, n.x, n.z);
        if (r) {
          const mat = combineMat(playerMat, matOf('char'));
          const corr = correctionOf(mat);
          x -= r[0] * r[2] * corr;
          z -= r[1] * r[2] * corr;
          hit = true;
        }
      }
      for (const n of otherPlayers) {
        const r = shapeContact(playerShape, x, z, n.shape, n.x, n.z);
        if (r) {
          const mat = combineMat(playerMat, matOf('player'));
          const corr = correctionOf(mat);
          x -= r[0] * r[2] * corr;
          z -= r[1] * r[2] * corr;
          hit = true;
        }
      }
      if (!hit) break;
    }
  }
  return [x, z];
}

function createSim() {
  const meshCount = world.meshVertexCounts.length;
  const staticByChunk = new Map();
  const staticCount = new Map();
  const collidersByChunk = new Map();
  const serverMoving = new Map();
  for (const ch of world.chunks) {
    const cid = ch.id;
    const rawStatics = world.staticByChunk[String(cid)];
    staticByChunk.set(cid, flattenInstances(rawStatics, meshCount));
    staticCount.set(cid, rawStatics.length);
    collidersByChunk.set(cid, worldCollidersByChunk.get(cid) || []);
    serverMoving.set(cid, world.movingByChunk[String(cid)].map((m) => ({ ...m })));
  }
  const s = {
    dt: 1 / 60,
    step: 0,
    round: 3,
    acc: 0,
    received: new Map(),
    serverMoving,
    staticByChunk,
    staticCount,
    sent: [0, 0, 0],
    skipped: [0, 0, 0],
    bytes: [0, 0, 0],
    recvCount: new Map(world.chunks.map((c) => [c.id, 0])),
    lastRound: new Map(world.chunks.map((c) => [c.id, 0])),
  };
  s.time = () => s.step * s.dt;

  function deliver(ch, round) {
    const cid = ch.id;
    const tier = ch.tier;
    const list = serverMoving.get(cid);
    const moving = list.map((m) => ({
      mesh: m.mesh,
      x: m.x,
      z: m.z,
      baseY: m.baseY,
      vx: m.vx,
      vz: m.vz,
      scale: m.scale,
      color: m.color,
    }));
    const count = staticCount.get(cid) + moving.length;
    s.received.set(cid, {
      round,
      staticByMesh: staticByChunk.get(cid),
      moving,
    });
    s.sent[tier]++;
    s.bytes[tier] += 48 + 66 * count;
    s.recvCount.set(cid, s.recvCount.get(cid) + 1);
    s.lastRound.set(cid, round);
  }

  function stepRound(round) {
    for (const ch of world.chunks) {
      const stag = STAGGER[ch.tier];
      if (stag === 1 || round % stag === ch.id % stag) deliver(ch, round);
      else s.skipped[ch.tier]++;
    }
  }

  // Rust 版と同じく、表示前に round 0..=3 の配信を行う
  for (let r = 0; r <= 3; r++) stepRound(r);

  s.advance = function (dt) {
    s.acc += Math.min(dt, 0.1);
    let n = 0;
    while (s.acc >= s.dt && n < 4) {
      s.acc -= s.dt;
      n++;
      s.step++;
      for (const ch of world.chunks) {
        const list = serverMoving.get(ch.id);
        for (const m of list) {
          m.x += m.vx * s.dt;
          m.z += m.vz * s.dt;
        }
        collideLocalChunk(list, collidersByChunk.get(ch.id), ch);
      }
      s.round++;
      stepRound(s.round);
    }
  };
  return s;
}

// ===== 描画 =====

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

function updateFreeCamera(dt) {
  if (viewMode === 'fp') {
    // 1人称: WASD で地形の上を歩く（A/D は横移動、Q/E は上下しない）
    const speed = 12 * dt;
    const sy = Math.sin(fp.yaw);
    const cy = Math.cos(fp.yaw);
    const fwd = [-sy, -cy];
    const right = [cy, -sy];
    let dx = 0;
    let dz = 0;
    if (keys[0]) {
      dx += fwd[0];
      dz += fwd[1];
    }
    if (keys[1]) {
      dx -= fwd[0];
      dz -= fwd[1];
    }
    if (keys[2]) {
      dx -= right[0];
      dz -= right[1];
    }
    if (keys[3]) {
      dx += right[0];
      dz += right[1];
    }
    const l = Math.hypot(dx, dz);
    if (l > 0) {
      const [nx, nz] = resolvePlayerMove(fp.x, fp.z, (dx / l) * speed, (dz / l) * speed, fp.yaw);
      fp.x = clamp(nx, -10, 200);
      fp.z = clamp(nz, -20, 75);
    }
    return;
  }
  const speed = Math.max(cam.dist * 0.45, 20) * dt;
  const sy = Math.sin(cam.yaw);
  const cy = Math.cos(cam.yaw);
  const fwd = [-sy, 0, -cy];
  const right = [cy, 0, -sy];
  const t = cam.target;
  if (keys[0]) {
    t[0] += fwd[0] * speed;
    t[2] += fwd[2] * speed;
  }
  if (keys[1]) {
    t[0] -= fwd[0] * speed;
    t[2] -= fwd[2] * speed;
  }
  if (keys[2]) {
    t[0] -= right[0] * speed;
    t[2] -= right[2] * speed;
  }
  if (keys[3]) {
    t[0] += right[0] * speed;
    t[2] += right[2] * speed;
  }
  if (keys[4]) t[1] -= speed;
  if (keys[5]) t[1] += speed;
  t[0] = clamp(t[0], -20, 200);
  t[1] = clamp(t[1], 0, 60);
  t[2] = clamp(t[2], -20, 80);
}

function currentPose() {
  if (tour.active) return tourPose(tour.t);
  if (viewMode === 'fp') return fpPose();
  return {
    target: cam.target,
    yaw: cam.yaw,
    pitch: cam.pitch,
    dist: cam.dist,
    fov: cam.fov,
  };
}

function renderFrame(time, dt) {
  if (!tour.active) updateFreeCamera(dt);
  resizeCanvas();
  const aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
  const pose = currentPose();
  const { vp, eye, eyeY } = buildViewProj(pose, aspect);

  const meshCount = meshes.length;
  const lists = new Array(meshCount).fill(null);
  const pushArr = (mi, arr) => {
    let dst = lists[mi];
    if (!dst) {
      dst = [];
      lists[mi] = dst;
    }
    for (let i = 0; i < arr.length; i++) dst.push(arr[i]);
  };

  // 地形・水面・空・太陽
  for (let mi = 0; mi < meshCount; mi++) {
    if (alwaysByMesh[mi]) pushArr(mi, alwaysByMesh[mi]);
  }
  // 周囲の植生（クライアント専用）
  for (let mi = 0; mi < meshCount; mi++) {
    if (ambientByMesh[mi]) pushArr(mi, ambientByMesh[mi]);
  }
  // 雲（ゆっくり流れる）
  const cloudMesh = world.cloudMesh;
  if (!lists[cloudMesh]) lists[cloudMesh] = [];
  const cloudArr = lists[cloudMesh];
  for (let ci = 0; ci < world.clouds.length; ci++) {
    const cl = world.clouds[ci];
    const drift = ((time * 0.8 + ci * 31.0) % 300.0 - 60.0) * 0.25;
    const cx = cl.center[0] + drift;
    for (const p of cl.puffs) {
      cloudArr.push(
        cx + p.o[0], cl.center[1] + p.o[1], cl.center[2] + p.o[2],
        p.scale[0], p.scale[1], p.scale[2],
        0, 0, 0, 1,
        p.color[0], p.color[1], p.color[2], p.color[3],
      );
    }
  }
  // クライアントが受信したスナップショットのエンティティ
  // 実クラスタ接続中はサーバが間引いた ClientSnapshot のインスタンスを
  // そのまま描き、未接続時はローカルシミュレーションで再現する。
  const serverLive = server.status === 'open' && Object.keys(server.chunks).length > 0;
  const pushOne = (mi, flat) => {
    let dst = lists[mi];
    if (!dst) {
      dst = [];
      lists[mi] = dst;
    }
    for (let i = 0; i < flat.length; i++) dst.push(flat[i]);
  };
  renderedMoving = [];
  npcColliders = [];
  otherPlayers = [];
  if (serverLive) {
    const nowMs = performance.now();
    const renderMs = nowMs + (server.clockOffsetMs || 0) - INTERP_DELAY;
    for (const rec of Object.values(server.chunks)) {
      for (const s of rec.statics || []) pushOne(s.mesh, s.flat);
      for (const m of rec.moving || []) {
        // 15Hz の tick をそのまま描くとカクつくので、受信履歴から補間した位置で描く
        let flat = m.flat;
        if (rec.interp && m.id != null) {
          const p = interpMoving(rec.interp.get(m.id), renderMs);
          if (p) {
            flat = m.flat.slice();
            flat[0] = p[0];
            flat[1] = p[1];
            flat[2] = p[2];
          }
        }
        if (m.id != null) renderedMoving.push({ id: m.id, pos: [flat[0], flat[1], flat[2]] });
        const nScale = flat[3] || 1;
        const nYaw = 2 * Math.atan2(flat[7], flat[9]);
        npcColliders.push({
          x: flat[0],
          z: flat[2],
          shape: makeBoxShape(CHAR_SHAPE.hx * nScale, CHAR_SHAPE.hz * nScale, nYaw),
        });
        pushOne(m.mesh, flat);
      }
    }
    // 他の接続プレイヤーをキャラクターモデルとして描画・当たり判定登録
    if (server.playerInterp) {
      for (const [pid, st] of server.playerInterp) {
        if (pid === server.playerId) continue;
        const pp = interpPlayer(st, renderMs);
        if (!pp) continue;
        const px = pp[0];
        const pz = pp[1];
        const pyaw = pp[2];
        const gy = groundY(px, pz) + 0.02;
        const qy = Math.sin(pyaw * 0.5);
        const qw = Math.cos(pyaw * 0.5);
        const pidNum = Math.abs(Number(pid) || 0);
        const mi = charMeshBase + (pidNum % 6);
        let dst = lists[mi];
        if (!dst) {
          dst = [];
          lists[mi] = dst;
        }
        dst.push(px, gy, pz, 1, 1, 1, 0, qy, 0, qw, 1, 1, 1, 1);
        otherPlayers.push({
          x: px,
          z: pz,
          yaw: pyaw,
          shape: makeBoxShape(CHAR_SHAPE.hx, CHAR_SHAPE.hz, pyaw),
        });
      }
    }
  } else {
    for (const ch of world.chunks) {
      const rec = sim.received.get(ch.id);
      if (!rec) continue;
      for (let mi = 0; mi < meshCount; mi++) {
        const src = rec.staticByMesh[mi];
        if (src) pushArr(mi, src);
      }
      for (const m of rec.moving) {
        const speed = Math.hypot(m.vx, m.vz);
        const yaw = speed > 0.15 ? Math.atan2(m.vx, m.vz) : 0;
        const sc = m.scale ? m.scale[0] : 1;
        npcColliders.push({
          x: m.x,
          z: m.z,
          shape: makeBoxShape(CHAR_SHAPE.hx * sc, CHAR_SHAPE.hz * sc, yaw),
        });
        const bob = speed > 0.15
          ? 0.05 * Math.abs(Math.sin(time * 7.5 + m.x * 0.7 + m.z * 0.5))
          : 0;
        const qy = Math.sin(yaw * 0.5);
        const qw = Math.cos(yaw * 0.5);
        let dst = lists[m.mesh];
        if (!dst) {
          dst = [];
          lists[m.mesh] = dst;
        }
        dst.push(
          m.x, m.baseY + bob, m.z,
          m.scale[0], m.scale[1], m.scale[2],
          0, qy, 0, qw,
          m.color[0], m.color[1], m.color[2], m.color[3],
        );
      }
    }
  }

  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(program);
  gl.uniformMatrix4fv(uniforms.vp, false, vp);
  gl.uniform3fv(uniforms.light, LIGHT);
  gl.uniform4f(uniforms.fog, world.fog.start, world.fog.end, world.fog.strength, 1.0);
  gl.uniform3fv(uniforms.fogColor, world.fog.color);

  for (let mi = 0; mi < meshCount; mi++) {
    const arr = lists[mi];
    if (!arr || arr.length === 0) continue;
    const mesh = meshes[mi];
    gl.bindVertexArray(mesh.vao);
    const data = new Float32Array(arr);
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.ibo);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, mesh.count, arr.length / 14);
  }
  gl.bindVertexArray(null);

  return {
    vp,
    pose: { ...pose, eyeY },
  };
}

// ===== ラベル・HUD =====

let chunkLabels = [];
let vpMarker = null;

function initLabels() {
  chunkLabels = world.chunks.map((ch) => {
    const el = document.createElement('div');
    el.className = 'world-label';
    labelsRoot.appendChild(el);
    return { ch, el };
  });
  vpMarker = document.createElement('div');
  vpMarker.className = 'viewpoint';
  vpMarker.innerHTML = '<span class="vp-text">視点</span>';
  labelsRoot.appendChild(vpMarker);
}

function chunkTierName(ch) {
  const rec = server.status === 'open' ? server.chunks[ch.id] : null;
  if (rec && Number.isInteger(rec.tier)) return TIERS[rec.tier];
  return TIERS[ch.tier];
}

function updateLabels(vp) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  for (const { ch, el } of chunkLabels) {
    const cx = (ch.min[0] + ch.max[0]) / 2;
    const p = projectPoint(vp, [cx, 0.4, 58.0], w, h);
    if (!p || p[0] < -120 || p[0] > w + 120 || p[1] < -60 || p[1] > h + 60) {
      el.style.display = 'none';
    } else {
      el.style.display = 'block';
      el.style.left = `${p[0]}px`;
      el.style.top = `${p[1]}px`;
      const t = chunkTierName(ch);
      el.textContent = `C${ch.id} ${t}`;
      el.className = `world-label ${t}`;
    }
  }
  // 視点マーカーは 3人称のときのユーザー視点（注視点）に追従する。
  // 1人称では自分自身が視点なので表示しない（ツアー中は 3人称カメラ）。
  if (viewMode === 'fp' && !tour.active) {
    vpMarker.style.display = 'none';
    return;
  }
  const vpPos = tour.active ? currentPose().target : cam.target;
  const q = projectPoint(vp, [vpPos[0], 0.6, vpPos[2]], w, h);
  if (!q || q[0] < -40 || q[0] > w + 40 || q[1] < -40 || q[1] > h + 40) {
    vpMarker.style.display = 'none';
  } else {
    vpMarker.style.display = 'block';
    vpMarker.style.left = `${q[0]}px`;
    vpMarker.style.top = `${q[1]}px`;
  }
}

function buildHudHtml(pose, time) {
  const n0 = (x) => Math.round(x);
  const serverLive = server.status === 'open' && Object.keys(server.chunks).length > 0;
  let conn;
  if (server.status === 'open') {
    conn = `実クラスタ接続済み — ユーザー ${server.clients}人が参加中`;
  } else if (server.status === 'connecting') {
    conn = '実クラスタに接続中…（失敗時はローカル再現にフォールバック）';
  } else if (server.status === 'disabled') {
    conn = '実クラスタ接続: 無効（?server=0）— ローカルシミュレーション';
  } else {
    conn = '実クラスタ未接続 — ローカルシミュレーションで再現中';
  }
  const roundShown = serverLive ? server.round : sim.round;
  let html = '';
  html += `<div class="row">${conn}</div>`;
  const upos = userPosition();
  html += `<div class="row">round ${roundShown} / step ${sim.step} / sim ${time.toFixed(2)}s   ユーザー位置 (${n0(upos[0])}, ${n0(upos[1])}, ${n0(upos[2])})</div>`;
  if (viewMode === 'fp' && !tour.active) {
    html += `<div class="row">1人称 — x ${n0(fp.x)} / z ${n0(fp.z)} / 向き ${(fp.yaw * 180 / Math.PI).toFixed(0)}° / 目線 ${n0(upos[1])}m</div>`;
    html += '<div class="row muted">WASD=歩く / ドラッグ=見回す / ホイール=画角 / V=3人称⇔1人称</div>';
  } else {
    html += `<div class="row">3人称カメラ 注視点 (${n0(pose.target[0])}, ${n0(pose.target[1])}, ${n0(pose.target[2])}) / 距離 ${n0(pose.dist)}m / 高さ ${n0(pose.eyeY)}</div>`;
  }
  html += '<div class="sep"></div>';
  for (const ch of world.chunks) {
    const rec = serverLive ? server.chunks[ch.id] : null;
    const tn = chunkTierName(ch);
    const owner = ch.owner === 0 ? 'A' : 'B';
    const count = rec ? rec.count : sim.staticCount.get(ch.id) + sim.serverMoving.get(ch.id).length;
    const lastRound = rec ? rec.round : sim.lastRound.get(ch.id);
    const recvN = rec ? (rec.recv || 0) : sim.recvCount.get(ch.id);
    // 視点（カメラ注視点）からチャンク境界までの距離（サーバと同じ定義）
    const dx = Math.max(ch.min[0] - pose.target[0], 0, pose.target[0] - ch.max[0]);
    const dy = Math.max(ch.min[1] - pose.target[1], 0, pose.target[1] - ch.max[1]);
    const dz = Math.max(ch.min[2] - pose.target[2], 0, pose.target[2] - ch.max[2]);
    const dist = Math.hypot(dx, dy, dz);
    html += `<div class="row"><span class="${tn}">C${ch.id} [${owner}]</span> 距離 ${n0(dist)}m <span class="${tn}">${tn}（${RATE[rec ? rec.tier : ch.tier]}）</span> 最終 R${lastRound} / 受信 ${recvN}回 / ${count} e</div>`;
  }
  html += '<div class="sep"></div>';
  if (serverLive) {
    html += '<div class="row muted">配信 = 実クラスタ（このユーザーの視点でサーバが near/mid/far を判定・間引き）</div>';
  } else {
    for (let i = 0; i < 3; i++) {
      html += `<div class="row ${TIERS[i]}"><span style="display:inline-block;min-width:4ch">${TIERS[i]}</span> 送信 <span class="num">${sim.sent[i]}</span> 間引き <span class="num">${sim.skipped[i]}</span> <span class="kb">${(sim.bytes[i] / 1000).toFixed(1)}</span> KB</div>`;
    }
  }
  html += '<div class="sep"></div>';
  html += '<div class="row">状態: 視点 [15,12,30] — 近傍は滑らか、遠方はモデルも間引かれる</div>';
  html += serverLive
    ? '<div class="row muted">描画 = 実クラスタから受信した最新スナップショット（WASD で視点を動かすと配信レートが変わる）</div>'
    : '<div class="row muted">描画 = 受信した最新スナップショット（ブラウザ内で near/mid/far 間引きを再現）</div>';
  html += '<div class="row muted">地形=高さフィールド/滑らかな法線/頂点色、空=グラデーションドーム、霧、暖色の太陽光</div>';
  html += '<div class="row muted">モデル=切妻屋根の家・石塔・遺跡・広葉樹/松・岩・水晶・詳細な人物</div>';
  html += `<div class="row">GPU: ${gpuName} / build fp2</div>`;
  return html;
}

// ===== 入力 =====

function initInput() {
  const keyMap = {
    KeyW: 0,
    KeyS: 1,
    KeyA: 2,
    KeyD: 3,
    KeyQ: 4,
    KeyE: 5,
  };
  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.code === 'KeyV' && !e.repeat) {
      stopTour();
      setViewMode(viewMode === 'fp' ? 'tp' : 'fp');
      e.preventDefault();
      return;
    }
    const idx = keyMap[e.code];
    if (idx !== undefined) {
      if (tour.active) stopTour();
      keys[idx] = true;
      e.preventDefault();
    }
  });
  window.addEventListener('keyup', (e) => {
    const idx = keyMap[e.code];
    if (idx !== undefined) keys[idx] = false;
  });
  window.addEventListener('blur', () => {
    for (let i = 0; i < keys.length; i++) keys[i] = false;
  });

  canvas.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    dragging = true;
    dragX = e.clientX;
    dragY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add('grabbing');
    if (tour.active) stopTour();
    e.preventDefault();
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - dragX;
    const dy = e.clientY - dragY;
    dragX = e.clientX;
    dragY = e.clientY;
    if (viewMode === 'fp' && !tour.active) {
      // 1人称: ドラッグで見回す（右へドラッグで右を向く、下へドラッグで見下ろす）
      fp.yaw -= dx * 0.005;
      fp.pitch = clamp(fp.pitch - dy * 0.005, -1.25, 1.25);
    } else {
      cam.yaw -= dx * 0.005;
      cam.pitch = clamp(cam.pitch - dy * 0.005, 0.05, 1.45);
    }
  });
  const endDrag = (e) => {
    if (!dragging) return;
    dragging = false;
    canvas.classList.remove('grabbing');
    try {
      canvas.releasePointerCapture(e.pointerId);
    } catch (_) {
      // ignore
    }
  };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const dy = e.deltaMode === 0 ? e.deltaY / 100 : e.deltaY;
    if (viewMode === 'fp' && !tour.active) {
      // 1人称: ホイールで画角（ズーム）
      fp.fov = clamp(fp.fov + dy * 0.08, 0.55, 1.35);
      return;
    }
    if (tour.active) stopTour();
    cam.dist = clamp(cam.dist * (1 + dy * 0.12), 15, 450);
  }, { passive: false });

  const btnView = $('btn-view');
  const btnTour = $('btn-tour');
  const btnReset = $('btn-reset');
  btnView.addEventListener('click', () => {
    stopTour();
    setViewMode(viewMode === 'fp' ? 'tp' : 'fp');
    btnView.blur();
  });
  btnTour.addEventListener('click', () => {
    if (tour.active) stopTour();
    else startTour(0);
    btnTour.blur();
  });
  btnReset.addEventListener('click', () => {
    stopTour();
    cam.target = [90, 7, 30];
    cam.yaw = 0;
    cam.pitch = 0.33;
    cam.dist = 150;
    cam.fov = 0.88;
    fp.x = FP.x;
    fp.z = FP.z;
    fp.yaw = FP.yaw;
    fp.pitch = FP.pitch;
    fp.fov = FP.fov;
    for (let i = 0; i < keys.length; i++) keys[i] = false;
    btnReset.blur();
  });
}

// ===== メインループ =====

function frame(now) {
  const dt = clamp((now - lastNow) / 1000, 0, 0.1);
  lastNow = now;
  // 実クラスタへの（再）接続と視点送信（失敗時はローカルシミュレーションが続く）
  if (server.status !== 'open' && server.status !== 'disabled'
      && server.status !== 'connecting' && now >= server.reconnectAt) {
    connectServer();
  }
  if (server.status === 'connecting' && server.ws && server.ws.readyState > 1) {
    server.status = server.ws.readyState === 1 ? 'open' : 'closed';
  }
  sendServerViewpoint(now);
  sim.advance(dt);
  if (tour.active) tour.t = (tour.t + dt) % TOUR_LEN;
  const time = sim.time();
  const { vp, pose } = renderFrame(time, dt);
  updateLabels(vp);
  hudTimer += dt;
  if (hudTimer >= 0.08) {
    hudTimer = 0;
    hudBody.innerHTML = buildHudHtml(pose, time);
  }
  requestAnimationFrame(frame);
}

async function main() {
  try {
    const assets = await loadAssets();
    world = assets.w;
    floats = assets.f;
    initWorldColliders();
    initGL();
    buildMeshes();
    sim = createSim();
    initLabels();
    initInput();
    updateTourButton();

    const params = new URLSearchParams(location.search);
    if (params.get('hud') === '0') {
      $('hud').style.display = 'none';
      $('node-labels').style.display = 'none';
    }
    if (params.has('tour')) {
      const t0 = parseFloat(params.get('t') || '0');
      startTour(Number.isFinite(t0) ? t0 : 0);
    }
    connectServer();

    window.__krapition = {
      world,
      get sim() { return sim; },
      cam,
      fp,
      get viewMode() { return viewMode; },
      setViewMode,
      groundY,
      worldH,
      tour,
      keys,
      server,
      interpMoving,
      INTERP_DELAY,
      get renderedMoving() { return renderedMoving; },
      get worldColliders() { return worldColliders; },
      get npcColliders() { return npcColliders; },
      get otherPlayers() { return otherPlayers; },
      get materials() { return gameMaterials; },
      resolvePlayerMove,
      shapeContact,
      makeBoxShape,
      connectServer,
      startTour,
      stopTour,
      tourPose,
      get state() {
        const serverLive = server.status === 'open' && Object.keys(server.chunks).length > 0;
        return {
          viewMode,
          fp: { x: fp.x, y: groundY(fp.x, fp.z) + FP.eyeH, z: fp.z, yaw: fp.yaw, pitch: fp.pitch, fov: fp.fov },
          step: sim.step,
          round: serverLive ? server.round : sim.round,
          server: { status: server.status, clients: server.clients, chunks: serverLive
            ? Object.fromEntries(Object.entries(server.chunks).map(([id, r]) => [id, {
              round: r.round,
              tier: r.tier,
              recv: r.recv || 0,
              count: r.count || 0,
              statics: (r.statics || []).length,
              moving: (r.moving || []).length,
            }])) : null },
          received: [...sim.received.entries()].map(([id, r]) => ({
            id,
            round: r.round,
            moving: r.moving.length,
          })),
          cam: { target: [...cam.target], yaw: cam.yaw, pitch: cam.pitch, dist: cam.dist },
          playerId: server.playerId,
          players: server.players.length,
          otherPlayers: otherPlayers.length,
        };
      },
    };

    loading.classList.add('hidden');
    lastNow = performance.now();
    requestAnimationFrame(frame);
  } catch (err) {
    console.error(err);
    loading.classList.remove('hidden');
    loading.classList.add('error');
    loading.textContent = '読み込みに失敗しました:\n' + (err && err.message ? err.message : String(err));
  }
}

main();
