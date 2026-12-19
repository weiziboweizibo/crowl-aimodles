/**
 * 自定义 Three.js 虚拟 3D 环境（动作条件采集）。
 *
 * 任务：3D 导航 + 拾取目标物并送到投放区。用于生成"真 3D 场景"轨迹，
 * 喂给 world_model（scene_raster 把结构化状态转成体素网格）。
 *
 * v2 双模式支持：
 *   - 自主动力学：一半 episode 含自运动物体（orb 弹跳球 / osc 振荡平台），
 *     世界在零动作下也自身演化 -> 供模型学习"系统本身运作"（被动预测）。
 *   - 被动段：采集时按块(25步)穿插零动作段(action=0)，模型可见"无干预下的世界"。
 *   - 每步输出 self_motion 标志：1=该 episode 有自主动力学，0=纯静态世界。
 *     静态+零动作样本用于 zero-action stability loss（CoCo 式恒等约束）。
 *
 * 运行：node env.js [episodes] [seed]
 * 依赖：three（npm i three，或全局已装）
 * 输出：data/raw/ep_XXXX.json，每步含 objects(真3D状态) + action + reward + continue
 *
 * 注意：仅用 three 的场景图数学(Vector3/Quaternion/Object3D)，不渲染，
 * 因此 Node 直接可跑，无需浏览器/WebGL。
 */

const THREE = require('three');
const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..', '..');
const RAW_DIR = path.join(ROOT, 'data', 'raw');
fs.mkdirSync(RAW_DIR, { recursive: true });

const WORLD = 4.0;        // 世界半边长（[-WORLD, WORLD]）
const N_TARGET = 3;       // 目标物数量
const MAX_STEPS = 200;
const GRAB_R = 0.9;       // 拾取半径
const DROP = [0, 0.2, 0]; // 投放区中心
const N_ORB = 2;          // 自主弹跳球数量（仅 autonomous episode）
const PASSIVE_BLOCK = 25; // 被动段块长（步）
const PASSIVE_P = 0.4;    // 每块为被动段的概率

// 简易确定性随机（便于复现）
let _s = 12345;
function rnd() { _s = (_s * 1103515245 + 12345) & 0x7fffffff; return _s / 0x7fffffff; }
function rrange(a, b) { return a + (b - a) * rnd(); }

function newWorld(seed, autonomous) {
  _s = (seed >>> 0) || 12345;
  const agent = {
    type: 'agent', held: false,
    pos: [-WORLD + 0.5, 0.3, -WORLD + 0.5],
    size: [0.6, 0.6, 0.6], color: [0.2, 0.6, 1.0],
    yaw: 0, quat: [0, 0, 0, 1],
  };
  const targets = [];
  for (let i = 0; i < N_TARGET; i++) {
    targets.push({
      type: 'target', held: false,
      pos: [rrange(-WORLD + 1, WORLD - 1), 0.3, rrange(-WORLD + 1, WORLD - 1)],
      size: [0.5, 0.5, 0.5],
      color: [[1, 0.3, 0.3], [0.3, 1, 0.3], [1, 1, 0.3]][i % 3],
      quat: [0, 0, 0, 1],
    });
  }
  const zone = { type: 'zone', pos: DROP.slice(), size: [1.2, 0.2, 1.2], color: [0.7, 0.7, 0.9], quat: [0, 0, 0, 1] };

  // 自主动力学物体：世界"自己会动"的部分（零动作下也演化）
  const autos = [];
  if (autonomous) {
    for (let i = 0; i < N_ORB; i++) {
      autos.push({
        type: 'orb', kind: 'orb',
        pos: [rrange(-WORLD + 1, WORLD - 1), 0.4, rrange(-WORLD + 1, WORLD - 1)],
        radius: 0.3, size: [0.6, 0.6, 0.6],  // size 为 box 回退近似，栅格优先用 radius
        vel: [rrange(0.05, 0.15) * (rnd() < 0.5 ? -1 : 1),
              rrange(0.05, 0.15) * (rnd() < 0.5 ? -1 : 1)],
        color: [0.55, 0.35, 1.0], quat: [0, 0, 0, 1],
      });
    }
    const oscZ = rrange(-WORLD + 1, WORLD - 1);
    autos.push({
      type: 'osc', kind: 'osc',
      pos: [0, 0.3, oscZ], baseX: 0, amp: 1.4,
      phase: rrange(0, 6.283), freq: 0.08,
      size: [0.8, 0.2, 0.8], color: [1.0, 0.6, 0.2], quat: [0, 0, 0, 1],
    });
    console.log(`[env] autonomous world: ${N_ORB} orbs + 1 oscillator (self_motion=1)`);
  }
  return { agent, targets, zone, autos, held: [] };
}

// 自主物体演化：每步都执行，与动作无关（世界自身的运作）
function stepAutonomous(world) {
  for (const o of world.autos) {
    if (o.kind === 'orb') {
      const lim = WORLD - o.radius - 0.05;
      o.pos[0] += o.vel[0]; o.pos[2] += o.vel[1];
      if (o.pos[0] > lim) { o.pos[0] = lim; o.vel[0] *= -1; }
      if (o.pos[0] < -lim) { o.pos[0] = -lim; o.vel[0] *= -1; }
      if (o.pos[2] > lim) { o.pos[2] = lim; o.vel[1] *= -1; }
      if (o.pos[2] < -lim) { o.pos[2] = -lim; o.vel[1] *= -1; }
    } else if (o.kind === 'osc') {
      o.phase += o.freq;
      o.pos[0] = Math.max(-WORLD + 0.6,
        Math.min(WORLD - 0.6, o.baseX + o.amp * Math.sin(o.phase)));
    }
  }
}

function step(world, action) {
  stepAutonomous(world); // 自主演化先于动作执行（每步都发生）
  const [mx, mz, yaw, grab] = action;
  const a = world.agent;
  a.yaw += yaw * 0.25;
  const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), a.yaw);
  a.quat = [q.x, q.y, q.z, q.w];
  const move = new THREE.Vector3(mx, 0, mz).applyQuaternion(q).multiplyScalar(0.35);
  a.pos[0] = Math.max(-WORLD, Math.min(WORLD, a.pos[0] + move.x));
  a.pos[2] = Math.max(-WORLD, Math.min(WORLD, a.pos[2] + move.z));

  let reward = -0.01; // 每步小惩罚，鼓励高效
  let cont = true;

  // 拾取
  if (grab > 0.5) {
    for (const t of world.targets) {
      if (t.held) continue;
      const d = Math.hypot(t.pos[0] - a.pos[0], t.pos[2] - a.pos[2]);
      if (d < GRAB_R) { t.held = true; world.held.push(t); reward += 0.1; break; }
    }
  }
  // 携带者随 agent 移动
  for (const t of world.held) {
    t.pos[0] = a.pos[0]; t.pos[2] = a.pos[2]; t.pos[1] = 0.6;
  }
  // 投放：携带物进入投放区 -> 计分并释放
  for (const t of [...world.held]) {
    const d = Math.hypot(t.pos[0] - DROP[0], t.pos[2] - DROP[2]);
    if (d < 0.8) { t.held = false; reward += 1.0; world.held.splice(world.held.indexOf(t), 1); }
  }

  const done = world.targets.every(t => !t.held) && world.held.length === 0 && deliveredCount(world) === N_TARGET;
  if (done) cont = false;
  return { reward, cont, done };
}

function deliveredCount(world) {
  // 已投放次数用静态计数（简化：以是否曾进入投放区为准，此处用 held 为 0 且到达过）
  return world._delivered || 0;
}

function objectsOf(world) {
  return [world.zone, world.agent, ...world.targets, ...(world.autos || [])];
}

function runEpisode(epIdx, seed) {
  const autonomous = epIdx % 2 === 0; // 一半 episode 有自主动力学
  const world = newWorld(seed, autonomous);
  world._delivered = 0;
  const steps = [];
  // 被动段规划：按块划分，整块零动作（学习"系统本身运作"）
  const nBlocks = Math.ceil(MAX_STEPS / PASSIVE_BLOCK);
  const passiveBlock = [];
  for (let b = 0; b < nBlocks; b++) passiveBlock.push(rnd() < PASSIVE_P);
  let passiveSteps = 0;
  for (let t = 0; t < MAX_STEPS; t++) {
    const passive = passiveBlock[Math.floor(t / PASSIVE_BLOCK)];
    // 探索策略：随机动作；被动段强制零动作（不干预世界）
    const action = passive ? [0, 0, 0, 0] : [
      rrange(-1, 1), rrange(-1, 1), rrange(-1, 1), rrange(-1, 1),
    ];
    if (passive) passiveSteps++;
    const { reward, cont, done } = step(world, action);
    if (reward >= 1.0) world._delivered += 1;
    steps.push({
      objects: objectsOf(world).map(o => ({
        type: o.type, pos: o.pos.slice(), size: o.size.slice(),
        color: o.color.slice(), quat: o.quat.slice(), held: !!o.held,
        ...(o.radius !== undefined ? { radius: o.radius } : {}),
      })),
      action, reward, cont: cont ? 1 : 0,
      self_motion: autonomous ? 1 : 0, // 供 zero-action stability loss 使用
    });
    if (done) break;
  }
  const file = path.join(RAW_DIR, `ep_${String(epIdx).padStart(4, '0')}.json`);
  fs.writeFileSync(file, JSON.stringify({ steps }));
  console.log(`[env] episode ${epIdx} saved: ${steps.length} steps ` +
    `(autonomous=${autonomous ? 1 : 0}, passive=${passiveSteps}/${steps.length}) -> ${path.basename(file)}`);
  return steps.length;
}

function main() {
  const episodes = parseInt(process.argv[2] || '20', 10);
  const baseSeed = parseInt(process.argv[3] || '1000', 10);
  console.log(`[env] START collecting ${episodes} episodes (Three.js 3D world)`);
  let total = 0;
  for (let i = 0; i < episodes; i++) total += runEpisode(i, baseSeed + i * 7);
  console.log(`[env] STOP collected ${episodes} episodes, ${total} steps total.`);
}

main();
