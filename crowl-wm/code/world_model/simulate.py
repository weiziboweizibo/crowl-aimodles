"""3D 场景自回归模拟器：LLM 式下一时刻预测，只是 token 换成 3D 体素场景。

与 LLM 自回归的对应：
    LLM:   token_t --Transformer--> token_{t+1}（输出回灌为输入）
    本模型: 3D场景_t --Encoder3D+RSSM(+a_t)--> z_{t+1} --Decoder3D--> 3D场景_{t+1}
           预测出的场景经后验校正后回灌为下一帧输入，30fps 持续滚动。

闭环单步循环（每帧一次，v3 条件解码）：
    1. [后验校正] z_t ~ q(·|h_t, Encoder(场景_t))   —— 吸收干预与预测误差
    2. [动力学]   h_{t+1}=GRU([z_t, a_{t+1}])，z_{t+1} ~ 先验(h_{t+1})
    3. [条件解码] 场景_{t+1} = Decoder3D([z_{t+1}_prior, z_t_post])
                  —— 场景态直通解码器，干预/保持不经过先验瓶颈
    4. [外部干预] 若 (t+1) 有编辑事件，直接修改刚预测出的场景（下一循环被编码）
    5. 回到 1（场景_{t+1} 成为下一帧输入）

三种驱动方式：
    - 零动作   a=0            -> 世界自主/被动演化预测
    - 动作     aₜ（连续4维）  -> 动作条件交互预测
    - 外部干预 体素编辑事件   -> 外部施加的改变（paint/remove/shift）

用法：
    python world_model/simulate.py --ckpt checkpoints/wm_step_0002000.pt --steps 120 --demo
    python world_model/simulate.py --ckpt ... --bench 300        # 只测帧率，不存盘
    python world_model/simulate.py --ckpt ... --steps 300 --edits configs/demo_edits.json
"""

from __future__ import annotations

import os
import glob
import json
import time
import argparse
import struct
import zlib

import numpy as np
import torch

from logging_utils import log
from config import Config
from models import WorldModel, residual_compose
from scene_raster import state_to_voxel

WORLD_SIZE = 8.0   # 与 env.js / scene_raster 一致（[-4, 4]）


# ----------------------------- 初始场景 -----------------------------
def initial_obs(cfg: Config, device: str, raw_path: str | None = None, step_idx: int = 0) -> torch.Tensor:
    """从 raw JSON 真实场景栅格化出初始 3D 观测 (1,C,R,R,R)。无 raw 则用合成小方块。"""
    if raw_path is None:
        cands = sorted(glob.glob(os.path.join(cfg.raw_dir, "*.json")))
        if cands:
            raw_path = cands[0]
    if raw_path:
        with open(raw_path, "r", encoding="utf-8") as fh:
            ep = json.load(fh)
        vox = state_to_voxel(ep["steps"][step_idx]["objects"], vox_res=cfg.vox_res)
        log.call("initial_obs", src=os.path.basename(raw_path), step=step_idx,
                 occ=int(vox[0].sum()))
        return torch.as_tensor(vox, dtype=torch.float32, device=device).unsqueeze(0)
    # 合成回退：中心一个红方块
    log.warn("initial_obs", "无 raw 数据，使用合成初始场景")
    vox = np.zeros((cfg.vox_channels, cfg.vox_res, cfg.vox_res, cfg.vox_res), np.float32)
    c = cfg.vox_res // 2
    vox[0, c - 1:c + 2, c - 1:c + 2, c - 1:c + 2] = 1.0
    vox[1, c - 1:c + 2, c - 1:c + 2, c - 1:c + 2] = 1.0
    return torch.as_tensor(vox, device=device).unsqueeze(0)


# ----------------------------- 预测帧清理 -----------------------------
def clean_recon(recon: torch.Tensor, occ_thr: float = 0.5) -> torch.Tensor:
    """把解码输出整理成编码器期望的观测分布：占据二值化、rgb 截断。

    occ_thr 可标定：pos_weight 微调会使解码概率整体上偏，
    阈值上移（如 0.7）可恢复稀疏度（工作点标定）。
    """
    occ = (torch.sigmoid(recon[:, 0:1]) > occ_thr).float()
    rgb = recon[:, 1:4].clamp(0.0, 1.0)
    return torch.cat([occ, rgb], dim=1)


# ----------------------------- 外部干预（体素编辑） -----------------------------
def _axis_mask(res: int, lo: float, hi: float) -> torch.Tensor:
    """世界坐标 [lo,hi] -> 某轴的体素索引布尔 (res,)。"""
    coords = np.linspace(-WORLD_SIZE / 2, WORLD_SIZE / 2, res)
    return torch.as_tensor((coords >= lo) & (coords <= hi), device="cpu")


def apply_edit(obs: torch.Tensor, edit: dict) -> torch.Tensor:
    """在体素观测上施加外部干预。obs: (1,C,D,H,W)，返回新观测。

    edit 类型：
      paint  {center:[x,y,z], half:[hx,hy,hz], color:[r,g,b]}  放置/外力生成方块
      remove {center, half}                                    抹除区域
      shift  {delta:[dx,dz]}                                   整体推移（推一把）
    """
    C, R = obs.shape[1], obs.shape[-1]
    kind = edit["type"]
    if kind == "shift":
        dx, dz = edit["delta"]
        kx = int(round(dx / WORLD_SIZE * R))
        kz = int(round(dz / WORLD_SIZE * R))
        obs = obs.clone()
        obs[0] = torch.roll(obs[0], shifts=kx, dims=1)  # D 轴
        obs[0] = torch.roll(obs[0], shifts=kz, dims=3)  # W 轴
        log.info("apply_edit", f"{kind} @step", delta=edit["delta"])
        return obs
    cx, cy, cz = edit["center"]
    hx, hy, hz = edit.get("half", [0.4, 0.4, 0.4])
    mx = _axis_mask(R, cx - hx, cx + hx).to(obs.device)
    my = _axis_mask(R, cy - hy, cy + hy).to(obs.device)
    mz = _axis_mask(R, cz - hz, cz + hz).to(obs.device)
    region = mx.view(-1, 1, 1) & my.view(1, -1, 1) & mz.view(1, 1, -1)  # (D,H,W)
    if kind == "paint":
        color = edit.get("color", [1.0, 0.3, 0.3])
        obs = obs.clone()
        obs[0, 0][region] = 1.0
        for i, ch in enumerate(color):
            obs[0, 1 + i][region] = float(ch)
    elif kind == "remove":
        obs = obs.clone()
        obs[0, 0][region] = 0.0
        obs[0, 1:4][region] = 0.0
    else:
        log.warn("apply_edit", f"未知干预类型 {kind}，忽略")
        return obs
    log.info("apply_edit", f"{kind} @step", center=edit["center"])
    return obs


def load_edits(path: str | None, demo: bool, total_steps: int) -> dict[int, list[dict]]:
    """编辑事件表：{step: [edit, ...]}。JSON 文件或内置 demo。"""
    schedule: dict[int, list[dict]] = {}
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            for ev in json.load(fh):
                schedule.setdefault(int(ev["at_step"]), []).append(ev["edit"])
        log.start("load_edits", src=path, events=len(schedule))
    elif demo:
        s1, s2 = max(1, total_steps // 3), max(2, 2 * total_steps // 3)
        schedule[s1] = [{"type": "paint", "center": [0.0, 0.0, 0.0],
                         "half": [0.6, 0.6, 0.6], "color": [1.0, 0.2, 0.2]}]
        schedule[s2] = [{"type": "shift", "delta": [1.0, 0.0]}]
        log.start("load_edits", src="built-in demo", events=len(schedule))
    return schedule


# ----------------------------- 动作策略 -----------------------------
def action_at(t: int, mode: str, device: str, dim: int = 4) -> torch.Tensor:
    """产生第 t 步动作 (1,A)。zero=被动；random=平滑随机游走；circle=绕圈移动。"""
    if mode == "zero":
        a = np.zeros(dim, np.float32)
    elif mode == "circle":
        ang = 2 * np.pi * t / 60.0
        a = np.array([np.cos(ang) * 0.8, np.sin(ang) * 0.8, 0.0, 0.0], np.float32)
    else:  # random：一阶惯性平滑
        rng = np.random.default_rng(12345 + t)
        a = np.clip(rng.normal(0, 0.5, dim), -1, 1).astype(np.float32)
    return torch.as_tensor(a, device=device).unsqueeze(0)


# ----------------------------- 纯净 PNG 写出（无 PIL 依赖） -----------------------------
def write_png(path: str, rgb: np.ndarray):
    """rgb: (H,W,3) uint8 -> PNG 文件（stdlib zlib+struct）。"""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def projection_png(obs_vox: np.ndarray) -> np.ndarray:
    """俯视投影：occ/rgb 沿 D 轴 max -> (H,W,3) uint8。"""
    occ, rgb = obs_vox[0], obs_vox[1:4]
    mask = (occ > 0.5).any(axis=0)
    col = rgb.max(axis=1).transpose(1, 2, 0)  # (H,W,3)
    out = np.full((*mask.shape, 3), 246, np.uint8)  # 浅蓝白底
    out[mask] = (np.clip(col, 0, 1)[mask] * 255).astype(np.uint8)
    return np.repeat(np.repeat(out, 12, axis=0), 12, axis=1)  # 放大便于观看


# ----------------------------- 模拟器主循环 -----------------------------
def simulate(model: WorldModel, cfg: Config, device: str, args):
    """闭环自回归滚动：30fps 持续在上一帧基础上预测下一帧 3D 场景。"""
    log.start("simulate", ckpt=os.path.basename(args.ckpt), steps=args.steps,
              fps=args.fps, action=args.action, dream=args.dream,
              occ_thr=args.occ_thr)
    model.eval()
    obs = initial_obs(cfg, device, args.raw, args.raw_step)      # (1,C,R,R,R)
    h = torch.zeros(1, cfg.deter, device=device)
    z = torch.zeros(1, cfg.stoch, cfg.classes, device=device)
    z_cond = torch.zeros(1, cfg.stoch * cfg.classes, device=device)  # 场景态条件（直通解码器）
    edits = load_edits(args.edits, args.demo, args.steps)

    frames = [obs[0].cpu().numpy()]        # 帧 k = 时刻 k 的场景（含干预后状态）
    lat_ms, n_frames = [], args.steps
    interval = 1.0 / args.fps
    out_dir = os.path.join(cfg.raw_dir, "..", "sim")
    os.makedirs(out_dir, exist_ok=True)
    png_steps = set(range(0, args.steps, max(1, args.steps // 8)))

    for t in range(n_frames):
        t0 = time.perf_counter()
        with torch.inference_mode():
            if args.dream and t > 0:
                # 纯想象模式：不回灌预测帧，z_cond 自条件于最近先验样本（对照用）
                z_cond = z.reshape(1, -1)
            else:
                # 1) 后验校正：吸收上一帧的干预与预测误差（闭环关键）
                e_t = model.encoder(obs)
                z, _ = model.rssm.posterior_only(h, e_t, training=False)
                z_cond = z.reshape(1, -1)                # 场景态直通解码器
            # 2) 动力学推进 + 3) 残差解码下一帧（基=当前输入场景，Δ=0 即严格保持 → 干预必然持久）
            a_next = action_at(t + 1, args.action, device, cfg.action_dim)
            h, z, _ = model.rssm.imagine_step(h, z, a_next, training=False)
            delta = model.decoder(torch.cat([z.reshape(1, -1), z_cond], dim=-1))
            recon = residual_compose(obs, delta)
        obs = clean_recon(recon, args.occ_thr)       # 预测出 scene_{t+1}
        # 4) 外部干预：施加在 scene_{t+1} 上（下一循环编码时模型可响应）
        for edit in edits.get(t + 1, []):
            obs = apply_edit(obs, edit)
        frames.append(obs[0].cpu().numpy())          # 5) 回灌为下一帧输入（自回归）
        # 5) 30fps 节拍
        dt_ms = (time.perf_counter() - t0) * 1000
        lat_ms.append(dt_ms)
        if dt_ms < interval * 1000 and not args.bench:
            time.sleep(interval - dt_ms / 1000)
        if t % 30 == 0:
            occ_frac = float(obs[0, 0].mean())
            log.info("simulate", f"frame{t}", infer_ms=round(dt_ms, 1),
                     occ_frac=round(occ_frac, 4))
        if not args.bench and t in png_steps:
            write_png(os.path.join(out_dir, f"proj_{t:05d}.png"),
                      projection_png(frames[-1]))

    lat = np.array(lat_ms)
    fps_eff = 1000.0 / lat.mean()
    log.stop("simulate", avg_infer_ms=round(float(lat.mean()), 2),
             p95_ms=round(float(np.percentile(lat, 95)), 2),
             fps_infer=round(float(fps_eff), 1), fps_target=args.fps)
    print(f"\n✅ 模拟完成：{n_frames} 帧 | 平均推理 {lat.mean():.1f}ms/帧 "
          f"(纯推理帧率 {fps_eff:.1f} fps, 目标 {args.fps} fps) | "
          f"p95 {np.percentile(lat, 95):.1f}ms")

    if not args.bench:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        npz = os.path.join(out_dir, f"rollout_{stamp}.npz")
        np.savez_compressed(npz, frames=np.stack(frames).astype(np.float32),
                            latency_ms=lat)
        log.info("simulate", "saved", path=os.path.basename(npz),
                 frames=len(frames))
        print(f"📁 轨迹已保存：{npz}（含 {len(frames)} 帧 3D 体素场景）")
        print(f"📁 俯视投影快照：{out_dir}/proj_*.png")


# ----------------------------- 入口 -----------------------------
def main():
    ap = argparse.ArgumentParser(description="3D 场景自回归模拟器")
    ap.add_argument("--ckpt", type=str, default=None, help="checkpoint 路径（缺省取最新）")
    ap.add_argument("--steps", type=int, default=120, help="模拟帧数")
    ap.add_argument("--fps", type=int, default=30, help="目标帧率")
    ap.add_argument("--action", type=str, default="zero",
                    choices=["zero", "random", "circle"], help="动作模式")
    ap.add_argument("--dream", action="store_true",
                    help="纯想象模式（不回灌预测帧，仅先验滚动）")
    ap.add_argument("--demo", action="store_true", help="内置外部干预演示（放置红块+推移）")
    ap.add_argument("--edits", type=str, default=None, help="外部干预 JSON 事件表")
    ap.add_argument("--raw", type=str, default=None, help="初始场景 raw JSON 路径")
    ap.add_argument("--raw_step", type=int, default=0, help="初始场景取第几步")
    ap.add_argument("--bench", action="store_true", help="基准测试：只测帧率不存盘")
    ap.add_argument("--occ_thr", type=float, default=0.5,
                    help="解码占据阈值（pos_weight 微调后建议 0.7 标定）")
    args = ap.parse_args()

    if args.ckpt is None:
        cands = sorted(glob.glob(os.path.join(Config().ckpt_dir, "wm_step_*.pt")))
        if not cands:
            raise SystemExit("❌ 无 checkpoint，请先训练或指定 --ckpt")
        args.ckpt = cands[-1]

    cfg = Config()
    device = cfg.device_resolved()
    log.start("Simulator", ckpt=os.path.basename(args.ckpt), device=device)
    model = WorldModel(cfg)
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # 兼容两种格式：v2 {step, model, opt} 与 v1 纯 state_dict
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(sd)
    model.to(device)
    log.info("Simulator", "loaded", params_M=round(
        sum(p.numel() for p in model.parameters()) / 1e6, 2))
    simulate(model, cfg, device, args)
    log.stop("Simulator")


if __name__ == "__main__":
    main()
