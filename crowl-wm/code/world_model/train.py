"""训练入口（标准端到端，无 R-round 冻结）。

用法：
    python train.py --smoke        # 架构自检：2 步合成数据前向/反向，不训练
    python train.py --train        # 正式训练（需先采集 data/replay 数据；默认不运行）

⚠️ 按用户规矩：写完代码不擅自启训。--train 已就绪，但需用户明确确认后再跑。
"""

from __future__ import annotations

import os
import re
import glob
import argparse
import time

import torch
from logging_utils import log

from config import Config, SMOKE
from models import WorldModel, residual_compose
from data import ReplayBuffer, synthetic_batch


def build_model(cfg: Config) -> WorldModel:
    model = WorldModel(cfg)
    device = cfg.device_resolved()
    model.to(device)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("train", "build_model", device=device, params_M=round(n, 2),
             vox_res=cfg.vox_res)
    return model


def train_step(model: WorldModel, opt, batch: dict, cfg: Config):
    opt.zero_grad(set_to_none=True)
    losses = model.total_loss(batch)
    losses["total"].backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    opt.step()
    return losses, grad_norm


def smoke_test(cfg: Config):
    """架构自检：合成数据跑 2 步前向+反向，验证可训练、梯度有限。非训练。"""
    log.start("smoke_test", note="architecture self-check, NOT training")
    model = build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    device = cfg.device_resolved()
    for i in range(2):
        batch = synthetic_batch(cfg, device=device)
        losses, gnorm = train_step(model, opt, batch, cfg)
        log.info("smoke", f"step{i}",
                 total=round(losses["total"].item(), 4),
                 recon=round(losses["recon"].item(), 4),
                 kl=round(losses["kl"].item(), 4),
                 stab=round(losses["stab"].item(), 4),
                 reward=round(losses["reward"].item(), 4),
                 actor=round(losses["actor"].item(), 4),
                 critic=round(losses["critic"].item(), 4),
                 grad_norm=round(gnorm.item(), 3))
        if not torch.isfinite(losses["total"]):
            raise RuntimeError("loss 非有限，架构有 bug")
    log.stop("smoke_test", note="OK: 前向/反向通过，梯度有限")
    print("\n✅ smoke 通过：模型可构建、可反向、梯度有限。")


def occ_fidelity(model: WorldModel, cfg: Config, device: str) -> dict:
    """真实场景 -> 后验重建 -> 占据体素保真度（监控「重建擦除」是否修复）。阈值 0.5 一致口径看趋势。"""
    import glob
    import json
    from scene_raster import state_to_voxel
    raws = sorted(glob.glob(os.path.join(cfg.raw_dir, "*.json")))
    if not raws:
        return {}
    with open(raws[0], encoding="utf-8") as fh:
        ep = json.load(fh)
    vox = state_to_voxel(ep["steps"][0]["objects"], vox_res=cfg.vox_res)
    obs = torch.as_tensor(vox, dtype=torch.float32, device=device).unsqueeze(0)
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        e = model.encoder(obs)
        z, _ = model.rssm.posterior_only(
            torch.zeros(1, cfg.deter, device=device), e, training=False)
        # v5 残差口径：零基（prev=0）+ 从零重建能力测试（prev=自身时指标平凡）
        zero_dyn = torch.zeros(1, cfg.stoch * cfg.classes, device=device)
        delta = model.decoder(torch.cat([zero_dyn, z.reshape(1, -1)], dim=-1))
        prev0 = torch.zeros(1, cfg.vox_channels, cfg.vox_res, cfg.vox_res, cfg.vox_res, device=device)
        rec = residual_compose(prev0, delta)
        fid = {"occ_in": int((obs[0, 0] > 0.5).sum()),
               "occ_out": int((torch.sigmoid(rec[0, 0]) > 0.5).sum())}
    if was_training:
        model.train()
    return fid


def find_latest_ckpt(cfg: Config):
    """返回 ckpt_dir 中最新的 wm_step_*.pt（按 step 升序取最后一个）；无则 None。"""
    cks = sorted(glob.glob(os.path.join(cfg.ckpt_dir, "wm_step_*.pt")))
    return cks[-1] if cks else None


def train(cfg: Config, max_steps: int = 0, resume: bool = False):
    """正式训练循环（需 data/replay 有真实采集数据）。默认不调用。

    max_steps: 0 表示无限训练；>0 时达到即停止（用于本地点测/可控停止）。
    resume: True 时从 ckpt_dir 最新 wm_step_*.pt 续训（不丢进度）。
            兼容两种格式：v2 新格式 {step, model, opt} 与 v1 旧格式纯 state_dict
            （旧格式只能恢复权重，Adam 动量从头开始，属轻微扰动可接受）。
    """
    log.start("train", note="REAL TRAINING（需用户确认后运行）",
              max_steps=max_steps, resume=resume)
    model = build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    device = cfg.device_resolved()
    rb = ReplayBuffer(cfg.replay_dir, cfg.replay_capacity)
    if len(rb) == 0:
        log.warn("train", "ReplayBuffer 为空，请先运行 env/threejs_env/env.js 采集数据")
        return
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    log.info("train", "data_ready", episodes=len(rb), batch=cfg.batch,
             seq_len=cfg.seq_len)
    step = 0
    if resume:
        ck = find_latest_ckpt(cfg)
        if ck:
            payload = torch.load(ck, map_location=device, weights_only=False)
            if isinstance(payload, dict) and "model" in payload:
                model.load_state_dict(payload["model"])
                opt.load_state_dict(payload["opt"])
                step = int(payload.get("step", 0))
            else:
                model.load_state_dict(payload)
                m = re.search(r"step_(\d+)", ck)
                step = int(m.group(1)) if m else 0
            log.info("train", "resumed", ckpt=os.path.basename(ck), step=step)
        else:
            log.warn("train", "resume 未找到任何 ckpt，从头训练")
    while True:
        t0 = time.time()
        batch = rb.sample(cfg.batch, cfg.seq_len, device=device)
        losses, gnorm = train_step(model, opt, batch, cfg)
        step += 1
        if step % 10 == 0:
            mem = torch.cuda.memory_allocated(device) / 1e9 if device == "cuda" else 0.0
            log.info("train", f"step{step}",
                     total=round(losses["total"].item(), 4),
                     recon=round(losses["recon"].item(), 4),
                     kl=round(losses["kl"].item(), 4),
                     stab=round(losses["stab"].item(), 4),
                     actor=round(losses["actor"].item(), 4),
                     critic=round(losses["critic"].item(), 4),
                     grad_norm=round(gnorm.item(), 3),
                     gpu_mem_GB=round(mem, 2),
                     sec=round(time.time() - t0, 2))
        if step % 1000 == 0:
            ckpt = os.path.join(cfg.ckpt_dir, f"wm_step_{step:07d}.pt")
            torch.save({"step": step, "model": model.state_dict(),
                        "opt": opt.state_dict()}, ckpt)
            fid = occ_fidelity(model, cfg, device)
            log.info("train", "checkpoint", step=step, path=os.path.basename(ckpt),
                     **fid)
        if max_steps and step >= max_steps:
            log.info("train", "reached max_steps, stop", step=step)
            break
    log.stop("train", steps=step)


def main():
    ap = argparse.ArgumentParser(description="3D 潜空间世界模型训练")
    ap.add_argument("--smoke", action="store_true", help="架构自检（2步，非训练）")
    ap.add_argument("--train", action="store_true", help="正式训练（需数据，默认不运行）")
    ap.add_argument("--vox_res", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=0,
                    help="最大训练步数，0=无限（用于本地点测/可控停止）")
    ap.add_argument("--resume", action="store_true",
                    help="从 ckpt_dir 最新 wm_step_*.pt 续训（不丢进度）")
    args = ap.parse_args()

    cfg = Config()
    if args.smoke:
        cfg = SMOKE
    if args.vox_res:
        cfg.vox_res = args.vox_res
    if args.lr:
        cfg.lr = args.lr
    if args.batch:
        cfg.batch = args.batch

    log.start("WorldModelTrainer",
              mode="smoke" if args.smoke else ("train" if args.train else "none"),
              batch=cfg.batch, max_steps=args.max_steps, resume=args.resume)
    if args.smoke:
        smoke_test(cfg)
    elif args.train:
        train(cfg, max_steps=args.max_steps, resume=args.resume)
    else:
        print("请指定 --smoke（架构自检）或 --train（正式训练，需先采集数据）。")
        log.warn("WorldModelTrainer", "未指定运行模式")
    log.stop("WorldModelTrainer")


if __name__ == "__main__":
    main()
