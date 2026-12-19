"""从已有 checkpoint 快速微调：开启 recon_pos_weight 修复「重建擦除物体」。

用于本地演示前的快速修复训练（区别于 train.py 的从头训练）：
    python world_model/finetune_posw.py --steps 800
产出：checkpoints_ft/ft_step_XXXXXX.pt
"""

from __future__ import annotations

import os
import glob
import json
import time
import argparse

import numpy as np
import torch

from logging_utils import log
from config import Config
from models import WorldModel, residual_compose
from data import ReplayBuffer
from scene_raster import state_to_voxel
from train import train_step


def occ_fidelity(model: WorldModel, cfg: Config, device: str) -> dict:
    """真实场景 -> 后验重建 -> 占据体素保真度（输入 occ 数 vs 重建 occ 数）。"""
    raw = sorted(glob.glob(os.path.join(cfg.raw_dir, "*.json")))[0]
    ep = json.load(open(raw, encoding="utf-8"))
    vox = state_to_voxel(ep["steps"][0]["objects"], vox_res=cfg.vox_res)
    obs = torch.as_tensor(vox, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.inference_mode():
        e = model.encoder(obs)
        z, _ = model.rssm.posterior_only(torch.zeros(1, cfg.deter, device=device), e, training=False)
        # v5 残差口径：零基（prev=0）从零重建能力测试
        zero_dyn = torch.zeros(1, cfg.stoch * cfg.classes, device=device)
        delta = model.decoder(torch.cat([zero_dyn, z.reshape(1, -1)], dim=-1))
        prev0 = torch.zeros(1, cfg.vox_channels, cfg.vox_res, cfg.vox_res, cfg.vox_res, device=device)
        rec = residual_compose(prev0, delta)
        n_in = int((obs[0, 0] > 0.5).sum())
        n_out = int((torch.sigmoid(rec[0, 0]) > 0.5).sum())
    return {"occ_in": n_in, "occ_out": n_out}


def finetune(cfg: Config, init_ckpt: str, steps: int, pos_weight: float | None = None):
    if pos_weight is not None:
        cfg.recon_pos_weight = pos_weight
    log.start("finetune_posw", init=os.path.basename(init_ckpt), steps=steps,
              pos_weight=cfg.recon_pos_weight)
    device = cfg.device_resolved()
    model = WorldModel(cfg)
    model.load_state_dict(torch.load(init_ckpt, map_location="cpu"))
    model.to(device).train()
    log.info("finetune_posw", "resumed", params_M=round(
        sum(p.numel() for p in model.parameters()) / 1e6, 2), device=device)

    rb = ReplayBuffer(cfg.replay_dir, cfg.replay_capacity)
    if len(rb) == 0:
        raise SystemExit("❌ ReplayBuffer 为空")
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    out_dir = os.path.join(cfg.ckpt_dir, "..", "checkpoints_ft")
    os.makedirs(out_dir, exist_ok=True)
    fid0 = occ_fidelity(model, cfg, device)
    log.info("finetune_posw", "fidelity_before", **fid0)
    tag = f"pw{int(cfg.recon_pos_weight)}"

    for step in range(1, steps + 1):
        t0 = time.time()
        batch = rb.sample(cfg.batch, cfg.seq_len, device=device)
        losses, gnorm = train_step(model, opt, batch, cfg)
        if step % 50 == 0 or step == 1:
            log.info("finetune_posw", f"step{step}",
                     recon=round(losses["recon"].item(), 4),
                     kl=round(losses["kl"].item(), 4),
                     stab=round(losses["stab"].item(), 4),
                     grad_norm=round(gnorm.item(), 3),
                     sec=round(time.time() - t0, 2))
        if step % 200 == 0 or step == steps:
            fid = occ_fidelity(model, cfg, device)
            log.info("finetune_posw", "fidelity", step=step, **fid)
            torch.save(model.state_dict(),
                       os.path.join(out_dir, f"ft_{tag}_step_{step:06d}.pt"))
            log.info("finetune_posw", "checkpoint", step=step)

    log.stop("finetune_posw")


def main():
    ap = argparse.ArgumentParser(description="pos_weight 快速微调")
    ap.add_argument("--init", type=str, default=None, help="初始 ckpt（缺省取 checkpoints 最新）")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--pos_weight", type=float, default=None, help="覆盖 cfg.recon_pos_weight")
    args = ap.parse_args()
    if args.init is None:
        cands = sorted(glob.glob(os.path.join(Config().ckpt_dir, "wm_step_*.pt")))
        if not cands:
            raise SystemExit("❌ 无 checkpoint")
        args.init = cands[-1]
    finetune(Config(), args.init, args.steps, args.pos_weight)


if __name__ == "__main__":
    main()
