#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""accept_v5.py — v5 残差解码验收（A 零基重建 / B 静态恒等）。

A. 零基重建：prev=0，从真实场景编码 → 解码 Δ → 合成，occ 应 ≈9（不擦除）
B. 静态恒等：prev=场景自身，零动力学 → Δ 应 ≈0（残差恒等性的直接检验）
"""
import os, sys, glob, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import Config
from models import WorldModel, residual_compose
from scene_raster import state_to_voxel


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    if ckpt is None:
        cands = sorted(glob.glob(os.path.join(Config().ckpt_dir, "wm_step_*.pt")))
        ckpt = cands[-1]
    cfg = Config()
    device = cfg.device_resolved()
    model = WorldModel(cfg)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(sd)
    model.to(device).eval()
    print(f"ckpt={os.path.basename(ckpt)} device={device}")

    raws = sorted(glob.glob(os.path.join(cfg.raw_dir, "*.json")))
    with open(raws[0], encoding="utf-8") as fh:
        ep = json.load(fh)
    vox = state_to_voxel(ep["steps"][0]["objects"], vox_res=cfg.vox_res)
    obs = torch.as_tensor(vox, dtype=torch.float32, device=device).unsqueeze(0)
    occ_in = int((obs[0, 0] > 0.5).sum())

    with torch.inference_mode():
        e = model.encoder(obs)
        z, _ = model.rssm.posterior_only(
            torch.zeros(1, cfg.deter, device=device), e, training=False)
        zero_dyn = torch.zeros(1, cfg.stoch * cfg.classes, device=device)

        # ---- A. 零基重建 ----
        delta = model.decoder(torch.cat([zero_dyn, z.reshape(1, -1)], dim=-1))
        prev0 = torch.zeros_like(obs)
        rec = residual_compose(prev0, delta)
        occ_a = int((torch.sigmoid(rec[0, 0]) > 0.5).sum())
        m = (obs[0, 0] > 0.5)
        mm = m.unsqueeze(0).expand(3, -1, -1, -1)   # (3,D,H,W) 广播到 rgb 三通道
        rgb_err_a = float((rec[0, 1:4][mm] - obs[0, 1:4][mm]).abs().mean()) if m.any() else 0.0
        print(f"\n[A] 零基重建  occ_in={occ_in}  occ_out={occ_a}  "
              f"rgb_err(占据处)={rgb_err_a:.4f}")

        # ---- B. 静态恒等：prev=obs，Δ 应≈0 ----
        delta_id = model.decoder(torch.cat([zero_dyn, z.reshape(1, -1)], dim=-1))
        rec_id = residual_compose(obs, delta_id)
        occ_id = int((torch.sigmoid(rec_id[0, 0]) > 0.5).sum())
        rgb_err_id = float((rec_id[0, 1:4] - obs[0, 1:4]).abs().mean())
        delta_mag = float(delta_id.abs().mean())
        print(f"[B] 静态恒等  occ_in={occ_in}  occ_out={occ_id}  "
              f"rgb_err(全图)={rgb_err_id:.4f}  |Δ|mean={delta_mag:.4f}")

    print("\n判定：A 应 occ_out≈occ_in=9；B 应 occ_out==occ_in 且 rgb_err≈0、|Δ|≈0")


if __name__ == "__main__":
    main()
