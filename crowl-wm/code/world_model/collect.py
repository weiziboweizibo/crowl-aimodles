"""采集转储：Three.js 环境输出的 raw JSON -> 体素网格 -> ReplayBuffer(.npz)。

真实数据流：
    env/threejs_env/env.js  -> data/raw/ep_XXXX.json (真3D结构化状态)
    python collect.py        -> scene_raster 转体素 -> data/replay/ep_XXXX.npz
    python train.py --train  -> 从 ReplayBuffer 采样训练

运行：python collect.py
"""

from __future__ import annotations

import os
import glob
import json
import numpy as np

from logging_utils import log
from config import Config
from scene_raster import state_to_voxel
from data import ReplayBuffer


def collect(cfg: Config):
    raw_dir = cfg.raw_dir
    files = sorted(glob.glob(os.path.join(raw_dir, "*.json")))
    if not files:
        log.warn("collect", "未找到 raw 数据，请先运行 env/threejs_env/env.js")
        print("⚠️ 没有 raw 数据，请先：node env/threejs_env/env.js 20 1000")
        return
    rb = ReplayBuffer(cfg.replay_dir, cfg.replay_capacity)
    log.start("collect", n_files=len(files), vox_res=cfg.vox_res)
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            ep = json.load(fh)
        steps = ep["steps"]
        obs_list, act_list, rew_list, cont_list, sm_list = [], [], [], [], []
        for s in steps:
            vox = state_to_voxel(s["objects"], vox_res=cfg.vox_res)  # (4,R,R,R)
            obs_list.append(vox)
            act_list.append(np.array(s["action"], dtype=np.float32))
            rew_list.append(float(s["reward"]))
            cont_list.append(float(s["cont"]))
            sm_list.append(float(s.get("self_motion", 0)))
        episode = {
            "obs": np.stack(obs_list).astype(np.float32),       # (T,C,R,R,R)
            "action": np.stack(act_list).astype(np.float32),    # (T,A)
            "reward": np.array(rew_list, dtype=np.float32),     # (T,)
            "continue": np.array(cont_list, dtype=np.float32),  # (T,)
            "self_motion": np.array(sm_list, dtype=np.float32), # (T,) 自主动力学标志
        }
        rb.add(episode, save=True)
    log.stop("collect", total_episodes=len(rb))
    print(f"✅ 采集完成：{len(rb)} 条轨迹已写入 {cfg.replay_dir}")


if __name__ == "__main__":
    collect(Config())
