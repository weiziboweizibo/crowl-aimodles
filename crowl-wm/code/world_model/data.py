"""数据管线：ReplayBuffer + 批次采样。

真实流程：Three.js 环境(env.js)采集轨迹 -> 转体素(scene_raster) ->
存为 .npz 到 data/replay -> ReplayBuffer 加载并采样训练批次。
每条轨迹 dict: {"obs":(T,C,R,R,R), "action":(T,A), "reward":(T,), "continue":(T,),
              "self_motion":(T,)}  # self_motion=1 表示该段世界有自主动力学
"""

from __future__ import annotations

import os
import glob
import numpy as np
import torch
from logging_utils import log


class ReplayBuffer:
    def __init__(self, replay_dir: str, capacity: int = 2000):
        self.replay_dir = replay_dir
        os.makedirs(replay_dir, exist_ok=True)
        self.capacity = capacity
        self.episodes: list[dict] = []
        self._load_existing()
        log.start("ReplayBuffer", dir=replay_dir, capacity=capacity, loaded=len(self.episodes))

    def _load_existing(self):
        for f in sorted(glob.glob(os.path.join(self.replay_dir, "*.npz"))):
            try:
                with np.load(f, allow_pickle=False) as d:
                    # 旧格式无 sm 键 -> 视为纯静态世界（self_motion=0）
                    sm = d["sm"] if "sm" in d.files else np.zeros(
                        d["reward"].shape[0], dtype=np.float32)
                    self.episodes.append({
                        "obs": d["obs"], "action": d["action"],
                        "reward": d["reward"], "continue": d["cont"],
                        "self_motion": sm,
                    })
            except Exception as e:  # noqa: BLE001
                log.error(e, module="ReplayBuffer")

    def add(self, episode: dict, save: bool = True):
        if len(self.episodes) >= self.capacity:
            self.episodes.pop(0)
        self.episodes.append(episode)
        if save:
            idx = len(self.episodes)
            path = os.path.join(self.replay_dir, f"ep_{idx:06d}.npz")
            np.savez(path, obs=episode["obs"], action=episode["action"],
                     reward=episode["reward"], cont=episode["continue"],
                     sm=episode.get("self_motion",
                                    np.zeros(episode["obs"].shape[0], dtype=np.float32)))
            log.call("ReplayBuffer.add", path=os.path.basename(path))

    def __len__(self) -> int:
        return len(self.episodes)

    def sample(self, batch: int, seq_len: int, device: str = "cpu") -> dict:
        """随机采样 batch 条轨迹，各截取 seq_len 连续片段。"""
        if len(self.episodes) == 0:
            raise RuntimeError("ReplayBuffer 为空：请先采集数据（env.js）")
        out = {"obs": [], "action": [], "reward": [], "continue": [], "self_motion": []}
        for _ in range(batch):
            ep = self.episodes[np.random.randint(len(self.episodes))]
            T = ep["obs"].shape[0]
            if T < seq_len:
                # 不足则循环补齐
                start = 0
            else:
                start = np.random.randint(0, T - seq_len + 1)
            sl = slice(start, start + seq_len)
            out["obs"].append(ep["obs"][sl])
            out["action"].append(ep["action"][sl])
            out["reward"].append(ep["reward"][sl])
            out["continue"].append(ep["continue"][sl])
            sm = ep.get("self_motion")
            out["self_motion"].append(
                sm[sl] if sm is not None else np.zeros(T, dtype=np.float32))
        to_t = lambda x: torch.as_tensor(np.stack(x), dtype=torch.float32, device=device)
        return {
            "obs": to_t(out["obs"]),                       # (B,T,C,R,R,R)
            "action": to_t(out["action"]),                # (B,T,A)
            "reward": to_t(out["reward"]).clamp(-100, 100),  # (B,T)
            "continue": to_t(out["continue"]),             # (B,T)
            "self_motion": to_t(out["self_motion"]),       # (B,T) 自主动力学标志
        }


def synthetic_batch(cfg, device: str = "cpu") -> dict:
    """生成随机合成批次（仅用于架构 smoke 自检，非真实训练数据）。

    含 30% 零动作步 + 随机 self_motion，覆盖双模式损失分支。
    """
    B, T = cfg.batch, cfg.seq_len
    obs = torch.rand(B, T, cfg.vox_channels, cfg.vox_res, cfg.vox_res, cfg.vox_res, device=device)
    # 让 occupancy 稀疏一些更像真实场景
    obs[:, :, 0] = (obs[:, :, 0] > 0.7).float()
    act = torch.rand(B, T, cfg.action_dim, device=device) * 2 - 1
    act[(torch.rand(B, T, device=device) < 0.3)] = 0.0  # 零动作步（被动模式）
    return {
        "obs": obs,
        "action": act,
        "reward": torch.rand(B, T, device=device),
        "continue": (torch.rand(B, T, device=device) > 0.1).float(),
        "self_motion": (torch.rand(B, T, device=device) < 0.5).float(),
    }


if __name__ == "__main__":
    rb = ReplayBuffer("./_tmp_replay", capacity=10)
    ep = {"obs": np.random.rand(20, 4, 8, 8, 8).astype(np.float32),
          "action": np.random.rand(20, 4).astype(np.float32),
          "reward": np.random.rand(20).astype(np.float32),
          "continue": np.ones(20, dtype=np.float32)}
    rb.add(ep)
    batch = rb.sample(2, 5)
    print("sample obs:", tuple(batch["obs"].shape), "action:", tuple(batch["action"].shape))
