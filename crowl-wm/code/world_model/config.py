"""世界模型超参配置（标准端到端训练，不使用 R-round 冻结法）。

所有路径使用相对路径，保证项目迁移后可正常运行。
训练为整体端到端：world model 与 actor-critic 一起训（Dreamer 范式：
先训 world model，再固定 world model 只训 policy；均非 R-round 分轮冻结）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import os

# 项目根目录（相对本文件两级：world_model/ -> 根）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    # ---- 通用 ----
    seed: int = 12345
    device: str = "auto"  # auto -> cuda if available else cpu
    fp16: bool = False

    # ---- 观测（3D 体素场景）----
    vox_res: int = 16          # 体素网格分辨率 (D=H=W)；16 仍是真3D，3D卷积快约3.4×
    vox_channels: int = 4      # [occupancy, r, g, b]

    # ---- RSSM 潜空间 ----
    stoch: int = 32            # 随机态维度
    classes: int = 16          # 每维类别数（离散随机态）
    deter: int = 256           # 确定性递归(GRU)隐藏维
    embed: int = 256           # 编码器输出特征维
    hidden: int = 256          # MLP 隐藏维
    activation: str = "elu"

    # ---- 动作空间（连续）----
    action_dim: int = 4        # [moveX, moveZ, yaw, grab] 均 tanh 有界

    # ---- 训练 ----
    batch: int = 8             # 本地 RTX 4060 仅 8GB 显存，batch 调小防 OOM
    seq_len: int = 50          # 训练序列长度
    lr: float = 3e-4
    grad_clip: float = 100.0
    imag_horizon: int = 15     # 想象步数
    gamma: float = 0.99        # 折扣
    lambda_: float = 0.95      # λ-return
    entropy_scale: float = 1e-3
    kl_balance: float = 0.8
    free_nats: float = 1.0

    # ---- 损失权重 ----
    w_recon: float = 1.0
    w_kl: float = 1.0
    w_reward: float = 1.0
    w_continue: float = 1.0
    w_stab: float = 0.5        # zero-action stability（CoCo 式恒等约束）权重
    w_actor: float = 1.0
    w_critic: float = 1.0
    recon_pos_weight: float = 25.0   # 占据正类加权（实测扫参：10 无效/50 过冲/100 严重过冲，25 最优；推理端配 occ_thr=0.7 标定）
    rgb_bg_weight: float = 0.1       # v4：rgb 主要在占据体素处监督，此项锚定背景不漂色

    # ---- 数据 ----
    raw_dir: str = field(default_factory=lambda: os.path.join(ROOT, "data", "raw"))
    replay_dir: str = field(default_factory=lambda: os.path.join(ROOT, "data", "replay"))
    replay_capacity: int = 2000  # 序列条数

    # ---- 输出 ----
    ckpt_dir: str = field(default_factory=lambda: os.path.join(ROOT, "checkpoints"))
    log_dir: str = field(default_factory=lambda: os.path.join(ROOT, "logs"))

    def to_dict(self) -> dict:
        return asdict(self)

    def device_resolved(self) -> str:
        if self.device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                return "cpu"
        return self.device


# 自检 / 轻量 smoke 配置（仅用于架构验证，不用于正式训练）
SMOKE = Config(
    vox_res=8, stoch=16, classes=8, deter=64, embed=64, hidden=64,
    action_dim=4, batch=2, seq_len=5, imag_horizon=4,
)


if __name__ == "__main__":
    import json
    print(json.dumps(Config().to_dict(), indent=2, ensure_ascii=False))
