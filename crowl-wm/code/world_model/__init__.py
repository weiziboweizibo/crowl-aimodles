"""world_model 包：3D 潜空间世界模型（Dreamer 式 RSSM）。

子模块：
    config.py        超参配置（标准端到端训练，无 R-round 冻结）
    models.py        RSSM + 3D 编解码器 + Actor/Critic
    scene_raster.py  结构化 3D 状态 -> 体素网格
    data.py          ReplayBuffer + 批次采样
    train.py         训练入口（--smoke 自检 / --train 正式）
    logging_utils.py 统一日志
"""

from .config import Config, SMOKE
from .models import WorldModel
from . import logging_utils as log

__all__ = ["Config", "SMOKE", "WorldModel", "log"]
