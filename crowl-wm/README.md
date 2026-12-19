# Crowl-WM — 3D latent world model prototype

一个端到端的 **DreamerV3 风格 RSSM + 自定义 Three.js 3D 环境 + 动作条件 + 3D 体素潜空间** 研究原型：学习预测下一帧 3D 场景，并研究外部干预（paint / shift）能否在后续帧中保持。

> 公开版只包含代码与少量展示资产；**不包含训练数据、checkpoint 与原始日志**。小型权重约 2.2GB，留在原开发环境，未随本仓库发布。
> 这是研究原型，不是已验收的通用世界模型。原项目已停止在 v5；颜色漂移/饱和与后期训练稳定性仍未解决。

## 结果摘要（来自原实验记录）

| 版本 | 关键改动 | 主要结果 | 干预保持 |
|---|---|---|---|
| v1 | RSSM 初始重建，无正类加权 | occupancy 正类严重丢失，阈值扫描无效 | — |
| v2 | `recon_pos_weight=25`、`occ_thr=0.85`、`w_stab=0.5`；双模式数据 | 重建/占用标定改善；120 帧闭环平均 6.0 体素/帧；约 119 fps | 注入后 1–2 帧被先验拉回 |
| v3 | 条件解码 `[z_dyn 先验; z_cond 上一帧后验]` | 单帧 occupancy 14/9；闭环 16.0 体素/帧；约 161 fps | 失败：红块/位移仍消失或回位 |
| v4 | 跳连 + RGB 占据体素加权 | 同 z 换 skip 只差 0.0023 → 跳连被忽略 | 失败 |
| v5 | 残差解码 `scene_t = residual_compose(scene_{t-1}, Δ(z_t))`；Δ=0 严格等于上一帧 | 零基 occupancy 16–17/21000、22000 步；约 128–160 fps；后期 gnorm 7–12 不稳定；颜色仍漂移/饱和 | **通过**：paint 不消失、shift 不回位（核心目标） |

- 参数规模：v1–v5 约 5.23M–5.38M；voxel 16³、4 通道（occupancy + RGB）；RSSM `stoch=32`、`classes=16`、`deter=256`。
- 评估不是标准 benchmark：单帧 occupancy 重建、120 帧闭环体素统计、paint/shift 干预保持、推理 fps；没有反事实/长期一致性的完整 benchmark。
- v5 的“通过”只指干预持久性目标；**颜色/后期稳定性未解决**。完整结果和口径见 [`docs/research-report.md`](docs/research-report.md)。

## 目录

```text
crowl-wm/
├── code/
│   ├── world_model/
│   │   ├── config.py        # 超参；所有路径相对于 code/
│   │   ├── models.py        # RSSM + Encoder3D/Decoder3D + 残差解码
│   │   ├── train.py         # 训练入口（--smoke 架构自检 / --train 正式训练）
│   │   ├── collect.py       # raw JSON → 3D 体素 → replay .npz
│   │   ├── scene_raster.py
│   │   ├── simulate.py      # 闭环模拟器（--demo 内置干预演示）
│   │   ├── accept_v5.py     # v5 零基重建/静态恒等验收
│   │   ├── export_sim_web.py
│   │   └── sim_template.html
│   ├── env/threejs_env/     # Node.js + three.js 自定义 3D 环境（无渲染，状态采集）
│   └── requirements.txt
├── assets/
│   ├── world_model_principle.html
│   └── sim_viewer.html      # 交互式 rollout 查看器示例
└── docs/research-report.md  # 脱敏后的技术报告
```

## 快速开始（不含权重/数据）

```bash
cd crowl-wm

# 1) Python 依赖
python -m venv .venv && . .venv/bin/activate
pip install -r code/requirements.txt

# 2) 架构自检（不需要数据/权重）
python code/world_model/train.py --smoke

# 3) 采集与转换（需要 Node.js + Three.js）
cd code/env/threejs_env
npm install
node env.js 40 1001
cd ../..
python world_model/collect.py

# 4) 训练（需要 GPU；数据由步骤 3 写入 code/data/replay）
python world_model/train.py --train --max_steps 20000

# 5) 模拟（需要自己的 checkpoint；可用 --demo 触发内置干预事件）
python world_model/simulate.py --ckpt path/to/ckpt.pt --steps 120 --demo
```

说明：`config.py` 的 `ROOT` 是 `code/`，默认读取 `code/data/replay`、写 `code/checkpoints` 与 `code/logs`。原 `code/server` 的远程训练守护脚本与 `logs/` 未包含在公开版；请按上面的命令在本机或自己的集群运行。

## 边界与已知问题

- 原训练在 RTX 4060 Laptop 8GB 与本项目服务器上完成；超参见 `config.py` 与报告。
- v5 后期 `gnorm` 不稳定，`step 23000` 的零基 occupancy 归零；颜色重建一直不好。现有证据不能证明通用 3D 世界模型能力。
- 数据由 `env.js` 合成；3D 场景结构与渲染器属于研究原型；没有真实传感器或大规模多任务评测。
- 原始训练日志中带有开发机路径，公开版未收录；报告中的数字来自训练日志和项目工作记录。

## 许可

本包原创代码与文档按根目录 [`LICENSE`](../LICENSE) 的 **GNU GPLv3（GPL-3.0-only）** 授权；Three.js 依其自身的 MIT 许可，见 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。checkpoint 与原始数据未发布。
