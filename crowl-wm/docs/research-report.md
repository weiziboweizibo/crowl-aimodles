# Crowl-WM — 3D潜空间世界模型（2026-10）

> 公开版技术报告｜由原内部归档 README 脱敏整理（2026-12-19）；本发布不含权重、数据与原始日志。
> 定位：**DreamerV3式 RSSM + 自定义Three.js 3D环境 + 动作条件 + 3D潜空间**的端到端世界模型实验线
> 原始 checkpoints（约2.2GB）与数据分片不随本公开版发布；报告中的数字来自原训练日志/工作记录。

## 1. 一句话结论

**v5 残差解码是当前最好的版本，解决了“外部干预（paint/shift）在后续帧保持不住”的核心问题；但闭环颜色漂移/饱和尚未解决，不能宣称端到端世界模型已经验收通过。**

## 2. 设计起点与路线

- 方向：潜空间 MBRL，DreamerV3式 **RSSM**（图像/3D观测 + 动作条件）
- 环境：自定义 **Three.js 3D 场景**，headless 渲染/探索，采 (帧, 动作, 奖励, 完成) 数据
- 阶段：R1 世界模型 → R2 策略（冻结world model做Actor-Critic）→ R3 真实迁移（DINOv2/V-JEPA式对齐）
- 3D表征：锁定 **3D潜空间**；实际实现为 **16³体素**（`[occupancy,r,g,b]`，4通道）→ 3D CNN编码 → RSSM → 3D解码
- 约束：不用 **R-round分轮冻结**（已取消的旧实验法）；标准端到端训练
- 硬件：本机 **RTX 4060 Laptop 8GB**，不是原设16GB；因此 batch8 / vox_res16；训练可迁到服务器（CPU/GPU更宽裕）

## 3. 核心架构（配置/代码一致口径）

- 参数：v1/v2约 **5.23M**；v3约 **5.36M**；v4约 **5.38M**；v5约 **5.36M**
- 观测：`vox_res=16`, `vox_channels=4`（occupancy + RGB）
- RSSM：
  - `stoch=32`, `classes=16` → 离散随机态（512维）
  - `deter=256`（GRU确定性态）
  - `embed=256`, `hidden=256`
- 动作：`action_dim=4` = `[moveX, moveZ, yaw, grab]`，tanh有界
- 训练：`batch=8`, `seq_len=50`, `lr=3e-4`, `grad_clip=100`, `imag_horizon=15`, `gamma=0.99`, `lambda=0.95`
- KL/奖励：`kl_balance=0.8`, `free_nats=1.0`；reward/continue预测；稳定约束 `w_stab=0.5`
- 重建正类：`recon_pos_weight=25`（占据正类占比低到 ~0.2–0.25%，无加权时大量丢失正类）
- RGB：v4起 `rgb_bg_weight=0.1`，RGB损失主要在占据体素监督
- 离线阈值：推理端 `occ_thr≈0.85`（v2标定；训练损失不能替代推理阈值标定）
- 关键文件：`code/world_model/config.py`, `models.py`, `train.py`, `simulate.py`, `accept_v5.py`, `export_sim_web.py`, `scene_raster.py`, `data.py`, `collect.py`；环境 `code/env/threejs_env/`

## 4. 数据与评估

### 数据

- 来源：`Crowl-WM/env/threejs_env/env.js` 自定义3D场景，headless采集
- v2：40 episodes，每 episode约200步；每步记录 `obs/action/reward/cont/self_motion`
- 转换：`scene_raster.py` → 16³体素，`collect.py` → `replay.npz`；数据形状约 `(200,4,16,16,16)` 序列
- 训练窗口：`seq_len=50`帧；RSSM理论无限，但可靠记忆约50帧；`imag_horizon=15`是想象深度，不是观测上下文
- v2数据包含零动作/自主动力学/被动段，`sm`（self_motion）标记；连续动作有界
- 未做“干预增强数据”；v4诊断指出 OOD干预只在推理出现，训练中不存在

### 评估角度

1. 单帧重建：`occ_in`（目标占据）vs `occ_out`（重建占据），用 `occ_thr` 标定
2. 闭环自回归：120帧平均每帧体素数（v2=6.0，v3=16.0）
3. 干预保持：paint（红块）/shift（质心+2）注入后，后续帧是否仍在/不回位
4. 速度：推理 ms/帧、fps（目标30fps；v2 118.7fps，v3 161.3fps，v5 128–160fps）
5. 颜色：占据体素RGB误差、红目标 `red_out` 是否真的出现；v3/v4/v5仍有颜色漂移
6. 反事实/长期一致性：规划中未正式形成完整benchmark；不能只凭“看着真”判断

## 5. 版本谱系与实验结果

| 版本 | 关键设计 | 训练 | 单帧/闭环结果 | 干预保持 | 结论 |
|---|---|---|---|---|---|
| **v1** | RSSM + 初始重建，无 pos_weight | 本地，到约step4010停 | 占据正类严重丢失（阈值扫描0.5→0.2无效） | — | 暴露正类极不平衡；权重checkpoints_v1 |
| **v2** | `recon_pos_weight=25`；`occ_thr=0.85`；w_stab=0.5；v2双模式数据 | 20000步（约10h，0.77s/step） | final：recon0.0237/kl1.0001/stab0.0040；thr0.85标定 occ 9/9；闭环120帧平均6.0体素/帧；118.7fps | 注入paint/shift成功，但1–2帧被先验拉回 | 重建/占用标定大幅改善；保持失败是模型/数据语义边界 |
| **v3** | 条件解码：Decoder3D输入 `[z_dyn先验; z_cond上一帧后验]`；5.36M | 20000步（约0.79s/step） | final recon0.0289/kl1.0/stab0.0063；单帧14/9@thr0.85；闭环120帧平均16.0体素/帧；161.3fps | 仍失败：红块t41消失、shift t81回位 | 闭环侵蚀减轻；但cond路径贡献弱、z稀疏、颜色重建坏（red_out=0） |
| **v4** | 跳连多尺度上一帧场景；rgb占据体素加权+0.1背景锚；5.38M | 20000步（约0.8s/step） | final recon0.0597/kl1.0/stab0.0086；单帧occ 23@0.5；闭环未见同量级改善 | 仍失败；同z换skip输出差仅0.0023 → skip被忽略 | 跳连不是硬约束，无梯度压力学会；失败 |
| **v5** | 残差解码 `recon_t=residual_compose(scene_{t-1}, Δ(z_t))`：occ logit残差、rgb clamp残差；Δ=0严格等于上一帧；5.36M | 本地迁服务器（主机已脱敏），0.31s/step；到23,020停；选step22,000 | 零基occ 16/17（21000/22000）→23000归0，后期grad_norm 0.7→7–12不稳；121帧128–160fps；闭环颜色仍漂移/饱和 | **✓ 通过**：paint不消失、shift不回位（核心目标达成） | **当前最佳**；解决干预持久，但颜色/后期稳定性未解决 |

### 版本权重的本地位置（未删除，不复制进技术储备）

```text
Crowl-WM/checkpoints_v1/   （v1，约step1000–4000）
Crowl-WM/checkpoints_v2/   （v2，step1000–20000）
Crowl-WM/checkpoints_v3/   （v3，step1000–20000）
Crowl-WM/checkpoints_v4/   （v4，step1000–20000）
Crowl-WM/checkpoints/      （v5当前：包含step21000/22000/23000等）
Crowl-WM/checkpoints_ft/   （早期pos_weight微调/扫参）
```

### v5 服务器侧

```text
remote training directory (host redacted)
日志：Crowl-WM/logs/train_v5_resid_20261003.log（本地仅到step2420）
accept_v5.py：本地 code/world_model/accept_v5.py
```

## 6. 关键发现 / 教训

1. **正类不平衡是第一只拦路虎**：occupancy只占~0.2–0.25%，普通BCE会擦除物体；`pos_weight=25` + `occ_thr=0.85` 标定后把occ从几十拉回9/9。
2. **“保持”不能只靠学习默认行为**：v3条件解码、v4跳连在分布内都不如直接结构；干预是OOD且训练中不存在，模型会拉回静态分布。
3. **v5残差是有效的结构性先验**：Δ=0严格等于上一帧，让“保持/干预持久”成为默认；这是v5相比v2–v4的本质突破。
4. **跳连不等于使用跳连**：v4同z换skip输出差0.0023，证明skip被忽略；仅加旁路没有用。
5. **条件解码贡献弱、z稀疏**：整场景shift仅20/512维变化、paint仅2/512维；KL free_nats压缩编辑信息；decoder直接忽略cond分布外输入。
6. **颜色仍是未解问题**：v3/v4/v5闭环RGB漂移/饱和；占据/位置能保持不等于颜色能保持。v5下一步方向：RGB logit空间残差 / 闭环RGB锚定 / 自回归微调。
7. **训练稳定性也有边界**：v5 step23000零基occ归0、grad_norm后期变大；选定step22000。
8. **速度**：单帧推理约几ms，v2 118.7fps、v3 161.3fps、v5 128–160fps；30fps目标不是瓶颈。
9. **形态边界**：这是小模型（~5.3M）在自定义低分辨率16³体素环境上的原型；不能直接外推到真实3D/DINOv2/V-JEPA或高分辨率世界模型。

## 7. 下一步（来自原始记忆与诊断）

- [ ] RGB残差/闭环RGB锚定，解决v5颜色漂移
- [ ] v5 后期稳定性：LR/梯度裁剪/continue-loss/中断点恢复；step22000为当前候选
- [ ] 反事实/长时一致性正式评测，不只是occ/闭环帧数
- [ ] 若要真实3D迁移：DINOv2/V-JEPA感知前端、更高分辨率、R2策略/规划
- [ ] 不建议回到v3/v4：干预保持是明确的失败项

## 8. 归档目录与来源

```text
技术储备/02_架构实验/Crowl-WM_世界模型_2026-10/
├─ README.md                 本总结
├─ MANIFEST.md               本目录文件清单
├─ assets/
│  ├─ world_model_principle.html  原项目原理交互页
│  └─ sim_viewer.html              v5 121帧体素模拟演示（离线）
├─ history/
│  ├─ 2026-10-02.md          原始工作记忆（v1–v3）
│  ├─ 2026-10-03.md          原始工作记忆（v4/v5）
│  └─ 2026-10-*.md           原代码修改日志
├─ code/
│  ├─ world_model/           模型/训练/模拟/验收代码
│  ├─ env/threejs_env/       Three.js 3D场景
│  └─ server/                服务器训练守护脚本
└─ logs/                     全部24个原始训练/模拟/验收日志（4.55MB）
```

原开发目录（checkpoints/data 不随本发布分发）：

```text
Crowl-WM/
  ├─ world_model\   ├─ env\   ├─ logs\   ├─ checkpoints*\   ├─ data\
  ├─ world_model_principle.html   └─ sim_viewer.html
```

说明：本归档只复制小文件（约4.85MB），**不复制 2.2GB checkpoints/data**；原项目所有文件仍在原处。`checkpoints` 未被删除。

## 9. 可信度与口径

- 训练数字来自本目录 `logs/train_v*.log` 的末尾记录与原始 `.workbuddy/memory/*.md` 工作日志。
- v5 的训练进入服务器后本地日志只到step2420；停训/验收指标（step23020、22000选择、颜色漂移）来自原始工作记忆；复跑/正式引用前应从服务器原始ckpt重新跑 `accept_v5.py`。
- 本总结不是新实验，不修改 Crowl-WM 代码或权重。
