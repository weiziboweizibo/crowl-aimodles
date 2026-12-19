# 11_历史实验_WZB_v1-v6 · 清单

> 来源：`legacy\WZB-MODLE\`（早期模型实验主线：BriLLM → CTM+BriLLM → v5.x → CrowL-Nano v6.x）
> 归档时间：2026-10-24　|　规模：**643 个文件 / 6.39 MB**（6 个子目录）
> 口径：只收**设计文档、模型/训练代码、日志、结果图、实验脚本**；模型权重与数据集留在原目录（见 §3）
> 与当前主线的关系：**CF-2B / CF-D 及 c1–c6 loop、记忆回路、三/四回路等实验在 `01_预训练_CF-2B/` 与 `02_架构实验/`**；本目录只收 WZB（BriLLM/CTM/CrowL）这条更早的 lineage。

> **公开脱敏版说明（2026-12-19）**：下面的目录、文件数与大小为原始归档口径（643 个文件 / 6.39 MB）；公开副本对正文/脚本/日志中的私有 IP、主机名、用户名、口令与内部绝对路径做了占位符替换，把含 IP 的文件名改为 `check_legacy_server.py`，并新增 `README.md`、`UPSTREAM_NOTICES.md` 与上游 `结果与日志/LICENSE`。原始归档没有权重或语料被复制；历史实验的结论未重新验证。详见本目录 [`README.md`](README.md)。

---

## 1. 目录与版本对应

| 目录 | 版本 | 设计/方案文档 | 模型代码 | 训练脚本 |
|---|---|---|---|---|
| `v1-v3_早期/` | v1 → v3（BriLLM omni 期） | `CTM&BriLLM.md`、`CTM_BriLLM_Fusion_Plan.md`、`CTM_BriLLM_Deep_Fusion_v2.md`、`v3.md`、`BriLLM_*` 6 篇工程计划（A2A/无限上下文/Loss 修复/MoE/监控/GPU 优化）、`numerical_depth_analysis.md`、`mythos.md`、`4080S5070.md`、`WZB-MODLE_项目书.md`、`README.md` | `model_bri_llm_omni.py`、`model_minimind.py`、`model_omni.py` | `train_sft_bri_llm_omni.py`、`train_sft_omni.py` |
| `v4/` | v4.0 / v4.1 / v4.2（CTM+BriLLM 深度融合） | `CTM_BriLLM_Deep_Fusion_v4.md`、`v4.1.md`、`v4.2_L.md`、`v4.2_Infinite.md`、`_v41_minimal_spec.md`、`v42_Infinite_Dataset_Plan.md`、`v42_Train_521GB_Dataset_README.md` | `model_ctm_bri_llm_omni_v41.py`、`model_v42_infinite.py`、`deploy_package_v4.1_fixed/model/model_bri_ctm_pi_a2a_moe.py` | `train_ctm_v41_full_cpu/ddp.py`、`train_ctm_v42_deepspeed/infinite.py`、`train_sft_ctm_bri_llm_omni_v41*.py`（5 个变体）、`train_sft_bri_ctm_pi.py`、`diagnose_v42_loss.py`、`deploy_package_v4.1_fixed/`（部署+自检） |
| `v5/` | v5.0 / v5.1 / v5.2（04B→1B→3B 分段/无限上下文） | `Bri CTM PI A2A C v5.0.md`、`docs/superpowers/plans/2026-05-24-adc-loop-v5.md` | `model_v50_fp64_complete.py`、`model_v50_memopt.py`、`model_v50_ultradeep.py`、`model_v51_segmented.py`、`model_v52_04b.py`、`model_v52_04b_textonly.py`、`model_v52_1b_textonly.py`、`model_v52_3b.py`、`model_v52_segmented.py` | `train_v50_*`（3）、`train_v51_*`（4）、`train_v52_*`（8）+ `train_v52_04b_textonly.py`、`train_local.py`、`train_server.py`、`check_v50_training.py`、`train_v52_logged.sh`、`train_v52_maxspeed.sh` |
| `v6/` | v6.0 / v6.1（CrowL-Nano 0.4B / 32B 生成） | `CrowL_v6.0_Design.md`、`CrowL-Nano_v6.1_0.4B_设计方案.md`、`MOE负载均衡.md` | `model_crowl_nano_v61.py` | `generate_crowl_v61_32b.py`、`generate_23b_checkpoint.py`、`generate_23b_skeleton.py`、`generate_3b_checkpoint.py` |
| `结果与日志/` | — | `minimind-o-master/README.md`（omni 训练框架说明） | — | 训练日志 `training_log_20260510_1805/1853.txt`、根目录 `日志`（12 KB）、`training_test_report.json`、`launcher_error.log`；训练曲线/效果图 9 张（a2a/t2a training curves、qual_a2a、image2audio、architecture、pipeline、io flow、sequence format、token layout、realtime） |
| `历史脚本与根目录文档/` | 全版本 | — | — | WZB-MODLE 根目录的 541 个实验/运维脚本（`check_* / monitor_* / diagnose_* / test_* / train_* / generate_* / deploy_* / download_* / fix_* / launch_* / rsync_* / speed_*` 等），用于还原当时的实验操作与排查过程；不含大文件（tokenizer、语料、打包件） |

## 2. 版本演进要点（读文档的入口）

- **v2/v3**：BriLLM（A2A 循环）+ CTM（连续思维机）融合方案的前两版，含 Loss 修复、无限上下文、MoE 优化、监控与 GPU 优化等专项计划。
- **v4.0→v4.1→v4.2**：CTM+BriLLM **深度融合**；v4.1 有 `_v41_minimal_spec.md` 最小规格与 521GB 数据集计划；v4.2 分 `L`（长上下文）与 `Infinite`（无限上下文）两个变体；配套 DeepSpeed/DDP/CPU-offload 训练与部署包。
- **v5.0→v5.1→v5.2**：从 0.4B 起的规模阶梯（04B text-only → 1B → 3B），v5.1 引入 **segmented** 分段结构，v5.2 扩到 3B 并配蒸馏（`train_v52_1b_distill.py`）；产物有 `bri_llm_v52_3b.pt`。
- **v6.0→v6.1**：转向 **CrowL-Nano**（v6.1 0.4B 设计方案）与 32B 骨架生成脚本；`MOE负载均衡.md` 是 MoE 路由平衡的专题记录。

## 3. 模型权重清单（**未复制**，原位保留）

| 路径（相对 `legacy/WZB-MODLE/`） | 大小 | 说明 |
|---|---:|---|
| `chat_app/checkpoints/bri_llm_v52_3b.pt` | 4.24 GB | v5.2 3B 检查点（2026-06-14） |
| `chat_app/checkpoints/periodic_ep1_step37957_lite.pt` | 1.76 GB | v4.x lite 周期检查点（06-08） |
| `chat_app/checkpoints/periodic_ep1_step5237_lite.pt` | 1.76 GB | v4.x lite 检查点（06-07） |
| `chat_app/checkpoints/bri_llm_v52_23b.pt` | 1.6 MB | 占位/未完成 |
| `chat_app/checkpoints/crowl_v61_32b.pt` | 2.2 MB | 占位/未完成 |
| `minimind-o-master/out/llm_768.pth` | 131 MB | 早期 768 维 LLM 权重 |
| `minimind-o-master/model/SenseVoiceSmall/model.pt` | 0.44 GB | 语音编码器（多模态组件） |
| `minimind-o-master/model/mimi/model.safetensors` | 0.18 GB | 音频 codec |
| `minimind-o-master/model/siglip2-base-p32-256-ve/model.safetensors` | 0.18 GB | 视觉编码器 |
| `minimind-o-master/model/campplus/…`、`speaker/*.pt` | ≤10 MB | 声纹/音色 |
| `minimind-o-master.7z` | 2.19 GB | 训练代码/资源打包 |

合计约 **10.4 GB**，全部保留在原处（本目录仅登记）。

## 4. 未归档（原处保留 / 无关）

- `node_modules/`、`dist/`、`build/`、`public/`、`src/`、`api/`、`chat_app/static`、`neural_viz`（前端/交互可视化）
- `minimind-o-master/dataset/`、`数据集/`、`_corpus_t2a_300k.txt`（20 MB 语料）、`tokenizer_128k.json`（10 MB）、`model/tokenizer.json`（1 MB）、`_local_cache_ids.npz`（7.5 MB 数据缓存）
- 根目录 600+ 个运维类脚本（`check_* / monitor_* / download_* / fix_* / rsync_* / speed_*` 等），属当时集群/下载运维工具，不是实验结论；如需可另行按需补档
- `.trae/`、`.vs/`、`.vscode/`、`__pycache__/`

## 5. 复现提示

- 训练入口按版本：v4 → `train_ctm_v41_full_ddp.py`；v5 → `train_v52_3b.py` / `train_v52_1b_textonly.py`；v6.1 → `generate_crowl_v61_32b.py` + `model_crowl_nano_v61.py`。
- 代码依赖 minimind-o-master 框架（`minimind-o-master/README.md` 有环境与数据格式说明）；本目录只存脚本快照，未存 `dataset/`。
