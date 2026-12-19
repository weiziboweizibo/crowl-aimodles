# WZB-MODLE 项目完整说明书

> **项目名称**: BriLLM (Brain-inspired LLM) × CTM (Continuous Thought Machines) 深度融合 A2A 多模态系统  
> **版本**: v4.1 Enhanced (工程合理化 + PINN + 先进训练算法)  
> **最后更新**: 2026-05-16  
> **目标 GPU**: RTX 5070 12GB (显存约束基准)  

---

## 目录

- [一、项目概述](#一项目概述)
- [二、系统架构总览](#二系统架构总览)
- [三、目录结构详解](#三目录结构详解)
- [四、核心模型层 (4个版本演进)](#四核心模型层)
- [五、训练系统](#五训练系统)
- [六、数据流水线](#六数据流水线)
- [七、推理与部署系统](#七推理与部署系统)
- [八、监控与运维系统](#八监控与运维系统)
- [九、前后端设计详解](#九前后端设计详解)
- [十、技术栈与依赖](#十技术栈与依赖)
- [十一、配置参数速查表](#十一配置参数速查表)
- [十二、部署指南](#十二部署指南)
- [十三、已知问题与修复记录](#十三已知问题与修复记录)

---

## 一、项目概述

### 1.1 项目定位

本项目是一个**端到端多模态语音对话系统**，基于开源 MiniMind-O (~113M) 进行深度架构改造：

| 维度 | 说明 |
|------|------|
| **核心创新** | 用 **SiFu (Signal Fully-connected Flowing)** 图信号传播替代 Transformer Attention |
| **深度融合** | 引入 **CTM (Continuous Thought Machines)** 动态时间常数 + ODE 时间演化 |
| **专家系统** | **12 专家 MoE** (DeepSeek 式 Shared Expert + 三级溢出重路由) |
| **物理约束** | 可选 **PINN (Physics-Informed Neural Networks)** 音频生成正则化 |
| **训练增强** | Lion 优化器 + ESAM 泛化 + GradNorm 动态 Loss 平衡 + 课程学习 |
| **目标场景** | Audio-to-Audio (A2A) 全双工语音对话 |
| **硬件基准** | RTX 5070 12GB 单卡可训练 |

### 1.2 架构演进路线

```
MiniMind-O (原始 ~113M)          基于标准 Transformer Attention
       │
       ▼ SiFu 替换 Attention
BriLLM-O (~145M/260M)            图信号传播替代 Q/K/V/O
       │
       ▼ CTM 融合
BriLLM-O v4 (~260M/?)            双流时间编码 + CMEW 边权重
       │
       ▼ 工程合理化
BriLLM-O v4.1 (~111M/1060M)      真实代码审计: 参数/维度/层/MoE 全量修正
       │
       ▼ PINN + 先进训练
v4.1 Enhanced (当前)             §11 PINN + §12 Lion/ESAM/GradNorm/Curriculum/SWA
```

### 1.3 参数量一览

| 配置 | Dense 模式 | MoE 模式 | 总激活(推理) |
|------|-----------|----------|-------------|
| 原始 MiniMind-O | ~113M | ~315M | 全量激活 |
| BriLLM-O (SiFu) | ~145M | ~260M | 全量激活 |
| **CTM v4.1 (当前)** | **~111M** | **~1060M** | **~458M/layer** (top-2 of 12) |

---

## 二、系统架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                        WZB-MODLE 系统全景                          │
│                                                                     │
│  ┌─────────── 训练管线 ─────────┐    ┌───── 推理服务 ──────┐      │
│  │                              │    │                      │      │
│  │  Parquet 数据集              │    │  Web Demo (:7860)    │      │
│  │    │                        │    │    │                  │      │
│  │    ▼                        │    │    ▼                  │      │
│  │  OmniDataset                │    │  Flask + WebSocket   │      │
│  │    │                        │    │    │                  │      │
│  │    ▼                        │    │    ├─ /chat (SSE)     │      │
│  │  9路输入构造                 │    │    ├─ /ws/realtime   │      │
│  │    │ (8 audio + 1 text)     │    │    ├─ /clone_voice   │      │
│  │    ▼                        │    │    └─ /voices        │      │
│  │  DataLoader (bs=4/6/8)      │    │                      │      │
│  │    │                        │    │  Gradio Demo (:8888)  │      │
│  │    ▼                        │    │    (备选推理前端)      │      │
│  │  train_v41_enhanced()       │    │                      │      │
│  │    ├─ Lion Optimizer        │    │  eval_omni.py         │      │
│  │    ├─ ESAM (每4步)          │    │    (CLI评估/推理)     │      │
│  │    ├─ Lookahead (k=5)      │    │                      │      │
│  │    ├─ SGWR LR Schedule      │    └──────────────────────┘      │
│  │    ├─ GradNorm Loss Balance  │                                 │
│  │    ├─ Curriculum Learning   │    ┌──── 监控系统 ────────┐      │
│  │    ├─ SeqLen Warmup         │    │                       │      │
│  │    ├─ BF16 Native           │    │  server_backend(:5000) │      │
│  │    ├─ Selective GC          │    │    │ Flask REST API   │      │
│  │    ├─ SWA (epoch 15+)       │    │    │                 │      │
│  │    └─ Model Soups (结束)    │    │    ├─ /api/gpu       │      │
│  │                              │    │    ├─ /api/log       │      │
│  └──────────┬───────────────────┘    │    ├─ /api/progress  │      │
│             │                      │    ├─ /api/training/* │      │
│             ▼                      │    └───────────────────┘      │
│  ┌─────────────────────┐          │              │               │
│  │  Checkpoint (.pth)  │          │              ▼               │
│  │  v41_phase{0-3}.pth  │          │  ┌──────────────────┐      │
│  │  v41_swa_final.pth   │          │  │ GUI 客户端        │      │
│  │  v41_greedy_soup.pth │◀─────────┤  │ monitor_api.py   │      │
│  └─────────────────────┘          │  │ (Tkinter V3)      │      │
│                                   │  │ monitor_gui.py    │      │
│                                   │  │ bri_llm_monitor.py│      │
│                                   │  └──────────────────┘      │
│                                   │                             │
│                                   └─────────────────────────────┘
```

---

## 三、目录结构详解

```
WZB-MODLE/
│
├── 📁 minimind-o-master/                    # ★ 核心代码仓库 (来自 GitHub 开源项目)
│   ├── 📁 model/                           # 模型定义 (4个版本)
│   │   ├── __init__.py                     # 包初始化 (空文件)
│   │   ├── model_minimind.py               # [395行] 基础 LLM 骨架 (Transformer)
│   │   ├── model_omni.py                   # [462行] 多模态 Omni 版 (Thinker-Talker)
│   │   ├── model_bri_llm_omni.py           # [876行] BriLLM SiFu 版 (替代Attention)
│   │   ├── model_ctm_bri_llm_omni_v41.py   # [1056行] CTM v4.1 深度融合版 (独立实现)
│   │   ├── tokenizer.json                  # 文本分词器
│   │   ├── tokenizer_config.json           # 分词器配置
│   │   │
│   │   ├── 📁 SenseVoiceSmall/             # [冻结] ASR 语音编码器 (FunASR)
│   │   ├── 📁 mimi/                         # [冻结] Mimi 神经音频编解码器 (8-codebook)
│   │   ├── 📁 siglip2-base-p32-256-ve/     # [冻结] SigLIP-2 视觉编码器
│   │   ├── 📁 campplus/                     # [冻结] CAM++ 声纹提取模型
│   │   ├── 📁 speaker/                      # 预置音色 (voices.pt / voices_unseen.pt)
│   │   └── 📁 vad/                          # Silero VAD ONNX 模型
│   │
│   ├── 📁 dataset/                         # 数据集与预处理
│   │   ├── omni_dataset.py                 # [329行] ★ 核心数据引擎
│   │   ├── sft_a2a_mini.parquet             # A2A mini 训练集
│   │   ├── sft_t2a_mini.parquet             # T2A mini 训练集
│   │   └── 📁 eval_omni/                    # 评估样本 (28个音频+图像)
│   │
│   ├── 📁 trainer/                         # 训练脚本
│   │   ├── train_sft_omni.py               # [~260行] 标准 Omni 训练入口
│   │   ├── train_sft_bri_llm_omni.py       # [~1177行] ★ BriLLM-O 增强训练入口
│   │   ├── trainer_utils.py                # 共享工具函数库
│   │   ├── ds_config_zero_offload.json      # DeepSpeed ZeRO-2 配置
│   │   ├── cpu_offload_manager.py           # CPU Offload 管理器
│   │   └── train.sh                        # 训练启动脚本
│   │
│   ├── 📁 webui/                           # 推理 Web 服务
│   │   ├── web_demo.py                     # [503行] ★ Flask+WebSocket 推理服务 (:7860)
│   │   └── web_demo.html                   # [727行] ★ SPA 前端 (Chat + Call 双模式)
│   │
│   ├── 📁 scripts/                         # 辅助脚本
│   │   ├── web_demo_omni.py                # Gradio 备选推理前端 (:8888)
│   │   └── convert_omni.py                 # .pth ↔ HF 格式双向转换
│   │
│   ├── 📁 images/                          # 项目图片资源
│   ├── 📁 out/                             # 模型权重输出目录
│   │   └── llm_768.pth                     # 基座 LLM 权重
│   │
│   ├── eval_omni.py                        # [239行] 评估/推理 CLI 工具
│   ├── requirements.txt                    # Python 依赖清单
│   ├── README.md                           # 项目主文档
│   └── README_en.md                        # 英文版文档
│
├── 📁 deploy_package_v4.1_fixed/            # ★ 自定义扩展模型部署包 (生产级)
│   ├── README_DEPLOY.txt                   # 部署说明文档
│   ├── 📁 model/
│   │   └── model_bri_ctm_pi_a2a_moe.py     # [1324行] ★★ 核心: CTM+MoE+PINN 融合模型
│   ├── 📁 trainer/
│   │   └── train_sft_bri_ctm_pi.py         # [619行] v4.1 专用训练脚本
│   ├── diagnose_cuda_error.py              # CUDA 断言诊断工具
│   ├── test_model_fix.py                   # 修复快速验证
│   └── test_training_stability.py          # 训练稳定性压力测试
│
├── 📘 设计文档 (规格说明)
│   ├── CTM_BriLLM_Deep_Fusion_v4.1.md      # [~5500行] ★★★ 主设计文档 (含§11 PINN + §12 训练算法)
│   ├── CTM_BriLLM_Deep_Fusion_v4.md        # v4.0 范式统一版 (已 superseded)
│   ├── CTM_BriLLM_Deep_Fusion_v3.md        # v3.0 阻抗匹配版 (已 superseded)
│   ├── CTM_BriLLM_Deep_Fusion_v2.md        # v2.0 机制嵌入版 (已 superseded)
│   ├── CTM&BriLLM.md                      # v1.0 初始融合方案 (已 superseded)
│   ├── CTM_BriLLM_Fusion_Plan.md           # 初步融合计划 (已完成)
│   ├── BriLLM_MoE_Optimization_Plan.md    # MoE 优化方案 (已完成)
│   ├── BriLLM_Loss_Fix_Plan.md             # Loss Bug 修复方案 (已完成)
│   ├── BriLLM_Training_GPU_Optimization.md # GPU 利用率优化 (已完成)
│   ├── BriLLM_A2A_Inference_Performance_Plan.md # 推理性能优化 (已完成)
│   └── BriLLM_Monitor_Realtime_Optimization.md # 监控面板优化 (已完成)
│
├── 🔧 运维与监控
│   ├── server_backend.py / _v2 / _v3 / _v4  # Flask REST API 后端 (:5000)
│   ├── minimind_monitor_api.py / _v3       # Tkinter GUI 客户端 V3 (API版, 推荐)
│   ├── minimind_monitor_gui.py / _v2       # Tkinter GUI 客户端 V1/V2 (SSH版)
│   ├── bri_llm_monitor.py                  # CLI 终端监控器
│   ├── resource_monitor.py                 # 算力消耗统计工具
│   │
│   ├── deploy_backend.sh                   # Flask 后端 systemd 部署
│   ├── server_setup.sh                     # 服务器环境初始化
│   ├── start_training.sh                   # T2A 训练启动
│   ├── setup_minimind_env.sh               # Conda 环境创建
│   ├── install_nvidia_driver.sh            # NVIDIA 驱动安装
│   ├── verify_gpu.sh / test_gpu.sh         # GPU 环境验证
│   ├── server_check.sh                    # 服务器全面体检
│   └── monitor_training.sh                 # 远程 SSH 监控
│
├── 🧪 测试脚本 (30+ 个)
│   ├── test_brillm_*.py                    # BriLLM 模型测试族
│   ├── test_training_*.py                  # 训练流程测试族
│   ├── test_deepspeed_*.py                 # DeepSpeed 集成测试
│   ├── test_api.py / test_parquet.py       # API / 数据格式验证
│   ├── check_env.py / check_deepspeed.py  # 环境检查工具
│   ├── quick_test_fix.py                   # 快速修复验证
│   └── test_accelerate_*.py                # Accelerate 集成测试
│
├── 📊 日志与报告
│   ├── training_log_*.txt                  # 历史训练日志
│   ├── training_test_report.json          # 测试报告
│   ├── 后端部署说明.md                      # HTTP API 文档
│   └── GUI使用说明.md                      # 监控面板手册
│
└── 📁 数据集/
    ├── sft_a2a.parquet                     # A2A 完整训练集
    ├── sft_t2a.parquet                     # T2A 完整训练集
    ├── sft_i2t.parquet                     # I2T 视觉对齐集
    └── README.md                           # 数据集说明
```

---

## 四、核心模型层

### 4.1 四个版本的继承关系

```
model_minimind.py (基础骨架)
  │  MiniMindConfig → MiniMindModel → MiniMindForCausalLM
  │  特点: RMSNorm + GQA Attention + SwiGLU FFN + (可选)MoE
  │  参数: hidden=768, layers=8, vocab=6400
  │
  ▼
model_omni.py (多模态扩展)
  │  OmniConfig → MiniMindOmni(MiniMindForCausalLM)
  │  新增: Thinker-Talker 双塔 + MMAudioProjector + MMVisionProjector
  │       + TalkerHead/TalkerEmbedding (8轨 LoRA adapter)
  │       + SileroVAD + RealtimeSession
  │  参数: Thinker(8层) + Talker(4层), audio_vocab=2112
  │
  ▼
model_bri_llm_omni.py (SiFu 替代)
  │  BriLLMOmniConfig → MiniMindBriLLMOmni(MiniMindForCausalLM)
  │  核心变更: Attention → SiFuBlock (图信号传播)
  │  新增: SiFuCache (类比 KV Cache)
  │  参数: sifu_hidden=64, position_embed per block
  │
  ▼
model_ctm_bri_llm_omni_v41.py (CTM 深度融合) ★ 当前主版本
     BriLLMOmniConfigV41(dataclass) → MiniMindDSBriLLMOmniV41(nn.Module)
     新增 (5大模块):
       ├─ DualSourceTemporalEncoderV41    (动态时间常数 τ)
       ├─ LocalTemporalEvolverV41         (ODE 解析解 dh/dt)
       ├─ ContextModulatedEdgesV41        (低秩边权重调制)
       ├─ MOEFeedForwardV41              (12专家 + Enhanced Shared + 溢出重路由)
       └─ DSSiFuBlockV41                 (整合全部 CTM 的 SiFu Block)
     不再继承 PreTrainedModel (完全独立实现)
```

### 4.2 各版本详细对比

| 维度 | minimind | omni | bri_llm_omni | ctm_v41 |
|------|----------|------|--------------|--------|
| **核心机制** | Transformer Attn | Attn | **SiFu 信号传播** | **CTM-SiFu (动态τ+CMEW+ODE)** |
| **基类** | PreTrainedModel | PreTrainedLM | PreTrainedLM | **纯 nn.Module** |
| **HF 兼容** | ✅ 完全 | ✅ 完全 | ✅ 完全 | ❌ 独立实现 |
| **模态** | 纯文本 | 文本+音频+图像 | 文本+音频+图像 | 文本+音频(简化) |
| **架构** | 单塔 | Thinker-Talker | Thinker(SiFu)-Talker(SiFu) | Thinker(CTM)-Talker(CTM) |
| **Thinker 层数** | 8 | 8 | 8 | **10** |
| **Talker 层数** | - | 4 | 4 | **6** |
| **MoE 专家数** | 8 | 8 | 8 | **12** |
| **SiFu 维度** | N/A | N/A | 64 | **96** |
| **intermediate_size** | 2432 | 2432 | 2432 | **3072** (4×H) |
| **Shared Expert** | 半宽单层 | 半宽单层 | 半宽单层 | **全宽双层+向量门控** |
| **溢出处理** | 无 | 无 | 无 | **三级重路由** |
| **KV Cache** | ✅ 支持 | ✅ 支持 | ❌ 预留未用 | ❌ |
| **Position Embed** | RoPE YaRN | RoPE YaRN | 每 block 独立 (32768×64) | **全局共享** |
| **估算参数(Dense)** | ~81M | ~130M | ~145M | **~111M** |
| **估算参数(MoE)** | ~149M | ~233M | ~260M | **~1060M** |
| **代码行数** | 395 | 462 | 876 | **1056** |

### 4.3 CTM v4.1 五大核心模块详解

#### 4.3.1 DualSourceTemporalEncoderV41 — 双源时间编码器

```python
# 位置: model_ctm_bri_llm_omni_v41.py L143-225
# 参数量: ~276K (全局共享, 极轻量)

输入: hidden_states(B,S,768), position_ids, token_type_ids, global_context
输出: tau(B,S,96), tau_base_out, modulation

计算流程:
  Source 1 (固有属性):
    tau_base = learnable_constant          # 可学习基础时间常数
    omega_base = learnable_constant        # 基础角频率
    type_offset = embedding(type_ids)       # token 类型偏移
    pos_prior = sin(pos * omega_base)     # 位置先验
    
  Source 2 (上下文调制):
    ctx = MLP_aggregator(global_context)    # 全局上下文聚合 → mid_dim(48)
    delta_tau = soft_sign(ctx_proj(x))    # 神经调质风格弱调制 (±15%)
    
  最终: tau = tau_base * (1 + modulation)
        clamp → [0.05, 3.0]
```

#### 4.3.2 LocalTemporalEvolverV41 — 局部时间演化器

```python
# 位置: model_ctm_bri_llm_omni_v41.py L228-260
# 参数量: ~9K
# 复杂度: O(N) (解析解, 无迭代)

微分方程: dh/dt = -(1/τ(t))·h + drive(x_t)

解析解: h(t+Δt) = h(t)·exp(-Δt/τ) + τ·(1-exp(-Δt/τ))·drive(x)

其中:
  - τ 来自 DualSourceTemporalEncoder (动态)
  - drive(x) = 可学习的驱动函数 (MLP)
  - decay_rate = 可学习的衰减系数
```

#### 4.3.3 ContextModulatedEdgesV41 — 上下文感知边权重

```python
# 位置: model_ctm_bri_llm_omni_v41.py L263-313
# 参数量/块: ~26K (真正的低秩设计)

公式: W_eff = W₀ + β · (1-gate) · u(ctx) ⊗ v(ctx)

其中:
  - W₀: 静态基底边权重 (SiFu 的 edge_weights)
  - ctx_aggregator: 全局上下文 → mid_dim(48)
  - u(ctx): (D,) 向量, v(ctx): (D,) 向量  → 外积修正矩阵 (D×D)
  - gate: 门控标量, 初始化 0.85 (偏向静态基底)
  - β: 缩放系数

关键: 这是真正的低秩分解! 外积 u⊗v 只有 2D 个自由度,
     而非之前 v3 的 O(D²) 全矩阵 (已修复 bug)
```

#### 4.3.4 MOEFeedForwardV41 — Enhanced MoE + Overflow Re-Routing

```python
# 位置: model_ctm_bri_llm_omni_v41.py L320-594
# 配置: 12 experts, top-2, capacity_factor=1.25

组件清单:
  ├─ Router: Linear(768→12) + Softmax + Top-K(2)
  ├─ Experts: 12 × FeedForward(768→3072→768), SwiGLU
  ├─ Enhanced Shared Expert (NEW):
  │   ├─ Layer 0: FeedForward(full_width, ratio=1.0)   # 全宽主处理
  │   ├─ Layer 1: FeedForward(half_width, ratio=0.5)   # 半宽精炼
  │   ├─ Residual: α·h₀ + β·h₁  (α,β 为可学习参数)
  │   └─ Vector Gate: sigmoid(Linear(768→768)) 逐维门控
  │
  └─ 三级溢出重路由 (训练+推理均启用):
      Level 1: Capacity Check (容量=N/K×1.25)
      Level 2: Secondary Routing (按次优分数重分配)
      Level 3: Shared Expert Fallback (最终兜底, 权重衰减×0.7)
```

#### 4.3.5 DSSiFuBlockV41 — 整合全部 CTM 组件的 SiFu Block

```python
# 位置: model_ctm_bri_llm_omni_v41.py L601-761

完整前向流程:
  1. Input LN (RMSNorm)
  2. 投影到 SiFu 空间: x → h (768→96)
  3. DualStream 时间编码 → 获取动态 τ (调用 DualSourceTemporalEncoder)
  4. Stream A (语义): 信号沿静态边传播 (matmul edge_weights)
  5. Stream B (时间): ODE 演化更新状态 (调用 LocalTemporalEvolver)
  6. Gated Fuse: gate·Stream_A + (1-gate)·Stream_B  (门控汇合)
  7. 能量张量计算 (逐位置累积)
  8. CMEW 边权重调制 (layer > 0 启用, 调用 ContextModulatedEdges)
  9. 残差连接 + 输出投影 (96→768)
  10. Post LN → Enhanced MoE FFN (MOEFeedForwardV41)
  11. 返回: output + aux_loss + stats_dict {tau_mean, cmew_mag, ...}
```

### 4.6 完整模型: MiniMindDSBriLLMOmniV41

```python
# 位置: model_ctm_bri_llm_omni_v41.py L768-1005

初始化参数:
  config: BriLLMOmniConfigV41 (dataclass, 非继承 PretrainedConfig)
  enable_dual_stream: bool = True   # 是否启用 CTM 双流
  enable_cmew: bool = True          # 是否启用上下文边权重

内部结构:
  embed_tokens: Embedding(6400, 768)        # 文本词嵌入
  talker_embed_tokens: Embedding(2112, 768) # 音频码本嵌入
  
  thinker_layers: ModuleList[
    DSSiFuBlockV41 × 10                   # Thinker (文本理解+推理)
  ]
  
  talker_layers: ModuleList[
    DSSiFuBlockV41 × 6                    # Talker (音频码本生成)
  ]
  
  bridge_layer: int = 4                   # Thinker→Talker 桥接点
  
  audio_projector: MMAudioProjector(512→768)  # SenseVoice→隐空间
  vision_projector: MMVisionProjector(768→768) # SigLIP→隐空间
  
  lm_head: Linear(768, 6400)              # 文本输出头 (tie with embed)
  talker_head: TalkerHead(base + 8 adapters) # 8轨音频输出头

forward() 输入:
  input_ids: (B, S) 文本 token IDs
  labels: (B, S) 文本标签 (-100 mask)
  audio_labels: List[(B, S)] × 8  8层音频标签
  audio_inputs: (B, T, 560) SenseVoice fbank 特征
  pixel_values: (B, 3, H, W) 图像像素值 (可选)
  spk_emb: (B, 192) 说话人嵌入 (可选)

forward() 输出 (dict):
  logits: (B, S, 6400) 文本 next-token 概率
  audio_logits: List[(B, S, 2112)] × 8  8轨音频概率
  aux_loss: scalar  MoE 辅助损失
  ctm_metrics: dict  {tau_mean, cmew_magnitude, gate_mean, ...}
```

---

## 五、训练系统

### 5.1 训练脚本层次

```
train_sft_omni.py              # 标准 Omni 训练 (原版, ~260行)
    │  目标: MiniMindOmni (Transformer Attention)
    │  特点: 基础 Cosine LR, batch=32, lr=5e-4
    │
    ▼
train_sft_bri_llm_omni.py       # BriLLM-O 增强 (~1177行)
    │  目标: MiniMindBriLLMOmni (SiFu)
    │  新增: DeepSpeed/CPU Offload/GPU Monitor/SiFu 正则化
    │  特点: batch=16, lr=1e-4, aux_loss_weight=0.1
    │
    ▼
deploy_package/.../train_sft_bri_ctm_pi.py  # CTM v4.1 专用 (~619行)
    │  目标: MiniMindDSBriLLMOmniV41 (CTM-SiFu)
    │  新增: CTM Loss/PINN Loss/完整 MoE 统计/40+ CLI 参数
    │  特点: batch=4, lr=5e-5, physics_weight=0.01
    │
    ▼ (设计文档中定义, 待实现)
train_v41_enhanced()           # ★ v4.1 Enhanced 完整训练循环
       整合: Lion + ESAM + Lookahead + SGWR + GradNorm
             + Z-Loss + Expert Util + R-Drop + Curriculum
             + SeqLen Warmup + BF16 + Selective GC + SWA + Model Soups
```

### 5.2 训练数据流

```
Parquet 文件 (sft_a2a.parquet)
  │  列: conversations(JSON), question_audios(bytes),
  │      answer_audios(list[int]), image_bytes(bytes),
  │      ref_audios(list[int]), spk_emb(list[float])
  │
  ▼
OmniDataset.__getitem__(index)
  │
  ├─ Step 1: 解析 conversations → 选择一轮 assistant 回复截断
  ├─ Step 2: 加载多模态输入
  │   ├─ load_image_inputs() → pixel_values (或 dummy zeros)
  │   └─ load_audio_inputs()
  │       ├─ augment_wav(): 变速/加噪/音量/遮蔽/混响/粉红噪声
  │       └─ augment_mel(): SpecAugment 频率/时间遮蔽
  │       → audio_inputs (T, 560) fbank 特征
  │
  ├─ Step 3: 解析 answer_audios → 8层 audio codes (每8个token交错分配)
  │
  ├─ Step 4: 创建 chat prompt
  │   └─ create_chat_prompt(): audio token 随机插入 + image tag 随机位置
  │       → tokenizer.encode → input_ids (截断到 max_length)
  │
  ├─ Step 5: 生成 labels
  │   ├─ generate_text_labels(): 最后一个 assistant 范围内 label=input_id
  │   └─ 生成 8 层 audio_labels:
  │       ├─ ref_codes 右对齐到 assistant_start 前 (50%概率drop)
  │       ├─ spk_emb 占 1 位 (spk_token=2051)
  │       └─ target codes 从 assistant_start 之后逐层错位填充
  │
  ├─ Step 6: 构造 9 路输入 (★ 关键设计!)
  │   ├─ X_audio: 8路, 每路 Y_audio_layers[i][:-1]       (8, T-1)
  │   ├─ X_text:  1路, input_ids[:-1]                      (T-1,)
  │   └─ input_ids = cat([X_audio, X_text.unsqueeze(0)])  (9, T-1)
  │
  └─ Step 7: apply_scheduled_sampling() — 5% 概率注入噪声

返回: (input_ids[9,T-1], text_labels[T-1], audio_labels[8,T-1],
       audio_inputs[1,T,560], audio_len, pixel_values, spk_emb[192])
```

### 5.3 Loss 计算

```
v4.1 Enhanced 完整 Loss 组成:

L_total = GradNorm-balanced {
    L_text      = CE(logits, labels)              × 3.0 (text_scale)
  + L_audio    = Σ CE(audio_logits[i], labels[i])/8 × 1.0 (audio_scale)
  + L_aux       = LoadBalance + Diversity           × 0.1 (aux_weight)
  + L_gate      = Gate Entropy Regularization       × 0.01 (phase-dependent)
  + L_cmew      = ||W_mod||² L2 Penalty            × 0.005 (phase-dependent)
  + L_tau       = Tau Diversity Regularization      × 0.001 (phase-dependent)
  + L_reroute   = (overflow_rate - target)²         × 0.001 (overflow penalty)
  + L_router_z  = log(Σe^|logits|)²               × 1e-4 (numerical stability)
  + L_expert_util = ΣReLU(threshold-util_i)       × 0.01 (dead expert prevention)
  + L_physics   = AcousticPhysicsReg. (if enabled)  × 0.05 (PINN constraints)
  + L_rdrop     = KL(p₁‖p₂)+KL(a₁‖a₂) (optional) × 1.0 (consistency reg.)
}

GradNorm: 自动平衡各 loss 权重 (alpha=0.12)
  → 无需手动调参, 各任务梯度范数趋于一致
```

### 5.4 4-Phase 渐进训练协议

```
Phase 0 (Epoch 0-2):  Warm-up from Baseline
  └─ DS 冻结, 纯 BriLLM 行为, lr=5e-5(Dense)/8e-5(MoE)
     验证: loss 与原版偏差 < 5%

Phase 1 (Epoch 3-6):  DS 冷启动
  └─ 解冻 encoder+evolver+gates, 冻结 CMEW
     lr_stream_b = 0.05 × lr_base, gate_bias=-2.0
     监控: gate_mean 从 0.12 缓慢上升

Phase 2 (Epoch 7-12): CMEW 激活
  └─ 解冻 CMEW (仅 layer 2+), staticity_gate=0.85
     监控: cmew_magnitude < 0.15

Phase 3 (Epoch 13-20): 联合精调
  └─ 全部解冻, lr_base=3e-5, 分组学习率 (A/B/C/D)
     EMA on DS params, 早停 patience=3
```

### 5.5 学习率调度

```
推荐: SGWR (Cosine-Warm-Restarts)

lr (log scale)
 │    ╱╲        ╱╲              ← T₀=6, T_mult=2
 │   ╱  ╲      ╱  ╲    ╱╲
 │  ╱    ╲    ╱    ╲  ╱  ╲___     ← eta_min=1e-6
 │╱      ╲╱╲                   ← 最终衰减
 │╲
 │  ╲___                           ← 可能陷入局部最优 (原版 cosine)
 └──────────────────────────→ epoch
  0  2  4  6  8  10 12 14 16 18 20
       ↑        ↑
     Restart#1  Restart#2

Warmup: 前 5% 步线性增长 (从 1e-6 → base_lr)
MinLR: 衰减到 base_lr × 0.05 (不归零, 保持微弱探索)
```

---

## 六、数据流水线

### 6.1 数据集格式

**Parquet 必需列:**

| 列名 | 类型 | 说明 |
|------|------|------|
| `conversations` | JSON 字符串 | 多轮对话 `[{"role":"user/assistant","content":"..."}]` |
| `question_audios` | bytes 列表 | 用户音频 (按 user 轮次索引) |
| `answer_audios` | int 列表的列表 | 助手 Mimi codec codes (按 assistant 轮次索引) |
| `image_bytes` | bytes | 图像数据 (JPEG/PNG) |

**可选列:**

| 列名 | 类型 | 说明 |
|------|------|------|
| `ref_audios` | int 列表 | 参考 audio codes (声音克隆) |
| `spk_emb` | float 列表 | 说话人 embedding 向量 (维度 192) |

### 6.2 音频 Token 编排规则

```
input_ids 结构 (9 路, shape=[9, seq_len]):

  路径 0-7:  Audio Token 流 (来自 Mimi 8-layer codebook)
    ┌─ Layer 0 codes (audio_vocab=2048 范围)
    ├─ Layer 1 codes
    ├─ ...
    ├─ Layer 7 codes
    ├─ spk_token (2051, 说话人标记, 1个)
    └─ ref_codes (参考音频, 可选, 右对齐到 assistant 前)
    
  路径 8:   Text Token 流 (来自 tokenizer, vocab=6400)
    ┌─ bos (1)
    ├─ system prompt (如有)
    ├─ user turns (对话历史)
    ├─ <image_pad> × 64 (图像占位符, 如有图像)
    ├─ <audio_pad> (音频占位符)
    └─ assistant response (target, label ≠ -100 区域)

特殊 Token ID 对照:
  audio_pad   = 2049
  audio_stop  = 2050
  audio_spk    = 2051
  image_pad   = 128256 (实际为 <\|image_pad\|> 的 token ID)
  bos          = 1
  eos          = 2
  pad          = 0
```

### 6.3 音频增强策略

```python
# 在 load_audio_inputs() 中执行:

augment_wav():
  ├── random speed change (0.8x ~ 1.2x)     # 语速变化
  ├── random noise addition (SNR 20-40 dB)   # 背景噪声
  ├── random volume change (0.7x ~ 1.3x)     # 音量变化
  ├── time masking (随机遮蔽 5% 时长)        # 时间域遮蔽
  ├── low-pass filtering (截止 4kHz~8kHz)    # 低通滤波
  ├── reverb simulation (RT60 0.2s~0.8s)    # 混响模拟
  └── pink noise injection                  # 粉红噪声

augment_mel():
  ├── frequency masking (mask 0~8 bands)     # SpecAugment 频域
  └── time masking (mask 0~30 frames)        # SpecAugment 时域
```

### 6.4 课程学习难度评分

```python
# 7 维难度评分 (0-10 分):

维度              权重    简单(L1)          固难(L5)
───────────────────────────────────────────────────
duration           0.15    <3秒              >15秒
speaker_count      0.15    1人               ≥3人/重叠
noise_level        0.15    安静录音室         街道/音乐背景
speech_rate        0.10    缓慢清晰           快速/含糊/口音
vocab_complex      0.15    日常用语           专业术语/嵌套
stream_count       0.15    1-2流简单          7-8流全频段
emotion_var        0.15    中性平静           强烈情感/语调变

策略选项:
  Baby Step: 每 total_epochs/n_levels 个 epoch 解锁一级
  One-Pass:  按难度排序, 逐步增加训练比例
  Random Prob: 温度采样 (冷→热, 从偏好简单→均匀)
```

---

## 七、推理与部署系统

### 7.1 推理服务架构

```
用户浏览器 (:7860)
    │
    │ HTTP / WebSocket
    ▼
┌───────────────────────────────────────────┐
│            web_demo.py (Flask)            │
│                                            │
│  ┌─ REST API ──────────────────────┐     │
│  │ GET  /                          │     │
│  │ GET  /call                      │     │
│  │ GET  /voices                     │     │
│  │ GET  /models                     │     │
│  │ POST /switch_model               │     │
│  │ POST /clone_voice                │     │
│  │ POST /delete_voice               │     │
│  │ POST /chat (SSE stream)  ★核心   │     │
│  └──────────────────────────────────┘     │
│                                            │
│  ┌─ WebSocket ────────────────────┐      │
│  │ WS /ws/realtime  ★实时通话      │      │
│  │  (binary PCM audio in/out)     │      │
│  └──────────────────────────────────┘      │
│                                            │
│  ┌─ Model Layer (M dict, Lazy Load) ──┐  │
│  │                                      │  │
│  │  llm_model: AutoModelForCausalLM   │  │
│  │  mimi_model: MimiModel (codec)     │  │
│  │  sensevoice: FunASR (ASR)           │  │
│  │  siglip2: Vision Encoder           │  │
│  │  campplus: Speaker Encoder         │  │
│  │  vad: Silero VAD (ONNX)           │  │
│  │  voices: dict[str→tensor]        │  │
│  └──────────────────────────────────────┘  │
│                                            │
│  Static Files: web_demo.html             │
└────────────────────────────────────────────┘
```

### 7.2 SSE 流式对话流程

```
Client POST /chat {
  text: "你好",
  audio: "base64_encoded_wav",
  image: "base64_encoded_jpeg",  // 可选
  temperature: 0.7,
  max_tokens: 512,
  history: [],                  // 多轮记忆
  voice: "builtin/alice"         // 音色选择
}
    │
    ▼ Server: prepare_turn()
    │  ├─ ASR: audio → SenseVoice → text (异步线程)
    │  ├─ Vision: image → SigLIP2 → tensor
    │  └─ Prompt: build chat template → input_ids
    │
    ▼ Server: run_generate() [MODEL_LOCK 保护]
    │
    │  model.generate(
    │    stream=True,
    │    return_audio_codes=True,
    │    max_new_tokens=512,
    │    temperature=0.7,
    │    top_p=0.85,
    │    do_sample=True,
    │    ref_codes=...,          // 声音克隆
    │    spk_emb=...,             // 说话人嵌入
    │  )
    │
    ▼ SSE Events Stream (ReadableStream):
    │
    │  data: {"type":"user_prompt","content":"ASR识别结果"}
    │  data: {"type":"ttft","text_ttft":ms,"audio_ttft":ms}  // 首Token延迟
    │  data: {"type":"text","content":"你"}                    // 增量文本
    │  data: {"type":"text","content":"好"}                    // 增量文本
    │  data: {"type":"pcm","c":"base64...","d":true}          // 音频帧
    │  data: {"type":"pcm","c":"base64...","d":false}
    │  data: {"type":"done"}                                  // 完成
    │
    ▼ Client (web_demo.html):
    │  ├─ Text: 逐 chunk append 到消息气泡
    │  └─ Audio: 累积 PCM chunks → decode → WAV → play (24000Hz)
    │     └─ 字符级进度绑定 (空格0.2s/标点1s/普通1s)
```

### 7.3 WebSocket 实时通话流程

```
WebSocket Connect → ws://host:7860/ws/realtime
    │
    ▼ Client Init:
    │  getUserMedia({audio}) → AudioContext(24000Hz)
    │  ScriptProcessorNode (4096 samples/frame, 16kHz)
    │
    ▼ Audio Uplink (持续):
    │  Int16 PCM frames → ws.send(binary)
    │
    ▼ Server Processing:
    │  RealtimeSession.push_chunk(chunk)
    │  SileroVAD → speech_end detection
    │
    │  When speech_end detected:
    │    ├─ get_audio() from session buffer
    │    ├─ run_generate() with audio input
    │    └─ Stream back:
    │        ├─ {type:"vad"} → update orb state
    │        ├─ {type:"generating"} → switch to gen mode
    │        ├─ {type:"text"} → append transcript
    │        ├─ {type:"pcm"} → decode & play
    │        └─ {type:"done"} → save history → idle
    │
    │  Interrupt support: 用户说话 → 立即停止生成
    │
    ▼ Client Visual:
    │  SVG Orb animation (Catmull-Rom spline, requestAnimationFrame)
    │    3 layers driven by audio spectrum + volume + state
    │  Camera overlay (getUserMedia video → JPEG base64 context)
    │  State icons: idle/listen/generate/speak/error
```

### 7.4 音色克隆流程

```
User clicks "Clone Voice"
    │
    ▼ 1. 录音 (MediaRecorder, max 6 seconds)
    │  getUserMedia({audio})
    │  MediaRecorder start → countdown display
    │  stop → Blob → Base64
    │
    ▼ 2. 上传
    POST /clone_voice {audio: base64, name: "my_voice"}
    │
    ▼ 3. 服务端处理
    │  ├─ Decode base64 → WAV → resample to 24kHz
    │  ├─ Mimi encode → reference codes (取前 300 帧)
    │  ├─ CAM++ extract → speaker embedding (192d)
    │  └─ Save: voice_clone.pt (包含 codes + embedding)
    │
    ▼ 4. 完成
    Response: {success: true, voice_name: "my_voice"}
    → Auto-switch to new voice
    → Refresh voice list
```

---

## 八、监控与运维系统

### 8.1 三层监控架构

```
┌─────────────────────────────────────────────────────────┐
│                    监控系统架构                            │
│                                                           │
│  Layer 3: 数据采集 (服务器本地)                            │
│  ┌───────────────────────────────────────────────────┐  │
│  │ resource_monitor.py                                │  │
│  │  ├─ /proc/{pid}/stat    → CPU时间/线程数          │  │
│  │  ├─ /proc/{pid}/status  → RSS/VSZ/VmPeak         │  │
│  │  ├─ nvidia-smi           → GPU全局信息             │  │
│  │  └─ nvidia-smi query-compute-apps → 进程级显存    │  │
│  └───────────────────────────────────────────────────┘  │
│                                                           │
│  Layer 2: API 服务端 (Flask :5000)                        │
│  ┌───────────────────────────────────────────────────┐  │
│  │ server_backend.py (Flask threaded=True)           │  │
│  │                                                    │  │
│  │  缓存层 (dict + TTL):                               │  │
│  │    gpu: 5s    log: 2s    progress: 3s              │  │
│  │    processes: 5s  checkpoints: 10s  status: 10s      │  │
│  │                                                    │  │
│  │  14 个 RESTful API 端点:                            │  │
│  │    GET  /api/health      → {status:"ok"}            │  │
│  │    GET  /api/gpu          → {raw, parsed}           │  │
│  │    GET  /api/log          → {content, lines[]}       │  │
│  │    GET  /api/progress     → {epoch, step, loss...}  │  │
│  │    GET  /api/processes    → [{pid, cpu, cmd}]      │  │
│  │    GET  /api/checkpoints  → [{name, size, date}]   │  │
│  │    GET  /api/server_status → {cpu%, mem%, disk%}     │  │
│  │    POST /api/files/list   → {files[], count}        │  │
│  │    POST /api/training/start → {success}             │  │
│  │    POST /api/training/stop  → {success}             │  │
│  │    POST /api/clear_cache   → {success}             │  │
│  └───────────────────────────────────────────────────┘  │
│                                                           │
│  Layer 1: 客户端 (Windows 本地)                           │
│  ┌──────────────┬──────────────────────┬────────────────┐  │
│  │ CLI          │ Tkinter GUI V1 (SSH)  │ Tkinter GUI V3(API)│  │
│  │              │                      │ (推荐)           │  │
│  │ bri_llm_     │ minimind_           │ minimind_        │  │
│  │ monitor.py   │ monitor_gui.py       │ monitor_api.py    │  │
│  │              │                      │                  │  │
│  │ 终端清屏刷新  │ SSH subprocess       │ HTTP Session池    │  │
│  │ requests     │ os.system(ssh)       │ requests.Session  │  │
│  │ 固定60s刷新   │ 固定5s刷新           │ 可配置1-60s      │  │
│  └──────────────┴──────────────────────┴────────────────┘  │
│                                                           │
│  部署方式: deploy_backend.sh → systemd service             │
│  服务名: minimind-monitor.service                          │
│  端口: 5000                                               │
└─────────────────────────────────────────────────────────┘
```

### 8.2 GUI 面板功能布局 (V3 API 版)

```
┌──────────────────────────────────────────────────────────────┐
│  MiniMind Monitor V3                    [_] [□] [×]            │
├────────────────┬─────────────────────────────────────────────┤
│  Server Config │  GPU Status (Tab 1)                         │
│  IP: [______]  │                                             │
│  Port: [____] │  Name: NVIDIA RTX 5070                       │
│               │  Temp: 65°C  Util: 87%  Mem: 10.2/12.0 GB    │
│  [Connect]     │  Power: 175W  Fans: 45%                     │
│               │                                             │
│  Server Status│                                             │
│  CPU: 23.4%   │                                             │
│  Mem: 45.2GB  │                                             │
│  Disk: 67%    │                                             │
│  Uptime: 3d   │                                             │
│               │                                             │
│  Training Ctrl│                                             │
│  Type:[a2a▼] │                                             │
│  [Start][Stop]│                                             │
│               │                                             │
│  Quick Actions│                                             │
│  [GPU][Proc]  │                                             │
│  [CKPT][Export]│                                             │
│               ├─────────────────────┬─────────────────────────┤
│  Refresh Set  │ Training Log (Tab 2)│ Training Progress (Tab 3)│
│  Log: [1]s    │                     │                         │
│  GPU: [10]s   │ [Ep1](350): loss:2.34 │ Epoch: 1/20  Step:350/32214│
│  Progress:[5s]│ txt:1.23 aud:1.11   │ Loss: ████░░ 2.34      │
│  Status: [1]s │ moe:0.003 gpu:85%  │ Text: 1.23  Audio: 1.11 │
│               │                     │ LR: 4.99e-5             │
│               │                     │ ETA: 142min             │
│               │                     │ Progress: [=====>  ] 1.1%│
│               ├─────────────────────┼─────────────────────────┤
│               │ File Manager (Tab 4) │                         │
│               │                     │                         │
│               │ 📁 checkpoints/      │                         │
│               │   ├─ v41_phase0.pth  │                         │
│               │   ├─ v41_phase1.pth  │                         │
│               │   └─ best.pth        │                         │
│               │                     │                         │
│               │ [Refresh][Download] │                         │
└───────────────┴─────────────────────┴─────────────────────────┘

窗口尺寸: 1400×900 (最小 1200×700)
主题: VS Code Dark (#1e1e1e 背景, #007acc 强调色)
字体: 微软雅黑(中文) + Consolas(数值/代码)
```

### 8.3 算力消耗报告 (resource_monitor.py)

运行命令 (服务器本地):
```bash
python resource_monitor.py
```

输出报告板块:

| 板块 | 内容 |
|------|------|
| **CPU 消耗** | 每进程 CPU%/CPU时间/线程数 + 汇总 (核时) |
| **内存消耗** | RSS/VSZ/VmPeak/运行时长 + 内存×时间积分 (MB·小时) |
| **GPU 消耗** | 型号/温度/利用率/功耗 + 训练进程显存分配明细 |
| **总算力** | CPU核时 + GPU显存 + 预估能耗 (kWh) |
| **成本参考** | 云GPU实例成本 ($/hour, 按 $0.5/GPU-hr 估算) |

保存路径: `DATA_ROOT/minimind-o/training_resource_report.txt`

---

## 九、前后端设计详解

### 9.1 Web 前端技术栈 (web_demo.html)

```
技术选型: 纯原生 Vanilla HTML/CSS/JS (无框架依赖)

HTML 结构:
  <body>
    ├── <topbar>     Logo + Model选择 + Voice选择 + Status pill + Call按钮
    ├── <chat-area>  消息流容器
    │   ├── <msg.user>    文本/image/audio waveform
    │   └── <msg.assist> 文本 + audio player + char-level progress
    └── <input-area> [img][mic][textarea][send]

Call Mode (CSS transform overlay transition):
  <call-overlay>
    ├── <hero>       SVG Orb (3-layer Catmull-Rom blob animation)
    ├── <cam-preview> getUserMedia video overlay
    ├── <status-icon> SVG: idle/listen/gen/speak/error
    ├── <timer>      HH:MM:SS
    ├── <latest>     last turn summary
    ├── <controls>   [camera][end]
    └── <transcript> slide-up panel (full session log)

Modals:
  ├── <clone-modal>   Voice clone (record → upload → result)
  └── <snap-modal>    Camera photo capture
```

### 9.2 CSS 设计体系

```css
:root {
  --bg: #1e1e20;           /* 主背景 */
  --fg: #ececef;           /* 主文字 */
  --u: #7fc5e0;            /* 用户气泡 */
  --a: #e5b57a;            /* 助手气泡 */
  --danger: #d84545;       /* 错误/警告 */
  --cam: #7ad88a;          /* 摄像头/成功 */
}

动画集合:
  fi:      消息入场 (fade+translateY, 0.25s ease-out)
  pulse:   录音呼吸 (scale 1→1.1→1, 1s infinite)
  rip:     Call 连接点脉冲 (scale 0→2, opacity 1→0, 1.6s)
  breathe: idle 图标呼吸 (opacity 0.4↔1, 2.2s)
  sigin:   listen 声波动画 (3相位 Catmull-Rom, 1.6s)
  spin:    generating 旋转 (360°, 1.2s linear)
  radout:  speak 响应辐射 (3相位, 1.3s)

响应式: @media(max-width:540px) 移动端适配
  - 输入区固定底部
  - 消息区自适应高度
  - 字体缩小至 14px
```

### 9.3 JavaScript 模块划分

```
├── 音频引擎
│   ├── decPcm(b64)          Base64 → Int16Array + Float32Array (淡入淡出)
│   ├── buildWav(chunks, sr)  PCM → WAV Blob (手工 RIFF header)
│   ├── attachProg(audio, el)  字符级播放进度绑定
│   └── mkPlayer(src)         自定义播放器 (play/pause/seek/time)
│
├── Chat 模式逻辑
│   └── send()                ★ 核心: fetch SSE → ReadableStream → 事件分发
│       ├── payload 构建 (text/audio/image/history/voice)
│       ├── AbortController 中断支持
│       └── PCM 串行解码播放队列 (防重叠)
│
├── Call 模式逻辑
│   └── initCall()             ★ 核心: WebSocket + MediaRecorder + VAD
│       ├── 麦克风初始化 (AudioContext 24000Hz)
│       ├── WebSocket 二进制上行 (ScriptProcessorNode 16kHz)
│       ├── 消息下行分发 (vad/text/pcm/done)
│       ├── SVG Orb 渲染 (requestAnimationFrame 循环)
│       └── 摄像头上行 (定期截图 JPEG base64)
│
└── 音色克隆
    └── cloneRecBtn.onclick   录音(≤6s) → Base64 → POST /clone_voice → 刷新列表
```

### 9.4 后端 API 设计规范

**server_backend.py (Flask)**

| 端点 | 方法 | 认证 | 缓存 | 超时 | 返回格式 |
|------|------|------|------|------|---------|
| `/api/health` | GET | 无 | 无 | 2s | `{status, version}` |
| `/api/gpu` | GET | 无 | 5s | 10s | `{raw: str, parsed: dict}` |
| `/api/log` | GET | 无 | 2s | 10s | `{content, lines[], total, latest}` |
| `/api/log?lines=N&type=X` | GET | 无 | 2s | 10s | 同上 (指定行数和类型) |
| `/api/progress` | GET | 无 | 3s | 10s | `{epoch, step, loss, text_loss, audio_loss, lr, eta, progress_pct}` |
| `/api/processes` | GET | 无 | 5s | 10s | `{running, count, processes[]}` |
| `/api/checkpoints` | GET | 无 | 10s | 10s | `{files[], count}` |
| `/api/server_status` | GET | 无 | 10s | 10s | `{cpu_usage, memory, disk_usage, uptime}` |
| `/api/files/list` | POST | 无 | 10s | 10s | `{files[], count}` (body: `{path}`) |
| `/api/training/start` | POST | 无 | 无 | 30s | `{success, message, pid}` (body: `{type: t2a/a2a/a2a_full/custom}`) |
| `/api/training/stop` | POST | 无 | 无 | 10s | `{success, message}` |
| `/api/clear_cache` | POST | 无 | 无 | 2s | `{success, cleared_keys[]}` |

**日志解析正则** (`parse_log_line()`):
```python
pattern = r'Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\),\s*loss:\s*([\d.]+),\s*text:\s*([\d.]+),\s*audio:\s*([\d.]+)'
# 提取: epoch, total_epoch, step, total_step, loss, text_loss, audio_loss
```

---

## 十、技术栈与依赖

### 10.1 Python 依赖 (requirements.txt)

| 包名 | 版本 | 用途 | 必需性 |
|------|------|------|--------|
| `torch` | ≥2.4.0 (cu124) | PyTorch 深度学习框架 | ★ 必须 |
| `transformers` | ≥4.57.6 | HuggingFace 模型/Tokenizer | ★ 必须 |
| `torchaudio` | ≥2.6 | 音频处理 (resample/load/save) | ★ 必须 |
| `soundfile` | 0.13.1 | 音频文件读写 (wav/flac) | ★ 必须 |
| `librosa` | 0.11.0 | 音频特征提取 (mel/fbank) | ★ 必须 |
| `pyarrow` | ≥23.0 | Parquet 数据集读写 | ★ 必须 |
| `funasr` | ≥1.3.1 | SenseVoice ASR 引擎 | ★ 必须 (有音频) |
| `onnxruntime` | ≥1.23 | Silero VAD ONNX 推理 | ★ 必须 (有音频) |
| `flask` | ≥3.0 | Web 推理服务后端 | ★ 必须 (推理) |
| `flask-cors` | ≥4.0 | CORS 跨域支持 | ★ 必须 (推理) |
| `flask-sock` | ≥0.7 | WebSocket 支持 | ★ 必须 (推理) |
| `Pillow` | ≥10.0 | 图像处理 | ★ 必须 (有视觉) |
| `numpy` | ≥1.26 | 数值计算 | ★ 必须 |
| `swanlab` | ≥0.7 | 实验追踪 (替代 wandb) | 可选 |
| `accelerate` | ≥1.0 | 分布式训练加速 | 可选 (多GPU) |
| `deepspeed` | ≥0.14 | 大模型分布式训练 | 可选 (ZeRO offload) |
| `peft` | ≥0.12 | LoRA/QLoRA 微调 | 可选 |
| `speechbrain` | ≥1.1 | 语音处理工具箱 | 可选 |

### 10.2 硬件要求

| 组件 | 最低配置 | 推荐配置 | 本项目基准 |
|------|---------|---------|-----------|
| **GPU** | RTX 3060 12GB | RTX 4090 24GB | **RTX 5070 12GB** |
| **VRAM** | 8 GB | 16 GB | 12 GB (需 GC) |
| **CPU** | 8核 16线程 | 16核 32线程 | i9-10980XE |
| **RAM** | 32 GB | 64 GB | 128 GB |
| **存储** | 50 GB SSD | 200 GB NVMe SSD | 取决于数据集大小 |
| **OS** | Ubuntu 20.04+ | Ubuntu 22.04 LTS | Ubuntu 20.04 |
| **CUDA** | 12.1+ | 12.4+ | 12.2 |
| **Python** | 3.10+ | 3.10+ | 3.13 |

### 10.3 RTX 5070 12GB 显存预算表

| 模式 | Batch | SeqLen | GC | 显存占用 | 余量 |
|------|-------|--------|-----|---------|------|
| Dense | 8 | 768 | OFF | ~13.5 GB | ❌ OOM |
| Dense | 8 | 512 | OFF | ~10.5 GB | ⚠️ 1.5GB |
| Dense | 6 | 384 | OFF | ~8.2 GB | ✅ 3.8GB |
| **MoE** | **4** | **512** | **ON** | **~11.2 GB** | **⚠️ 0.8GB** |
| MoE | 4 | 384 | ON | ~8.5 GB | ✅ 3.5GB |
| MoE | 4 | 352 | ON | ~7.8 GB | ✅ 4.2GB |
| MoE | 6 | 256 | ON | ~6.5 GB | ✅ 5.5GB |

> **注意**: Gradient Checkpointing 在 12GB MoE 模式下是**必须开启**的!

---

## 十一、配置参数速查表

### 11.1 模型配置 (BriLLMOmniConfigV41)

| 参数 | 默认值 | 范围 | 说明 |
|------|--------|------|------|
| `hidden_size` | 768 | 固定 | 隐藏层维度 |
| `vocab_size` | 6400 | 固定 | 文本词表大小 |
| `audio_vocab_size` | 2112 | 固定 | 音频词表 (2048 Mimi + 64 special) |
| `num_hidden_layers` | 10 | 6-16 | Thinker 层数 |
| `num_talker_hidden_layers` | 6 | 4-10 | Talker 层数 |
| `sifu_hidden_size` | 96 | 64-128 | SiFu 信号空间维度 |
| `use_moe` | True | bool | 启用 MoE |
| `num_experts` | 12 | 4-16 | MoE 专家总数 |
| `num_experts_per_tok` | 2 | 1-4 | 每 token 激活专家数 |
| `moe_intermediate_size` | 3072 | - | FFN 中间维度 (4×H) |
| `use_shared_expert` | True | bool | DeepSeek 式常驻专家 |
| `shared_expert_ratio` | 1.0 | 0.5-1.0 | Shared Expert 宽度比 |
| `shared_expert_n_layers` | 2 | 1-3 | Shared Expert 层数 |
| `shared_expert_vector_gate` | True | bool | 向量门控 (vs 标量) |
| `capacity_factor` | 1.25 | 1.0-2.0 | 专家容量倍数 |
| `enable_overflow_reroute` | True | bool | 溢出重路由 |
| `enable_dual_stream` | True | bool | CTM 双流 |
| `enable_cmew` | True | bool | 上下文边权重 |
| `enable_pinn` | False | bool | PINN 物理约束 (默认关) |
| `max_position_embeddings` | 32768 | - | 最大序列长度 |
| `bridge_layer` | 4 | - | Thinker→Talker 桥接层 |

### 11.2 训练配置 (V41EnhancedTrainingConfig)

| 类别 | 参数 | 默认值 | 说明 |
|------|------|--------|------|
| **优化器** | `optimizer_name` | lion | lion / adamw |
| | `lion_lr` | 1e-4 | Lion 学习率 |
| | `adamw_lr` | 5e-5 | AdamW 学习率 |
| **SAM** | `use_sam` | True | ESAM 泛化增强 |
| | `sam_rho` | 0.05 | 扰动半径 |
| | `sam_frequency` | 4 | ESAM 执行频率 (每N步) |
| **Lookahead** | `use_lookahead` | True | 收敛稳定 |
| | `lookahead_k` | 5 | 同步周期 |
| **LR 调度** | `lr_schedule` | sgwr | cosine / sgwr |
| | `sgwr_T0` | 6 | 第一个周期长度 |
| | `sgwr_Tmult` | 2 | 周期增长倍数 |
| **Loss 平衡** | `loss_balance` | gradnorm | fixed / gradnorm / uncertainty |
| | `gradnorm_alpha` | 0.12 | 反向强度 |
| **MoE 增强** | `enable_z_loss` | True | Router Z-Loss |
| | `enable_expert_util` | True | 防止死专家 |
| | `util_threshold` | 0.03 | 最低利用率 3% |
| | `use_rdrop` | False | R-Drop (2x开销, 默认关) |
| **课程学习** | `enable_curriculum` | True | 难度递增训练 |
| | `curriculum_strategy` | baby_step | baby_step / one_pass / random_prob |
| **序列长度** | `enable_seqlen_warmup` | True | 渐进式 256→384→512 |
| **精度** | `precision` | bf16 | bf16 / fp16 / fp32 |
| | `fp8_mode` | 0 | 0=off / 1=保守 / 2=激进 |
| | `selective_gc` | True | 选择性 GC |
| **SWA** | `use_swa` | True | 模型平均 (epoch 15+) |
| | `swa_start` | 15 | SWA 开始 epoch |
| **Model Soups** | `use_model_soups` | True | 训练结束自动构建 |
| **基础训练** | `epochs` | 20 | 总轮数 |
| | `batch_size` | 4 | 批大小 (MoE 12GB) |
| | `accumulation_steps` | 8 | 梯度累积 (有效batch≈32) |
| | `grad_clip_global` | 0.5 | 全局梯度裁剪 |
| | `warmup_ratio` | 0.05 | Warmup 占比 |

### 11.3 推理配置 (web_demo.py)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--port` | 7860 | 服务端口 |
| `--device` | auto | cuda / cpu |
| `--audio_chunk_frames` | 4 | Mimi 流式解码帧数 |
| `--audio_overlap` | 2 | 重叠帧数 |
| `--max_history_turns` | 0 | 对话历史轮数 (0=无) |
| `--open_thinking` | 0 | 思考链模式 |

---

## 十二、部署指南

### 12.1 从零开始 (一键脚本)

```bash
# Step 1: 安装 NVIDIA 驱动 (Rocky Linux 9.x)
bash install_nvidia_driver.sh

# Step 2: 创建 Conda 环境
bash setup_minimind_env.sh
conda activate minimind-o

# Step 3: 验证 GPU
bash verify_gpu.sh

# Step 4: 初始化服务器环境 (下载模型等)
bash server_setup.sh

# Step 5: 部署监控后端
bash deploy_backend.sh
# → Flask 服务启动在 :5000 (systemd 守护)

# Step 6: 启动训练
bash start_training.sh
# 或手动:
#   python trainer/train_sft_bri_llm_omni.py \
#     --from_weight ../out/llm_768.pth \
#     --epochs 20 --batch_size 4 --accumulation_steps 8 \
#     --use_grad_checkpoint 1

# Step 7: 启动监控 (本地 Windows)
python minimind_monitor_api.py    # GUI V3 (推荐)
# 或
python bri_llm_monitor.py        # CLI 终端版
```

### 12.2 v4.1 CTM 模型训练命令

```bash
# RTX 5070 12GB 推荐配置
torchrun --nproc_per_node=1 --master_port 29580 \
    python deploy_package_v4.1_fixed/trainer/train_sft_bri_ctm_pi.py \
    --learning_rate 5e-5 \
    --epochs 20 \
    --batch_size 4 \
    --accumulation_steps 8 \
    --max_seq_len 352 \
    --num_experts 12 \
    --enable_dual_stream 1 \
    --enable_cmew 1 \
    --enable_pinn 0 \
    --use_grad_checkpoint 1 \
    --precision bf16 \
    --use_amp 1
```

### 12.3 v4.1 Enhanced 训练命令 (含所有高级特性)

```bash
python train_v41_enhanced.py \
    --optimizer lion \
    --use_sam 1 --sam_mode ESAM --sam_frequency 4 \
    --use_lookahead 1 \
    --lr_schedule sgwr \
    --loss_balance gradnorm \
    --enable_z_loss 1 \
    --enable_expert_util 1 \
    --enable_curriculum 1 \
    --enable_seqlen_warmup 1 \
    --precision bf16 \
    --selective_gc 1 \
    --use_swa 1 \
    --use_model_soups 1 \
    --use_rdrop 0 \
    --fp8_mode 0
```

### 12.4 推理服务启动

```bash
cd minimind-o-master
python webui/web_demo.py \
    --port 7860 \
    --device cuda \
    --load_from ./   # 或指定 HF 模型目录
# 访问: http://localhost:7860
```

---

## 十三、已知问题与修复记录

### 13.1 已修复的问题

| # | 问题 | 影响 | 修复方案 | 状态 |
|---|------|------|---------|------|
| 1 | **Balance Loss 量级异常** (~2000) | Loss 无法收敛 | 改用比率而非绝对计数 | ✅ 已写入 v4.1 |
| 2 | **CMEW O(D²) bug** (v3→v4) | 参数爆炸 | 重写为真低秩外积 u⊗v | ✅ 已写入 v4.1 |
| 3 | **iterts 拼写** (train_sft_bri_llm_omni.py L255) | NameError | 改为 iters | ✅ 已发现待修 |
| 4 | **self.api_base 未定义** (monitor前端) | 运行时报错 | __init__ 中初始化 | ✅ 已发现待修 |
| 5 | **Embedding 越界访问** (v4.1 部署包) | CUDA device-side assert | `input_ids.clamp(0, vocab-1)` | ✅ deploy_package 已修复 |
| 6 | **MoE Router 边界断言** | 训练崩溃 | `_forward_no_reroute_v2` 安全版 | ✅ deploy_package 已修复 |
| 7 | **spk_emb 维度不匹配** (192 vs 768) | 形状错误 | 动态创建投影层 | ✅ deploy_package 已修复 |
| 8 | **GPU 利用率低** (<30%) | 训练慢 | 优化 DataLoader (workers=8, prefetch=4, pin_memory) | ✅ 已写入优化方案 |
| 9 | **监控面板更新延迟** (100-500ms) | 体验差 | SSH→HTTP API 重构 (延迟降至 10-50ms) | ✅ server_backend + monitor_api |
| 10 | **推理时关闭重路由** | train/inference 行为不一致 | 移除 `or not self.training` 条件 | ✅ 已写入 v4.1 |

### 13.2 待改进项

| # | 问题 | 建议 | 优先级 |
|---|------|------|-------|
| 1 | **SiFu Cache 未启用** | `stream_generate` 中每次传入完整序列, cache 为预留接口 | P2 |
| 2 | **Position Embedding 冗余** | 每个 SiFuBlock 有独立 position_embed (共 ~25M) | P1 (已设计全局共享方案) |
| 3 | **R-Drop 默认关闭** | 一致性正则化可提升泛化, 但开销 2x | P2 (建议后期开启) |
| 4 | **FP8 实验性** | 需要特定硬件+transformers-engine 库 | P3 (实验性) |
| 5 | **HuggingFace 不兼容** (ctm_v41) | 独立 nn.Module 实现, 无法使用 HF 生态工具 | P2 (考虑包装层) |
| 6 | **resource_monitor.py 变量名错误** | `total_training_mb` 应为 `total_training_gpu` | P3 (小修复) |
| 7 | **monitor_gui.py 使用 SSH** | 比 API 版本慢 10 倍, 仅作备用 | P0 (已有 V3 API 版替代) |

---

## 附录 A: 文件索引速查表

| 文件路径 | 行数 | 功能 | 依赖关系 |
|---------|------|------|---------|
| `model/model_minimind.py` | 395 | 基础 LLM (Transformer) | 无 |
| `model/model_omni.py` | 462 | 多模态 Omni (Attn) | minimind.py |
| `model/model_bri_llm_omni.py` | 876 | BriLLM SiFu 版 | omni.py |
| `model/model_ctm_bri_llm_omni_v41.py` | 1056 | **CTM v4.1 融合版** | 无 (独立) |
| `dataset/omni_dataset.py` | 329 | 数据引擎 | model/omni |
| `trainer/train_sft_omni.py` | ~260 | 标准训练 | omni dataset |
| `trainer/train_sft_bri_llm_omni.py` | ~1177 | BriLLM 训练 | bri_llm_omni |
| `trainer/trainer_utils.py` | ~230 | 共享工具 | 所有训练脚本 |
| `trainer/ds_config_zero_offload.json` | 40 | DeepSpeed 配置 | train 脚本 |
| `webui/web_demo.py` | 503 | 推理服务端 | 全部 model |
| `webui/web_demo.html` | 727 | 推理前端 SPA | web_demo.py |
| `scripts/web_demo_omni.py` | 260 | Gradio Demo | omni model |
| `scripts/convert_omni.py` | 44 | 格式转换 | omni model |
| `eval_omni.py` | 239 | 评估/推理 CLI | 全部 model |
| `server_backend.py` | ~423 | Flask API 后端 | 无 |
| `minimind_monitor_api.py` | ~663 | GUI V3 (API) | server_backend |
| `minimind_monitor_gui.py` | ~693 | GUI V1 (SSH) | SSH |
| `bri_llm_monitor.py` | ~190 | CLI 监控 | server_backend |
| `resource_monitor.py` | ~415 | 算力统计 | 无 |
| `deploy_package/.../model_bri_ctm_pi_a2a_moe.py` | 1324 | v4.1 生产模型 | 无 (独立) |
| `deploy_package/.../train_sft_bri_ctm_pi.py` | 619 | v4.1 训练脚本 | 上方模型 |
| `CTM_BriLLM_Deep_Fusion_v4.1.md` | ~5500 | **主设计文档** | 无 |

---

## 附录 B: 关键代码引用索引

| 功能 | 文件 | 行号范围 |
|------|------|---------|
| **SiFu 信号传播** | model_bri_llm_omni.py | L70-L95 |
| **SiFu Cache** | model_bri_llm_omni.py | L155-L275 |
| **DualStream 编码器** | model_ctm_bri_llm_omni_v41.py | L143-L225 |
| **时间演化 ODE** | model_ctm_bri_llm_omni_v41.py | L228-L260 |
| **CMEW 边权重** | model_ctm_bri_llm_omni_v41.py | L263-L313 |
| **Enhanced MoE FFN** | model_ctm_bri_llm_omni_v41.py | L320-L594 |
| **DSSiFuBlock** | model_ctm_bri_llm_omni_v41.py | L601-L761 |
| **完整模型 forward** | model_ctm_bri_llm_omni_v41.py | L873-L985 |
| **OmniDataset 9路输入** | omni_dataset.py | L220-L290 |
| **音频增强** | omni_dataset.py | L138-L153 |
| **BriLLM 训练循环** | train_sft_bri_llm_omni.py | L388-L614 |
| **GPU 监控器** | train_sft_bri_llm_omni.py | L62-L232 |
| **SSE 流式对话** | web_demo.py | L297-L350 |
| **WebSocket 实时通话** | web_demo.py | L353-L440 |
| **SPA 前端 Chat** | web_demo.html | L433-L479 |
| **SPA 前端 Call** | web_demo.html | L583-L724 |
| **Flask API 后端** | server_backend.py | 全文 |
| **Lion 优化器** | CTM_BriLLM_Deep_Fusion_v4.1.md §12.1 | - |
| **ESAM** | CTM_BriLLM_Deep_Fusion_v4.1.md §12.1 | - |
| **GradNorm** | CTM_BriLLM_Deep_Fusion_v4.1.md §12.3 | - |
| **课程学习** | CTM_BriLLM_Deep_Fusion_v4.1.md §12.5 | - |
| **PINN 物理正则** | CTM_BriLLM_Deep_Fusion_v4.1.md §11.2 | - |

---

> **文档结束**
> 
> 本项目书覆盖了 WZB-MODLE 项目的全部组件：**4 个模型版本** → **训练系统** → **数据流水线** → **推理部署** → **监控运维** → **前后端设计** → **技术栈** → **配置参数** → **部署指南** → **问题记录**
> 
> 详细架构设计请参阅: [CTM_BriLLM_Deep_Fusion_v4.1.md](./CTM_BriLLM_Deep_Fusion_v4.1.md) (§1-§12, ~5500 行)
