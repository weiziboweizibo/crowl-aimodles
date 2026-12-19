# CrowL-Nano v6.1 — 0.4B 纯文字 MoE 训练设计方案（v2 · 保留完整 v6.1 架构）

> **项目代号**: CrowL-Nano (纯文字版 CrowL)
> **版本**: v6.1-Lite | **目标硬件**: RTX 4080 SUPER 16GB 单卡可训练
> **总参数量**: ~390M（标称 0.4B）| **激活参数**: ~120M（稀疏率 ~31%）
> **基础架构**: CrowL v6.1 全特性保留（无限上下文 + SiFu + CTM + 三重循环门控 + 三级回滚）
> **MoE 配置**: 33 个路由专家 + 1 个常驻专家，每次激活 4 路由 + 1 常驻（常驻 = 普通 4 倍参数）

---

## 目录

- [一、设计目标与约束](#一设计目标与约束)
- [二、v6.1 架构特点保留清单（核心）](#二v61-架构特点保留清单核心)
- [三、总体架构](#三总体架构)
- [四、无限上下文设计（v6.1 核心 DNA）](#四无限上下文设计v61-核心-dna)
- [五、MoE 专家系统设计](#五moe-专家系统设计)
- [六、门控体系设计](#六门控体系设计)
- [七、回滚系统轻量化](#七回滚系统轻量化)
- [八、参数量精确核算](#八参数量精确核算)
- [九、显存预算与训练可行性](#九显存预算与训练可行性)
- [十、训练策略](#十训练策略)
- [十一、推理优化](#十一推理优化)
- [十二、实施路线图](#十二实施路线图)

---

## 一、设计目标与约束

| 维度 | 约束 |
|------|------|
| 硬件 | RTX 4080 SUPER 16GB（单卡） |
| 参数量 | 总参 **~0.4B** |
| 模态 | **纯文字**（砍图像/音频编码器与输出网络） |
| MoE | 33 路由专家 + 1 常驻；激活 4+1；常驻 = 普通 **4 倍参数** |
| **架构 DNA** | **保留 v6.1 全部核心特点**：无限上下文 / SiFu / CTM / 三重循环门控 / 三级回滚 / 门控驱动 / 稀疏激活 |
| 语言 | 中文优先（32K 词表） |

### 设计原则（v6.1 六原则全保留）

```python
nano_principles = {
    'P1_模态原生': '纯文字但架构统一（SiFu 语义空间不区分模态）',
    'P2_门控驱动': 'MainGate → SubGate → LoopGate 三级门控全保留',
    'P3_循环深化': '三重循环门控独立控制"想够了没"',
    'P4_语义中心': '内部统一语义空间（SiFu D 维信号）',
    'P5_稀疏高效': '0.4B 总参但每次激活 ~120M（31%）',
    'P6_无限上下文': '继承 Gated Cumsum + RoPE + 分段缓存 → O(1) decode',
}
```

---

## 二、v6.1 架构特点保留清单（核心）

| v6.1 架构特点 | 是否保留 | 说明 |
|--------------|---------|------|
| **无限上下文（∞ Context）** | ✅ **全保留** | RoPE + Gated Cumsum 固定 D 维状态压缩 + 分段缓存，O(1) decode |
| **SiFu 图信号传播** | ✅ **全保留** | 替代 Attention 的图信号传播（edge_weights + 信号累积），每层核心 |
| **CTM 连续思维（双流时间编码）** | ✅ **全保留** | RoPETemporalEncoder + LocalTemporalEvolver（共享跨层） |
| **CMEW 上下文调制边权重** | ✅ 保留 | ContextModulatedEdges，残差层动态调制（rank=4 轻量） |
| **三重循环门控** | ✅ 全保留 | LoopGate₁(语义) / GuideLoopGate(思考) / LoopGate₂(生成) |
| **三级回滚 + QualityMonitor** | ✅ 保留（轻量化） | 850M→6M，保留 L1/L2/L3 决策 + 课程式训练 |
| **门控驱动（MainGate→SubGate）** | ✅ 保留 | 纯文字：MainGate 文本分流 + 8 个子网络 Top-2 |
| **MoE 专家系统（33+1）** | ✅ 核心 | 用户指定配置 |
| **稀疏激活** | ✅ 全保留 | 31% 活跃 |
| **四阶段流水线** | ✅ 保留（文字版） | 理解→思考→生成→输出（纯文字裁剪） |
| 多模态编码器 | ✂️ 裁剪 | 纯文字不需要图像/音频编码 |
| AssociationNet/IntegrationNet 大网 | ✂️ 裁剪 | 0.4B 短上下文由 SiFu 全局累积替代 |

**关键**: 无限上下文不是"附加功能"，而是 **SiFu 架构的自然结果**（v4.2-Infinite 已验证：SiFu 的 cumsum 机制天然将任意长度历史压缩为固定 D 维向量 + RoPE 零参数位置编码 → 真正无限上下文）。

---

## 三、总体架构

```
CrowL-Nano v6.1 — 0.4B 纯文字（v6.1 全特性）

输入文本
  │
  ▼
Token Embedding (tied, 25.2M)
  │
  ▼
┌─────────────────────────────────────────────────────────────┐
│ 共享 CTM 时间底座（跨层共享）                                 │
│   RoPETemporalEncoderV42 (双流时间编码)                     │
│   LocalTemporalEvolverV42 (局部时间演化)                    │
└─────────────────────────────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────────────────────────────┐
│ 主干：10 × InfiniteSiFuBlockV42 (每层 ~36.5M)               │
│                                                             │
│  Block 内部（v6.1 完整结构）：                              │
│   ① SiFu 图信号传播:                                       │
│      input_proj → GELU → edge_weights(图传播)              │
│      + RoPE(无限位置) + CMEW(上下文调制边)                  │
│      → Gated Cumsum(无限历史压缩, O(1))                    │
│   ② 双流时间融合 (CTM):                                    │
│      shared_encoder/evolver 时间状态注入                    │
│   ③ MoE FFN: 33 路由专家 + 1 常驻(4×)                      │
│      Router Top-4 + 常驻 = 5 专家激活                       │
│   ④ LoopGate₁(语义循环判断) + QM(质量监控)                 │
└─────────────────────────────────────────────────────────────┘
  │
  ▼
SemanticExtractor + GuideLoopGate (思考循环 ≤32 轮)
  │  ↻ GuideLoop 循环调用专家系统深度推理
  ▼
LoopGate₂ (生成完整性) + LM Head (tied)
  │
  ▼
文本输出（无限上下文：任意长度输入，O(1) decode）
```

**与 v6.0/6.1 官方架构的对应**：

```
v6.1 官方                          CrowL-Nano
────────────────────────────      ─────────────────────────
P1 理解: MainGate→ModNets      →  MainGate→SiFu Block×10
         →SubGates→AssocNet    →  (AssocNet 由 SiFu 全局累积替代)
         →IntegrationNet       →  (SiFu 信号融合替代)
         →SemanticExtractor    →  SemanticExtractor ✅
         →LoopGate₁            →  LoopGate₁ ✅
P2 思考: GuideLoopGate         →  GuideLoopGate ✅
         →ExpertSystem(24)     →  ExpertSystem(33+1) ✅
P3 生成: MultiGenNet(4头)       →  LM Head 串行（0.4B 无需并行头）
         →LoopGate₂            →  LoopGate₂ ✅
P4 输出: OutputGate→OutNets    →  纯文字直接输出
∞ 上下文: RoPE+Ring Attention  →  RoPE+GatedCumsum+分段缓存 ✅
```

---

## 四、无限上下文设计（v6.1 核心 DNA）

### 4.1 机制（继承 v4.2-Infinite / v5.2，已验证）

```
每层 SiFu 块内部：
  signal = activation(input_proj(h))            # H → D 维信号 (D=192)
  s' = edge_weights @ signal                    # 图信号传播（全连接边）
  s' = s' + dual_stream_time(s')                # CTM 时间演化注入
  s' = apply_rope(s', positions)                # RoPE 相对位置（零参数）
  s' = cmew(s')                                 # 上下文调制边权重
  out = gated_cumsum(s')                        # ★ 无限历史压缩

GatedCumsum（O(1) decode 关键）:
  u = sigmoid(update_gate(s))   # 更新门
  f = sigmoid(forget_gate(s))   # 遗忘门（初始化 bias=1.0 偏向记忆）
  state_t = f ⊙ state_{t-1} + u ⊙ s_t           # 固定 D 维状态递归
  → 任意长度输入，状态始终 D 维 → 推理显存 O(1)，不随长度增长
```

### 4.2 训练时的无限上下文策略

| 阶段 | 长度 | 策略 |
|------|------|------|
| S0 预训练 | 2048 | 标准分段训练，RoPE 外推验证 |
| S1 MoE 分化 | 4096 | 长序列强化 |
| S2 指令微调 | 8192 | 分段缓存（Ring-style chunking） |
| 推理 | **∞（128K+）** | Gated Cumsum 状态续传，O(1) decode |

### 4.3 与"标准 Transformer"的对比（为何是 v6.1 特性）

| 维度 | 标准 Attention | **CrowL-Nano (v6.1)** |
|------|---------------|----------------------|
| 上下文上限 | 训练长度内 | **∞（无理论上限）** |
| 推理显存 | O(seq_len) KV 缓存 | **O(1) 固定 D 维状态** |
| 位置编码 | RoPE（受训练长度限制） | RoPE + Gated Cumsum 外推 |
| 长文能力 | 训练时截断 | 任意长度续写不退化 |

---

## 五、MoE 专家系统设计

### 5.1 专家池（33 + 1）

| 组 | 专家数 | 专家名 | 专长 |
|----|--------|--------|------|
| 🔬 推理类 | 10 | logic/causal/analogical/abductive/temporal/spatial/commonsense/counterfactual/planning/meta | 形式与因果推理、时序空间、常识、反事实、规划 |
| 📐 知识类 | 9 | math/code/knowledge_retrieval/scientific/legal/medical/financial/history/cultural | 数学代码、各领域知识 |
| 🎨 创造类 | 7 | creative/design/brainstorm/roleplay/metaphor/poetry/story | 创作与发散思维 |
| 🔍 校验类 | 7 | factcheck/consistency/bias/dedup/grammar/security/instruction_follow | 事实一致性、语法、安全、指令遵循 |
| **常驻** | **1** | SharedCore（4 倍参数） | 通用语言底座 |
| **合计** | **34** | | |

### 5.2 参数量（每层）

```
普通专家 (SwiGLU): 3 × 768 × 384 = 0.885M
常驻专家 (SwiGLU): 3 × 768 × 1536 = 3.54M（= 普通 × 4 ✅）
每层 MoE = 33 × 0.885M + 3.54M = 32.74M
10 层专家池 = 327.4M
激活 (4+1) = 4×0.885 + 3.54 = 7.08M/层
```

### 5.3 路由

```
Router: 768 → 33 打分 → Top-4 softmax → 加权求和
+ 常驻专家始终激活（DeepSeek 风格独立加权）
输出 = Σ(gate_i × expert_i(x)) + shared(x) × 1.0
aux_loss = α × Σ(N_e/(K·T)) × P_e（α=0.01 负载均衡）
```

---

## 六、门控体系设计

### 6.1 MainGate（文本主门控，每层）

纯文字版主门控做**任务类型分流**（推理/问答/生成/代码…），0.1M/层。

### 6.2 SubGates（8 个文本子网络，Top-2 激活，共 1.48M）

| # | 子网络 | 专长 |
|---|--------|------|
| S1-S8 | ChineseSimp/ChineseTrad/English/Code/MathFormula/LogicReason/Creative/GeneralText | 中文简繁/英/代码/数学/逻辑/创作/通用 |

### 6.3 三重循环门控

| 门控 | 控制 | 上限 | 早停信号 |
|------|------|------|---------|
| LoopGate₁ | 语义提取深度 | 16 轮 | hidden 变化 < 阈值 |
| GuideLoopGate | 专家思考深度 | 32 轮 | 置信度稳定 |
| LoopGate₂ | 生成完整性 | 24 轮 | EOS / 完整性达标 |

循环效率损失：`λ × (count₁/4 + count₂/8 + count₃/6)`。

---

## 七、回滚系统轻量化

v6.1 的 850M → **~6M**（保留 L1/L2/L3 三级 + 课程式训练）：

| 组件 | 规模 | 功能 |
|------|------|------|
| QualityMonitor ×4 | 4×(768→128→1) ≈ 0.6M | MoE 输出/语义/语法/指令匹配质量 |
| RollbackManager | 768→256→3 ≈ 0.6M | L1/L2/L3 决策 |
| CheckpointBuffer | 复用 KV 状态段 ≈ 0.5M | 各层 SiFu 状态快照 |
| 状态恢复头 | 0.9M | 回滚后恢复 |
| 校准头 | ~1M | quality_calibration 损失 |

**回滚感知训练**（v6.1 D.5.1）：8% 故障注入 + QM 打分损失 0.3 + 决策损失 0.2 + 效率损失 0.1 + 频率正则 0.05（目标 8% 回滚率）。

---

## 八、参数量精确核算

### 8.1 核心超参

| 参数 | 值 |
|------|-----|
| vocab | 32768 |
| hidden (H) | 768 |
| SiFu 信号维度 (D) | 192 |
| 层数 | 10 |
| CMEW rank | 4 |
| GatedCumsum forget_bias | 1.0 |
| 普通专家 intermediate | 384 |
| 常驻专家 intermediate | 1536（4×） |
| MoE | Top-4 + 常驻 |

### 8.2 逐模块核算

| 模块 | 公式 | 参数量 |
|------|------|--------|
| Embedding (tied) | 32768×768 | 25.17M |
| 共享 CTM 底座 | RoPETemporalEncoder(H=768,D=192) + LocalTemporalEvolver | 0.60M |
| 每层 SiFu 块： | | |
|  input_proj / output_proj | 768×192 + 192×768 | 0.29M |
|  edge_weights (D×D) | 192×192 | 0.04M |
|  RoPE (参数-free) | 0 | 0 |
|  CMEW (rank=4) | 2×192×4 | 0.002M |
|  GatedCumsum (2×D×D) | 2×192×192 | 0.07M |
|  gate_proj/confidence | 192×2×1 + 192 | ~0.001M |
|  RMSNorm ×2 | 2×768 | 0.002M |
|  MoE FFN | 33×0.885 + 3.54 | 32.74M |
|  LoopGate₁ + QM | | 0.14M |
| **每层小计** | | **33.29M** |
| **主干 10 层** | | **332.9M** |
| SemanticExtractor | | 1.18M |
| GuideLoopGate | | 0.20M |
| LoopGate₂ | | 0.20M |
| SubGates ×8 | | 1.48M |
| ExpertCoordinator | | 0.79M |
| Rollback 系统 | | 6.00M |
| Norm/杂项 | | ~3.00M |
| **总计** | | **~371.5M ≈ 0.37B** |

> 若需贴近 0.4B：hidden 提到 800（+6M）或 11 层（+33M）即可，保留配置不变。

### 8.3 激活参数（31% 稀疏）

```
每 token 每层激活:
  SiFu 信号路径:   0.41M（input_proj + edge + cumsum + 时间）
  MoE (4+1):       7.08M
  LoopGate/QM:     0.14M
  ─────────────────────────
  每层:            ~7.63M × 10 层 = 76.3M
  + Embedding 25.2M + 共享 CTM 0.6M + 头部 ~8M
  ─────────────────────────
  单次推理总激活:  ~110M / 371.5M = 30% ✅
```

---

## 九、显存预算与训练可行性

| 项 | 计算 | 占用 |
|----|------|------|
| 权重 bf16 | 371.5M × 2B | 743MB |
| 梯度 bf16 | 371.5M × 2B | 743MB |
| AdamW fp32 | 371.5M × 12B | 4.46GB |
| **8bit AdamW（推荐）** | 371.5M × 4B | **1.49GB** |
| 激活（bs=2, seq=2048） | SiFu O(1) 状态 + MoE | ~2-3GB |
| CUDA context | | ~1GB |
| **合计（8bit Adam）** | | **~6-8GB ✅ 富余 8GB** |

**SiFu + Gated Cumsum 的优势**：无 O(seq) KV 缓存（对比标准 Attention 省 50%+ 激活显存），16GB 可跑 seq=4096~8192。

训练配置：bf16 + 8bit AdamW + bs=4（累积×4 有效 16）+ seq=2048 → 4096 → 8192 渐进 + torch.compile。

---

## 十、训练策略

| Stage | 内容 | 数据 | 时长（4080S） |
|-------|------|------|--------------|
| S0 | dense FFN 预训练（SiFu+CTM 底座先稳定） | 通用中文 50B tokens | ~14 天 |
| S1 | MoE 分化（dense→常驻，33 路由随机初始化 + aux_loss） | 同上 | ~7 天 |
| S2 | 指令微调（开回滚 L1）+ 长文 8192 分段 | 指令 5M 条 | ~2 天 |
| S3 | DPO 对齐 | 偏好对 500K | ~1 天 |

**课程式回滚**（v6.1 D.5.2 保留）：Epoch 0-10% 关回滚 → 10-50% L1+5% 故障 → 50-80% L1+L2+10% → 80-100% 全开+15%。

**关键损失**（v6.1 §9.2 组合）：
```python
total = task_loss(1.0) + 0.01×expert_aux + 0.5×loop_efficiency
      + 0.3×qm_accuracy + 0.2×rollback_decision + 0.1×early_detection
```

---

## 十一、推理优化

| 优化 | 收益 |
|------|------|
| 专家 INT8 量化 | 显存 -50%（常驻保持 bf16） |
| **Gated Cumsum O(1) decode** | 长上下文显存恒定（v6.1 核心优势） |
| 分段缓存（Ring-style） | 训练 8192+ 长序列 |
| 专家缓存（连续 token 复用） | 速度 +30% |
| 稀疏前向（5/34 专家） | 计算 -85% |

---

## 十二、实施路线图

| Phase | 内容 | 产出 |
|-------|------|------|
| α (W1-2) | `model_crowl_nano_v61.py`（复用 InfiniteSiFuBlockV42/GatedCumsum/RoPETemporalEncoderV42/MOEFeedForwardV42L）+ 数据管线 | 可前向 |
| β (W3-5) | dense 预训练（SiFu+CTM 底座） | S0 权重 |
| γ (W6-8) | MoE 分化（33+1） | S1 权重 |
| δ (W9-10) | 指令微调 + 回滚 + 长文 | S2 权重 |
| ε (W11) | DPO + 量化 + 无限上下文部署 | CrowL-Nano v6.1-Base |

---

## 附录：可复用代码（legacy/WZB-MODLE/minimind-o-master/model/）

| 组件 | 来源文件 | 状态 |
|------|---------|------|
| `GatedCumsum` | model_v52_04b_textonly.py L80 | ✅ 直接复用 |
| `RoPEModule` | L57 | ✅ 直接复用 |
| `RoPETemporalEncoderV42` | L146 | ✅ 直接复用 |
| `LocalTemporalEvolverV42` | L186 | ✅ 直接复用 |
| `ContextModulatedEdgesV42L` | L357 | ✅ 直接复用 |
| `InfiniteSiFuBlockV42_TextOnly` | L379 | ✅ 改 MoE 为 33+1 |
| `MOEFeedForwardV42L` | L211 | ✅ 改专家数 |
| `SwiGLUExpert` | L200 | ✅ 直接复用 |

**前端联动**：at.html CrowL 面板可加 Nano 档（33+1 专家 / 无限上下文标注）。
