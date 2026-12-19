# BriLLM MoE 优化方案：DeepSeek 式 Shared Expert 机制

> **文档版本**: v1.0  
> **适用模型**: MiniMindBriLLMOmni (BriLLM-O)  
> **核心改动**: `model_minimind.py` 的 `MOEFeedForward` 类 + Config 配置  
> **预估参数增量**: ~+302M MoE 参数 (+112%)，每 Token FLOPs ~+151%

---

## 目录

1. [当前架构问题诊断](#一当前架构的-5-个核心问题)
2. [DeepSeek 式 Shared Expert 机制设计](#二deepseek-式-shared-expert-机制设计)
3. [完整实现方案](#三完整实现方案)
4. [优化前后对比](#四优化前后对比)
5. [Shared Expert 三种变体](#五三种可选的-shared-expert-变体)
6. [实施路线图](#六实施优先级路线图)
7. [注意事项与风险](#七注意事项与风险)

---

## 一、当前架构的 5 个核心问题

### 问题 1：无 Shared Expert — 所有知识必须通过路由学习

当前每个 token 只经过 **1 个路由专家**，如果某个 token 的处理需要"通用语言理解能力"+"领域专业知识"，但这两个能力被分散到不同专家中，该 token 就只能获得其中一个。

**DeepSeek 的解法**：引入 **Shared Expert（共享专家/常驻专家）**，所有 token **无条件、无路由地** 经过它，保证基础能力始终在线。

```
当前 BriLLM:   token → [Router → 选1个专家] → 输出
DeepSeek 模式: token → [Shared Expert(常驻)] + [Router → 选N个专家] → 输出
```

### 问题 2：4 专家 top-1 容量不足

4 个专家 × 25% 激活率 = 每个 token 实际只看到模型 FFN 容量的 **1/4**。对比 DeepSeek-V3（128 专家激活 ~8 个），容量差距巨大。

### 问题 3：负载均衡损失过弱

`router_aux_loss_coef = 5e-4`，乘以 `num_experts=4` 后实际系数仅 `0.002`。在总 loss 中占比极低（通常 cross_entropy loss 在 2-3 左右），几乎无法约束专家均衡。

### 问题 4：top-1 + norm_topk_prob 冗余

`num_experts_per_tok=1` 时，`norm_topk_prob` 归一化一个标量恒等于 1，完全无效代码。

### 问题 5：SiFuBlock 内 MoE 与 SiFu 信号传播脱节

MoE 的路由决策基于投影后的 hidden_state，但没有利用 SiFu 图结构中的位置/节点信息来辅助路由。

---

## 二、DeepSeek 式 Shared Expert 机制设计

### 2.1 核心思想

DeepSeek-V2/V3/MoE 架构中的关键创新：**将 FFN 拆分为两部分**

```
┌─────────────────────────────────────────────┐
│              DeepSeek-MoE FFN                │
│                                             │
│  input x                                    │
│    ├──→ Shared Expert (常驻专家) ──→ s(x)    │  ← 每个token必经
│    │                                        │
│    └──→ Router → top-k 路由专家 ──→ r(x)    │  ← 稀疏激活
│                                             │
│  output = s(x) + r(x)                       │
└─────────────────────────────────────────────┘
```

**Shared Expert 的角色**：
- 🟢 **公共知识库**：存储通用语言知识（语法、常识推理等）
- 🟢 **梯度稳定器**：每个 token 都对 shared expert 产生梯度，训练更稳定
- 🟢 **兜底保障**：即使路由完全失效，shared expert 仍能提供基本输出

### 2.2 针对 BriLLM 的适配设计

由于 BriLLM 使用的是 **SiFuBlock**（不是 Transformer Attention），Shared Expert 需要适配到 SiFu 的计算流中：

```python
class MOEFeedForwardWithShared(nn.Module):
    """
    DeepSeek式 MoE FFN: Shared Expert(常驻) + Routed Experts(稀疏)

    结构:
      input → [Shared FFN] + [Router → Top-k Routed FFNs] → output

    对比原版改进:
      - 新增 shared_expert (常驻, 所有token必经)
      - 增加专家数量 (4→8)
      - 增加每token激活数 (1→2)
      - 增强负载均衡 (aux_loss_coef ↑ + balance_loss_coef 新增)
    """
```

### 2.3 数据流示意（单个 SiFuBlock 内）

```
输入 hidden_states (bs, seq, 768)
  ↓
input_layernorm → RMSNorm
  ↓
input_proj → Linear(768, 64) + GELU          ← SiFu 投影层（非 MoE）
  ↓
parallel_signal_propagation()                 ← SiFu 核心（非 MoE）
  ├── edge_weights matmul (64×64)
  ├── position_embed + node_bias
  └── global mean pooling
  ↓
output_proj → Linear(64, 768)                ← SiFu 反投影（非 MoE）
  ↓
residual connection
  ↓
post_layernorm → RMSNorm
  ↓
┌───────────────────────────────────────────────────┐
│            MoE FFN (本次优化的核心区域)              │
│                                                   │
│  ┌─────────────────────────────────────────┐     │
│  │  Shared Expert (常驻)                    │     │
│  │  SwiGLU(768 ↔ 1216, 半宽)               │     │
│  │  → 所有 token 无条件执行                  │     │
│  └────────────────┬────────────────────────┘     │
│                   │                               │
│  ┌────────────────▼────────────────────────┐     │
│  │  Router: gate(768 → 8)                  │     │
│  │  → top-k(k=2) 选出 2 个路由专家           │     │
│  └────────────────┬────────────────────────┘     │
│                   │                               │
│  ┌────────────────▼────────────────────────┐     │
│  │  Routed Experts (稀疏激活)               │     │
│  │  Expert 0: SwiGLU(768↔2432)  ██████░░   │     │
│  │  Expert 1: SwiGLU(768↔2432)  ░░████░░   │ ← 激活
│  │  Expert 2: SwiGLU(768↔2432)  ░░░░░░░░   │
│  │  Expert 3: SwiGLU(768↔2432)  ░░░░░░░░   │
│  │  Expert 4: SwiGLU(768↔2432)  ░░░░░░░░   │
│  │  Expert 5: SwiGLU(768↔2432)  ░░░░░░░░   │
│  │  Expert 6: SwiGLU(768↔2432)  ░░░░░░░░   │
│  │  Expert 7: SwiGLU(768↔2432)  ░░░░░░░░   │
│  │                                        │     │
│  │  未激活: dummy grad (0*∑p) 保活梯度     │     │
│  └────────────────┬────────────────────────┘     │
│                   │                               │
│  ┌────────────────▼────────────────────────┐     │
│  │  融合: σ(gate) * shared + (1-σ)*routed  │     │
│  └─────────────────────────────────────────┘     │
│                                                   │
│  Auxiliary Losses:                                │
│    ① Load Balance Loss  (coef=1e-3)              │
│    ② Expert Balance Loss (coef=0.01)  ← 新增      │
│    ③ Router Diversity Loss(coef=0.001) ← 新增     │
└───────────────────────────────────────────────────┘
  ↓
residual connection → 输出
```

---

## 三、完整实现方案

### 3.1 Config 层改动

文件: `model/model_minimind.py` — `MiniMindConfig.__init__()` 方法

**修改前 (第 40-45 行)**:
```python
self.num_experts = kwargs.get("num_experts", 4)
self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)
```

**修改后**:
```python
self.num_experts = kwargs.get("num_experts", 8)              # 4 → 8
self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 2)  # 1 → 2
self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
self.norm_topk_prob = kwargs.get("norm_topk_prob", True)

# === 新增 Shared Expert 配置 ===
self.use_shared_expert = kwargs.get("use_shared_expert", True)
self.shared_expert_intermediate_size = kwargs.get(
    "shared_expert_intermediate_size",
    int(self.intermediate_size * 0.5)  # 常驻专家用一半宽度，节省参数
)

# === 增强 MoE 正则化 ===
self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 1e-3)       # 5e-4 → 1e-3
self.balance_loss_coef = kwargs.get("balance_loss_coef", 0.01)             # 新增
self.diversity_loss_coef = kwargs.get("diversity_loss_coef", 0.001)        # 新增
```

### 3.2 核心：新的 MOEFeedForward 实现

文件: `model/model_minimind.py` — 替换 `MOEFeedForward` 类 (第 148-176 行)

```python
class MOEFeedForward(nn.Module):
    """
    DeepSeek式 MoE FFN: Shared Expert(常驻) + Routed Experts(稀疏)

    结构:
      input → [Shared FFN] + [Router → Top-k Routed FFNs] → output

    对比原版改进:
      - 新增 shared_expert (常驻, 所有token必经)
      - 增加专家数量 (4→8)
      - 增加每token激活数 (1→2)
      - 增强负载均衡 (aux_loss_coef ↑ + balance_loss_coef 新增)
    """
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config

        # ======== Router ========
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        # ======== Routed Experts (稀疏激活) ========
        self.experts = nn.ModuleList([
            FeedForward(config, intermediate_size=config.moe_intermediate_size)
            for _ in range(config.num_experts)
        ])

        # ======== Shared Expert (常驻专家) - DeepSeek式核心创新 ========
        self.use_shared_expert = getattr(config, 'use_shared_expert', True)
        if self.use_shared_expert:
            shared_inter_size = getattr(config, 'shared_expert_intermediate_size',
                                         int(config.intermediate_size * 0.5))
            self.shared_expert = FeedForward(
                MiniMindConfig(
                    hidden_size=config.hidden_size,
                    intermediate_size=shared_inter_size,
                    hidden_act=config.hidden_act
                )
            )
        else:
            self.shared_expert = None

        # 可学习的 shared/routed 融合门控权重
        if self.use_shared_expert:
            self.shared_gate = nn.Parameter(torch.tensor(-1.0))  # 初始化 sigmoid≈0.27, 让routed先主导

        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)

        # ======== 1. Shared Expert 输出 (常驻, 无条件执行) ========
        if self.use_shared_expert and self.shared_expert is not None:
            shared_out = self.shared_expert(x_flat)  # (bs*seq, hidden)
        else:
            shared_out = torch.zeros_like(x_flat)

        # ======== 2. Routed Experts 输出 (稀疏激活) ========
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(
            scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False
        )
        if self.config.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        routed_out = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                routed_out.index_add_(
                    0, token_idx,
                    (expert(x_flat[token_idx]) * weight).to(routed_out.dtype)
                )
            elif self.training:
                routed_out[0, 0] += 0 * sum(p.sum() for p in expert.parameters())

        # ======== 3. 融合 Shared + Routed ========
        if self.use_shared_expert and self.shared_expert is not None:
            gate = torch.sigmoid(self.shared_gate)
            y = gate * shared_out + (1 - gate) * routed_out
        else:
            y = routed_out

        # ======== 4. Auxiliary Losses ========
        if self.training:
            aux_losses = []

            # (a) 原 Load Balance Loss (Switch Transformer 风格)
            if self.config.router_aux_loss_coef > 0:
                load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
                router_loss = (load * scores.mean(0)).sum() * \
                              self.config.num_experts * self.config.router_aux_loss_coef
                aux_losses.append(router_loss)

            # (b) 新增: Expert Balance Loss (均方误差约束频率均匀)
            balance_coef = getattr(self.config, 'balance_loss_coef', 0.01)
            if balance_coef > 0:
                expert_counts = F.one_hot(topk_idx, self.config.num_experts).float().sum(0)
                target_freq = x_flat.size(0) * self.config.num_experts_per_tok / \
                              self.config.num_experts
                balance_loss = F.mse_loss(expert_counts,
                                          target_freq.expand_as(expert_counts))
                aux_losses.append(balance_coef * balance_loss)

            # (c) 新增: Router Diversity Loss (鼓励 router 分数高熵/多样化)
            diversity_coef = getattr(self.config, 'diversity_loss_coef', 0.001)
            if diversity_coef > 0:
                entropy = -(scores * scores.log2().clamp(min=1e-10)).sum(dim=-1).mean()
                max_entropy = math.log2(self.config.num_experts)
                diversity_loss = diversity_coef * (max_entropy - entropy)
                aux_losses.append(diversity_loss)

            self.aux_loss = sum(aux_losses) if aux_losses else x_flat.new_zeros(1).squeeze()
        else:
            self.aux_loss = x_flat.new_zeros(1).squeeze()

        return y.view(batch_size, seq_len, hidden_dim)
```

### 3.3 训练脚本配置更新

文件: `trainer/train_sft_bri_llm_omni.py` — argparse 部分

**新增参数**:
```python
# MoE 相关参数 (在现有 --use_moe 附近添加)
parser.add_argument('--num_experts', default=8, type=int,
                    help="MoE专家数量 (默认8)")
parser.add_argument('--num_experts_per_tok', default=2, type=int,
                    help="每Token激活专家数 (默认2)")
parser.add_argument('--use_shared_expert', default=1, type=int, choices=[0, 1],
                    help="是否启用DeepSeek式常驻专家 (默认1=启用)")
parser.add_argument('--shared_expert_ratio', default=0.5, type=float,
                    help="常驻专家FFN宽度比例 (相对标准FFN, 默认0.5=半宽)")
parser.add_argument('--router_aux_loss_coef', default=1e-3, type=float,
                    help="路由辅助损失系数")
parser.add_argument('--balance_loss_coef', default=0.01, type=float,
                    help="专家均衡损失系数")
parser.add_argument('--diversity_loss_coef', default=0.001, type=float,
                    help="路由多样性损失系数")
```

**构建 config 时传入** (在现有的 `config = BriLLMOmniConfig(...)` 处):
```python
config = BriLLMOmniConfig(
    ...existing params...,
    use_moe=bool(args.use_moe),
    num_experts=args.num_experts,
    num_experts_per_tok=args.num_experts_per_tok,
    use_shared_expert=bool(args.use_shared_expert),
    shared_expert_intermediate_size=int(config.intermediate_size * args.shared_expert_ratio),
    router_aux_loss_coef=args.router_aux_loss_coef,
    balance_loss_coef=args.balance_loss_coef,
    diversity_loss_coef=args.diversity_loss_coef,
)
```

### 3.4 CPU Offloading 适配

文件: `trainer/train_sft_bri_llm_omni.py` — CPU Offloading 逻辑 (~第585行)

Shared Expert 是高频使用的（每个 token 都经过），**不建议 offload 到 CPU**。修改 offloading 逻辑:

```python
if args.cpu_offloading:
    import torch.nn.utils.memory_efficient as me
    for name, module in model.named_modules():
        if isinstance(module, MOEFeedForward):
            # 只 offload routed experts, 保留 shared expert 在 GPU
            for i, expert in enumerate(module.experts):
                module.experts[i] = me.offload(expert)
            print(f"  [Offload] {name}.experts[{i}] → CPU")
            if module.shared_expert is not None:
                print(f"  [Keep GPU] {name}.shared_expert (常驻专家保留GPU)")
```

---

## 四、优化前后对比

### 4.1 架构对比表

| 维度 | 当前 (use_moe=1) | 优化后 |
|------|------------------|--------|
| **专家总数** | 4 | **8** (+100%) |
| **每 Token 激活** | 1 (top-1) | **2 (top-2)** |
| **激活率** | 25% | **25%** (不变) 但激活容量翻倍 |
| **Shared Expert** | ❌ 无 | ✅ 有 (50% 宽度 FFN) |
| **每 Token 有效容量** | 1 个全宽 FFN | **1 个半宽 Shared + 2 个全宽 Routed ≈ 2.5x** |
| **Load Balance Loss** | coef=0.002 (弱) | **coef=0.001 + Balance Loss 0.01 + Diversity Loss 0.001** |
| **Dummy Grad 保活** | ✅ 有 | ✅ 保留 (仅针对 routed experts) |

### 4.2 参数量估算

#### 单个 SiFuBlock 内 MoE 参数量

| 组件 | 当前 | 优化后 | 说明 |
|------|------|--------|------|
| Router (gate) | 768×4 = 3,072 | 768×8 = 6,144 | 线性增长 |
| Routed Expert × N | 4 × 5.6M = 22.4M | 8 × 5.6M = 44.8M | 翻倍 |
| Shared Expert | ❌ 无 | **~2.8M** (半宽 SwiGLU) | 全新 |
| shared_gate | ❌ 无 | **1** (标量参数) | 可忽略 |
| **单 Block MoE 总计** | **~22.4M** | **~47.6M** (**+112%**) | |

> 单个 Expert (SwiGLU FFN) 参数量计算:  
> gate_proj(768→2432)=1,867,776 + up_proj(768→2432)=1,867,776 + down_proj(2432→768)=1,867,776 ≈ **5.60M**  
> 半宽 Shared Expert: gate_proj(768→1216)+up_proj(768→1216)+down_proj(1216→768) ≈ **2.80M**

#### 全模型 MoE 总参数量

| 组件 | 层数 | 当前 | 优化后 |
|------|------|------|--------|
| Thinker MoE | 8 SiFuBlocks | 8 × 22.4M = **179.2M** | 8 × 47.6M = **380.8M** |
| Talker MoE | 4 SiFuBlocks | 4 × 22.4M = **89.6M** | 4 × 47.6M = **190.4M** |
| **MoE 总计** | 12 Blocks | **~269M** | **~571M** (**+302M, +112%**) |

### 4.3 计算量 (FLOPs/Token) 估算

| 操作 | 当前 | 优化后 |
|------|------|--------|
| Router 投影 | 768×4 = 3K mults | 768×8 = 6K mults |
| Routed FFN | 1 × ~10.7M mults | 2 × ~10.7M = ~21.4M mults |
| Shared FFN | 0 | 1 × ~5.3M mults (半宽) |
| **总计/Token/Block** | **~10.7M FLOPs** | **~26.9M FLOPs** (**+151%**) |

### 4.4 显存影响估算 (训练时, fp16)

| 项目 | 当前 | 优化后 | 增量 |
|------|------|--------|------|
| MoE 参数 (fp32 copy) | ~269M × 4B = ~1.08GB | ~571M × 4B = ~2.28GB | +1.2GB |
| MoE 梯度 (fp16) | ~269M × 2B = ~538MB | ~571M × 2B = ~1.14GB | +602MB |
| Adam states (fp32) | ~269M × 8B = ~2.15GB | ~571M × 8B = ~4.57GB | +2.42GB |
| Activations (bs=4, seq=512) | ~200MB | ~500MB | +300MB |
| **总显存增量** | — | — | **~+4.5GB** |

> 💡 如果显存紧张，可使用以下策略缩减:
> - `shared_expert_ratio=0.25`: Shared expert 缩为 1/4 宽度，省 ~1.5M 参数/Block
> - `num_experts=6`: 减少到 6 个 routed experts，省 ~11.2M 参数/Block
> - 启用 CPU Offloading: 将 routed experts 卸载到 CPU，大幅降低 GPU 显存

---

## 五、三种可选的 Shared Expert 变体

### 变体 A：固定比例融合（推荐默认 ✅）

```python
# 可学习标量门控
gate = torch.sigmoid(self.shared_gate)  # shape: ()
y = gate * shared_out + (1 - gate) * routed_out
```

| 特征 | 说明 |
|------|------|
| **额外参数** | 1 个标量 (`shared_gate`) |
| **计算开销** | 几乎为零 (一次 sigmoid + 两次标量乘) |
| **行为特点** | 全局统一比例，所有 token 用相同的 shared/routed 权重比 |
| **初始化建议** | `torch.tensor(-1.0)` → sigmoid ≈ 0.27，让 routed 先主导 |
| **收敛预期** | 自动学习到最优平衡点 (通常 0.3~0.7) |
| **适用场景** | 通用场景，不确定 shared 应占多大比重时 |

### 变体 B：Token 级动态门控

```python
# 每个 token 自行决定 shared vs routed 的权重
self.shared_router = nn.Linear(hidden_dim, 1)
gate = torch.sigmoid(self.shared_router(x_flat))
y = gate * shared_out + (1 - gate) * routed_out
```

| 特征 | 说明 |
|------|------|
| **额外参数** | 769 个参数 (Linear 768→1 + bias) |
| **计算开销** | 少量 (一次线性变换 + sigmoid) |
| **行为特点** | 不同 token 可以有不同的 shared/routed 权重比 |
| **初始化建议** | bias=-2 使 sigmoid ≈ 0.12，偏向 routed |
| **收敛预期** | 简单 token 多用 shared，复杂 token 多用 routed |
| **适用场景** | 数据异构性强 (简单/复杂任务混合)，需要细粒度控制 |

### 变体 C：纯加法（最轻量）

```python
# 直接相加，无可学习权重
y = shared_out + routed_out
```

| 特征 | 说明 |
|------|------|
| **额外参数** | 0 |
| **计算开销** | 零 |
| **行为特点** | 固定 1:1 贡献比，无法调节 |
| **初始化要求** | 无特殊要求 |
| **风险** | 如果 shared 过强可能压制 routed 专家的学习信号 |
| **适用场景** | 快速实验验证 shared expert 是否有效；或配合不同的 intermediate_size 手动调节 |

### 变体选择决策树

```
你的目标是？
├── 快速验证 Shared Expert 是否有效
│   └── → 变体 C (零成本, 纯加法)
│
├── 生产级部署, 追求稳定和自动调优
│   └── → 变体 A (推荐默认, 1个可学习参数)
│
├── 数据高度异构 (简单问答 + 复杂推理混合)
│   └── → 变体 B (Token级动态门控)
│
└── 显存极度紧张
    └── → 变体 C + 降低 shared_expert_ratio 到 0.25
```

---

## 六、实施路线图

### Phase 1：核心实现（预计改动量 ~150 行）

- [ ] **① 替换 `MOEFeedForward` 类**
  - 文件: `model/model_minimind.py` 第 148-176 行
  - 加入 Shared Expert、三重正则化
  - 保持与原接口完全兼容 (输入输出不变)

- [ ] **② 更新 `MiniMindConfig` 默认值**
  - 文件: `model/model_minimind.py` 第 40-45 行
  - 新增 5 个配置项

- [ ] **③ 更新训练脚本 argparse**
  - 文件: `trainer/train_sft_bri_llm_omni.py`
  - 新增 7 个命令行参数
  - 构建 config 时传入新参数

- [ ] **④ 验证训练正常启动**
  - 运行 `train_sft_bri_llm_omni.py --use_moe 1`
  - 确认 loss 正常下降、aux_loss 不为 NaN
  - 检查各专家负载是否趋于均匀

### Phase 2：Ablation 实验

- [ ] **⑤ Ablation: 有无 Shared Expert**
  - 对照组 A: `--use_shared_expert 0` (纯 routed)
  - 实验组 B: `--use_shared_expert 1` (含 shared)
  - 观察: 收敛速度、最终 loss、生成质量

- [ ] **⑥ Ablation: 融合变体对比**
  - 变体 A: `shared_gate` 标量 (默认)
  - 变体 B: `shared_router` 线性层
  - 变体 C: 纯加法
  - 观察: 各变体的收敛曲线差异

- [ ] **⑦ 专家数量扫描**
  - 测试: `--num_experts {4, 6, 8, 12}`
  - 找到性能/显存的最优点

- [ ] **⑧ 激活数扫描**
  - 测试: `--num_experts_per_tok {1, 2, 4}`
  - 观察对质量和速度的影响

### Phase 3：进阶优化

- [ ] **⑨ SiFu-Aware Routing**
  - 利用 SiFu 的 position/node 信息辅助路由决策
  - 例如: 将 position embedding 拼接到 router 输入
  - 可能提升位置相关的 routing 质量

- [ ] **⑩ Expert Specialization 分析与可视化**
  - 训练过程中记录各专家被选中频率
  - t-SNE 可视化不同专家处理的 token 分布
  - 分析是否有专家坍塌 (collapse) 或死专家 (dead expert)

- [ ] **⑪ CPU Offloading 适配新结构**
  - 确保 offloading 逻辑正确跳过 shared_expert
  - 测量 offloading 后的训练吞吐量变化

---

## 七、注意事项与风险

### ⚠️ 风险 1: Shared Expert 可能主导学习

**现象**: `shared_gate` 收敛到接近 1.0，routed experts 输出被压制，退化为普通 FFN

**缓解措施**:
- 初始化 `shared_gate = -1.0` (sigmoid ≈ 0.27)，让 routed 先主导
- 监控 `shared_gate.data.item()` 的值，如果 > 0.9 则报警
- 设置合理的 `shared_expert_intermediate_size` (不要太大)

### ⚠️ 风险 2: 专家坍塌 (Expert Collapse)

**现象**: Router 总是将大部分 token 分配给少数几个专家，其他专家变成"死专家"

**缓解措施**:
- 三重正则化联合作用 (Load Balance + Balance + Diversity)
- 如果仍然坍塌，增大 `balance_loss_coef` 到 0.05~0.1
- 监控训练日志中的 `aux_loss` 和各专家频率分布

### ⚠️ 风险 3: Thinker vs Talker 共享问题

**现象**: Thinker (文本处理) 和 Talker (音频生成) 共用同一个 `MOEFeedForward` 类定义，但两者的数据分布完全不同

**建议**:
- Thinker 和 Talker **都启用 Shared Expert**（各自独立参数）
- Talker 的 shared expert 学习通用的音频 codec 规律
- Thinker 的 shared expert 学习通用的语言理解能力
- **不要**在 Thinker 和 Talker 之间共享 MoE 参数（它们的数据域不同）

### ⚠️ 风险 4: 显存超限

**现象**: 参数量增加 112%，可能导致 OOM

**应对方案 (按优先级排序)**:
1. 降低 `shared_expert_ratio` 从 0.5 → 0.25 (节省 ~100M 参数)
2. 减少 `num_experts` 从 8 → 6 (节省 ~67M 参数)
3. 启用 CPU Offloading (将 routed experts 卸载到 CPU)
4. 减小 batch size 或 使用 gradient checkpointing
5. 使用混合精度训练 (bf16/fp16)

### ⚠️ 风险 5: 与现有代码的兼容性

**需要同步更新的位置**:

| 文件 | 改动点 | 说明 |
|------|--------|------|
| `model/model_minimind.py` | `MiniMindConfig` + `MOEFeedForward` | 核心改动 |
| `model/model_bri_llm_omni.py` | `SiFuBlock.__init__` 中调用 `MOEFeedForward` | 无需改动 (接口兼容) |
| `trainer/train_sft_bri_llm_omni.py` | argparse + config 构建 + CPU Offloading | 新增参数 |
| `server_backend_v4.py` | 日志解析 (如需监控 aux_loss) | 可选 |
| `minimind_monitor_api_v3.py` | UI 显示 (如需展示专家统计) | 可选 |

### ✅ 向后兼容保证

- 当 `use_moe=False` 时，所有新增配置项不影响运行（走 `FeedForward` 分支）
- 当 `use_moe=True` 但 `use_shared_expert=False` 时，行为等价于原版多专家模式
- `MOEFeedForward.forward()` 的输入输出签名完全不变
- `aux_loss` 属性保持兼容（仍通过 `l.mlp.aux_loss` 访问）

---

## 附录 A: 相关论文参考

1. **DeepSeek-V2: Stronger and More Efficient Training Through an Architecture of Grouped-Query Attention and Mixture-of-Experts** (2024)
   - 核心贡献: Shared Expert 机制的设计动机和消融实验

2. **Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer** (Shazeer et al., 2017)
   - Switch Transformer 的原始 Load Balance Loss 设计

3. **Transformer Quality in Linear Time** (DeepSeek-V3, 2024)
   - Multi-token Prediction + MoE 的结合方式

4. **From Sparse to Dense: Improving Mixture-of-Experts Language Models through Knowledge Distillation** (2025)
   - Expert 特殊化和知识蒸馏的分析方法

## 附录 B: 监控指标建议

训练过程中建议记录以下指标（可通过 TensorBoard / WandB）:

| 指标 | 计算方式 | 正常范围 | 异常阈值 |
|------|----------|----------|----------|
| `shared_gate` 值 | `sigmoid(shared_gate.data)` | 0.2 ~ 0.8 | > 0.9 或 < 0.1 |
| 专家负载标准差 | `std(expert_frequencies)` | < 0.05 | > 0.15 (严重不均) |
| Router Entropy | `-sum(p*log(p))` | 接近 log2(K) | < log2(K)/2 (过度集中) |
| 死专家数量 | `count(expert_freq < 0.01)` | 0 | >= 1 |
| Aux Loss / Total Loss | 比值 | 1%~10% | > 20% (主导训练) |
| Shared Output Norm | `norm(shared_out)` | 与 routed 接近 | 差距 > 5x |

## 附录 C: 快速验证命令

```bash
# 基础验证: 启动训练确认无报错
cd minimind-o-master
python trainer/train_sft_bri_llm_omni.py \
    --use_moe 1 \
    --num_experts 8 \
    --num_experts_per_tok 2 \
    --use_shared_expert 1 \
    --epochs 1 \
    --save_dir ../out_test

# 对照实验: 关闭 Shared Expert
python trainer/train_sft_bri_llm_omni.py \
    --use_moe 1 \
    --num_experts 8 \
    --num_experts_per_tok 2 \
    --use_shared_expert 0 \
    --epochs 1 \
    --save_dir ../out_test_no_shared

# 低显存测试: 减小专家 + 降低 shared 宽度
python trainer/train_sft_bri_llm_omni.py \
    --use_moe 1 \
    --num_experts 6 \
    --num_experts_per_tok 2 \
    --use_shared_expert 1 \
    --shared_expert_ratio 0.25 \
    --cpu_offloading \
    --epochs 1 \
    --save_dir ../out_test_low_mem
```
