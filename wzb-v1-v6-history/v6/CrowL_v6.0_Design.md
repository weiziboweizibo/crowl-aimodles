# CrowL v6.0 — 多模态认知融合架构设计书

> **项目代号**: CrowL (Cognitive Routing & Orchestrated World-Understanding Language model)
>
> **版本**: v6.0-Multimodal | **日期**: 2026-06-15 | **状态**: 设计完成
>
> **参数量**: 24B (24,000M) | **基础架构**: BriLLM + CTM + PIINs 融合
>
> **继承自**: v5.x 系列（v5.0 → v5.1 → v5.2 Data-Driven Adaptive Loop）

---

## 目录

- [1. 概述与设计哲学](#1-概述与设计哲学)
- [2. 整体架构总览](#2-整体架构总览)
- [3. 第一阶段：理解问题 (Comprehension Phase)](#3-第一阶段理解问题-comprehension-phase)
- [4. 第二阶段：思考问题 (Cognition Phase)](#4-第二阶段思考问题-cognition-phase)
- [5. 第三阶段：生成回复 (Generation Phase)](#5-第三阶段生成回复-generation-phase)
- [6. 第四阶段：输出回复 (Output Phase)](#6-第四阶段输出回复-output-phase)
- [7. 参数量分配方案](#7-参数量分配方案)
- [8. 与 v5.x 系列的对比](#8-与-v5x-系列的对比)
- [9. 训练策略](#9-训练策略)
- [10. 推理优化](#10-推理优化)
- [11. 实施路线图](#11-实施路线图)

---

## 1. 概述与设计哲学

### 1.1 核心理念

```
╔═══════════════════════════════════════════════════════════════════════╗
║                    CrowL v6.0 — 设计哲学                               ║
╠═══════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║   🧠 "像人一样感知、理解、思考、表达"                                   ║
║                                                                        ║
║   ┌─────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐        ║
║   │ 👁 📝 🔊 │ → │ 理解问题  │ → │ 思考问题  │ → │ 表达回复  │        ║
║   │ 多模态输入│    │ Phase 1  │    │ Phase 2  │    │ Phase 3+4│        ║
║   └─────────┘    └──────────┘    └──────────┘    └──────────┘        ║
║                                                                        ║
║   三阶段循环门控 + 四阶段流水线 = 类人类认知过程                         ║
╚═══════════════════════════════════════════════════════════════════════╝
```

### 1.2 从 v5.x 到 v6.0 的演进

| 维度 | v5.x (v5.0~v5.2) | v6.0 (CrowL) | 变化 |
|------|-------------------|-------------|------|
| **输入模态** | 仅文本 | 图像 + 文本 + 音频 | **3倍扩展** |
| **输出模态** | 仅文本 | 音频 + 文本 | **2倍扩展** |
| **处理范式** | 单流水线 + 分段循环 | **四阶段流水线 + 三重循环门控** | 架构革新 |
| **门控层级** | 单层 ADC 控制器 | **主门控 → 子门控 → 循环门控** | 三级门控体系 |
| **专家系统** | MoE 静态路由 | **动态专家网络 + 循环引导** | 自适应深度 |
| **上下文** | 无限上下文（继承） | **跨模态无限上下文** | 继承+增强 |
| **参数量** | ~18B | **24B** | +33% |

### 1.3 设计原则

```python
design_principles = {
    'P1_模态原生': '不是"文本模型+插件"，而是从底层统一的多模态架构',
    'P2_门控驱动': '所有数据流动由门控网络智能调度，非固定路径',
    'P3_循环深化': '三个阶段的循环门控各自独立控制"想够了没"',
    'P4_语义中心': '内部表示始终是统一的语义空间，不区分模态',
    'P5_稀疏高效': '24B参数但每次激活 < 3B，MoE + 门控稀疏化',
    'P6_无限上下文': '继承 v5.x 的 Ring Attention / 分段缓存机制',
}
```

---

## 2. 整体架构总览

### 2.1 架构全景图

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║                     🏗️ CrowL v6.0 — 全架构拓扑图                             ║
║                                                                              ║
║  输入层          阶段一(理解)         阶段二(思考)     阶段三(生成)  阶段四(输出) ║
║ ────────       ──────────           ──────────      ──────────    ──────────  ║
║                                                                              ║
║  🖼️ Image ─┐                                                        ──→ 📝 Text
║             ├→ ┌──────────┐                                          Output
║  📝 Text ───┤→ │ MainGate │──→ ModNets ──┐                            ──→ 🔊 Audio
║             │  │ (主门控) │              │                           Output
║  🔊 Audio ─┘  └──────────┘              ▼                              ║
║                                       ┌──────────────┐                   ║
║         Relative Position Encoding    │ SubGates     │                   ║
║         (相对位置编码，跨模态统一)      │ (子门控×N)   │                   ║
║                                       └──────┬───────┘                   ║
║                                              │                           ║
║                                              ▼                           ║
║                                      ┌────────────────┐                  ║
║                                      │ AssociationNet │ ← 综合关联网络    ║
║                                      │ (综合关联网络)  │   保持全局上下文  ║
║              GateWeights ◄───────────┤  加权融合      │                  ║
║              (门控权重)               └───────┬────────┘                  ║
║                      │                       │                          ║
║                      ▼                       ▼                          ║
║              ┌───────────────┐      ┌──────────────┐                   ║
║              │ IntegrationNet │      │ SemanticExt  │                   ║
║              │ (整合网络)     │      │ (语义提取)    │                   ║
║              └───────┬────────┘      └──────┬───────┘                   ║
║                      │                      │ ⬇                        ║
║                      │              ┌───────────────┐                   ║
║                      │              │ LoopGate₁     │ ← 循环门控1        ║
║                      │              │ (语义提取循环)  │   "理解够了吗？"   ║
║                      │              └───────┬───────┘                   ║
║                      │                      │ ✅ 够了                   ║
║                      └──────────────────────┼──────────────┐            ║
║                                               │              │            ║
║                                               ▼              ▼            ║
║                                      ┌──────────────┐ ┌────────────┐     ║
║                                      │GuideLoopGate │ │ExpertSystem│     ║
║                                      │(循环引导门控) │ │ (专家网络系)│     ║
║                                      └──────┬───────┘ └──────┬─────┘     ║
║                                             │↻ 循环 ↺│← 返回           ║
║                                             │        │                 ║
║                                             ▼ ✅够了  │                 ║
║                                     ┌──────────────┐ │                 ║
║                                     │ MultiGenNet  │ │                 ║
║                                     │(多重生成网络) │ │                 ║
║                                     │ 同时多token   │ │                 ║
║                                     └──────┬───────┘ │                 ║
║                                            │        │                 ║
║                                            ▼        │                 ║
║                                    ┌──────────────┐ │                 ║
║                                    │ LoopGate₂     │ │                 ║
║                                    │(生成循环门控)  │ │ "生成完整了吗？" ║
║                                    └──────┬───────┘ │                 ║
║                                           │ ✅完整  │                 ║
║                                           ▼        │                 ║
║                                    ┌──────────────┐ │                 ║
║                                    │ MainGate₂     │ │                 ║
║                                    │(输出主门控)    │ │                 ║
║                                    └──────┬───────┘ │                 ║
║                                           │        │                 ║
║                                           ▼        │                 ║
║                                    ┌──────────────┐ │                 ║
║                                    │ ModalityOut   │ │                 ║
║                                    │ Nets (模态输出)│ │                ║
║                                    └──────┬───────┘ │                 ║
║                                           │        │                 ║
║                                           ▼        │                 ║
║                                    ┌──────────────┐ │                 ║
║                                    │ SynthesisNet  │ │                 ║
║                                    │ (合成网络)     │ │                 ║
║                                    └──────┬───────┘ │                 ║
║                                           │        │                 ║
║                                           ▼        ┘                 ║
║                                        📝🔊 最终输出                   ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

### 2.2 数据流抽象

```
Phase 1: Input → [MainGate → ModNets → SubGates] → AssociationNet(+加权) → IntegrationNet
         → SemanticExtract → LoopGate₁(循环直到满意)

Phase 2: → GuideLoopGate → ExpertSystem ↔ (循环引导直到满意)

Phase 3: → MultiGenNet(并行多token) → LoopGate₂(循环直到语义完整)

Phase 4: → MainGate₂ → ModalityOutNets → SynthesisNet → Final Output
```

### 2.3 核心组件索引表

| 编号 | 组件名 | 英文名 | 类型 | 所在阶段 | 功能 |
|------|--------|--------|------|---------|------|
| G0 | 主门控 | MainGate | Gating | P1 入口 | 模态分流路由 |
| E0-E2 | 模态编码器 | ModEncoder ×3 | Encoder | P1 | 图/文/音原始编码 |
| N1-N3 | 模态处理网 | ModProcessNet ×3 | Processor | P1 | 各模态独立特征提取 |
| S1-Sn | 子门控 | SubGate ×N | Gating | P1 | 细粒度分类路由 |
| A0 | 综合关联网 | AssociationNet | Associator | P1 | 跨token全局上下文 |
| I0 | 整合网 | IntegrationNet | Integrator | P1-P2 | 多路信息融合 |
| SE0 | 语义提取网 | SemanticExtractor | Extractor | P1 | 高层语义压缩 |
| LG1 | 语义循环门控 | LoopGate_1 | LoopGate | P1 | 控制语义提取深度 |
| GLG0 | 循环引导门控 | GuideLoopGate | LoopGate | P2 | 控制思考深度 |
| EX0 | 专家系统 | ExpertSystem | Expert | P2 | 深度推理引擎 |
| MG0 | 多重生成网 | MultiGenNet | Generator | P3 | 并行多token生成 |
| LG2 | 生成循环门控 | LoopGate_2 | LoopGate | P3 | 控制生成完整性 |
| OG0 | 输出门控 | OutputGate | Gating | P4 | 输出模态路由 |
| O1-O2 | 输出模态网 | OutModNet ×2 | Decoder | P4 | 文/音频解码合成 |
| SY0 | 合成网 | SynthesisNet | Synthesizer | P4 | 最终多模态输出合成 |

---

## 3. 第一阶段：理解问题 (Comprehension Phase)

> **目标**: 将多模态输入转化为统一的、高层次的语义表示

### 3.1 相对位置编码 (Relative Position Encoding, RPE)

```
╔════════════════════════════════════════════════════════════════╗
║  跨模态统一位置编码                                              ║
╠════════════════════════════════════════════════════════════════╣
║                                                                ║
║  文本 token:  [t₀, t₁, t₂, ..., tₙ]  →  pos ∈ {0,1,2,...,n}  ║
║  图像 patch:  [p₀₀, p₀₁, ..., pₕᵥ]  →  pos ∈ {0,1,2,...,hw}  ║
║  音频 frame: [a₀, a₁, ..., aₘ]      →  pos ∈ {0,1,2,...,m}   ║
║                                                                ║
║  ┌─ 统一位置空间 ───────────────────────────────────────┐     ║
║  │  所有模态的 token 在同一时间轴上共享位置编码          │     ║
║  │  使用 RoPE 变体: 支持任意长度 + 跨模态对齐            │     ║
║  └──────────────────────────────────────────────────────┘     ║
║                                                                ║
║  继承 v5.x 的 Ring Attention / 分段缓存 → 无限上下文            ║
╚════════════════════════════════════════════════════════════════╝
```

**技术细节**:
- 采用 **Cross-modal RoPE (CM-RoPE)**: 扩展标准 RoPE 到多模态场景
- 每种模态有独立的频率基 `θ_m`，但在同一维度空间中旋转
- 支持 **Ring Attention** 缓存实现真正的无限上下文

### 3.2 主门控 (MainGate) — 模态分流

```python
class MainGate(nn.Module):
    """
    主门控：将多模态输入按类型分发到对应的处理网络

    输入: X_multi ∈ R^{(T_img + T_txt + T_aud) × d_model}
    输出: {
        'image':  X_img_gate  ∈ R^{T_img × d},   # 图像流
        'text':   X_txt_gate  ∈ R^{T_txt × d},   # 文本流
        'audio':  X_aud_gate  ∈ R^{T_aud × d},   # 音频流
        'shared': X_shared    ∈ R^{T_total × d}, # 共享表示（可选）
    }
    """

    def __init__(self, d_model, num_modalities=3):
        self.gate_proj = nn.Linear(d_model, num_modalities)  # 门控打分
        self.modality_projs = nn.ModuleDict({
            'image': nn.Linear(d_model, d_model),
            'text':  nn.Linear(d_model, d_model),
            'audio': nn.Linear(d_model, d_model),
        })
        # 共享交叉注意力（让各模态能互相感知）
        self.cross_attn = CrossModalAttention(d_model, num_heads=8)

    def forward(self, X):
        # Step 1: 计算每个 token 属于哪个模态的概率分布
        gate_scores = softmax(self.gate_proj(X), dim=-1)  # [T_total, 3]

        # Step 2: 分别投影到各模态通道
        outputs = {}
        for mod, proj in self.modality_projs.items():
            mask = get_modality_mask(X, mod)  # 根据输入标记获取mask
            gated = gate_scores[mask][:, mod_idx].unsqueeze(-1) * proj(X[mask])
            outputs[mod] = gated

        # Step 3: 交叉模态注意力（保持模态间关联）
        outputs['shared'] = self.cross_attn(
            cat([outputs['image'], outputs['text'], outputs['audio']])
        )

        return outputs
```

### 3.3 模态处理网络 (Modality Processing Networks)

每种模态有专属的预处理网络：

#### 3.3.1 图像处理网络 (ImageProcessor)

```
输入: 原始图像 (H×W×3) 或 视觉token序列
      ↓
ViT-style Patch Embedding (patch_size=14×14, dim=d_model)
      ↓
┌─────────────────────────────────┐
│  Visual Backbone (4 layers):    │
│  ┌───────────────────────────┐  │
│  │ LayerNorm → MHA → FFN     │  │  ← 标准Transformer Block
│  └───────────────────────────┘  │
│  (带空间位置编码 + 尺度缩放)     │
└─────────────────────────────────┘
      ↓
输出: X_img_feat ∈ R^{T_img × d_model}  (视觉特征)
```

**参数量**: ~800M (含视觉 tokenizer)

#### 3.3.2 文本处理网络 (TextProcessor)

```
输入: Token IDs (来自分词器)
      ↓
Token Embedding (vocab_size=128K, dim=d_model)
      ↓
┌─────────────────────────────────┐
│  Text Backbone (基于 v5.2):     │
│  ┌───────────────────────────┐  │
│  │ RMSNorm → GQA-Attention   │  │  ← 继承 v5.2 的优化
│  │ RMSNorm → SwiGLU-FFN      │  │
│  └───────────────────────────┘  │
│  (支持多语言子网络)              │
└─────────────────────────────────┘
      ↓
输出: X_text_feat ∈ R^{T_txt × d_model}  (文本特征)
```

#### 3.3.3 音频处理网络 (AudioProcessor)

```
输入: 原始波形 / Mel-spectrogram
      ↓
Audio Feature Extractor:
  - Conv1D stem (stride=4, kernel=7×3)
  - Conformer blocks (4层, 含卷积模块)
      ↓
┌─────────────────────────────────┐
│  Audio Backbone (4 layers):     │
│  ┌───────────────────────────┐  │
│  │ LayerNorm → MHA → ConvFFN │  │  ← Conformer风格
│  │ (含相对时序位置编码)        │  │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
      ↓
输出: X_audio_feat ∈ R^{T_aud × d_model}  (音频特征)
```

**参数量**: ~600M (含音频 encoder)

### 3.4 子门控系统 (Sub-Gate System) — 细粒度分类

子门控位于每个模态处理网络之后，负责将该模态的输入进一步细分：

```python
class SubGate(nn.Module):
    """
    子门控: 对单模态内的输入做细粒度分类路由

    示例 (文本子门控):
      - 中文子网络 (ChineseSubNet)
      - 英文子网络 (EnglishSubNet)
      - 代码子网络 (CodeSubNet)
      - 数学公式子网络 (MathSubNet)
      - 通用子网络 (GeneralSubNet)

    示例 (图像子门控):
      - 自然图像子网络
      - 图表/文档子网络
      - UI/界面子网络
      - 医学影像子网络
    """

    def __init__(self, d_model, num_subnets, top_k=2):
        self.router = nn.Linear(d_model, num_subnets)
        self.top_k = top_k  # 选择最相关的 K 个子网络
        self.subnets = nn.ModuleList([
            SubNetwork(d_model) for _ in range(num_subnets)
        ])
        # 子网络输出加权融合
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, x_modality):
        # 路由打分
        scores = self.router(x_modality)  # [T, num_subnets]
        topk_scores, topk_indices = torch.topk(scores, self.top_k, dim=-1)

        # 只激活选中的子网络（稀疏！）
        outputs = []
        for i in range(self.top_k):
            subnet_out = self.subnets[topk_indices[:, i]](x_modality)
            weighted = topk_scores[:, i:i+1] * subnet_out
            outputs.append(weighted)

        # 加权求和
        combined = sum(outputs)
        return self.output_proj(combined)
```

**关键设计**:
- **Top-K 稀疏激活**: 每个 token 只走 2 个子网络，其余完全跳过
- **可配置子网络数量**: 文本默认 8 个，图像 6 个，音频 4 个
- **语言自适应**: 自动检测输入语言并路由到对应子网络

### 3.5 综合关联网络 (Association Network)

> 这是 CrowL 最核心的创新之一 —— 在细分子网络处理之后，用一个全局网络维护**所有 token 之间的跨模态关联性**

```
╔════════════════════════════════════════════════════════════════╗
║              AssociationNet — 全局关联引擎                       ║
╠════════════════════════════════════════════════════════════════╣
║                                                                ║
║  输入:                                                          ║
║    ├── SubNet_outputs (各子网络的细化输出)                       ║
║    └── Original_input (原始输入，用于残差连接)                   ║
║                                                                ║
║  核心: Full-Span Cross-Attention                                ║
║  ┌────────────────────────────────────────────────────────┐   ║
║  │  Q = Linear(子网络输出)                                  │   ║
║  │  K,V = Linear(全部token的全局表示)                       │   ║
║  │                                                         │   ║
║  │  attention(Q, K, V) = softmax(QK^T/√d) · V             │   ║
║  │                                                         │   ║
║  │  ★ 关键: K/V 来自 ALL tokens (跨模态+跨子网)            │   ║
║  │  → 每个token都能"看到"所有其他token的原始和细化信息      │   ║
║  └────────────────────────────────────────────────────────┘   ║
║                                                                ║
║  输出: X_associated ∈ R^{T_total × d_model}                    ║
║  (每个token都携带了全局上下文的关联表示)                         ║
╚════════════════════════════════════════════════════════════════╝
```

**为什么需要 AssociationNet?**

```
问题场景：
  用户输入: [图片:一张猫的照片] + [文字:"这只猫是什么品种？"]

  如果没有 AssociationNet:
    图片子网络 → 输出 "猫的视觉特征"
    文字子网络 → 输出 "品种问题的语义"
    → 两个输出各自独立，无法建立 "图片中的猫" 和 "问的是猫" 的关联

  有了 AssociationNet:
    → "猫" 的视觉特征 注意到 "品种" 问题
    → "品种" 问题 注意到 "猫" 的视觉特征
    → 双向关联建立 → 真正的"理解"
```

**门控权重生成**:

AssociationNet 的输出同时送入门控权重网络，用于后续的加权融合：

```python
class GateWeightGenerator(nn.Module):
    """为每个子网络输出生成动态融合权重"""

    def __init__(self, d_model, num_subnets):
        self.weight_net = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, num_subnets),
            nn.Softmax(dim=-1),
        )

    def forward(self, X_assoc):
        # 为每个 token 生成一组权重
        return self.weight_net(X_assoc)  # [T_total, num_subnets]
```

### 3.6 整合网络 (Integration Network)

```python
class IntegrationNet(nn.Module):
    """
    整合网络: 将多路信息融合为统一表示

    输入:
      - sub_outputs: 各子网络的处理结果 (list of [T_i × d])
      - assoc_output: 关联网络的输出 ([T_total × d])
      - gate_weights: 门控生成的权重 ([T_total, num_subnets])

    输出:
      - X_integrated: 统一的语义表示 ([T_total × d])
    """

    def __init__(self, d_model):
        self.cross_attention = nn.MultiheadAttention(d_model, num_heads=8)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)

    def forward(self, sub_outputs, assoc_output, gate_weights):
        # 1. 加权聚合子网络输出
        weighted_sum = sum(
            w.unsqueeze(-1) * out
            for w, out in zip(gate_weights.unbind(-1), sub_outputs)
        )

        # 2. 与关联输出做交叉注意力
        residual = weighted_sum
        attn_out, _ = self.cross_attention(
            query=weighted_sum,
            key=assoc_output,
            value=assoc_output,
        )
        x = self.norm1(residual + attn_out)

        # 3. FFN 处理
        residual = x
        x = self.norm2(residual + self.ffn(x))

        return x
```

### 3.7 语义提取网络 + 循环门控₁

这是第一阶段的**闭环控制**——确保模型真正"理解"了输入。

```python
class SemanticExtractor(nn.Module):
    """语义提取: 从整合后的表示中压缩出高层语义"""

    def __init__(self, d_model, semantic_dim):
        self.compress_attn = nn.MultiheadAttention(semantic_dim, num_heads=8)
        self.semantic_proj = nn.Linear(d_model, semantic_dim)
        self.quality_head = nn.Linear(semantic_dim, 1)  # 质量评分

    def forward(self, X_integrated):
        # 压缩到语义空间
        semantic = self.semantic_proj(X_integrated)
        semantic, _ = self.compress_attn(
            query=semantic, key=semantic, value=semantic
        )
        # 质量评估
        quality_score = sigmoid(self.quality_head(semantic.mean(dim=0)))
        return semantic, quality_score


class LoopGate_1(nn.Module):
    """
    循环门控1: 控制语义提取是否需要继续迭代

    判断依据:
      - 语义质量分数 (> 0.85 则通过)
      - 语义稳定性 (连续2轮变化 < 阈值)
      - 最大迭代次数限制 (默认 T_max=16)
    """

    def __init__(self, semantic_dim, max_loops=16):
        self.max_loops = max_loops
        self.decision_net = nn.Sequential(
            nn.Linear(semantic_dim * 2, semantic_dim),  # [当前; 上一轮]
            nn.Tanh(),
            nn.Linear(semantic_dim, 3),  # [继续; 通过; 回退]
        )

    def decide(self, current_semantic, prev_semantic, loop_count, quality_score):
        if loop_count >= self.max_loops:
            return 'pass'  # 强制终止

        if quality_score > 0.85 and loop_count >= 2:
            return 'pass'  # 质量足够

        input_tensor = cat([current_semantic.mean(0), prev_semantic.mean(0)])
        logits = self.decision_net(input_tensor)
        decision = argmax(logits)

        return ['continue', 'pass', 'backtrack'][decision]
```

**第一阶段完整流程**:

```
Input(Multi) → RPE → MainGate → ModEncoders → ModProcessNets
    → SubGates(细分类) → AssociationNet(全局关联)
    → GateWeightGenerator → IntegrationNet(加权整合)
    → SemanticExtractor → [LoopGate₁: 质量OK?]
        ├── No → 回到 SemanticExtractor (最多16轮)
        └── Yes → 进入第二阶段
```

---

## 4. 第二阶段：思考问题 (Cognition Phase)

> **目标**: 在已理解的语义基础上进行深度推理——模拟人类的"深思熟虑"

### 4.1 循环引导门控 (GuideLoopGate)

```python
class GuideLoopGate(nn.Module):
    """
    循环引导门控: 控制专家系统的思考深度

    与 v5.2 的 LoopGate 不同:
      - v5.2: 控制单个 Segment 内的循环
      - v6.0: 控制整个专家系统的"思考-反思"循环

    决策维度:
      1. 推理复杂度 (简单问题→少循环, 复杂问题→多循环)
      2. 置信度 (答案不确定→继续思考)
      3. 新发现 (产生新疑问→深入探索)
      4. 资源预算 (总循环次数上限)
    """

    def __init__(self, d_model, max_cognition_loops=32):
        self.max_loops = max_cognition_loops
        # 复杂度评估头
        self.complexity_head = nn.Linear(d_model, 1)
        # 置信度评估头
        self.confidence_head = nn.Linear(d_model, 1)
        # 新发现检测头
        self.novelty_head = nn.Linear(d_model, 1)
        # 综合决策
        self.decider = nn.Linear(4, 2)  # [continue, output]

    def evaluate(self, semantic_state, expert_output, history):
        complexity = sigmoid(self.complexity_head(semantic_state))
        confidence = sigmoid(self.confidence_head(expert_output))
        novelty = sigmoid(self.novelty_head(expert_output - history[-1]))

        features = stack([complexity, confidence, novelty,
                          tensor(len(history) / self.max_loops)])
        decision = softmax(self.decider(features), dim=-1)

        return {
            'action': 'continue' if decision[0] > decision[1] else 'output',
            'confidence': confidence.item(),
            'complexity': complexity.item(),
            'loops_used': len(history),
        }
```

### 4.2 专家系统 (ExpertSystem)

CrowL 的专家系统不同于传统 MoE —— 它是一个**有状态的、可循环的推理引擎**。

```
╔═════════════════════════════════════════════════════════════════════╗
║                 ExpertSystem — 深度推理引擎                          ║
╠═════════════════════════════════════════════════════════════════════╣
║                                                                    ║
║  ┌──────────────────────────────────────────────────────────────┐  ║
║  │                    专家池 (Expert Pool)                      │  ║
║  │                                                              │  ║
║  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐       │  ║
║  │  │ LogicExp │ │ MathExp  │ │ CodeExp  │ │ Knowledge│       │  ║
║  │  │ 逻辑专家  │ │ 数学专家  │ │ 代码专家  │ │ 知识检索  │       │  ║
║  │  │  ~400M   │ │  ~350M   │ │  ~300M   │ │  ~250M   │       │  ║
║  │  └──────────┘ └──────────┘ └──────────┘ └──────────┘       │  ║
║  │                                                              │  ║
║  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐       │  ║
║  │  │ CausalExp ││ AnalogyEx ││ CreativeE ││ FactCheck │       │  ║
║  │  │ 因果推理  │ │ 类比推理  │ │ 创造性思维│ │ 事实核查  │       │  ║
║  │  │  ~300M   │ │  ~200M   │ │  ~200M   │ │  ~150M   │       │  ║
║  │  └──────────┘ └──────────┘ └──────────┘ └──────────┘       │  ║
║  │                                                              │  ║
║  │  总计: 8个专家, ~2150M 参数 (每次激活 Top-3 ≈ ~800M)       │  ║
║  └──────────────────────────────────────────────────────────────┘  ║
║                                                                    ║
║  ┌──────────────────────────────────────────────────────────────┐  ║
║  │                    工作记忆 (Working Memory)                  │  ║
║  │  - 当前推理状态 (reasoning_state)                             │  ║
║  │  - 中间结论缓冲 (conclusion_buffer, 最多8条)                  │  ║
║  │  - 待处理疑问队列 (question_queue)                            │  ║
║  │  - 专家调用历史 (expert_history)                              │  ║
║  └──────────────────────────────────────────────────────────────┘  ║
║                                                                    ║
║  ┌──────────────────────────────────────────────────────────────┐  ║
║  │                    协调器 (Coordinator)                       │  ║
║  │  - Router: 根据当前状态选择专家 (Top-K=3)                     │  ║
║  │  - Aggregator: 合并多个专家输出                               │  ║
║  │  - Reflector: 反思检查（矛盾检测、一致性验证）                 │  ║
║  └──────────────────────────────────────────────────────────────┘  ║
║                                                                    ║
╚═════════════════════════════════════════════════════════════════════╝
```

**专家系统工作流程**:

```
语义表示(Semantic) → ExpertSystem
    │
    ▼
┌─────────────────┐
│ Coordinator     │
│ .route()        │ → 选出 Top-3 专家
│ .activate()     │ → 执行专家前向传播
│ .aggregate()    │ → 合并专家输出
│ .reflect()      │ → 反思检查
└────────┬────────┘
         │
         ▼
   Expert_Output (推理结果)
         │
         ├──→ GuideLoopGate.evaluate()
         │       │
         │       ├── "continue" → Expert_Output 送回 ExpertSystem (新的一轮)
         │       │                  (带着上一轮的结论作为额外上下文)
         │       │
         │       └── "output" → 进入第三阶段
         │
         └──→ (循环往复, 最多32轮)
```

**与传统 MoE 的区别**:

| 特征 | 传统 MoE (v5.x) | CrowL ExpertSystem |
|------|-----------------|---------------------|
| 路由时机 | 每个 token 独立路由 | 整体语义状态路由 |
| 专家无状态 | 是（纯函数） | **否**（有工作记忆） |
| 循环能力 | 无 | **有**（引导门控驱动） |
| 专家协作 | 无（独立输出） | **有**（协调器+反思） |
| 输出形式 | 单次前向 | **多次迭代后收敛** |

---

## 5. 第三阶段：生成回复 (Generation Phase)

> **目标**: 从推理结果中生成完整的语义回复

### 5.1 多重生成网络 (MultiGenNet)

```python
class MultiGenNet(nn.Module):
    """
    多重生成网络: 同时预测多个连续token

    传统 LLM: 逐token生成 (autoregressive, O(n) 步)
    CrowL:   并行多token生成 (parallel, O(n/k) 步, k=并行数)

    技术手段:
      - Non-autoregressive 解码 (NAR)
      - 多头并行预测头 (Multiple Prediction Heads)
      - 一致性约束 (Consistency Constraint)
    """

    def __init__(self, d_model, vocab_size, num_parallel_heads=4):
        self.num_heads = num_parallel_heads
        # 并行预测头: 每个头预测一个位置的token
        self.prediction_heads = nn.ModuleList([
            nn.Linear(d_model, vocab_size) for _ in range(num_parallel_heads)
        ])
        # 一致性检查网络: 确保并行生成的token之间语义连贯
        self.consistency_net = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=d_model, nhead=8, dim_feedforward=d_model*4,
                batch_first=True,
            ),
            num_layers=2,
        )
        # 质量评分
        self.quality_scorer = nn.Linear(d_model, 1)

    def forward(self, cognition_output, gen_history=None):
        batch_size = cognition_output.shape[0]

        if gen_history is None:
            # 第一次生成: 从 cognition_output 出发
            base = cognition_output[:, :1, :]  # 取起始位置
        else:
            # 后续生成: 基于已有历史
            base = gen_history

        # 1. 并行预测多个token
        parallel_logits = []
        for head in self.prediction_heads:
            logits = head(base)  # [B, vocab_size]
            parallel_logits.append(logits)

        # 2. 一致性约束: 让并行预测的token之间互相"看到对方"
        #    将预测结果嵌入回表示空间做交叉注意力
        pred_embeds = stack([
            self.embedding(argmax(logit)) for logit in parallel_logits
        ], dim=1)  # [B, k, d_model]

        consistent = self.consistency_net(pred_embeds)

        # 3. 重新预测 (经过一致性修正)
        refined_logits = []
        for i, head in enumerate(self.prediction_heads):
            refined_logits.append(head(consistent[:, i, :]))

        # 4. 质量评分
        quality = sigmoid(self.quality_scorer(consistent.mean(dim=1)))

        return {
            'logits': refined_logits,  # list of [B, vocab_size]
            'tokens': [argmax(l) for l in refined_logits],
            'quality': quality,
            'representation': consistent,
        }
```

### 5.2 循环门控₂ (LoopGate_2) — 生成完整性控制

```python
class LoopGate_2(nn.Module):
    """
    循环门控2: 控制生成循环

    判断"语义层面的回复是否完整":
      - 是否回答了用户的所有问题?
      - 回复是否有逻辑完整性?
      - 是否需要补充细节?

    注意: 这里的"完整"是语义层面，不是token数量层面!
    """

    def __init__(self, d_model, max_gen_loops=24):
        self.max_loops = max_gen_loops
        # 完整性评估
        self.completeness = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 5),  # [需继续, 完整, 过长, 矛盾, 跑题]
        )
        # 用户意图回顾 (对比原始问题)
        self.intent_matcher = nn.Bilinear(d_model, d_model, 1)

    def decide(self, generated_repr, original_query, loop_count, generated_tokens):
        if loop_count >= self.max_loops:
            return {'action': 'finalize', 'reason': 'max_reached'}

        if len(generated_tokens) > 4096:  # 安全限制
            return {'action': 'finalize', 'reason': 'length_limit'}

        # 完整性评分
        cat_input = cat([generated_repr.mean(1), original_query.mean(1)], dim=-1)
        scores = softmax(self.completeness(cat_input), dim=-1)

        # 意图匹配度
        match_score = sigmoid(self.intent_matcher(
            generated_repr.mean(1), original_query.mean(1)
        ))

        if scores[1] > 0.5 and match_score > 0.7:  # "完整" + 高匹配
            return {'action': 'finalize', 'reason': 'complete'}
        elif scores[0] > 0.4:  # "需继续"
            return {'action': 'continue', 'reason': 'incomplete'}
        else:
            return {'action': 'finalize', 'reason': scores.argmax().item()}
```

**第三阶段流程**:

```
Cognition_Output → MultiGenNet → [并行生成 k 个 token]
    │
    ├──→ LoopGate₂: 完整吗？
    │       ├── No → 将已生成token追加到历史 → MultiGenNet (下一轮)
    │       └── Yes → SemanticReply (完整的语义表示) → 第四阶段
    │
    └──→ (循环最多24轮, 每轮生成 k 个token)
```

---

## 6. 第四阶段：输出回复 (Output Phase)

> **目标**: 将语义回复转换为指定模态的最终输出

### 6.1 输出门控 (OutputGate)

```python
class OutputGate(nn.Module):
    """
    输出门控: 决定输出的模态组合

    可能的输出模式:
      - 纯文本 ("解释一下这个概念")
      - 纯音频 ("朗读这段话")
      - 文本+音频 ("用语音读出来,同时显示字幕")
      - 条件输出 (根据用户请求自动判断)
    """

    def __init__(self, d_model):
        self.mode_classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 4),  # [text_only, audio_only, both, conditional]
        )
        self.text_weight = nn.Linear(d_model, 1)
        self.audio_weight = nn.Linear(d_model, 1)

    def forward(self, semantic_reply, user_request=None):
        mode_probs = softmax(self.mode_classifier(semantic_reply.mean(dim=1)), dim=-1)
        text_w = sigmoid(self.text_weight(semantic_reply.mean(dim=1)))
        audio_w = sigmoid(self.audio_weight(semantic_reply.mean(dim=1)))

        return {
            'mode': argmax(mode_probs),
            'mode_probs': mode_probs,
            'text_weight': text_w,
            'audio_weight': audio_w,
        }
```

### 6.2 输出模态网络

#### 6.2.1 文本输出网络 (TextOutputNet)

```
Semantic Reply (d_model 维)
    ↓
┌─────────────────────────────────┐
│  Text Decoder (6 layers):       │
│  ┌───────────────────────────┐  │
│  │ Causal Masked Attention   │  │  (只看左边的token)
│  │ Cross-Attention(to reply) │  │  (关注语义回复)
│  │ SwiGLU-FFN                │  │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
    ↓
Linear → Logits over Vocabulary (128K)
    ↓
Token IDs → 可读文本
```

**参数量**: ~500M

#### 6.2.2 音频输出网络 (AudioOutputNet)

```
Semantic Reply (d_model 维)
    ↓
┌─────────────────────────────────┐
│  Acoustic Decoder:             │
│                                 │
│  1. Prosody Predictor          │  (韵律预测: 语调/节奏/停顿)
│     → pitch, duration, energy  │
│                                 │
│  2. Vocoder Backbone           │  (声码器: 语义→声波)
│     ┌───────────────────────┐  │
│     │ Conformer Blocks ×8    │  │
│     │ + Duration Regulator  │  │
│     └───────────────────────┘  │
│                                 │
│  3. Waveform Synthesizer      │  (波形合成)
│     HiFi-GAN V2 或 similar    │
└─────────────────────────────────┘
    ↓
Waveform (16kHz/24kHz/48kHz) → 可听音频
```

**参数量**: ~400M (含 vocoder)

### 6.3 合成网络 (SynthesisNet)

```python
class SynthesisNet(nn.Module):
    """
    合成网络: 最终的多模态输出合成

    负责:
      1. 时间同步 (文本和音频的对齐)
      2. 模态一致性 (确保不同模态说的是同一件事)
      3. 格式封装 (打包成最终的输出结构)
    """

    def __init__(self, d_model):
        # 跨模态对齐注意力
        self.align_attn = nn.MultiheadAttention(d_model, num_heads=4)
        # 一致性检查
        self.consistency_check = nn.Bilinear(d_model, d_model, 1)
        # 输出格式化
        self.formatter = nn.Linear(d_model, d_model)

    def forward(self, text_repr, audio_repr, output_config):
        # 1. 跨模态对齐
        aligned_audio, _ = self.align_attn(
            query=audio_repr,
            key=text_repr,
            value=text_repr,
        )

        # 2. 一致性检查
        consistency = sigmoid(self.consistency_check(
            text_repr.mean(1), aligned_audio.mean(1)
        ))

        # 3. 如果不一致, 微调音频以匹配文本
        if consistency < 0.8:
            aligned_audio = aligned_audio + 0.1 * (
                self.formatter(text_repr.mean(1).unsqueeze(1))
                .expand_as(aligned_audio)
                - aligned_audio
            )

        return {
            'text_output': text_repr,
            'audio_output': aligned_audio,
            'consistency_score': consistency,
        }
```

**第四阶段流程**:

```
SemanticReply → OutputGate(决定输出模式)
    ├── TextOutputNet → Token序列
    ├── AudioOutputNet → 波形数据
    └── SynthesisNet(时间同步+一致性检查)
        └── Final MultiModal Output
```

---

## 7. 参数量分配方案

### 7.1 总参数量: 24B (24,000M)

```
╔═══════════════════════════════════════════════════════════════════════╗
║              CrowL v6.0 — 24B 参数量分配明细                         ║
╠═════════════════════════════════════════════╦══════════╦═══════════╣
║  模块                                       ║ 参数量   ║ 占比       ║
╠═════════════════════════════════════════════╬══════════╬═══════════╣
║ 【嵌入 & 编码】                              ║          ║            ║
║   Token Embedding (128K vocab)              ║ 512M     ║ 2.1%       ║
║   Visual Tokenizer (ViT-H/14)               ║ 800M     ║ 3.3%       ║
║   Audio Encoder (Conformer)                 ║ 600M     ║ 2.5%       ║
║   Position Encoding (RoPE cross-modal)      ║ ~0       ║ (参数-free)║
╠═════════════════════════════════════════════╬══════════╬═══════════╣
║ 【第一阶段: 理解】                           ║          ║            ║
║   MainGate (主门控)                         ║ 80M      ║ 0.3%       ║
║   Image Processor (4层 ViT backbone)        ║ 450M     ║ 1.9%       ║
║   Text Processor (4层 Transformer)          ║ 380M     ║ 1.6%       ║
║   Audio Processor (4层 Conformer)           ║ 320M     ║ 1.3%       ║
║   SubGates (文本8+图像6+音频4 = 18个子门控) ║ 240M     ║ 1.0%       ║
║   SubNetworks (18个子网络, 平均60M)         ║ 1080M    ║ 4.5%       ║
║   AssociationNet (全局关联, 8层)            ║ 1200M    ║ 5.0%       ║
║   GateWeightGenerator                      ║ 30M      ║ 0.1%       ║
║   IntegrationNet (整合, 4层)               ║ 480M     ║ 2.0%       ║
║   SemanticExtractor (语义提取, 4层)         ║ 520M     ║ 2.2%       ║
║   LoopGate₁ (语义循环门控)                  ║ 20M      ║ 0.1%       ║
╠═════════════════════════════════════════════╬══════════╬═══════════╣
║ 【第二阶段: 思考】                           ║          ║            ║
║   GuideLoopGate (循环引导门控)              ║ 40M      ║ 0.2%       ║
║   Expert Pool (8个专家)                     ║ 2150M    ║ 9.0%       ║
║     ├─ LogicExpert (逻辑推理)               ║ 400M    ║            ║
║     ├─ MathExpert (数学计算)                ║ 350M    ║            ║
║     ├─ CodeExpert (代码生成)                ║ 300M    ║            ║
║     ├─ KnowledgeExpert (知识检索)           ║ 250M    ║            ║
║     ├─ CausalExpert (因果推理)              ║ 300M    ║            ║
║     ├─ AnalogyExpert (类比推理)             ║ 200M    ║            ║
║     ├─ CreativeExpert (创造性思维)          ║ 200M    ║            ║
║     └─ FactCheckExpert (事实核查)           ║ 150M    ║            ║
║   Expert Coordinator (路由+聚合+反思)       ║ 280M     ║ 1.2%       ║
║   Working Memory (工作记忆)                 ║ 100M     ║ 0.4%       ║
╠═════════════════════════════════════════════╬══════════╬═══════════╣
║ 【第三阶段: 生成】                           ║          ║            ║
║   MultiGenNet (多重生成, 4头并行)           ║ 680M     ║ 2.8%       ║
║   Consistency Network (一致性约束, 2层)     ║ 320M     ║ 1.3%       ║
║   LoopGate₂ (生成循环门控)                  ║ 25M      ║ 0.1%       ║
╠═════════════════════════════════════════════╬══════════╬═══════════╣
║ 【第四阶段: 输出】                           ║          ║            ║
║   OutputGate (输出门控)                     ║ 35M      ║ 0.1%       ║
║   TextOutputNet (文本解码, 6层)             ║ 500M     ║ 2.1%       ║
║   AudioOutputNet (音频解码+Vocoder)         ║ 400M     ║ 1.7%       ║
║   SynthesisNet (合成网络)                   ║ 180M     ║ 0.8%       ║
╠═════════════════════════════════════════════╬══════════╬═══════════╣
║ 【共享基础设施】                             ║          ║            ║
║   LayerNorm / RMSNorm (全模型约200处)       ║ ~50M     ║ 0.2%       ║
║   激活函数参数 (SiLU/SwiGLU等)              ║ ~30M     ║ 0.1%       ║
║   其他辅助模块                              ║ ~100M    ║ 0.4%       ║
╠═════════════════════════════════════════════╬══════════╬═══════════╣
║  ★ 总计                                    ║ **~24,000M** ║ **100%**  ║
╚═════════════════════════════════════════════╩══════════╩═══════════╝
```

### 7.2 活跃参数量估算

```
每次推理的实际活跃参数 (稀疏激活):

  阶段一 (理解):
    - 1种或多种模态被激活 (假设图文双模态)
    - SubGate Top-2 → 2个子网络激活
    - AssociationNet 全局运行
    - 语义提取循环平均 4 次
    → 活跃约: 3.2B / 次

  阶段二 (思考):
    - ExpertSystem Top-3 专家激活
    - 循环平均 8 次
    → 活跃约: 2.8B / 次 (每轮)

  阶段三 (生成):
    - MultiGenNet 4头并行
    - 生成循环平均 6 次
    → 活跃约: 1.5B / 次

  阶段四 (输出):
    - 通常只有1-2种输出模态
    → 活跃约: 0.9B / 次

  ★ 单次完整推理总活跃参数: 约 8.4B (仅占总量的 35%!)
```

---

## 8. 与 v5.x 系列的对比

### 8.1 架构演进对照

```
╔═════════════════════════════════════════════════════════════════════════╗
║                    v5.x → v6.0 架构演进对照                            ║
╠═════════════════════════════╦════════════════════╦═════════════════════╣
║        维度                ║      v5.x 系列      ║     v6.0 CrowL      ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 架构范式                   ║ 单一流水线           ║ 四阶段流水线         ║
║                            ║ + 分段循环(v5.2)    ║ + 三重循环门控       ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 输入模态                   ║ 文本 (1种)          ║ 图像+文本+音频 (3种) ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 输出模态                   ║ 文本 (1种)          ║ 文本+音频 (2种)      ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 门控体系                   ║ ADC控制器 (1层)     ║ 主门控→子门控→循环  ║
║                            ║                     ║ 门控 (3层)           ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 专家/MoE                   ║ 静态MoE路由         ║ 有状态专家系统       ║
║                            ║ (无状态, 单次)      ║ (有记忆, 循环迭代)   ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 循环控制                   ║ SegmentLoop (v5.2)  ║ LoopGate₁/₂/GLG     ║
║                            ║ 固定8段             ║ 语义/思考/生成三层   ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 生成方式                   ║ Autoregressive      ║ 并行多token (NAR)    ║
║                            ║ 逐token生成          ║ + 一致性约束         ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 全局关联                   ║ Self-Attention       ║ AssociationNet      ║
║                            ║ (隐式)              ║ (显式专用网络)       ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 参数量                     ║ ~18B                ║ 24B                  ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 活跃参数/次推理             ║ ~4B (~22%)          ║ ~8.4B (~35%)        ║
║                            ║                     ║ (但因多模态更合理)   ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 上下文长度                 ║ 无限 (Ring Attn)    ║ 无限 (继承+增强)     ║
╠═════════════════════════════╬════════════════════╬═════════════════════╣
║ 核心创新                   ║ 分段循环架构         ║ 四阶段+三循环门控    ║
║                            ║ Data-Driven Opt     ║ 多模态原生融合       ║
╚═════════════════════════════╩════════════════════╩═════════════════════╝
```

### 8.2 v5.2 的哪些特性被保留/增强

| v5.2 特性 | v6.0 处置 | 说明 |
|-----------|----------|------|
| Ring Attention / 无限上下文 | **保留增强** | 扩展到跨模态无限上下文 |
| RoPE 位置编码 | **升级** | CM-RoPE 跨模态版本 |
| RMSNorm | **保留** | 归一化策略不变 |
| SwiGLU FFN | **保留** | 激活函数不变 |
| GQA (分组查询注意力) | **保留增强** | 用于 AssociationNet 等 |
| MoE 稀疏激活 | **进化** | → 有状态 ExpertSystem |
| 分段循环 | **重构** | → 四阶段三循环门控 |
| ADC 自适应复杂度 | **泛化** | → 三个 LoopGate 各自适应 |
| BriLLM 图神经网络 | **保留** | SiFu Core 用于 AssociationNet |
| CTM 认知理论 | **扩展** | 四阶段对应认知过程 |
| PIINs 信息整合 | **增强** | IntegrationNet + SynthesisNet |

---

## 9. 训练策略

### 9.1 训练阶段规划

```
╔═══════════════════════════════════════════════════════════════════════╗
║                    CrowL v6.0 训练路线图                               ║
╠═══════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  Stage 0: 预训练 — 各模态编码器                                         ║
║  ├─ Visual Tokenizer: LAION-400B / ImageNet-22K                       ║
║  ├─ Audio Encoder: LibriSpeech / CommonVoice (100K hr)                ║
║  └─ Text Embedding: 继承 v5.x 权重                                     ║
║  预计: 2 周 × 256 H100                                                ║
║                                                                        ║
║  Stage 1: 对齐预训练 — 跨模态对齐                                       ║
║  ├─ 目标: 让三种模态的表示落在同一语义空间                               ║
║  ├─ 数据: 图文对 (LAION-COCO) + 文音对 (Multilingual LibriSpeech)      ║
║  ├─ 方法: Contrastive Learning (CLIP-style) + CTC alignment           ║
║  └─ 冻结: 编码器大部分冻结，只训练 MainGate + IntegrationNet           ║
║  预计: 3 周 × 512 H100                                                ║
║                                                                        ║
║  Stage 2: 核心预训练 — 四阶段端到端训练                                  ║
║  ├─ 数据: 多模态指令微调数据集 (混合比例)                               ║
║  │   ├─ 50% 纯文本 (继承 v5.x 训练数据)                                ║
║  │   ├─ 25% 图文 (VQA, 图像描述, OCR)                                  ║
║  │   ├─ 15% 文音 (ASR, TTS, 语音对话)                                  ║
║  │   ├─ 7% 图文音 (视频理解, 多模态对话)                                ║
║  │   └─ 3% 代码+数学 (推理强化)                                        ║
║  ├─ 方法: Next-token prediction + Modal prediction + Quality matching  ║
║  ├─ 优化器: AdamW (β1=0.9, β2=0.95, weight_decay=0.1)                 ║
║  ├─ 学习率: 3e-4 (warmup 2000 steps → cosine decay to 1e-5)            ║
║  ├─ Batch size: 8M tokens (梯度累积)                                   ║
║  └─ 技术:                                                           ║
║      ├─ MoE aux loss (Load balancing + Router z-loss)                  ║
║      ├─ LoopGate regularization (鼓励早停, 惩罚过度循环)               ║
║      ├─ Consistency loss (MultiGenNet 并行生成的一致性)                ║
║      └─ Curriculum learning (简单任务→复杂任务渐进)                    ║
║  预计: 12 周 × 1024 H100 (≈ 8个月等效)                                ║
║                                                                        ║
║  Stage 3: 多模态指令微调                                                ║
║  ├─ 数据: 高质量多模态指令数据 (人工标注)                               ║
║  ├─ 冻结: 除门控网络和输出层外，大部分冻结                               ║
║  └─ 重点: 提升各 LoopGate 的决策质量 + 输出质量                        ║
║  预计: 2 周 × 256 H100                                                ║
║                                                                        ║
║  Stage 4: RLHF / DPO — 人类偏好对齐                                    ║
║  ├─ 方法: DPO (Direct Preference Optimization)                        ║
║  ├─ 覆盖: 文本+音频两种输出模态的偏好学习                               ║
║  └─ 目标: 有用性 + 安全性 + 多模态一致性                                ║
║  预计: 2 周 × 256 H100                                                ║
║                                                                        ║
║  ★ 总计: 约 21 周 (5个月) 大规模训练                                   ║
╚═══════════════════════════════════════════════════════════════════════╝
```

### 9.2 关键损失函数

```python
def crowl_total_loss(model_output, targets, config):
    """
    CrowL v6.0 组合损失函数
    """
    losses = {}

    # 1. 基础预测损失 (各阶段)
    losses['semantic'] = cross_entropy(model_output.semantic_logits, targets.tokens)
    losses['text_out'] = cross_entropy(model_output.text_logits, targets.text_target)
    losses['audio_out'] = model_output.audio_mse_loss(targets.audio_target)

    # 2. MoE 负载均衡损失 (ExpertSystem)
    losses['expert_balance'] = config.expert_coef * moe_load_balance_loss(
        model_output.expert_routing_probs
    )

    # 3. 门控稀疏正则化 (鼓励门控做出明确选择)
    losses['gate_sparsity'] = config.gate_coef * entropy_regularization(
        [model_output.main_gate_probs, model_output.sub_gate_probs]
    )

    # 4. 循环效率损失 (惩罚不必要的循环)
    losses['loop_efficiency'] = config.loop_coef * (
        model_output.loop1_count / 4 +    # 期望语义提取在4轮内完成
        model_output.loop2_count / 8 +    # 期望思考在8轮内完成
        model_output.gen_loop_count / 6   # 期望生成在6轮内完成
    )

    # 5. 多模态对齐损失 (Stage 1 主要, Stage 2 辅助)
    losses['alignment'] = config.align_coef * contrastive_alignment_loss(
        model_output.image_repr, model_output.text_repr, model_output.audio_repr
    )

    # 6. 一致性损失 (MultiGenNet 并行生成)
    losses['consistency'] = config.consist_coef * multi_gen_consistency_loss(
        model_output.parallel_predictions
    )

    # 7. 输出模态一致性 (文本和音频说同样的话)
    losses['output_consistency'] = config.out_consist_coef * cross_modal_consistency(
        model_output.final_text, model_output.final_audio
    )

    # 8. 质量匹配损失 (LoopGate 的质量评分应与实际质量一致)
    losses['quality_calibration'] = config.quality_coef * quality_calibration_loss(
        model_output.predicted_quality, model_output.actual_quality
    )

    # 加权求和
    total = sum(losses.values())
    return total, losses
```

---

## 10. 推理优化

### 10.1 推理时的关键优化

```
╔═══════════════════════════════════════════════════════════════════════╗
║                    CrowL v6.0 推理优化策略                            ║
╠═══════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  1. 自适应早期退出 (Adaptive Early Exit)                              ║
║     ┌──────────────────────────────────────────────────────────┐      ║
║     │ LoopGate₁: 简单问题 → 1-2轮语义提取即可 (跳过深层)       │      ║
║     │ GuideLoopGate: 简单推理 → 2-4轮专家思考 (跳过深度推理)    │      ║
║     │ LoopGate₂: 短回复 → 1-2轮生成 (快速输出)                  │      ║
║     └──────────────────────────────────────────────────────────┘      ║
║     → 简单查询延迟降低 60-70%                                        ║
║                                                                        ║
║  2. 稀疏激活优化                                                       ║
║     - SubGate: Top-2/3 (而非全子网络)                                 ║
║     - ExpertSystem: Top-3 专家 (每次 ~800M/2150M)                     ║
║     - AssociationNet: FlashAttention-2 (内存高效)                     ║
║                                                                        ║
║  3. KV Cache 优化                                                      ║
║     - 继承 v5.x 的 Ring Attention (分段缓存, 无限长度)                ║
║     - 多模态分层缓存 (图像/文本/音频分别管理)                          ║
║     - Prompt caching (常用系统提示只算一次)                           ║
║                                                                        ║
║  4. 并行生成加速                                                       ║
║     - MultiGenNet: 4头并行 → 4x 吞吐提升                             ║
║     - Speculative decoding (推测解码 + 验证)                          ║
║     - 连续 batching (多请求并发处理)                                   ║
║                                                                        ║
║  5. 量化部署                                                           ║
║     - FP8 推理 (训练 BF16, 推理 FP8)                                  ║
║     - INT4/INT4 权重量化 (非关键层)                                    ║
║     - 专家级联量化 (不活跃专家用更低精度存储)                          ║
║                                                                        ║
║  6. 预估延迟                                                          ║
║     ┌────────────────────┬──────────┬──────────┐                      ║
║     │ 查询类型            │ 循环轮数  │ 预估延迟  │                      ║
║     ├────────────────────┼──────────┼──────────┤                      ║
║     │ 简单问答            │ ~10轮    │ ~150ms   │                      ║
║     │ 中等推理            │ ~25轮    │ ~400ms   │                      ║
║     │ 复杂多模态分析      │ ~45轮    │ ~800ms   │                      ║
║     │ 深度创作(长文+语音) │ ~70轮    │ ~1.5s    │                      ║
║     └────────────────────┴──────────┴──────────┘                      ║
║                                                                        ║
╚═══════════════════════════════════════════════════════════════════════╝
```

---

## 11. 实施路线图

```
╔═══════════════════════════════════════════════════════════════════════╗
║                    CrowL v6.0 实施路线图                               ║
╠═══════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  Phase α: 基础设施 (Week 1-4)                                          ║
║  ├─ Week 1-2: 数据管线搭建                                             ║
║  │   ├─ 多模态数据加载器 (图像/文本/音频统一格式)                       ║
║  │   ├─ 数据清洗 & 质量过滤                                            ║
║  │   └─ Tokenizer 扩展 (视觉+音频特殊token)                             ║
║  ├─ Week 3-4: 基础模块开发                                            ║
║  │   ├─ CM-RoPE 跨模态位置编码                                        ║
║  │   ├─ MainGate + SubGate 门控框架                                    ║
║  │   └─ 三种模态编码器 (复用开源+微调)                                 ║
║  └─ 里程碑: M1 — 能接受多模态输入并正确分流                             ║
║                                                                        ║
║  Phase β: 核心架构 (Week 5-12)                                         ║
║  ├─ Week 5-6: AssociationNet + IntegrationNet                          ║
║  ├─ Week 7-8: SemanticExtractor + LoopGate₁                            ║
║  ├─ Week 9-10: ExpertSystem (8专家 + Coordinator)                      ║
║  ├─ Week 11: GuideLoopGate + 循环引导机制                              ║
║  └─ Week 12: MultiGenNet + LoopGate₂                                  ║
║  └─ 里程碑: M2 — 四阶段流水线跑通 (随机权重)                            ║
║                                                                        ║
║  Phase γ: 输出层 (Week 13-16)                                          ║
║  ├─ Week 13-14: TextOutputNet + AudioOutputNet                         ║
║  ├─ Week 15: OutputGate + SynthesisNet                                 ║
║  └─ Week 16: 端到端集成测试                                           ║
║  └─ 里程碑: M3 — 完整前向传播成功，能输出多模态结果                     ║
║                                                                        ║
║  Phase δ: 预训练 (Week 17-40) ≈ 6个月                                 ║
║  ├─ Week 17-20: Stage 0 — 编码器预训练                                 ║
║  ├─ Week 21-26: Stage 1 — 跨模态对齐                                   ║
║  ├─ Week 27-40: Stage 2 — 核心端到端预训练 (最大规模)                  ║
║  └─ 里程碑: M4 — 预训练完成, 基线能力达标                              ║
║                                                                        ║
║  Phase ε: 微调与对齐 (Week 41-48) ≈ 2个月                             ║
║  ├─ Week 41-44: Stage 3 — 多模态指令微调                               ║
║  ├─ Week 45-48: Stage 4 — DPO 偏好对齐                                ║
║  └─ 里程碑: M5 — 发布 CrowL v6.0-Base                                  ║
║                                                                        ║
║  Phase ζ: 优化与发布 (Week 49-52) ≈ 1个月                             ║
║  ├─ 推理优化 (量化、KV cache、并行)                                    ║
║  ├─ 安全性与对齐红队测试                                              ║
║  ├─ API & Demo 开发                                                   ║
║  └─ 里程碑: RELEASE — CrowL v6.0 正式发布                              ║
║                                                                        ║
╚═══════════════════════════════════════════════════════════════════════╝
```

---

## 附录 A: 关键符号表

| 符号 | 含义 | 典型值 |
|------|------|--------|
| `d_model` | 模型隐藏维度 | 4096 |
| `d_semantic` | 语义压缩维度 | 2048 |
| `V` | 词表大小 | 128,000 |
| `num_experts` | 专家系统专家数 | 8 |
| `top_k_expert` | 每次激活专家数 | 3 |
| `num_subnets` | 子门控子网络数 | 18 (文本8+图像6+音频4) |
| `top_k_subnet` | 每次激活子网络数 | 2 |
| `num_parallel` | MultiGenNet 并行头数 | 4 |
| `T_max¹` | LoopGate₁ 最大循环 | 16 |
| `T_max²` | GuideLoopGate 最大循环 | 32 |
| `T_max³` | LoopGate₂ 最大循环 | 24 |
| `total_params` | 总参数量 | 24,000M |
| `active_params` | 每次推理活跃参数 | ~8,400M (35%) |

---

## 附录 B: CrowL vs 主流多模态大模型对比

| 特性 | GPT-4o | Gemini 2.0 Pro | Claude 3.5 | **CrowL v6.0** |
|------|--------|-----------------|-------------|----------------|
| 输入模态 | 图+文+音 | 图+文+音+视频 | 图+文 | **图+文+音** |
| 输出模态 | 图+文+音 | 图+文+音+视频 | 文 | **文+音** |
| 原生多模态 | 部分 (插件式) | 是 | 否 | **是 (底层统一)** |
| 门控架构 | 未公开 | 未公开 | 未公开 | **三级门控** |
| 循环推理 | Chain-of-Thought | 未公开 | Extended Thinking | **三重循环门控** |
| 并行生成 | 否 | 否 | 否 | **MultiGenNet** |
| 无限上下文 | 128K | 1M-2M | 200K | **∞ (Ring Attn)** |
| 参数量 | ~1.8T (未确认) | ~未知 | ~未知 | **24B (公开)** |
| 活跃参数比 | ~未知 | ~未知 | ~未知 | **~35%** |
| 架构透明度 | 黑盒 | 部分公开 | 黑盒 | **完全开放** |

---

## 附录 C: 命名由来

**CrowL** = **Crow** (乌鸦 🐦‍⬛) + **Owl** (猫头鼠 🦉)

两种世界上最聪明的鸟，拼在一起就是 **CrowL**。

### 为什么是乌鸦 + 猫头鹰？

```
╔══════════════════════════════════════════════════════════╗
║                                                        ║
║   🐦‍⬛ Crow 乌鸦                    🦉 Owl 猫头鹰         ║
║   ─────────                     ─────────               ║
║   ✦ 全方位感知                   ✦ 深度聚焦             ║
║     视觉敏锐 · 听觉出色           夜视精准 · 静默观察    ║
║     能识别面孔 · 记住声音         360°转头 · 距离感知    ║
║                                                        ║
║   ✦ 社会性协作                   ✦ 独立深度思考          ║
║     群体狩猎 · 分工配合         长时间静守 · 一击必中   ║
║     信息共享 · 传递发现         反复审视 · 精确判断      ║
║                                                        ║
║   ✦ 工具使用                   ✦ 模式识别              ║
║     衔树枝、投石子、           辨别图案、记忆路径、      ║
║     甚至制造工具!              预测猎物行为!            ║
║                                                        ║
║   ═══════════════════════════════════════════════     ║
║                                                        ║
║            ↓ 两者结合 → CrowL v6.0 ↓                  ║
║                                                        ║
║   🐦‍⬛🦉 像乌鸦一样:                                       ║
║     • 多模态全方位感知 (图+文+音 三眼齐看)                 ║
║     • 子网络分工协作 (SubGates 细分领域各司其职)           ║
║     • AssociationNet 全局信息传递                         ║
║                                                        ║
║   🐦‍⬛🦉 像猫头鹰一样:                                     ║
║     • ExpertSystem 深度思考 (反复推敲直到满意)             ║
║     • LoopGate 循环门控 ("再想想，够了没？")              ║
║     • GuideLoopGate 引导式反思 ("有没有遗漏？")           ║
║                                                        ║
║   🐦‍⬛🦉 两者的共同点 → CrowL 的核心精神:                ║
║     • 高智商、高适应性                                   ║
║     • 少而精的神经资源分配 (稀疏激活, 24B中仅用35%)       ║
║     • 对环境的深刻理解与精确响应                           ║
║                                                        ║
╚══════════════════════════════════════════════════════════╝
```

中文译名: **枭鸦** (取"猫头**枭**"+"乌**鸦**"各一字，谐音"骁勇"之骁)

- **枭**: 猫头鹰的古称，象征深邃洞察与精准判断（对应阶段二"思考"）
- **鸦**: 乌鸦的简称，象征灵活协作与全面感知（对应阶段一"理解"）
- 合起来: **既能全面感知，又能深度思考的多模态认知模型**

---

> **文档版本**: v1.1 | **作者**: BriLLM Lab | **日期**: 2026-06-15
>
> **状态**: 设计完成，待评审 → Phase α 实施
>
> **下一步**: 搭建数据管线 + 实现 CM-RoPE + 开发 MainGate 框架

---

# CrowL v6.1 — 回滚增强版

> **版本**: v6.1-Rollback | **基于**: v6.0-Multimodal | **参数量**: 32B (32,000M)
>
> **核心升级**: 全链路质量监控 + 自适应回滚机制 + 规模扩展

---

## D.1 v6.0 → v6.1 变更总览

```
╔═════════════════════════════════════════════════════════════════════════╗
║                    v6.0 → v6.1 核心变更                               ║
╠═════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  ┌──────────────────────────────────────────────────────────────┐     ║
║  │  v6.0: 单向流水线                                            │     ║
║  │  P1 → P2 → P3 → P4 (只能向前，不能回头)                     │     ║
║  └──────────────────────────────────────────────────────────────┘     ║
║                              ↓ 升级                                    ║
║  ┌──────────────────────────────────────────────────────────────┐     ║
║  │  v6.1: 可回滚流水线                                          │     ║
║  │  P1 ↔ P2 ↔ P3 ↔ P4 (任意阶段可回退重做)                      │     ║
║  │       ↑                                                    │     ║
║  │  RollbackNet (全链路质量守门人)                              │     ║
║  └──────────────────────────────────────────────────────────────┘     ║
║                                                                        ║
╠══════════════════════════╦════════════════╦═══════════════════════════╣
║        变更项            ║    v6.0         ║        v6.1              ║
╠══════════════════════════╬════════════════╬═══════════════════════════╣
║ 子门控子网络数           ║ 18 (文8+图6+音4) ║ **32** (文14+图10+音8)  ║
║ 专家系统专家数           ║ 8               ║ **24**                   ║
║ 总参数量                 ║ 24B              ║ **32B** (+33%)          ║
║ 流水线方向               ║ 单向(→)          ║ **双向(↔)**             ║
║ 质量检测粒度             ║ 阶段级(LoopGate)  **网络级+阶段级**        ║
║ 回滚能力                 ║ 无               **全链路可回滚**          ║
║ 最大回滚深度             ║ N/A              **3级** (网络/子阶段/阶段)║
║ 状态快照机制             ║ 无               **Checkpoint Buffer**    ║
╚══════════════════════════╩════════════════╩═══════════════════════════╝
```

## D.2 回滚网络 (Rollback Network) — 核心创新

### D.2.1 设计哲学

```
人类思考时的回滚行为:

  "等等，我刚才那步推理好像有问题..."
    → 撤回上一步 → 重新推理 → 得到更好的结论

v6.0 的问题:
  一旦某个网络的输出有瑕疵，这个瑕疵会像滚雪球一样
  被后续所有网络放大，最终导致整个输出偏离。

v6.1 的解法:
  在每个关键节点设置"质检员"，发现次品立即打回重做。
```

### D.2.2 三级回滚体系

```
╔═════════════════════════════════════════════════════════════════════════╗
║                  RollbackNet — 三级回滚体系                              ║
╠═════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  Level 1: 微观回滚 (Network-Level)  ← 最频繁，成本最低                   ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━                    ║
║                                                                          ║
║  检测对象: 单个网络的输出质量                                             ║
║  回滚范围: 仅重新执行该网络（输入不变，换一组权重路径）                    ║
║  典型场景:                                                               ║
║    ├─ SubNet 输出语义偏移 → 回滚该 SubNet                                ║
║    ├─ Expert 输出矛盾 → 回滚该 Expert (换一个专家或调整路由)             ║
║    ├─ MultiGenNet 生成的 token 不连贯 → 回滚该轮生成                     ║
║    └─ AudioOutputNet 韵律异常 → 回滚音频解码                             ║
║                                                                          ║
║  最大重试: 3 次 / 网络                                                   ║
║  触发条件: quality_score < threshold (各网络独立阈值)                    ║
║                                                                          ║
║  ┌──────────┐   不合格   ┌──────────────────┐                           ║
║  │ 前一网络  │ ─────────→ │ 当前网络 (执行)    │                           ║
║  │ 输出 X   │            │ 输出 Y            │                           ║
║  └──────────┘            └────────┬─────────┘                           ║
║                                   │                                      ║
║                          ┌────────▼────────┐                            ║
║                          │ QualityMonitor   │                            ║
║                          │ (质量监控器)      │                            ║
║                          └────────┬────────┘                            ║
║                                   │                                      ║
║                    ┌──────────────┼──────────────┐                       ║
║                    ▼ PASS         ▼ FAIL          │                       ║
║               (quality≥0.8)  (quality<0.8)       │                       ║
║                    │              │              │                       ║
║                    ▼              ├→ 重试(最多3次)│                       ║
║               送往下一网络      │              │                       ║
║                                  └→ 3次都失败    │                       ║
║                                     │           │                       ║
║                                     ▼           │                       ║
║                              ┌──────────┐       │                       ║
║                              │ 升级到    │       │                       ║
║                              │ L2 回滚!  │       │                       ║
║                              └──────────┘       │                       ║
║                                                  │                       ║
║  Level 2: 中观回滚 (SubPhase-Level)  ← 中等频率                          ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━                        ║
║                                                                          ║
║  检测对象: 一个子阶段的整体输出                                           ║
║  回滚范围: 回到该子阶段的入口，重新执行整个子阶段                          ║
║  典型场景:                                                               ║
║    ├─ 整个"理解阶段"的语义表示不够准确 → 回滚到 MainGate 入口             ║
║    ├─ 专家系统的多轮推理陷入局部最优 → 回滚到 GuideLoopGate 入口          ║
║    ├─ 多轮生成的回复逻辑不自洽 → 回滚到 MultiGenNet 入口                  ║
║    └─ 输出模态之间不一致 → 回滚到 OutputGate 入口                         ║
║                                                                          ║
║  最大重试: 2 次 / 子阶段                                                 ║
║  触发条件: L1连续3次失败 或 阶段级质量评估不通过                           ║
║                                                                          ║
║  Level 3: 宏观回滚 (Phase-Level)  ← 最少用，成本最高                      ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━                          ║
║                                                                          ║
║  检测对象: 整个阶段的最终输出                                              ║
║  回滚范围: 回到上一阶段的出口，重新开始当前阶段                            ║
║  典型场景:                                                               ║
║    ├─ "理解"的东西根本就是错的 → 从头理解                                 ║
║    ├─ "思考"的方向完全跑偏 → 重新思考                                     ║
║    └─ "生成"的回复与原问题无关 → 重新生成                                 ║
║                                                                          ║
║  最大重试: 1 次 / 阶段间跳转                                             ║
║  触发条件: L2连续2次失败 或 终极质量门控不通过                             ║
║                                                                          ║
╚═════════════════════════════════════════════════════════════════════════╝
```

### D.2.3 质量监控器 (QualityMonitor)

```python
class QualityMonitor(nn.Module):
    """
    质量监控器: 检测任意网络/阶段的输出质量

    每个 Monitor 专属于一个被监控目标，学习该目标的"好输出"特征。
    """

    def __init__(self, input_dim, monitor_type='generic'):
        self.monitor_type = monitor_type

        # 通用质量评分头
        self.scorer = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.SiLU(),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.Tanh(),
            nn.Linear(input_dim // 4, 1),  # 输出 0~1 的质量分
        )

        # 问题诊断头 (诊断具体哪里不好)
        self.diagnoser = nn.Linear(input_dim, 5)
        # 0=语义偏移, 1=信息丢失, 2=逻辑矛盾, 3=冗余噪声, 4=格式错误

        # 回滚建议头 (建议怎么修)
        self.advisor = nn.Linear(input_dim, 3)
        # 0=retry_same (重试), 1=retry_different (换路径), 2=escalate (升级回滚)

    def forward(self, output_tensor, reference=None):
        """
        Args:
            output_tensor: 被监控网络的输出 [B, T, D] or [B, D]
            reference: 参考输入 (可选，用于对比检测信息丢失) [B, T_ref, D]
        Returns:
            dict with quality_score, diagnosis, advice, should_rollback
        """
        # 取全局表示用于评分
        if output_tensor.dim() == 3:
            repr = output_tensor.mean(dim=1)  # [B, D]
        else:
            repr = output_tensor

        quality = sigmoid(self.scorer(repr))  # [B, 1] ∈ (0,1)

        diagnosis_probs = softmax(self.diagnoser(repr), dim=-1)
        advice_probs = softmax(self.advisor(repr), dim=-1)

        # 如果有参考输入，额外计算信息保留率
        info_retention = None
        if reference is not None:
            ref_repr = reference.mean(dim=1) if reference.dim() == 3 else reference
            info_retention = cosine_similarity(repr, ref_repr).mean()

        return {
            'quality_score': quality,
            'diagnosis': diagnosis_probs,
            'advice': advice_probs,
            'info_retention': info_retention,
            'should_rollback': (quality < 0.8).any(),
            'detail': {
                'score': quality.item(),
                'primary_issue': ['语义偏移','信息丢失','逻辑矛盾','冗余噪声','格式错误'][
                    diagnosis_probs.argmax(dim=-1).item()
                ],
                'suggested_action': ['重试','换路径','升级回滚'][
                    advice_probs.argmax(dim=-1).item()
                ],
            }
        }


class RollbackManager:
    """
    回滚管理器: 统一管理所有回滚操作

    维护一个 Checkpoint Buffer，保存每个关键节点的状态快照，
    支持快速恢复到任意历史状态。
    """

    def __init__(self, max_checkpoints=64):
        self.checkpoints = {}  # {checkpoint_id: tensor_dict}
        self.max_checkpoints = max_checkpoints
        self.rollback_stats = {
            'L1_retries': 0,    # 微观回滚次数
            'L2_retries': 0,    # 中观回滚次数
            'L3_retries': 0,    # 宏观回滚次数
            'total_rollbacks': 0,
        }

    def save_checkpoint(self, cp_id, **tensors):
        """保存状态快照"""
        # detach + clone 以避免梯度干扰
        self.checkpoints[cp_id] = {
            k: t.detach().clone() for k, v in tensors.items()
        }

        # FIFO: 超出容量时淘汰最旧的
        if len(self.checkpoints) > self.max_checkpoints:
            oldest = min(self.checkpoints.keys())
            del self.checkpoints[oldest]

    def restore(self, cp_id):
        """恢复到指定快照"""
        if cp_id not in self.checkpoints:
            raise ValueError(f"Checkpoint {cp_id} not found")
        return {k: v.clone() for k, v in self.checkpoints[cp_id].items()}

    def execute_rollback(self, level, target_cp, reason):
        """
        执行回滚操作

        Args:
            level: 1/2/3 (微观/中观/宏观)
            target_cp: 要恢复到的 checkpoint ID
            reason: 回滚原因 (for logging)
        """
        restored = self.restore(target_cp)
        self.rollback_stats[f'L{level}_retries'] += 1
        self.rollback_stats['total_rollbacks'] += 1

        return {
            'restored_state': restored,
            'rollback_level': level,
            'reason': reason,
            'stats': dict(self.rollback_stats),
        }
```

### D.2.4 全局回滚拓扑图

```
╔═════════════════════════════════════════════════════════════════════════════╗
║              v6.1 全局回滚拓扑 — 所有可回滚点标注                          ║
╠═════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  CP0 ──→ [RPE] ──→ CP1                                                      ║
║              │                                                                ║
║              ▼                                                                ║
║  CP1 ──→ [MainGate] ──→ CP2                                                  ║
║              │  QM₁ (L1可用)                                                  ║
║              ├────────────────┐                                               ║
║              ▼                ▼                                               ║
║  CP2a ─→ [ImgProc]    CP2b ─→ [TxtProc]    CP2c ─→ [AudProc]                ║
║          │ QM₂              │ QM₃              │ QM₄                         ║
║          ▼                  ▼                  ▼                              ║
║  CP3a ──→ [SubGate_img]  CP3b ──→ [SubGate_txt] CP3c ──→ [SubGate_aud]     ║
║          │ QM₅              │ QM₆              │ QM₇    ← L1回滚点(×32子网) ║
║          ▼                  ▼                  ▼                              ║
║  ┌──────────────── AssociationNet (QM₈) ─────────────────┐                  ║
║  │                    CP4 (L2回滚点: 整个P1前半)           │                  ║
║  └──────────────────────────┬─────────────────────────────┘                  ║
║                             ▼                                                ║
║                    IntegrationNet (QM₉)                                       ║
║                             │                                                ║
║                             ▼                                                ║
║                    SemanticExtractor (QM₁₀)                                   ║
║                             │                                                ║
║                    LoopGate₁ (QM₁₁) ← "OK?"                                 ║
║                    ↻ 循环或通过                                               ║
║                             │                                                ║
║                    ★ CP5 (L2回滚点: 整个P1) ★                                ║
║                             │                                                ║
║  ═══════════════════════════════════════════════════════════════════════      ║
║  ║                    Phase 1 ✅ 完成 → 进入 Phase 2                    ║      ║
║  ═══════════════════════════════════════════════════════════════════════      ║
║                             │                                                ║
║                             ▼                                                ║
║                    GuideLoopGate (QM₁₂)                                      ║
║                             │                                                ║
║  CP6 ───────────→ [ExpertSystem] ←────────────────────────────────           ║
║  ↑                   │                                                     ║
║  │            ┌──────┴──────┬──────┬──────┬── ... ──┬── (24个专家)        ║
║  │            │  Exp1(QM)   │ Exp2  │ Exp3 │        │  Exp24               ║
║  │            │  (L1可用)   │(L1)   │(L1)  │        │  (L1)                ║
║  │            └──────┬──────┴──────┴──────┘        └──┬────                 ║
║  │                   │                                   │                    ║
║  │            Coordinator (QM₁₃)                      │                    ║
║  │                   │ (L1可用)                          │                    ║
║  │                   ▼                                   │                    ║
║  │            Reflector (QM₁₄)                         │                    ║
║  │                   │ (L1可用)                          │                    ║
║  │                   ▼                                   │                    ║
║  │            ★ CP7 (L2回滚点: 整个P2) ★                │                    ║
║  │                   │                                   │                    ║
║  │            GuideLoopGate.evaluate() ◄────────────────┘                    ║
║  │                   │                                                        ║
║  │         ┌─────────┴─────────┐                                               ║
║  │         ▼ continue           ▼ output                                      ║
║  │    (回到 CP6 重来)      (进入 P3)                                         ║
║  │                                                                   ↑         ║
║  └───────────────────────────────────────────────────────────────────────────┘         ║
║                                                                              ║
║  ═══════════════════════════════════════════════════════════════════════        ║
║  ║                    Phase 2 ✅ 完成 → 进入 Phase 3                     ║        ║
║  ═══════════════════════════════════════════════════════════════════════        ║
║                                                                              ║
║  CP8 ──→ [MultiGenNet] (QM₁₅)                                              ║
║              │ (L1可用: 每轮并行生成都可回滚)                                 ║
║              ▼                                                                ║
║         ConsistencyNet (QM₁₆)                                                ║
║              │                                                                ║
║         LoopGate₂ (QM₁₇) ← "完整?"                                          ║
║         ↻ 循环或通过                                                           ║
║              │                                                                ║
║         ★ CP9 (L2回滚点: 整个P3) ★                                           ║
║              │                                                                ║
║  ═══════════════════════════════════════════════════════════════════════       ║
║  ║                    Phase 3 ✅ 完成 → 进入 Phase 4                      ║       ║
║  ═══════════════════════════════════════════════════════════════════════       ║
║                                                                              ║
║  CP10 ─→ [OutputGate] (QM₁₈)                                                ║
║            │                                                                 ║
║            ├────→ TextOutNet (QM₁₉)  (L1可用)                               ║
║            └────→ AudioOutNet (QM₂₀) (L1可用)                               ║
║                    │                                                         ║
║                    ▼                                                         ║
║            SynthesisNet (QM₂₁)                                               ║
║                    │                                                         ║
║            Final Output                                                       ║
║                                                                              ║
║  ★ CP11 (L3回滚点: 可回退到 CP5/CP7/CP9) ★                                   ║
║                                                                              ║
║  图例:                                                                       ║
║    CP  = Checkpoint (状态快照点)                                              ║
║    QM  = QualityMonitor (质量监控器)                                         ║
║    L1  = Level 1 回滚可用 (微观: 单网络)                                     ║
║    L2  = Level 2 回滚可用 (中观: 子阶段)                                     ║
║    L3  = Level 3 回滚可用 (宏观: 跨阶段)                                     ║
║    ↻   = 循环 (LoopGate 控制)                                                ║
║    ↑   = 回滚路径                                                            ║
║                                                                              ║
╚════════════════════════════════════════════════════════════════════════════════╝
```

### D.2.5 回滚决策算法

```python
def rollback_decision_algorithm(output, monitor, checkpoint_mgr, stats):
    """
    回滚决策算法: 决定是否回滚、回滚到哪里、如何回滚

    返回: action ('pass' | 'rollback_L1' | 'rollback_L2' | 'rollback_L3')
    """

    # Step 1: 获取质量评估结果
    result = monitor(output)

    # Step 2: 质量合格直接通过
    if result['quality_score'] >= 0.8:
        return 'pass'

    # Step 3: 获取诊断和建议
    issue = result['detail']['primary_issue']
    suggestion = result['detail']['suggested_action']

    # Step 4: 根据建议和历史决定回滚级别
    consecutive_failures = stats.get('consecutive_L1_fails', 0)

    if suggestion == 'retry_same' and consecutive_failures < 3:
        # 同级重试 (L1): 用相同输入重新跑当前网络
        # 可能触发不同的 dropout / 专家路由
        return 'rollback_L1'

    elif suggestion == 'retry_different':
        # 换路径重试 (L1): 强制更换路由/专家选择
        return 'rollback_L1_force_reroute'

    elif consecutive_failures >= 3 or suggestion == 'escalate':
        # 升级到 L2: 回到子阶段入口
        if stats.get('consecutive_L2_fails', 0) < 2:
            return 'rollback_L2'
        else:
            # L2也连续失败 → 升级到 L3
            return 'rollback_L3'

    else:
        return 'rollback_L1'
```

## D.3 扩展后的组件规模

### D.3.1 子门控系统扩展 (18 → 32 个子网络)

```
╔═════════════════════════════════════════════════════════════════════════╗
║              v6.1 SubGate 子网络 — 32个细分领域                        ║
╠═════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  📝 文本子网络 (14个) — Top-2 激活                                     ║
║  ┌────┬──────────────────────────┬────────┬─────────┐                   ║
║  │ #  │ 名称                     │ 参数量  │ 专长领域│                   ║
║  ├────┼──────────────────────────┼────────┼─────────┤                   ║
║  │ T1 │ ChineseSimpNet          │  ~85M  │ 简体中文 │                   ║
║  │ T2 │ ChineseTradNet          │  ~85M  │ 繁体中文 │                   ║
║  │ T3 │ EnglishNet              │  ~80M  │ 英语    │                   ║
║  │ T4 │ JapaneseNet             │  ~70M  │ 日语    │                   ║
║  │ T5 │ KoreanNet               │  ~65M  │ 韩语    │                   ║
║  │ T6 │ EuropeanLangsNet        │  ~75M  │ 法德西俄等│                  ║
║  │ T7 │ CodePythonNet           │  ~70M  │ Python  │                   ║
║  │ T8 │ CodeGeneralNet          │  ~70M  │ 其他代码 │                   ║
║  │ T9 │ MathFormulaNet          │  ~90M  │ 数学公式 │                   ║
║  │T10 │ LogicReasoningNet       │  ~85M  │ 逻辑推理 │                   ║
║  │T11 │ CreativeWritingNet      │  ~75M  │ 文学创作 │                   ║
║  │T12 │ TechnicalDocNet         │  ~70M  │ 技术文档 │                   ║
║  │T13 │ ConversationalNet       │  ~65M  │ 对话口语 │                   ║
║  │T14 │ GeneralTextNet          │  ~60M  │ 通用兜底 │                   ║
║  ├────┼──────────────────────────┼────────┼─────────┤                   ║
║  │合计│                         │~1050M  │         │                   ║
║  └────┴──────────────────────────┴────────┴─────────┘                   ║
║                                                                        ║
║  🖼️ 图像子网络 (10个) — Top-2 激活                                     ║
║  ┌────┬──────────────────────────┬────────┬─────────┐                   ║
║  │ #  │ 名称                     │ 参数量  │ 专长领域│                   ║
║  ├────┼──────────────────────────┼────────┼─────────┤                   ║
║  │ I1 │ NaturalImageNet         │  ~95M  │ 自然图像 │                   ║
║  │ I2 │ DocumentChartNet        │  ~85M  │ 图表文档 │                   ║
║  │ I3 │ UInterfaceNet           │  ~75M  │ UI/界面  │                   ║
║  │ I4 │ MedicalImagingNet      │  ~90M  │ 医学影像 │                   ║
║  │ I5 │ SatelliteMapNet         │  ~80M  │ 卫星地图 │                   ║
║  │ I6 │ ArtworkStyleNet         │  ~75M  │ 艺术作品 │                   ║
║  │ I7 │ ScreenshotWebNet       │  ~70M  │ 网页截图 │                   ║
║  │ I8 │ HandwritingOCRNet      │  ~80M  │ 手写识别 │                   ║
║  │ I9 │ ScientificFigNet       │  ~85M  │ 科研图表 │                   ║
║  │I10 │ GeneralVisualNet       │  ~65M  │ 通用视觉 │                   ║
║  ├────┼──────────────────────────┼────────┼─────────┤                   ║
║  │合计│                         │~800M   │         │                   ║
║  └────┴──────────────────────────┴────────┴─────────┘                   ║
║                                                                        ║
║  🔊 音频子网络 (8个) — Top-2 激活                                       ║
║  ┌────┬──────────────────────────┬────────┬─────────┐                   ║
║  │ #  │ 名称                     │ 参数量  │ 专长领域│                   ║
║  ├────┼──────────────────────────┼────────┼─────────┤                   ║
║  │ A1 │ SpeechCleanNet          │  ~65M  │ 清晰语音 │                   ║
║  │ A2 │ MusicAudioNet           │  ~75M  │ 音乐音频 │                   ║
║  │ A3 │ NoisyEnvironmentNet     │  ~70M  │ 噪声环境 │                   ║
║  │ A4 │ MultiSpeakerNet         │  ~70M  │ 多人对话 │                   ║
║  │ A5 │ EmotionalToneNet        │  ~60M  │ 情感语调 │                   ║
║  │ A6 │ AccentedSpeechNet      │  ~65M  │ 口音方言 │                   ║
║  │ A7 │ MusicalInstrumentNet   │  ~70M  │ 乐器声音 │                   ║
║  │ A8 │ GeneralAudioNet        │  ~55M  │ 通用音频 │                   ║
║  ├────┼──────────────────────────┼────────┼─────────┤                   ║
║  │合计│                         │~530M   │         │                   ║
║  └────┴──────────────────────────┴────────┴─────────┘                   ║
║                                                                        ║
║  ★ 子网络总计: 32个, 总计 ~2380M 参数                                   ║
║  ★ 每次激活: Top-2 × 平均3种模态 = 6个子网络 ≈ ~450M 活跃               ║
╚═════════════════════════════════════════════════════════════════════════╝
```

### D.3.2 专家系统扩展 (8 → 24 个专家)

```
╔═════════════════════════════════════════════════════════════════════════╗
║              v6.1 ExpertSystem — 24个专家                              ║
╠═════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  🔬 推理类专家 (8个)                                                   ║
║  ┌────┬────────────────────┬────────┬──────────────────────┐           ║
║  │ E1 │ LogicExpert         │ ~350M  │ 形式逻辑、演绎推理     │           ║
║  │ E2 │ CausalExpert        │ ~320M  │ 因果推断、反事实推理   │           ║
║  │ E3 │ AnalogicalExpert    │ ~280M  │ 类比推理、迁移学习     │           ║
║  │ E4 │ AbductiveExpert     │ ~260M  │ 溯因推理、最佳解释     │           ║
║  │ E5 │ TemporalExpert      │ ~280M  │ 时序推理、事件排序     │           ║
║  │ E6 │ SpatialExpert       │ ~270M  │ 空间推理、几何关系     │           ║
║  │ E7 │ CommonsenseExpert   │ ~300M  │ 常识推理、世界知识     │           ║
║  │ E8 │ CounterfactualExpert│ ~250M  │ 反事实思维、"如果...会"│           ║
║  ├────┼────────────────────┼────────┼──────────────────────┤           ║
║  │小计│                    │~2310M  │                      │           ║
║  └────┴────────────────────┴────────┴──────────────────────┘           ║
║                                                                        ║
║  📐 知识类专家 (7个)                                                   ║
║  ┌────┬────────────────────┬────────┬──────────────────────┐           ║
║  │ E9 │ MathExpert          │ ~380M  │ 数学计算、证明生成     │           ║
║  │E10 │ CodeExpert          │ ~340M  │ 代码生成、调试分析     │           ║
║  │E11 │ KnowledgeRetrieval  │ ~280M  │ 知识检索、事实核查     │           ║
║  │E12 │ ScientificExpert    │ ~300M  │ 科学原理、实验设计     │           ║
║  │E13 │ LegalExpert         │ ~260M  │ 法律推理、法规引用     │           ║
║  │E14 │ MedicalExpert       │ ~280M  │ 医学诊断、健康分析     │           ║
║  │E15 │ FinancialExpert     │ ~250M  │ 金融分析、经济预测     │           ║
║  ├────┼────────────────────┼────────┼──────────────────────┤           ║
║  │小计│                    │~2090M  │                      │           ║
║  └────┴────────────────────┴────────┴──────────────────────┘           ║
║                                                                        ║
║  🎨 创造类专家 (5个)                                                   ║
║  ┌────┬────────────────────┬────────┬──────────────────────┐           ║
║  │E16 │ CreativeWritingExp  │ ~280M  │ 创意写作、故事创作     │           ║
║  │E17 │ DesignThinkingExp   │ ~250M  │ 设计思维、方案构思     │           ║
║  │E18 │ BrainstormingExp    │ ~230M  │ 头脑风暴、发散思维     │           ║
║  │E19 │ RolePlayingExp      │ ~220M  │ 角色扮演、视角转换     │           ║
║  │E20 │ MetaphorExpert      │ ~200M  │ 比喻生成、概念映射     │           ║
║  ├────┼────────────────────┼────────┼──────────────────────┤           ║
║  │小计│                    │~1180M  │                      │           ║
║  └────┴────────────────────┴────────┴──────────────────────┘           ║
║                                                                        ║
║  🔍 校验类专家 (4个)                                                   ║
║  ┌────┬────────────────────┬────────┬──────────────────────┐           ║
║  │E21 │ FactCheckExpert     │ ~240M  │ 事实核查、来源验证     │           ║
║  │E22 │ ConsistencyExpert   │ ~230M  │ 一致性检验、矛盾检测   │           ║
║  │E23 │ BiasDetectionExpert │ ~220M  │ 偏见检测、公平性审查   │           ║
║  │E24 │ SafetyReviewExpert  │ ~210M  │ 安全审查、风险预警     │           ║
║  ├────┼────────────────────┼────────┼──────────────────────┤           ║
║  │小计│                    │~900M   │                      │           ║
║  └────┴────────────────────┴────────┴──────────────────────┘           ║
║                                                                        ║
║  ★ 专家总计: 24个, 总计 ~6480M 参数                                     ║
║  ★ 每次激活: Top-4 (从Top-3增加以覆盖更多类型) ≈ ~1200M 活跃            ║
║  ★ 新增特色:                                                          ║
║    - 校验类专家(E21-E24) 作为"反思者"，在Coordinator之后运行             ║
║    - 创造类专家(E16-E20) 支持发散性任务                                 ║
║    - 知识类专家更细分为7个垂直领域                                      ║
╚═════════════════════════════════════════════════════════════════════════╝
```

## D.4 参数量分配: 32B 版本

```
╔═══════════════════════════════════════════════════════════════════════════════╗
║              CrowL v6.1 — 32B 参数量分配明细 (vs v6.0 24B 对比)             ║
╠═════════════════════════════════════╦═══════════╦═══════════╦═════════════╣
║  模块                               ║  v6.0 24B  ║  v6.1 32B  ║  变化         ║
╠═════════════════════════════════════╬═══════════╬═══════════╬═════════════╣
║ 【嵌入 & 编码】 (基本不变)           ║            ║            ║              ║
║   Token Embedding (128K vocab)      ║   512M     ║   512M     ║  -           ║
║   Visual Tokenizer (ViT-H/14)       ║   800M     ║   800M     ║  -           ║
║   Audio Encoder (Conformer)         ║   600M     ║   600M     ║  -           ║
║   Position Encoding (CM-RoPE)       ║   ~0       ║   ~0       ║  -           ║
╠═════════════════════════════════════╬═══════════╬═══════════╬═════════════╣
║ 【第一阶段: 理解】                     ║            ║            ║              ║
║   MainGate (主门控)                  ║    80M     ║    90M     ║  +10M         ║
║   Image Processor (ViT backbone)     ║   450M     ║   480M     ║  +30M         ║
║   Text Processor (Transformer)       ║   380M     ║   420M     ║  +40M         ║
║   Audio Processor (Conformer)        ║   320M     ║   360M     ║  +40M         ║
║   SubGates (32个, 原18个)           ║   240M     ║   400M     ║  +160M        ║
║   SubNetworks (32个, 原18个)        ║  1080M     ║  2380M     ║  +1300M ⭐    ║
║   AssociationNet (全局关联)          ║  1200M     ║  1400M     ║  +200M        ║
║   GateWeightGenerator              ║    30M     ║    35M     ║  +5M          ║
║   IntegrationNet (整合)             ║   480M     ║   550M     ║  +70M         ║
║   SemanticExtractor (语义提取)       ║   520M     ║   600M     ║  +80M         ║
║   LoopGate₁ (语义循环门控)           ║    20M     ║    25M     ║  +5M          ║
╠═════════════════════════════════════╬═══════════╬═══════════╬═════════════╣
║ 【新增】Rollback 系统 (v6.1 核心!)    ║     N/A    ║   850M     ║  +850M ⭐⭐    ║
║   QualityMonitors (21个QM)          ║     -       ║   420M     ║  新增         ║
║   RollbackManager + CheckpointBuf    ║     -       ║   180M     ║  新增         ║
║   Diagnosis & Advisor Heads          ║     -       ║   150M     ║  新增         ║
║   State Recovery Networks            ║     -       ║   100M     ║  新增         ║
╠═════════════════════════════════════╬═══════════╬═══════════╬═════════════╣
║ 【第二阶段: 思考】                     ║            ║            ║              ║
║   GuideLoopGate (循环引导门控)       ║    40M     ║    50M     ║  +10M         ║
║   Expert Pool (24个专家, 原8个)      ║  2150M     ║  6480M     ║  +4330M ⭐⭐   ║
║   Expert Coordinator                 ║   280M     ║   400M     ║  +120M        ║
║   Working Memory                     ║   100M     ║   150M     ║  +50M         ║
║   Expert Reflectors (校验专家集成)   ║     N/A     ║   200M     ║  新增         ║
╠═════════════════════════════════════╬═══════════╬═══════════╬═════════════╣
║ 【第三阶段: 生成】                     ║            ║            ║              ║
║   MultiGenNet (多重生成)             ║   680M     ║   800M     ║  +120M        ║
║   Consistency Network                ║   320M     ║   400M     ║  +80M         ║
║   LoopGate₂ (生成循环门控)           ║    25M     ║    30M     ║  +5M          ║
╠═══════════════════════════════════════╬═══════════╬═══════════╬═════════════╣
║ 【第四阶段: 输出】                     ║            ║            ║              ║
║   OutputGate (输出门控)              ║    35M     ║    45M     ║  +10M         ║
║   TextOutputNet (文本解码)           ║   500M     ║   600M     ║  +100M        ║
║   AudioOutputNet (音频解码)          ║   400M     ║   500M     ║  +100M        ║
║   SynthesisNet (合成)                ║   180M     ║   220M     ║  +40M         ║
╠═══════════════════════════════════════╬═══════════╬═══════════╬═════════════╣
║ 【共享基础设施】                       ║            ║            ║              ║
║   LayerNorm / RMSNorm                ║    ~50M     ║    ~70M    ║  +20M         ║
║   激活函数参数                       ║    ~30M     ║    ~40M    ║  +10M         ║
║   其他辅助模块                       ║   100M     ║   130M     ║  +30M         ║
╠═══════════════════════════════════════╬═══════════╬═══════════╬═════════════╣
║  ★ 总计                             ║ **~24,000M** ║ **~32,180M** ║ **+8.2B**    ║
╚═══════════════════════════════════════╩═══════════╩═════════════╩═════════════╝
```

### 主要增量来源

| 增量模块 | 增加量 | 原因 |
|---------|--------|------|
| SubNetworks 18→32 | +1300M | 14个新子网络 |
| Expert Pool 8→24 | +4330M | 16个新专家 |
| **Rollback 系统 (全新)** | **+850M** | 21个QualityMonitor + 状态管理 |
| 各基础网络扩容 | +~1720M | 为更大容量适配而增厚 |

## D.5 v6.1 训练策略补充

### D.5.1 回滚感知训练

```python
def rollback_aware_training_step(model, batch, optimizer, rollback_mgr):
    """
    v6.1 特有的训练步骤: 包含回滚模拟

    在训练过程中随机注入"故障"输出，迫使模型学会：
      1. 检测低质量输出
      2. 做出正确的回滚决策
      3. 从回滚中恢复并产生更好的结果
    """

    total_loss = 0
    rollback_count = 0

    # 正常前向传播 (可能触发真实回滚)
    output, rollback_log = model.forward_with_rollback(
        batch['input'],
        rollback_mgr=rollback_mgr,
        enable_rollback=True,  # 训练时启用回滚
    )

    # 主任务损失
    task_loss = compute_task_loss(output, batch['target'])
    total_loss += task_loss

    # 回滚相关损失
    if rollback_log['total_rollbacks'] > 0:
        rollback_count = rollback_log['total_rollbacks']

        # 1. 质量检测准确性损失 (QM应该给低分输出打低分)
        qm_accuracy_loss = quality_monitor_accuracy_loss(
            rollback_log['quality_scores'],
            rollback_log['actual_qualities'],  # 由外部oracle提供
        )
        total_loss += 0.3 * qm_accuracy_loss

        # 2. 回滚决策正确性损失 (应该在需要时回滚，不需要时不回滚)
        decision_loss = rollback_decision_correctness_loss(
            rollback_log['decisions_made'],
            rollback_log['optimal_decisions'],
        )
        total_loss += 0.2 * decision_loss

        # 3. 回滚效率损失 (鼓励尽早发现问题，不要拖到最后才回滚)
        efficiency_loss = early_detection_loss(
            rollback_log['detection_positions'],
            rollback_log['error_introduction_positions'],
        )
        total_loss += 0.1 * efficiency_loss

    # 4. 回滚频率正则化 (既不要太频繁也不要完全不回滚)
    target_rollback_rate = 0.08  # 期望约8%的情况触发回滚
    freq_loss = (rollback_count / len(batch['input']) - target_rollback_rate) ** 2
    total_loss += 0.05 * freq_loss

    # 反向传播 + 更新
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    return {
        'loss': total_loss.item(),
        'task_loss': task_loss.item(),
        'rollbacks': rollback_count,
    }
```

### D.5.2 课程式回滚训练 (Curriculum Rollback Training)

```
训练初期 (Epoch 1-10%):
  → 关闭回滚系统，先让模型学好基础能力
  → 目标: 各网络能独立产出高质量输出

训练中期 (Epoch 10-50%):
  → 开启 L1 回滚 (单网络级别)
  → 注入 5% 的人工"故障"
  → 目标: 学会检测和修复单个网络的问题

训练后期 (Epoch 50-80%):
  → 开启 L1 + L2 回滚
  → 注入 10% 故障
  → 目标: 学会子级别的质量控制和恢复

训练末期 (Epoch 80-100%):
  → 开启全部 L1+L2+L3 回滚
  → 注入 15% 故障 (含跨阶段级联故障)
  → 目标: 完整的回滚决策能力
```

## D.6 v6.0 vs v6.1 完整对比

```
╔═════════════════════════════════════════════════════════════════════════╗
║                    CrowL v6.0 vs v6.1 完整对比                         ║
╠═════════════════════════════╦════════════╦════════════╦═══════════════╣
║        维度                ║   v6.0     ║   v6.1     ║     变化         ║
╠═════════════════════════════╬════════════╬════════════╬═══════════════╣
║ 参数量                      ║   24B      ║   32B      ║   +33%         ║
║ 子门控子网络                ║   18个     ║   32个     ║   +78%         ║
║   (文本/图像/音频)           ║  8/6/4    ║ 14/10/8   ║               ║
║ 专家数量                    ║    8个     ║   24个     ║  +200%         ║
║   (推/知/创/校验)           ║  3/3/0/2  ║  8/7/5/4  ║               ║
║ 流水线方向                  ║  单向(→)   ║  双向(↔)   ║  可回滚        ║
║ 质量检测                    ║  LoopGate  ║  21个QM    ║  网络级+阶段级  ║
║ 回滚能力                    ║    无      ║  三级回滚  ║  全新功能      ║
║ Checkpoint机制              ║    无      ║  64个CP    ║  全新功能      ║
║ 活跃参数/次推理             ║  ~8.4B     ║  ~10.2B    ║  +21%(含回滚)  ║
║ 训练数据需求                ║   基准     ║  +15%      ║  回滚模拟数据  ║
║ 推理延迟(简单查询)          ║  ~150ms    ║  ~170ms    ║  +13%(含检测)  ║
║ 推理延迟(复杂查询)          ║  ~1.5s     ║  ~1.8s     ║  +20%(但更高质) ║
║ 输出质量稳定性              ║  基准      ║  显著提升   ║  回滚保障       ║
╚═══════════════════════════════╩════════════╩════════════╩═══════════════╝
```

## D.7 实施路线图更新 (v6.1 增量)

```
v6.1 在 v6.0 基础上的增量开发:

Phase ε′: 回滚系统开发 (与 Phase ε 并行, Week 41-48)
  ├─ Week 41-42: QualityMonitor 框架 + 21个监控器初始化
  ├─ Week 43-44: RollbackManager + Checkpoint Buffer
  ├─ Week 45-46: 三级回滚决策引擎
  ├─ Week 47: 回滚感知训练流程
  └─ Week 48: 端到端回滚测试

Phase ζ′: 扩容部署 (Week 49-52 之后)
  ├─ 子网络 18→32 迁移 + 新增14个子网络预训练
  ├─ 专家 8→24 迁移 + 新增16个专家预训练
  └─ 32B 全量微调 + 回滚联合优化
```

---

> **附录版本**: v1.0 | **基于**: CrowL v6.0 Design v1.1
>
> **状态**: 设计完成，可与 v6.0 同步实施
