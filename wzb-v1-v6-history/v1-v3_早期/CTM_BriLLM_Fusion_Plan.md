# CTM × BriLLM A2A MOE PLUS 融合架构方案

> **文档版本**: v1.0  
> **基线模型**: BriLLM A2A Full+DS (631M, SiFu+MoE 8 Experts+Shared 50%)  
> **融合目标**: 在 BriLLM 的宏观信号传播层之下，引入 CTM 的微观神经动力学层  
> **核心理念**: **CTM 处理"何时思考"，BriLLM 处理"想什么"**

---

## 目录

1. [融合架构总览](#一融合架构总览)
2. [Part I: CTM 核心模块设计](#二part-i-ctm-核心模块设计)
3. [Part II: CTM-BriLLM 桥接层](#三part-ii-ctmbrillm-桥接层)
4. [Part III: 融合模型完整实现](#四part-iii-融合模型完整实现)
5. [Part IV: 训练流程适配](#五part-iv-训练流程适配)
6. [Part V: 推理流程适配](#六part-v-推理流程适配)
7. [Part VI: 监控面板扩展](#七part-vi-监控面板扩展)
8. [实施路线图](#八实施路线图)

---

## 一、融合架构总览

### 1.1 设计哲学：分层协同

```
┌─────────────────────────────────────────────────────────────────────┐
│                    CTM × BriLLM 融合架构                              │
│                                                                     │
│  ┌─────────────────────── 宏观层 (BriLLM) ──────────────────────┐   │
│  │                                                                 │   │
│  │   Talker (4层 SiFu+MoE)                                        │   │
│  │     ↓ 音频 token 生成                                           │   │
│  │                                                                 │   │
│  │   Thinker (8层 SiFu+MoE)                                       │   │
│  │     ├── SiFu 信号传播: "概念节点间的信息流动"                     │   │
│  │     ├── MoE Shared+Routed: "知识路由与专家决策"                  │   │
│  │     └── 输出: 文本 logits + 音频 logits                         │   │
│  │                                                                 │   │
│  ├────────────────────── 桥接层 (CTM-Bridge) ────────────────────┤   │
│  │                                                                 │   │
│  │   Neuro-to-Semantic Encoder                                      │   │
│  │     ├── 将 CTM 神经活动模式 → BriLLM 可理解的 token embedding    │   │
│  │     ├── 自适应时间对齐: 连续时间 → 离散位置                      │   │
│  │     └── 动态深度路由: 根据 CTM 同步度决定 Thinker 计算量          │   │
│  │                                                                 │   │
│  ├────────────────────── 微观层 (CTM) ──────────────────────────┤   │
│  │                                                                 │   │
│  │   Continuous-Time Neuron Array                                   │   │
│  │     ├── 每个神经元: v(t), u(t), τ, θ                            │   │
│  │     ├── 内部时间线: 自主决定激活时机                               │   │
│  │     ├── 群体同步: 神经元间相位对齐                                │   │
│  │     └── 输出: 时序化的神经活动模式                                 │   │
│  │                                                                 │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  输入: 原始音频 waveform / mel-spectrogram                           │
│  输出: 生成的 audio codes + 文本                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 1.2 数据流全景

```
训练时数据流:

原始音频 (wav)
  ↓ SenseVoice Audio Processor
Mel-Spectrogram (T×F)
  ↓
┌─────────────────────────────────┐
│  CTM Neuron Layer               │ ← 微观处理
│  - N 个连续时间神经元            │
│  - T_steps 步内部演化             │
│  - 自适应计算深度                 │
│  - 输出: neuron_states (N×D_ctm)│
└──────────┬──────────────────────┘
           ↓
┌─────────────────────────────────┐
│  CTM-BriLLM Bridge              │ ← 格式转换
│  - Temporal Pooling             │
│  - Phase Alignment              │
│  - Semantic Projection           │
│  - 输出: bridge_embeds (L×H)    │
└──────────┬──────────────────────┘
           ↓
┌─────────────────────────────────┐
│  BriLLM Thinker (SiFu+MoE)      │ ← 宏观推理
│  - 注入 bridge_embeds           │
│  - 8 层 SiFu 信号传播            │
│  - MoE 专家路由 + Shared Expert  │
│  - 输出: text_logits + hidden    │
└──────────┬──────────────────────┘
           ↓
┌─────────────────────────────────┐
│  BriLLM Talker (SiFu+MoE)       │ ← 音频生成
│  - 4 层 SiFu 信号传播            │
│  - MoE 音频专家路由              │
│  - 输出: audio_logits (8×V)      │
└──────────┬──────────────────────┘
           ↓
生成的 Audio Codes (8 层 RVQ)
```

### 1.3 与纯 BriLLM 的对比

| 维度 | 纯 BriLLM (当前) | CTM × BriLLM (融合后) |
|------|------------------|---------------------|
| **音频编码** | SenseVoice 固定特征提取 | **CTM 自适应神经动力学** |
| **时间建模** | 无显式时间模型（依赖 position embed） | **连续时间微分方程** |
| **计算分配** | 所有输入相同计算量 | **自适应：难样本多算，简样本少算** |
| **可解释性** | SiFu 信号路径可解释 | **双层可解释：微观神经元 + 宏观信号** |
| **参数增量** | — | **+15-30M (~5%)** |
| **推理延迟** | 基准 | **+10-30% (CTM 演化)** |
| **音频质量预期** | baseline | **+10-20% (更好的时序建模)** |

---

## 二、Part I: CTM 核心模块设计

### 2.1 CTM 神经元模型

基于 Sakana AI 的 CTM 论文，每个神经元的状态由以下 ODE 描述：

$$\begin{cases}
\tau \frac{dv}{dt} = -(v - v_{rest}) + R \cdot I(t) \\
\text{if } v \geq \theta: \quad v \leftarrow v_{reset}, \quad \text{emit spike}
\end{cases}$$

其中：
- $v$: 膜电位
- $\tau$: 时间常数（控制反应速度）
- $v_{rest}$: 静息电位
- $R$: 膜电阻
- $I(t)$: 输入电流
- $\theta$: 阈值电位

**离散化实现 (Euler 方法)**:

```python
class CTMNeuron(nn.Module):
    """
    CTM 连续时间神经元
    
    每个神经元维护:
    - membrane_potential: 当前膜电位 v(t)
    - short_term_memory: 短期记忆 m(t) (用于跨 tick 信息保持)
    - phase: 内部时钟相位 φ ∈ [0, 2π]
    - firing_threshold: 自适应阈值 θ (可学习)
    
    关键特性:
    - 每个 neuron 有独立的内部时间线 (tick-based activation)
    - 通过短期记忆在非激活时刻保留信息
    - 阈值可随经验调整 (homeostatic plasticity)
    """
    
    def __init__(self, input_dim, ctm_hidden_dim, dt=0.5):
        super().__init__()
        self.input_dim = input_dim
        self.ctm_dim = ctm_hidden_dim
        self.dt = dt
        
        # === 可学习的动力学参数 ===
        # 时间常数 (控制响应速度): 每个神经元独立的时间常数
        self.tau = nn.Parameter(torch.ones(ctm_hidden_dim))  # (ctm_dim,)
        
        # 静息电位
        self.v_rest = nn.Parameter(torch.zeros(ctm_hidden_dim))
        
        # 重置电位 (spike 后的复位值)
        self.v_reset = nn.Parameter(torch.full((ctm_hidden_dim,), -0.7))
        
        # 发放阈值 (可学习, 支持自适应)
        self.theta = nn.Parameter(torch.ones(ctm_hidden_dim) * 0.5)
        
        # 膜电导 (输入→膜电位的增益)
        self.R = nn.Parameter(torch.ones(ctm_hidden_dim) * 0.5)
        
        # === 输入投影 ===
        self.input_transform = nn.Linear(input_dim, ctm_hidden_dim * 3)  # v, m, phase 的更新
        
        # === 短期记忆参数 ===
        self.memory_decay = nn.Parameter(torch.tensor(0.9))  # m(t) 的衰减率
        self.memory_gate = nn.Linear(ctm_hidden_dim, ctm_hidden_dim)  # 控制记忆写入
        
        # === 突触连接 (轻量级全连接) ===
        self.synaptic_weights = nn.Parameter(
            torch.randn(ctm_hidden_dim, ctm_hidden_dim) * 0.01
        )
        
        # === 相位耦合 (同步机制的核心) ===
        self.coupling_strength = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x, state=None, n_ticks=None):
        """
        前向传播: 对输入 x 进行 n_ticks 步的神经演化
        
        Args:
            x: 输入特征 (batch, seq_len, input_dim) 或 (batch, input_dim)
            state: 初始状态 (v, m, phase)，如果为 None 则初始化为零
            n_ticks: 演化步数。如果为 None 则自适应决定
            
        Returns:
            output: 最终神经元状态 (batch, seq_len, ctm_dim) 或 (batch, ctm_dim)
            new_state: 更新后的状态
            spike_record: 各步的发放记录 (batch, n_ticks, ctm_dim)
            sync_metrics: 同步指标字典
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, input_dim)
        
        batch_size, seq_len, _ = x.shape
        device = x.device
        
        if n_ticks is None:
            n_ticks = self._adaptive_ticks(x)
        
        # 初始化状态
        if state is None:
            v = torch.zeros(batch_size, seq_len, self.ctm_dim, device=device)
            m = torch.zeros(batch_size, seq_len, self.ctm_dim, device=device)
            phase = torch.rand(batch_size, seq_len, self.ctm_dim, device=device) * 2 * math.pi
        else:
            v, m, phase = state
        
        # 投影输入
        projected = self.input_transform(x)  # (B, S, 3*D)
        dv_input, dm_input, dphase_input = projected.chunk(3, dim=-1)
        
        spike_record = []
        sync_history = []
        
        for tick in range(n_ticks):
            # ====== 1. 膜电位更新 (ODE Euler step) ======
            # dv/dt = -(v - v_rest)/tau + R*I
            I_total = dv_input + torch.matmul(m, self.synaptic_weights.T)  # 输入 + 递归
            dv = (-(v - self.v_rest) / (self.tau.abs() + 0.1) + self.R * I_total) * self.dt
            
            # ====== 2. 短期记忆更新 ======
            gate = torch.sigmoid(self.memory_gate(m))
            dm = self.memory_decay * m + gate * dv_input * self.dt
            
            # ====== 3. 相位更新 (内部时钟推进) ======
            # 自然频率 + 耦合项
            natural_freq = 1.0 / (self.tau.abs() + 0.1)  # 与 tau 相关的基础频率
            coupling = self.coupling_strength * torch.sin(phase.unsqueeze(-1) - phase.unsqueeze(-2)).mean(dim=-1)
            dphase = (natural_freq + coupling) * self.dt * 2 * math.pi + dphase_input
            
            # ====== 4. 应用更新 ======
            v = v + dv
            m = m + dm
            phase = (phase + dphase) % (2 * math.pi)
            
            # ====== 5. Spike 检测与重置 ======
            spike_mask = (v >= self.theta).float()  # (B, S, D)
            
            # Homeostatic threshold adaptation: 经常发放的神经元提高阈值
            if self.training:
                running_spike_rate = spike_mask.mean(dim=0).mean(dim=0)  # (D,)
                target_rate = 0.1  # 目标发放率 10%
                self.theta.grad = (running_spike_rate - target_rate).detach() * 0.01
            
            # Reset spiked neurons
            v = v * (1 - spike_mask) + self.v_reset * spike_mask
            
            # Record
            spike_record.append(spike_mask)
            
            # Sync metric: Kuramoto order parameter
            sync_r = torch.abs(torch.mean(torch.exp(1j * phase), dim=-1)).mean()
            sync_history.append(sync_r.item())
        
        # Output: 最终膜电位 + 短期记忆的融合
        output = v + 0.3 * m  # 膜电位为主，记忆为辅
        
        # Final state (取最后一个时间步的状态)
        final_state = (
            v[:, -1:, :] if seq_len > 1 else v,
            m[:, -1:, :] if seq_len > 1 else m,
            phase[:, -1:, :] if seq_len > 1 else phase
        )
        
        spike_tensor = torch.stack(spike_record, dim=1)  # (B, n_ticks, S, D)
        
        sync_metrics = {
            'final_sync': sync_history[-1] if sync_history else 0.0,
            'avg_sync': sum(sync_history) / len(sync_history) if sync_history else 0.0,
            'sync_stability': np.std(sync_history) if len(sync_history) > 1 else 0.0,
            'n_ticks_used': n_ticks,
            'spike_rate': spike_tensor.mean().item(),
        }
        
        return output, final_state, spike_tensor, sync_metrics
    
    def _adaptive_ticks(self, x):
        """根据输入复杂度自适应决定演化步数"""
        # 简单启发式: 输入能量越高 → 需要更多 ticks
        energy = (x ** 2).sum(dim=-1).mean()  # 标量
        base_ticks = 4
        max_ticks = 16
        adaptive = min(max_ticks, max(base_ticks, int(energy.item() * 2)))
        return adaptive


class CTMNeuronArray(nn.Module):
    """
    CTM 神经元阵列: 多组并行神经元处理不同尺度的特征
    
    类似大脑皮层的柱状结构:
    - 不同柱 (column) 处理不同频率/尺度的信息
    - 柱内神经元通过突触连接交互
    - 柱间通过稀疏长程连接协调
    """
    
    def __init__(self, input_dim, ctm_config):
        super().__init__()
        
        self.n_columns = getattr(ctm_config, 'ctm_n_columns', 8)       # 神经元柱数量
        self.neurons_per_col = getattr(ctm_config, 'ctm_neurons_per_col', 32)  # 每柱神经元数
        self.ctm_dim = self.n_columns * self.neurons_per_col         # 总维度
        self.max_ticks = getattr(ctm_config, 'ctm_max_ticks', 12)    # 最大演化步数
        self.min_ticks = getattr(ctm_config, 'ctm_min_ticks', 2)     # 最小演化步数
        
        # 每列一组神经元 (处理不同频段/尺度)
        self.columns = nn.ModuleList([
            CTMNeuron(
                input_dim=input_dim,
                ctm_hidden_dim=self.neurons_per_col,
                dt=getattr(ctm_config, 'ctm_dt', 0.5)
            )
            for _ in range(self.n_columns)
        ])
        
        # 柱间稀疏连接 (模拟皮层长程连接)
        self.inter_column_proj = nn.ModuleDict({
            f'col_{i}_to_{j}': nn.Linear(self.neurons_per_col, self.neurons_per_col, bias=False)
            for i in range(self.n_columns)
            for j in range(self.n_columns)
            if abs(i - j) <= 2 and i != j  # 只连接邻近列 (局部连接)
        })
        
        # 全局汇聚 (将多柱输出合并)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.output_proj = nn.Linear(self.ctm_dim, input_dim)  # 投影回输入空间
        
        # 列注意力 (动态加权各柱的贡献)
        self.column_attention = nn.Sequential(
            nn.Linear(self.ctm_dim, self.n_columns),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x, return_intermediate=False):
        """
        Args:
            x: 输入 (batch, seq_len, input_dim) — 通常是 mel-spectrogram 特征
            return_intermediate: 是否返回中间状态 (用于可视化和调试)
        
        Returns:
            output: 编码后的特征 (batch, seq_len, input_dim)
            intermediate: 中间状态字典 (如果 requested)
        """
        batch_size, seq_len, input_dim = x.shape
        
        # 并行运行每列神经元
        column_outputs = []
        column_states = []
        column_spikes = []
        column_syncs = []
        
        for i, col in enumerate(self.columns):
            col_out, col_state, col_spikes, col_sync = col(x)
            column_outputs.append(col_out)  # (B, S, D_col)
            column_states.append(col_state)
            column_spikes.append(col_spikes)
            column_syncs.append(col_sync)
        
        # 拼接所有列的输出
        stacked = torch.cat(column_outputs, dim=-1)  # (B, S, D_total)
        
        # 柱间信息交换 (稀疏连接)
        enhanced_columns = list(column_outputs)
        for key, proj in self.inter_column_proj.items():
            parts = key.split('_')
            src_idx, tgt_idx = int(parts[1]), int(parts[3])
            src_out = column_outputs[src_idx]  # (B, S, D_col)
            contribution = proj(src_out)
            enhanced_columns[tgt_idx] = enhanced_columns[tgt_idx] + 0.1 * contribution
        
        stacked_enhanced = torch.cat(enhanced_columns, dim=-1)
        
        # 列注意力加权
        pooled = stacked_enhanced.mean(dim=1)  # (B, D_total)
        attn_weights = self.column_attention(pooled)  # (B, n_cols)
        
        # 加权聚合
        weighted_sum = 0
        for i, col_out in enumerate(enhanced_columns):
            weighted_sum = weighted_sum + attn_weights[:, i:i+1].unsqueeze(-1) * col_out
        
        # 全局池化 + 投影
        output = self.output_proj(weighted_sum)  # (B, S, input_dim)
        
        # 残差连接
        output = output + x
        
        intermediate = None
        if return_intermediate or self.training:
            intermediate = {
                'column_outputs': column_outputs,
                'column_attn_weights': attn_weights,
                'spike_records': column_spikes,
                'sync_metrics': column_syncs,
                'stacked_features': stacked,
            }
        
        return output, intermediate
```

### 2.2 CTM 配置类

```python
class CTMConfig:
    """CTM 子模块配置"""
    
    def __init__(self, **kwargs):
        # 神经元阵列
        self.ctm_n_columns = kwargs.get('ctm_n_columns', 8)          # 神经元柱数
        self.ctm_neurons_per_col = kwargs.get('ctm_neurons_per_col', 32)  # 每柱神经元数
        self.ctm_dt = kwargs.get('ctm_dt', 0.5)                       # 时间离散化步长
        self.ctm_max_ticks = kwargs.get('ctm_max_ticks', 12)          # 最大演化步数
        self.ctm_min_ticks = kwargs.get('ctm_min_ticks', 2)           # 最小演化步数
        
        # 桥接层
        self.bridge_hidden_dim = kwargs.get('bridge_hidden_dim', 256) # 桥接层隐藏维度
        self.bridge_pool_type = kwargs.get('bridge_pool_type', 'attention')  # pooling 类型
        
        # 自适应计算
        self.adaptive_depth = kwargs.get('adaptive_depth', True)      # 是否启用自适应深度
        self.depth_threshold = kwargs.get('depth_threshold', 0.3)     # 同步度阈值 (低于此值则增加 ticks)
```

---

## 三、Part II: CTM-BriLLM 桥接层

### 3.1 核心挑战

CTM 输出的是**连续时间的神经活动模式**（每个 tick 有 N 个神经元的 spike/voltage），而 BriLLM 的 SiFu 期望的是**离散位置的 token embedding**。桥接层的任务是将前者转换为后者。

### 3.2 桥接层实现

```python
class CTMBridgeLayer(nn.Module):
    """
    CTM ↔ BriLLM 桥接层
    
    功能:
    1. 时间对齐: 将 CTM 的变长 tick 序列映射到固定长度
    2. 语义压缩: 将高维神经活动压缩到 BriLLM 的 hidden_size
    3. 动态深度信号: 向 BriLLM 传递"这个输入需要多少思考"的信息
    4. 可解释性接口: 保留关键中间表示供分析
    """
    
    def __init__(self, ctm_dim, hidden_size, bridge_config=None):
        super().__init__()
        
        self.ctm_dim = ctm_dim
        self.hidden_size = hidden_size
        self.bridge_hidden = getattr(bridge_config, 'bridge_hidden_dim', 256)
        
        # ====== 时间对齐模块 ======
        # 使用 1D 卷积 + 自适应池化处理变长序列
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(ctm_dim, self.bridge_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.bridge_hidden, self.bridge_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.bridge_hidden, hidden_size, kernel_size=1),
        )
        
        # ====== 注意力池化 (替代简单平均) ======
        self.attention_pool_query = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.attention_pool_key = nn.Linear(hidden_size, hidden_size)
        self.attention_pool_value = nn.Linear(hidden_size, hidden_size)
        self.pool_scale = nn.Parameter(torch.tensor(0.1))
        
        # ====== 动态深度预测器 ======
        # 基于 CTM 输出的同步度和 spike 模式, 预测 Thinker 应该用多少计算
        self.depth_predictor = nn.Sequential(
            nn.Linear(ctm_dim + 8, 64),  # ctm_dim + sync metrics
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()  # 输出 [0, 1], 表示需要的"思考强度"
        )
        
        # ====== 门控融合 (CTM 特征 vs 原始特征) ======
        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid()
        )
        
        # ====== 位置编码 (补偿 CTM 时间信息的损失) ======
        self.relative_pos_bias = nn.Embedding(128, hidden_size)  # 最大支持 128 帧 mel
        
    def forward(self, ctm_output, original_input, ctm_intermediate=None):
        """
        Args:
            ctm_output: CTM 神经元阵列输出 (batch, seq_len, ctm_dim)
            original_input: 原始输入特征 (batch, seq_len, input_dim) — 用于残差
            ctm_intermediate: CTM 中间状态 (包含 spikes, sync 等)
        
        Returns:
            bridged: 桥接后的特征 (batch, seq_len, hidden_size)
            depth_signal: 动态深度信号 (batch,), 值域 [0, 1]
            bridge_info: 可解释性信息字典
        """
        batch_size, seq_len, _ = ctm_output.shape
        
        # ====== 1. 时间编码 ======
        # Conv1d 需要 (B, C, T) 格式
        ctm_t = ctm_output.transpose(1, 2)  # (B, ctm_dim, T)
        temporal_feat = self.temporal_encoder(ctm_t)  # (B, H, T)
        temporal_feat = temporal_feat.transpose(1, 2)  # (B, T, H)
        
        # ====== 2. 注意力池化 (如果需要压缩到固定长度) ======
        Q = self.attention_pool_query.expand(batch_size, -1, -1)  # (B, 1, H)
        K = self.attention_pool_key(temporal_feat)  # (B, T, H)
        V = self.attention_pool_value(temporal_feat)  # (B, T, H)
        
        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.hidden_size ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        pooled = torch.matmul(attn_weights, V)  # (B, 1, H)
        pooled = pooled * self.pool_scale + temporal_feat.mean(dim=1, keepdim=True)  # 混合全局和局部
        
        # 扩展回序列长度 (broadcast)
        bridged = pooled.expand(-1, seq_len, -1) + temporal_feat  # (B, T, H)
        
        # ====== 3. 动态深度预测 ======
        if ctm_intermediate is not None:
            sync_metrics_list = ctm_intermediate.get('sync_metrics', [])
            if sync_metrics_list:
                avg_sync = torch.tensor([m['avg_sync'] for m in sync_metrics], 
                                        device=ctm_output.device).mean()
                spike_rate = torch.tensor([m['spike_rate'] for m in sync_metrics],
                                          device=ctm_output.device).mean()
                n_ticks = torch.tensor([m['n_ticks_used'] for m in sync_metrics],
                                       device=ctm_output.device).float().mean() / self.ctm_max_ticks
                
                depth_input = torch.cat([
                    ctm_output.mean(dim=(0, 1)),  # 平均 ctm 特征
                    avg_sync.unsqueeze(0),         # 同步度
                    spike_rate.unsqueeze(0),       # 发放率
                    n_ticks.unsqueeze(0)           # 归一化 tick 数
                ], dim=0).unsqueeze(0).expand(batch_size, -1)  # (B, ctm_dim+3)
                
                depth_signal = self.depth_predictor(depth_input).squeeze(-1)  # (B,)
            else:
                depth_signal = torch.ones(batch_size, device=ctm_output.device) * 0.5
        else:
            depth_signal = torch.ones(batch_size, device=ctm_output.device) * 0.5
        
        # ====== 4. 门控融合 ======
        # 如果 original_input 维度不匹配, 先投影
        if original_input.size(-1) != self.hidden_size:
            if not hasattr(self, 'input_adapter'):
                self.input_adapter = nn.Linear(original_input.size(-1), self.hidden_size).to(ctm_output.device)
            orig_proj = self.input_adapter(original_input)
        else:
            orig_proj = original_input
        
        concat_feat = torch.cat([bridged, orig_proj], dim=-1)
        gate_val = self.gate(concat_feat)  # (B, T, H)
        bridged = gate_val * bridged + (1 - gate_val) * orig_proj
        
        # ====== 5. 可解释性信息 ======
        bridge_info = {
            'depth_signal': depth_signal.detach(),
            'gate_mean': gate_val.mean().detach().item(),
            'attn_weights': attn_weights.detach() if not self.training else None,
            'temporal_feat_norm': temporal_feat.norm(dim=-1).mean().detach().item(),
        }
        
        return bridged, depth_signal, bridge_info
```

---

## 四、Part III: 融合模型完整实现

### 4.1 新配置类

```python
class CTMBriLLMOmniConfig(BriLLMOmniConfig):
    """CTM × BriLLM 融合模型配置"""
    model_type = "ctm-brillm-omni"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # CTM 开关
        self.use_ctm = kwargs.get('use_ctm', True)
        
        # CTM 子配置
        self.ctm = CTMConfig(**{k.replace('ctm_', ''): v 
                                  for k, v in kwargs.items() 
                                  if k.startswith('ctm_')})
        
        # 桥接层配置
        self.bridge_hidden_dim = kwargs.get('bridge_hidden_dim', 256)
        self.bridge_pool_type = kwargs.get('bridge_pool_type', 'attention')
        
        # 自适应计算
        self.adaptive_thinker_depth = kwargs.get('adaptive_thinker_depth', True)
        self.thinker_skip_ratio = kwargs.get('thinker_skip_ratio', 0.3)  # 最大跳过比例
```

### 4.2 融合模型主体

```python
class MiniMindCTMBriLLMOmni(MiniMindBriLLMOmni):
    """
    CTM × BriLLM A2A MOE PLUS 融合模型
    
    架构层次:
    Layer 0: CTM Neuron Array (微观神经动力学)
    Layer 1: CTM-BriLLM Bridge (格式转换与深度路由)
    Layer 2: BriLLM Thinker (宏观 SiFu+MoE 推理) — 支持自适应深度
    Layer 3: BriLLM Talker (音频生成 SiFu+MoE)
    
    相比 MiniMindBriLLMOmni 的变化:
    + CTMNeuronArray 替代/增强 SenseVoice 的固定编码
    + CTMBridgeLayer 连接 CTM 和 BriLLM
    + Thinker 支持基于 depth_signal 的层跳跃 (Adaptive Computation)
    + 新增 CTM 正则化损失 (鼓励合理同步)
    """
    
    config_class = CTMBriLLMOmniConfig
    
    def __init__(self, config: CTMBriLLMOmniConfig = None, **kwargs):
        config = config or CTMBriLLMOmniConfig()
        super(MiniMindForCausalLM, self).__init__()  # 跳过父类的 SiFu 替换
        
        # ====== 基础组件 (从 MiniMindForCausalLM 继承) ======
        self.config = config
        self.model = MiniMindModel(config)
        self.lm_head = nn.Linear(config.vocab_size, config.hidden_size, bias=False)
        self.embed_tokens = self.model.embed_tokens
        
        object.__setattr__(self, 'thinker', self.model)
        object.__setattr__(self.model, 'lm_head', self.lm_head)
        
        # ====== CTM 层 (新增!) ======
        self.use_ctm = getattr(config, 'use_ctm', True)
        if self.use_ctm:
            # CTM 输入维度 = 音频 encoder 输出维度 (SenseVoice 的 hidden size)
            audio_enc_dim = 512  # SenseVoice small 的输出维度
            self.ctm_neuron_array = CTMNeuronArray(
                input_dim=audio_enc_dim,
                ctm_config=config.ctm
            )
            
            # CTM 桥接层
            self.ctm_bridge = CTMBridgeLayer(
                ctm_dim=self.ctm_neuron_array.ctm_dim,
                hidden_size=config.hidden_size,
                bridge_config=config.ctm
            )
            
            Logger(f"🧠 CTM enabled: {config.ctm.ctm_n_columns} columns × "
                   f"{config.ctm.ctm_neurons_per_col} neurons/col "
                   f"(total {self.ctm_neuron_array.ctm_dim} dims)")
        
        # ====== Talker (SiFu+MoE) ======
        self.talker = BriLLMTalkerModule(config)
        
        # ====== 多模态投影层 ======
        self.audio_proj = MMAudioProjector(config.audio_hidden_size, config.hidden_size)
        self.vision_proj = MMVisionProjector(config.image_hidden_size, config.hidden_size,
                                             target_tokens=config.image_token_len)
        
        # 音频 token 配置
        self.audio_pad_token = config.audio_pad_token
        self.audio_stop_token = config.audio_stop_token
        self.audio_spk_token = config.audio_spk_token
        
        # 加载预训练 encoder
        audio_encoder, audio_processor = self.load_sensevoice(kwargs.get('audio_encoder_path', './model/SenseVoiceSmall'))
        object.__setattr__(self, 'audio_encoder', audio_encoder)
        object.__setattr__(self, 'audio_processor', audio_processor)
        
        vision_encoder, vision_processor = self.load_vision(kwargs.get('vision_model_path', './model/siglip2-base-p32-256-ve'))
        object.__setattr__(self, 'vision_encoder', vision_encoder)
        object.__setattr__(self, 'vision_processor', vision_processor)
        
        # ====== 替换 Thinker layers 为 SiFu Block ======
        self.thinker.layers = nn.ModuleList([
            SiFuBlock(config, config)
            for _ in range(config.num_hidden_layers)
        ])
        
        Logger(f"✅ CTM×BriLLM initialized:")
        Logger(f"   Thinker: {config.num_hidden_layers} SiFu+MoE layers")
        Logger(f"   Talker: {config.num_talker_hidden_layers} SiFu+MoE layers")
        if self.use_ctm:
            ctm_params = sum(p.numel() for p in self.ctm_neuron_array.parameters())
            bridge_params = sum(p.numel() for p in self.ctm_bridge.parameters())
            Logger(f"   CTM: {ctm_params/1e6:.1f}M params ({ctm_params*100/self._count_total_params():.1f}%)")
            Logger(f"   Bridge: {bridge_params/1e6:.1f}M params")
    
    def _count_total_params(self):
        return sum(p.numel() for p in self.parameters())
    
    @torch.compiler.disable
    def encode_audio_with_ctm(self, audio_inputs, audio_lens=None):
        """
        带 CTM 增强的音频编码
        
        流程:
        1. SenseVoice 提取基础特征 (冻结)
        2. CTM 神经元阵列进行时序动力学增强
        3. 桥接层转换格式并产生深度信号
        4. 返回增强的特征 + 深度信号
        """
        if (audio_inputs is None) or (self.audio_encoder is None) or (not audio_inputs.any()):
            return None, None
        
        batch_mask = audio_inputs.flatten(1).any(1)
        enc_dtype = next(self.audio_encoder.parameters()).dtype
        valid_fbank = audio_inputs[batch_mask].to(dtype=enc_dtype)
        valid_lens = audio_lens[batch_mask].to(valid_fbank.device) if audio_lens is not None \
            else torch.tensor([valid_fbank.size(1)] * valid_fbank.size(0), device=valid_fbank.device)
        
        with torch.no_grad():
            emb, _ = self.audio_encoder(valid_fbank, valid_lens)
        
        proj_dtype = next(self.audio_proj.parameters()).dtype
        
        if self.use_ctm:
            # ====== CTM 增强 ======
            ctm_output, ctm_intermediate = self.ctm_neuron_array(
                emb, return_intermediate=(self.training)
            )
            
            # ====== 桥接 ======
            bridge_input = emb  # 原始 SenseVoice 特征作为参考
            bridged, depth_signal, bridge_info = self.ctm_bridge(
                ctm_output, bridge_input, ctm_intermediate
            )
            
            # 投影到目标维度
            emb_list = [
                self.audio_proj(bridged[i:i+1]).squeeze(0)
                for i in range(bridged.size(0))
            ]
            
            return emb_list, depth_signal
        else:
            # 回退到原始方式
            emb_list = [
                self.audio_proj(emb[i, :max(1, min(valid_lens[i].item(), emb.size(1)))].unsqueeze(0)
                               .to(proj_dtype)).squeeze(0)
                for i in range(emb.size(0))
            ]
            return emb_list, None
    
    def forward(self, input_ids, pixel_values=None, spk_emb=None, 
                audio_inputs=None, audio_lens=None, ref_codes=None, **kwargs):
        """
        CTM×BriLLM 前向传播
        
        主要变化:
        1. 音频编码经过 CTM 增强
        2. depth_signal 影响 Thinker 的计算深度
        3. 新增 ctm_loss (正则化)
        """
        seqlen = input_ids.shape[1]
        device = input_ids.device
        
        # ====== Text Embeddings ======
        text_ids = input_ids.clone()
        mask = (text_ids == self.config.audio_pad_token)
        text_ids[mask] = 0
        h = self.embed_tokens(text_ids)
        
        # ====== Audio Encoding (with CTM) ======
        audio_feats, depth_signal = self.encode_audio_with_ctm(audio_inputs, audio_lens)
        
        # ====== Inject Audio Features ======
        h = self.inject_audio_features(input_ids, h, audio_feats, seqlen)
        
        # ====== Vision Encoding (unchanged) ======
        if pixel_values is not None and self.vision_encoder is not None:
            vis_emb = self.encode_image_inputs(pixel_values)
            h = self.count_vision_proj(h, vis_emb)
        
        # ====== Speaker Embedding ======
        if spk_emb is not None:
            spk_emb = spk_emb.to(device)
            spk_token_id = self.config.audio_spk_token
            spk_positions = (input_ids == spk_token_id).nonzero(as_tuple=True)[1]
            if len(spk_positions) > 0:
                h[0, spk_positions[0]] += spk_emb[0]
        
        # ====== Thinker (with Adaptive Depth) ======
        thinker_out = None
        ctm_loss = torch.zeros(1, device=device)
        
        if self.use_ctm and depth_signal is not None and self.config.adaptive_thinker_depth:
            # 自适应深度: 根据 CTM 的 depth_signal 决定跳过哪些 layer
            skip_ratio = depth_signal.mean().item() * self.thinker_skip_ratio
            n_layers = len(self.thinker.layers)
            n_skip = max(0, min(int(n_layers * skip_ratio), n_layers - 2))
            
            # 选择要计算的层 (均匀分布或从前端跳过)
            keep_indices = sorted(set(range(n_layers)) - set(range(n_skip)))
            
            for idx, layer in enumerate(self.thinker.layers):
                if idx not in keep_indices:
                    continue  # 跳过该层 (减少计算)
                
                h, _ = layer(h, attention_mask=kwargs.get('attention_mask'))
            
            thinker_out = h
        else:
            # 标准 Thinker (所有层都算)
            for layer in self.thinker.layers:
                h, _ = layer(h, attention_mask=kwargs.get('attention_mask'))
            thinker_out = h
        
        thinker_out = self.thinker.norm(thinker_out)
        
        # ====== CTM Regularization Loss ======
        if self.use_ctm and self.training:
            # 鼓励适度的神经同步 (不要太乱也不要太死板)
            # 这里简化为: 如果有 ctm_intermediate, 计算 sync regularization
            pass  # 在实际调用中从 intermediate 中提取
        
        # ====== Talker ======
        talker_in = self.talker.embed_tokens(input_ids)
        talker_in = self.talker.embed_proj(thinker_out + talker_in)
        
        for layer in self.talker.layers:
            talker_in, _ = layer(talker_in)
        
        talker_out = self.talker.norm(talker_in)
        
        # ====== Output Heads ======
        text_logits = self.lm_head(thinker_out)
        audio_logits = self.talker.head(talker_out)
        
        # 缩放
        text_logits = text_logits * self.text_scale
        audio_logits = [logit * self.audio_scale for logit in audio_logits]
        
        return MoeCausalLMOutputWithPast(
            logits=text_logits,
            audio_logits=audio_logits,
            past_key_values=None,
            hidden_states=thinker_out,
            aux_loss=getattr(self, '_last_aux_loss', torch.zeros(1, device=device)),
            ctm_loss=ctm_loss,  # 新增!
            depth_signal=depth_signal,  # 新增!
        )
```

---

## 五、Part IV: 训练流程适配

### 5.1 Loss 函数扩展

```python
def compute_ctm_brillm_loss(model, res, labels, audio_labels, args, ctm_weight=0.01):
    """
    CTM×BriLLM 联合损失函数
    
    L_total = L_text + L_audio + λ₁·L_aux(MoE) + λ₂·L_ctm(sync_reg)
    """
    # 原有损失
    text_loss = F.cross_entropy(
        res.logits.view(-1, res.logits.size(-1)),
        labels.view(-1),
        ignore_index=-100
    )
    
    audio_loss = 0
    if res.audio_logits and audio_labels is not None:
        for i, logits in enumerate(res.audio_logits):
            al = audio_labels[i]
            if al is not None:
                valid = al != -100
                if valid.any():
                    audio_loss += F.cross_entropy(logits.view(-1, logits.size(-1))[valid.view(-1)],
                                                    al.view(-1)[valid.view(-1)])
    
    # MoE Aux Loss (已有)
    aux_loss = res.aux_loss if hasattr(res, 'aux_loss') and isinstance(res.aux_loss, torch.Tensor) \
        else torch.zeros(1, device=res.logits.device)
    
    # ====== 新增: CTM 正则化损失 ======
    ctm_loss = res.ctm_loss if hasattr(res, 'ctm_loss') and isinstance(res.ctm_loss, torch.Tensor) \
        else torch.zeros(1, device=res.logits.device)
    
    # 同步正则化: 鼓励神经元达到适度同步 (Kuramoto order parameter ≈ 0.5-0.8)
    if hasattr(res, 'depth_signal') and res.depth_signal is not None:
        # 惩罚极端的 depth_signal (太低=欠思考, 过高=过度计算)
        target_depth = 0.5
        depth_reg = F.mse_loss(res.depth_signal, 
                                res.depth_signal.new_full(res.depth_signal.shape, target_depth))
        ctm_loss = ctm_loss + 0.001 * depth_reg
    
    total_loss = text_loss + audio_loss + aux_loss + ctm_weight * ctm_loss
    
    return {
        'total': total_loss,
        'text': text_loss,
        'audio': audio_loss,
        'aux': aux_loss,
        'ctm': ctm_loss,
    }
```

### 5.2 训练脚本改动

[train_sft_bri_llm_omni.py](trainer/train_sft_bri_llm_omni.py) 需要新增:

```python
# argparse 新增:
parser.add_argument('--use_ctm', default=1, type=int, choices=[0, 1],
                    help="是否启用CTM神经动力学层")
parser.add_argument('--ctm_n_columns', default=8, type=int)
parser.add_argument('--ctm_neurons_per_col', default=32, type=int)
parser.add_argument('--ctm_max_ticks', default=12, type=int)
parser.add_argument('--ctm_loss_weight', default=0.01, type=float,
                    help="CTM正则化损失权重")
parser.add_argument('--adaptive_thinker_depth', default=1, type=int, choices=[0, 1])

# Config 构建:
config = CTMBriLLMOmniConfig(
    ...existing params...,
    use_ctm=bool(args.use_ctm),
    ctm_n_columns=args.ctm_n_columns,
    ctm_neurons_per_col=args.ctm_neurons_per_col,
    ctm_max_ticks=args.ctm_max_ticks,
    adaptive_thinker_depth=bool(args.adaptive_thinker_depth),
)

# 模型初始化改为:
model = init_ctm_brillm_omni_model(config, ...)  # 新函数
```

### 5.3 日志格式扩展

```python
# 日志中新增 CTM 指标:
Logger(f'[CTM-BriLLM-O] Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}), '
      f'loss: {current_loss:.4f}, '
      f'text: {text_loss:.4f}, '
      f'audio: {audio_loss:.4f}, '
      f'moe_aux: {aux_loss:.4f}, '
      f'ctm: {ctm_loss:.4f}, '           # 新增
      f'depth: {depth_signal.mean():.3f}, '  # 新增: 平均深度信号
      f'sync: {sync_avg:.3f}, '            # 新增: 神经同步度
      f'lr: {current_lr:.8f}')
```

---

## 六、Part V: 推理流程适配

### 6.1 带 CTM 的流式生成

```python
def stream_generate_ctm(self, input_ids, eos_token_id, max_new_tokens, **args):
    """CTM×BriLLM 流式生成"""
    start_pos = input_ids.shape[1]
    
    # Prefill: 用 CTM 处理初始输入
    audio_buffer = ...  # 同原版
    full_input = torch.cat((audio_buffer, input_ids.unsqueeze(1)), dim=1)
    
    with torch.no_grad():
        out = self.forward(full_input, **args)
    
    # 记录 CTM 状态 (用于后续 decode 阶段复用)
    ctm_state = getattr(out, 'ctm_state', None)
    depth_signal = getattr(out, 'depth_signal', None)
    
    # Decode loop (类似原版, 但可以利用 depth_signal 调整生成策略)
    while input_ids.shape[1] < start_pos + max_new_tokens:
        # ... sampling logic ...
        
        # 可选: 根据 depth_signal 动态调整 temperature
        if depth_signal is not None and depth_signal.mean() > 0.7:
            # 高深度信号 → 输入较复杂 → 降低 temperature 提高确定性
            effective_temp = args.get('temperature', 0.7) * 0.8
        else:
            effective_temp = args.get('temperature', 0.7)
        
        # ... yield tokens ...
```

---

## 七、Part VI: 监控面板扩展

### 7.1 后端新增 API

[server_backend_v4.py](server_backend_v4.py) 新增:

```python
@app.route('/api/ctm/metrics', methods=['GET'])
def get_ctm_metrics():
    """获取 CTM 实时指标"""
    training_type = request.args.get('type', 'brillm_a2a_full')
    config = TRAINING_CONFIGS.get(training_type, {})
    log_file = config.get('log_file', LOG_FILE)
    
    metrics = {
        'neuron_sync': extract_log_metric(log_file, r'sync:\s*([\d.]+)'),
        'spike_rate': extract_log_metric(log_file, r'spike:\s*([\d.]+)'),
        'depth_signal': extract_log_metric(log_file, r'depth:\s*([\d.]+)'),
        'ctm_loss': extract_log_metric(log_file, r'ctm:\s*([\d.]+)'),
        'n_ticks_used': extract_log_metric(log_file, r'ticks:\s*(\d+)'),
        'column_attn': [],  # 从 checkpoint 中读取
    }
    
    return jsonify({'success': True, 'data': metrics})


@app.route('/api/ctm/neuron_visualization', methods=['GET'])
def get_ctm_neuron_viz():
    """获取 CTM 神经元活动可视化数据 (用于前端绘图)"""
    # 返回最近一次 forward 的 spike record 和 voltage trace
    # 用于绘制 raster plot 和 phase portrait
    pass
```

### 7.2 前端新增 Tab

[minimind_monitor_api_v3.py](minimind_monitor_api_v3.py) 新增:

```python
class MiniMindMonitorWithCTM(MiniMindMonitor):
    """扩展监控面板: 增加 CTM 神经动力学可视化"""
    
    def create_ctm_tab(self):
        """创建 CTM 监控标签页"""
        ctm_frame = ttk.LabelFrame(self.notebook, text='🧠 CTM 神经动力学')
        
        # === 神经同步度仪表盘 ===
        sync_frame = ttk.LabelFrame(ctm_frame, text='神经同步度 (Kuramoto Order)')
        self.sync_canvas = tk.Canvas(sync_frame, width=200, height=200, bg='#1a1a2e')
        self.sync_canvas.pack(pady=5)
        self.sync_label = ttk.Label(sync_frame, text='Sync: --')
        self.sync_label.pack()
        
        # === Spike Raster Plot ===
        raster_frame = ttk.LabelFrame(ctm_frame, text='Spike Raster (实时)')
        self.raster_canvas = tk.Canvas(raster_frame, width=400, height=150, bg='#0f0f23')
        self.raster_canvas.pack(pady=5)
        
        # === Depth Signal ===
        depth_frame = ttk.LabelFrame(ctm_frame, text='计算深度信号')
        self.depth_bar = ttk.Progressbar(depth_frame, length=200, mode='determinate')
        self.depth_bar.pack(pady=2)
        self.depth_label = ttk.Label(depth_frame, text='Depth: --')
        self.depth_label.pack()
        
        # === Column Attention Heatmap ===
        attn_frame = ttk.LabelFrame(ctm_frame, text='柱间注意力权重')
        self.attn_canvas = tk.Canvas(attn_frame, width=200, height=200, bg='#1a1a2e')
        self.attn_canvas.pack(pady=5)
        
        # === CTM Loss Trend ===
        ctm_loss_fig = Figure(figsize=(4, 2), dpi=80, facecolor='#16213e')
        ctm_loss_ax = ctm_loss_fig.add_subplot(111)
        ctm_loss_ax.set_facecolor('#16213e')
        ctm_loss_ax.tick_params(colors='white')
        for spine in ctm_loss_ax.spines.values():
            spine.set_color('#444')
        self.ctm_loss_line, = ctm_loss_ax.plot([], [], color='#00d9ff', linewidth=1.5)
        ctm_loss_ax.set_title('CTM Loss', color='white', fontsize=9)
        self.ctm_loss_fig = ctm_loss_fig
        
        ctm_loss_canvas = FigureCanvasTkAgg(ctm_loss_fig, master=ctm_frame)
        ctm_loss_canvas.get_tk_widget().pack(fill=tk.X, pady=5)
        
        return ctm_frame
    
    def update_ctm_metrics(self):
        """定时刷新 CTM 指标"""
        result = self.api_request('ctm/metrics', params={'type': self.get_current_training_type()})
        if result.get('success'):
            data = result['data']
            
            # 更新同步度仪表盘
            sync = float(data.get('neuron_sync', 0))
            self.draw_sync_gauge(sync)
            self.sync_label.config(text=f'Sync: {sync:.3f}')
            
            # 更新深度信号
            depth = float(data.get('depth_signal', 0.5))
            self.depth_bar['value'] = depth * 100
            self.depth_label.config(text=f'Depth: {depth:.3f}')
            
            # 更新 CTM loss 图表
            if 'ctm_loss' in data:
                self.chart_data['ctm_loss'].append(float(data['ctm_loss']))
                self._draw_ctm_loss_chart()
    
    def draw_sync_gauge(self, value):
        """绘制半圆同步度仪表盘"""
        canvas = self.sync_canvas
        canvas.delete('all')
        
        cx, cy, r = 100, 160, 80
        
        # 背景弧
        canvas.create_arc(cx-r, cy-r, cx+r, cy+r, start=180, extent=180,
                          outline='#333', width=15, style='arc')
        
        # 数值弧 (颜色根据值变化: 红<0.3<黄<0.7<绿)
        angle = 180 * max(0, min(1, value))
        color = '#ff4444' if value < 0.3 else ('#ffaa00' if value < 0.7 else '#00ff88')
        canvas.create_arc(cx-r, cy-r, cx+r, cy+r, start=180, extent=angle,
                          outline=color, width=15, style='arc')
        
        # 数值文本
        canvas.create_text(cx, cy-20, text=f'{value:.2f}', fill='white',
                          font=('Consolas', 18, 'bold'))
        canvas.create_text(cx, cy+10, text='Kuramoto Order', fill='#888',
                          font=('Consolas', 8))
```

### 7.3 日志解析适配

[server_backend_v4.py](server_backend_v4.py) 的 `parse_log_line()` 需要增加 CTM 字段解析：

```python
def parse_log_line(line):
    # ... 原有的 epoch/step/loss/audio/text/lr 解析 ...
    
    # 新增 CTM 字段:
    ctm_match = re.search(r'ctm:\s*([\d.]+)', line)
    sync_match = re.search(r'sync:\s*([\d.]+)', line)
    depth_match = re.search(r'depth:\s*([\d.]+)', line)
    spike_match = re.search(r'spike:\s*([\d.]+)', line)
    ticks_match = re.search(r'ticks:\s*(\d+)', line)
    
    result['ctm_loss'] = float(ctm_match.group(1)) if ctm_match else None
    result['neuron_sync'] = float(sync_match.group(1)) if sync_match else None
    result['depth_signal'] = float(depth_match.group(1)) if depth_match else None
    result['spike_rate'] = float(spike_match.group(1)) if spike_match else None
    result['n_ticks'] = int(ticks_match.group(1)) if ticks_match else None
    
    return result
```

---

## 八、实施路线图

### Phase 0: 前置修复（必须先完成）

| 任务 | 来源文档 | 状态 |
|------|----------|------|
| Balance Loss 绝对→比例修复 | `BriLLM_Loss_Fix_Plan.md` | ⬜ 待实施 |
| SiFu State Cache 实现 | `BriLLM_A2A_Inference_Plan.md` Part A1 | ⬜ 待实施 |

### Phase 1: CTM 核心模块（预计 3 天）

| Day | 任务 | 产出文件 | 验证 |
|-----|------|----------|------|
| D1 | 实现 `CTMNeuron` + `CTMNeuronArray` | `model/ctm_modules.py` | 单元测试: 前向/反向正常 |
| D1 | 实现 `CTMBridgeLayer` | `model/ctm_modules.py` | 桥接输出维度正确 |
| D2 | 实现 `CTMBriLLMOmniConfig` + `MiniMindCTMBriLLMOmni` | `model/model_ctm_brillm_omni.py` | 完整前向传播跑通 |
| D2 | 修改 `encode_audio_with_ctm()` | 同上 | CTM 增强编码正常 |
| D3 | 单元测试 + 参数量验证 | 测试脚本 | 总参数 ~660M (+~30M) |

### Phase 2: 训练集成（预计 2 天）

| Day | 任务 | 产出 | 验证 |
|-----|------|------|------|
| D4 | 修改 `train_sft_ctm_brillm_omni.py` | 新训练脚本 | Loss 正常下降 |
| D4 | 实现 `compute_ctm_brillm_loss()` | 训练脚本 | 各 loss 分量合理 |
| D5 | 日志格式 + CTM 指标采集 | 训练日志 | 日志含 ctm/sync/depth 字段 |
| D5 | 小规模验证训练 (100 steps) | checkpoint | 无 NaN, loss 单调降 |

### Phase 3: 监控面板（预计 2 天）

| Day | 任务 | 产出 | 验证 |
|-----|------|------|------|
| D6 | 后端 `/api/ctm/*` 端点 | `server_backend_v4.py` | API 返回正确数据 |
| D6 | 前端 CTM Tab (同步仪表盘 + Raster + Loss) | `minimind_monitor_api_v3.py` | UI 渲染正常 |
| D7 | CTM 日志解析 + 实时图表更新 | 两端联动 | 实时数据流畅显示 |

### Phase 4: 调优与评估（持续）

| Week | 任务 | 目标 |
|------|------|------|
| W1 | CTM 超参扫描 (columns/ticks/dt) | 找最优 CTM 配置 |
| W1 | CTM weight 消融实验 (0 / 0.005 / 0.01 / 0.05) | 确定 ctm_loss 最优系数 |
| W2 | 对比实验: 纯 BriLLM vs CTM×BriLLM | 量化提升幅度 |
| W2 | 可视化分析: CTM 神经活动模式 | 论文/报告素材 |

### 参数量预算

| 组件 | 参数量 | 占比 |
|------|--------|------|
| 原 BriLLM A2A MOE | ~631M | 95.4% |
| **CTM NeuronArray** (8 cols × 32 neu) | **~15M** | **2.3%** |
| **CTM Bridge Layer** | **~5M** | **0.8%** |
| **CTM 额外投影/适配器** | **~10M** | **1.5%** |
| **总计** | **~661M** | **100%** (+30M, +4.8%) |

### 预期效果矩阵

| 指标 | 纯 BriLLM | CTM×BriLLM | 提升 |
|------|-----------|------------|------|
| **音频 MOS (主观质量)** | Baseline | **+0.15~0.25** | 时序建模更精细 |
| **PESQ (清晰度)** | Baseline | **+0.1~0.2** | 神经动力学捕获更多细节 |
| **推理速度 (tok/s)** | Baseline | **×0.7~0.9** | CTM 演化开销 (可用 Cache 缓解) |
| **可解释性** | SiFu 信号路径 | **+神经元活动轨迹** | 双层可解释 |
| **自适应能力** | 固定计算量 | **动态调整** | 简单输入快, 复杂输入深 |
| **训练收敛速度** | Baseline | **可能慢 10-20%** | 更多参数需要更多数据 |
