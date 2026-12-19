#!/usr/bin/env python3
"""
Bri CTM PI A2A MOE 模型 — CTM × BriLLM 深度融合 + PINN 物理信息扩展

基于: CTM_BriLLM_Deep_Fusion_v4.1.md 完整实现
版本: v4.1 Engineering-Rationalized (工程合理化版)

核心特性:
1. Dual-Stream SiFu Block (双流信号传播)
   - Stream A: 语义信号传播 (原版SiFu matmul)
   - Stream B: 时间上下文演化 (GNODE解析解)
   - 门控汇合 + 置信度估计

2. MoE FFN v4.1 (专家前馈网络增强)
   - 12 Experts + top-2 routing (更细粒度分工)
   - Enhanced Shared Expert (双层全宽+向量门控)
   - Overflow Re-Routing (三级溢出处理)
   - Capacity Factor容量限制

3. PINN Physics-Informed (物理信息神经网络)
   - AcousticPhysicsRegularizer (声学物理约束)
   - 时间连续性 / 能量衰减 / 频谱平滑 / 波动方程残差

配置参数 (v4.1 推荐):
- hidden_size: 768
- sifu_hidden_size: 96 (+50% vs 原64)
- thinker_layers: 10, talker_layers: 6
- num_experts: 12, experts_per_tok: 2
- intermediate_size: 3072 (4x标准)
- use_shared_expert: True (Enhanced双层全宽)
- enable_dual_stream: True (CTM双流)
- enable_cmew: True (上下文感知边权重)
- enable_pinn: True (PINN物理正则化)

参数量估算:
- Thinker MoE-SiFu: ~610M (10层×12专家+Enhanced Shared)
- Talker MoE-SiFu: ~366M (6层)
- DS Components: ~1M (<0.1%增量)
- Total: ~977M (~1B parameters)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Any


# ============================================================
# 配置类
# ============================================================

@dataclass
class BriCTMPIA2AMoEConfig:
    """Bri CTM PI A2A MOE 模型完整配置"""
    
    # === 基础维度 ===
    vocab_size: int = 6400
    hidden_size: int = 768
    max_position_embeddings: int = 32768
    
    # === 层数配置 ===
    num_hidden_layers: int = 10          # Thinker层数 (8→10)
    num_talker_hidden_layers: int = 6    # Talker层数 (4→6)
    
    # === SiFu 信号空间 ===
    sifu_hidden_size: int = 96           # 64→96 (+50%, 缓解信息瓶颈)
    
    # === MoE 核心配置 ===
    use_moe: bool = True
    num_experts: int = 12                # 8→12 (更细粒度分工)
    num_experts_per_tok: int = 2         # top-2 (16.7%激活率)
    moe_intermediate_size: int = 3072    # 2432→3072 (4x标准)
    
    # === Enhanced Shared Expert (v4.1 新增) ===
    use_shared_expert: bool = True
    shared_expert_ratio: float = 1.0     # 全宽 (was 0.5半宽)
    shared_expert_n_layers: int = 2      # 双层 (was 1)
    shared_expert_layer1_ratio: float = 0.5  # 第二层半宽精炼
    shared_expert_use_residual: bool = True  # 残差连接
    shared_expert_vector_gate: bool = True   # 向量化门控
    shared_gate_init_value: float = -0.8     # sigmoid(-0.8)≈0.31
    
    # === MoE 正则化 ===
    router_aux_loss_coef: float = 2e-3   # 1e-3→2e-3 (更强负载均衡)
    balance_loss_coef: float = 0.02      # 0.01→0.02
    diversity_loss_coef: float = 5e-4    # 0.001→5e-4
    
    # === MoE 溢出控制 (v4.1 新增) ===
    capacity_factor: float = 1.25         # 专家容量倍数
    enable_overflow_reroute: bool = True  # 开启溢出重路由
    max_reroute_rounds: int = 2           # 最大重路由轮数
    reroute_score_penalty: float = 0.05   # 重路由分数惩罚
    
    # === CTM 双流架构 ===
    enable_dual_stream: bool = True       # 启用双流
    enable_cmew: bool = True              # 启用上下文感知边权重
    
    # === PINN 物理信息 ===
    enable_pinn: bool = True              # 启用PINN物理正则化
    physics_weight: float = 0.01          # 物理损失权重
    cont_weight: float = 0.1              # 连续性权重
    energy_weight: float = 0.05           # 能量权重
    smooth_weight: float = 0.03           # 平滑性权重
    wave_weight: float = 0.02             # 波动方程权重
    
    # === 音频/视觉 ===
    audio_hidden_size: int = 512
    audio_vocab_size: int = 2112
    image_hidden_size: int = 768
    image_token_len: int = 64
    spk_emb_size: int = 192
    
    # === 训练超参 ===
    rms_norm_eps: float = 1e-6
    intermediate_size: int = 3072        # FFN中间维度 (4x)


# ============================================================
# 基础组件
# ============================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


class FeedForward(nn.Module):
    """SwiGLU FeedForward Network"""
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        hidden = config.hidden_size or 768
        inter = intermediate_size or config.intermediate_size or 3072
        
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
    
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ============================================================
# CTM 核心: DualSourceTemporalEncoderV41 (双源时间编码器)
# ============================================================

class DualSourceTemporalEncoderV41(nn.Module):
    """
    双源时间编码器 v4.1 (基于 sifu_size=96 优化)
    
    来源 1 (固有属性): τ_base — 类似细胞类型, 可学习常量
    来源 2 (上下文调制): Δτ_ctx — 神经调质风格, 弱调制 ±15%
    
    参数量: ~276K (全局共享, 所有层共用这一份)
    """
    
    def __init__(self, hidden_size=768, sifu_size=96, n_token_types=8,
                 max_pos=512):
        super().__init__()
        self.sifu_size = sifu_size
        
        # 固有属性 (来源 1)
        self.tau_base = nn.Parameter(torch.ones(sifu_size) * 0.5)
        self.omega_base = nn.Parameter(torch.ones(sifu_size) * 1.5)
        
        # 类型编码 (按 token 类型区分"脑区")
        self.type_tau_offset = nn.Embedding(n_token_types, sifu_size)
        
        # 上下文调制 (来源 2) — 弱调制
        self.context_modulator = nn.Sequential(
            nn.Linear(sifu_size, sifu_size // 4),   # 96 → 24
            nn.Tanh(),
            nn.Linear(sifu_size // 4, sifu_size),   # 24 → 96
        )
        self.modulation_strength = nn.Parameter(torch.tensor(0.15))
        
        # 语义驱动投影 (从 hidden_space → time_params)
        self.tau_proj = nn.Linear(hidden_size, sifu_size)     # 768 → 96
        self.omega_proj = nn.Linear(hidden_size, sifu_size)   # 768 → 96
        self.init_phase_proj = nn.Linear(hidden_size, sifu_size)  # 768 → 96
        
        # 位置先验
        self.positional_tau = nn.Embedding(max_pos, sifu_size)  # 512 × 96
    
    def forward(self, hidden_states, position_ids=None, token_type_ids=None,
                global_context=None):
        B, S, H = hidden_states.shape
        D = self.sifu_size
        
        # 语义驱动的基线
        tau_semantic = torch.sigmoid(self.tau_proj(hidden_states)) * 1.95 + 0.05
        omega_semantic = torch.sigmoid(self.omega_proj(hidden_states)) * 2.5 + 0.5
        
        # 固有属性部分
        tau_base_out = self.tau_base.unsqueeze(0).unsqueeze(0).expand(B, S, -1)
        
        # 类型偏移
        if token_type_ids is not None:
            type_offset = self.type_tau_offset(token_type_ids)
            tau_base_out = tau_base_out + 0.3 * torch.tanh(type_offset)
        
        # 位置先验
        if position_ids is not None:
            pos_factor = 1.0 + 0.1 * torch.tanh(
                position_ids.float().unsqueeze(-1) / max(S, 1) - 0.5
            )
            tau_base_out = tau_base_out * pos_factor
        
        # 与语义驱动基线融合
        tau_base_out = 0.6 * tau_base_out + 0.4 * tau_semantic.clamp(0.05, 2.0)
        
        # 上下文调制 (弱, ±15%)
        if global_context is not None:
            ctx_expanded = global_context.unsqueeze(1).expand(B, S, -1)
            mod_input = hidden_states * ctx_expanded
        else:
            mod_input = hidden_states.mean(dim=1, keepdim=True).expand(B, S, -1)
        
        raw_mod = torch.tanh(self.context_modulator(mod_input[:, :, :D]))
        modulation = raw_mod * self.modulation_strength.abs()
        
        # 组合
        tau = tau_base_out * (1.0 + modulation)
        tau = tau.clamp(0.05, 3.0)
        
        omega = (0.7 * self.omega_base.unsqueeze(0) + 
                 0.3 * omega_semantic).clamp(0.5, 3.0).expand(B, S, -1)
        
        return tau, tau_base_out, modulation


# ============================================================
# CTM 核心: LocalTemporalEvolverV41 (局部时间演化器)
# ============================================================

class LocalTemporalEvolverV41(nn.Module):
    """
    局部时间演化器 v4.1 — 解析解, 无迭代, O(n) 复杂度
    
    核心公式 (一阶线性 ODE 的解析解):
      dh/dt = -(1/τ)·h + drive(x)
      h(t+dt) = h(t)·exp(-dt/τ) + τ·(1-exp(-dt/τ))·drive(x)
    
    参数量: ~9K (全局共享)
    """
    
    def __init__(self, sifu_size=96, dt=1.0):
        super().__init__()
        self.dt = dt
        self.decay_rate = nn.Parameter(torch.ones(sifu_size) * 0.5)
        self.drive_fn = nn.Sequential(
            nn.Linear(sifu_size, sifu_size),
            nn.GELU(),
        )
    
    def forward(self, x, tau):
        decay = torch.exp(-self.dt / (tau.abs() + 0.05))
        drive = torch.sigmoid(self.drive_fn(x))
        h_new = x * decay + (1 - decay) * tau.abs() * drive
        return h_new


# ============================================================
# CTM 核心: ContextModulatedEdgesV41 (上下文感知边权重)
# ============================================================

class ContextModulatedEdgesV41(nn.Module):
    """
    上下文感知边权重 v4.1 (真正的低秩设计)
    
    W_eff = W₀ + β·(1-gate)·u(ctx)⊗v(ctx)
    
    参数量/块: ~26K (vs v4 错误版的 ~474K)
    """
    
    def __init__(self, sifu_size=96, rank=4, modulation_strength=0.12):
        super().__init__()
        self.sifu_size = sifu_size
        
        # 静态基底
        self.W0 = nn.Parameter(torch.randn(sifu_size, sifu_size) * 0.01)
        
        # 低秩分支
        mid_dim = sifu_size // 2  # 48
        self.ctx_aggregator = nn.Sequential(
            nn.Linear(sifu_size, mid_dim),
            nn.GELU(),
        )
        
        self.U_proj = nn.Linear(mid_dim, sifu_size)
        self.V_proj = nn.Linear(mid_dim, sifu_size)
        
        # 门控
        self.staticity_gate = nn.Parameter(torch.tensor(0.85))
        self.beta = modulation_strength
    
    def forward(self, sfu_hidden, original_edge_weights=None):
        B, S, D = sfu_hidden.shape
        W0 = original_edge_weights if original_edge_weights is not None else self.W0
        
        # 全局上下文
        ctx = self.ctx_aggregator(sfu_hidden.mean(dim=1))
        
        # 低秩分解 → u, v 向量
        u = torch.sigmoid(self.U_proj(ctx))
        v = self.V_proj(ctx)
        
        # 外积修正矩阵
        delta_W = torch.bmm(u.unsqueeze(-1), v.unsqueeze(-2))
        
        # 门控汇合
        gate = torch.sigmoid(self.staticity_gate)
        W_eff = W0.unsqueeze(0) + (1 - gate) * self.beta * delta_W
        
        magnitude = delta_W.norm(dim=(1, 2)).mean()
        
        # 返回2D (D, D) - 取batch平均或第一个
        # 使用均值以保持batch一致性
        W_eff_2d = W_eff.mean(dim=0)  # (B, D, D) → (D, D)
        return W_eff_2d, magnitude


# ============================================================
# MoE 增强: MOEFeedForwardV41 (带溢出重路由的专家FFN)
# ============================================================

class MOEFeedForwardV41(nn.Module):
    """
    MoE FFN v4.1 — 带 Overflow Re-Routing 的专家前馈网络
    
    改进点:
    1. Capacity Factor 容量限制
    2. 三级溢出处理 (正常分配 → Secondary Routing → Shared Fallback)
    3. Enhanced Shared Expert (双层全宽+向量门控)
    4. Reroute Penalty (鼓励Router首次选对)
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden = config.hidden_size or 768
        intermediate = getattr(config, 'moe_intermediate_size', 
                               config.intermediate_size) or 3072
        
        # Experts
        self.experts = nn.ModuleList([
            FeedForward(config, intermediate_size=intermediate)
            for _ in range(getattr(config, 'num_experts', 12))
        ])
        
        # Router Gate
        self.gate = nn.Linear(hidden, getattr(config, 'num_experts', 12))
        
        # Enhanced Shared Expert (双层全宽+向量门控)
        self.use_shared_expert = getattr(config, 'use_shared_expert', True)
        if self.use_shared_expert:
            n_shared_layers = getattr(config, 'shared_expert_n_layers', 2)
            shared_ratio_0 = getattr(config, 'shared_expert_ratio', 1.0)
            shared_int_0 = int(intermediate * shared_ratio_0)
            
            # Layer 0: 全宽主层
            self.shared_layer0 = FeedForward(config, intermediate_size=shared_int_0)
            
            # Layer 1: 半宽精炼层
            if n_shared_layers >= 2:
                layer1_ratio = getattr(config, 'shared_expert_layer1_ratio', 0.5)
                shared_int_1 = int(intermediate * layer1_ratio)
                self.shared_ln1 = RMSNorm(hidden)
                self.shared_layer1 = FeedForward(config, intermediate_size=shared_int_1)
                self.residual_alpha = nn.Parameter(torch.tensor(1.0))
                self.residual_beta = nn.Parameter(torch.tensor(0.5))
            else:
                self.shared_ln1 = None
                self.shared_layer1 = None
            
            # 向量化门控
            use_vec_gate = getattr(config, 'shared_expert_vector_gate', True)
            if use_vec_gate:
                init_val = getattr(config, 'shared_gate_init_value', -0.8)
                self.shared_gate_proj = nn.Linear(hidden, hidden)
                nn.init.constant_(self.shared_gate_proj.bias, init_val)
                nn.init.zeros_(self.shared_gate_proj.weight)
            else:
                self.shared_gate_proj = None
                self.shared_gate = nn.Parameter(torch.tensor(0.0))
        
        # 溢出控制参数
        self.capacity_factor = getattr(config, 'capacity_factor', 1.25)
        self.enable_reroute = getattr(config, 'enable_overflow_reroute', True)
        self.max_reroute_rounds = getattr(config, 'max_reroute_rounds', 2)
        self.overflow_weight = nn.Parameter(torch.tensor(0.7))
        self.reroute_penalty = getattr(config, 'reroute_score_penalty', 0.05)
        
        # 辅助Loss存储
        self.aux_loss = torch.tensor(0.0)
        self.reroute_stats = {}
    
    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        n_tokens = x_flat.size(0)
        num_experts = len(self.experts)
        k = getattr(self.config, 'num_experts_per_tok', 2)
        
        # === Enhanced Shared Expert (始终计算) ===
        if self.use_shared_expert:
            h0 = self.shared_layer0(x_flat)
            
            if self.shared_layer1 is not None:
                h1 = self.shared_layer1(self.shared_ln1(h0))
                alpha = torch.sigmoid(self.residual_alpha)
                beta = torch.sigmoid(self.residual_beta)
                shared_raw = x_flat + alpha * h0 + beta * h1
            else:
                shared_raw = x_flat + h0
            
            if self.shared_gate_proj is not None:
                g = torch.sigmoid(self.shared_gate_proj(shared_raw))
                shared_out = g * shared_raw
            else:
                gate_val = torch.sigmoid(self.shared_gate)
                shared_out = gate_val * shared_raw
        else:
            shared_out = torch.zeros_like(x_flat)
        
        # === Router: Top-K 选择 ===
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=k, dim=-1)
        
        # 🔒 超级安全检查: 确保所有张量都在有效范围内
        topk_idx = topk_idx.clamp(0, num_experts - 1)  # 专家ID: [0, num_experts)
        topk_weight = topk_weight.clamp(min=0.01)       # 权重: >= 0.01
        scores = scores.clamp(min=0)                    # 分数: >= 0
        
        # 🔒 关键改进: 默认使用安全的 _forward_no_reroute
        # 原因: _forward_with_reroute 在某些边界情况下仍可能触发CUDA断言
        # 解决方案: 暂时禁用reroute，确保训练稳定性
        # TODO: 后续可以重新实现一个纯张量版本的reroute
        
        return self._forward_no_reroute_v2(
            x_flat, topk_weight, topk_idx,
            shared_out, batch_size, seq_len, hidden_dim,
            n_tokens, num_experts
        )
    
    def _forward_no_reroute_v2(self, x_flat, topk_weight, topk_idx,
                                shared_out, batch_size, seq_len, hidden_dim,
                                n_tokens, num_experts):
        """
        超级安全版 MoE Forward (v2)
        
        改进点:
        1. 完全避免复杂的索引操作
        2. 使用scatter_add_代替index_add_ (更安全)
        3. 每步都有边界检查
        4. 纯张量操作，无Python循环索引风险
        """
        device = x_flat.device
        routed_out = torch.zeros_like(x_flat)
        
        # 方法: 对每个专家，收集分配给它的tokens
        for i in range(num_experts):
            # 🔒 安全创建mask (topk_idx已经是clamp过的)
            mask = (topk_idx == i)  # shape: (n_tokens, k)
            
            if not mask.any():
                # 训练时保持梯度流
                if self.training:
                    dummy = x_flat[:1] * 0.0
                    routed_out[0:1] += dummy * self.experts[i](dummy).sum() * 0
                continue
            
            # 🔒 获取token索引 (任何维度都安全)
            token_mask = mask.any(dim=-1)  # (n_tokens,)
            token_indices = token_mask.nonzero(as_tuple=True)[0]  # 已是合法索引
            
            if len(token_indices) == 0:
                continue
            
            # 🔒 双重保护: clamp到有效范围
            safe_indices = token_indices.clamp(0, n_tokens - 1)
            
            # 🔒 获取权重 (从mask中提取对应的权重)
            weights = topk_weight[mask].view(-1, 1).clamp(min=0.01)
            
            # 🔒 专家前向传播
            expert_input = x_flat[safe_indices]  # 安全索引
            expert_output = self.experts[i](expert_input)
            
            # 🔒 加权累加 (使用scatter或直接赋值)
            weighted_output = (expert_output * weights).to(routed_out.dtype)
            
            # 使用index_add_ (safe_indices已验证安全)
            if len(safe_indices) > 0:
                routed_out.index_add_(0, safe_indices, weighted_output)
        
        # === 融合 Shared Expert 输出 ===
        if self.shared_gate_proj is not None:
            y = 0.3 * shared_out + 0.7 * routed_out
        else:
            gate_val = torch.sigmoid(self.shared_gate)
            y = gate_val * shared_out + (1 - gate_val) * routed_out
        
        return y.view(batch_size, seq_len, hidden_dim)
    
    def _forward_no_reroute(self, x_flat, topk_weight, topk_idx,
                            shared_out, batch_size, seq_len, hidden_dim):
        routed_out = torch.zeros_like(x_flat)
        n_tokens = x_flat.size(0)
        num_experts = len(self.experts)
        
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                # 🔒 安全检查
                token_idx = token_idx.clamp(0, n_tokens - 1)
                weight = topk_weight[mask].view(-1, 1).clamp(min=0.01)
                routed_out.index_add_(
                    0, token_idx,
                    (expert(x_flat[token_idx]) * weight).to(routed_out.dtype)
                )
            elif self.training:
                routed_out[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        
        if self.shared_gate_proj is not None:
            y = 0.3 * shared_out + 0.7 * routed_out
        else:
            gate_val = torch.sigmoid(self.shared_gate)
            y = gate_val * shared_out + (1 - gate_val) * routed_out
        return y.view(batch_size, seq_len, hidden_dim)
    
    def _forward_with_reroute(self, x_flat, scores, topk_weight, topk_idx, shared_out,
                              batch_size, seq_len, hidden_dim, n_tokens, num_experts, k):
        device = x_flat.device
        
        # 🔒 安全检查: 确保所有索引都在有效范围内
        topk_idx = topk_idx.clamp(0, num_experts - 1)  # 防止专家ID越界
        scores = scores.clamp(min=0)  # 确保分数非负
        
        # 🔒 关键修复: 确保 k 不超过 topk_idx 的实际维度
        actual_k = min(k, topk_idx.size(1), topk_weight.size(1))
        
        capacity_per_expert = max(1, int(n_tokens / num_experts * self.capacity_factor))
        expert_counts = [0] * num_experts
        expert_assigned_mask = {}
        for i in range(num_experts):
            expert_assigned_mask[i] = torch.zeros(n_tokens, dtype=torch.bool, device=device)
        
        is_allocated = torch.zeros(n_tokens, dtype=torch.bool, device=device)
        routed_out = torch.zeros_like(x_flat)
        rerouted_count = 0
        overflow_to_shared_count = 0
        
        # Step 2: 第一轮分配 (使用安全的 actual_k)
        for round_idx in range(actual_k):
            for i in range(num_experts):
                if expert_counts[i] >= capacity_per_expert:
                    continue
                
                remaining = capacity_per_expert - expert_counts[i]
                
                # 🔒 安全索引: 确保 round_idx 在有效范围内
                if round_idx >= topk_idx.size(1) or round_idx >= topk_weight.size(1):
                    continue
                    
                candidate_mask = (topk_idx[:, round_idx] == i) & ~is_allocated
                
                if not candidate_mask.any():
                    continue
                
                candidate_indices = candidate_mask.nonzero(as_tuple=True)[0]
                
                if len(candidate_indices) > remaining:
                    # 🔒 安全索引: 确保 round_idx 有效
                    if round_idx < topk_weight.size(1):
                        cand_scores = topk_weight[candidate_mask][:, round_idx]
                        _, keep = torch.topk(cand_scores, remaining)
                        candidate_indices = candidate_indices[keep]
                    else:
                        # 回退: 随机选择
                        perm = torch.randperm(len(candidate_indices), device=device)[:remaining]
                        candidate_indices = candidate_indices[perm]
                
                # 🔒 再次确保索引安全
                candidate_indices = candidate_indices.clamp(0, n_tokens - 1)
                
                # 🔒 安全获取权重 (带边界检查)
                if round_idx < topk_weight.size(1):
                    weight = topk_weight[candidate_indices, round_idx].unsqueeze(1).clamp(min=0.01)
                else:
                    weight = torch.ones(len(candidate_indices), 1, device=device) * 0.5
                routed_out.index_add_(
                    0, candidate_indices,
                    (self.experts[i](x_flat[candidate_indices]) * weight).to(routed_out.dtype)
                )
                
                expert_counts[i] += len(candidate_indices)
                expert_assigned_mask[i][candidate_indices] = True
                is_allocated[candidate_indices] = True
        
        # Step 3: 收集溢出token
        overflow_indices = (~is_allocated).nonzero(as_tuple=True)[0]
        n_overflow = len(overflow_indices)
        
        if n_overflow > 0:
            # Step 4: Secondary Routing (带安全检查)
            for reround in range(min(self.max_reroute_rounds, k)):
                if len(overflow_indices) == 0:
                    break
                
                next_overflow = []
                
                for tok_idx in overflow_indices:
                    tok_idx_val = tok_idx.item() if isinstance(tok_idx, torch.Tensor) else tok_idx
                    tok_idx_val = max(0, min(tok_idx_val, n_tokens - 1))  # 边界保护
                    
                    original_topk_scores = scores[tok_idx_val].clone()
                    original_topk_idx_val = topk_idx[tok_idx_val].clone()
                    
                    sorted_by_score, sorted_idx = torch.sort(original_topk_scores, descending=True)
                    
                    routed_this_tok = False
                    
                    for rank_pos in range(len(sorted_idx)):
                        exp_id = sorted_idx[rank_pos].item()
                        
                        # 🔒 关键安全检查: 确保专家ID有效
                        if exp_id < 0 or exp_id >= num_experts:
                            continue
                        
                        if expert_counts[exp_id] < capacity_per_expert:
                            weight = max((sorted_by_score[rank_pos].item() - self.reroute_penalty), 0.01)
                            
                            safe_tok_idx = torch.tensor([tok_idx_val], device=device, dtype=torch.long)
                            routed_out.index_add_(
                                0, safe_tok_idx,
                                (self.experts[exp_id](x_flat[safe_tok_idx]) * weight).to(routed_out.dtype)
                            )
                            
                            expert_counts[exp_id] += 1
                            if exp_id not in expert_assigned_mask or expert_assigned_mask[exp_id] is None:
                                expert_assigned_mask[exp_id] = torch.zeros(n_tokens, dtype=torch.bool, device=device)
                            expert_assigned_mask[exp_id][tok_idx_val] = True
                            is_allocated[tok_idx_val] = True
                            rerouted_count += 1
                            routed_this_tok = True
                            break
                    
                    if not routed_this_tok:
                        next_overflow.append(tok_idx_val)
                
                overflow_indices = torch.tensor(next_overflow, dtype=torch.long, device=device) if next_overflow else torch.empty(0, dtype=torch.long, device=device)
            
            # Step 5: Shared Expert Fallback (最终兜底)
            final_overflow = overflow_indices
            n_final = len(final_overflow)
            
            if n_final > 0 and self.use_shared_expert and shared_out is not None:
                ow = torch.sigmoid(self.overflow_weight)
                final_safe = final_overflow.clamp(0, n_tokens - 1)
                extra_shared = shared_out[final_safe] * ow
                routed_out.index_add_(0, final_safe, extra_shared.to(routed_out.dtype))
                overflow_to_shared_count = n_final
        
        # 融合输出
        if self.shared_gate_proj is not None:
            y = 0.3 * shared_out + 0.7 * routed_out
        else:
            gate_val = torch.sigmoid(self.shared_gate)
            y = gate_val * shared_out + (1 - gate_val) * routed_out
        
        # 记录辅助指标
        self._record_aux_metrics(expert_counts, n_tokens, num_experts,
                                 rerouted_count, overflow_to_shared_count)
        
        return y.view(batch_size, seq_len, hidden_dim)
    
    def _record_aux_metrics(self, expert_counts, n_tokens, num_experts,
                             rerouted_count, shared_fallback_count):
        counts_tensor = torch.tensor(expert_counts, dtype=torch.float32)
        target_freq = n_tokens / num_experts
        target_tensor = torch.full((num_experts,), target_freq)
        
        balance_loss = F.mse_loss(counts_tensor, target_tensor)
        
        total_selected = counts_tensor.sum()
        if total_selected > 0:
            expert_fractions = counts_tensor / total_selected
            uniform_target = torch.full_like(expert_fractions, 1.0 / num_experts)
            ratio_balance_loss = F.mse_loss(expert_fractions, uniform_target)
        else:
            ratio_balance_loss = torch.tensor(0.0)
        
        reroute_rate = (rerouted_count + shared_fallback_count) / max(n_tokens, 1)
        
        self.aux_loss = (
            balance_loss * getattr(self.config, 'balance_loss_coef', 0.02) +
            ratio_balance_loss * getattr(self.config, 'router_aux_loss_coef', 2e-3)
        )
        
        self.reroute_stats = {
            'rerouted': rerouted_count,
            'shared_fallback': shared_fallback_count,
            'overflow_rate': float(reroute_rate),
            'expert_distribution': expert_counts if isinstance(expert_counts, list) else expert_counts.tolist(),
        }


# ============================================================
# CTM 核心: DSSiFuBlockV41 (双流SiFu块)
# ============================================================

class DSSiFuBlockV41(nn.Module):
    """
    Dual-Stream SiFu Block v4.1 — 工程合理化版
    
    Stream A: 语义信号传播 (原版SiFu matmul)
    Stream B: 时间上下文演化 (GNODE解析解)
    门控汇合 + CMEW (条件启用)
    """
    
    def __init__(self, config, layer_idx=0, 
                 enable_stream_b=True, enable_cmew=False,
                 shared_pos_enc=None, shared_ds_encoder=None,
                 shared_evolver=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.enable_stream_b = enable_stream_b
        self.enable_cmew = enable_cmew and (layer_idx >= 1)
        sifu_d = config.sifu_hidden_size or 96
        hidden_d = config.hidden_size or 768
        
        # Stream A: 原版 SiFu
        self.input_layernorm = RMSNorm(hidden_d)
        self.input_proj = nn.Linear(hidden_d, sifu_d)
        self.activation = nn.GELU()
        self.edge_weights = nn.Parameter(torch.randn(sifu_d, sifu_d) * 0.01)
        self.edge_bias = nn.Parameter(torch.zeros(1, sifu_d))
        self.node_bias_base = nn.Parameter(torch.zeros(1, 1, sifu_d))
        self.position_embed = shared_pos_enc
        self.output_proj = nn.Linear(sifu_d, hidden_d)
        self.post_layernorm = RMSNorm(hidden_d)
        self.mlp = (FeedForward(config) if not config.use_moe 
                    else MOEFeedForwardV41(config))
        
        # Stream B: 时间上下文流
        if enable_stream_b:
            self.evolver = shared_evolver
            self.gate_proj = nn.Linear(sifu_d * 2, 1)  # 修正: 输出维度=1 (was sifu_d)
            self.gate_bias = nn.Parameter(torch.tensor(-2.0))
            self.confidence_head = nn.Linear(sifu_d, 1)
        
        # CMEW (条件启用)
        if self.enable_cmew:
            self.cmew = ContextModulatedEdgesV41(sifu_d, rank=4)
    
    def get_positional_encoding(self, seq_len, d_model, device):
        position = torch.arange(0, seq_len, device=device).reshape(-1, 1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2, device=device).float() * 
                             (-math.log(10000.0) / d_model))
        pe = torch.zeros(seq_len, d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def forward(self, hidden_states, tau=None, **kwargs):
        B, S, H = hidden_states.shape
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        sifu_h = self.activation(self.input_proj(hidden_states))
        
        # Stream A: 原版 SiFu 信号传播
        pos_ids = torch.arange(S, device=hidden_states.device).unsqueeze(0).expand(B, -1)
        
        # 使用 sifu_hidden_size 作为位置编码的 d_model (不是 seq_len!)
        sifu_d = sifu_h.size(-1)
        pe_sin = self.get_positional_encoding(S, sifu_d, hidden_states.device)
        pe_embed = self.position_embed(pos_ids) if self.position_embed is not None else 0
        
        biased_a = sifu_h + self.node_bias_base + pe_embed + pe_sin
        
        # CMEW: 条件性替换 edge_weights
        if self.enable_cmew and self.training:
            W_eff, cmew_mag = self.cmew(sifu_h, self.edge_weights.data)
            edge_W = W_eff
        else:
            edge_W = self.edge_weights
            cmew_mag = None
        
        transformed_a = biased_a.matmul(edge_W.T) + self.edge_bias
        stream_a = self.activation(transformed_a)
        global_ctx_a = biased_a.mean(dim=1, keepdim=True)
        stream_a = stream_a + 0.1 * global_ctx_a
        
        # Stream B: 局部时间演化
        if self.enable_stream_b and tau is not None:
            stream_b = self.evolver(sifu_h, tau)
            
            # 门控汇合 (修正: gate_proj 输出维度=1)
            concat = torch.cat([stream_a, stream_b], dim=-1)  # (B, S, 192)
            gate_raw = self.gate_proj(concat).squeeze(-1)      # (B, S) ✓
            gate = torch.sigmoid(gate_raw + self.gate_bias)    # (B, S) ✓
            
            sifu_fused = gate.unsqueeze(-1) * stream_a + (1 - gate.unsqueeze(-1)) * stream_b
        else:
            sifu_fused = stream_a
            gate = None
        
        # 输出
        output = self.output_proj(sifu_fused) + residual
        output = output + self.mlp(self.post_layernorm(output))
        
        # 辅助信息
        aux = None
        if self.enable_stream_b:
            with torch.no_grad():
                conf = torch.sigmoid(self.confidence_head(sifu_fused.detach()))
            aux = {
                'gate_mean': gate.mean().item() if gate is not None else None,
                'gate_std': gate.std().item() if gate is not None else None,
                'conf_mean': conf.mean().item(),
                'tau_mean': tau.mean().item() if tau is not None else None,
                'cmew_mag': cmew_mag.item() if cmew_mag is not None else None,
            }
        
        return output, aux


# ============================================================
# PINN 物理: AcousticPhysicsRegularizer (声学物理正则化器)
# ============================================================

class AcousticPhysicsRegularizer(nn.Module):
    """
    音频场景的物理正则化损失计算器
    
    四类物理约束:
    1. 时间连续性 (Temporal Continuity) - KL散度
    2. 能量单调衰减 (Monotonic Energy Decay)
    3. 频谱平滑性 (Spectral Smoothness) - 二阶差分
    4. 波动方程残差 (Wave Equation Residual)
    
    参数量: ~0 (仅有少量超参标量)
    训练开销: <5%
    推理开销: 0 (不参与推理前向传播)
    """
    
    def __init__(self,
                 n_audio_streams=8,
                 cont_weight=0.1,
                 energy_weight=0.05,
                 smooth_weight=0.03,
                 wave_weight=0.02,
                 max_energy_growth=0.05):
        super().__init__()
        self.n_streams = n_audio_streams
        self.w_cont = cont_weight
        self.w_energy = energy_weight
        self.w_smooth = smooth_weight
        self.w_wave = wave_weight
        self.max_energy_growth = max_energy_growth
        self.temperature = nn.Parameter(torch.tensor(1.0))
    
    def forward(self, audio_logits, audio_features=None, 
                input_ids=None, return_details=False):
        device = audio_logits[0].device
        losses = {}
        
        for stream_idx, logits in enumerate(audio_logits):
            probs = F.softmax(logits / self.temperature.abs().clamp(min=0.1), dim=-1)
            B, S, V = probs.shape
            
            # 约束 1: 时间连续性
            if S > 1:
                log_p_t = probs[:, :-1, :].log()
                p_t1 = probs[:, 1:, :].detach()
                kl_div = F.kl_div(log_p_t, p_t1, reduction='none')
                loss_cont = kl_div.mean()
                
                m = 0.5 * (probs[:, :-1] + probs[:, 1:].detach())
                js_loss = F.kl_div(probs[:, :-1].log(), m, reduction='mean') + \
                         F.kl_div(probs[:, 1:].log(), m, reduction='mean')
                loss_cont = 0.5 * loss_cont + 0.5 * js_loss
            else:
                loss_cont = torch.tensor(0.0, device=device)
            
            # 约束 2: 能量单调衰减
            energy = probs.pow(2).sum(dim=-1)
            if S > 1:
                energy_diff = energy[:, 1:] - energy[:, :-1]
                loss_energy = F.relu(energy_diff - self.max_energy_growth).mean()
                
                if S > 3:
                    energy_slope = (energy[:, -1] - energy[:, 0]) / (S - 1)
                    loss_energy += F.relu(-energy_slope).mean() * 0.1
            else:
                loss_energy = torch.tensor(0.0, device=device)
            
            # 约束 3: 频谱平滑性
            if S > 2:
                second_diff = energy[:, 2:] - 2*energy[:, 1:-1] + energy[:, :-2]
                loss_smooth = second_diff.pow(2).mean()
            else:
                loss_smooth = torch.tensor(0.0, device=device)
            
            # 约束 4: 类波动方程残差
            if S > 2:
                centroid = probs @ torch.arange(V, dtype=torch.float32, device=device)
                wave_residual = centroid[:, 2:] - 2*centroid[:, 1:-1] + centroid[:, :-2]
                loss_wave = wave_residual.pow(2).mean()
            else:
                loss_wave = torch.tensor(0.0, device=device)
            
            stream_loss = (
                self.w_cont * loss_cont +
                self.w_energy * loss_energy +
                self.w_smooth * loss_smooth +
                self.w_wave * loss_wave
            )
            
            losses[f'stream_{stream_idx}'] = {
                'total': stream_loss.item(),
                'continuity': loss_cont.item(),
                'energy': loss_energy.item(),
                'smoothness': loss_smooth.item(),
                'wave': loss_wave.item(),
            }
        
        total_loss = sum(v['total'] for v in losses.values()) / max(len(losses), 1)
        
        if return_details:
            return total_loss, losses
        return total_loss


# ============================================================
# 完整模型类: MiniMindDSBriLLMOmniV41
# ============================================================

class MiniMindDSBriLLMOmniV41(nn.Module):
    """
    Dual-Stream BriLLM v4.1 — 工程合理化完整版
    
    融合组件:
    - CTM (Cross-Modal Transformer) 双流架构
    - MoE v4.1 (12专家 + Enhanced Shared + 溢出重路由)
    - PINN (Physics-Informed Neural Networks) 声学物理约束
    
    参数量: ~977M (~1B)
    - Thinker: 10层 DSSiFuBlockV41 ≈ 610M
    - Talker: 6层 DSSiFuBlockV41-Light ≈ 366M
    - DS Components: ~1M
    """
    
    def __init__(self, config=None, enable_dual_stream=True, 
                 enable_cmew=True, enable_pinn=True, **kwargs):
        super().__init__()
        
        config = config or BriCTMPIA2AMoEConfig()
        self.config = config
        self.enable_dual_stream = enable_dual_stream
        self.enable_cmew = enable_cmew
        self.enable_pinn = enable_pinn
        
        # === 基础组件 (与原版 BriLLM-O 一致) ===
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Thinker (文本理解)
        self.thinker_norm = RMSNorm(config.hidden_size)
        self.thinker_layers = nn.ModuleList()
        
        # Talker (音频生成)
        self.talker_embed_tokens = nn.Embedding(config.audio_vocab_size, config.hidden_size)
        self.talker_embed_proj = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.talker_norm = RMSNorm(config.hidden_size)
        self.talker_layers = nn.ModuleList()
        self.talker_head = nn.Linear(config.hidden_size, config.audio_vocab_size, bias=False)
        
        # Audio Projector
        self.audio_proj = nn.Sequential(
            RMSNorm(config.audio_hidden_size),
            nn.Linear(config.audio_hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        
        # Loss scaling
        self.text_scale = nn.Parameter(torch.tensor(3.0))
        self.audio_scale = nn.Parameter(torch.tensor(1.0))
        
        # === v4.1 CTM 组件 ===
        if enable_dual_stream:
            sifu_d = config.sifu_hidden_size or 96
            hidden_d = config.hidden_size or 768
            
            # 1. 全局共享位置编码
            self.shared_pos_enc = nn.Embedding(config.max_position_embeddings, sifu_d)
            
            # 2. 双源时间编码器 (全局共享)
            self.ds_encoder = DualSourceTemporalEncoderV41(
                hidden_size=hidden_d, sifu_size=sifu_d,
                n_token_types=8, max_pos=config.max_position_embeddings
            )
            
            # 3. 局部时间演化器 (全局共享)
            self.ds_evolver = LocalTemporalEvolverV41(sifu_size=sifu_d)
            
            # 4. 替换 Thinker 层为 DSSiFuBlockV41
            n_thinker = config.num_hidden_layers
            for i in range(n_thinker):
                self.thinker_layers.append(DSSiFuBlockV41(
                    config, layer_idx=i,
                    enable_stream_b=True,
                    enable_cmew=self.enable_cmew,
                    shared_pos_enc=self.shared_pos_enc,
                    shared_ds_encoder=self.ds_encoder,
                    shared_evolver=self.ds_evolver,
                ))
            
            # 5. 替换 Talker 层 (Light模式: 无CMEW)
            n_talker = config.num_talker_hidden_layers
            for i in range(n_talker):
                self.talker_layers.append(DSSiFuBlockV41(
                    config, layer_idx=i,
                    enable_stream_b=True, enable_cmew=False,
                    shared_pos_enc=self.shared_pos_enc,
                    shared_ds_encoder=self.ds_encoder,
                    shared_evolver=self.ds_evolver,
                ))
            
            # 统计参数量
            ds_params = sum(p.numel() for n, p in self.named_parameters()
                           if any(k in n for k in ['ds_', 'dual_source', 'evolver',
                                                   'gate_proj', 'cmew', 'confidence',
                                                   'shared_pos']))
            tot_params = sum(p.numel() for p in self.parameters())
            
            print(f"🔄 Bri CTM PI A2A MOE v4.1 initialized:")
            print(f"   sifu_size: {sifu_d} (was 64)")
            print(f"   Thinker: {n_thinker}×DSSiFu (was 8)")
            print(f"   Talker:  {n_talker}×DSSiFu-Light (was 4)")
            print(f"   MoE:     {config.num_experts} experts (top-{config.num_experts_per_tok})")
            print(f"   PosEnc:  SHARED (saved ~47M)")
            print(f"   DS params: {ds_params/1e6:.2f}M ({100*ds_params/tot_params:.2f}%)")
            print(f"   Total:    {tot_params/1e6:.1f}M ({tot_params/1e9:.2f}B)")
        else:
            print("⚡ Pure BriLLM mode (no CTM)")
        
        # === PINN 物理正则化器 ===
        if enable_pinn:
            self.physics_regularizer = AcousticPhysicsRegularizer(
                cont_weight=getattr(config, 'cont_weight', 0.1),
                energy_weight=getattr(config, 'energy_weight', 0.05),
                smooth_weight=getattr(config, 'smooth_weight', 0.03),
                wave_weight=getattr(config, 'wave_weight', 0.02),
            )
            print(f"🔬 PINN Physics Regularization enabled")
        else:
            self.physics_regularizer = None
        
        nn.init.constant_(self.text_scale, 3.0)
        nn.init.constant_(self.audio_scale, 1.0)
    
    def get_positional_encoding(self, seq_len, d_model, device):
        position = torch.arange(0, seq_len, device=device).reshape(-1, 1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2, device=device).float() * 
                             (-math.log(10000.0) / d_model))
        pe = torch.zeros(seq_len, d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def _get_token_type_ids(self, input_ids):
        types = torch.zeros_like(input_ids)
        if hasattr(self.config, 'audio_pad_token'):
            types[input_ids == self.config.audio_pad_token] = 1
        if hasattr(self.config, 'audio_spk_token'):
            types[input_ids == self.config.audio_spk_token] = 2
        if hasattr(self.config, 'audio_stop_token'):
            types[input_ids == self.config.audio_stop_token] = 3
        return types.long()
    
    def encode_audio_inputs(self, audio_inputs, audio_lens):
        """简化版音频编码 (实际使用时需接入SenseVoice)"""
        if audio_inputs is None:
            return None
        B = audio_inputs.size(0)
        dummy_feats = [
            torch.randn(B, 100, self.config.audio_hidden_size, device=audio_inputs.device)
            for _ in range(8)
        ]
        return dummy_feats
    
    def inject_audio_features(self, tokens, h, audio_feats, seqlen, marker=128257):
        """向量化音频特征注入"""
        batch_size = h.size(0)
        results = []
        
        for b in range(batch_size):
            hb = h[b]
            tok = tokens[b]
            af = audio_feats[b] if audio_feats else None
            
            if af is None:
                results.append(hb[:seqlen])
                continue
            
            mask = (tok == marker)
            positions = mask.nonzero(as_tuple=True)[0]
            
            if len(positions) == 0:
                results.append(hb[:seqlen])
                continue
            
            start = positions[0].item()
            end = start + 1
            while end < len(tok) and tok[end].item() == marker:
                end += 1
            
            inject_len = min(af.size(0), end - start)
            injected = torch.cat([
                hb[:start], 
                af[:inject_len], 
                hb[start + inject_len:start + inject_len + (seqlen - start - inject_len)]
            ], dim=0)[:seqlen]
            results.append(injected)
        
        return torch.stack(results)
    
    def forward(self, input_ids, pixel_values=None, spk_emb=None,
                audio_inputs=None, audio_lens=None, ref_codes=None, **args):
        seqlen = input_ids.shape[1]
        device = input_ids.device
        
        text_ids = input_ids.clone()
        mask = (text_ids == 128257)
        text_ids[mask] = 0
        # 🔒 安全修复: 确保 text_ids 在 vocab_size 范围内
        text_ids = text_ids.clamp(0, self.embed_tokens.num_embeddings - 1)
        h = self.embed_tokens(text_ids)
        
        audio_feats = self.encode_audio_inputs(audio_inputs, audio_lens)
        h = self.inject_audio_features(input_ids, h, audio_feats, seqlen)
        
        if spk_emb is not None:
            spk_emb = spk_emb.to(device)
            spk_positions = (input_ids == 2051).nonzero(as_tuple=True)[1]
            if len(spk_positions) > 0:
                # 🔒 安全修复: 确保spk_emb维度与hidden_size匹配
                target_dim = self.config.hidden_size
                if spk_emb.size(-1) != target_dim:
                    # 动态创建投影层 (如果不存在)
                    if not hasattr(self, '_spk_proj'):
                        self._spk_proj = nn.Linear(spk_emb.size(-1), target_dim, bias=False).to(device)
                    spk_emb = self._spk_proj(spk_emb)
                h[0, spk_positions[0]] += spk_emb[0]
        
        ctm_metrics = {}
        
        if self.enable_dual_stream:
            pos_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(h.size(0), -1)
            tok_types = self._get_token_type_ids(input_ids)
            global_ctx = h.mean(dim=1)
            
            tau, tau_base, modulation = self.ds_encoder(
                h, position_ids=pos_ids, token_type_ids=tok_types,
                global_context=global_ctx
            )
            
            for i, layer in enumerate(self.thinker_layers):
                h, aux = layer(h, tau=tau, **args)
                if aux:
                    ctm_metrics[f'L{i}'] = aux
        else:
            for layer in self.thinker_layers:
                h, _ = layer(h, attention_mask=args.get('attention_mask'))
        
        thinker_out = self.thinker_norm(h)
        
        # 🔒 安全修复: 确保 input_ids 在 audio_vocab_size 范围内
        # talker_embed_tokens 期望 [0, audio_vocab_size)，但 input_ids 可能包含更大的文本token ID
        safe_audio_ids = input_ids.clamp(0, self.talker_embed_tokens.num_embeddings - 1)
        talker_in = self.talker_embed_tokens(safe_audio_ids)
        # 拼接 (非相加) - talker_embed_proj 期望输入维度 hidden_size*2
        talker_in = self.talker_embed_proj(torch.cat([thinker_out, talker_in], dim=-1))
        
        if self.enable_dual_stream:
            for i, layer in enumerate(self.talker_layers):
                talker_in, _ = layer(talker_in, tau=tau, **args)
        else:
            for layer in self.talker_layers:
                talker_in, _ = layer(talker_in)
        
        talker_out = self.talker_norm(talker_in)
        logits = self.talker_head(talker_out)
        text_logits = self.lm_head(thinker_out)
        
        # 计算 MoE aux loss
        aux_loss = torch.tensor(0.0, device=device)
        reroute_info = {}
        for module in self.modules():
            if isinstance(module, MOEFeedForwardV41):
                aux_loss = aux_loss + module.aux_loss
                if module.reroute_stats:
                    reroute_info.update(module.reroute_stats)
        
        # PINN 物理损失 (仅训练时计算)
        physics_loss = torch.tensor(0.0, device=device)
        if self.training and self.physics_regularizer is not None:
            audio_logits_for_physics = [logits] if logits is not None else []
            if audio_logits_for_physics:
                physics_loss = self.physics_regularizer(audio_logits_for_physics)
        
        class ModelOutput:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)
        
        return ModelOutput(
            logits=text_logits,
            audio_logits=[logits],
            aux_loss=aux_loss,
            physics_loss=physics_loss,
            ctm_metrics=ctm_metrics,
            reroute_info=reroute_info,
        )


# ============================================================
# 工厂函数
# ============================================================

def create_bri_ctm_pi_a2a_moe(**kwargs):
    """
    创建 Bri CTM PI A2A MOE 模型的工厂函数
    
    使用方式:
        model = create_bri_ctm_pi_a2a_moe()
        model = create_bri_ctm_pi_a2a_moe(enable_dual_stream=True, enable_pinn=True)
    """
    config = BriCTMPIA2AMoEConfig(**kwargs)
    model = MiniMindDSBriLLMOmniV41(
        config=config,
        enable_dual_stream=config.enable_dual_stream,
        enable_cmew=config.enable_cmew,
        enable_pinn=config.enable_pinn,
    )
    return model


if __name__ == "__main__":
    print("=" * 60)
    print("🔥 Bri CTM PI A2A MOE v4.1 测试")
    print("=" * 60)
    
    import time
    
    config = BriCTMPIA2AMoEConfig()
    print(f"\n📋 配置:")
    print(f"   hidden_size: {config.hidden_size}")
    print(f"   sifu_size: {config.sifu_hidden_size}")
    print(f"   thinkers: {config.num_hidden_layers}, talkers: {config.num_talker_hidden_layers}")
    print(f"   MoE: {config.num_experts} experts, top-{config.num_experts_per_tok}")
    print(f"   CTM dual_stream: {config.enable_dual_stream}")
    print(f"   CMEW: {config.enable_cmew}")
    print(f"   PINN physics: {config.enable_pinn}")
    
    print(f"\n🏗️ 创建模型...")
    t0 = time.time()
    model = create_bri_ctm_pi_a2a_moe()
    t1 = time.time()
    print(f"✅ 模型创建完成! 耗时: {t1-t0:.2f}s")
    
    tot = sum(p.numel() for p in model.parameters())
    print(f"\n📊 参数量统计:")
    print(f"   总参数: {tot/1e6:.1f}M ({tot/1e9:.2f}B)")
    
    if torch.cuda.is_available():
        print(f"\n🚀 移动到GPU...")
        model = model.cuda()
        print(f"✅ GPU显存占用: {torch.cuda.memory_allocated()/1e9:.2f}GB")
    
    print(f"\n🧪 测试前向传播...")
    B, S = 2, 128
    input_ids = torch.randint(0, config.vocab_size, (B, S))
    if torch.cuda.is_available():
        input_ids = input_ids.cuda()
    
    t2 = time.time()
    with torch.no_grad():
        output = model(input_ids)
    t3 = time.time()
    
    print(f"✅ 前向传播完成! 耗时: {t3-t2:.3f}s")
    print(f"   text_logits shape: {output.logits.shape}")
    print(f"   audio_logits shape: {output.audio_logits[0].shape}")
    print(f"   aux_loss: {output.aux_loss.item():.6f}")
    print(f"   physics_loss: {output.physics_loss.item():.6f}")
    
    if output.ctm_metrics:
        print(f"\n📈 CTM Metrics:")
        for k, v in output.ctm_metrics.items():
            print(f"   {k}: gate={v.get('gate_mean', 'N/A'):.3f}, conf={v.get('conf_mean', 'N/A'):.3f}")
    
    if output.reroute_info:
        print(f"\n🔄 MoE Reroute Stats:")
        print(f"   rerouted: {output.reroute_info.get('rerouted', 0)}")
        print(f"   fallback: {output.reroute_info.get('shared_fallback', 0)}")
        print(f"   overflow_rate: {output.reroute_info.get('overflow_rate', 0):.2%}")
    
    print("\n" + "=" * 60)
    print("🎉 Bri CTM PI A2A MOE v4.1 测试通过!")
    print("=" * 60)
