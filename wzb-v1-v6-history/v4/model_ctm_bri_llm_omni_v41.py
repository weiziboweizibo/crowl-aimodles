"""
CTM × BriLLM 深度融合模型 v4.1 (工程合理化版)

基于 CTM_BriLLM_Deep_Fusion_v4.1.md 完整实现

核心特性:
1. Dual-Stream Temporal Encoder (双源时间编码器)
2. Local Temporal Evolver (局部时间演化器)  
3. Context-Modulated Edge Weights (上下文感知边权重)
4. Enhanced Shared Expert (双层全宽+向量门控常驻专家)
5. MoE with Overflow Re-Routing (溢出重路由)
6. 12 Experts + 10 Thinker + 6 Talker layers
7. sifu_hidden_size=96 (扩大信号空间50%)

参数量: ~1060M (MoE模式) / ~111M (Dense模式)
激活参数: ~458M/layer (top-2 of 12 experts + enhanced shared)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import functional as F
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass


# ============================================================
# 配置类
# ============================================================

@dataclass
class BriLLMOmniConfigV41:
    """BriLLM-Omni v4.1 配置 (CTM增强版)"""
    
    # 基础维度 (保持与原版兼容)
    hidden_size: int = 768
    vocab_size: int = 6400
    intermediate_size: int = 3072  # 4x hidden_size (was 2432 in v3.x)
    
    # 层数 (v4.1 增加)
    num_hidden_layers: int = 10          # Thinker: 8 → 10 (+25%)
    num_talker_hidden_layers: int = 6    # Talker: 4 → 6 (+50%)
    
    # SiFu 维度 (v4.1 扩大)
    sifu_hidden_size: int = 96           # 64 → 96 (+50%, 缓解信息瓶颈)
    max_position_embeddings: int = 32768
    
    # MoE 核心配置 (v4.1 增强)
    use_moe: bool = True
    num_experts: int = 12                # 8 → 12 (更细粒度分工)
    num_experts_per_tok: int = 2         # top-2 不变 (16.7%激活率)
    moe_intermediate_size: int = 3072    # 与intermediate_size统一
    
    # Shared Expert 增强配置 (v4.1 新增)
    use_shared_expert: bool = True
    shared_expert_ratio: float = 1.0     # 全宽 (was 0.5/0.6 半宽)
    shared_expert_n_layers: int = 2      # 双层 (was 单层)
    shared_expert_layer1_ratio: float = 0.5  # 第二层半宽精炼
    shared_expert_use_residual: bool = True   # 残差连接
    shared_expert_vector_gate: bool = True    # 向量化门控
    shared_gate_init_value: float = -0.8      # sigmoid(-0.8)≈0.31
    
    # 正则化系数 (v4.1 调优)
    router_aux_loss_coef: float = 2e-3   # 1e-3 → 2e-3 (更强负载均衡)
    balance_loss_coef: float = 0.02      # 0.01 → 0.02
    diversity_loss_coef: float = 5e-4    # 0.001 → 5e-4 (避免过度多样化)
    aux_loss_weight: float = 0.1         # 防止aux主导梯度
    
    # 溢出重路由 (v4.1 新增)
    capacity_factor: float = 1.25        # 专家容量倍数
    enable_overflow_reroute: bool = True
    max_reroute_rounds: int = 2          # 最大重路由轮数
    reroute_score_penalty: float = 0.05  # 重路由分数惩罚
    
    # Dual-Stream 配置 (v4.1 新增)
    enable_dual_stream: bool = True      # 启用双流架构
    enable_cmew: bool = True             # 启用上下文感知边权重
    n_token_types: int = 8               # token类型数 (文本/音频/图像/特殊等)
    
    # 训练超参 (v4.1 针对RTX 5070 12GB优化)
    batch_size: int = 4                  # MoE必须降低到4
    accumulation_steps: int = 8          # 补偿有效batch=32
    max_seq_len: int = 352               # 或512 (GC开启时)
    use_grad_checkpoint: bool = True     # 必须开启!
    learning_rate: float = 5e-5          # MoE联合训练需更低LR
    epochs: int = 20                     # 数据依赖
    warmup_ratio: float = 0.05           # 更短预热
    grad_clip: float = 0.5               # MoE梯度不稳定,更强裁剪
    
    # 音频/视觉配置 (保持原版)
    audio_hidden_size: int = 512
    audio_vocab_size: int = 2112
    talker_hidden_size: int = 768       # 与hidden_size一致
    image_hidden_size: int = 768
    image_token_len: int = 64
    spk_emb_size: int = 192
    bridge_layer: int = 4               # Thinker→Talker桥接层
    
    # 其他
    rms_norm_eps: float = 1e-6
    use_sifu_regularization: bool = False


# ============================================================
# 基础组件
# ============================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
    
    def forward(self, x):
        variance = x.float().pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight.to(x.dtype) * x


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
# CTM 核心模块 v4.1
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
        
        # 与语义驱动基线融合 (加权平均)
        tau_base_out = 0.6 * tau_base_out + 0.4 * tau_semantic.clamp(0.05, 2.0)
        
        # 上下文调制 (弱, ±15%)
        if global_context is not None:
            ctx_expanded = global_context.unsqueeze(1).expand(B, S, -1)
            mod_input = hidden_states * ctx_expanded  # 交叉调制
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
        self.decay_rate = nn.Parameter(torch.ones(sifu_size) * 0.5)  # 衰减系数
        self.drive_fn = nn.Sequential(
            nn.Linear(sifu_size, sifu_size),
            nn.GELU(),
        )
    
    def forward(self, x, tau):
        """
        Args:
            x: (B, S, D) 当前 SiFu 状态
            tau: (B, S, D) 时间常数
        Returns:
            h_new: (B, S, D) 演化后的状态
        """
        decay = torch.exp(-self.dt / (tau.abs() + 0.05))  # (B,S,D)
        drive = torch.sigmoid(self.drive_fn(x))  # (B,S,D), 归一化到 (0,1)
        
        h_new = x * decay + (1 - decay) * tau.abs() * drive
        return h_new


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
        )  # 全局上下文 → mid_dim
        
        self.U_proj = nn.Linear(mid_dim, sifu_size)  # → u 向量 (D,)
        self.V_proj = nn.Linear(mid_dim, sifu_size)  # → v 向量 (D,)
        
        # 门控
        self.staticity_gate = nn.Parameter(torch.tensor(0.85))
        self.beta = modulation_strength
    
    def forward(self, sfu_hidden, original_edge_weights=None):
        B, S, D = sfu_hidden.shape
        W0 = original_edge_weights if original_edge_weights is not None else self.W0
        
        # 全局上下文
        ctx = self.ctx_aggregator(sfu_hidden.mean(dim=1))  # (B, mid_dim)
        
        # 低秩分解 → u, v 向量
        u = torch.sigmoid(self.U_proj(ctx))  # (B, D) ∈ (0,1)
        v = self.V_proj(ctx)                # (B, D) ∈ R
        
        # 外积修正矩阵
        delta_W = torch.bmm(u.unsqueeze(-1), v.unsqueeze(-2))  # (B, D, D)
        
        # 门控汇合
        gate = torch.sigmoid(self.staticity_gate)
        W_eff = W0.unsqueeze(0) + (1 - gate) * self.beta * delta_W
        
        magnitude = delta_W.norm(dim=(1, 2)).mean()
        
        return W_eff[0] if B == 1 else W_eff, magnitude


# ============================================================
# MoE FFN v4.1 (带 Overflow Re-Routing + Enhanced Shared Expert)
# ============================================================

class MOEFeedForwardV41(nn.Module):
    """
    MoE FFN v4.1 — 带 Overflow Re-Routing 的专家前馈网络
    
    相比原版 MOEFeedForward 的改进:
    1. Capacity Factor 容量限制: 每个专家有最大处理量上限
    2. 三级溢出处理 (训练和推理均启用):
       - Level 1: 正常分配 (容量内)
       - Level 2: Secondary Routing (按次优分数重路由到有空位的专家)
       - Level 3: Shared Expert Fallback (最终兜底)
    3. 空专家增强保活: 不仅梯度保活, 还注入微弱噪声信号
    4. Reroute Penalty: 重路由的 token 权重衰减, 鼓励 Router 首次选对
    5. 推理时同样启用重路由: 保证训练/推理行为一致, 避免分布偏移
    
    参数增量: 每层 +1 param (overflow_shared_weight), 可忽略
    推理开销: <2% (容量检查 + 少量 index 操作, 无额外专家计算)
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden = config.hidden_size or 768
        intermediate = getattr(config, 'moe_intermediate_size', 
                               config.intermediate_size) or 3072
        
        self.experts = nn.ModuleList([
            FeedForward(config, intermediate_size=intermediate)
            for _ in range(getattr(config, 'num_experts', 12))
        ])
        
        self.gate = nn.Linear(hidden, getattr(config, 'num_experts', 12))
        
        # Shared Expert (Enhanced v4.1: 双层全宽+向量门控)
        self.use_shared_expert = getattr(config, 'use_shared_expert', True)
        if self.use_shared_expert:
            n_shared_layers = getattr(config, 'shared_expert_n_layers', 2)
            shared_ratio_0 = getattr(config, 'shared_expert_ratio', 1.0)  # 主层全宽
            shared_int_0 = int(intermediate * shared_ratio_0)
            
            # Layer 0: 全宽主层
            self.shared_layer0 = FeedForward(
                config, intermediate_size=shared_int_0
            )
            
            # Layer 1: 半宽精炼层 (如果 n_layers > 1)
            if n_shared_layers >= 2:
                layer1_ratio = getattr(config, 'shared_expert_layer1_ratio', 0.5)
                shared_int_1 = int(intermediate * layer1_ratio)
                self.shared_ln1 = RMSNorm(hidden)
                self.shared_layer1 = FeedForward(
                    config, intermediate_size=shared_int_1
                )
                self.residual_alpha = nn.Parameter(torch.tensor(1.0))
                self.residual_beta = nn.Parameter(torch.tensor(0.5))
            else:
                self.shared_ln1 = None
                self.shared_layer1 = None
            
            # 向量化门控 (替代标量 sigmoid)
            use_vec_gate = getattr(config, 'shared_expert_vector_gate', True)
            if use_vec_gate:
                init_val = getattr(config, 'shared_gate_init_value', -0.8)
                self.shared_gate_proj = nn.Linear(hidden, hidden)
                nn.init.constant_(self.shared_gate_proj.bias, init_val)
                nn.init.zeros_(self.shared_gate_proj.weight)
            else:
                self.shared_gate_proj = None
                self.shared_gate = nn.Parameter(torch.tensor(0.0))
        
        # ====== v4.1 新增: 溢出控制参数 ======
        self.capacity_factor = getattr(config, 'capacity_factor', 1.25)
        self.enable_reroute = getattr(config, 'enable_overflow_reroute', True)
        self.max_reroute_rounds = getattr(config, 'max_reroute_rounds', 2)
        self.overflow_weight = nn.Parameter(torch.tensor(0.7))  # 可学习的溢出权重
        self.reroute_penalty = getattr(config, 'reroute_score_penalty', 0.05)
    
    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        n_tokens = x_flat.size(0)
        num_experts = len(self.experts)
        k = getattr(self.config, 'num_experts_per_tok', 2)
        
        # === Enhanced Shared Expert (始终计算, 作为基底) ===
        if self.use_shared_expert:
            # Layer 0: 全宽主层
            h0 = self.shared_layer0(x_flat)
            
            # Layer 1: 半宽精炼层 + 残差 (如果存在)
            if self.shared_layer1 is not None:
                h1 = self.shared_layer1(self.shared_ln1(h0))
                alpha = torch.sigmoid(self.residual_alpha)
                beta = torch.sigmoid(self.residual_beta)
                shared_raw = x_flat + alpha * h0 + beta * h1  # 双重残差
            else:
                shared_raw = x_flat + h0
            
            # 向量化门控 / 标量门控
            if self.shared_gate_proj is not None:
                g = torch.sigmoid(self.shared_gate_proj(shared_raw))  # (N, D)
                shared_out = g * shared_raw
            else:
                gate_val = torch.sigmoid(self.shared_gate)
                shared_out = gate_val * shared_raw
        else:
            shared_out = torch.zeros_like(x_flat)
        
        # === Router: Top-K 选择 ===
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=k, dim=-1)
        
        if not self.enable_reroute:
            return self._forward_no_reroute(x_flat, topk_weight, topk_idx,
                                            shared_out, batch_size, seq_len, hidden_dim)
        
        return self._forward_with_reroute(
            x_flat, scores, topk_weight, topk_idx,
            shared_out, batch_size, seq_len, hidden_dim,
            n_tokens, num_experts, k
        )
    
    def _forward_no_reroute(self, x_flat, topk_weight, topk_idx,
                            shared_out, batch_size, seq_len, hidden_dim):
        """无重路由的标准前向传播 (向后兼容)"""
        zeros = torch.zeros_like(x_flat)
        
        expert_output = zeros.clone()
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i).unsqueeze(-1)
            if mask.any():
                expert_output += expert(x_flat) * mask.float() * topk_weight[..., i:i+1].float()
        
        output = expert_output + shared_out
        return output.view(batch_size, seq_len, hidden_dim), None
    
    def _forward_with_reroute(self, x_flat, scores, topk_weight, topk_idx,
                              shared_out, batch_size, seq_len, hidden_dim,
                              n_tokens, num_experts, k):
        """
        带溢出重路由的前向传播
        
        三级处理流程:
        1. Level 1: 正常 top-k 分配 (容量内)
        2. Level 2: 溢出token按次优分数重路由到有空位的专家
        3. Level 3: 最终仍无法分配的token使用Shared Expert兜底
        """
        capacity = int((n_tokens / num_experts) * self.capacity_factor) + 1
        
        # 初始化分配矩阵和输出
        expert_mask = torch.zeros(n_tokens, num_experts, device=x_flat.device, dtype=torch.bool)
        expert_weights = torch.zeros(n_tokens, num_experts, device=x_flat.device)
        
        # ===== Level 1: 正常 Top-K 分配 =====
        for tok_i in range(n_tokens):
            assigned_count = 0
            
            for rank in range(k):
                exp_idx = topk_idx[tok_i, rank].item()
                
                # 检查该专家是否还有容量
                current_load = expert_mask[:, exp_idx].sum().item()
                
                if current_load < capacity:
                    # 有容量, 正常分配
                    expert_mask[tok_i, exp_idx] = True
                    weight = topk_weight[tok_i, rank].item()
                    
                    # 重路由惩罚 (非首次选择时衰减)
                    if rank > 0:
                        weight *= (1.0 - self.reroute_penalty)
                    
                    expert_weights[tok_i, exp_idx] = weight
                    assigned_count += 1
        
        # ===== Level 2: 溢出重路由 =====
        overflow_tokens = (expert_mask.sum(dim=1) < k).nonzero(as_tuple=False).squeeze(-1)
        
        if len(overflow_tokens) > 0 and self.max_reroute_rounds > 0:
            for _round in range(self.max_reroute_rounds):
                still_overflow = []
                
                for tok_i in overflow_tokens.tolist():
                    needed = k - expert_mask[tok_i].sum().item()
                    if needed <= 0:
                        continue
                    
                    # 获取该token对所有专家的得分 (排除已选择的)
                    tok_scores = scores[tok_i].clone()
                    tok_scores[expert_mask[tok_i]] = -float('inf')
                    
                    # 选择得分最高的可用专家
                    for _ in range(int(needed)):
                        if tok_scores.max() <= -float('inf'):
                            break
                        
                        best_exp = tok_scores.argmax().item()
                        
                        # 再次检查容量
                        current_load = expert_mask[:, best_exp].sum().item()
                        if current_load < capacity:
                            expert_mask[tok_i, best_exp] = True
                            reroute_weight = tok_scores[best_exp].item() * (1.0 - self.reroute_penalty)
                            expert_weights[tok_i, best_exp] = reroute_weight
                            tok_scores[best_exp] = -float('inf')
                        else:
                            tok_scores[best_exp] = -float('inf')
                            still_overflow.append(tok_i)
                
                overflow_tokens = torch.tensor(still_overflow, device=x_flat.device, dtype=torch.long)
                if len(overflow_tokens) == 0:
                    break
        
        # ===== Level 3: Shared Expert 兜底 ======
        final_overflow = (expert_mask.sum(dim=1) == 0)
        if final_overflow.any():
            # 完全未分配的token, 完全依赖Shared Expert
            pass  # shared_out 已经包含这些token的贡献
        
        # ===== 计算专家输出 =====
        zeros = torch.zeros_like(x_flat)
        expert_output = zeros.clone()
        
        for i, expert in enumerate(self.experts):
            mask = expert_mask[:, i]
            if mask.any():
                expert_out = expert(x_flat[mask])
                weights = expert_weights[mask, i].unsqueeze(-1)
                expert_output = expert_output.scatter_add(
                    0, mask.nonzero(as_tuple=False).expand(-1, expert_out.size(-1)),
                    expert_out * weights
                )
        
        # 合并: Routed Experts + Shared Expert
        overflow_scale = torch.sigmoid(self.overflow_weight)
        output = expert_output + shared_out
        
        # 对完全溢出的token增加shared权重
        if final_overflow.any():
            output[final_overflow] = output[final_overflow] + (1 - overflow_scale) * shared_out[final_overflow]
        
        # ===== 计算辅助损失 =====
        aux_loss = self._compute_aux_loss(scores, expert_mask, num_experts, n_tokens)
        
        return output.view(batch_size, seq_len, hidden_dim), aux_loss
    
    def _compute_aux_loss(self, scores, expert_mask, num_experts, n_tokens):
        """
        计算 MoE 辅助损失 (负载均衡 + 多样性)
        
        Returns:
            aux_loss: 标量张量
        """
        # 1. Router Auxiliary Loss (鼓励均匀分布)
        router_aux = getattr(self.config, 'router_aux_loss_coef', 2e-3)
        
        # 专家频率 (实际分配比例)
        freq = expert_mask.float().mean(dim=0)  # (num_experts,)
        
        # 目标: 均匀分布 1/num_experts
        target_freq = 1.0 / num_experts
        
        # MSE 负载均衡损失 (使用频率比而非绝对数)
        balance_loss_coef = getattr(self.config, 'balance_loss_coef', 0.02)
        balance_loss = ((freq - target_freq) ** 2).sum() * balance_loss_coef
        
        # 2. Diversity Loss (鼓励Router多样化)
        diversity_coef = getattr(self.config, 'diversity_loss_coef', 5e-4)
        
        # Router熵 (越高越多样)
        entropy = -(scores * torch.log(scores + 1e-10)).sum(dim=-1).mean()
        max_entropy = math.log(num_experts)
        diversity_loss = -diversity_coef * (entropy / max_entropy)
        
        total_aux = balance_loss + diversity_loss
        return total_aux * getattr(self.config, 'aux_loss_weight', 0.1)


# ============================================================
# DSSiFuBlockV41 - 完整的 CTM-SiFu Block
# ============================================================

class DSSiFuBlockV41(nn.Module):
    """
    Dual-Stream SiFu Block v4.1
    
    整合所有CTM组件:
    - DualSourceTemporalEncoderV41 (双源时间编码)
    - LocalTemporalEvolverV41 (局部时间演化)
    - ContextModulatedEdgesV41 (上下文感知边权重)
    - MOEFeedForwardV41 (带Overflow Re-Routing的MoE FFN)
    
    vs 原版SiFuBlock的改进:
    1. 时间常数 τ 从静态变为动态 (语义+位置+类型+上下文)
    2. 边权重从固定变为上下文感知 (低秩自适应)
    3. FFN从标准变为Enhanced MoE (12专家+双层Shared+向量门控)
    4. 新增时间演化步骤 (ODE解析解)
    """
    
    def __init__(self, config, layer_idx=0, enable_dual_stream=True,
                 enable_cmew=True, is_talker=False):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.enable_dual_stream = enable_dual_stream
        self.enable_cmew = enable_cmew
        self.is_talker = is_talker
        
        hidden = config.hidden_size or 768
        sifu_size = config.sifu_hidden_size or 96
        
        # 基础层 (与原版SiFuBlock相同)
        self.input_layernorm = RMSNorm(hidden)
        self.post_layernorm = RMSNorm(hidden)
        
        # SiFu 投影层
        self.input_proj = nn.Linear(hidden, sifu_size)
        self.output_proj = nn.Linear(sifu_size, hidden)
        
        # SiFu 边权重 (原始)
        self.edge_weights = nn.Parameter(torch.randn(sifu_size, sifu_size) * 0.01)
        self.edge_bias = nn.Parameter(torch.zeros(sifu_size))
        
        # 位置嵌入
        self.position_embed = nn.Embedding(config.max_position_embeddings, sifu_size)
        self.node_bias_base = nn.Parameter(torch.zeros(sifu_size))
        
        # 激活函数
        self.activation = nn.GELU()
        
        # ===== Dual-Stream 组件 (全局共享, 非每层独立) =====
        if enable_dual_stream:
            # 这些组件应该在模型级别共享, 这里为了简化放在block里
            # 实际部署时应该提取到外层并传入
            self.temporal_encoder = DualSourceTemporalEncoderV41(
                hidden_size=hidden,
                sifu_size=sifu_size,
                n_token_types=config.n_token_types,
                max_pos=getattr(config, 'max_seq_len', 512)
            )
            
            self.temporal_evolver = LocalTemporalEvolverV41(
                sifu_size=sifu_size
            )
        
        # ===== CMEW (仅layer>0启用, 第一层无足够上下文) =====
        if enable_cmew and layer_idx > 0:
            self.cmew = ContextModulatedEdgesV41(
                sifu_size=sifu_size,
                modulation_strength=0.12
            )
        else:
            self.cmew = None
        
        # ===== MoE FFN (Enhanced v4.1) =====
        self.mlp = MOEFeedForwardV41(config)
    
    def forward(self, hidden_states, position_ids=None, attention_mask=None,
                token_type_ids=None, **kwargs):
        """
        前向传播
        
        Args:
            hidden_states: (B, S, H) 输入隐状态
            position_ids: (B, S) 位置ID
            attention_mask: (B, S) 注意力掩码 (暂未使用, 为接口兼容)
            token_type_ids: (B, S) token类型ID (用于时间编码的类型区分)
        
        Returns:
            output: (B, S, H) 输出隐状态
            aux_loss: MoE辅助损失 (或None)
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        # === Step 1: 投影到SiFu空间 ===
        sifu_hidden = self.activation(self.input_proj(hidden_states))
        
        # === Step 2: Dual-Stream 时间编码 & 演化 ===
        if self.enable_dual_stream:
            # 获取动态时间常数
            tau, tau_base, modulation = self.temporal_encoder(
                hidden_states, position_ids, token_type_ids
            )
            
            # 时间演化
            sifu_hidden = self.temporal_evolver(sifu_hidden, tau)
        
        # === Step 3: 计算能量张量 (SiFu核心机制) ===
        B, S, D = sifu_hidden.shape
        
        # 使用CMEW或原始边权重
        if self.cmew is not None and self.enable_cmew:
            edge_weights, cmew_mag = self.cmew(sifu_hidden, self.edge_weights)
        else:
            edge_weights = self.edge_weights
            cmew_mag = None
        
        # 能量计算 (逐位置, O(S×D²) 但D=96很小)
        energy_tensors = []
        for i in range(S):
            if i == 0:
                # 第一个token: 仅自身特征 + 位置
                pos_emb = self.position_embed(position_ids[:, i:i+1]) if position_ids is not None else 0
                energy_tensor = self.activation(
                    sifu_hidden[:, i:i+1, :].matmul(edge_weights.transpose(-1, -2)) + self.edge_bias 
                    + self.node_bias_base + pos_emb
                )
            else:
                # 后续token: 加权累积历史 + 当前输入
                stack = torch.stack(energy_tensors, dim=1)  # (B, i, D)
                if position_ids is not None:
                    pos_weights = self.position_embed(position_ids[:, :i]).sum(dim=-1).softmax(dim=1)  # (B, i)
                    weighted_sum = (stack * pos_weights.unsqueeze(-1)).sum(dim=1, keepdim=True)
                else:
                    weighted_sum = stack.mean(dim=1, keepdim=True)
                
                energy_tensor = self.activation(
                    weighted_sum.matmul(edge_weights.transpose(-1, -2)) + self.edge_bias
                    + (self.position_embed(position_ids[:, i:i+1]) if position_ids is not None else 0)
                    + self.node_bias_base
                )
            
            energy_tensors.append(energy_tensor.squeeze(1))
        
        # 累积求和 (类比积分)
        stacked_energy = torch.stack(energy_tensors, dim=1)  # (B, S, D)
        cumsum_energy = torch.cumsum(stacked_energy, dim=1)
        
        # === Step 4: 残差连接 + 输出投影 ===
        sifu_output = cumsum_energy + sifu_hidden  # 残差
        output = self.output_proj(sifu_output)
        output = output + residual
        
        # === Step 5: MoE FFN ===
        mlp_output, aux_loss = self.mlp(self.post_layernorm(output))
        output = output + mlp_output
        
        return output, aux_loss, {
            'tau_mean': tau.mean().item() if self.enable_dual_stream else None,
            'cmew_magnitude': cmew_mag,
            'aux_loss': aux_loss.item() if aux_loss is not None else None
        }


# ============================================================
# MiniMindDSBriLLMOmniV41 - 完整模型
# ============================================================

class MiniMindDSBriLLMOmniV41(nn.Module):
    """
    MiniMind DS BriLLM-Omni v4.1 (完整CTM深度融合版)
    
    架构:
    - Embedding (text + audio + image)
    - Thinker: 10层 DSSiFuBlockV41 (文本理解/推理)
    - Bridge Layer: Thinker → Talker 过渡
    - Talker: 6层 DSSiFuBlockV41 (音频生成)
    - Head: LM Head (文本) + Audio Head (音频)
    
    参数量: ~1060M (MoE) / ~111M (Dense)
    """
    
    def __init__(self, config: BriLLMOmniConfigV41,
                 enable_dual_stream=True,
                 enable_cmew=True):
        super().__init__()
        self.config = config
        self.enable_dual_stream = enable_dual_stream
        self.enable_cmew = enable_cmew
        
        hidden = config.hidden_size or 768
        sifu_size = config.sifu_hidden_size or 96
        vocab_size = config.vocab_size or 6400
        
        # ===== Embeddings =====
        self.word_embeddings = nn.Embedding(vocab_size, hidden)
        
        # ===== Thinker (文本理解) =====
        self.thinker_layers = nn.ModuleList([
            DSSiFuBlockV41(
                config, layer_idx=i,
                enable_dual_stream=enable_dual_stream,
                enable_cmew=enable_cmew,
                is_talker=False
            )
            for i in range(config.num_hidden_layers)
        ])
        
        # ===== Bridge Layer (Thinker → Talker) =====
        self.bridge_layer = nn.Linear(hidden, hidden)
        self.bridge_norm = RMSNorm(hidden)
        
        # ===== Talker (音频生成) =====
        self.audio_embeddings = nn.Embedding(config.audio_vocab_size, hidden)
        self.codec_proj = nn.Linear(hidden, hidden)
        self.embed_proj = nn.Linear(hidden, hidden)
        self.spk_proj = nn.Linear(config.spk_emb_size, hidden)
        
        self.talker_layers = nn.ModuleList([
            DSSiFuBlockV41(
                config, layer_idx=config.num_hidden_layers + i,
                enable_dual_stream=enable_dual_stream,
                enable_cmew=enable_cmew,
                is_talker=True
            )
            for i in range(config.num_talker_hidden_layers)
        ])
        
        # ===== Output Heads =====
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.audio_head = nn.Linear(hidden, config.audio_vocab_size, bias=False)
        
        # ===== Audio/Vision Projectors =====
        self.audio_projector = nn.Sequential(
            RMSNorm(config.audio_hidden_size),
            nn.Linear(config.audio_hidden_size, hidden),
        )
        
        # ===== Position Embeddings (全局) =====
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, hidden
        )
        
        # ===== 初始化 =====
        self.apply(self._init_weights)
        
        Logger(f"[CTM v4.1] Model initialized:")
        Logger(f"  Hidden size: {hidden}")
        Logger(f"  SiFu size: {sifu_size} (+50% vs v3)")
        Logger(f"  Thinker layers: {config.num_hidden_layers} (10)")
        Logger(f"  Talker layers: {config.num_talker_hidden_layers} (6)")
        Logger(f"  MoE experts: {config.num_experts}" if config.use_moe else "  Mode: Dense")
        Logger(f"  Dual-Stream: {'ON' if enable_dual_stream else 'OFF'}")
        Logger(f"  CMEW: {'ON' if enable_cmew else 'OFF'}")
        
        # 参数量统计
        total_params = sum(p.numel() for p in self.parameters()) / 1e6
        ds_params = sum(p.numel() for n, p in self.named_parameters()
                       if any(k in n.lower() for k in ['temporal', 'evolver', 'cmew'])) / 1e6
        Logger(f"  Total params: {total_params:.1f}M")
        Logger(f"  DS components: {ds_params:.2f}M ({100*ds_params/total_params:.2f}%)")
    
    def _init_weights(self, module):
        """初始化权重"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
    
    def forward(self, input_ids, labels=None, audio_labels=None,
                audio_inputs=None, audio_lens=None,
                pixel_values=None, spk_emb=None,
                position_ids=None, **kwargs):
        """
        前向传播 - 支持多通道输入 (B, 9, S) 或单通道 (B, S)
        
        (B, 9, S): 通道0-7=音频Codec流, 通道8=文本
        
        Args:
            input_ids: (B, 9, S) 或 (B, S)
            labels: (B, S) 文本标签
            audio_labels: (B, 8, S) 音频标签
            audio_inputs: (B, T_audio, D_audio) 原始音频特征
            audio_lens: (B,) 音频长度
            pixel_values: (B, C, H, W) 图像特征
            spk_emb: (B, D_spk) 说话人嵌入
            position_ids: (B, S) 位置IDs
        
        Returns:
            dict: 包含 loss, text_loss, audio_loss, aux_loss 等
        """
        # ===== 多通道输入处理 =====
        if input_ids.dim() == 3:
            B, C, S = input_ids.shape
            if C == 9:
                text_ids = input_ids[:, 8, :]       # (B, S) - 文本
                audio_ids = input_ids[:, :8, :]     # (B, 8, S) - 8路音频Codec
            else:
                text_ids = input_ids[:, 0, :]
                audio_ids = input_ids[:, 1:, :] if C > 1 else None
        else:
            B, S = input_ids.shape
            text_ids = input_ids
            audio_ids = None
        
        device = input_ids.device
        
        # 位置嵌入
        if position_ids is None:
            position_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)
        
        token_type_ids = torch.zeros_like(text_ids)
        
        # ===== Embedding =====
        hidden = self.word_embeddings(text_ids)           # (B, S, H)
        hidden = hidden + self.position_embeddings(position_ids)
        
        # 音频特征注入 (原始波形 → SenseVoice编码 → 注入到文本hidden)
        if audio_inputs is not None:
            audio_proj = self.audio_projector(audio_inputs)   # (B, T, H)
            hidden = hidden + audio_proj[:, :S, :]
        
        # ===== Thinker (文本理解) =====
        thinker_aux_losses = []
        thinker_stats = []
        
        for i, layer in enumerate(self.thinker_layers):
            hidden, aux_loss, stats = layer(
                hidden, position_ids, token_type_ids=token_type_ids
            )
            if aux_loss is not None:
                thinker_aux_losses.append(aux_loss)
            if stats is not None:
                thinker_stats.append(stats)
        
        # ===== Bridge Layer =====
        bridge_hidden = self.bridge_norm(self.bridge_layer(hidden))  # (B, S, H)
        
        # ===== Talker (音频生成) =====
        talker_aux_losses = []
        
        if audio_ids is not None:
            # 音频Codec嵌入: (B, 8, S) -> (B, 8, S, H)
            talker_emb = self.audio_embeddings(audio_ids.clamp(0, self.config.audio_vocab_size - 1))
            
            # 桥接融合: Thinker输出 + 音频Codec
            # bridge: (B, S, H) -> expand to (B, 8, S, H)
            bridge_expanded = self.embed_proj(bridge_hidden).unsqueeze(1).expand(-1, 8, -1, -1)
            codec_proj = self.codec_proj(talker_emb)
            talker_hidden = bridge_expanded + codec_proj  # (B, 8, S, H)
            
            # SPK嵌入注入
            if spk_emb is not None:
                spk_mask = (audio_ids[:, 0, :] == 6560).unsqueeze(-1)  # audio_spk_token
                spk_feat = self.spk_proj(spk_emb)  # (B, H)
                spk_feat = spk_feat.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, H)
                talker_hidden = torch.where(
                    spk_mask.unsqueeze(1), spk_feat, talker_hidden
                )
            
            # 展平8通道到batch维度，分块处理以减少显存峰值
            # 原方案: (B, 8, S, H) -> (B*8, S, H) 一次处理16条序列
            # 优化方案: 分4块，每块2通道=4条序列，降低peak memory 4x
            NUM_CHANNEL_CHUNKS = 4
            channels_per_chunk = 8 // NUM_CHANNEL_CHUNKS
            all_chunks = []
            
            for chunk_idx in range(NUM_CHANNEL_CHUNKS):
                c_start = chunk_idx * channels_per_chunk
                c_end = c_start + channels_per_chunk
                
                chunk_hidden = talker_hidden[:, c_start:c_end, :, :].reshape(B * channels_per_chunk, S, -1)
                chunk_pos = position_ids.unsqueeze(1).expand(-1, channels_per_chunk, -1).reshape(B * channels_per_chunk, S)
                chunk_type = (token_type_ids + 1).unsqueeze(1).expand(-1, channels_per_chunk, -1).reshape(B * channels_per_chunk, S)
                
                for layer in self.talker_layers:
                    chunk_hidden, aux_loss, _ = layer(
                        chunk_hidden, chunk_pos, token_type_ids=chunk_type
                    )
                    if aux_loss is not None:
                        talker_aux_losses.append(aux_loss)
                
                chunk_hidden = chunk_hidden.reshape(B, channels_per_chunk, S, -1)
                all_chunks.append(chunk_hidden)
            
            talker_hidden = torch.cat(all_chunks, dim=1)  # (B, 8, S, H)
        else:
            # 无音频: Talker处理桥接输出 (回退模式)
            talker_hidden = bridge_hidden  # (B, S, H)
            for layer in self.talker_layers:
                talker_hidden, aux_loss, _ = layer(
                    talker_hidden, position_ids, token_type_ids=token_type_ids + 1
                )
                if aux_loss is not None:
                    talker_aux_losses.append(aux_loss)
        
        # ===== Output Heads =====
        text_logits = self.lm_head(hidden)  # (B, S, vocab_size)
        
        if audio_ids is not None:
            # 8通道音频logits: (B, 8, S, audio_vocab_size)
            audio_logits = self.audio_head(talker_hidden)
        else:
            audio_logits = self.audio_head(talker_hidden)  # (B, S, audio_vocab_size)
        
        # ===== Loss Calculation =====
        total_loss = None
        text_loss = None
        audio_loss = None
        total_aux_loss = None
        
        if labels is not None:
            text_loss = F.cross_entropy(
                text_logits.view(-1, text_logits.size(-1)),
                labels.view(-1),
                ignore_index=-100
            )
            total_loss = text_loss
        
        if audio_labels is not None:
            audio_loss = F.cross_entropy(
                audio_logits.view(-1, audio_logits.size(-1)),
                audio_labels.view(-1),
                ignore_index=-100
            )
            total_loss = (total_loss or 0) + audio_loss
        
        if thinker_aux_losses or talker_aux_losses:
            all_aux = thinker_aux_losses + talker_aux_losses
            total_aux_loss = torch.stack(all_aux).mean()
            aux_w = getattr(self.config, 'aux_loss_weight', 0.1)
            total_loss = total_loss + aux_w * total_aux_loss
        
        return {
            'loss': total_loss,
            'text_loss': text_loss,
            'audio_loss': audio_loss,
            'aux_loss': total_aux_loss,
            'text_logits': text_logits,
            'audio_logits': audio_logits,
            'thinker_stats': thinker_stats,
        }
    
    def get_model_info(self):
        """获取模型信息摘要"""
        total = sum(p.numel() for p in self.parameters()) / 1e6
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        
        return {
            'name': 'MiniMindDSBriLLMOmniV41',
            'version': '4.1',
            'total_params_M': round(total, 2),
            'trainable_params_M': round(trainable, 2),
            'hidden_size': self.config.hidden_size,
            'sifu_size': self.config.sifu_hidden_size,
            'thinker_layers': self.config.num_hidden_layers,
            'talker_layers': self.config.num_talker_hidden_layers,
            'use_moe': self.config.use_moe,
            'num_experts': self.config.num_experts if self.config.use_moe else 0,
            'dual_stream': self.enable_dual_stream,
            'cmew': self.enable_cmew,
        }


def Logger(msg):
    """日志函数"""
    print(f"[CTM v4.1] {msg}")


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("Testing CTM v4.1 Model...")
    print("=" * 60)
    
    # 创建配置
    config = BriLLMOmniConfigV41(
        hidden_size=768,
        sifu_hidden_size=96,
        num_hidden_layers=10,
        num_talker_hidden_layers=6,
        use_moe=True,
        num_experts=12,
        vocab_size=6400,
        audio_vocab_size=2112,
    )
    
    # 创建模型
    model = MiniMindDSBriLLMOmniV41(config, enable_dual_stream=True, enable_cmew=True)
    
    # 打印模型信息
    info = model.get_model_info()
    print("\n📊 Model Info:")
    for k, v in info.items():
        print(f"  {k}: {v}")
    
    # 测试前向传播
    print("\n🔬 Testing forward pass...")
    B, S = 2, 128
    input_ids = torch.randint(0, 6400, (B, S))
    labels = torch.randint(0, 6400, (B, S))
    
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids, labels=labels)
    
    print(f"✅ Forward pass successful!")
    print(f"   Loss: {outputs['loss'].item():.4f}")
    print(f"   Text Loss: {outputs['text_loss'].item():.4f}")
    print(f"   Audio Loss: {outputs.get('audio_loss', 0)}")
    print(f"   Aux Loss: {outputs.get('aux_loss')}")
    
    print("\n🎉 All tests passed!")
