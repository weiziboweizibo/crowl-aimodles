#!/usr/bin/env python3
"""
BriLLM CTM PI A2A C v5.0 — UltraDeep Model Implementation
128层静态深度 × 128轮动态循环 = 双重深度推理引擎

特性:
- FP64高精度训练支持
- CPU优化（无GPU依赖）
- 自适应深度控制(ADC)
- MoE专家混合网络
- RoPE无限位置编码
- Gated Cumsum O(1)解码

作者: Auto-generated from v5.0 spec
日期: 2026-05-24
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List


# ============================================================
# 配置类
# ============================================================

@dataclass
class BriCTMConfigV50_UltraDeep:
    """
    v5.0 UltraDeep 配置 — 128层 × 128轮
    
    核心创新:
    - 静态深度: 1(Prelude) + 127(Talker) = 128层
    - 动态深度: T ≤ 128轮 (自适应)
    - 等价最大深度: 128 + 128×2 = 384层
    """
    
    # ===== 基础配置 =====
    model_type: str = "bri_llm_ctm_pi_a2a_c"
    vocab_size: int = 32003
    hidden_size: int = 896
    intermediate_size: int = 4864  # FFN中间维度
    
    # ===== 注意力头配置 =====
    num_attention_heads: int = 32
    num_key_value_heads: int = 8  # GQA分组注意力
    
    # ===== MoE 配置 =====
    num_experts: int = 16
    num_experts_per_tok: int = 2  # Top-2路由
    expert_hidden_factor: float = 1.3
    
    # ===== 层数配置 (v5.0 核心!) =====
    prelude_layers: int = 1          # 前奏层数
    talker_layers: int = 127         # 表达层数 (总计128静态层)
    total_static_depth: int = 128    # 静态总深度
    
    # ===== 循环配置 =====
    enable_adc_loop: bool = True
    max_loop_depth: int = 128        # 循环硬上限
    min_loop_depth: int = 1          # 最小循环
    default_initial_depth: int = 12  # 默认初始估计
    loop_hidden_size: int = 512      # 循环状态维度
    
    # ===== ADC Head 配置 =====
    adc_init_continue_bias: float = -0.5
    adc_gumbel_temp_init: float = 0.67
    adc_spike_threshold: float = 0.3
    adc_loss_weight: float = 0.05
    efficiency_loss_weight: float = 0.02
    
    # ===== 数值稳定性 (FP64优化) =====
    layer_norm_eps: float = 1e-12       # LN epsilon
    rmsnorm_eps: float = 1e-12          # RMSNorm epsilon
    attn_norm_eps: float = 1e-10        # 注意力归一化epsilon
    adamw_eps: float = 1e-10            # AdamW epsilon
    grad_clip_norm: float = 1.0         # 梯度裁剪范数
    init_std: float = 0.02              # 初始化标准差
    
    # ===== 特殊初始化 (超深网络必需) =====
    use_orthogonal_init: bool = True    # 正交初始化
    use_scaled_residual: bool = True    # 缩放残差
    residual_scale_init: float = 0.1    # 初始残差缩放因子
    
    # ===== 音频配置 =====
    audio_num_mel_bins: int = 100
    audio_vocab_size: int = 1024 + 1   # 音频码本大小
    
    # ===== 训练配置 =====
    torch_dtype: str = "float64"        # FP64高精度!
    use_gradient_checkpointing: bool = True
    checkpoint_every_n_layers: int = 4


# ============================================================
# 基础组件
# ============================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (FP64优化版)"""
    
    def __init__(self, dim: int, eps: float = 1e-12):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        dtype = x.dtype
        x = x.float() if dtype != torch.float64 else x
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) - 支持无限长度"""
    
    def __init__(self, dim: int, max_position_embeddings: int = 1000000, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len_cached = max_position_embeddings
        self._set_cos_sin_cache()
    
    def _set_cos_sin_cache(self):
        t = torch.arange(self.max_seq_len_cached, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(torch.float64), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(torch.float64), persistent=False)
    
    def forward(self, seq_len: int):
        return (
            self.cos_cached[:seq_len].to(torch.float64),
            self.sin_cached[:seq_len].to(torch.float64),
        )


def rotate_half(x):
    """Rotary embedding helper"""
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary embeddings to q and k"""
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, S, D/2)
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    def apply(x):
        return (x * cos) + (rotate_half(x) * sin)
    
    return apply(q), apply(k)


# ============================================================
# 核心组件: InfiniteSiFuBlockV50 (单层)
# ============================================================

class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention with RoPE"""
    
    def __init__(self, embed_dim: int, num_heads: int, num_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.n_rep = num_heads // num_kv_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.dropout = dropout
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x, rope=None, **kwargs):
        B, S, _ = x.shape
        
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        if rope is not None:
            cos, sin = rope
            seq_len = S
            q, k = apply_rotary_pos_emb(q, k, cos[:seq_len], sin[:seq_len])
        
        # Expand KV heads for GQA
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        
        # Attention
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Causal mask
        causal_mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
        attn_weights = attn_weights.masked_fill(causal_mask[None, None], float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float64)
        
        if self.dropout > 0 and self.training:
            attn_weights = F.dropout(attn_weights, p=self.dropout)
        
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, S, self.embed_dim)
        
        return self.o_proj(attn_output)


class MOEFeedForwardV50(nn.Module):
    """MoE Feed Forward Network for main layers"""
    
    def __init__(self, hidden_size: int, intermediate_size: int, 
                 num_experts: int = 16, num_experts_per_tok: int = 2,
                 expert_hidden_factor: float = 1.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        
        # Expert dimension
        expert_dim = int(intermediate_size * expert_hidden_factor)
        
        # Router
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        
        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, expert_dim, bias=False),
                nn.GELU(),
                nn.Linear(expert_dim, hidden_size, bias=False),
            )
            for _ in range(num_experts)
        ])
    
    def forward(self, x):
        B, S, H = x.shape
        
        # Routing
        gate_logits = self.gate(x)  # (B, S, E)
        weights = F.softmax(gate_logits, dim=-1, dtype=torch.float64)
        topk_weights, topk_indices = torch.topk(weights, self.num_experts_per_tok, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)  # Normalize
        
        # Process by experts
        output = torch.zeros_like(x)
        aux_loss = None
        
        for i, expert in enumerate(self.experts):
            mask = (topk_indices == i).any(dim=-1)  # (B, S)
            if not mask.any():
                continue
            
            expert_input = x[mask]  # (N, H)
            expert_out = expert(expert_input)  # (N, H)
            
            # Gather weights for this expert
            expert_weight = topk_weights[mask]  # (N, K)
            weight_for_this = expert_weight[:, [topk_indices[mask] == i]]  # (N, 1)
            
            output[mask] += (expert_out * weight_for_this).sum(dim=1)
        
        # Load balancing loss (simplified)
        routing_weights = gate_logits.view(-1, self.num_experts)
        aux_loss = (routing_weights.mean(dim=0) * routing_weights.mean(dim=0)).mean()
        
        return output, aux_loss


class LightMoELayer(nn.Module):
    """Lightweight MoE for Recurrent Block"""
    
    def __init__(self, embed_dim: int, intermediate_dim: int, n_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.gate = nn.Linear(embed_dim, n_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, intermediate_dim, bias=False),
                nn.GELU(),
                nn.Linear(intermediate_dim, embed_dim, bias=False),
            )
            for _ in range(n_experts)
        ])
        self.n_experts = n_experts
        self.top_k = top_k
    
    def forward(self, x):
        B, S, D = x.shape
        gate_logits = self.gate(x)
        weights = F.softmax(gate_logits, dim=-1, dtype=torch.float64)
        topk_weights, topk_indices = torch.topk(weights, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = topk_indices == i
            if mask.any():
                expert_out = expert(x[mask])
                w = topk_weights.masked_fill(~mask, 0).sum(dim=-1, keepdim=True)[mask]
                output[mask] += (expert_out * w)
        
        aux_loss = (gate_logits.view(-1, self.n_experts).var(dim=0)).mean()
        return output, aux_loss


class InfiniteSiFuBlockV50(nn.Module):
    """
    v5.0 SiFuBlock — 单个Transformer块 (增强版，FP64优化)
    
    针对128层深度优化的改进:
    1. Pre-Norm (比Post-Norm更适合超深网络)
    2. 可学习残差缩放 (防止梯度爆炸/消失)
    3. RMSNorm替代LayerNorm (数值稳定性更好)
    """
    
    def __init__(self, config, layer_idx: int, is_thinker: bool = True,
                 use_residual_scaling: bool = False, layer_scale_init: float = 1.0):
        super().__init__()
        H = config.hidden_size
        n_heads = config.num_attention_heads
        n_kv_heads = config.num_key_value_heads
        
        self.layer_idx = layer_idx
        self.is_thinker = is_thinker
        
        # Pre-LayerNorms
        self.norm1 = RMSNorm(H, eps=config.layer_norm_eps)
        self.norm2 = RMSNorm(H, eps=config.layer_norm_eps)
        
        # Multi-Head Attention with GQA
        self.attn = GroupedQueryAttention(
            embed_dim=H,
            num_heads=n_heads,
            num_kv_heads=n_kv_heads,
            dropout=0.0,
        )
        
        # MoE FFN
        self.ffn = MOEFeedForwardV50(
            hidden_size=H,
            intermediate_size=config.intermediate_size,
            num_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            expert_hidden_factor=config.expert_hidden_factor,
        )
        
        # 可学习残差缩放 (超深网络关键!)
        if use_residual_scaling:
            self.residual_scale_attn = nn.Parameter(torch.tensor(layer_scale_init, dtype=torch.float64))
            self.residual_scale_ffn = nn.Parameter(torch.tensor(layer_scale_init, dtype=torch.float64))
        else:
            self.residual_scale_attn = 1.0
            self.residual_scale_ffn = 1.0
    
    def forward(self, x, rope=None, **kwargs):
        B, S, _ = x.shape
        
        # Sub-layer 1: Attention with Residual
        normed_x = self.norm1(x)
        attn_out = self.attn(normed_x, rope=rope)
        
        if isinstance(self.residual_scale_attn, nn.Parameter):
            x = x + self.residual_scale_attn * attn_out
        else:
            x = x + attn_out
        
        # Sub-layer 2: FFN with Residual
        normed_x = self.norm2(x)
        ffn_out, moe_aux_loss = self.ffn(normed_x)
        
        if isinstance(self.residual_scale_ffn, nn.Parameter):
            x = x + self.residual_scale_ffn * ffn_out
        else:
            x = x + ffn_out
        
        return x, moe_aux_loss


# ============================================================
# 循环核心组件
# ============================================================

class BridgeLayerV50(nn.Module):
    """Bridge Layer - 压缩历史, 注入全局信息"""
    
    def __init__(self, config):
        super().__init__()
        H = config.hidden_size
        
        self.gated_cumsum = nn.Sequential(
            nn.Linear(H, H),
            nn.Sigmoid(),
        )
        self.global_context = nn.MultiheadAttention(H, 8, batch_first=True, dropout=0.1)
        self.norm = RMSNorm(H, eps=config.rmsnorm_eps)
    
    def forward(self, x, rope=None, **kwargs):
        # Gated Cumsum compression
        gate = self.gated_cumsum(x)
        compressed = x * gate
        
        # Global context encoding
        ctx, _ = self.global_context(compressed, compressed, compressed)
        
        return self.norm(x + 0.1 * ctx)


class RecurrentBlockV50_UltraDeep(nn.Module):
    """
    v5.0 超深循环块 — 所有T轮共享同一组权重
    
    关键特性:
    1. LSTM-style门控状态更新 (防信息丢失)
    2. 原始输入重注入 (Prelude编码)
    3. 每轮不同的MoE路由 (通过routing_key调制)
    4. DeepRefine自注意力 (精细化内部表示)
    """
    
    def __init__(self, config):
        super().__init__()
        H = config.hidden_size
        D = config.loop_hidden_size
        
        self.D_loop = D
        
        # 1. LSTM-style Gate
        self.state_gate_forget = nn.Linear(D + D, D)
        self.state_gate_input = nn.Linear(D + D, D)
        self.state_gate_cell = nn.Linear(D + D, D)
        
        # 2. Context Reinjection
        self.reinject_proj = nn.Linear(D, D)
        self.reinject_gate = nn.Sequential(
            nn.Linear(D * 2, 1),
            nn.Sigmoid()
        )
        
        # 3. DeepRefine Self-Attention
        self.refine_attn = nn.MultiheadAttention(D, 8, batch_first=True, dropout=0.1)
        
        # 4. Adaptive MoE (Lightweight)
        self.loop_moe = LightMoELayer(D, D * 4, n_experts=8, top_k=2)
        
        # 5. Output Projection
        self.output_proj = nn.Linear(D, H)
        
        # Normalization
        self.ln_in = RMSNorm(D, eps=1e-12)
        self.ln_out = RMSNorm(H, eps=1e-12)
        
        # Loop key embedding
        self.loop_key_embed = nn.Embedding(256, D)
    
    def forward(self, h_prev, e_prelude, loop_idx: int):
        B, S, D = h_prev.shape
        
        # Concatenate previous state and original input
        combined = torch.cat([h_prev, e_prelude], dim=-1)
        
        # LSTM-style gated update
        f = torch.sigmoid(self.state_gate_forget(combined))
        i = torch.sigmoid(self.state_gate_input(combined))
        c_tilde = torch.tanh(self.state_gate_cell(combined))
        candidate = i * c_tilde
        
        # Context reinjection (prevent forgetting original info)
        reinject_strength = self.reinject_gate(
            torch.cat([h_prev.mean(1, keepdim=True).expand(-1, S, -1),
                     e_prelude.mean(1, keepdim=True).expand(-1, S, -1)], dim=-1)
        )
        reinjected_info = reinject_strength * self.reinject_proj(e_prelude)
        
        # Final state update
        h_raw = f * h_prev + candidate + reinjected_info
        h_normed = self.ln_in(h_raw)
        
        # DeepRefine attention
        h_refined, _ = self.refine_attn(h_normed, h_normed, h_normed)
        h_after_refine = h_normed + 0.1 * h_refined
        
        # Adaptive MoE with loop key modulation
        key_emb = self.loop_key_embed(loop_idx % 256)
        h_moefied = h_after_refine + key_emb.unsqueeze(0).unsqueeze(0)
        h_moe, aux_loss = self.loop_moe(h_moefied)
        
        # Output projection back to main dimension
        output = self.ln_out(self.output_proj(h_moe))
        
        return output, aux_loss


class AdaptiveDepthControllerV50(nn.Module):
    """
    v5.0 自适应深度控制器 — 决定何时停止循环
    
    参数量: ~115K
    """
    
    def __init__(self, hidden_size: int, loop_state_dim: int, 
                 max_depth: int = 128, min_depth: int = 1,
                 init_continue_bias: float = -0.5):
        super().__init__()
        H = hidden_size
        D = loop_state_dim
        self.T_max = max_depth
        self.T_min = min_depth
        
        # 1. Complexity Estimator (3D)
        self.complexity_estimator = nn.Sequential(
            nn.Linear(H * 2 + 1, H // 4),
            nn.GELU(),
            nn.Linear(H // 4, 3),  # [uncertainty, difficulty, novelty]
        )
        
        # 2. Continuation Gate
        self.cont_gate = nn.Sequential(
            nn.Linear(H + 3, H // 8),
            nn.Tanh(),
            nn.Linear(H // 8, 1),
            nn.Sigmoid(),
        )
        self.cont_gate[-1].bias.data.fill_(init_continue_bias)
        
        # 3. Depth Adjuster
        self.depth_adjuster = nn.Sequential(
            nn.Linear(H + 3, H // 8),
            nn.GELU(),
            nn.Linear(H // 8, 1),
            nn.Softplus(),  # Δt >= 0
        )
        
        # 4. Confidence Scorer
        self.confidence_scorer = nn.Linear(H, 1)
        
        # 5. Learnable temperature (Gumbel-Softmax)
        self.gumbel_temp = nn.Parameter(torch.tensor(0.67, dtype=torch.float64))
    
    def forward(self, h_current, h_prev, t: int, T_remaining: int):
        B, S, H = h_current.shape
        
        # Construct input
        if h_prev is not None:
            state_diff = h_current - h_prev
            t_normalized = torch.full((B, S, 1), t / self.T_max, 
                                   device=h_current.device, dtype=h_current.dtype)
            concat_input = torch.cat([h_current, state_diff, t_normalized], dim=-1)
        else:
            zero_prev = torch.zeros_like(h_current)
            t_zero = torch.zeros(B, S, 1, device=h_current.device, dtype=h_current.dtype)
            concat_input = torch.cat([h_current, zero_prev, t_zero], dim=-1)
        
        # 1. Estimate complexity
        raw_complexity = self.complexity_estimator(concat_input)
        complexity_vec = raw_complexity.mean(dim=1)
        uncertainty = complexity_vec[:, 0]
        difficulty = complexity_vec[:, 1]
        novelty = complexity_vec[:, 2]
        
        # 2. Continuation gate
        cont_input = torch.cat([h_current.mean(1), complexity_vec], dim=-1)
        sigma_cont = self.cont_gate(cont_input).squeeze(-1)
        
        # 3. Depth adjustment
        delta_t_raw = self.depth_adjuster(cont_input).squeeze(-1)
        delta_t = delta_t_raw.clamp(min=0, max=T_remaining - self.T_min).mean().item()
        
        # 4. Confidence scoring
        confidence = torch.sigmoid(self.confidence_scorer(h_current.mean(1))).squeeze(-1)
        
        # 5. Decision logic
        high_conf = (confidence > 0.95).float().mean()
        high_uncertain = (uncertainty > 0.8).float().mean()
        high_novelty = (novelty > 0.7).float().mean()
        reached_min = (t >= self.T_min).float()
        
        logit_continue = torch.log(sigma_cont.clamp(min=1e-8) + 1e-8)
        logit_stop = torch.log((1 - sigma_cont).clamp(min=1e-8) + 1e-8)
        logit_continue = logit_continue + \
            2.0 * high_uncertain + 1.5 * high_novelty - 3.0 * high_conf * reached_min
        
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logit_continue) + 1e-8) + 1e-8)
        prob_continue = torch.sigmoid((logit_continue + gumbel_noise) / self.gumbel_temp)
        
        continue_flag = (prob_continue > 0.5).any().item() and (t < T_remaining + delta_t)
        
        info = {
            'uncertainty': uncertainty,
            'difficulty': difficulty,
            'novelty': novelty,
            'sigma_cont': sigma_cont,
            'delta_t': delta_t,
            'prob_continue': prob_continue,
            'confidence': confidence,
        }
        
        return continue_flag, confidence, delta_t, info


class DepthAggregatorV50(nn.Module):
    """
    v5.0 深度聚合器 — 将多轮循环状态聚合为单一表示
    
    策略: Confidence-Weighted Aggregation + Skip Connection
    """
    
    def __init__(self, input_dim: int, output_dim: int, max_depth: int = 128):
        super().__init__()
        self.max_depth = max_depth
        
        self.aggregate_proj = nn.Linear(input_dim, output_dim)
        self.final_norm = RMSNorm(output_dim, eps=1e-12)
        self.skip_proj = nn.Linear(output_dim, output_dim)
        self.skip_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    
    def forward(self, h_prelude, loop_states: List, confidences: List[float]):
        if not loop_states:
            return self.final_norm(h_prelude)
        
        T_actual = len(loop_states)
        
        conf_tensor = torch.tensor(confidences, device=h_prelude.device, dtype=h_prelude.dtype)
        weights = F.softmax(conf_tensor, dim=0)
        
        h_stack = torch.stack(loop_states, dim=0)
        weighted_sum = (weights.view(T_actual, 1, 1, 1) * h_stack).sum(dim=0)
        
        h_agg = self.aggregate_proj(weighted_sum)
        
        skip_contribution = torch.sigmoid(self.skip_gate) * self.skip_proj(h_prelude)
        h_combined = h_agg + skip_contribution
        
        return self.final_norm(h_combined)


# ============================================================
# 主模型类
# ============================================================

class MiniMindDSBriLLMOmniV50_UltraDeep(nn.Module):
    """
    BriLLM CTM PI A2A C v5.0 — UltraDeep版
    
    架构:
    - 1层 Prelude (前奏)
    - T ≤ 128轮 Adaptive Recurrent Core (自适应循环核心)
    - 127层 Talker (表达)
    
    总等效深度: 最高 128 + 128×2 = 384层!
    支持FP64高精度训练
    """
    
    def __init__(self, config: BriCTMConfigV50_UltraDeep):
        super().__init__()
        self.config = config
        H = config.hidden_size
        D_loop = config.loop_hidden_size
        
        # 1. EMBEDDING LAYER
        self.token_embedding = nn.Embedding(config.vocab_size, H)
        
        # Audio projection (Mel spectrogram -> H)
        self.audio_proj = nn.Sequential(
            nn.Conv1d(config.audio_num_mel_bins, H, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(H, H, kernel_size=3, padding=1),
        )
        
        # RoPE Position Encoding
        self.rope = RotaryEmbedding(
            dim=H // config.num_attention_heads,
            max_position_embeddings=int(1e9),
        )
        
        # Modality tokens
        self.modality_tokens = nn.Parameter(torch.randn(4, H, dtype=torch.float64))
        
        # 2. BRIDGE LAYER
        self.bridge = BridgeLayerV50(config)
        
        # 3. PRELUDE BLOCK (Layer 0)
        assert config.prelude_layers == 1
        self.prelude = InfiniteSiFuBlockV50(
            config, layer_idx=0, is_thinker=True,
            use_residual_scaling=True,
        )
        
        # Loop state projection
        self.preloop_proj = nn.Linear(H, D_loop)
        
        # 4. ADAPTIVE RECURRENT CORE
        if config.enable_adc_loop:
            self.recurrent_block = RecurrentBlockV50_UltraDeep(config)
            self.adc_head = AdaptiveDepthControllerV50(
                hidden_size=H,
                loop_state_dim=D_loop,
                max_depth=config.max_loop_depth,
                min_depth=config.min_loop_depth,
                init_continue_bias=config.adc_init_continue_bias,
            )
            
            self.spike_detector = MidTaskComplexitySpikeDetector(
                window_size=5,
                spike_threshold=config.adc_spike_threshold,
            ) if hasattr(config, 'adc_spike_threshold') else None
            
            self.loop_state_init = nn.Parameter(torch.zeros(1, 1, D_loop, dtype=torch.float64))
        
        # 5. DEPTH AGGREGATOR
        self.depth_aggregator = DepthAggregatorV50(
            input_dim=D_loop,
            output_dim=H,
            max_depth=config.max_loop_depth,
        )
        
        # 6. ULTRA-DEEP TALKER STACK (127 Layers)
        assert config.talker_layers == 127
        self.talker_layers = nn.ModuleList([
            InfiniteSiFuBlockV50(
                config,
                layer_idx=i,
                is_thinker=False,
                use_residual_scaling=True,
                layer_scale_init=math.sqrt(1.0 / (i + 1)),
            )
            for i in range(1, config.talker_layers + 1)
        ])
        
        # Final Norm
        self.final_norm = RMSNorm(H, eps=config.rmsnorm_eps)
        
        # 7. OUTPUT HEADS
        self.lm_head = nn.Linear(H, config.vocab_size, bias=False)
        self.audio_head = nn.Linear(H, config.audio_vocab_size, bias=False)
        
        # Initialize weights
        self._init_weights()
        self._print_model_info()
    
    def _print_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print("=" * 80)
        print(f"🧠 BriLLM CTM PI A2A C v5.0 UltraDeep")
        print("=" * 80)
        print(f"  Static Layers: {self.config.total_static_depth}")
        print(f"    ├── Prelude: {self.config.prelude_layers} layer(s)")
        print(f"    └── Talker:   {self.config.talker_layers} layers")
        print(f"  Loop Config:")
        print(f"    ├── Max Depth: T_max = {self.config.max_loop_depth}")
        print(f"    └── Default Initial: T_init = {self.config.default_initial_depth}")
        print(f"  Effective Max Depth: {self.config.total_static_depth + self.config.max_loop_depth * 2}")
        print(f"  Parameters:")
        print(f"    ├── Total: {total_params / 1e9:.3f}B")
        print(f"    └── Trainable: {trainable_params / 1e9:.3f}B")
        print(f"  Precision: {self.config.torch_dtype}")
        print("=" * 80)
    
    def _init_weights(self):
        """Special initialization for ultra-deep networks"""
        for name, param in self.named_parameters():
            if 'embedding' in name or 'lm_head' in name or 'audio_head' in name:
                nn.init.normal_(param, mean=0.0, std=self.config.init_std)
            elif 'weight' in name and param.dim() >= 2:
                if self.config.use_orthogonal_init and ('attn' in name or 'ffn' in name or 'gate' in name):
                    nn.init.orthogonal_(param, gain=1.0)
                elif 'conv' in name:
                    nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                else:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
            elif 'residual_scale' in name:
                nn.init.constant_(param, self.config.residual_scale_init)
    
    def forward(self, input_ids, labels=None, audio_labels=None,
                audio_inputs=None, audio_lens=None,
                position_ids=None, **kwargs):
        """
        Args:
            input_ids: (B, 9, S) — 9通道输入 (文本token + 8音频通道)
            labels: (B, S) 文本标签
            audio_labels: (B, 8, S) 音频标签
            audio_inputs: (B, 9, S_audio) 或 None 音频特征
            audio_lens: (B,) 或 None 音频长度
            position_ids: (B, S) 位置ID (可为任意非负整数!)
        
        Returns:
            Dict containing:
            - loss: Total training loss
            - text_logits: (B, S-1, V) Text token predictions
            - audio_logits: (B, S-1, audio_V) Audio token predictions  
            - text_loss: Scalar text CE loss
            - audio_loss: Scalar audio CE loss
            - meta: Dict with loop depth info
        """
        device = input_ids.device
        config = self.config
        
        # Handle input dimensions
        if input_ids.dim() == 3 and input_ids.size(1) == 9:
            # Input format: (B, 9, S) → transpose to (B, S, 9)
            B = input_ids.size(0)
            num_channels = input_ids.size(1)
            S = input_ids.size(2)
            
            input_ids = input_ids.transpose(1, 2)  # (B, 9, S) → (B, S, 9)
        else:
            B, S, _ = input_ids.shape
        
        if position_ids is None:
            position_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)
        
        # Extract text IDs (channel 0)
        text_ids = input_ids[..., 0]
        text_ids = text_ids.clamp(0, config.vocab_size - 1)
        
        # Stage 1: EMBEDDING
        hidden = self.token_embedding(text_ids)  # (B, S, H)
        
        # Add position info via RoPE
        rope = self.rope(S)
        
        # Stage 2: BRIDGE
        h_bridge = self.bridge(hidden, rope=rope)
        
        # Stage 3: PRELUDE (Layer 0)
        h_prelude, prelude_aux = self.prelude(h_bridge, rope=rope)
        
        # Project to loop dimension
        e_prelude = self.preloop_proj(h_prelude)  # (B, S, D_loop)
        
        # Stage 4: ADAPTIVE RECURRENT LOOP (T ≤ 128)
        if not config.enable_adc_loop:
            loop_states = []
            confidences = []
            actual_T = 0
            meta = {'actual_depth': 0}
            h_loop_output = h_prelude
            all_aux_losses = []
        else:
            # Initialize loop state
            h_prev = self.loop_state_init.expand(B, S, -1)
            
            # Initial depth estimation (heuristic based on sequence length)
            T_initial = min(max(S // 30, config.default_initial_depth), config.max_loop_depth)
            T_budget = T_initial
            
            loop_states = []
            confidences = []
            aux_losses = []
            meta = {'initial_estimate': T_initial, 'adjustments': []}
            
            for t in range(1, config.max_loop_depth + 1):
                # 4a. Recurrent Block computation
                h_t, loop_aux = self.recurrent_block(h_prev, e_prelude, t)
                aux_losses.append(loop_aux)
                
                # 4b. ADC Decision
                continue_flag, confidence, delta_t, adc_info = \
                    self.adc_head(h_t, h_prev if t > 1 else None, t, T_budget - t)
                
                # Record state
                loop_states.append(h_t.detach())  # Detach to save memory
                confidences.append(confidence.item())
                meta['adjustments'].append({
                    'round': t,
                    'confidence': confidence.item(),
                })
                
                # Update state
                h_prev = h_t
                
                # Termination check
                if not continue_flag:
                    break
                
                if t >= T_budget:
                    break
            
            actual_T = len(loop_states)
            meta['actual_depth'] = actual_T
            meta['final_confidence'] = confidences[-1] if confidences else 0.0
            meta['efficiency'] = actual_T / config.max_loop_depth
            
            # Aggregate loop states
            h_loop_output = self.depth_aggregator(h_prelude, loop_states, confidences)
            all_aux_losses = aux_losses
        
        # Stage 5: ULTRA-DEEP TALKER (127 Layers)
        h = h_loop_output
        talker_aux_losses = []
        
        for layer_idx, talker_block in enumerate(self.talker_layers, start=1):
            if config.use_gradient_checkpointing and self.training:
                def create_custom_forward(block):
                    def custom_forward(*inputs):
                        return block(inputs[0], rope=inputs[1])
                    return custom_forward
                
                h, aux = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(talker_block), h, rope,
                    use_reentrant=False
                )
            else:
                h, aux = talker_block(h, rope=rope)
            
            if aux is not None:
                talker_aux_losses.append(aux)
        
        # Final normalization
        h = self.final_norm(h)
        
        # Stage 6: OUTPUT HEADS
        lm_logits = self.lm_head(h)  # (B, S, V_text)
        audio_logits = self.audio_head(h)  # (B, S, V_audio)
        
        # Loss calculation
        loss = None
        text_loss = None
        audio_loss_val = None
        
        if labels is not None:
            # Text loss
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            text_loss = F.cross_entropy(
                shift_logits.view(-1, config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )
            
            loss = text_loss
            
            # Audio loss
            if audio_labels is not None:
                al_shift = audio_logits[..., :-1, :].contiguous()
                al_label = audio_labels[..., 1:, :].contiguous()
                
                # Ensure length match
                seq_len_logits = al_shift.size(1)
                seq_len_labels = al_label.size(2) if al_label.dim() == 3 else al_label.size(1)
                min_seq_len = min(seq_len_logits, seq_len_labels)
                
                if seq_len_logits != seq_len_labels:
                    al_shift = al_shift[:, :min_seq_len, :]
                    if al_label.dim() == 3:
                        al_label = al_label[:, :, :min_seq_len]
                    else:
                        al_label = al_label[:, :min_seq_len]
                
                if al_label.dim() == 3 and al_label.size(1) > 1:
                    # Multi-channel audio labels
                    num_channels = al_label.size(1)
                    channel_losses = []
                    
                    for ch in range(num_channels):
                        ch_label = al_label[:, ch, :].contiguous()
                        if (ch_label != -100).sum() > 0:
                            ch_loss = F.cross_entropy(
                                al_shift.contiguous().view(-1, config.audio_vocab_size),
                                ch_label.contiguous().view(-1),
                                ignore_index=-100
                            )
                            channel_losses.append(ch_loss)
                    
                    if channel_losses:
                        audio_loss_val = torch.stack(channel_losses).mean()
                    else:
                        audio_loss_val = torch.tensor(0.0, device=device)
                else:
                    audio_loss_val = F.cross_entropy(
                        al_shift.view(-1, config.audio_vocab_size),
                        al_label.view(-1),
                        ignore_index=-100
                    )
                
                loss = loss + audio_loss_val
            
            # MoE auxiliary losses
            all_aux = talker_aux_losses + (all_aux_losses if 'all_aux_losses' in dir() else [])
            if all_aux:
                moe_loss = sum(all_aux) / len(all_aux)
                loss = loss + config.adc_loss_weight * moe_loss
            
            # Efficiency loss (encourage early stopping)
            if config.enable_adc_loop and meta.get('efficiency', 0) > 0:
                eff_penalty = config.efficiency_loss_weight * meta['efficiency']
                loss = loss + eff_penalty
        
        return {
            'loss': loss,
            'text_logits': lm_logits,
            'audio_logits': audio_logits,
            'text_loss': text_loss,
            'audio_loss': audio_loss_val,
            'meta': meta,
        }


# ============================================================
# 辅助类
# ============================================================

class MidTaskComplexitySpikeDetector:
    """Spike detector for mid-task complexity changes"""
    
    def __init__(self, window_size: int = 5, spike_threshold: float = 0.3):
        self.window_size = window_size
        self.threshold = spike_threshold
        self.history = []
    
    def detect_spike(self, current_difficulty: float, history: list = None):
        if history is None:
            history = self.history
        
        self.history.append(current_difficulty)
        if len(self.history) > self.window_size:
            self.history.pop(0)
        
        if len(self.history) < self.window_size:
            return False, 0.0, 0
        
        recent_avg = sum(self.history[-self.window_size:]) / self.window_size
        older_avg = sum(self.history[:-self.window_size]) / len(self.history[:-self.window_size])
        
        magnitude = abs(current_difficulty - recent_avg)
        
        if magnitude > self.threshold and current_difficulty > recent_avg * 1.5:
            extra_loops = min(int(magnitude * 10), 20)
            return True, magnitude, extra_loops
        
        return False, 0.0, 0


def estimate_initial_depth_fast(input_ids, default: int = 12):
    """Fast heuristic for initial loop depth estimation"""
    # Simple heuristic: longer sequences may need more thinking
    if input_ids.dim() >= 2:
        S = input_ids.size(-1)
        if S < 100:
            return 4
        elif S < 300:
            return 8
        elif S < 500:
            return 12
        else:
            return 16
    return default


# ============================================================
# 测试入口
# ============================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🧪 Testing BriLLM CTM PI A2A C v5.0 UltraDeep Model")
    print("=" * 80)
    
    # Create config
    config = BriCTMConfigV50_UltraDeep(
        vocab_size=6400,
        hidden_size=896,
        prelude_layers=1,
        talker_layers=127,
        enable_adc_loop=True,
        max_loop_depth=128,
        torch_dtype="float64",
    )
    
    # Create model
    model = MiniMindDSBriLLMOmniV50_UltraDeep(config)
    
    # Test forward pass
    B, S = 2, 350
    input_ids = torch.randint(0, config.vocab_size, (B, 9, S), dtype=torch.long)
    labels = torch.randint(0, config.vocab_size, (B, S), dtype=torch.long)
    labels[:, :30] = -100
    
    audio_labels = torch.randint(0, config.audio_vocab_size, (B, 8, S), dtype=torch.long)
    audio_labels[:, :, :30] = -100
    
    print(f"\n📊 Input shape: {input_ids.shape}")
    print(f"📊 Labels shape: {labels.shape}")
    print(f"📊 Audio Labels shape: {audio_labels.shape}")
    
    model.eval()
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            labels=labels,
            audio_labels=audio_labels,
        )
    
    print(f"\n✅ Forward pass successful!")
    print(f"   Loss: {outputs['loss'].item():.6f}" if outputs['loss'] is not None else "   Loss: None")
    print(f"   Text Loss: {outputs['text_loss'].item():.6f}" if outputs.get('text_loss') is not None else "")
    print(f"   Audio Loss: {outputs['audio_loss'].item():.6f}" if outputs.get('audio_loss') is not None else "")
    print(f"   Meta: {outputs['meta']}")
