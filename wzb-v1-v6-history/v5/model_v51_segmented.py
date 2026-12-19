#!/usr/bin/env python3
"""
BriLLM CTM PI A2A C v5.1 — 分段式自适应循环架构 (Segmented Adaptive Loop)

严格按照文档附录A (L1556-2524) 实现:

架构:
- 1层 Prelude (前奏)
- 8个Segmented Loop (A-H, 各有独立循环上限)
- 7个Pass-through (静态传播)
- 1个Final Pass (输出准备)

核心创新:
- 分布式循环 (vs v5.0的集中式)
- 分段T_max: [128, 32, 64, 32, 64, 32, 64, 128]
- 预估等效深度: 4,963层 (理论) / 400-800层 (典型)
- 参数量: ~27.28B (+0.5% vs v5.0)
- 显存增加: +0.03% (完全可以忽略)

CPU FP32内存估算:
- 参数: 27.28B × 4 bytes = 109 GB
- AdamW: 218 GB
- 梯度: 109 GB
- 激活值: ~20-30 GB (需要gradient checkpointing)
- 总计: ~450-500 GB < 1TB ✅

文档参考: Bri CTM PI A2A C v5.0.md L1556-2524
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


# ============================================================
# 配置类
# ============================================================

@dataclass
class BriCTMV51Config:
    """
    v5.1 分段式循环配置
    
    继承v5.0的所有配置, 新增:
    - 分段定义 (segments_config)
    - 每段独立的ADC控制器
    - 段间信息传递机制
    """
    
    # 基础配置
    vocab_size: int = 6400
    hidden_size: int = 896
    intermediate_size: int = 4864
    
    # 注意力
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    
    # MoE
    num_experts: int = 16
    num_experts_per_tok: int = 2
    expert_hidden_factor: float = 1.3
    
    # 层数
    prelude_layers: int = 1
    talker_layers: int = 127
    total_static_depth: int = 128
    
    # 循环配置
    enable_adc_loop: bool = True
    loop_hidden_size: int = 896  # 循环状态维度（应与hidden_size一致）
    
    # 音频
    audio_vocab_size: int = 1025
    audio_num_mel_bins: int = 100
    
    # 数值稳定性
    layer_norm_eps: float = 1e-12
    rmsnorm_eps: float = 1e-12
    init_std: float = 0.02
    
    # ===== v5.1 新增配置 =====
    
    # 分段循环配置
    enable_segmented_loop: bool = True
    
    # 分段定义 (8个Segment + 7个Pass + Final)
    segments_config: List[Dict] = field(default_factory=lambda: [
        {'name': 'A',  'start': 2,  'end': 9,   'max_loops': 128, 'role': 'deep_perception'},
        {'name': 'B',  'start': 18, 'end': 25,  'max_loops': 32,  'role': 'shallow_reasoning'},
        {'name': 'C',  'start': 34, 'end': 41,  'max_loops': 64,  'role': 'moderate_iteration'},
        {'name': 'D',  'start': 50, 'end': 57,  'max_loops': 32,  'role': 'efficiency_check'},
        {'name': 'E',  'start': 66, 'end': 73,  'max_loops': 64,  'role': 'deep_reasoning'},
        {'name': 'F',  'start': 82, 'end': 89,  'max_loops': 32,  'role': 'structure_verify'},
        {'name': 'G',  'start': 98, 'end': 105, 'max_loops': 64,  'role': 'complex_analysis'},
        {'name': 'H',  'start': 114,'end': 121, 'max_loops': 128, 'role': 'ultimate_thinking'},
    ])
    
    # Pass-through段 (不循环, 正常传播)
    pass_through_configs: List[Dict] = field(default_factory=lambda: [
        {'name': 'Pass-1', 'start': 10, 'end': 17},
        {'name': 'Pass-2', 'start': 26, 'end': 33},
        {'name': 'Pass-3', 'start': 42, 'end': 49},
        {'name': 'Pass-4', 'start': 58, 'end': 65},
        {'name': 'Pass-5', 'start': 74, 'end': 81},
        {'name': 'Pass-6', 'start': 89, 'end': 97},  # 9层
        {'name': 'Pass-7', 'start': 106,'end': 113},
        {'name': 'Final',  'start': 122,'end': 128},  # 7层
    ])
    
    # 段间信息传递
    enable_segment_bridge: bool = True
    segment_bridge_dim: int = 256
    
    # 全局协调器
    enable_global_coordinator: bool = False
    coordinator_hidden_dim: int = 128
    
    # 训练相关
    segmented_loop_loss_weight: float = 0.03
    segment_balance_loss_weight: float = 0.01
    
    # 内存优化
    use_gradient_checkpointing: bool = True
    checkpoint_every_n_layers: int = 4


# ============================================================
# 基础组件 (与v5.0共享)
# ============================================================

class RMSNorm(nn.Module):
    """RMSNorm"""
    def __init__(self, dim, eps=1e-12):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        return self.weight * (x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt() * x).to(x.dtype)


class RoPE(nn.Module):
    """Rotary Position Embedding"""
    def __init__(self, dim, max_pos=1000000, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_pos = max_pos
        self._cache()
    
    def _cache(self):
        t = torch.arange(self.max_pos, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos_cached', emb.cos(), persistent=False)
        self.register_buffer('sin_cached', emb.sin(), persistent=False)
    
    def forward(self, S):
        return self.cos_cached[:S], self.sin_cached[:S]


def apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    def rotate(x):
        d = x.shape[-1] // 2
        return torch.cat((-x[..., d:], x[..., :d]), dim=-1)
    return q * cos + rotate(q) * sin, k * cos + rotate(k) * sin


class GroupedQueryAttention(nn.Module):
    """GQA Attention with RoPE"""
    def __init__(self, embed_dim, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv_heads
        self.d_head = embed_dim // n_heads
        self.n_rep = n_heads // n_kv_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(embed_dim, n_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.scale = self.d_head ** -0.5
    
    def forward(self, x, rope=None):
        B, S, _ = x.shape
        
        q = self.q_proj(x).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv, self.d_head).transpose(1, 2)
        
        if rope is not None:
            q, k = apply_rope(q, k, rope[0][:S], rope[1][:S])
        
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(
            torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1),
            float('-inf')
        )
        attn = F.softmax(attn, dim=-1, dtype=torch.float32)
        
        out = (attn @ v).transpose(1, 2).contiguous().view(B, S, -1)
        return self.o_proj(out)


class MoEFFN(nn.Module):
    """MoE FeedForward Network"""
    def __init__(self, H, I, n_experts=16, top_k=2, expert_factor=1.3):
        super().__init__()
        E_d = int(I * expert_factor)
        
        self.gate = nn.Linear(H, n_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(H, E_d, bias=False),
                nn.GELU(),
                nn.Linear(E_d, H, bias=False),
            ) for _ in range(n_experts)
        ])
        self.top_k = top_k
        self.n_exp = n_experts
    
    def forward(self, x):
        B, S, H = x.shape
        gate_logits = self.gate(x)
        weights = F.softmax(gate_logits, dim=-1, dtype=torch.float32)
        topk_w, topk_idx = torch.topk(weights, self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i).any(dim=-1)
            if not mask.any():
                continue
            e_out = expert(x[mask])
            w = topk_w[mask].masked_fill(topk_idx[mask] != i, 0).sum(dim=-1, keepdim=True)
            output[mask] += e_out * w
        
        aux = gate_logits.var(dim=0).mean()
        return output, aux


class InfiniteSiFuBlock(nn.Module):
    """
    单个SiFuBlock
    
    特性:
    - Pre-Norm (更适合超深网络)
    - 可学习残差缩放
    - RMSNorm
    """
    
    def __init__(self, config, layer_idx, scale_init=0.1):
        super().__init__()
        H = config.hidden_size
        
        self.norm1 = RMSNorm(H, eps=config.layer_norm_eps)
        self.attn = GroupedQueryAttention(H, config.num_attention_heads, config.num_key_value_heads)
        self.norm2 = RMSNorm(H, eps=config.layer_norm_eps)
        self.ffn = MoEFFN(H, config.intermediate_size, config.num_experts, 
                           config.num_experts_per_tok, config.expert_hidden_factor)
        
        self.scale_attn = nn.Parameter(torch.tensor(scale_init, dtype=torch.float32))
        self.scale_ffn = nn.Parameter(torch.tensor(scale_init, dtype=torch.float32))
    
    def forward(self, x, rope=None):
        h = self.norm1(x)
        attn_out = self.attn(h, rope)
        x = x + self.scale_attn * attn_out
        
        h = self.norm2(x)
        ffn_out, aux = self.ffn(h)
        x = x + self.scale_ffn * ffn_out
        
        return x, aux


# ============================================================
# v5.1 核心组件: 段级ADC控制器
# ============================================================

class SegmentLevelADC(nn.Module):
    """
    段级自适应深度控制器 — 针对不同段的角色特化
    
    与v5.0全局ADC的区别:
    - 初始偏向根据segment_role设定
    - 决策阈值可能因角色而异
    """
    
    def __init__(self, hidden_size, loop_state_dim, max_depth, min_depth=1,
                 segment_role='general'):
        super().__init__()
        self.role = segment_role
        self.T_max = max_depth
        self.T_min = min_depth
        
        # 角色特定的初始化偏向
        role_biases = {
            'deep_perception':     -0.3,   # A段: 偏向继续 (需要仔细看)
            'shallow_reasoning':    -0.7,   # B段: 偏向停止 (快速判断即可)
            'moderate_iteration':  -0.5,   # C段: 中等偏向
            'efficiency_check':     -0.8,   # D段: 强烈偏向停止 (验证够了?)
            'deep_reasoning':       -0.4,   # E段: 偏向继续
            'structure_verify':     -0.7,   # F段: 偏向停止
            'complex_analysis':     -0.5,   # G段: 中等偏向
            'ultimate_thinking':    -0.2,   # H段: 强烈偏向继续 (最后深思!)
        }
        init_bias = role_biases.get(segment_role, -0.5)
        
        # 核心决策网络
        self.complexity_estimator = nn.Sequential(
            nn.Linear(hidden_size * 2 + 1, hidden_size // 4),
            nn.GELU(),
            nn.Linear(hidden_size // 4, 3),  # [uncertainty, difficulty, novelty]
        )
        
        # Continuation gate - 分开定义以便访问bias
        self.cont_fc1 = nn.Linear(hidden_size + 3, hidden_size // 8)
        self.cont_fc2 = nn.Tanh()
        self.cont_fc3 = nn.Linear(hidden_size // 8, 1)
        self.cont_fc3.bias.data.fill_(init_bias)
        
        self.confidence_scorer = nn.Linear(hidden_size, 1)
        self.gumbel_temp = nn.Parameter(torch.tensor(0.67))
    
    def forward(self, h_current, h_prev, t, T_remaining):
        B, S, H = h_current.shape
        
        if h_prev is not None:
            diff = h_current - h_prev
            t_norm = torch.full((B, S, 1), t / self.T_max, device=h_current.device, dtype=h_current.dtype)
            inp = torch.cat([h_current, diff, t_norm], dim=-1)
        else:
            zeros = torch.zeros_like(h_current)
            t_zero = torch.zeros(B, S, 1, device=h_current.device, dtype=h_current.dtype)
            inp = torch.cat([h_current, zeros, t_zero], dim=-1)
        
        # Complexity estimation
        complexity = self.complexity_estimator(inp).mean(1)  # (B, 3)
        uncertainty = complexity[:, 0]
        difficulty = complexity[:, 1]
        novelty = complexity[:, 2]
        
        # Continuation gate
        cont_inp = torch.cat([h_current.mean(1), complexity], dim=-1)
        sigma = self.cont_fc3(self.cont_fc2(self.cont_fc1(cont_inp))).squeeze(-1)
        sigma = torch.sigmoid(sigma)  # 最后sigmoid
        
        # Confidence
        confidence = torch.sigmoid(self.confidence_scorer(h_current.mean(1))).squeeze(-1)
        
        # Decision logic
        high_conf = (confidence > 0.95).float().mean()
        high_uncert = (uncertainty > 0.8).float().mean()
        high_novel = (novelty > 0.7).float().mean()
        reached_min = torch.tensor(float(t >= self.T_min), device=h_current.device)
        
        logit_cont = torch.log(sigma.clamp(min=1e-8)) + \
            2.0*high_uncert + 1.5*high_novel - 3.0*high_conf*reached_min
        
        gumbel = -torch.log(-torch.log(torch.rand_like(logit_cont)+1e-8)+1e-8)+1e-8
        prob_cont = torch.sigmoid((logit_cont + gumbel) / self.gumbel_temp.abs())
        
        should_continue = (prob_cont > 0.5).any() and (t < T_remaining + self.T_min)
        
        info = {
            'uncertainty': uncertainty,
            'difficulty': difficulty,
            'novelty': novelty,
            'sigma': sigma,
            'prob_continue': prob_cont,
            'confidence': confidence,
        }
        
        return should_continue, confidence, 0.0, info


# ============================================================
# v5.1 核心组件: 段级聚合器
# ============================================================

class SegmentAggregator(nn.Module):
    """
    段级聚合器 — 将该段的多轮循环状态聚合为单一表示
    
    关键: 在线聚合 (不保存全部h_t历史!)
    """
    
    def __init__(self, input_dim, output_dim, max_depth=128):
        super().__init__()
        
        # 聚合投影
        self.agg_proj = nn.Linear(input_dim, output_dim)
        
        # Skip projection
        self.skip_proj = nn.Linear(input_dim, output_dim)
        
        # 用于处理输入维度不匹配的情况
        if input_dim != output_dim:
            self.pre_skip = nn.Linear(input_dim, output_dim)
        
        self.skip_gate = nn.Parameter(torch.tensor(0.5))
        
        # Final norm
        self.final_norm = RMSNorm(output_dim)
        
        # 在线聚合状态
        self.register_buffer('_running_sum', None)
        self.register_buffer('_running_weight', None)
    
    def reset(self):
        self._running_sum = None
        self._running_weight = None
    
    def update(self, h_t, confidence):
        """在线更新 (不保存h_t!)"""
        if isinstance(confidence, torch.Tensor):
            if confidence.dim() > 0:
                w = confidence.mean().item()
            else:
                w = confidence.item()
        else:
            w = confidence
        
        if self._running_sum is None:
            self._running_sum = h_t.detach() * w
            self._running_weight = torch.tensor(w, device=h_t.device, dtype=h_t.dtype)
        else:
            self._running_sum = self._running_sum + h_t.detach() * w
            self._running_weight = self._running_weight + w
    
    def get_result(self, h_input):
        """获取最终聚合结果

        Args:
            h_input: (B, S, D) 输入张量 (可能是D维或H维)

        Returns:
            (B, S, H) 输出张量
        """
        # 确保输入维度是D（agg_proj的输入维度）
        if h_input.size(-1) == self.agg_proj.in_features:
            # 输入已经是D维，直接使用
            h_dim = h_input
        else:
            # 输入是H维，需要投影到D
            if hasattr(self, 'pre_skip'):
                h_dim = self.pre_skip(h_input)
            else:
                h_dim = h_input  # 已经是正确维度

        if self._running_sum is None:
            # 第一次调用，没有任何聚合
            return self.final_norm(h_dim)

        avg = self._running_sum / self._running_weight.clamp(min=1e-8)
        agg = self.agg_proj(avg)  # (B, S, H)

        # 处理skip projection
        h_skip = self.skip_proj(h_dim)
        skip = torch.sigmoid(self.skip_gate) * h_skip
        return self.final_norm(agg + skip)


# ============================================================
# v5.1 核心组件: 分段循环块
# ============================================================

class SegmentedRecurrentBlockV51(nn.Module):
    """
    v5.1 分段循环块 — 每个Segment专用的轻量循环模块
    
    特性:
    - 不是全局共享, 而是每个Segment有独立实例
    - 接收来自前一Pass的上下文信息
    - 有独立的ADC控制器 (针对该段的特性优化)
    """
    
    def __init__(self, config, segment_info):
        super().__init__()
        self.segment_name = segment_info['name']
        self.layer_range = (segment_info['start'], segment_info['end'])
        self.max_loops = segment_info['max_loops']
        self.role = segment_info['role']
        
        H = config.hidden_size
        D = config.loop_hidden_size if hasattr(config, 'loop_hidden_size') else 512
        
        self.loop_hidden_size = D
        
        # 该段包含的所有SiFuBlock (静态层)
        self.layer_blocks = nn.ModuleList([
            InfiniteSiFuBlock(config, layer_idx=i, scale_init=math.sqrt(1.0/(i+1)))
            for i in range(self.layer_range[0], self.layer_range[1] + 1)
        ])
        
        # 循环状态更新
        self.loop_state_gate = nn.Linear(D * 2, D)
        
        # 投影到循环维度
        self.preloop_proj = nn.Linear(H, D)
        
        # 循环内维度转换 (D -> H -> D)
        self.loop_to_hidden = nn.Linear(D, H)
        self.hidden_to_loop = nn.Linear(H, D)
        
        # 段级ADC控制器
        self.segment_adc = SegmentLevelADC(
            hidden_size=H,
            loop_state_dim=D,
            max_depth=self.max_loops,
            min_depth=1,
            segment_role=self.role,
        )
        
        # 段级聚合器
        self.segment_aggregator = SegmentAggregator(D, H, self.max_loops)
        
        # 段间桥接接收器
        if config.enable_segment_bridge:
            self.bridge_to_loop = nn.Linear(config.segment_bridge_dim, D)
            self.bridge_receiver = nn.Sequential(
                nn.Linear(H, D),  # 先将H维投影到D维
                nn.GELU(),
                nn.Linear(D, D),
            )
    
    def forward(self, h_input, prev_pass_context=None, rope=None, **kwargs):
        B, S, H = h_input.shape
        D = self.loop_hidden_size

        # 初始化循环状态 (D维)
        h_prev = torch.zeros(B, S, D, device=h_input.device, dtype=h_input.dtype)
        # 初始化H维状态用于ADC比较
        h_prev_h = torch.zeros(B, S, H, device=h_input.device, dtype=h_input.dtype)

        # 注入前一Pass的上下文
        if prev_pass_context is not None and hasattr(self, 'bridge_receiver'):
            bridge_info = self.bridge_receiver(prev_pass_context)
            h_prev = h_prev + 0.1 * bridge_info
        
        # 投影到循环维度
        e_segment = self.preloop_proj(h_input)
        
        # 核心循环
        confidences = []
        actual_T = 0
        
        for t in range(1, self.max_loops + 1):
            # 通过该段的所有静态层
            # 先将循环维度D转换到隐藏维度H
            h_t_interim = self.loop_to_hidden(h_prev)
            for layer_block in self.layer_blocks:
                h_t_interim, _ = layer_block(h_t_interim, rope)
            
            # 段级ADC决策 (使用H维)
            continue_flag, confidence, delta_t, adc_info = \
                self.segment_adc(h_t_interim, h_prev_h if t > 1 else None, t, self.max_loops - t)
            
            # 再转换回循环维度D用于下一轮
            h_t_interim_d = self.hidden_to_loop(h_t_interim)
            
            # 在线聚合 (不保存h_t!) - 使用D维张量
            self.segment_aggregator.update(h_t_interim_d, confidence)
            if isinstance(confidence, torch.Tensor):
                if confidence.dim() > 0:
                    confidences.append(confidence.mean().item())
                else:
                    confidences.append(confidence.item())
            else:
                confidences.append(float(confidence))
            
            # 更新循环状态 (使用D维)
            gate_output = torch.sigmoid(self.loop_state_gate(
                torch.cat([h_prev, e_segment], dim=-1)
            ))
            h_prev = gate_output * h_t_interim_d + (1 - gate_output) * h_prev
            # 更新H维状态用于下一轮ADC比较
            h_prev_h = h_t_interim
            
            actual_T = t
            
            if not continue_flag:
                break
        
        # 聚合该段的多轮输出
        h_aggregated = self.segment_aggregator.get_result(e_segment)
        
        meta = {
            'segment': self.segment_name,
            'actual_T': actual_T,
            'max_T': self.max_loops,
            'efficiency': actual_T / self.max_loops,
            'final_confidence': confidences[-1] if confidences else 0.0,
            'role': self.role,
        }
        
        return h_aggregated, meta


# ============================================================
# v5.1 主模型类
# ============================================================

class MiniMindDSBriLLMOmniV51_SegmentedLoop(nn.Module):
    """
    BriLLM CTM PI A2A C v5.1 — 分段式自适应循环版
    
    架构:
    - 1层 Prelude (前奏)
    - 8个Segmented Loop (A-H, 各有独立循环上限)
    - 7个Pass-through (静态传播)
    - 1个Final Pass (输出准备)
    
    总层数: 1 + 127 = 128层 (与v5.0相同!)
    预估等效深度: 4,963层 (理论) / 400-800层 (典型)
    
    文档参考: Bri CTM PI A2A C v5.0.md L2021-2182
    """
    
    def __init__(self, config: BriCTMV51Config):
        super().__init__()
        self.config = config
        H = config.hidden_size
        
        print("=" * 80)
        print(f"BriLLM CTM PI A2A C v5.1 - SEGMENTED ADAPTIVE LOOP")
        print(f"   Static Layers: {config.total_static_depth}")
        print(f"   Segments: 8 (A-H)")
        print(f"   Pass-throughs: 7 + Final")
        print(f"   Segment T_max: [128, 32, 64, 32, 64, 32, 64, 128]")
        print(f"   Max Total Loops: 686")
        print(f"   Precision: FP32")
        print("=" * 80)
        
        # Embedding
        self.token_embed = nn.Embedding(config.vocab_size, H)
        
        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Conv1d(config.audio_num_mel_bins, H, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(H, H, kernel_size=3, padding=1),
        )
        
        # RoPE
        self.rope = RoPE(H // config.num_attention_heads)
        
        # Prelude (Layer 1)
        self.prelude = InfiniteSiFuBlock(config, layer_idx=1, scale_init=0.1)
        
        # ===== v5.1 核心: 8个分段循环栈 =====
        self.segments = nn.ModuleDict()
        for seg_cfg in config.segments_config:
            print(f"   Creating Segment {seg_cfg['name']}: Layers {seg_cfg['start']}-{seg_cfg['end']}, T_max={seg_cfg['max_loops']}")
            self.segments[seg_cfg['name']] = SegmentedRecurrentBlockV51(config, seg_cfg)
        
        # Pass-through层 (静态SiFuBlock)
        self.pass_through_layers = nn.ModuleDict()
        for pass_cfg in config.pass_through_configs:
            layers_in_pass = nn.ModuleList([
                InfiniteSiFuBlock(config, layer_idx=i, scale_init=math.sqrt(1.0/(i+1)))
                for i in range(pass_cfg['start'], pass_cfg['end'] + 1)
            ])
            self.pass_through_layers[pass_cfg['name']] = layers_in_pass
        
        # 全局协调器 (可选)
        if config.enable_global_coordinator:
            self.global_coordinator = GlobalDepthCoordinator(
                num_segments=len(config.segments_config),
                hidden_dim=config.coordinator_hidden_dim,
            )
        
        # Output Heads
        self.final_norm = RMSNorm(H)
        self.lm_head = nn.Linear(H, config.vocab_size, bias=False)
        self.audio_head = nn.Linear(H, config.audio_vocab_size, bias=False)
        
        # Init weights
        self._init_weights()
        
        # Print info
        self._print_memory_estimate()
    
    def _print_memory_estimate(self):
        params = sum(p.numel() for p in self.parameters())
        
        print(f"\nParameter Count: {params/1e9:.2f}B")
        print(f"   (v5.0: 27.15B, v5.1: +0.5%)")
        print()
    
    def _init_weights(self):
        for name, p in self.named_parameters():
            if 'embedding' in name or 'lm_head' in name or 'audio_head' in name:
                nn.init.normal_(p, mean=0.0, std=self.config.init_std)
            elif p.dim() >= 2:
                if 'attn' in name or 'ffn' in name or 'gate' in name:
                    nn.init.xavier_uniform_(p, gain=1.0)
                else:
                    nn.init.xavier_uniform_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)
    
    def forward(self, input_ids, labels=None, audio_labels=None, **kwargs):
        """
        v5.1 分段式循环完整前向传播
        
        流程:
        Embed → Bridge → Prelude → [SegA→Pass1→SegB→Pass2→...→SegH→Final] → Output
        """
        device = input_ids.device
        cfg = self.config
        
        # Handle dimensions
        if input_ids.dim() == 3 and input_ids.size(1) == 9:
            input_ids = input_ids.transpose(1, 2)
        
        B, S = input_ids.size(0), input_ids.size(1)
        
        # Extract text IDs
        text_ids = input_ids[..., 0].clamp(0, cfg.vocab_size-1)
        
        # Embedding
        h = self.token_embed(text_ids)
        
        # RoPE
        rope = self.rope(S)
        
        # Prelude
        h_prelude, _ = self.prelude(h, rope)
        
        # 当前隐藏状态
        h_current = h_prelude
        prev_context = None
        
        all_meta = {}
        total_actual_loops = 0
        
        # ===== 交错执行: Segments 和 Pass-throughs =====
        segment_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        pass_names = ['Pass-1', 'Pass-2', 'Pass-3', 'Pass-4', 
                      'Pass-5', 'Pass-6', 'Pass-7', 'Final']
        
        for i, seg_name in enumerate(segment_names):
            # 重置每个segment的聚合器
            self.segments[seg_name].segment_aggregator.reset()
            
            # === 执行Segment (带循环) ===
            segment_block = self.segments[seg_name]
            h_current, seg_meta = segment_block(
                h_current, 
                prev_pass_context=prev_context,
                rope=rope,
            )
            all_meta[f'Segment_{seg_name}'] = seg_meta
            total_actual_loops += seg_meta['actual_T']
            
            # 准备传递给下一个Pass的上下文
            if cfg.enable_segment_bridge:
                prev_context = h_current.mean(dim=1, keepdim=True).expand(-1, S, -1)
            
            # === 执行Pass-through (静态传播) ===
            if i < len(pass_names):
                pass_name = pass_names[i]
                pass_layers = self.pass_through_layers[pass_name]
                
                for layer in pass_layers:
                    h_current, _ = layer(h_current, rope)
                
                all_meta[f'{pass_name}'] = {'type': 'static_pass'}
        
        # Final Norm + Output
        h = self.final_norm(h_current)
        lm_logits = self.lm_head(h)
        audio_logits = self.audio_head(h)
        
        # Loss calculation
        loss = None
        text_loss = None
        audio_loss_val = None
        
        if labels is not None:
            shift_lm = lm_logits[..., :-1, :].contiguous()
            shift_lab = labels[..., 1:].contiguous()
            text_loss = F.cross_entropy(shift_lm.view(-1, cfg.vocab_size), 
                                       shift_lab.view(-1), ignore_index=-100)
            loss = text_loss
            
            # Audio loss
            if audio_labels is not None:
                al_shift = audio_logits[..., :-1, :].contiguous()
                
                if audio_labels.dim() == 3 and audio_labels.size(1) == 1:
                    al_lab = audio_labels.squeeze(1)
                else:
                    al_lab = audio_labels
                
                al_lab = al_lab[..., 1:].contiguous()
                
                al_len = al_lab.size(-1)
                shift_len = al_shift.size(1)
                min_len = min(shift_len, al_len)
                
                if min_len > 0:
                    al_shift = al_shift[:, :min_len]
                    al_lab = al_lab[:, :min_len]
                    
                    if al_lab.dim() == 3 and al_lab.size(1) > 1:
                        ch_losses = []
                        for ch in range(al_lab.size(1)):
                            ch_l = al_lab[:, ch, :].contiguous()
                            valid_mask = (ch_l != -100)
                            if valid_mask.sum() > 0:
                                ch_losses.append(F.cross_entropy(
                                    al_shift.view(-1, cfg.audio_vocab_size),
                                    ch_l.view(-1), ignore_index=-100
                                ))
                        audio_loss_val = torch.stack(ch_losses).mean() if ch_losses else torch.tensor(0., device=device)
                    else:
                        valid_mask = (al_lab != -100)
                        if valid_mask.sum() > 0:
                            audio_loss_val = F.cross_entropy(al_shift.view(-1, cfg.audio_vocab_size),
                                                             al_lab.view(-1), ignore_index=-100)
                        else:
                            audio_loss_val = torch.tensor(0., device=device)
                else:
                    audio_loss_val = torch.tensor(0., device=device)
                
                loss = loss + audio_loss_val
            
            # Segment balance loss
            balance_loss = 0
            seg_count = 0
            for key, meta in all_meta.items():
                if key.startswith('Segment_'):
                    efficiency = meta.get('efficiency', 1.0)
                    balance_loss += max(0, efficiency - 0.7) ** 2
                    seg_count += 1
            
            if seg_count > 0:
                balance_loss /= seg_count
                loss = loss + cfg.segment_balance_loss_weight * balance_loss
        
        # 汇总元信息
        all_meta['total_actual_loops'] = total_actual_loops
        all_meta['total_max_loops'] = sum(s['max_loops'] for s in cfg.segments_config)
        all_meta['global_efficiency'] = total_actual_loops / all_meta['total_max_loops']
        
        return {
            'loss': loss,
            'text_logits': lm_logits,
            'audio_logits': audio_logits,
            'text_loss': text_loss,
            'audio_loss': audio_loss_val,
            'meta': all_meta,
        }


# ============================================================
# 测试
# ============================================================

if __name__ == "__main__":
    print("Testing v5.1 Segmented Adaptive Loop...")
    
    cfg = BriCTMV51Config(
        vocab_size=6400,
        enable_segmented_loop=True,
        enable_global_coordinator=False,
    )
    
    model = MiniMindDSBriLLMOmniV51_SegmentedLoop(cfg)
    
    B, S = 1, 100  # 小一点方便测试
    ids = torch.randint(0, 6400, (B, 9, S))
    labs = torch.randint(0, 6400, (B, S))
    labs[:, :10] = -100
    alabs = torch.randint(0, 1025, (B, 8, S))
    alabs[:, :, :10] = -100
    
    with torch.no_grad():
        out = model(ids, labels=labs, audio_labels=alabs)
    
    print(f"\n✅ Forward OK!")
    print(f"   Loss: {out['loss'].item():.4f}" if out['loss'] else "   Loss: None")
    print(f"   Total loops: {out['meta']['total_actual_loops']}/{out['meta']['total_max_loops']}")
    
    for key, val in out['meta'].items():
        if key.startswith('Segment_'):
            print(f"   {key}: T={val['actual_T']}/{val['max_T']} (eff={val['efficiency']:.2f})")
