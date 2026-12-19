#!/usr/bin/env python3
"""
BriLLM CTM PI A2A C v5.2 — 数据驱动的自适应循环优化 (Data-Driven Adaptive Loop)

严格按照文档附录B实现:
- 基于v5.1实测数据优化各Segment循环上限
- 保持T_total=544不变
- 核心改进: C段从64→256 (+300%), 大幅提升主工作段容量

架构:
- 1层 Prelude (前奏)
- 8个Segmented Loop (A-H, v5.2优化后的循环上限)
- 7个Pass-through (静态传播)
- 1个Final Pass (输出准备)

v5.2 vs v5.1 配置变化:
├─ A: 128 → 32 (-75%)
├─ B: 32 → 24 (-25%)
├─ C: 64 → 256 (+300%) ⭐⭐⭐核心！
├─ D: 32 → 16 (-50%)
├─ E: 64 → 16 (-75%)
├─ F: 32 → 48 (+50%)
├─ G: 64 → 32 (-50%)
└─ H: 128 → 120 (-6%)

总计: 686 → 544 (-20.7%, 满足约束✅)

文档参考: Bri CTM PI A2A C v5.0.md 附录B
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
class BriCTMV52Config:
    """
    v5.2 数据驱动优化配置
    
    基于v5.1实测数据重新分配循环预算:
    - 将浪费的配额(376个)转移到高效段(C/F)
    - 保持理论最大值 T_total = 544 不变
    - 预期训练速度提升2.0-2.5x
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
    loop_hidden_size: int = 896
    
    # 音频
    audio_vocab_size: int = 1025
    audio_num_mel_bins: int = 100
    
    # 数值稳定性
    layer_norm_eps: float = 1e-12
    rmsnorm_eps: float = 1e-12
    init_std: float = 0.02
    
    # ===== v5.2 新增/修改配置 =====
    
    # 分段循环配置 (数据驱动优化!)
    enable_segmented_loop: bool = True
    
    # ✅ v5.2优化后的分段定义 (严格满足 T_total=544)
    segments_config: List[Dict] = field(default_factory=lambda: [
        {'name': 'A',  'start': 2,  'end': 9,   'max_loops': 32,   'role': 'deep_perception'},      # 128→32 (-75%)
        {'name': 'B',  'start': 18, 'end': 25,  'max_loops': 24,   'role': 'shallow_reasoning'},     # 32→24 (-25%)
        {'name': 'C',  'start': 34, 'end': 41,  'max_loops': 256,  'role': 'moderate_iteration'},    # 64→256 (+300%) ⭐⭐⭐核心!
        {'name': 'D',  'start': 50, 'end': 57,  'max_loops': 16,   'role': 'efficiency_check'},      # 32→16 (-50%)
        {'name': 'E',  'start': 66, 'end': 73,  'max_loops': 16,   'role': 'deep_reasoning'},         # 64→16 (-75%)
        {'name': 'F',  'start': 82, 'end': 89,  'max_loops': 48,   'role': 'structure_verify'},       # 32→48 (+50%)
        {'name': 'G',  'start': 98, 'end': 105, 'max_loops': 32,   'role': 'complex_analysis'},       # 64→32 (-50%)
        {'name': 'H',  'start': 114,'end': 121, 'max_loops': 120,  'role': 'ultimate_thinking'},     # 128→120 (-6%)
    ])
    # 验证: 32+24+256+16+16+48+32+120 = 544 ✓
    
    # Pass-through段 (不循环, 正常传播) - 与v5.1相同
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
# 基础组件 (与v5.1完全相同)
# ============================================================

def apply_rope(q, k, cos, sin):
    """应用RoPE位置编码"""
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    def rotate(x):
        d = x.shape[-1] // 2
        return torch.cat((-x[..., d:], x[..., :d]), dim=-1)
    return q * cos + rotate(q) * sin, k * cos + rotate(k) * sin


class RMSNorm(nn.Module):
    """RMSNorm - 使用FP64保证数值稳定性"""
    def __init__(self, dim, eps=1e-12):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # 转换到FP64进行归一化计算
        x_fp64 = x.double()
        variance = x_fp64.pow(2).mean(-1, keepdim=True)
        x_norm = (variance + self.eps).rsqrt() * x_fp64
        # 转回原始精度
        return (self.weight.float() * x_norm).to(x.dtype)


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


class GroupedQueryAttention(nn.Module):
    """GQA注意力机制 - FP64/FP32混合精度"""
    def __init__(self, hidden_size, num_heads, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.n_rep = num_heads // num_kv_heads  # 每个kv head重复次数
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size)

        self.scale = self.head_dim ** -0.5

    def forward(self, x, rope=None):
        B, S, _ = x.shape

        # Q/K/V投影使用FP32
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, k, cos[:S], sin[:S])

        # GQA: 将k和v从num_kv_heads扩展到num_heads
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # 注意力score计算使用FP64保证数值稳定性
        q_fp64 = q.double()
        k_fp64 = k.double()

        attn = (q_fp64 @ k_fp64.transpose(-2, -1)) * self.scale

        # Causal mask
        attn = attn.masked_fill(
            torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1),
            float('-inf')
        )

        # Softmax使用FP64
        attn = F.softmax(attn, dim=-1, dtype=torch.float64)

        # 注意力输出：V保持FP32，但attn是FP64，结果转回FP32
        out = (attn @ v.double()).float().transpose(1, 2).contiguous().view(B, S, -1)

        return self.o_proj(out)


class MoEFFN(nn.Module):
    """MoE前馈网络 - FP64/FP32混合精度"""
    def __init__(self, hidden_size, intermediate_size, num_experts, num_experts_per_tok, expert_hidden_factor):
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.expert_hidden = int(intermediate_size * expert_hidden_factor)

        self.gate = nn.Linear(hidden_size, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, self.expert_hidden),
                nn.GELU(),
                nn.Linear(self.expert_hidden, hidden_size),
            )
            for _ in range(num_experts)
        ])

    def forward(self, x):
        B, S, H = x.shape

        # 门控网络使用FP64保证数值稳定性
        gate_logits = self.gate(x).double()

        # 数值稳定性：在softmax前减去最大值（FP64）
        gate_logits_stable = gate_logits - gate_logits.max(dim=-1, keepdim=True)[0]

        # 添加eps防止log(0)
        weights = F.softmax(gate_logits_stable, dim=-1, dtype=torch.float64) + 1e-8

        topk_w, topk_idx = torch.topk(weights.float(), self.num_experts_per_tok, dim=-1)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-8)

        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i).any(dim=-1)
            if not mask.any():
                continue
            # 专家网络前向传播保持FP32
            e_out = expert(x[mask])
            w = topk_w[mask].masked_fill(topk_idx[mask] != i, 0).sum(dim=-1, keepdim=True)
            output[mask] += e_out * w

        # 稳定的aux_loss计算（FP64）
        log_probs = F.log_softmax(gate_logits, dim=-1)
        aux_loss = -(gate_logits * log_probs).mean(-1).mean()

        # 检查NaN并替换为0
        if torch.isnan(aux_loss) or torch.isinf(aux_loss):
            aux_loss = torch.tensor(0., device=aux_loss.device, dtype=x.dtype)

        return output, aux_loss.float()


class InfiniteSiFuBlock(nn.Module):
    """基础Transformer块 (与v5.1相同)"""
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
# v5.2 核心组件: 段级ADC控制器 (与v5.1相同)
# ============================================================

class SegmentLevelADC(nn.Module):
    """段级自适应深度控制器"""
    
    def __init__(self, hidden_size, loop_state_dim, max_depth, min_depth=1,
                 segment_role='general'):
        super().__init__()
        self.role = segment_role
        self.T_max = max_depth
        self.T_min = min_depth
        
        role_biases = {
            'deep_perception':     -0.3,
            'shallow_reasoning':    -0.7,
            'moderate_iteration':  -0.5,
            'efficiency_check':     -0.8,
            'deep_reasoning':       -0.4,
            'structure_verify':     -0.7,
            'complex_analysis':     -0.5,
            'ultimate_thinking':    -0.2,
        }
        init_bias = role_biases.get(segment_role, -0.5)
        
        self.complexity_estimator = nn.Sequential(
            nn.Linear(hidden_size * 2 + 1, hidden_size // 4),
            nn.GELU(),
            nn.Linear(hidden_size // 4, 3),
        )
        
        self.cont_fc1 = nn.Linear(hidden_size + 3, hidden_size // 8)
        self.cont_fc2 = nn.Tanh()
        self.cont_fc3 = nn.Linear(hidden_size // 8, 1)
        self.cont_fc3.bias.data.fill_(init_bias)
        
        self.confidence_scorer = nn.Linear(hidden_size, 1)
        self.gumbel_temp = nn.Parameter(torch.tensor(0.67))
    
    def forward(self, h_current, h_prev, t, T_remaining):
        B, S, H = h_current.shape

        # 转换到FP64进行关键计算
        h_current_fp64 = h_current.double()

        if h_prev is not None:
            h_prev_fp64 = h_prev.double()
            diff = (h_current_fp64 - h_prev_fp64).float()  # 差异转回FP32用于后续
            t_norm = torch.full((B, S, 1), t / self.T_max, device=h_current.device, dtype=torch.float32)
            inp = torch.cat([h_current, diff, t_norm], dim=-1)
        else:
            zeros = torch.zeros_like(h_current)
            t_zero = torch.zeros(B, S, 1, device=h_current.device, dtype=torch.float32)
            inp = torch.cat([h_current, zeros, t_zero], dim=-1)

        # 复杂度估计使用FP32
        complexity = self.complexity_estimator(inp).mean(1)
        uncertainty, difficulty, novelty = complexity[:, 0], complexity[:, 1], complexity[:, 2]

        # 连续性判断使用FP32
        cont_inp = torch.cat([h_current.mean(1), complexity], dim=-1)
        sigma = self.cont_fc3(self.cont_fc2(self.cont_fc1(cont_inp))).squeeze(-1)
        sigma = torch.sigmoid(sigma)

        # 置信度评分使用FP32
        confidence = torch.sigmoid(self.confidence_scorer(h_current.mean(1))).squeeze(-1)

        # 统计指标（FP32）
        high_conf = (confidence > 0.95).float().mean()
        high_uncert = (uncertainty > 0.8).float().mean()
        high_novel = (novelty > 0.7).float().mean()
        reached_min = torch.tensor(float(t >= self.T_min), device=h_current.device)

        # 继续决策逻辑使用FP64保证数值稳定性
        logit_cont = torch.log(sigma.clamp(min=1e-8).double()) + \
            2.0*high_uncert.double() + 1.5*high_novel.double() - 3.0*high_conf.double()*reached_min.double()

        gumbel = -torch.log(-torch.log(torch.rand_like(logit_cont)+1e-8)+1e-8)+1e-8
        prob_cont = torch.sigmoid((logit_cont + gumbel) / self.gumbel_temp.abs().double())

        should_continue = (prob_cont > 0.5).any() and (t < T_remaining + self.T_min)

        info = {
            'uncertainty': uncertainty,
            'difficulty': difficulty,
            'novelty': novelty,
            'sigma': sigma,
            'prob_continue': prob_cont.float(),
            'confidence': confidence,
        }

        return should_continue, confidence, 0.0, info


class SegmentAggregator(nn.Module):
    """段内多轮输出聚合器"""
    def __init__(self, hidden_size):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.ones(1))
        self.register_buffer('accumulated', None)
        self.register_buffer('count', torch.zeros(1))
    
    def reset(self):
        self.accumulated = None
        self.count.zero_()
    
    def update(self, h, confidence):
        if isinstance(confidence, torch.Tensor):
            conf = confidence.mean() if confidence.dim() > 0 else confidence
        else:
            conf = float(confidence)
        
        w = torch.sigmoid(self.alpha * conf + self.beta)
        
        if self.accumulated is None:
            self.accumulated = w * h
        else:
            self.accumulated = self.accumulated + w * h
        self.count += 1
    
    def get_result(self, initial_h):
        if self.count > 0:
            result = self.accumulated / self.count.clamp(min=1)
        else:
            result = initial_h
        return result


# ============================================================
# v5.2 分段循环块 (与v5.1结构相同，但使用v5.2配置)
# ============================================================

class SegmentedRecurrentBlockV52(nn.Module):
    """v5.2 分段循环块"""
    
    def __init__(self, config, segment_info):
        super().__init__()
        self.segment_name = segment_info['name']
        self.layer_range = (segment_info['start'], segment_info['end'])
        self.max_loops = segment_info['max_loops']
        self.role = segment_info['role']
        
        H = config.hidden_size
        D = config.loop_hidden_size
        
        self.loop_hidden_size = D
        
        self.layer_blocks = nn.ModuleList([
            InfiniteSiFuBlock(config, layer_idx=i, scale_init=math.sqrt(1.0/(i+1)))
            for i in range(self.layer_range[0], self.layer_range[1] + 1)
        ])
        
        self.loop_state_gate = nn.Linear(D * 2, D)
        self.preloop_proj = nn.Linear(H, D)
        self.loop_to_hidden = nn.Linear(D, H)
        self.hidden_to_loop = nn.Linear(H, D)
        
        self.segment_adc = SegmentLevelADC(
            hidden_size=H,
            loop_state_dim=D,
            max_depth=self.max_loops,
            min_depth=1,
            segment_role=self.role,
        )
        
        self.segment_aggregator = SegmentAggregator(D)
        
        if config.enable_segment_bridge:
            self.bridge_to_loop = nn.Linear(config.segment_bridge_dim, D)
            self.bridge_receiver = nn.Sequential(
                nn.Linear(H, D),
                nn.GELU(),
                nn.Linear(D, D),
            )
    
    def forward(self, h_input, prev_pass_context=None, rope=None, **kwargs):
        B, S, H = h_input.shape
        D = self.loop_hidden_size

        h_prev = torch.zeros(B, S, D, device=h_input.device, dtype=h_input.dtype)
        h_prev_h = torch.zeros(B, S, H, device=h_input.device, dtype=h_input.dtype)

        if prev_pass_context is not None and hasattr(self, 'bridge_receiver'):
            bridge_info = self.bridge_receiver(prev_pass_context)
            h_prev = h_prev + 0.1 * bridge_info
        
        e_segment = self.preloop_proj(h_input)
        
        confidences = []
        actual_T = 0
        
        for t in range(1, self.max_loops + 1):
            h_t_interim = self.loop_to_hidden(h_prev)
            for layer_block in self.layer_blocks:
                h_t_interim, _ = layer_block(h_t_interim, rope)
            
            continue_flag, confidence, delta_t, adc_info = \
                self.segment_adc(h_t_interim, h_prev_h if t > 1 else None, t, self.max_loops - t)
            
            h_t_interim_d = self.hidden_to_loop(h_t_interim)
            
            self.segment_aggregator.update(h_t_interim_d, confidence)
            if isinstance(confidence, torch.Tensor):
                if confidence.dim() > 0:
                    confidences.append(confidence.mean().item())
                else:
                    confidences.append(confidence.item())
            else:
                confidences.append(float(confidence))
            
            gate_output = torch.sigmoid(self.loop_state_gate(
                torch.cat([h_prev, e_segment], dim=-1)
            ))
            h_prev = gate_output * h_t_interim_d + (1 - gate_output) * h_prev
            h_prev_h = h_t_interim
            
            actual_T = t
            
            if not continue_flag:
                break
        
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
# v5.2 主模型类
# ============================================================

class MiniMindDSBriLLMOmniV52_SegmentedLoop(nn.Module):
    """
    BriLLM CTM PI A2A C v5.2 — 数据驱动的分段式循环版
    
    基于v5.1实测数据优化:
    - C段扩容至256 (主工作段获得充足资源)
    - A/H/E/G大幅削减冗余
    - 总预算保持544不变
    - 预期训练速度提升2.0-2.5x
    """
    
    def __init__(self, config: BriCTMV52Config):
        super().__init__()
        self.config = config
        
        H = config.hidden_size
        V = config.vocab_size
        AV = config.audio_vocab_size
        
        self.token_embed = nn.Embedding(V, H)
        self.rope = RoPE(H // config.num_attention_heads)
        
        self.prelude = InfiniteSiFuBlock(config, layer_idx=0, scale_init=1.0)
        
        self.segments = nn.ModuleDict()
        for seg_cfg in config.segments_config:
            self.segments[seg_cfg['name']] = SegmentedRecurrentBlockV52(config, seg_cfg)
        
        self.pass_through_layers = nn.ModuleDict()
        for pass_cfg in config.pass_through_configs:
            layers = nn.ModuleList([
                InfiniteSiFuBlock(config, layer_idx=i, scale_init=math.sqrt(1.0/(i+1)))
                for i in range(pass_cfg['start'], pass_cfg['end'] + 1)
            ])
            self.pass_through_layers[pass_cfg['name']] = layers
        
        self.final_norm = RMSNorm(H, eps=config.rmsnorm_eps)
        self.lm_head = nn.Linear(H, V, bias=False)
        self.audio_head = nn.Linear(H, AV, bias=False)
        
        self._init_weights()
        
        total_max = sum(s['max_loops'] for s in config.segments_config)
        print(f"\n{'='*80}")
        print(f" BriLLM CTM PI A2A C v5.2 - DATA-DRIVEN SEGMENTED ADAPTIVE LOOP")
        print(f"   Static Layers: {config.total_static_depth}")
        print(f"   Segments: 8 (A-H)")
        print(f"   Pass-throughs: 7 + Final")
        print(f"   Segment T_max: {[s['max_loops'] for s in config.segments_config]}")
        print(f"   Max Total Loops: {total_max} ✅ (=544)")
        print(f"   Precision: FP64/FP32 Mixed Precision")
        print(f"     - FP64: Attention, MoE Gate, RMSNorm, Loss, ADC Decision")
        print(f"     - FP32: Embedding, Expert Networks, Linear Projections")
        print(f"{'='*80}")
        
        for seg_cfg in config.segments_config:
            print(f"   Creating Segment {seg_cfg['name']}: "
                  f"Layers {seg_cfg['start']}-{seg_cfg['end']}, "
                  f"T_max={seg_cfg['max_loops']}")
        
        params = sum(p.numel() for p in self.parameters())
        print(f"\nParameter Count: {params/1e9:.2f}B")
        print(f"   (v5.1: 23.73B, similar architecture)")
    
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
        device = input_ids.device
        cfg = self.config
        
        if input_ids.dim() == 3 and input_ids.size(1) == 9:
            input_ids = input_ids.transpose(1, 2)
        
        B, S = input_ids.size(0), input_ids.size(1)
        
        text_ids = input_ids[..., 0].clamp(0, cfg.vocab_size-1)
        
        h = self.token_embed(text_ids)
        
        # 数值稳定性：裁剪embedding输出
        h = torch.clamp(h, min=-10.0, max=10.0)
        
        rope = self.rope(S)
        
        h_prelude, _ = self.prelude(h, rope)
        
        h_current = h_prelude
        prev_context = None
        
        all_meta = {}
        total_actual_loops = 0
        
        segment_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        pass_names = ['Pass-1', 'Pass-2', 'Pass-3', 'Pass-4', 
                      'Pass-5', 'Pass-6', 'Pass-7', 'Final']
        
        for i, seg_name in enumerate(segment_names):
            self.segments[seg_name].segment_aggregator.reset()
            
            segment_block = self.segments[seg_name]
            h_current, seg_meta = segment_block(
                h_current, 
                prev_pass_context=prev_context,
                rope=rope,
            )
            all_meta[f'Segment_{seg_name}'] = seg_meta
            total_actual_loops += seg_meta['actual_T']
            
            if cfg.enable_segment_bridge:
                prev_context = h_current.mean(dim=1, keepdim=True).expand(-1, S, -1)
            
            if i < len(pass_names):
                pass_name = pass_names[i]
                pass_layers = self.pass_through_layers[pass_name]
                
                for layer in pass_layers:
                    h_current, _ = layer(h_current, rope)
                
                all_meta[f'{pass_name}'] = {'type': 'static_pass'}
        
        h = self.final_norm(h_current)
        lm_logits = self.lm_head(h)
        audio_logits = self.audio_head(h)
        
        loss = None
        text_loss = None
        audio_loss_val = None
        
        if labels is not None:
            # Loss计算使用FP64保证数值稳定性
            shift_lm = lm_logits[..., :-1, :].contiguous().double()
            shift_lab = labels[..., 1:].contiguous()

            text_loss = F.cross_entropy(
                shift_lm.view(-1, cfg.vocab_size),
                shift_lab.view(-1),
                ignore_index=-100,
                reduction='mean'
            ).float()

            loss = text_loss

            if audio_labels is not None:
                al_shift = audio_logits[..., :-1, :].contiguous().double()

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
                                    ch_l.view(-1),
                                    ignore_index=-100,
                                    reduction='mean'
                                ))
                        audio_loss_val = torch.stack(ch_losses).mean().float() if ch_losses else torch.tensor(0., device=device)
                    else:
                        valid_mask = (al_lab != -100)
                        if valid_mask.sum() > 0:
                            audio_loss_val = F.cross_entropy(
                                al_shift.view(-1, cfg.audio_vocab_size),
                                al_lab.view(-1),
                                ignore_index=-100,
                                reduction='mean'
                            ).float()
                        else:
                            audio_loss_val = torch.tensor(0., device=device)
                else:
                    audio_loss_val = torch.tensor(0., device=device)

                loss = loss + audio_loss_val
            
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
            
            # 数值稳定性：检测并处理NaN/Inf
            if loss is not None and (torch.isnan(loss) or torch.isinf(loss)):
                # 尝试使用text_loss（通常更稳定）
                if text_loss is not None and not (torch.isnan(text_loss) or torch.isinf(text_loss)):
                    loss = text_loss
                    log(f"[WARN] Total loss is NaN/Inf, using text_loss instead")
                else:
                    # 如果都无效，返回0
                    loss = torch.tensor(0., device=device)
                    log(f"[WARN] All losses are NaN/Inf, returning 0")
        
        return {
            'loss': loss,
            'text_loss': text_loss,
            'audio_loss': audio_loss_val,
            'logits': lm_logits,
            'audio_logits': audio_logits,
            'meta': {
                **all_meta,
                'total_actual_loops': total_actual_loops,
                'total_max_loops': 544,
                'version': 'v5.2',
            }
        }
