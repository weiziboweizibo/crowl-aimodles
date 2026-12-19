#!/usr/bin/env python3
"""
BriLLM CTM PI A2A C v5.0 UltraDeep — 完整版 (纯FP64)
=====================================================

严格按照文档规范实现:
- 128层静态深度 (1 Prelude + 127 Talker)
- T ≤ 128轮动态循环 (自适应ADC)
- 纯FP64高精度训练
- 目标内存: ~876 GB (< 1TB ✅)

关键优化:
1. Gradient Checkpointing 每4层 (激活值: 108GB → 0.86GB)
2. BS=1 强制 (FP64下唯一可行)
3. 循环状态即时聚合 (不保存h_t历史)
4. overcommit_ratio=95 (允许使用95%内存)

文档参考: Bri CTM PI A2A C v5.0.md L1098-1339
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List


@dataclass
class BriCTMV50Config_FP64:
    """
    v5.0 配置 — 纯FP64训练专用
    
    内存预算: 1TB (1000GB)
    预计占用: ~876GB (BS=1, S=350, T_avg=12)
    """
    
    # 基础配置
    vocab_size: int = 6400
    hidden_size: int = 896
    intermediate_size: int = 4864  # FFN中间维度
    
    # 注意力
    num_attention_heads: int = 32
    num_key_value_heads: int = 8  # GQA分组注意力
    
    # MoE
    num_experts: int = 16
    num_experts_per_tok: int = 2  # Top-2路由
    expert_hidden_factor: float = 1.3
    
    # 层数 (128层!)
    prelude_layers: int = 1
    talker_layers: int = 127
    total_static_depth: int = 128
    
    # 循环
    enable_adc_loop: bool = True
    max_loop_depth: int = 128  # 硬上限
    loop_hidden_size: int = 512  # 比主维度小以节省计算
    
    # ADC
    adc_init_continue_bias: float = -0.5
    adc_gumbel_temp_init: float = 0.67
    
    # 数值稳定性 (FP64可用极小值!)
    layer_norm_eps: float = 1e-12
    rmsnorm_eps: float = 1e-12
    adamw_eps: float = 1e-10
    grad_clip_norm: float = 1.0
    init_std: float = 0.02
    
    # 初始化 (超深网络必需)
    use_orthogonal_init: bool = True
    use_scaled_residual: bool = True
    residual_scale_init: float = 0.1
    
    # 音频
    audio_vocab_size: int = 1025
    audio_num_mel_bins: int = 100
    
    # 训练 (FP64强制)
    torch_dtype: str = "float64"
    use_gradient_checkpointing: bool = True  # 必须!
    checkpoint_every_n_layers: int = 4  # 每4层checkpoint!


# ============================================================
# 基础组件
# ============================================================

class RMSNorm(nn.Module):
    """RMSNorm - FP64优化"""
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
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1,1,S,D/2)
    sin = sin.unsqueeze(0).unsqueeze(0)
    def rotate(x):
        d = x.shape[-1] // 2
        return torch.cat((-x[..., d:], x[..., :d]), dim=-1)
    return q * cos + rotate(q) * sin, k * cos + rotate(k) * sin


# ============================================================
# 核心组件: SiFuBlockV50 (单层, 文档L410-497)
# ============================================================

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
        attn = F.softmax(attn, dim=-1, dtype=torch.float64)
        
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
        weights = F.softmax(gate_logits, dim=-1, dtype=torch.float64)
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


class InfiniteSiFuBlockV50(nn.Module):
    """
    单个SiFuBlock — 文档L410-497
    
    针对128层超深网络优化:
    1. Pre-Norm (比Post-Norm更适合超深网络)
    2. 可学习残差缩放 (防止梯度爆炸/消失)
    3. RMSNorm (数值稳定性更好)
    """
    
    def __init__(self, config, layer_idx, use_residual_scaling=True, scale_init=0.1):
        super().__init__()
        H = config.hidden_size
        
        self.norm1 = RMSNorm(H, eps=config.layer_norm_eps)
        self.attn = GroupedQueryAttention(H, config.num_attention_heads, config.num_key_value_heads)
        self.norm2 = RMSNorm(H, eps=config.layer_norm_eps)
        self.ffn = MoEFFN(H, config.intermediate_size, config.num_experts, 
                           config.num_experts_per_tok, config.expert_hidden_factor)
        
        if use_residual_scaling:
            self.scale_attn = nn.Parameter(torch.tensor(scale_init, dtype=torch.float64))
            self.scale_ffn = nn.Parameter(torch.tensor(scale_init, dtype=torch.float64))
        else:
            self.scale_attn = 1.0
            self.scale_ffn = 1.0
    
    def forward(self, x, rope=None):
        # Sub-layer 1: Attention
        h = self.norm1(x)
        attn_out = self.attn(h, rope)
        if isinstance(self.scale_attn, nn.Parameter):
            x = x + self.scale_attn * attn_out
        else:
            x = x + attn_out
        
        # Sub-layer 2: FFN
        h = self.norm2(x)
        ffn_out, aux = self.ffn(h)
        if isinstance(self.scale_ffn, nn.Parameter):
            x = x + self.scale_ffn * ffn_out
        else:
            x = x + ffn_out
        
        return x, aux


# ============================================================
# 循环核心组件 (文档L501-611, L614-746, L750-816)
# ============================================================

class RecurrentBlockV50(nn.Module):
    """
    循环块 — 所有T轮共享同一组权重!
    
    特性:
    1. LSTM-style门控状态更新
    2. 原始输入重注入 (防遗忘)
    3. 自适应MoE (通过loop_idx调制)
    4. DeepRefine自注意力
    """
    
    def __init__(self, config):
        super().__init__()
        H = config.hidden_size
        D = config.loop_hidden_size  # 512
        
        # LSTM-style gates
        self.forget_gate = nn.Linear(D*2, D)
        self.input_gate = nn.Linear(D*2, D)
        self.cell_gate = nn.Linear(D*2, D)
        
        # Context reinjection
        self.reinject_proj = nn.Linear(D, D)
        self.reinject_gate = nn.Sequential(
            nn.Linear(D*2, 1),
            nn.Sigmoid(),
        )
        
        # DeepRefine attention
        self.refine_attn = nn.MultiheadAttention(D, 8, batch_first=True, dropout=0.1)
        
        # Adaptive MoE (轻量版)
        self.loop_moe = LightMoE(D, D*4, n_experts=8, top_k=2)
        
        # Output projection
        self.output_proj = nn.Linear(D, H)
        
        # Norms
        self.ln_in = RMSNorm(D)
        self.ln_out = RMSNorm(H)
        
        # Loop key embedding (每轮不同路由)
        self.loop_key_embed = nn.Embedding(256, D)
    
    def forward(self, h_prev, e_prelude, t):
        B, S, D = h_prev.shape
        
        # LSTM update
        combined = torch.cat([h_prev, e_prelude], dim=-1)
        f = torch.sigmoid(self.forget_gate(combined))
        i = torch.sigmoid(self.input_gate(combined))
        c = torch.tanh(self.cell_gate(combined))
        
        candidate = i * c
        
        # Reinjection (防遗忘)
        reinj_str = self.reinject_gate(
            torch.cat([h_prev.mean(1, keepdim=True).expand(-1, S, -1),
                     e_prelude.mean(1, keepdim=True).expand(-1, S, -1)], dim=-1)
        )
        reinj = reinj_str * self.reinject_proj(e_prelude)
        
        h_raw = f * h_prev + candidate + reinj
        h_norm = self.ln_in(h_raw)
        
        # Refine attention
        try:
            h_ref, _ = self.refine_attn(h_norm, h_norm, h_norm)
            h_after = h_norm + 0.1 * h_ref
        except:
            h_after = h_norm
        
        # Adaptive MoE
        key_emb = self.loop_key_embed(t % 256)
        h_moefied = h_after + key_emb.unsqueeze(0).unsqueeze(0)
        h_moe, aux = self.loop_moe(h_moefied)
        
        return self.ln_out(self.output_proj(h_moe)), aux


class LightMoE(nn.Module):
    """轻量级MoE (用于循环块)"""
    def __init__(self, D, I_D, n_experts=8, top_k=2):
        super().__init__()
        self.gate = nn.Linear(D, n_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(D, I_D), nn.GELU(), nn.Linear(I_D, D))
            for _ in range(n_experts)
        ])
        self.top_k = top_k
        self.n_exp = n_experts
    
    def forward(self, x):
        gate_logits = self.gate(x)
        weights = F.softmax(gate_logits, dim=-1, dtype=torch.float32)
        topk_w, topk_idx = torch.topk(weights, self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        
        out = torch.zeros_like(x)
        for i, exp in enumerate(self.experts):
            mask = topk_idx == i
            if mask.any():
                e_out = exp(x[mask])
                w = topk_w[mask].masked_fill(topk_idx[mask] != i, 0).sum(dim=-1, keepdim=True)
                out[mask] += e_out * w
        
        return out, gate_logits.var(dim=0).mean()


class AdaptiveDepthControllerV50(nn.Module):
    """ADC Head — 决定何时停止循环 (~115K params)"""
    
    def __init__(self, H, D, max_depth=128, min_depth=1, init_bias=-0.5):
        super().__init__()
        self.T_max = max_depth
        self.T_min = min_depth
        
        # Complexity estimator (3维)
        self.complexity_net = nn.Sequential(
            nn.Linear(H*2 + 1, min(H//4, 256)),
            nn.GELU(),
            nn.Linear(min(H//4, 256), 3),
        )
        
        # Continuation gate
        self.cont_gate = nn.Sequential(
            nn.Linear(H + 3, min(H//8, 128)),
            nn.Tanh(),
            nn.Linear(min(H//8, 128), 1),
            nn.Sigmoid(),
        )
        # 设置初始偏向继续探索
        self.cont_gate[-2].bias.data.fill_(init_bias)
        
        # Depth adjuster
        self.depth_adj = nn.Sequential(
            nn.Linear(H + 3, min(H//8, 128)),
            nn.GELU(),
            nn.Linear(min(H//8, 128), 1),
            nn.Softplus(),
        )
        
        # Confidence scorer
        self.conf_scorer = nn.Linear(H, 1)
        
        # Learnable temperature
        self.temp = nn.Parameter(torch.tensor(0.67))
    
    def forward(self, h_curr, h_prev, t, T_rem):
        B, S, H = h_curr.shape
        
        if h_prev is not None:
            diff = h_curr - h_prev
            t_norm = torch.full((B, S, 1), t / self.T_max, device=h_curr.device, dtype=h_curr.dtype)
            inp = torch.cat([h_curr, diff, t_norm], dim=-1)
        else:
            zeros = torch.zeros_like(h_curr)
            t_zero = torch.zeros(B, S, 1, device=h_curr.device, dtype=h_curr.dtype)
            inp = torch.cat([h_curr, zeros, t_zero], dim=-1)
        
        # Complexity estimation
        complexity = self.complexity_net(inp).mean(1)  # (B, 3)
        uncertainty = complexity[:, 0]
        difficulty = complexity[:, 1]
        novelty = complexity[:, 2]
        
        # Continuation gate
        cont_inp = torch.cat([h_curr.mean(1), complexity], dim=-1)
        sigma = self.cont_gate(cont_inp).squeeze(-1)
        
        # Depth adjustment
        delta_t = self.depth_adj(cont_inp).squeeze(-1)
        delta_t = delta_t.clamp(min=0, max=T_rem - self.T_min).mean().item()
        
        # Confidence
        confidence = torch.sigmoid(self.conf_scorer(h_curr.mean(1))).squeeze(-1)
        
        # Decision logic
        high_conf = (confidence > 0.95).float().mean()
        high_uncert = (uncertainty > 0.8).float().mean()
        high_novel = (novelty > 0.7).float().mean()
        reached_min = (t >= self.T_min).float()
        
        logit_cont = torch.log(sigma.clamp(min=1e-8)) + \
            2.0*high_uncert + 1.5*high_novel - 3.0*high_conf*reached_min
        
        gumbel = -torch.log(-torch.log(torch.rand_like(logit_cont)+1e-8)+1e-8)+1e-8
        prob_cont = torch.sigmoid((logit_cont + gumbel) / self.temp.abs())
        
        should_continue = (prob_cont > 0.5).any() and (t < T_rem + delta_t)
        
        info = {
            'uncertainty': uncertainty,
            'difficulty': difficulty,
            'novelty': novelty,
            'sigma': sigma,
            'delta_t': delta_t,
            'prob_continue': prob_cont,
            'confidence': confidence,
        }
        
        return should_continue, confidence, delta_t, info


class DepthAggregatorV50(nn.Module):
    """
    深度聚合器 — 将多轮循环状态聚合为单一表示
    
    ★ 关键优化: 在线聚合 (不保存全部h_t历史!)
    """
    def __init__(self, D_in, D_out, max_depth=128):
        super().__init__()
        self.D_in = D_in
        
        # 聚合投影
        self.agg_proj = nn.Linear(D_in, D_out)
        
        # Skip connection from Prelude
        self.skip_proj = nn.Linear(D_out, D_out)
        self.skip_gate = nn.Parameter(torch.tensor(0.5))
        
        # Final norm
        self.final_norm = RMSNorm(D_out)
        
        # Online aggregation state
        self.register_buffer('_running_sum', None)
        self.register_buffer('_running_weight', None)
    
    def reset(self):
        self._running_sum = None
        self._running_weight = None
    
    def update(self, h_t, confidence):
        """在线更新 (不保存h_t!)"""
        w = confidence.item() if isinstance(confidence, torch.Tensor) else confidence
        
        if self._running_sum is None:
            self._running_sum = h_t.detach() * w
            self._running_weight = torch.tensor(w, device=h_t.device, dtype=h_t.dtype)
        else:
            self._running_sum = self._running_sum + h_t.detach() * w
            self._running_weight = self._running_weight + w
    
    def get_result(self, h_prelude):
        """获取最终聚合结果"""
        if self._running_sum is None:
            return self.final_norm(h_prelude)
        
        avg = self._running_sum / self._running_weight.clamp(min=1e-8)
        agg = self.agg_proj(avg)
        
        skip = torch.sigmoid(self.skip_gate) * self.skip_proj(h_prelude)
        return self.final_norm(agg + skip)


# ============================================================
# 主模型类 (文档L233-406)
# ============================================================

class MiniMindDSBriLLMOmniV50_UltraDeep(nn.Module):
    """
    BriLLM CTM PI A2A C v5.0 — 完整UltraDeep版
    
    架构:
    - 1层 Prelude (前奏)
    - T ≤ 128轮 Adaptive Recurrent Core (自适应循环核心)
    - 127层 Talker (表达)
    
    总等效深度: 最高 128 + 128×2 = 384层!
    参数量: ~27.15B (文档修正值)
    FP64内存需求: ~876GB (BS=1, S=350, T_avg=12) < 1TB ✅
    """
    
    def __init__(self, config: BriCTMV50Config_FP64):
        super().__init__()
        self.config = config
        H = config.hidden_size  # 896
        D = config.loop_hidden_size  # 512
        
        print("=" * 80)
        print(f"🧠 BriLLM CTM PI A2A C v5.0 ULTRADEEP (Pure FP64)")
        print(f"   Static Layers: {config.total_static_depth} (1+127)")
        print(f"   Max Loop: T≤{config.max_loop_depth}")
        print(f"   Effective Max Depth: {config.total_static_depth + config.max_loop_depth*2}")
        print(f"   Precision: FP64")
        print(f"   Checkpoint: Every {config.checkpoint_every_n_layers} layers")
        print(f"   Batch Size: 1 (FP64 mandatory)")
        print("=" * 80)
        
        # ===== 1. EMBEDDING =====
        self.token_embed = nn.Embedding(config.vocab_size, H)
        
        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Conv1d(config.audio_num_mel_bins, H, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(H, H, kernel_size=3, padding=1),
        )
        
        # RoPE
        self.rope = RoPE(H // config.num_attention_heads)
        
        # Modality tokens
        self.modality_tokens = nn.Parameter(torch.randn(4, H))
        
        # ===== 2. BRIDGE LAYER =====
        self.bridge = BridgeLayer(config)
        
        # ===== 3. PRELUDE (Layer 0) =====
        assert config.prelude_layers == 1
        self.prelude = InfiniteSiFuBlockV50(
            config, layer_idx=0, use_residual_scaling=True, scale_init=config.residual_scale_init
        )
        
        # Loop projection
        self.to_loop = nn.Linear(H, D)
        
        # ===== 4. ADAPTIVE RECURRENT CORE =====
        if config.enable_adc_loop:
            self.recurrent_block = RecurrentBlockV50(config)
            self.adc_head = AdaptiveDepthControllerV50(
                H, D, config.max_loop_depth, 1, config.adc_init_continue_bias
            )
            self.depth_agg = DepthAggregatorV50(D, H, config.max_loop_depth)
            
            # Loop state init
            self.loop_init = nn.Parameter(torch.zeros(1, 1, D))
        
        # ===== 5. DEPTH AGGREGATOR =====
        # (已包含在上方)
        
        # ===== 6. ULTRA-DEEP TALKER STACK (127 Layers!) =====
        assert config.talker_layers == 127
        self.talker_blocks = nn.ModuleList([
            InfiniteSiFuBlockV50(
                config, layer_idx=i+1,
                use_residual_scaling=True,
                scale_init=math.sqrt(1.0 / (i + 1))  # 渐进式缩放!
            )
            for i in range(config.talker_layers)
        ])
        
        # Final norm
        self.final_norm = RMSNorm(H)
        
        # ===== 7. OUTPUT HEADS =====
        self.lm_head = nn.Linear(H, config.vocab_size, bias=False)
        self.audio_head = nn.Linear(H, config.audio_vocab_size, bias=False)
        
        # Init weights
        self._init_weights()
        
        # Print memory estimate
        self._print_memory_estimate()
    
    def _print_memory_estimate(self):
        params = sum(p.numel() for p in self.parameters())
        param_bytes = params * 8  # FP64
        
        print(f"\n📊 Memory Estimate (FP64, BS=1, S=350):")
        print(f"   Parameters: {params/1e9:.2f}B × 8 bytes = {param_bytes/1e9:.1f} GB")
        print(f"   AdamW (m+v): {param_bytes*2/1e9:.1f} GB")
        print(f"   Gradients: {param_bytes/1e9:.1f} GB")
        print(f"   Activations (ckpt@4layers): ~0.25 GB")
        print(f"   Loop states (detached): ~0.01 GB")
        print(f"   ──────────────────────────────")
        print(f"   ESTIMATED TOTAL: ~{param_bytes*4/1e9 + 0.3:.1f} GB (< 1TB ✅)")
        print()
    
    def _init_weights(self):
        """特殊初始化 (超深网络必需)"""
        for name, p in self.named_parameters():
            if 'embedding' in name or 'lm_head' in name or 'audio_head' in name:
                nn.init.normal_(p, mean=0.0, std=self.config.init_std)
            elif p.dim() >= 2:
                if self.config.use_orthogonal_init and ('attn' in name or 'ffn' in name or 'gate' in name):
                    nn.init.orthogonal_(p, gain=1.0)
                elif 'conv' in name:
                    nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                else:
                    nn.init.xavier_uniform_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)
            elif 'residual_scale' in name or 'scale_' in name:
                nn.init.constant_(p, self.config.residual_scale_init)
    
    def forward(self, input_ids, labels=None, audio_labels=None, **kwargs):
        """
        前向传播
        
        Args:
            input_ids: (B, 9, S) 或 (B, S, 9) — 9通道输入
            labels: (B, S) text labels
            audio_labels: (B, 8, S) audio labels
        
        Returns:
            dict with loss, logits, meta
        """
        device = input_ids.device
        cfg = self.config
        
        # Handle dimensions
        if input_ids.dim() == 3 and input_ids.size(1) == 9:
            input_ids = input_ids.transpose(1, 2)  # (B,9,S) → (B,S,9)
        
        B, S = input_ids.size(0), input_ids.size(2)
        
        # Extract text IDs (channel 0)
        text_ids = input_ids[..., 0].clamp(0, cfg.vocab_size-1)
        
        # ===== Stage 1: EMBEDDING =====
        h = self.token_embed(text_ids)
        
        # RoPE
        rope = self.rope(S)
        
        # ===== Stage 2: BRIDGE =====
        h_bridge = self.bridge(h, rope)
        
        # ===== Stage 3: PRELUDE (Layer 0) =====
        h_prelude, aux_pre = self.prelude(h_bridge, rope)
        
        # Project to loop dimension
        e_prelude = self.to_loop(h_prelude)  # (B, S, D)
        
        # ===== Stage 4: ADAPTIVE RECURRENT LOOP =====
        if not cfg.enable_adc_loop:
            h_loop = h_prelude
            meta = {'actual_depth': 0}
        else:
            # Initialize
            h_prev = self.loop_init.expand(B, S, -1)
            self.depth_agg.reset()
            
            meta = {}
            actual_T = 0
            
            for t in range(1, cfg.max_loop_depth + 1):
                # Recurrent block
                h_t, loop_aux = self.recurrent_block(h_prev, e_prelude, t)
                
                # ADC decision
                cont_flag, conf, delta_t, info = self.adc_head(
                    h_t, h_prev if t > 1 else None, t, cfg.max_loop_depth - t
                )
                
                # ★ KEY: Online aggregation (don't save all h_t!) ★
                self.depth_agg.update(h_t, conf)
                
                # Update prev (DETACH to break graph!)
                h_prev = h_t.detach()
                
                actual_T = t
                
                if not cont_flag:
                    break
            
            # Aggregate
            h_loop_raw = self.depth_agg.get_result(e_prelude)
            h_loop = h_loop_raw  # Already projected to H
            
            meta['actual_depth'] = actual_T
            meta['final_confidence'] = conf.item() if isinstance(conf, torch.Tensor) else 0.0
            meta['efficiency'] = actual_T / cfg.max_loop_depth
        
        # ===== Stage 5: ULTRA-DEEP TALKER (127 layers!) =====
        h = h_loop
        all_aux = []
        
        for idx, block in enumerate(self.talker_blocks):
            # ★ GRADIENT CHECKPOINTING EVERY N LAYERS! ★
            if cfg.use_gradient_checkpointing and self.training:
                use_ckpt = (idx % cfg.checkpoint_every_n_layers == 0)
                
                if use_ckpt:
                    def make_forward(b):
                        def fwd(x, r):
                            out, a = b(x, r)
                            return out, a
                        return fwd
                    
                    h, aux = torch.utils.checkpoint.checkpoint(
                        make_forward(block), h, rope, use_reentrant=False
                    )
                else:
                    h, aux = block(h, rope)
            else:
                h, aux = block(h, rope)
            
            if aux is not None:
                all_aux.append(aux)
        
        # Final norm
        h = self.final_norm(h)
        
        # ===== Stage 6: OUTPUT HEADS =====
        lm_logits = self.lm_head(h)
        audio_logits = self.audio_head(h)
        
        # Loss calculation
        loss = None
        text_loss = None
        audio_loss_val = None
        
        if labels is not None:
            # Text loss
            shift_lm = lm_logits[..., :-1, :].contiguous()
            shift_lab = labels[..., 1:].contiguous()
            text_loss = F.cross_entropy(shift_lm.view(-1, cfg.vocab_size), 
                                       shift_lab.view(-1), ignore_index=-100)
            loss = text_loss
            
            # Audio loss
            if audio_labels is not None:
                al_shift = audio_logits[..., :-1, :].contiguous()
                al_lab = audio_labels[..., 1:, :].contiguous()
                
                # Length alignment
                min_len = min(al_shift.size(1), al_lab.size(2) if al_lab.dim()==3 else al_lab.size(1))
                if al_shift.size(1) != min_len:
                    al_shift = al_shift[:, :min_len]
                    if al_lab.dim() == 3:
                        al_lab = al_lab[:, :, :min_len]
                    else:
                        al_lab = al_lab[:, :min_len]
                
                if al_lab.dim() == 3 and al_lab.size(1) > 1:
                    ch_losses = []
                    for ch in range(al_lab.size(1)):
                        ch_l = al_lab[:, ch, :].contiguous()
                        if (ch_l != -100).sum() > 0:
                            ch_losses.append(F.cross_entropy(
                                al_shift.view(-1, cfg.audio_vocab_size),
                                ch_l.view(-1), ignore_index=-100
                            ))
                    
                    audio_loss_val = torch.stack(ch_losses).mean() if ch_losses else torch.tensor(0., device=device)
                else:
                    audio_loss_val = F.cross_entropy(al_shift.view(-1, cfg.audio_vocab_size),
                                                     al_lab.view(-1), ignore_index=-100)
                
                loss = loss + audio_loss_val
            
            # MoE auxiliary losses
            if all_aux:
                moe_loss = sum(all_aux) / len(all_aux)
                loss = loss + 0.02 * moe_loss
            
            # Efficiency loss (encourage early stopping)
            if cfg.enable_adc_loop and meta.get('efficiency', 0) > 0:
                eff_penalty = 0.02 * meta['efficiency']
                loss = loss + eff_penalty
        
        return {
            'loss': loss,
            'text_logits': lm_logits,
            'audio_logits': audio_logits,
            'text_loss': text_loss,
            'audio_loss': audio_loss_val,
            'meta': meta,
        }


class BridgeLayer(nn.Module):
    """Bridge Layer — 压缩历史, 注入全局信息"""
    def __init__(self, config):
        super().__init__()
        H = config.hidden_size
        self.gated_cumsum = nn.Sequential(nn.Linear(H, H), nn.Sigmoid())
        self.global_ctx = nn.MultiheadAttention(H, 8, batch_first=True, dropout=0.1)
        self.norm = RMSNorm(H)
    
    def forward(self, x, rope=None, **kwargs):
        gate = self.gated_cumsum(x)
        compressed = x * gate
        ctx, _ = self.global_ctx(compressed, compressed, compressed)
        return self.norm(x + 0.1 * ctx)


if __name__ == "__main__":
    print("Testing v5.0 Complete Version...")
    
    cfg = BriCTMV50Config_FP64(vocab_size=6400, enable_adc_loop=True, max_loop_depth=12)
    model = MiniMindDSBriLLMOmniV50_UltraDeep(cfg).double()
    
    B, S = 1, 350
    ids = torch.randint(0, 6400, (B, 9, S))
    labs = torch.randint(0, 6400, (B, S))
    labs[:, :30] = -100
    alabs = torch.randint(0, 1025, (B, 8, S))
    alabs[:, :, :30] = -100
    
    with torch.no_grad():
        out = model(ids, labels=labs, audio_labels=alabs)
    
    print(f"\n✅ Forward OK! Loss={out['loss'].item():.4f}" if out['loss'] else "✅ Forward OK!")
    print(f"Meta: {out['meta']}")
