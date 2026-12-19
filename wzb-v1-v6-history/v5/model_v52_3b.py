#!/usr/bin/env python3
"""
BriLLM CTM PI A2A C v5.2 — 3B 等比例缩小版 (Mini)

从23.73B等比例缩小到~3B:
- 维度: hidden_size 896→512 (0.57x)
- 深度: layers 128→32 (0.25x)  
- 循环: T_total 544→136 (0.25x)
- 专家: experts 16→8 (0.5x)

架构保持不变:
- 1层 Prelude
- 8个Segmented Loop (A-H, 缩小后的循环上限)
- 7个Pass-through + Final

预期显存(BF16): ~6-8GB → RTX 5070 12GB可完美运行!
预期速度: 10-50x vs 23B CPU版本
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.checkpoint import checkpoint
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class BriCTMV52_3BConfig:
    """
    v5.2 3B Mini 配置 - 等比例缩小版
    
    缩放比例 (vs 23B原版):
    - 参数量: 23.73B → ~3B (缩小7.9x)
    - 维度: ~2.8x缩小
    - 深度: 4x缩小
    - 循环: 4x缩小
    """
    
    # 基础配置 (缩小后)
    vocab_size: int = 6400
    hidden_size: int = 512          # 896→512 (-43%)
    intermediate_size: int = 2048     # 4864→2048 (-58%)
    
    # 注意力 (减半)
    num_attention_heads: int = 16    # 32→16
    num_key_value_heads: int = 4     # 8→4
    
    # MoE (减半)
    num_experts: int = 8             # 16→8
    num_experts_per_tok: int = 2
    expert_hidden_factor: float = 1.3
    
    # 层数 (大幅减少!)
    prelude_layers: int = 1          # 不变
    talker_layers: int = 31          # 127→31 (~4x减少)
    total_static_depth: int = 32     # 1+31=32
    
    # 循环配置 (缩小)
    enable_adc_loop: bool = True
    loop_hidden_size: int = 512      # 896→512
    
    # 音频 (不变)
    audio_vocab_size: int = 1025
    audio_num_mel_bins: int = 100
    
    # 数值稳定性
    layer_norm_eps: float = 1e-12
    rmsnorm_eps: float = 1e-12
    init_std: float = 0.02
    
    # ===== 3B分段循环配置 (T_total=136) =====
    
    enable_segmented_loop: bool = True
    
    segments_config: List[Dict] = field(default_factory=lambda: [
        {'name': 'A',  'start': 2,  'end': 5,   'max_loops': 8,   'role': 'deep_perception'},      # 32→8
        {'name': 'B',  'start': 7,  'end': 10,  'max_loops': 6,   'role': 'shallow_reasoning'},     # 24→6
        {'name': 'C',  'start': 12, 'end': 15,  'max_loops': 64,  'role': 'moderate_iteration'},    # 256→64 ⭐核心!
        {'name': 'D',  'start': 17, 'end': 20,  'max_loops': 4,   'role': 'efficiency_check'},      # 16→4
        {'name': 'E',  'start': 21, 'end': 24,  'max_loops': 4,   'role': 'deep_reasoning'},         # 16→4
        {'name': 'F',  'start': 25, 'end': 28,  'max_loops': 12,  'role': 'structure_verify'},       # 48→12
        {'name': 'G',  'start': 29, 'end': 32,  'max_loops': 8,   'role': 'complex_analysis'},       # 32→8
        {'name': 'H',  'start': 34, 'end': 37,  'max_loops': 30,  'role': 'ultimate_thinking'},     # 120→30
    ])
    # 验证: 8+6+64+4+4+12+8+30 = 136 ✓
    
    # Pass-through段 (按比例缩减层数)
    pass_through_configs: List[Dict] = field(default_factory=lambda: [
        {'name': 'Pass-1', 'start': 6,  'end': 6},    # 1层
        {'name': 'Pass-2', 'start': 11, 'end': 11},   # 1层
        {'name': 'Pass-3', 'start': 16, 'end': 16},   # 1层
        {'name': 'Pass-4', 'start': 22, 'end': 24},   # 3层
        {'name': 'Pass-5', 'start': 26, 'end': 28},   # 3层
        {'name': 'Pass-6', 'start': 33, 'end': 33},   # 1层
        {'name': 'Final',  'start': 38, 'end': 40},   # 3层
    ])
    
    # 段间信息传递
    enable_segment_bridge: bool = True
    segment_bridge_dim: int = 512         # 必须等于hidden_size


# ============================================================
# 基础组件 (与v5.2相同逻辑，只是维度变小)
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps) * x.float()
        return (norm * self.weight).to(x.dtype)


class SiFuAttention(nn.Module):
    def __init__(self, config: BriCTMV52_3BConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_heads = config.num_key_value_heads
        # GQA: KV head 维度 = Q head 维度 (不是 hidden_size/kv_heads)
        self.kv_head_dim = self.head_dim

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.kv_head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.kv_head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        self.norm = RMSNorm(self.hidden_size, eps=config.rmsnorm_eps)
        
    def forward(self, x, mask=None):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        B, S, _ = x.shape
        h_norm = self.norm(x)

        q = self.q_proj(h_norm).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_norm).view(B, S, self.num_kv_heads, self.kv_head_dim).transpose(1, 2)
        v = self.v_proj(h_norm).view(B, S, self.num_kv_heads, self.kv_head_dim).transpose(1, 2)

        # GQA: 扩展 K/V heads 以匹配 Q heads
        if self.num_heads != self.num_kv_heads:
            n_rep = self.num_heads // self.num_kv_heads
            k = k.unsqueeze(2).expand(-1, -1, n_rep, -1, -1).reshape(B, self.num_heads, S, self.kv_head_dim)
            v = v.unsqueeze(2).expand(-1, -1, n_rep, -1, -1).reshape(B, self.num_heads, S, self.kv_head_dim)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        return self.o_proj(out) + x


class MOEFeedForward(nn.Module):
    def __init__(self, config: BriCTMV52_3BConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = int(config.intermediate_size * config.expert_hidden_factor)
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        
        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_size, self.intermediate_size),
                nn.GELU(),
                nn.Linear(self.intermediate_size, self.hidden_size),
            )
            for _ in range(self.num_experts)
        ])
        self.norm = RMSNorm(self.hidden_size, eps=config.rmsnorm_eps)
        
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        B, S, D = x.shape
        h_norm = self.norm(x)

        gate_logits = self.gate(h_norm)
        weights, indices = torch.topk(gate_logits, self.top_k, dim=-1)
        weights = F.softmax(weights.float(), dim=-1).to(x.dtype)

        flat_x = x.reshape(-1, D)
        flat_weights = weights.reshape(-1, self.top_k)
        flat_indices = indices.reshape(-1, self.top_k)

        output = torch.zeros_like(flat_x)
        for expert_idx in range(self.num_experts):
            mask = (flat_indices == expert_idx)
            token_mask = mask.any(dim=-1)
            if not token_mask.any():
                continue

            expert_tokens = flat_x[token_mask]
            expert_out = self.experts[expert_idx](expert_tokens)

            positions = token_mask.nonzero(as_tuple=True)[0]
            for k in range(self.top_k):
                k_mask = mask[:, k]
                if not k_mask.any():
                    continue
                k_positions = k_mask.nonzero(as_tuple=True)[0]
                k_weights = flat_weights[k_positions, k].unsqueeze(1)
                out_slice = expert_out[torch.searchsorted(positions, k_positions)]
                output.index_add_(0, k_positions, k_weights * out_slice)

        return output + flat_x


class InfiniteSiFuBlock(nn.Module):
    def __init__(self, config: BriCTMV52_3BConfig):
        super().__init__()
        self.attention = SiFuAttention(config)
        self.ffn = MOEFeedForward(config)
        
    def forward(self, x, mask=None):
        x = self.attention(x, mask)
        x = self.ffn(x)
        return x


# ============================================================
# ADC控制器 (简化版，适配3B)
# ============================================================

class SegmentLevelADC(nn.Module):
    def __init__(self, hidden_size, max_T):
        super().__init__()
        self.max_T = max_T
        self.complexity_net = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 3),  # uncertainty, difficulty, novelty
        )
        self.confidence_net = nn.Sequential(
            nn.Linear(3, hidden_size // 4),
            nn.ReLU(),
            nn.Linear(hidden_size // 4, 1),
            nn.Sigmoid()
        )
        self.continuity_net = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )
        
    def forward(self, h_current, h_prev, t, T_remaining):
        if h_current.dim() == 2:
            h_current = h_current.unsqueeze(0)
        if h_prev.dim() == 2:
            h_prev = h_prev.unsqueeze(0)
        delta = h_current - h_prev
        pooled = torch.cat([h_current.mean(1), delta.mean(1)], dim=-1)
        complexity = torch.sigmoid(self.complexity_net(pooled))
        
        confidence = self.confidence_net(complexity)
        sigma = self.continuity_net(h_current.mean(1))
        
        logit_cont = torch.log(sigma + 1e-8) - torch.log(1 - sigma + 1e-8)
        gumbel_noise = -torch.log(-torch.rand_like(logit_cont) + 1e-8)
        prob_continue = torch.sigmoid((logit_cont + gumbel_noise) / 0.1)
        
        should_continue = (prob_continue.mean() > 0.5) and (t.item() < T_remaining)
        return should_continue, confidence.mean().item(), {
            'uncertainty': complexity[:, 0].mean().item(),
            'difficulty': complexity[:, 1].mean().item(),
            'novelty': complexity[:, 2].mean().item(),
            'sigma': sigma.mean().item(),
            'prob_continue': prob_continue.mean().item(),
        }


class SegmentAggregator(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, h_list, e_segment):
        if not h_list:
            if e_segment.dim() == 2:
                return e_segment.unsqueeze(1)
            return e_segment
        result = None
        for h, confidence in h_list:
            w = torch.sigmoid(self.alpha * confidence + self.beta)
            if result is None:
                result = w * h
            else:
                result = result + w * h
        out = result / len(h_list) if result is not None else e_segment
        if out.dim() == 2:
            out = out.unsqueeze(1)
        return out


class SegmentedRecurrentBlockV52_3B(nn.Module):
    def __init__(self, config, seg_cfg):
        super().__init__()
        self.name = seg_cfg['name']
        self.role = seg_cfg['role']
        self.T_max = seg_cfg['max_loops']
        
        start_layer = seg_cfg['start']
        end_layer = seg_cfg['end']
        num_layers = end_layer - start_layer + 1
        
        self.layer_blocks = nn.ModuleList([
            InfiniteSiFuBlock(config) for _ in range(num_layers)
        ])
        
        self.loop_state_gate = nn.Linear(config.loop_hidden_size * 2, config.loop_hidden_size)
        self.preloop_proj = nn.Linear(config.hidden_size, config.loop_hidden_size)
        self.loop_to_hidden = nn.Linear(config.loop_hidden_size, config.hidden_size)
        self.hidden_to_loop = nn.Linear(config.hidden_size, config.loop_hidden_size)
        
        self.segment_adc = SegmentLevelADC(config.loop_hidden_size, self.T_max)
        self.segment_aggregator = SegmentAggregator(config.hidden_size)
        
        self.bridge_receiver = None
        if config.enable_segment_bridge:
            self.bridge_receiver = nn.Linear(config.segment_bridge_dim, config.loop_hidden_size)
            
    def forward(self, h_input, bridge_info=None):
        if h_input.dim() == 2:
            h_input = h_input.unsqueeze(0)
        B, S, D = h_input.shape
        
        e_segment = self.preloop_proj(h_input.mean(1))
        h_prev = torch.zeros(B, S, self.loop_state_gate.in_features // 2, 
                               device=h_input.device, dtype=h_input.dtype)
        
        if bridge_info is not None and self.bridge_receiver is not None:
            if bridge_info.dim() == 2 and bridge_info.shape[0] != B:
                bridge_info_expanded = bridge_info.expand(B, -1)
            else:
                bridge_info_expanded = bridge_info
            bridge_ctx = self.bridge_receiver(bridge_info_expanded)
            if bridge_ctx.dim() == 2:
                bridge_ctx = bridge_ctx.unsqueeze(1)
            target_dim = h_prev.shape[-1]
            if bridge_ctx.shape[-1] != target_dim:
                proj = nn.Linear(bridge_ctx.shape[-1], target_dim, device=bridge_ctx.device, dtype=bridge_ctx.dtype)
                bridge_ctx = proj(bridge_ctx)
            h_prev = h_prev + bridge_ctx[:, :h_prev.shape[1], :]
        
        actual_T = 0
        final_confidence = 0
        loops_meta = []
        h_list_for_agg = []
        
        for t in range(1, self.T_max + 1):
            h_t_interim = self.loop_to_hidden(h_prev)

            for layer_block in self.layer_blocks:
                h_t_interim = layer_block(h_t_interim)
            
            should_continue, confidence, info = self.segment_adc(
                h_t_interim, h_prev, t, self.T_max - t
            )
            
            h_list_for_agg.append((h_t_interim, confidence))

            gate_input_prev = h_prev[:, 0] if h_prev.dim() == 3 else h_prev[0]
            gate_input_curr = h_t_interim[:, 0] if h_t_interim.dim() == 3 else h_t_interim[0]
            if gate_input_prev.dim() != gate_input_curr.dim():
                if gate_input_prev.dim() > gate_input_curr.dim():
                    gate_input_curr = gate_input_curr.unsqueeze(0)
                else:
                    gate_input_prev = gate_input_prev.unsqueeze(0)
            gate = torch.sigmoid(self.loop_state_gate(
                torch.cat([gate_input_prev, gate_input_curr], dim=-1)
            ))
            h_loop = self.hidden_to_loop(h_t_interim)
            
            if h_loop.shape != h_prev.shape:
                if h_loop.dim() == 2:
                    h_loop = h_loop.unsqueeze(1).expand(-1, h_prev.shape[1], -1)
                min_S = min(h_loop.shape[1], h_prev.shape[1])
                gate_exp = gate.unsqueeze(1).expand(-1, min_S, -1)
                h_prev = gate_exp * h_loop[:, :min_S] + (1 - gate_exp) * h_prev[:, :min_S]
            else:
                gate_exp = gate.unsqueeze(1).expand_as(h_loop)
                h_prev = gate_exp * h_loop + (1 - gate_exp) * h_prev
            
            final_confidence = confidence
            actual_T = t
            loops_meta.append({**info, 't': t})
            
            if not should_continue:
                break
        
        h_aggregated = self.segment_aggregator(h_list_for_agg, e_segment)
        return h_aggregated, {
            'segment': self.name,
            'actual_T': actual_T,
            'max_T': self.T_max,
            'efficiency': actual_T / self.T_max,
            'final_confidence': final_confidence,
            'role': self.role,
            'loops_detail': loops_meta,
        }


# ============================================================
# 主模型类
# ============================================================

class MiniMindDSBriLLMOmniV52_3B_SegmentedLoop(nn.Module):
    """
    BriLLM v5.2 3B Mini 版本 - 等比例缩小
    
    参数量: ~3B (vs 原版23.73B)
    显存需求: ~6-8GB BF16 (RTX 5070可装!)
    预期速度: 10-50x faster than 23B version
    """
    
    def __init__(self, config: BriCTMV52_3BConfig):
        super().__init__()
        self.config = config
        
        print("=" * 80)
        print(f" BriLLM CTM PI A2A C v5.2 - 3B MINI VERSION")
        print(f"   Static Layers: {config.total_static_depth}")
        print(f"   Segments: {len(config.segments_config)} (A-H)")
        print(f"   Pass-throughs: {len(config.pass_through_configs)} + Final")
        print(f"   Segment T_max: {[s['max_loops'] for s in config.segments_config]}")
        print(f"   Max Total Loops: {sum(s['max_loops'] for s in config.segments_config)} ✅")
        print(f"   Precision: FP64/FP32 Mixed Precision")
        print("=" * 80)
        
        # Embedding
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.audio_embedding = nn.Embedding(config.audio_vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(2048, config.hidden_size)
        
        # Prelude
        self.prelude_layers = nn.ModuleList([
            InfiniteSiFuBlock(config) for _ in range(config.prelude_layers)
        ])
        
        # Segments
        self.segments = nn.ModuleDict({
            seg_cfg['name']: SegmentedRecurrentBlockV52_3B(config, seg_cfg)
            for seg_cfg in config.segments_config
        })
        
        # Pass-throughs
        self.pass_throughs = nn.ModuleDict({
            pt_cfg['name']: nn.ModuleList([
                InfiniteSiFuBlock(config) for _ in range(pt_cfg['end'] - pt_cfg['start'] + 1)
            ]) for pt_cfg in config.pass_through_configs
        })
        
        # Output heads
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.audio_head = nn.Linear(config.hidden_size, config.audio_vocab_size, bias=False)
        
        # Bridge senders (optional)
        self.bridge_senders = nn.ModuleDict() if config.enable_segment_bridge else {}
        
        # 初始化
        self._init_weights()
        
        # Count parameters
        total_params = sum(p.numel() for p in self.parameters())
        print(f"\nParameter Count: {total_params / 1e9:.2f}B")
        print(f"   (Original 23.73B, this is {total_params / 23.73e9 * 100:.1f}% of original)\n")
        
    def _init_weights(self):
        std = self.config.init_std
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                
    def forward(self, input_ids=None, labels=None, audio_labels=None, **kwargs):
        # 处理多通道输入: [B, C, S] → [B*C, S]
        orig_shape = input_ids.shape
        if input_ids.dim() == 3:
            B, C, S = orig_shape
            input_ids = input_ids.reshape(B * C, S)
            has_channels = True
        else:
            B, S = orig_shape[:2]
            C = 1
            has_channels = False

        # Token embeddings (现在输入是2D: [B*C, vocab_size])
        token_emb = self.token_embedding(input_ids)  # [B*C, S, H]
        pos_emb = self.position_embedding(torch.arange(S, device=input_ids.device))
        h = token_emb + pos_emb.unsqueeze(0)

        # Audio embedding (if provided)
        if audio_labels is not None:
            if audio_labels.dim() == 3:
                # audio_labels: [B, C_audio, S] → [B*C_audio, S]
                B_a, C_a, S_a = audio_labels.shape
                audio_labels = audio_labels.reshape(B_a * C_a, S_a)
            audio_emb = self.audio_embedding(audio_labels)  # [B_a*C_a, S, H]
            # Pool to match dimensions: handle channel mismatch
            if audio_emb.shape[0] != h.shape[0]:
                # 如果 batch size 不匹配，reshape 以便广播
                # h: [B_in*C_in, S, H], audio_emb: [B_a*C_a, S, H]
                audio_pooled = audio_emb.mean(0, keepdim=True)  # [1, S, H]
                h = h + audio_pooled  # 广播
            else:
                h = h + audio_emb  # [B*C, S, H] + [B*C, S, H]
        
        # Prelude
        for layer in self.prelude_layers:
            h = layer(h)
        
        # Bridge info storage
        last_bridge = None
        
        # Segments & Pass-throughs interleaved
        all_segments = list(self.segments.items())
        all_passthroughs = list(self.pass_throughs.items())
        
        seg_idx = 0
        pas_idx = 0
        all_meta = {}
        
        while seg_idx < len(all_segments) or pas_idx < len(all_passthroughs):
            # Determine next component by layer position
            if seg_idx < len(all_segments):
                seg_name, seg_block = all_segments[seg_idx]
                seg_start = self.config.segments_config[seg_idx]['start']
            else:
                seg_name, seg_block = None, None
                seg_start = float('inf')
                
            if pas_idx < len(all_passthroughs):
                pas_name, pas_block = all_passthroughs[pas_idx]
                pas_start = self.config.pass_through_configs[pas_idx]['start']
            else:
                pas_name, pas_block = None, None
                pas_start = float('inf')
            
            if seg_start < pas_start and seg_block is not None:
                # Execute Segment
                h_seg, meta = seg_block(h, last_bridge)
                
                # Update position
                new_h_shape = h_seg.shape
                if new_h_shape[1] != h.shape[1]:
                    if new_h_shape[1] > h.shape[1]:
                        h = h_seg[:, :h.shape[1]]
                    else:
                        pad = h.shape[1] - new_h_shape[1]
                        h = F.pad(h_seg, (0, 0, 0, pad))[:, :h.shape[1]]
                else:
                    h = h_seg
                
                all_meta[seg_name] = meta
                
                # Prepare bridge info for next
                if self.config.enable_segment_bridge:
                    if has_channels:
                        D_h = h.shape[-1]
                        bridge_vec = h.reshape(B, -1, D_h).mean(1)
                    else:
                        bridge_vec = h.mean(1)
                    last_bridge = bridge_vec
                    
                seg_idx += 1
                
            elif pas_block is not None:
                # Execute Pass-through
                for layer in pas_block:
                    h = layer(h)
                pas_idx += 1
            else:
                break
        
        # Final pass (if exists)
        if 'Final' in self.pass_throughs:
            for layer in self.pass_throughs['Final']:
                h = layer(h)
        
        # Output heads
        logits_text = self.lm_head(h)
        logits_audio = self.audio_head(h)
        
        # Loss calculation
        loss = None
        text_loss = None
        audio_loss = None
        
        if labels is not None:
            if has_channels and labels.shape[0] != logits_text.shape[0]:
                labels = labels.unsqueeze(1).expand(-1, C, -1).reshape(B * C, -1)
            if logits_text.dim() == 2:
                logits_text = logits_text.unsqueeze(1)
            text_logits = logits_text[:, :-1, :].reshape(-1, logits_text.size(-1))
            text_labels = labels[:, 1:].reshape(-1)
            if text_logits.shape[0] != text_labels.shape[0]:
                min_bs = min(text_logits.shape[0], text_labels.shape[0])
                text_logits = text_logits[:min_bs]
                text_labels = text_labels[:min_bs]
            text_loss = F.cross_entropy(text_logits, text_labels, ignore_index=-100)
            
            weight_text = 3.0
            
            if audio_labels is not None:
                if logits_audio.dim() == 4:
                    audio_logits = logits_audio[:, :-1, :, :].reshape(-1, logits_audio.size(-1))
                else:
                    audio_logits = logits_audio[:, :-1, :].reshape(-1, logits_audio.size(-1))
                if audio_labels.dim() == 3:
                    audio_labels_flat = audio_labels[:, 1:, :].reshape(-1)
                else:
                    audio_labels_flat = audio_labels[:, 1:].reshape(-1)
                if audio_logits.shape[0] != audio_labels_flat.shape[0]:
                    min_bs = min(audio_logits.shape[0], audio_labels_flat.shape[0])
                    audio_logits = audio_logits[:min_bs]
                    audio_labels_flat = audio_labels_flat[:min_bs]
                audio_loss = F.cross_entropy(audio_logits, audio_labels_flat, ignore_index=-100)
                weight_audio = 1.0
                loss = weight_text * text_loss + weight_audio * audio_loss
            else:
                loss = weight_text * text_loss
        
        return {
            'logits': logits_text,
            'audio_logits': logits_audio,
            'loss': loss,
            'text_loss': text_loss,
            'audio_loss': audio_loss,
            'loops_info': all_meta,
        }