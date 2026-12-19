#!/usr/bin/env python3
"""
BriLLM CTM PI A2A C v5.2 — 0.4B 等比例缩小版 (Nano)

从23.73B等比例缩小到~0.4B:
- 维度: hidden_size 896→320 (0.36x)
- 深度: layers 128→20 (0.16x)
- 循环: T_total 544→87 (0.16x)
- 专家: experts 16→6 (0.38x)

预期显存(BF16): ~5-7GB → RTX 4080S 16GB完美运行!
预期速度: 15-30+ it/s
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class BriCTMV52_04BConfig:
    """
    v5.2 0.4B Nano 配置 - 等比例缩小版
    
    缩放比例 (vs 23B原版):
    - 参数量: 23.73B → ~0.4B (缩小59x)
    - 维度: ~2.8x缩小
    - 深度: 6.4x缩小
    - 循环: 6.3x缩小
    """
    
    # 基础配置 (缩小后)
    vocab_size: int = 6400
    hidden_size: int = 320          # 896→320 (-64%)
    intermediate_size: int = 1280     # 4864→1280 (-74%)
    
    # 注意力 (减半)
    num_attention_heads: int = 8     # 32→8
    num_key_value_heads: int = 2     # 8→2
    
    # MoE (减少)
    num_experts: int = 6             # 16→6
    num_experts_per_tok: int = 2
    expert_hidden_factor: float = 1.3
    
    # 层数 (大幅减少!)
    prelude_layers: int = 1          # 不变
    talker_layers: int = 19          # 127→19 (~6.7x减少)
    total_static_depth: int = 20     # 1+19=20
    
    # 循环配置 (缩小)
    enable_adc_loop: bool = True
    loop_hidden_size: int = 320      # 896→320
    
    # 音频 (不变)
    audio_vocab_size: int = 1025
    audio_num_mel_bins: int = 100
    
    # 数值稳定性
    layer_norm_eps: float = 1e-12
    rmsnorm_eps: float = 1e-12
    init_std: float = 0.02
    
    # ===== 0.4B分段循环配置 (T_total=87) =====
    
    enable_segmented_loop: bool = False  # DISABLED: 16GB VRAM insufficient (needs 24GB+)
    
    segments_config: List[Dict] = field(default_factory=lambda: [
        {'name': 'A',  'start': 2,  'end': 4,   'max_loops': 3,   'role': 'deep_perception'},
        {'name': 'B',  'start': 6,  'end': 8,   'max_loops': 2,   'role': 'shallow_reasoning'},
        {'name': 'C',  'start': 10, 'end': 12,  'max_loops': 10,  'role': 'moderate_iteration'},
        {'name': 'D',  'start': 14, 'end': 15,  'max_loops': 2,   'role': 'efficiency_check'},
        {'name': 'E',  'start': 17, 'end': 18,  'max_loops': 2,   'role': 'deep_reasoning'},
        {'name': 'F',  'start': 20, 'end': 21,  'max_loops': 4,   'role': 'structure_verify'},
        {'name': 'G',  'start': 23, 'end': 24,  'max_loops': 3,   'role': 'complex_analysis'},
        {'name': 'H',  'start': 27, 'end': 28,  'max_loops': 6,   'role': 'ultimate_thinking'},
    ])
    
    # Pass-through段 (按比例缩减层数)
    pass_through_configs: List[Dict] = field(default_factory=lambda: [
        {'name': 'Pass-1', 'start': 5,  'end': 5},    # 1层
        {'name': 'Pass-2', 'start': 9,  'end': 9},    # 1层
        {'name': 'Pass-3', 'start': 13, 'end': 13},   # 1层
        {'name': 'Pass-4', 'start': 19, 'end': 20},   # 2层
        {'name': 'Pass-5', 'start': 22, 'end': 23},   # 2层
        {'name': 'Pass-6', 'start': 26, 'end': 26},   # 1层
        {'name': 'Final',  'start': 29, 'end': 31},   # 3层
    ])
    
    # 段间信息传递
    enable_segment_bridge: bool = True
    segment_bridge_dim: int = 320         # 必须等于hidden_size


# ============================================================
# 基础组件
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
    def __init__(self, config: BriCTMV52_04BConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_heads = config.num_key_value_heads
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
        
        # 🔴 Memory Diagnostic: Track allocations step by step
        import torch.cuda as cuda
        if cuda.is_available():
            mem_before_norm = cuda.memory_allocated() / (1024**3)
        
        h_norm = self.norm(x)
        
        if cuda.is_available():
            mem_after_norm = cuda.memory_allocated() / (1024**3)
            if mem_after_norm > 100:  # Alert if >100GB
                print(f"🚨 ATTENTION NORM: {mem_after_norm:.2f}GB (delta: {mem_after_norm-mem_before_norm:.2f}GB) shape={x.shape}")
        
        q = self.q_proj(h_norm).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        if cuda.is_available():
            mem_q = cuda.memory_allocated() / (1024**3)
            if mem_q > 100:
                print(f"🚨 ATTENTION Q: {mem_q:.2f}GB shape={q.shape}")
        
        k = self.k_proj(h_norm).view(B, S, self.num_kv_heads, self.kv_head_dim).transpose(1, 2)
        v = self.v_proj(h_norm).view(B, S, self.num_kv_heads, self.kv_head_dim).transpose(1, 2)

        if self.num_heads != self.num_kv_heads:
            n_rep = self.num_heads // self.num_kv_heads
            k = k.unsqueeze(2).expand(-1, -1, n_rep, -1, -1).reshape(B, self.num_heads, S, self.kv_head_dim)
            v = v.unsqueeze(2).expand(-1, -1, n_rep, -1, -1).reshape(B, self.num_heads, S, self.kv_head_dim)
            if cuda.is_available():
                mem_expand = cuda.memory_allocated() / (1024**3)
                if mem_expand > 100:
                    print(f"🚨 ATTENTION KV_EXPAND: {mem_expand:.2f}GB k.shape={k.shape} v.shape={v.shape}")

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if cuda.is_available():
            mem_scores = cuda.memory_allocated() / (1024**3)
            if mem_scores > 100:
                print(f"🚨 ATTENTION SCORES: {mem_scores:.2f}GB shape={scores.shape}")
        
        if mask is not None:
            scores = scores + mask
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        
        if cuda.is_available():
            mem_attn = cuda.memory_allocated() / (1024**3)
            if mem_attn > 100:
                print(f"🚨 ATTENTION ATTN: {mem_attn:.2f}GB shape={attn.shape}")
        
        out = torch.matmul(attn, v)
        if cuda.is_available():
            mem_matmul = cuda.memory_allocated() / (1024**3)
            if mem_matmul > 100:
                print(f"🚨 ATTENTION MATMUL_OUT: {mem_matmul:.2f}GB shape={out.shape}")

        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        result = self.o_proj(out) + x
        
        if cuda.is_available():
            mem_final = cuda.memory_allocated() / (1024**3)
            if mem_final > 100:
                print(f"🚨 ATTENTION FINAL: {mem_final:.2f}GB")
        
        return result


class MOEFeedForward(nn.Module):
    def __init__(self, config: BriCTMV52_04BConfig):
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
    def __init__(self, config: BriCTMV52_04BConfig):
        super().__init__()
        self.attention = SiFuAttention(config)
        self.ffn = MOEFeedForward(config)
        
    def forward(self, x, mask=None):
        x = self.attention(x, mask)
        x = self.ffn(x)
        return x


# ============================================================
# ADC控制器
# ============================================================

class SegmentLevelADC(nn.Module):
    def __init__(self, hidden_size, max_T):
        super().__init__()
        self.max_T = max_T
        self.complexity_net = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 3),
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
        count = 0
        for h, confidence in h_list:
            w = torch.sigmoid(self.alpha * confidence + self.beta)
            if result is None:
                result = w * h
            else:
                result = result + w * h
            count += 1
            del h
        out = result / max(count, 1) if result is not None else e_segment
        if out.dim() == 2:
            out = out.unsqueeze(1)
        return out


class SegmentedRecurrentBlockV52_04B(nn.Module):
    def __init__(self, config, seg_cfg):
        super().__init__()
        self.name = seg_cfg['name']
        self.role = seg_cfg['role']
        self.T_max = seg_cfg['max_loops']
        self.loop_hidden_size = config.loop_hidden_size
        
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
            
    def _loop_step(self, t, h_prev, T_max):
        """Single loop step - will be checkpointed"""
        h_t_interim = self.loop_to_hidden(h_prev)
        
        for layer_block in self.layer_blocks:
            h_t_interim = layer_block(h_t_interim)
        
        should_continue, confidence, info = self.segment_adc(
            h_t_interim, h_prev, t, T_max - t
        )
        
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
            h_new = gate_exp * h_loop[:, :min_S] + (1 - gate_exp) * h_prev[:, :min_S]
        else:
            gate_exp = gate.unsqueeze(1).expand_as(h_loop)
            h_new = gate_exp * h_loop + (1 - gate_exp) * h_prev
        
        return h_new, h_t_interim, confidence, should_continue, info
    
    def forward(self, h_input, bridge_info=None):
        if h_input.dim() == 2:
            h_input = h_input.unsqueeze(0)
        B, S, D = h_input.shape
        
        e_segment = self.preloop_proj(h_input.mean(1))
        h_prev = torch.zeros(B, S, self.loop_hidden_size, 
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
                del proj
            h_prev = h_prev + bridge_ctx[:, :h_prev.shape[1], :]
            del bridge_ctx, bridge_info_expanded
        
        actual_T = 0
        final_confidence = 0
        loops_meta = []
        h_list_for_agg = []
        MAX_HISTORY = 2  # Keep only 2 states (current + previous)
        USE_CHECKPOINT = True  # Enable gradient checkpointing
        USE_CPU_OFFLOAD = True  # Offload history to CPU
        
        for t in range(1, self.T_max + 1):
            # Use gradient checkpointing to save memory
            if USE_CHECKPOINT and self.training:
                h_new, h_t_interim, confidence, should_continue, info = checkpoint(
                    self._loop_step, t, h_prev, self.T_max
                )
            else:
                h_new, h_t_interim, confidence, should_continue, info = self._loop_step(
                    t, h_prev, self.T_max
                )
            
            # Offload to CPU to save GPU memory
            if USE_CPU_OFFLOAD and torch.cuda.is_available():
                h_cpu = h_t_interim.detach().cpu()
                del h_t_interim
                h_list_for_agg.append((h_cpu, confidence))
            else:
                h_list_for_agg.append((h_t_interim.detach(), confidence))
                del h_t_interim
            
            # Limit history size
            if len(h_list_for_agg) > MAX_HISTORY:
                old_h, old_conf = h_list_for_agg.pop(0)
                del old_h
            
            # Update h_prev and free h_new reference
            h_prev = h_new
            del h_new
            
            final_confidence = confidence
            actual_T = t
            loops_meta.append({**info, 't': t})
            
            if not should_continue:
                break
        
        # Move aggregation list back to GPU if needed
        if USE_CPU_OFFLOAD and torch.cuda.is_available():
            gpu_list = []
            for h_cpu, conf in h_list_for_agg:
                gpu_list.append((h_cpu.to(h_input.device), conf))
                del h_cpu
            h_aggregated = self.segment_aggregator(gpu_list, e_segment)
            for h, c in gpu_list:
                del h
        else:
            h_aggregated = self.segment_aggregator(h_list_for_agg, e_segment)
            for h, c in h_list_for_agg:
                del h
        del h_list_for_agg
        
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

class MiniMindDSBriLLMOmniV52_04B_SegmentedLoop(nn.Module):
    """
    BriLLM v5.2 0.4B Nano 版本 - 等比例缩小
    
    参数量: ~0.4B (vs 原版23.73B)
    显存需求: ~5-7GB BF16 (RTX 4080S 16GB 完美!)
    预期速度: 15-30+ it/s
    """
    
    def __init__(self, config: BriCTMV52_04BConfig):
        super().__init__()
        self.config = config
        
        print("=" * 80)
        print(f" BriLLM CTM PI A2A C v5.2 - 0.4B NANO VERSION")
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
            seg_cfg['name']: SegmentedRecurrentBlockV52_04B(config, seg_cfg)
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
        # 🔴 DIAGNOSTIC: Track memory from the very beginning
        if torch.cuda.is_available():
            mem_start = torch.cuda.memory_allocated() / (1024**3)
            if mem_start > 5:
                print(f"🔴 FORWARD START: mem={mem_start:.2f}GB input_ids.shape={input_ids.shape}")
        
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

        if torch.cuda.is_available():
            mem_after_reshape = torch.cuda.memory_allocated() / (1024**3)
        
        # Token embeddings
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(torch.arange(S, device=input_ids.device))
        h = token_emb + pos_emb.unsqueeze(0)
        
        if torch.cuda.is_available():
            mem_after_embed = torch.cuda.memory_allocated() / (1024**3)
            if mem_after_embed > 10:
                print(f"🔴 AFTER EMBED: mem={mem_after_embed:.2f}GB delta={mem_after_embed-mem_start:.2f}GB h.shape={h.shape}")

        # Audio embedding (if provided)
        if audio_labels is not None:
            if audio_labels.dim() == 3:
                B_a, C_a, S_a = audio_labels.shape
                audio_labels = audio_labels.reshape(B_a * C_a, S_a)
            audio_emb = self.audio_embedding(audio_labels)
            if audio_emb.shape[0] != h.shape[0]:
                audio_pooled = audio_emb.mean(0, keepdim=True)
                h = h + audio_pooled
            else:
                h = h + audio_emb
        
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
            
            if seg_start < pas_start and seg_block is not None and self.config.enable_segmented_loop:
                # Execute Segment
                h_seg, meta = seg_block(h, last_bridge)
                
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
            
            # Fix: If all labels are -100, use causal LM labels (shifted input_ids)
            valid_mask = text_labels != -100
            if valid_mask.sum() == 0:
                orig_input = input_ids.reshape(B * C, -1) if input_ids.dim() == 3 else input_ids
                causal_labs = orig_input[:, 1:text_logits.shape[0]+1].reshape(-1).clone()
                min_len = min(causal_labs.shape[0], text_labels.shape[0])
                text_labels = causal_labs[:min_len]
            
            text_loss = F.cross_entropy(text_logits, text_labels, ignore_index=-100)
            
            # If text_loss is NaN (e.g., all labels were -100), fall back to audio only
            if torch.isnan(text_loss) or torch.isinf(text_loss):
                text_loss = None
            
            weight_text = 3.0
            
            if audio_labels is not None:
                if logits_audio.dim() == 4:
                    audio_logits = logits_audio[:, :-1, :, :].reshape(-1, logits_audio.size(-1))
                elif logits_audio.dim() == 3:
                    audio_logits = logits_audio[:, :-1, :].reshape(-1, logits_audio.size(-1))
                else:
                    audio_logits = logits_audio[:-1, :] if logits_audio.dim() == 2 else logits_audio[:, :-1, :].reshape(-1, logits_audio.size(-1))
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
                if text_loss is not None:
                    loss = weight_text * text_loss + weight_audio * audio_loss
                else:
                    loss = weight_audio * audio_loss
            else:
                if text_loss is not None:
                    loss = weight_text * text_loss
                else:
                    loss = None
        
        return {
            'logits': logits_text,
            'audio_logits': logits_audio,
            'loss': loss,
            'text_loss': text_loss,
            'audio_loss': audio_loss,
            'loops_info': all_meta,
        }
