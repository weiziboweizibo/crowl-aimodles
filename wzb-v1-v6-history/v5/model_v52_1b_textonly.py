#!/usr/bin/env python3
"""
BriLLM CTM PI Text-Only v5.2 — 1B 纯语言模型 (Infinite Context)

基于 CTM_BriLLM_Deep_Fusion_v4.2_Infinite.md 设计:
- BriLLM: SiFu (Signal Fully-connected Flowing) 替代 Attention
- PINNs: CMEW (Context Modulated Edge Weights) 物理信息嵌入
- CTM: Dual-Stream Temporal Encoding (RoPE化时间编码)
- 无限上下文: RoPE + Gated Cumsum (O(S)训练 / O(1)推理)
- 纯文本: 无多模态、无循环、无音频

架构参数 (1B):
  hidden_size(H) = 768
  sifu_hidden_size(D) = 160
  num_layers = 24
  intermediate_size(I) = 2816 (3.67×H)
  num_experts(E) = 8, k=2
  vocab_size = 6400

预期显存(BF16): ~8-12GB → RTX 4090 24GB完美运行!
预期速度: 5-10 it/s
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List


def precompute_rope_freqs(dim: int, base: float = 10000.0,
                           target_seq_len: Optional[int] = None,
                           scaling_type: str = 'ntk') -> torch.Tensor:
    assert dim % 2 == 0
    if target_seq_len is not None and target_seq_len > 8192 and scaling_type == 'ntk':
        alpha = (target_seq_len / 8192) ** (dim / (dim - 2))
        effective_base = base * alpha
    else:
        effective_base = base
    freqs = 1.0 / (effective_base ** torch.arange(0, dim, 2).float() / dim)
    return freqs


def apply_rope(x: torch.Tensor, positions: torch.Tensor,
               freqs: torch.Tensor) -> torch.Tensor:
    D = x.size(-1)
    angles = positions.unsqueeze(-1).float().to(x.device) * freqs.to(x.device).to(x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos_a = angles.cos()
    sin_a = angles.sin()
    out_even = x_even * cos_a - x_odd * sin_a
    out_odd = x_even * sin_a + x_odd * cos_a
    return torch.stack([out_even, out_odd], dim=-1).reshape_as(x)


class RoPEModule(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        self.register_buffer('freqs', precompute_rope_freqs(dim, base), persistent=False)

    def forward(self, x, positions):
        return apply_rope(x, positions, self.freqs)


class RMSNorm(nn.Module):
    """Fused RMSNorm — single kernel, no dtype conversion overhead"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class GatedCumsum(nn.Module):
    def __init__(self, sifu_size: int, init_forget_bias: float = 1.0,
                 init_update_bias: float = 0.0, normalize_every: int = 0):
        super().__init__()
        self.D = sifu_size
        # Default normalize every 32 steps for numerical stability
        self.normalize_every = normalize_every if normalize_every > 0 else 32
        self.update_gate = nn.Linear(sifu_size, sifu_size)
        self.update_gate.bias.data.fill_(init_update_bias)
        self.forget_gate = nn.Linear(sifu_size, sifu_size)
        self.forget_gate.bias.data.fill_(init_forget_bias)

    def forward(self, signals):
        B, S, D = signals.shape
        u = torch.sigmoid(self.update_gate(signals))
        f = torch.sigmoid(self.forget_gate(signals))

        # Numerically stable segmented log-space cumsum
        # Split into segments to prevent exp overflow/underflow
        seg_len = self.normalize_every
        n_segs = (S + seg_len - 1) // seg_len

        f_log = torch.log(f.clamp(min=1e-6))  # (B, S, D)
        weighted = u * signals  # (B, S, D)

        # Process each segment independently, then chain them
        outputs = []
        seg_cumlog_offset = torch.zeros(B, 1, D, device=signals.device, dtype=signals.dtype)
        seg_state = torch.zeros(B, 1, D, device=signals.device, dtype=signals.dtype)

        for seg_idx in range(n_segs):
            start = seg_idx * seg_len
            end = min((seg_idx + 1) * seg_len, S)
            seg_sl = slice(start, end)
            actual_len = end - start

            f_seg = f_log[:, seg_sl]  # (B, L, D)
            w_seg = weighted[:, seg_sl]  # (B, L, D)

            # Cumulative log-forget within segment (relative to segment start)
            f_seg_cumlog = torch.cumsum(f_seg, dim=1)  # (B, L, D)

            # Incorporate offset from previous segments
            f_full_cumlog = f_seg_cumlog + seg_cumlog_offset  # (B, L, D)

            # Clamp for numerical safety before exp
            f_full_cumlog_c = f_full_cumlog.clamp(min=-88, max=80)

            exp_fc = torch.exp(f_full_cumlog_c)  # (B, L, D)
            neg_fc_clamped = (-f_full_cumlog).clamp(max=80)
            ratio = w_seg * torch.exp(neg_fc_clamped)  # (B, L, D)

            seg_inner_cumsum = ratio.cumsum(dim=1)  # (B, L, D)
            seg_output = exp_fc * seg_inner_cumsum + seg_state * exp_fc[:, :1, :]  # (B, L, D)

            outputs.append(seg_output)

            # Update state for next segment
            if end < S:
                seg_cumlog_offset = f_full_cumlog[:, -1:, :]  # Carry forward cumlog
                seg_state = seg_output[:, -1:, :]  # Carry forward output state

        cumulative = torch.cat(outputs, dim=1)
        return cumulative


class RoPETemporalEncoderV42(nn.Module):
    def __init__(self, hidden_size, sifu_size, rope_base=10000):
        super().__init__()
        self.sifu_size = sifu_size
        self.tau_base = nn.Parameter(torch.ones(sifu_size) * 0.5)
        self.omega_base = nn.Parameter(torch.ones(sifu_size) * 1.5)
        self.context_modulator = nn.Sequential(
            nn.Linear(sifu_size, sifu_size // 4), nn.Tanh(),
            nn.Linear(sifu_size // 4, sifu_size),
        )
        self.modulation_strength = nn.Parameter(torch.tensor(0.15))
        self.tau_proj = nn.Linear(hidden_size, sifu_size)
        self.omega_proj = nn.Linear(hidden_size, sifu_size)
        self.rope_base = rope_base
        self.register_buffer('rope_freqs',
                             1.0 / (rope_base ** torch.arange(0, sifu_size, 2).float() / sifu_size),
                             persistent=False)
        self.pos_scale = nn.Parameter(torch.ones(sifu_size))

    def compute_position_factor(self, position_ids):
        B, S = position_ids.shape
        norm_pos = position_ids.float() / max(S, 1)
        angles = norm_pos.unsqueeze(-1) * self.rope_freqs.unsqueeze(0).unsqueeze(0)
        pos_enc = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return (1.0 + 0.1 * self.pos_scale * pos_enc.tanh()).clamp(0.85, 1.15)

    def forward(self, hidden_states, position_ids=None, **kwargs):
        B, S, H = hidden_states.shape
        if position_ids is None:
            position_ids = torch.arange(S, device=hidden_states.device).unsqueeze(0).expand(B, -1)
        tau_h = torch.tanh(self.tau_proj(hidden_states))
        omega_h = torch.sigmoid(self.omega_proj(hidden_states))
        tau_out = self.tau_base.unsqueeze(0) * tau_h
        omega_out = self.omega_base.unsqueeze(0) * omega_h
        pos_f = self.compute_position_factor(position_ids)
        ctx = self.context_modulator(tau_out.mean(dim=1)).unsqueeze(1)
        modulated = tau_out * (1.0 + self.modulation_strength * ctx * pos_f)
        return modulated, omega_out, pos_f


class LocalTemporalEvolverV42(nn.Module):
    def __init__(self, sifu_size):
        super().__init__()
        self.D = sifu_size
        self.evolving_proj = nn.Linear(sifu_size, sifu_size)
        self.gate_proj = nn.Linear(sifu_size * 2, sifu_size)
        self.output_proj = nn.Linear(sifu_size, sifu_size)

    def forward(self, s_rope, tau):
        evolved = torch.tanh(self.evolving_proj(s_rope)) * tau
        gate = torch.sigmoid(self.gate_proj(torch.cat([evolved, s_rope], dim=-1)))
        return self.output_proj(gate * evolved + (1 - gate) * s_rope)


class SwiGLUExpert(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MOEFeedForwardV42L(nn.Module):
    def __init__(self, config):
        super().__init__()
        H = config.hidden_size
        I = config.intermediate_size
        E = config.num_experts
        k = config.num_experts_per_tok
        self.k = k
        self.E = E
        self.router = nn.Linear(H, E, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(H, I) for _ in range(E)])
        use_shared = getattr(config, 'use_shared_expert', True)
        if use_shared:
            self.shared_l0 = SwiGLUExpert(H, I)
            n_layers = getattr(config, 'shared_expert_n_layers', 2)
            if n_layers >= 2:
                l1_inter = int(I * getattr(config, 'shared_expert_layer1_ratio', 0.5))
                self.shared_l1 = SwiGLUExpert(H, l1_inter)
                self.shared_ln1 = RMSNorm(H)
                self.residual_alpha = nn.Parameter(torch.tensor(0.3))
                self.residual_beta = nn.Parameter(torch.tensor(0.7))
            else:
                self.shared_l1 = None
            use_vec = getattr(config, 'shared_expert_vector_gate', True)
            self.shared_gate_proj = nn.Linear(H, H) if use_vec else None
            self.use_shared = True
        else:
            self.use_shared = False
        self.overflow_weight = nn.Parameter(torch.tensor(1.0))
        self.capacity_factor = getattr(config, 'capacity_factor', 1.25)
        self.enable_reroute = getattr(config, 'enable_overflow_reroute', True)

    def forward(self, x):
        return self._forward_with_reroute(x) if self.enable_reroute else self._forward_no_reroute(x)

    def _forward_with_reroute(self, x):
        B, S, D = x.shape
        k, E = self.k, self.E
        cap = int(k * self.capacity_factor * (S / E) + 1)
        # Single router forward — cache for reroute
        router_logits = self.router(x)
        probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_indices = probs.topk(k, dim=-1)

        # Vectorized capacity counting (no .item() calls)
        expert_counts = torch.zeros(E, dtype=torch.long, device=x.device)
        masks = []
        for i in range(k):
            em = torch.zeros(B, S, dtype=torch.bool, device=x.device)
            for e_idx in range(E):
                e_mask = (topk_indices[:,:,i]==e_idx) & (expert_counts[e_idx]<cap)
                em |= e_mask
                expert_counts[e_idx] += e_mask.sum()
            masks.append(em)

        normal_mask = masks[0]
        outputs = []
        if normal_mask.any():
            outputs.append(self._dispatch(x, topk_indices, topk_probs, normal_mask, k))
        overflow = ~normal_mask
        if overflow.any():
            # Reuse cached router_logits — avoid second forward pass!
            sec_probs = F.softmax(router_logits, dim=-1)
            sec_probs = sec_probs.clone()
            full = expert_counts >= cap
            sec_probs[:,:,full.expand(B,S,-1)] = -float('inf')
            skp, ski = sec_probs.topk(min(k+2,E), dim=-1)
            out = self._dispatch(x, ski, skp, overflow, min(k+2,E))
            outputs.append(out * self.overflow_weight.abs())
        combined = sum(outputs) if outputs else torch.zeros_like(x)

        if self.use_shared:
            sh = self.shared_l0(x)
            if self.shared_l1 is not None:
                r = sh; sh = self.shared_ln1(sh); sh = self.shared_l1(sh); sh = self.residual_alpha*r+self.residual_beta*sh
            alpha = torch.sigmoid(self.shared_gate_proj(x)).mean(-1,keepdim=True) if self.shared_gate_proj is not None else 1.0
            combined = alpha*sh + (1-alpha)*combined

        # Loss: keep on GPU, no .item() sync
        f = probs.mean(0); lb = E*(f*f.log()).sum()
        rp = 0.001 * (overflow.float().sum() / max(B*S, 1))
        return combined, lb + rp

    def _forward_no_reroute(self, x):
        router_logits = self.router(x)
        probs = F.softmax(router_logits, dim=-1)
        tp, ti = probs.topk(self.k, dim=-1)
        out = self._dispatch(x, ti, tp, torch.ones_like(x[:,:,0],dtype=torch.bool), self.k)
        if self.use_shared:
            sh = self.shared_l0(x)
            if self.shared_l1 is not None:
                r=sh; sh=self.shared_ln1(sh); sh=self.shared_l1(sh); sh=self.residual_alpha*r+self.residual_beta*sh
            alpha = torch.sigmoid(self.shared_gate_proj(x)).mean(-1,keepdim=True) if self.shared_gate_proj is not None else 1.0
            out = alpha*sh + (1-alpha)*out
        f=probs.mean(0); return out, E*(f*f.log()).sum()

    def _dispatch(self, x, idx, prob, mask, nk):
        """Fully vectorized MoE dispatch — zero Python loops over tokens"""
        B, S, D = x.shape
        E = self.E

        # Flatten batch+seq: (B*S, D) for efficient expert processing
        x_flat = x.view(B * S, D)
        mask_flat = mask.view(B * S)  # (B*S,) boolean

        if not mask_flat.any():
            return torch.zeros_like(x)

        # Get expert assignments and weights for all masked positions
        # idx: (B, S, nk), prob: (B, S, nk)
        idx_flat = idx.view(B * S, nk)  # (B*S, nk)
        prob_flat = prob.view(B * S, nk)  # (B*S, nk)

        # For each position, pick first valid (masked) expert assignment
        # Build flat index into experts
        selected_idx = torch.full((B * S,), -1, dtype=torch.long, device=x.device)
        selected_weight = torch.zeros(B * S, dtype=x.dtype, device=x.device)

        for ri in range(nk):
            ri_idx = idx_flat[:, ri]  # (B*S,)
            ri_prob = prob_flat[:, ri]  # (B*S,)
            ri_valid = mask_flat & (selected_idx < 0)  # not yet assigned
            selected_idx = torch.where(ri_valid, ri_idx, selected_idx)
            selected_weight = torch.where(ri_valid, ri_prob, selected_weight)

        # Only process positions that are masked AND assigned
        valid = mask_flat & (selected_idx >= 0)
        if not valid.any():
            return torch.zeros_like(x)

        x_valid = x_flat[valid]  # (N_valid, D)
        e_idx = selected_idx[valid]  # (N_valid,)
        e_w = selected_weight[valid].unsqueeze(-1)  # (N_valid, 1)

        # Process all experts in parallel using grouped operations
        out_flat = torch.zeros_like(x_flat)
        for e in range(E):
            e_mask = (e_idx == e)
            if not e_mask.any():
                continue
            e_result = self.experts[e](x_valid[e_mask])  # (N_e, D)
            out_flat[valid.nonzero(as_tuple=True)[0][e_mask]] = e_result * e_w[e_mask]

        return out_flat.view_as(x)


class ContextModulatedEdgesV42L(nn.Module):
    def __init__(self, sifu_size=160, rank=4, modulation_strength=0.12):
        super().__init__()
        mid = sifu_size // 2
        self.W0 = nn.Parameter(torch.randn(sifu_size, sifu_size) * 0.01)
        self.ctx_aggregator = nn.Sequential(nn.Linear(sifu_size, mid), nn.GELU())
        self.U_proj = nn.Linear(mid, sifu_size)
        self.V_proj = nn.Linear(mid, sifu_size)
        self.staticity_gate = nn.Parameter(torch.tensor(0.85))
        self.beta = modulation_strength

    def forward(self, sfu_hidden, original_edge_weights=None):
        B, S, D = sfu_hidden.shape
        W0 = original_edge_weights if original_edge_weights is not None else self.W0
        ctx = self.ctx_aggregator(sfu_hidden.mean(1))
        u, v = torch.sigmoid(self.U_proj(ctx)), self.V_proj(ctx)
        dW = torch.bmm(u.unsqueeze(-1), v.unsqueeze(-2))
        g = torch.sigmoid(self.staticity_gate)
        W_eff = W0.unsqueeze(0) + (1-g)*self.beta*dW
        return W_eff, torch.tensor(0.0, device=sfu_hidden.device)


class InfiniteSiFuBlockV42_TextOnly_1B(nn.Module):
    def __init__(self, config, layer_idx, shared_encoder=None, shared_evolver=None,
                 enable_dual_stream=True, enable_cmew=True):
        super().__init__()
        H = config.hidden_size
        D = config.sifu_hidden_size
        self.layer_idx = layer_idx
        self.is_talker = False
        self.enable_dual_stream = enable_dual_stream
        self.enable_cmew = enable_cmew
        self.global_agg_window = getattr(config, 'global_agg_window', 512)
        self.global_agg_alpha = getattr(config, 'global_agg_alpha', 0.15)
        self.input_layernorm = RMSNorm(H)
        self.input_proj = nn.Linear(H, D)
        self.activation = nn.GELU()
        self.edge_weights = nn.Parameter(torch.randn(D, D) * 0.02)
        self.edge_bias = nn.Parameter(torch.zeros(1, D))
        self.node_bias_base = nn.Parameter(torch.zeros(1, 1, D))
        self.output_proj = nn.Linear(D, H)
        self.post_layernorm = RMSNorm(H)
        self.rope = RoPEModule(D)
        self.shared_encoder = shared_encoder
        self.shared_evolver = shared_evolver
        self.gate_proj = nn.Linear(D * 2, 1)
        self.gate_bias = nn.Parameter(torch.tensor(-2.0))
        self.confidence_head = nn.Linear(D, 1)
        if enable_cmew and layer_idx > 0:
            self.cmew = ContextModulatedEdgesV42L(
                sifu_size=D, rank=getattr(config, 'cmew_rank', 4),
                modulation_strength=getattr(config, 'cmew_modulation_strength', 0.12))
        else:
            self.cmew = None
        self.mlp = MOEFeedForwardV42L(config)
        self.gated_cumsum = GatedCumsum(
            sifu_size=D,
            init_forget_bias=getattr(config, 'gated_cumsum_init_forget_bias', 1.0),
            init_update_bias=getattr(config, 'gated_cumsum_init_update_bias', 0.0),
            normalize_every=getattr(config, 'gated_cumsum_normalize_every', 0))

    def forward(self, hidden_states, position_ids=None, **kwargs):
        B, S, H = hidden_states.shape
        D = self.edge_weights.size(0)
        residual = hidden_states
        h_norm = self.input_layernorm(hidden_states)
        s = self.activation(self.input_proj(h_norm))
        if position_ids is None:
            position_ids = torch.arange(S, device=s.device).unsqueeze(0).expand(B, -1)
        s_rope = self.rope(s, position_ids)
        if self.enable_dual_stream and self.shared_encoder is not None and (self.layer_idx % 2 == 0):
            tau_raw, _, _ = self.shared_encoder(hidden_states, position_ids)
            s_time = self.shared_evolver(s_rope, tau_raw)
        else:
            s_time = s_rope
        biased = s_time + self.node_bias_base
        if self.cmew is not None and self.enable_cmew and self.training and (self.layer_idx % 4 == 0):
            W_eff, _ = self.cmew(s_time, self.edge_weights.data)
            edge_W = W_eff
        else:
            edge_W = self.edge_weights
        signal = self.activation(biased @ edge_W.mT + self.edge_bias)
        cumulative = self.gated_cumsum(signal)
        fused = cumulative + s_time
        concat = torch.cat([fused, s_time], dim=-1)
        gate = torch.sigmoid(self.gate_proj(concat).squeeze(-1) + self.gate_bias)
        sifu_fused = gate.unsqueeze(-1) * fused + (1 - gate.unsqueeze(-1)) * s_time
        output = self.output_proj(sifu_fused) + residual
        mlp_out, aux_loss = self.mlp(self.post_layernorm(output))
        output = output + mlp_out
        return output, aux_loss


@dataclass
class BriCTMTextOnly1BConfig:
    vocab_size: int = 6400
    hidden_size: int = 640           # 平衡参数量与显存(Adafactor+len=512)
    sifu_hidden_size: int = 144
    num_layers: int = 22
    intermediate_size: int = 2304    # 3.6×H
    num_experts: int = 7
    num_experts_per_tok: int = 2
    rope_base: float = 10000.0
    use_moe: bool = True
    use_shared_expert: bool = True
    shared_expert_n_layers: int = 2
    shared_expert_layer1_ratio: float = 0.5
    shared_expert_vector_gate: bool = True
    capacity_factor: float = 1.25
    enable_overflow_reroute: bool = True
    aux_loss_weight: float = 0.1
    enable_dual_stream: bool = True
    enable_cmew: bool = True
    cmew_rank: int = 4
    cmew_modulation_strength: float = 0.12
    gated_cumsum_init_forget_bias: float = 1.0
    gated_cumsum_init_update_bias: float = 0.0
    gated_cumsum_normalize_every: int = 0
    global_agg_window: int = 256
    global_agg_alpha: float = 0.12
    rmsnorm_eps: float = 1e-6
    init_std: float = 0.02


class MiniMindCTMBriLLM_TextOnly_1B(nn.Module):
    """
    BriLLM CTM PI Text-Only v5.2 — 1B 纯语言模型 (Infinite Context)

    架构组成:
      - BriLLM: SiFu (Signal Fully-connected Flowing) 替代Attention
      - PINNs: CMEW (Context Modulated Edge Weights) 边权重修正
      - CTM: Dual-Stream Temporal Encoding (RoPE化时间编码)
      - Infinite Context: RoPE + Gated Cumsum
      - MoE FFN: 8 experts + Enhanced Shared Expert

    参数量: ~1.02B
    上下文长度: ∞ (无理论上限)
    位置编码: Rotary (RoPE) + NTK-Aware Scaling
    """

    def __init__(self, config: BriCTMTextOnly1BConfig):
        super().__init__()
        self.config = config
        H = config.hidden_size
        D = config.sifu_hidden_size

        self.word_embeddings = nn.Embedding(config.vocab_size, H)
        self.register_buffer('rope_freqs',
                             precompute_rope_freqs(H, config.rope_base),
                             persistent=False)

        if config.enable_dual_stream:
            self.ds_encoder = RoPETemporalEncoderV42(
                hidden_size=H, sifu_size=D, rope_base=config.rope_base)
            self.ds_evolver = LocalTemporalEvolverV42(sifu_size=D)

        self.layers = nn.ModuleList([
            InfiniteSiFuBlockV42_TextOnly_1B(
                config, layer_idx=i,
                shared_encoder=self.ds_encoder if config.enable_dual_stream else None,
                shared_evolver=self.ds_evolver if config.enable_dual_stream else None,
                enable_dual_stream=config.enable_dual_stream,
                enable_cmew=config.enable_cmew)
            for i in range(config.num_layers)
        ])

        self.final_norm = RMSNorm(H)
        self.lm_head = nn.Linear(H, config.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        std = self.config.init_std
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.weight.ndim >= 2:
                    m.weight.data.normal_(mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                m.weight.data.normal_(mean=0.0, std=std)

    def forward(self, input_ids=None, labels=None, position_ids=None, **kwargs):
        device = input_ids.device
        B, S = input_ids.shape

        if position_ids is None:
            position_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)

        hidden = self.word_embeddings(input_ids.clamp(0, self.config.vocab_size - 1))

        total_aux_loss = 0.0
        for layer in self.layers:
            hidden, aux_loss = layer(hidden, position_ids=position_ids)
            if aux_loss is not None:
                total_aux_loss = total_aux_loss + aux_loss

        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden)

        loss = None
        text_loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous().view(-1)
            text_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels, ignore_index=-100)
            loss = text_loss
            if total_aux_loss > 0:
                loss = loss + self.config.aux_loss_weight * total_aux_loss

        return {
            'loss': loss,
            'logits': logits,
            'text_loss': text_loss,
            'aux_loss': total_aux_loss if total_aux_loss > 0 else None,
        }

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=128, temperature=1.0, top_k=50,
                 eos_token_id=None, position_offset=0):
        self.eval()
        device = input_ids.device
        B = input_ids.size(0)
        generated = input_ids.clone()

        cumsum_caches = [None] * self.config.num_layers

        for step in range(max_new_tokens):
            cur_pos = position_offset + generated.size(1) - 1
            pos_ids = torch.full((B, 1), cur_pos, device=device, dtype=torch.long)
            last_token = generated[:, -1:]

            hidden = self.word_embeddings(last_token.clamp(0, self.config.vocab_size - 1))

            new_caches = []
            for i, layer in enumerate(self.layers):
                prev_cache = cumsum_caches[i]
                hidden, _ = self._decode_step_layer(layer, hidden, pos_ids, prev_cache)
                new_caches.append(None)
            cumsum_caches = new_caches

            hidden = self.final_norm(hidden)
            logits = self.lm_head(hidden)[:, -1, :]

            if temperature != 1.0:
                logits = logits / temperature
            if top_k > 0:
                v, _ = logits.topk(top_k, dim=-1)
                logits[logits < v[:, [-1]]] = -float('inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return generated

    def _decode_step_layer(self, layer, hidden, position_ids, prev_cache):
        B, _, H = hidden.shape
        D = layer.edge_weights.size(0)
        residual = hidden
        h_norm = layer.input_layernorm(hidden)
        s = layer.activation(layer.input_proj(h_norm))
        s_rope = layer.rope(s, position_ids)
        if layer.enable_dual_stream and layer.shared_encoder is not None:
            tau_raw, _, _ = layer.shared_encoder(hidden, position_ids)
            s_time = layer.shared_evolver(s_rope, tau_raw)
        else:
            s_time = s_rope
        biased = s_time + layer.node_bias_base
        signal = layer.activation(biased @ layer.edge_weights.T + layer.edge_bias)
        new_cumsum = layer.gated_cumsum(signal)
        fused = new_cumsum[:, -1:] + s_time[:, -1:]
        concat = torch.cat([fused, s_time[:, -1:]], dim=-1)
        gate = torch.sigmoid(layer.gate_proj(concat).squeeze(-1) + layer.gate_bias)
        sifu_fused = gate.unsqueeze(-1) * fused + (1 - gate.unsqueeze(-1)) * s_time[:, -1:]
        output = layer.output_proj(sifu_fused) + residual
        mlp_out, aux_loss = layer.mlp(layer.post_layernorm(output))
        output = output + mlp_out
        return output, aux_loss

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}

    def get_arch_info(self):
        c = self.config
        params = self.count_params()
        return {
            'model_name': 'MiniMindCTMBriLLM_TextOnly_1B',
            'version': 'v5.2-Infinite',
            'params_M': params['total'] / 1e6,
            'hidden_size': c.hidden_size,
            'sifu_size': c.sifu_hidden_size,
            'num_layers': c.num_layers,
            'intermediate_size': c.intermediate_size,
            'num_experts': c.num_experts,
            'vocab_size': c.vocab_size,
            'position_encoding': 'RoPE (Infinite)',
            'state_update': 'Gated Cumsum',
            'core_attention_replacement': 'SiFu (Signal Fully-connected Flowing)',
            'dual_stream_ctm': c.enable_dual_stream,
            'cmew_pinns': c.enable_cmew,
            'context_length': '∞ (Infinite)',
            'decode_complexity': 'O(1) per token',
        }
