"""
Bri CTM PI A2A MOE-L v4.2-Infinite — 无限上下文模型实现

核心创新:
- RoPE位置编码 (∞位置, 零参数)
- Gated Cumsum (可学习状态更新, O(1) decode)
- ~3.05B参数量 (12 Thinker + 8 Talker, 16 Experts)

用法:
    from model.model_v42_infinite import BriCTMPIA2AMoEConfigV42_Infinite, MiniMindDSBriLLMOmniV42_Infinite
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any, List


# ===== RoPE 工具函数 =====

def precompute_rope_freqs(dim: int, base: float = 10000.0,
                           target_seq_len: Optional[int] = None,
                           scaling_type: str = 'ntk') -> torch.Tensor:
    """预计算RoPE频率"""
    assert dim % 2 == 0, f"RoPE dim must be even, got {dim}"
    
    if target_seq_len is not None and target_seq_len > 8192 and scaling_type == 'ntk':
        alpha = (target_seq_len / 8192) ** (dim / (dim - 2))
        effective_base = base * alpha
    else:
        effective_base = base
    
    freqs = 1.0 / (effective_base ** torch.arange(0, dim, 2).float() / dim)
    return freqs


def apply_rope(x: torch.Tensor, positions: torch.Tensor,
               freqs: torch.Tensor) -> torch.Tensor:
    """标准RoPE旋转"""
    D = x.size(-1)
    device = x.device
    dtype = x.dtype
    
    angles = positions.unsqueeze(-1).float().to(device) * freqs.to(device).to(dtype)
    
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


# ===== RMSNorm =====

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


# ===== Gated Cumsum (核心创新!) =====

class GatedCumsum(nn.Module):
    """门控累积和 - 可学习的状态更新机制
    
    公式:
      u_i = σ(W_u · e_i + b_u)   (update gate)
      f_i = σ(W_f · e_i + b_f)   (forget gate)
      c_i = f_i ⊙ c_{i-1} + u_i ⊙ e_i
    """
    
    def __init__(self, sifu_size: int,
                 init_forget_bias: float = 1.0,
                 init_update_bias: float = 0.0,
                 normalize_every: int = 0):
        super().__init__()
        self.D = sifu_size
        self.normalize_every = normalize_every
        
        self.update_gate = nn.Linear(sifu_size, sifu_size)
        self.update_gate.bias.data.fill_(init_update_bias)
        
        self.forget_gate = nn.Linear(sifu_size, sifu_size)
        self.forget_gate.bias.data.fill_(init_forget_bias)
    
    def forward_train(self, signals):
        """训练模式: 并行计算gated cumsum"""
        B, S, D = signals.shape
        
        u = torch.sigmoid(self.update_gate(signals))
        f = torch.sigmoid(self.forget_gate(signals))
        
        weighted_signal = u * signals
        
        cumulative = torch.zeros_like(signals)
        c_prev = torch.zeros(B, D, device=signals.device, dtype=signals.dtype)
        
        for i in range(S):
            if i == 0:
                c_prev = weighted_signal[:, 0]
            else:
                c_prev = f[:, i] * c_prev + weighted_signal[:, i]
            cumulative[:, i] = c_prev
            
            if self.normalize_every > 0 and (i + 1) % self.normalize_every == 0:
                norm = c_prev.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                c_prev = c_prev / norm
        
        return cumulative, {'update_gate': u, 'forget_gate': f}
    
    def decode_step(self, new_signal, prev_cumsum=None):
        """推理模式: O(1)单步更新"""
        u = torch.sigmoid(self.update_gate(new_signal))
        f = torch.sigmoid(self.forget_gate(new_signal))
        
        if prev_cumsum is None:
            new_cumsum = u * new_signal
        else:
            new_cumsum = f * prev_cumsum + u * new_signal
        
        return new_cumsum, {'update_gate': u, 'forget_gate': f}


# ===== Dual-Stream Temporal Encoder (RoPE化) =====

class RoPETemporalEncoderV42(nn.Module):
    def __init__(self, hidden_size=896, sifu_size=128, n_token_types=8, rope_base=10000):
        super().__init__()
        self.sifu_size = sifu_size
        
        self.tau_base = nn.Parameter(torch.ones(sifu_size) * 0.5)
        self.omega_base = nn.Parameter(torch.ones(sifu_size) * 1.5)
        self.type_tau_offset = nn.Embedding(n_token_types, sifu_size)
        
        self.context_modulator = nn.Sequential(
            nn.Linear(sifu_size, sifu_size // 4), nn.Tanh(),
            nn.Linear(sifu_size // 4, sifu_size),
        )
        self.modulation_strength = nn.Parameter(torch.tensor(0.15))
        
        self.tau_proj = nn.Linear(hidden_size, sifu_size)
        self.omega_proj = nn.Linear(hidden_size, sifu_size)
        self.ctx_proj = nn.Linear(hidden_size, sifu_size)  # 上下文投影层
        
        self.rope_base = rope_base
        self.register_buffer('rope_freqs',
            precompute_rope_freqs(sifu_size, rope_base), persistent=False)
        self.pos_scale = nn.Parameter(torch.ones(sifu_size))
    
    def compute_position_factor(self, position_ids):
        B, S = position_ids.shape
        norm_pos = position_ids.float() / max(S, 1)
        angles = norm_pos.unsqueeze(-1) * self.rope_freqs.unsqueeze(0).unsqueeze(0)
        pos_enc = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return (1.0 + 0.1 * self.pos_scale * pos_enc.tanh()).clamp(0.85, 1.15)
    
    def forward(self, hidden_states, position_ids=None, token_type_ids=None):
        B, S, H = hidden_states.shape
        
        tau_raw = torch.tanh(self.tau_proj(hidden_states)) * self.tau_base
        omega_raw = torch.sigmoid(self.omega_proj(hidden_states)) * self.omega_base
        
        if token_type_ids is not None:
            type_off = self.type_tau_offset(token_type_ids.clamp(max=self.type_tau_offset.num_embeddings-1))
            tau_raw = tau_raw + type_off
        
        if position_ids is not None:
            pos_factor = self.compute_position_factor(position_ids)
            tau_raw = tau_raw * pos_factor
        
        ctx = self.context_modulator(self.ctx_proj(hidden_states.mean(1)))
        mod = torch.sigmoid(self.modulation_strength) * ctx.unsqueeze(1)
        tau_final = tau_raw + mod
        omega_final = omega_raw * (1 + mod.abs())
        
        return tau_final, omega_final, {'tau_mean': tau_final.mean().item()}


class LocalTemporalEvolverV42(nn.Module):
    def __init__(self, sifu_size=128):
        super().__init__()
        self.D = sifu_size
        self.W = nn.Parameter(torch.eye(sifu_size) * 0.5)
        self.b = nn.Parameter(torch.zeros(sifu_size))
        self.dt_proj = nn.Linear(sifu_size, sifu_size)
    
    def forward(self, s_hidden, tau):
        dt = F.softplus(self.dt_proj(tau))
        evolved = s_hidden + dt * (F.linear(s_hidden, self.W, self.b))
        return evolved


# ===== MoE FFN v4.2-L =====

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
        H = getattr(config, 'hidden_size', 896)
        I = getattr(config, 'intermediate_size', 3584)
        E = getattr(config, 'num_experts', 16)
        k = getattr(config, 'num_experts_per_tok', 2)
        self.k = k
        self.E = E
        
        self.router = nn.Linear(H, E, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(H, I) for _ in range(E)])
        
        use_shared = getattr(config, 'use_shared_expert', True)
        if use_shared:
            self.shared_l0 = SwiGLUExpert(H, I)
            n_layers = getattr(config, 'shared_expert_n_layers', 2)
            if n_layers >= 2:
                l1_inter = int(I * 0.5)
                self.shared_l1 = SwiGLUExpert(H, l1_inter)
                self.shared_ln1 = RMSNorm(H)
                self.residual_alpha = nn.Parameter(torch.tensor(0.3))
                self.residual_beta = nn.Parameter(torch.tensor(0.7))
            else:
                self.shared_l1 = None
            self.shared_gate_proj = nn.Linear(H, H)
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
        
        probs = F.softmax(self.router(x), dim=-1)
        topk_probs, topk_indices = probs.topk(k, dim=-1)
        
        expert_counts = torch.zeros(E, dtype=torch.long, device=x.device)
        masks = []
        for i in range(k):
            em = torch.zeros(B, S, dtype=torch.bool, device=x.device)
            for e in range(E):
                e_mask = (topk_indices[:,:,i]==e) & (expert_counts[e]<cap)
                em |= e_mask
                expert_counts[e] += e_mask.sum().item()
            masks.append(em)
        
        normal_mask = masks[0]
        outputs = []
        rerouted = 0
        
        if normal_mask.any():
            outputs.append(self._dispatch(x, topk_indices, topk_probs, normal_mask, k))
        
        overflow = ~normal_mask
        if overflow.any():
            sec_probs = F.softmax(self.router(x), dim=-1)
            sec_probs = sec_probs.clone()
            full = expert_counts >= cap
            sec_probs[:,:,full.expand(B,S,-1)] = -float('inf')
            skp, ski = sec_probs.topk(min(k+2,E), dim=-1)
            out = self._dispatch(x, ski, skp, overflow, min(k+2,E))
            outputs.append(out * self.overflow_weight.abs())
            rerouted += overflow.sum().item()
        
        combined = sum(outputs) if outputs else torch.zeros_like(x)
        if self.use_shared:
            sh = self.shared_l0(x)
            if self.shared_l1 is not None:
                r = sh; sh = self.shared_ln1(sh); sh = self.shared_l1(sh); sh = self.residual_alpha*r+self.residual_beta*sh
            α = torch.sigmoid(self.shared_gate_proj(x)).mean(-1,keepdim=True)
            combined = α*sh + (1-α)*combined
        
        f = probs.mean(0); lb = E*(f*f.log()).sum(); rp = 0.001*(rerouted/max(B*S,1))
        return combined, lb + rp
    
    def _forward_no_reroute(self, x):
        probs = F.softmax(self.router(x), dim=-1)
        tp, ti = probs.topk(self.k, dim=-1)
        out = self._dispatch(x, ti, tp, torch.ones_like(x[:,:,0],dtype=torch.bool), self.k)
        if self.use_shared:
            sh = self.shared_l0(x)
            if hasattr(self, 'shared_l1') and self.shared_l1 is not None:
                r=sh; sh=self.shared_ln1(sh); sh=self.shared_l1(sh); sh=self.residual_alpha*r+self.residual_beta*sh
            α=torch.sigmoid(self.shared_gate_proj(x)).mean(-1,keepdim=True)
            out=α*sh+(1-α)*out
        f=probs.mean(0); return out, E*(f*f.log()).sum()
    
    def _dispatch(self, x, idx, prob, mask, nk):
        B,S,D=x.shape; out=torch.zeros_like(x)
        for ri in range(nk):
            for e in range(self.E):
                m=(idx[:,:,ri]==e)&mask
                if m.any(): out[m]+=self.experts[e](x[m])*prob[m,ri].unsqueeze(-1)
        return out


# ===== CMEW =====

class ContextModulatedEdgesV42L(nn.Module):
    def __init__(self, sifu_size=128, rank=4, modulation_strength=0.12):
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
        return W_eff, dW.norm(dim=(1,2)).mean().item()


# ===== InfiniteSiFuBlockV42 =====

class InfiniteSiFuBlockV42(nn.Module):
    """Infinite SiFu Block v4.2 - RoPE + Gated Cumsum + O(1) Decode"""
    
    def __init__(self, config, layer_idx: int,
                 shared_encoder=None, shared_evolver=None,
                 enable_dual_stream=True, enable_cmew=True,
                 is_talker: bool = False):
        super().__init__()
        
        H = getattr(config, 'hidden_size', 896)
        D = getattr(config, 'sifu_hidden_size', 128)
        self.layer_idx = layer_idx
        self.is_talker = is_talker
        self.enable_dual_stream = enable_dual_stream
        self.enable_cmew = enable_cmew
        self.global_agg_window = getattr(config, 'global_agg_window', 512)
        self.global_agg_alpha = getattr(config, 'global_agg_alpha', 0.15)
        
        # SiFu Core
        self.input_layernorm = RMSNorm(H)
        self.input_proj = nn.Linear(H, D)
        self.activation = nn.GELU()
        self.edge_weights = nn.Parameter(torch.randn(D, D) * 0.02)
        self.edge_bias = nn.Parameter(torch.zeros(1, D))
        self.node_bias_base = nn.Parameter(torch.zeros(1, 1, D))
        self.output_proj = nn.Linear(D, H)
        self.post_layernorm = RMSNorm(H)
        
        # RoPE
        self.rope = RoPEModule(D)
        
        # Dual-Stream
        self.shared_encoder = shared_encoder
        self.shared_evolver = shared_evolver
        self.gate_proj = nn.Linear(D * 2, 1)
        self.gate_bias = nn.Parameter(torch.tensor(-2.0))
        self.confidence_head = nn.Linear(D, 1)
        
        # CMEW
        if enable_cmew and layer_idx > 0:
            self.cmew = ContextModulatedEdgesV42L(
                sifu_size=D, rank=getattr(config, 'cmew_rank', 4),
                modulation_strength=getattr(config, 'cmew_modulation_strength', 0.12))
        else:
            self.cmew = None
        
        # MoE FFN
        self.mlp = MOEFeedForwardV42L(config)
        
        # Gated Cumsum
        self.gated_cumsum = GatedCumsum(
            sifu_size=D,
            init_forget_bias=getattr(config, 'gated_cumsum_init_forget_bias', 1.0),
            init_update_bias=getattr(config, 'gated_cumsum_init_update_bias', 0.0),
            normalize_every=getattr(config, 'gated_cumsum_normalize_every', 0))
    
    def forward(self, hidden_states, position_ids=None,
                token_type_ids=None, tau=None, tau_scale=1.0, **kwargs):
        """训练模式: O(S) 前向传播"""
        B, S, H = hidden_states.shape
        D = self.edge_weights.size(0)
        residual = hidden_states
        
        h_norm = self.input_layernorm(hidden_states)
        s = self.activation(self.input_proj(h_norm))
        
        # RoPE旋转
        if position_ids is None:
            position_ids = torch.arange(S, device=s.device).unsqueeze(0).expand(B, -1)
        s_rope = self.rope(s, position_ids)
        
        # Dual-Stream Time Encoding
        if self.enable_dual_stream and self.shared_encoder is not None:
            tau_raw, _, _ = self.shared_encoder(hidden_states, position_ids, token_type_ids)
            if tau_scale != 1.0:
                tau_raw = tau_raw * tau_scale
            if tau is None:
                tau = tau_raw
            s_time = self.shared_evolver(s_rope, tau)
        elif tau is not None:
            s_time = self.shared_evolver(s_rope, tau * tau_scale)
        else:
            s_time = s_rope
        
        # Signal propagation
        biased = s_time + self.node_bias_base
        
        if self.cmew is not None and self.enable_cmew and self.training:
            W_eff, _ = self.cmew(s_time, self.edge_weights.data)
            edge_W = W_eff
        else:
            edge_W = self.edge_weights
        
        # signal propagation: batched matmul for 3D tensors
        if edge_W.dim() == 2:
            signal = self.activation(torch.matmul(biased, edge_W.T.unsqueeze(0).expand(B,-1,-1)) + self.edge_bias)
        else:
            signal = self.activation(torch.bmm(biased, edge_W.transpose(-1,-2)) + self.edge_bias)
        
        # Gated Cumsum
        cumulative, gate_info = self.gated_cumsum.forward_train(signal)
        
        # Global aggregation
        if S > 1 and self.global_agg_window > 0 and self.global_agg_window < S:
            window = min(self.global_agg_window, S)
            hamming = torch.hamming_window(window, device=s.device)
            s_padded = F.pad(s_time, ((window-1)//2, window-(window+1)//2, 0, 0), mode='reflect')
            windows = s_padded.unfold(1, window, 1)
            weights = hamming.unsqueeze(0).unsqueeze(-1)
            global_ctx = (windows * weights).sum(dim=2) / weights.sum()
            fused = cumulative + self.global_agg_alpha * global_ctx + s_time
        else:
            fused = cumulative + s_time
        
        # Stream gating
        if self.enable_dual_stream and tau is not None:
            concat = torch.cat([fused, s_time], dim=-1)
            gate = torch.sigmoid(self.gate_proj(concat).squeeze(-1) + self.gate_bias)
            sifu_fused = gate.unsqueeze(-1) * fused + (1 - gate.unsqueeze(-1)) * s_time
        else:
            sifu_fused = fused
            gate = None
        
        output = self.output_proj(sifu_fused) + residual
        mlp_out, aux_loss = self.mlp(self.post_layernorm(output))
        output = output + mlp_out
        
        stats = {
            'gate_mean': gate.mean().item() if gate is not None else None,
            'conf_mean': torch.sigmoid(self.confidence_head(sifu_fused.detach())).mean().item(),
            'u_mean': gate_info['update_gate'].mean().item(),
            'f_mean': gate_info['forget_gate'].mean().item(),
            'layer': self.layer_idx,
        }
        
        return output, aux_loss, stats


# ===== Config =====

@dataclass
class BriCTMPIA2AMoEConfigV42_Infinite:
    """v4.2-Infinite 配置"""
    hidden_size: int = 896
    sifu_hidden_size: int = 128
    num_hidden_layers: int = 12
    num_talker_hidden_layers: int = 8
    intermediate_size: int = 3584
    vocab_size: int = 6400
    audio_vocab_size: int = 2112
    image_token_size: int = 64
    
    rope_base: float = 10000.0
    rope_scaling_type: str = 'ntk'
    
    use_moe: bool = True
    num_experts: int = 16
    num_experts_per_tok: int = 2
    use_shared_expert: bool = True
    shared_expert_ratio: float = 1.0
    shared_expert_n_layers: int = 2
    shared_expert_vector_gate: bool = True
    capacity_factor: float = 1.25
    enable_overflow_reroute: bool = True
    aux_loss_weight: float = 0.1
    
    enable_dual_stream: bool = True
    enable_cmew: bool = True
    cmew_rank: int = 4
    
    gated_cumsum_init_forget_bias: float = 1.0
    gated_cumsum_init_update_bias: float = 0.0
    gated_cumsum_normalize_every: int = 0
    
    spk_emb_size: int = 192
    talker_tau_scale: float = 0.65
    
    global_agg_window: int = 512
    global_agg_alpha: float = 0.15
    
    enable_pinn: bool = True


# ===== 完整模型 =====

class MiniMindDSBriLLMOmniV42_Infinite(nn.Module):
    """
    Bri CTM PI A2A MOE-L v4.2-Infinite — 无限上下文版本
    
    参数量: ~3.05B (MoE)
    上下文长度: **∞**
    位置编码: RoPE (零参数)
    状态更新: Gated Cumsum
    """
    
    def __init__(self, config, enable_dual_stream=True, enable_cmew=True):
        super().__init__()
        self.config = config
        H = config.hidden_size
        D = config.sifu_hidden_size
        
        # Embeddings (无绝对位置编码!)
        self.word_embeddings = nn.Embedding(config.vocab_size, H)
        self.audio_embeddings = nn.Embedding(config.audio_vocab_size, H)
        
        # RoPE频率缓存
        self.register_buffer('rope_freqs',
            precompute_rope_freqs(D, config.rope_base), persistent=False)
        
        # DS组件 (全局共享)
        if enable_dual_stream:
            self.ds_encoder = RoPETemporalEncoderV42(
                hidden_size=H, sifu_size=D,
                n_token_types=config.image_token_size,
                rope_base=config.rope_base)
            self.ds_evolver = LocalTemporalEvolverV42(sifu_size=D)
        
        # Thinker Tower (12层)
        self.thinker_layers = nn.ModuleList([
            InfiniteSiFuBlockV42(config, layer_idx=i,
                shared_encoder=self.ds_encoder,
                shared_evolver=self.ds_evolver,
                enable_dual_stream=enable_dual_stream,
                enable_cmew=enable_cmew,
                is_talker=False)
            for i in range(config.num_hidden_layers)])
        
        # Bridge Layer
        self.bridge_layer = nn.Linear(H, H)
        self.bridge_norm = RMSNorm(H)
        
        # Talker Tower (8层)
        self.codec_proj = nn.Linear(H, H)
        self.embed_proj = nn.Linear(H, H)
        self.spk_proj = nn.Linear(config.spk_emb_size, H)
        
        self.talker_layers = nn.ModuleList([
            InfiniteSiFuBlockV42(config, layer_idx=config.num_hidden_layers+i,
                shared_encoder=self.ds_encoder,
                shared_evolver=self.ds_evolver,
                enable_dual_stream=enable_dual_stream,
                enable_cmew=enable_cmew,
                is_talker=True)
            for i in range(config.num_talker_hidden_layers)])
        
        # Output Heads
        self.lm_head = nn.Linear(H, config.vocab_size, bias=False)
        self.audio_head = nn.Linear(H, config.audio_vocab_size, bias=False)
        self.text_scale = nn.Parameter(torch.tensor(1.0))
        self.audio_scale = nn.Parameter(torch.tensor(1.0))
    
    def forward(self, input_ids, labels=None, audio_labels=None,
                audio_inputs=None, audio_lens=None,
                spk_emb=None, position_ids=None, **kwargs):
        """
        Args:
            input_ids: (B, 9, S) — 9个通道(文本+8音频), S是序列长度!
            position_ids: (B, S) — 可以是任意非负整数!
        """
        device = input_ids.device
        
        # 正确解析维度: input_ids是 (B, num_channels, seq_len)
        if input_ids.dim() == 3 and input_ids.size(1) == 9:
            # 输入格式: (B, 9, S) → 需要转置为 (B, S, 9) 或直接取第0通道作为text
            B = input_ids.size(0)
            num_channels = input_ids.size(1)  # 应该是9
            S = input_ids.size(2)             # 序列长度
            
            # 转置为 (B, S, 9) 以便后续处理
            input_ids = input_ids.transpose(1, 2)  # (B, 9, S) -> (B, S, 9)
        else:
            B, S, _ = input_ids.shape
        
        if position_ids is None:
            position_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)
        
        text_ids = input_ids[..., 0]  # (B, S) 取第0通道(文本token IDs)
        hidden = self.word_embeddings(text_ids.clamp(0, self.config.vocab_size-1))  # (B, S, H)
        
        marker_id = self.config.vocab_size - 1
        is_audio_marker = (text_ids == marker_id)
        if audio_inputs is not None:
            audio_hidden = self.codec_proj(
                audio_inputs.sum(dim=2) / (audio_lens.unsqueeze(-1)+1))
            hidden = torch.where(is_audio_marker.unsqueeze(-1), audio_hidden, hidden)
        
        if spk_emb is not None:
            hidden = hidden + self.spk_proj(spk_emb).unsqueeze(1)
        
        # Thinker Tower
        thinker_out = hidden
        total_aux_loss = 0.0
        for i, layer in enumerate(self.thinker_layers):
            thinker_out, aux_loss, _ = layer(thinker_out, position_ids=position_ids,
                token_type_ids=input_ids[..., 0])
            if aux_loss is not None:
                total_aux_loss += aux_loss
        
        # Bridge
        talker_input = self.bridge_norm(self.bridge_layer(self.embed_proj(thinker_out)))
        
        # Talker
        talker_out = talker_input
        for layer in self.talker_layers:
            talker_out, aux_loss, _ = layer(talker_out, position_ids=position_ids,
                tau_scale=self.config.talker_tau_scale)
            if aux_loss is not None:
                total_aux_loss += aux_loss
        
        lm_logits = self.lm_head(talker_out)
        audio_logits = self.audio_head(talker_out)
        
        loss = None
        if labels is not None:
            # 确保labels和logits的序列长度一致
            seq_len_logits = lm_logits.size(1)  # (B, S, V) -> S
            seq_len_labels = labels.size(1)      # (B, S') -> S'
            
            # 取最小长度以避免不匹配
            min_seq_len = min(seq_len_logits, seq_len_labels)
            
            if seq_len_logits != seq_len_labels:
                print(f"[WARNING] Length mismatch: logits={seq_len_logits}, labels={seq_len_labels}, using {min_seq_len}")
            
            text_loss = F.cross_entropy(
                lm_logits[:, :min_seq_len-1, :].contiguous().view(-1, self.config.vocab_size),
                labels[:, 1:min_seq_len].contiguous().view(-1), ignore_index=-100)
            
            audio_loss = torch.tensor(0.0, device=device)
            if audio_labels is not None:
                al_shift = audio_logits[..., :-1, :].contiguous()  # (B, S-1, V)
                al_label = audio_labels[..., 1:, :].contiguous()   # (B, 8, S-1)
                
                # 确保长度一致
                seq_len_logits = al_shift.size(1)
                seq_len_labels = al_label.size(2) if al_label.dim() == 3 else al_label.size(1)
                
                if seq_len_logits != seq_len_labels:
                    min_len = min(seq_len_logits, seq_len_labels)
                    al_shift = al_shift[:, :min_len, :]
                    if al_label.dim() == 3:
                        al_label = al_label[:, :, :min_len]
                    else:
                        al_label = al_label[:, :min_len]
                
                if al_label.dim() == 3 and al_label.size(1) > 1:
                    # 多通道audio_labels (B, num_channels, S): 对每通道分别计算loss再平均
                    num_audio_channels = al_label.size(1)
                    channel_losses = []
                    for ch in range(num_audio_channels):
                        ch_label = al_label[:, ch, :].contiguous()  # (B, S-1)
                        if (ch_label != -100).sum() > 0:  # 只计算有效通道
                            ch_loss = F.cross_entropy(
                                al_shift.contiguous().view(-1, self.config.audio_vocab_size),
                                ch_label.contiguous().view(-1),
                                ignore_index=-100
                            )
                            channel_losses.append(ch_loss)
                    
                    if channel_losses:
                        audio_loss = torch.stack(channel_losses).mean()
                    else:
                        audio_loss = torch.tensor(0.0, device=device)
                else:
                    # 单通道或已展平
                    audio_loss = F.cross_entropy(
                        al_shift.view(-1, self.config.audio_vocab_size),
                        al_label.view(-1),
                        ignore_index=-100
                    )
            
            loss = self.text_scale.abs() * text_loss + self.audio_scale.abs() * audio_loss
            
            if total_aux_loss > 0:
                loss += self.config.aux_loss_weight * total_aux_loss
        
        return {
            'loss': loss,
            'text_loss': text_loss if labels is not None else None,
            'audio_loss': audio_loss if audio_labels is not None else None,
            'aux_loss': total_aux_loss if total_aux_loss > 0 else None,
            'text_logits': lm_logits,
        }
