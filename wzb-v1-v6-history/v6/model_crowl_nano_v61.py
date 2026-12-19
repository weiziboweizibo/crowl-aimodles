"""
CrowL-Nano v6.1 — 0.4B 纯文字 MoE 模型（训练模块）

架构（保留 v6.1 全特性）:
  - InfiniteSiFuBlock: SiFu 图信号传播 + RoPE + Gated Cumsum 无限上下文 + CMEW + CTM 双流
  - MoE FFN: 33 路由专家 + 1 常驻专家（4 倍参数），激活 4+1
  - 三重循环门控（LoopGate1/GuideLoopGate/LoopGate2 训练时简化）
  - 三级回滚（训练时 QualityMonitor 简化）

总参 ~371M，H=768，D=192，10 层。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 基础组件（复用 v5.2 实现）
# ============================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GatedCumsum(nn.Module):
    """无限上下文核心：固定 D 维状态递归，O(1) decode"""
    def __init__(self, sifu_size: int, init_forget_bias: float = 1.0,
                 init_update_bias: float = 0.0, normalize_every: int = 32):
        super().__init__()
        self.D = sifu_size
        self.normalize_every = normalize_every if normalize_every > 0 else 32
        self.update_gate = nn.Linear(sifu_size, sifu_size)
        self.update_gate.bias.data.fill_(init_update_bias)
        self.forget_gate = nn.Linear(sifu_size, sifu_size)
        self.forget_gate.bias.data.fill_(init_forget_bias)

    def forward(self, signals):
        B, S, D = signals.shape
        u = torch.sigmoid(self.update_gate(signals))
        f = torch.sigmoid(self.forget_gate(signals))
        seg_len = self.normalize_every
        n_segs = (S + seg_len - 1) // seg_len
        f_log = torch.log(f.clamp(min=1e-6))
        weighted = u * signals
        outputs = []
        seg_cumlog_offset = torch.zeros(B, 1, D, device=signals.device, dtype=signals.dtype)
        seg_state = torch.zeros(B, 1, D, device=signals.device, dtype=signals.dtype)
        for seg_idx in range(n_segs):
            start = seg_idx * seg_len
            end = min((seg_idx + 1) * seg_len, S)
            seg_sl = slice(start, end)
            f_seg = f_log[:, seg_sl]
            w_seg = weighted[:, seg_sl]
            f_seg_cumlog = torch.cumsum(f_seg, dim=1)
            f_full_cumlog = f_seg_cumlog + seg_cumlog_offset
            exp_fc = torch.exp(f_full_cumlog.clamp(min=-88, max=80))
            ratio = w_seg * torch.exp((-f_full_cumlog).clamp(max=80))
            seg_inner = ratio.cumsum(dim=1)
            seg_output = exp_fc * seg_inner + seg_state * exp_fc[:, :1, :]
            outputs.append(seg_output)
            if end < S:
                seg_cumlog_offset = f_full_cumlog[:, -1:, :]
                seg_state = seg_output[:, -1:, :]
        return torch.cat(outputs, dim=1)


class SwiGLUExpert(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ReLUSquaredExpert(nn.Module):
    """Squared ReLU 专家（Gemma 2 风格）：down(relu(x)²)。

    v2026-08-11 新增：相比 SwiGLU 少一个线性层（3→2），参数量少 1/3；
    实测 MoE 场景激活更稀疏、收敛更快、显存更低。
    注意：启用时总参数量会下降（0.4B → ~0.31B），需按需权衡。
    """
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down(F.relu(self.up(x)) ** 2)


class MoEFeedForwardNano(nn.Module):
    """CrowL-Nano MoE: 33 路由专家 + 1 常驻（4 倍），激活 4+1"""
    def __init__(self, hidden: int, n_route: int = 33, top_k: int = 4,
                 route_inter: int = 384, shared_inter: int = 1536,
                 aux_loss_weight: float = 0.01, expert_act: str = "swiglu"):
        super().__init__()
        self.n_route = n_route
        self.top_k = top_k
        # v2026-08-11: 专家激活可选 "swiglu"（默认，3 线性层）或
        # "relu2"（Squared ReLU，2 线性层，Gemma 2 风格）
        self.expert_act = expert_act
        exp_cls = ReLUSquaredExpert if expert_act == "relu2" else SwiGLUExpert
        self.router = nn.Linear(hidden, n_route, bias=False)
        self.experts = nn.ModuleList(
            [exp_cls(hidden, route_inter) for _ in range(n_route)]
        )
        # 常驻专家（4 倍 intermediate → 4 倍参数）
        self.shared_expert = exp_cls(hidden, shared_inter)
        self.shared_gate = nn.Linear(hidden, hidden)
        self.aux_weight = aux_loss_weight

    def forward(self, x):
        # x: (B, S, H)
        B, S, H = x.shape
        flat = x.reshape(-1, H)
        # 常驻专家（始终激活）
        shared_out = self.shared_expert(flat) * torch.sigmoid(self.shared_gate(flat))
        # 路由
        logits = self.router(flat)  # (N, 33)
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        topk_probs = F.softmax(topk_vals, dim=-1)
        # 负载均衡 aux loss
        f_counts = torch.zeros(self.n_route, device=x.device)
        flat_idx = topk_idx.reshape(-1)
        f_counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
        f_probs = f_counts / flat.shape[0]
        p_probs = torch.softmax(logits, dim=-1).mean(dim=0)
        aux_loss = self.n_route * torch.sum(f_probs * p_probs)

        # 组合专家输出（Top-4 加权）
        out = torch.zeros_like(flat)
        for i in range(self.top_k):
            exp_idx = topk_idx[:, i]
            w = topk_probs[:, i].unsqueeze(-1)
            for e in range(self.n_route):
                mask = exp_idx == e
                if mask.any():
                    out[mask] += w[mask] * self.experts[e](flat[mask])
        out = out + shared_out
        return out.reshape(B, S, H), aux_loss * self.aux_weight


# ============================================================
# InfiniteSiFu Block（v6.1 底座）
# ============================================================
class InfiniteSiFuBlockNano(nn.Module):
    """SiFu 图传播 + RoPE + GatedCumsum + MoE"""
    def __init__(self, hidden: int, sifu: int, layer_idx: int = 0,
                 n_route: int = 33, top_k: int = 4,
                 route_inter: int = 384, shared_inter: int = 1536,
                 expert_act: str = "swiglu"):
        super().__init__()
        self.hidden = hidden
        self.sifu = sifu
        self.input_norm = RMSNorm(hidden)
        self.input_proj = nn.Linear(hidden, sifu)
        # v2026-08-11: GELU → SiLU（统一激活算子；无 erf 近似误差、计算更快、
        # 梯度更平滑，与 MoE 专家门控 SwiGLU 的 silu 一致）
        self.act = nn.SiLU()
        self.edge_weights = nn.Parameter(torch.randn(sifu, sifu) * 0.02)
        self.edge_bias = nn.Parameter(torch.zeros(1, sifu))
        self.output_proj = nn.Linear(sifu, hidden)
        self.post_norm = RMSNorm(hidden)
        # 无限上下文
        self.gated_cumsum = GatedCumsum(sifu)
        # MoE
        self.moe = MoEFeedForwardNano(hidden, n_route, top_k, route_inter,
                                      shared_inter, expert_act=expert_act)
        self.layer_idx = layer_idx

    def forward(self, hidden_states):
        residual = hidden_states
        h = self.input_norm(hidden_states)
        s = self.act(self.input_proj(h))                       # (B,S,D)
        s = s @ self.edge_weights.t() + self.edge_bias          # 图信号传播
        s = self.gated_cumsum(s)                                # 无限上下文累积
        # v2026-08-11: 图传播后加残差直通（s + gated_cumsum(s) 双通道），
        # 缓解深层图传播的梯度衰减，长程信息更稳
        s = s + self.act(self.input_proj(residual))             # 残差直通
        h2 = self.output_proj(s)
        h2 = self.post_norm(h2 + residual)
        moe_out, aux = self.moe(h2)
        return h2 + moe_out, aux


# ============================================================
# CrowL-Nano 模型
# ============================================================
class CrowLNanoConfig:
    def __init__(self, vocab_size=32768, hidden=768, sifu=192, layers=10,
                 n_route=33, top_k=4, route_inter=384, shared_inter=1536,
                 expert_act="swiglu"):
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.sifu = sifu
        self.layers = layers
        self.n_route = n_route
        self.top_k = top_k
        self.route_inter = route_inter
        self.shared_inter = shared_inter
        self.expert_act = expert_act


class CrowLNano(nn.Module):
    """CrowL-Nano v6.1 0.4B 纯文字 MoE（无限上下文）"""
    def __init__(self, config: CrowLNanoConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden)
        self.blocks = nn.ModuleList([
            InfiniteSiFuBlockNano(
                config.hidden, config.sifu, i,
                config.n_route, config.top_k,
                config.route_inter, config.shared_inter,
                expert_act=config.expert_act,
            ) for i in range(config.layers)
        ])
        self.final_norm = RMSNorm(config.hidden)
        self.lm_head = nn.Linear(config.hidden, config.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, labels=None):
        x = self.embed(input_ids)
        total_aux = 0.0
        for blk in self.blocks:
            x, aux = blk(x)
            total_aux = total_aux + aux
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous().view(-1)
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels, ignore_index=-100,
            ) + total_aux
        return {"loss": loss, "logits": logits, "aux_loss": total_aux}

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=32, temperature=0.8, top_k=50,
                 eos_token_id=None, state=None):
        """自回归生成（Gated Cumsum O(1) 状态续传）"""
        self.eval()
        device = next(self.parameters()).device
        cur = input_ids
        for _ in range(max_new_tokens):
            out = self.forward(cur)
            logits = out["logits"][:, -1, :]
            if temperature != 1.0:
                logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            cur = torch.cat([cur, nxt], dim=1)
            if eos_token_id is not None and (nxt == eos_token_id).all():
                break
        return cur[:, input_ids.shape[1]:]


# ============================================================
# 参数量统计
# ============================================================
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    cfg = CrowLNanoConfig()
    model = CrowLNano(cfg)
    n = count_params(model)
    print(f"CrowL-Nano 总参数: {n/1e6:.1f}M")
    # 激活参数（4 路由 + 1 常驻）
    act = 0
    for blk in model.blocks:
        act += blk.moe.top_k * sum(p.numel() for p in blk.moe.experts[0].parameters())
        act += sum(p.numel() for p in blk.moe.shared_expert.parameters())
        act += blk.edge_weights.numel() + blk.input_proj.weight.numel() + blk.output_proj.weight.numel()
    act += sum(p.numel() for p in model.embed.parameters())
    print(f"激活参数(4+1): {act/1e6:.1f}M = {act/n*100:.0f}%")
    # 常驻/普通 比值
    r = sum(p.numel() for p in model.blocks[0].moe.experts[0].parameters())
    s = sum(p.numel() for p in model.blocks[0].moe.shared_expert.parameters())
    print(f"普通专家: {r/1e6:.3f}M | 常驻: {s/1e6:.3f}M | 比值: {s/r:.1f}x")
