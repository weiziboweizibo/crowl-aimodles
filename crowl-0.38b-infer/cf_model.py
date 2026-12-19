#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cf_model.py — CF (CrowL-Fusion) 主干模型定义（自包含，仅依赖 PyTorch）

本文件从 _cf_design/train_cf.py 原样提取「模型部分」，去掉了训练/数据/优化器依赖，
便于把 ckpt 分发给其他人运行。**结构与训练时逐字节一致**，否则权重无法加载。

结构摘要（n=128）：
  32K tokens → Embedding(4n=512)
    → 输入网络 4n  [prelude 1] → (loop 1 层 × 4 轮) → [coda 1]
    → 上投影 4n → 11n
    → 中枢网络 11n=1408 [prelude 1] → (loop 8 层 × 4 轮) → [coda 1]
    → 下投影 11n → 4n
    → 输出网络 4n  [prelude 1] → (loop 1 层 × 4 轮) → [coda 1]
    → RMSNorm → lm_head（与 embedding 共享权重）
混合注意力：prelude/coda 及中枢 loop 索引 {0,4} 走 full，其余走 window=4096 滑窗。
参数：0.380B
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt_fn

__all__ = ["CFConfig", "CFModel", "KVCache", "build_window_mask",
           "build_rope", "load_cf_model"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------
# 滑动窗口注意力掩码（bool，True = 可见）
# ------------------------------------------------------------------
def build_window_mask(seq_len: int, window: int, device):
    idx = torch.arange(seq_len, device=device)
    d = idx[:, None] - idx[None, :]
    return (d >= 0) & (d < window)


def build_win_mask_query(q_len: int, kv_len: int, window: int, device):
    """[q_len, kv_len] 布尔遮罩：query 位于 kv 末尾，只能看自己及前 window-1 个 key。

    kv_len == q_len 时与 build_window_mask(q_len, window) 完全等价。
    仅用于「prompt 本身长过窗口」的 prefill；其余情况用 is_causal / 无掩码即可，
    从而全程走 flash 内核，不物化任何 [T, T] 张量。
    """
    q_abs = torch.arange(kv_len - q_len, kv_len, device=device)[:, None]
    k_abs = torch.arange(kv_len, device=device)[None, :]
    return (k_abs <= q_abs) & (q_abs - k_abs < window)


# ============================================================
#  配置
# ============================================================
@dataclass
class CFConfig:
    vocab: int = 196386
    n_base: int = 128
    head_dim: int = 64
    ffn_ratio: float = 3.0
    seq_len: int = 32768
    window: int = 4096
    loop_iters: int = 4
    # 三个网络的层结构（prelude / loop / coda）
    in_prelude: int = 1
    in_loop: int = 1
    in_coda: int = 1
    mid_prelude: int = 1
    mid_loop: int = 8
    mid_coda: int = 1
    out_prelude: int = 1
    out_loop: int = 1
    out_coda: int = 1
    # 中枢 loop 中哪些索引用 full attention
    mid_loop_full_idx: tuple = (0, 4)
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    init_std: float = 0.02
    tie_emb: bool = True
    grad_ckpt: bool = True
    ckpt_group: int = 1
    ce_chunk: int = 512

    @property
    def d_in(self) -> int:
        return 4 * self.n_base

    @property
    def d_mid(self) -> int:
        return 11 * self.n_base

    @property
    def unique_layers(self) -> int:
        return (self.in_prelude + self.in_loop + self.in_coda
                + self.mid_prelude + self.mid_loop + self.mid_coda
                + self.out_prelude + self.out_loop + self.out_coda)

    @property
    def equiv_depth(self) -> int:
        """等效深度 = 三段网络实际 Block 前向次数之和。"""
        it = self.loop_iters
        return ((self.in_prelude + self.in_loop * it + self.in_coda)
                + (self.mid_prelude + self.mid_loop * it + self.mid_coda)
                + (self.out_prelude + self.out_loop * it + self.out_coda))


# ============================================================
#  推理用 KV 缓存
# ============================================================
class KVCache:
    """每个 Block 前向一个固定容量槽位，共 equiv_depth 个（本模型 46 个）。

    为什么需要它（实测结论）：
      不做缓存时，每生成 1 个 token 都要把整段上下文重算一遍。带来的问题不只是
      慢（每 token 算力 O(T)），更要命的是 —— 每一步的张量形状都不同（T 每步 +1），
      PyTorch 的 CUDA 缓存分配器按「形状」缓存空闲块，用不上的一律囤着不还。
      实测 T 从 4 涨到 603，显存池 reserved 就从 2.5GB 涨到 17GB，
      而真正存活的张量始终只有 ~1.7GB；Windows WDDM 又会把显存的超配部分
      落到内存条上，于是任务管理器里就出现 30GB+ 的内存占用。
      固定形状的缓存把这些尺寸钉死，池子不再膨胀，同时把每 token 算力降到 O(1)。
    """

    def __init__(self, cfg: CFConfig, cap: int, device, dtype=torch.float32):
        self.cap = int(cap)
        self.device = torch.device(device)
        self.dtype = dtype
        nh_in = cfg.d_in // cfg.head_dim
        nh_mid = cfg.d_mid // cfg.head_dim
        n_in = cfg.in_prelude + cfg.in_loop * cfg.loop_iters + cfg.in_coda
        n_mid = cfg.mid_prelude + cfg.mid_loop * cfg.loop_iters + cfg.mid_coda
        n_out = cfg.out_prelude + cfg.out_loop * cfg.loop_iters + cfg.out_coda
        # 槽位顺序必须与 _run_seg 的推进顺序一致：输入网络 → 中枢 → 输出网络
        self.slots = []
        for nh, n in ((nh_in, n_in), (nh_mid, n_mid), (nh_in, n_out)):
            for _ in range(n):
                self.slots.append((
                    torch.empty(1, nh, self.cap, cfg.head_dim, device=self.device, dtype=dtype),
                    torch.empty(1, nh, self.cap, cfg.head_dim, device=self.device, dtype=dtype),
                ))
        self.nbytes = sum(t.numel() * t.element_size() for kv in self.slots for t in kv)

    def __repr__(self):
        return (f"KVCache(slots={len(self.slots)}, cap={self.cap}, "
                f"{self.nbytes / 2**20:.1f}MB, dtype={self.dtype}, device={self.device})")


# ============================================================
#  基础组件
# ============================================================
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.w * x).to(dt)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


def build_rope(seq_len, head_dim, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, head_dim):
        super().__init__()
        self.nh = n_head
        self.hd = head_dim
        self.qkv = nn.Linear(d_model, 3 * n_head * head_dim, bias=False)
        self.o = nn.Linear(n_head * head_dim, d_model, bias=False)

    def forward(self, x, cos, sin, win_mask=None, cache=None, slot=0, offset=0, window=0):
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if cache is None:
            # 训练 / 无缓存路径：与训练时逐字节一致
            if win_mask is not None:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=win_mask)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # 推理路径：K/V 写进固定槽位，只算新 token 的 Q
            kc, vc = cache.slots[slot]
            end = offset + T
            kc[:, :, offset:end] = k
            vc[:, :, offset:end] = v
            if T == 1:
                # 单 token 解码：key 全部在左侧，因果性与滑窗都自动满足，无需掩码
                beg = max(0, end - window) if window else 0
                y = F.scaled_dot_product_attention(q, kc[:, :, beg:end], vc[:, :, beg:end])
            elif window and end > window:
                # 只有「prompt 本身就长过窗口」才需要真滑窗掩码（形状 [T, end]）
                y = F.scaled_dot_product_attention(q, kc[:, :, :end], vc[:, :, :end],
                                                   attn_mask=win_mask)
            else:
                # 短 prefill：T <= window 时窗口遮罩与因果遮罩完全等价，走 flash 内核
                y = F.scaled_dot_product_attention(q, kc[:, :, :end], vc[:, :, :end],
                                                   is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.nh * self.hd)
        return self.o(y)


class SwiGLU(nn.Module):
    def __init__(self, d_model, inter):
        super().__init__()
        self.gate = nn.Linear(d_model, inter, bias=False)
        self.up = nn.Linear(d_model, inter, bias=False)
        self.down = nn.Linear(inter, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """一层；use_full=True 时忽略 win_mask（走因果 full attention）。"""

    def __init__(self, d_model, head_dim, inter, norm_eps, use_full=False):
        super().__init__()
        assert d_model % head_dim == 0, f"d_model({d_model}) 必须整除 head_dim({head_dim})"
        self.use_full = use_full
        self.n1 = RMSNorm(d_model, norm_eps)
        self.attn = CausalSelfAttention(d_model, d_model // head_dim, head_dim)
        self.n2 = RMSNorm(d_model, norm_eps)
        self.ffn = SwiGLU(d_model, inter)

    def forward(self, x, cos, sin, win_mask=None, cache=None, slot=0, offset=0, window=0):
        bm = None if self.use_full else win_mask
        w = 0 if self.use_full else window
        x = x + self.attn(self.n1(x), cos, sin, bm, cache, slot, offset, w)
        x = x + self.ffn(self.n2(x))
        return x


def _ce_block(xs, ys, lm_head, vocab):
    return F.cross_entropy(lm_head(xs).reshape(-1, vocab), ys.reshape(-1))


def chunked_ce(x, targets, lm_head, vocab, chunk):
    """分块交叉熵（避免 (B,T,vocab) logits 一次性物化导致 OOM）。"""
    T = x.shape[1]
    n = (T + chunk - 1) // chunk
    tot = None
    for i in range(n):
        xs = x[:, i * chunk:(i + 1) * chunk]
        ys = targets[:, i * chunk:(i + 1) * chunk]
        if x.requires_grad and torch.is_grad_enabled():
            l = ckpt_fn(_ce_block, xs, ys, lm_head, vocab, use_reentrant=False)
        else:
            l = _ce_block(xs, ys, lm_head, vocab)
        tot = l if tot is None else tot + l
    return tot / n


def _run_blocks(x, blocks, cos, sin, win_mask):
    for blk in blocks:
        x = blk(x, cos, sin, win_mask)
    return x


# ============================================================
#  主模型
# ============================================================
class CFModel(nn.Module):
    def __init__(self, cfg: CFConfig):
        super().__init__()
        self.cfg = cfg
        d_in, d_mid = cfg.d_in, cfg.d_mid
        f_in = int(d_in * cfg.ffn_ratio)
        f_mid = int(d_mid * cfg.ffn_ratio)

        self.tok = nn.Embedding(cfg.vocab, d_in)

        # --- 输入网络（4n）---
        self.in_pre = nn.ModuleList(
            [Block(d_in, cfg.head_dim, f_in, cfg.norm_eps, use_full=True) for _ in range(cfg.in_prelude)])
        self.in_loop = nn.ModuleList(
            [Block(d_in, cfg.head_dim, f_in, cfg.norm_eps, use_full=False) for _ in range(cfg.in_loop)])
        self.in_coda = nn.ModuleList(
            [Block(d_in, cfg.head_dim, f_in, cfg.norm_eps, use_full=True) for _ in range(cfg.in_coda)])

        # --- 跨宽度投影 ---
        self.up = nn.Linear(d_in, d_mid, bias=False)      # 4n → 11n
        self.down = nn.Linear(d_mid, d_in, bias=False)    # 11n → 4n

        # --- 中枢网络（11n）---
        self.mid_pre = nn.ModuleList(
            [Block(d_mid, cfg.head_dim, f_mid, cfg.norm_eps, use_full=True) for _ in range(cfg.mid_prelude)])
        self.mid_loop = nn.ModuleList([
            Block(d_mid, cfg.head_dim, f_mid, cfg.norm_eps,
                  use_full=(j in cfg.mid_loop_full_idx))
            for j in range(cfg.mid_loop)
        ])
        self.mid_coda = nn.ModuleList(
            [Block(d_mid, cfg.head_dim, f_mid, cfg.norm_eps, use_full=True) for _ in range(cfg.mid_coda)])

        # --- 输出网络（4n）---
        self.out_pre = nn.ModuleList(
            [Block(d_in, cfg.head_dim, f_in, cfg.norm_eps, use_full=True) for _ in range(cfg.out_prelude)])
        self.out_loop = nn.ModuleList(
            [Block(d_in, cfg.head_dim, f_in, cfg.norm_eps, use_full=False) for _ in range(cfg.out_loop)])
        self.out_coda = nn.ModuleList(
            [Block(d_in, cfg.head_dim, f_in, cfg.norm_eps, use_full=True) for _ in range(cfg.out_coda)])

        self.norm = RMSNorm(d_in, cfg.norm_eps)
        self.lm_head = nn.Linear(d_in, cfg.vocab, bias=False)
        if cfg.tie_emb:
            self.lm_head.weight = self.tok.weight

        self._init_weights()
        cos, sin = build_rope(cfg.seq_len, cfg.head_dim, cfg.rope_theta, DEVICE)
        self.register_buffer("rope_cos", cos.view(1, 1, -1, cfg.head_dim), persistent=False)
        self.register_buffer("rope_sin", sin.view(1, 1, -1, cfg.head_dim), persistent=False)

    def _init_weights(self):
        cfg = self.cfg
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=cfg.init_std)
        # 输出投影缩放（与参考实现一致）
        for name, p in self.named_parameters():
            if name.endswith("o.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=cfg.init_std / math.sqrt(2 * cfg.unique_layers))
        # 跨宽度投影：更小 std，避免初期把 11n 残差流方差抬高
        nn.init.normal_(self.up.weight, mean=0.0, std=cfg.init_std / math.sqrt(2 * cfg.unique_layers))
        nn.init.normal_(self.down.weight, mean=0.0, std=cfg.init_std / math.sqrt(2 * cfg.unique_layers))

    def _run_seg(self, x, pre, loop, coda, cos, sin, win_mask,
                 cache=None, slot0=0, offset=0, window=0):
        """跑完一段网络（prelude → loop×iters → coda）。

        带 cache 时走推理路径（逐层推进槽位），返回 (x, 下一个槽位号)；
        不带 cache 时与训练时行为完全一致。
        """
        use_ck = self.cfg.grad_ckpt and self.training
        g = max(1, int(self.cfg.ckpt_group))
        s = slot0

        def run(blocks):
            nonlocal x, s
            if cache is not None:
                for blk in blocks:
                    x = blk(x, cos, sin, win_mask, cache, s, offset, window)
                    s += 1
                return
            for i in range(0, len(blocks), g):
                grp = tuple(blocks[i:i + g])
                if use_ck:
                    x = ckpt_fn(_run_blocks, x, grp, cos, sin, win_mask, use_reentrant=False)
                else:
                    x = _run_blocks(x, grp, cos, sin, win_mask)

        run(list(pre))
        for _ in range(self.cfg.loop_iters):
            run(list(loop))
        run(list(coda))
        return x, s

    def forward(self, idx, targets=None, win_mask=None):
        cfg = self.cfg
        B, T = idx.shape
        cos, sin = self.rope_cos[:, :, :T], self.rope_sin[:, :, :T]

        x = self.tok(idx)
        x, _ = self._run_seg(x, self.in_pre, self.in_loop, self.in_coda, cos, sin, win_mask)

        h = self.up(x)
        h, _ = self._run_seg(h, self.mid_pre, self.mid_loop, self.mid_coda, cos, sin, win_mask)

        x = self.down(h)
        x, _ = self._run_seg(x, self.out_pre, self.out_loop, self.out_coda, cos, sin, win_mask)

        x = self.norm(x)
        if targets is None:
            return self.lm_head(x), None
        loss = chunked_ce(x, targets, self.lm_head, cfg.vocab, cfg.ce_chunk)
        return None, loss

    @torch.no_grad()
    def forward_cached(self, idx, cache: KVCache, offset: int = 0):
        """带 KV 缓存的前向：只处理 [offset, offset+T) 这一段新 token，返回 logits。

        推理专用。T > 1 是 prefill，T == 1 是解码一步。与 forward() 数值等价，
        但每步张量形状固定，且不再重算历史——实测显存池不再随生成长度膨胀。
        """
        cfg = self.cfg
        _, T = idx.shape
        end = offset + T
        if end > cache.cap:
            raise ValueError(f"超出 KV 缓存容量：end={end} > cap={cache.cap}")
        cos, sin = self.rope_cos[:, :, offset:end], self.rope_sin[:, :, offset:end]
        # 只有「prompt 长过窗口」的 prefill 需要滑窗遮罩；解码与短 prefill 都用
        # is_causal / 无掩码，全程 flash 内核，不物化 [T, T] 张量。
        wm = None
        if T > 1 and end > cfg.window:
            wm = build_win_mask_query(T, end, cfg.window, idx.device)

        x = self.tok(idx)
        x, s = self._run_seg(x, self.in_pre, self.in_loop, self.in_coda, cos, sin, wm,
                             cache, 0, offset, cfg.window)
        h = self.up(x)
        h, s = self._run_seg(h, self.mid_pre, self.mid_loop, self.mid_coda, cos, sin, wm,
                             cache, s, offset, cfg.window)
        x = self.down(h)
        x, s = self._run_seg(x, self.out_pre, self.out_loop, self.out_coda, cos, sin, wm,
                             cache, s, offset, cfg.window)
        assert s == len(cache.slots), f"KV 槽位数不匹配：用了 {s} 个，缓存只有 {len(cache.slots)} 个"
        return self.lm_head(self.norm(x))

    def count_params(self, detail=False):
        if not detail:
            return sum(p.numel() for p in self.parameters())
        return {
            "emb(tied)": self.tok.weight.numel(),
            "输入网络": sum(p.numel() for p in
                        list(self.in_pre.parameters()) + list(self.in_loop.parameters())
                        + list(self.in_coda.parameters())),
            "中枢网络": sum(p.numel() for p in
                        list(self.mid_pre.parameters()) + list(self.mid_loop.parameters())
                        + list(self.mid_coda.parameters())),
            "输出网络": sum(p.numel() for p in
                        list(self.out_pre.parameters()) + list(self.out_loop.parameters())
                        + list(self.out_coda.parameters())),
            "跨宽度投影": self.up.weight.numel() + self.down.weight.numel(),
            "final_norm": self.norm.w.numel(),
        }


# ============================================================
#  加载辅助
# ============================================================
def load_cf_model(ckpt_path, device=None):
    """从 ckpt 加载模型（自动读取 ckpt 内的 cfg 重建结构）。

    返回 (model, cfg, meta)；meta 含 step / tokens_done / format。
    """
    dev = device or DEVICE
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError(f"{ckpt_path} 不是合法 CF ckpt（缺 model 键）")

    saved = dict(ck.get("cfg") or {})
    if not saved:
        raise ValueError("ckpt 内缺 cfg，无法重建模型结构")

    import dataclasses
    fields = {f.name for f in dataclasses.fields(CFConfig)}
    kw = {k: v for k, v in saved.items() if k in fields}
    if isinstance(kw.get("mid_loop_full_idx"), list):
        kw["mid_loop_full_idx"] = tuple(kw["mid_loop_full_idx"])
    cfg = CFConfig(**kw)

    model = CFModel(cfg)
    msd = ck["model"]
    # 兼容 torch.compile 保存的 _orig_mod. 前缀
    if any(k.startswith("_orig_mod.") for k in msd):
        msd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
               for k, v in msd.items()}
    model.load_state_dict(msd)
    model.to(dev).eval()

    meta = {k: v for k, v in ck.items() if k not in ("model", "opt", "cfg")}
    return model, cfg, meta
