#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CED 0.6B+0.6B 正式训练/超参搜索脚本（正确实现版）

架构（与设计文档一致）：
  12 层 causal encoder：前 2 层 SWA，其余 SWA + 因果压缩历史（同一 softmax 的拼接 KV）
  global KV：encoder 最终 hidden 按 stride 池化（块因果）→ 跨 decoder 层共享 K/V
  12 层 decoder：局部 SWA（窗口=dec_swa）+ 对 global KV 的 cross-attn（块因果）
  训练：full 模式（全部位置 teacher forcing）；推理可 last 模式（只跑末尾 dec_prefill）

关键正确性：
  - local/hybrid/cross attention 全部用"分块 + 单 softmax 拼接 KV"实现，避免物化 T×T 矩阵；
  - 压缩历史与 cross-attn 都按"块尾 <= 当前绝对位置"做因果 mask（不泄露未来）；
  - 提供 --test：小配置下与朴素 full-mask 实现逐元素对比，验证分块实现等价。

用法：
  python3 ced_train.py --test                      # 正确性自检（CPU 也可）
  python3 ced_train.py --smoke                     # 小模型 20 步烟测
  python3 ced_train.py --tokens 8e7 --lr 2e-4 ...  # 正式训练/单个超参 arm
"""
import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- config
@dataclass
class CEDConfig:
    d: int = 1536
    n_heads: int = 12
    n_kv: int = 2
    ffn: int = 6144
    vocab: int = 196400
    enc_layers: int = 12
    dec_layers: int = 12
    enc_swa: int = 512
    enc_pool: int = 128
    enc_first_swa: int = 2
    dec_swa: int = 1024
    dec_prefill: int = 1024
    global_stride: int = 256
    rope_base: float = 1_000_000.0
    tie: bool = True
    init_std: float = 0.02
    zero_init_cross: bool = False
    grad_ckpt: bool = False
    out_gate: bool = False
    gate_type: str = "sigmoid"
    gate_bias: float = 4.0
    loop_decoder: bool = False
    loop_start: int = 2
    loop_end: int = 10
    loop_iters: int = 2

    @property
    def hd(self):
        return self.d // self.n_heads


# ---------------------------------------------------------------- rope / norm
def rope_cache(T, hd, base, device):
    half = hd // 2
    inv = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(T, device=device, dtype=torch.float32)
    fr = torch.outer(t, inv)
    return fr.cos()[None, None], fr.sin()[None, None]


def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        return (self.w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))).to(dt)


# ---------------------------------------------------------------- chunked attention
def _sdpa(q, k, v, mask):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)


def local_attn(q, k, v, window, block=512):
    """因果滑窗注意力（分块，O(T*W) 内存）；q/k/v: [B,H,T,hd]"""
    B, H, T, hd = q.shape
    out = torch.empty_like(q)
    for s in range(0, T, block):
        e = min(T, s + block)
        lo = max(0, s - window + 1)
        kk = k[:, :, lo:e]                       # [B,H,S,hd]
        vv = v[:, :, lo:e]
        qq = q[:, :, s:e]
        qpos = torch.arange(s, e, device=q.device).unsqueeze(1)
        kpos = torch.arange(lo, e, device=q.device).unsqueeze(0)
        mask = (kpos <= qpos) & (kpos > qpos - window)   # [be, S]
        out[:, :, s:e] = _sdpa(qq, kk, vv, mask)
    return out


def hybrid_attn(q, k, v, comp_k, comp_v, comp_end, window, block=512):
    """SWA + 压缩历史（单 softmax：把压缩 KV 拼在局部 KV 左边）
    q/k/v: [B,H,T,hd]；comp_k/comp_v: [B,H,G,hd]；comp_end: [G] 每个压缩块覆盖的最后一个 token 下标"""
    B, H, T, hd = q.shape
    out = torch.empty_like(q)
    for s in range(0, T, block):
        e = min(T, s + block)
        lo = max(0, s - window + 1)
        kk = k[:, :, lo:e]
        vv = v[:, :, lo:e]
        qq = q[:, :, s:e]
        qpos = torch.arange(s, e, device=q.device).unsqueeze(1)
        kpos = torch.arange(lo, e, device=q.device).unsqueeze(0)
        m_local = (kpos <= qpos) & (kpos > qpos - window)        # [be, S]
        m_comp = comp_end.unsqueeze(0) <= qpos                   # [be, G]
        k_all = torch.cat([comp_k, kk], dim=2)
        v_all = torch.cat([comp_v, vv], dim=2)
        mask = torch.cat([m_comp, m_local], dim=1)
        out[:, :, s:e] = _sdpa(qq, k_all, v_all, mask)
    return out


def cross_attn(q, gk, gv, g_end, t_abs, block=512):
    """q: [B,H,D,hd]；gk/gv: [B,H,G,hd]；g_end: [G]；t_abs: [D] 绝对位置"""
    B, H, D, hd = q.shape
    out = torch.empty_like(q)
    for s in range(0, D, block):
        e = min(D, s + block)
        qq = q[:, :, s:e]
        t = t_abs[s:e].unsqueeze(1)
        mask = g_end.unsqueeze(0) <= t
        out[:, :, s:e] = _sdpa(qq, gk, gv, mask)
    return out


# ---------------------------------------------------------------- modules
class GQAProj(nn.Module):
    def __init__(self, cfg: CEDConfig):
        super().__init__()
        self.cfg = cfg
        hd = cfg.hd
        self.q = nn.Linear(cfg.d, cfg.n_heads * hd, bias=False)
        self.k = nn.Linear(cfg.d, cfg.n_kv * hd, bias=False)
        self.v = nn.Linear(cfg.d, cfg.n_kv * hd, bias=False)
        self.o = nn.Linear(cfg.n_heads * hd, cfg.d, bias=False)
        self.gate = nn.Linear(cfg.d, cfg.n_heads) if cfg.out_gate else None

    def gate_out(self, y, h):
        if self.gate is None:
            return y
        g = self.gate(h)
        if self.cfg.gate_type == "swish":
            g = 1.0 + F.silu(g)       # 1.0 at init，可放大也可缩小
        else:
            g = torch.sigmoid(g)
        return y * g.transpose(1, 2).unsqueeze(-1)

    def qkv(self, x, cos, sin):
        B, T, _ = x.shape
        H, KV, hd = self.cfg.n_heads, self.cfg.n_kv, self.cfg.hd
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)
        k = self.k(x).view(B, T, KV, hd).transpose(1, 2)
        v = self.v(x).view(B, T, KV, hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(H // KV, dim=1)
        v = v.repeat_interleave(H // KV, dim=1)
        return q, k, v


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.g = nn.Linear(cfg.d, cfg.ffn, bias=False)
        self.u = nn.Linear(cfg.d, cfg.ffn, bias=False)
        self.dn = nn.Linear(cfg.ffn, cfg.d, bias=False)

    def forward(self, x):
        return self.dn(F.silu(self.g(x)) * self.u(x))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: CEDConfig, hybrid: bool):
        super().__init__()
        self.cfg = cfg
        self.hybrid = hybrid
        self.n1, self.n2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.attn = GQAProj(cfg)
        if hybrid:
            self.ck = nn.Linear(cfg.d, cfg.n_kv * cfg.hd, bias=False)
            self.cv = nn.Linear(cfg.d, cfg.n_kv * cfg.hd, bias=False)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        cfg = self.cfg
        h = self.n1(x)
        q, k, v = self.attn.qkv(h, cos, sin)
        if self.hybrid and T >= cfg.enc_pool * 2:
            S = cfg.enc_pool
            nblk = T // S
            xp = h[:, :nblk * S].reshape(B, nblk, S, -1).mean(dim=2)
            ck = self.ck(xp).view(B, nblk, cfg.n_kv, cfg.hd).transpose(1, 2)
            cv = self.cv(xp).view(B, nblk, cfg.n_kv, cfg.hd).transpose(1, 2)
            ck = ck.repeat_interleave(cfg.n_heads // cfg.n_kv, dim=1)
            cv = cv.repeat_interleave(cfg.n_heads // cfg.n_kv, dim=1)
            end = torch.arange(nblk, device=x.device) * S + S - 1
            y = hybrid_attn(q, k, v, ck, cv, end, cfg.enc_swa)
        else:
            y = local_attn(q, k, v, cfg.enc_swa)
        y = self.attn.gate_out(y, h)
        x = x + self.attn.o(y.transpose(1, 2).reshape(B, T, -1))
        return x + self.ffn(self.n2(x))


class CrossH(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q = nn.Linear(cfg.d, cfg.n_heads * cfg.hd, bias=False)
        self.o = nn.Linear(cfg.n_heads * cfg.hd, cfg.d, bias=False)

    def forward(self, x, gk, gv, cos, sin, t_abs):
        B, T, _ = x.shape
        H, hd = self.cfg.n_heads, self.cfg.hd
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        rep = H // self.cfg.n_kv
        gk = gk.repeat_interleave(rep, dim=1)
        gv = gv.repeat_interleave(rep, dim=1)
        # 相对全局 KV 不需要额外 RoPE（global 已由 encoder 位置编码承载）
        out = cross_attn(q, gk, gv, g_end=torch.arange(gk.shape[2], device=x.device) * self.cfg.global_stride + self.cfg.global_stride - 1, t_abs=t_abs)
        return self.o(out.transpose(1, 2).reshape(B, T, -1))


class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n1, self.n2, self.n3 = RMSNorm(cfg.d), RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.attn = GQAProj(cfg)
        self.cross = CrossH(cfg)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, gk, gv, t_abs, gate_attn=None, gate_ffn=None):
        B, T, _ = x.shape
        h = self.n1(x)
        q, k, v = self.attn.qkv(h, cos, sin)
        y = local_attn(q, k, v, self.cfg.dec_swa)
        y = self.attn.gate_out(y, h)
        attn_out = self.attn.o(y.transpose(1, 2).reshape(B, T, -1))
        if gate_attn is not None:
            ga = torch.sigmoid(gate_attn(h))
            x = x + ga * attn_out
        else:
            x = x + attn_out
        x = x + self.cross(self.n2(x), gk, gv, cos, sin, t_abs)
        h3 = self.n3(x)
        ffn_out = self.ffn(h3)
        if gate_ffn is not None:
            gf = torch.sigmoid(gate_ffn(h3))
            x = x + gf * ffn_out
        else:
            x = x + ffn_out
        return x


def _ce_chunk(hh, yy, Wf):
    lg = hh.float() @ Wf.T
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yy.reshape(-1), reduction="sum")


class CEDModel(nn.Module):
    def __init__(self, cfg: CEDConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d)
        self.encoder = nn.ModuleList([EncoderLayer(cfg, hybrid=(i >= cfg.enc_first_swa))
                                      for i in range(cfg.enc_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.dec_layers)])
        self.enc_norm, self.dec_norm = RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.gk = nn.Linear(cfg.d, cfg.n_kv * cfg.hd, bias=False)
        self.gv = nn.Linear(cfg.d, cfg.n_kv * cfg.hd, bias=False)
        self.head = None if cfg.tie else nn.Linear(cfg.d, cfg.vocab, bias=False)
        self.apply(self._init)
        if cfg.zero_init_cross:
            for layer in self.decoder:
                nn.init.zeros_(layer.cross.o.weight)
        if cfg.out_gate:
            for layer in list(self.encoder) + list(self.decoder):
                if layer.attn.gate is not None:
                    nn.init.zeros_(layer.attn.gate.weight)
                    nn.init.constant_(layer.attn.gate.bias,
                                      0.0 if cfg.gate_type == "swish" else cfg.gate_bias)
        if cfg.loop_decoder:
            for i in range(cfg.loop_start, cfg.loop_end):
                layer = self.decoder[i]
                layer.loop_adapter = nn.Linear(cfg.d, cfg.d, bias=False)
                nn.init.zeros_(layer.loop_adapter.weight)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, self.cfg.init_std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, self.cfg.init_std)

    def encode(self, ids, cos, sin):
        cfg = self.cfg
        x = self.embed(ids)
        for layer in self.encoder:
            if self.cfg.grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)
        x = self.enc_norm(x)
        B, T, _ = x.shape
        S = cfg.global_stride
        nblk = max(1, T // S)
        xp = x[:, :nblk * S].reshape(B, nblk, S, -1).mean(dim=2)
        gk = self.gk(xp).view(B, nblk, cfg.n_kv, cfg.hd).transpose(1, 2)
        gv = self.gv(xp).view(B, nblk, cfg.n_kv, cfg.hd).transpose(1, 2)
        return gk, gv

    def decode(self, ids, gk, gv, cos, sin, mode="full"):
        cfg = self.cfg
        T = ids.shape[1]
        if mode == "last":
            D = min(T, cfg.dec_prefill)
            off = T - D
            x = self.embed(ids[:, off:])
            t_abs = torch.arange(off, T, device=ids.device)
            cs, ss = cos[:, :, off:T], sin[:, :, off:T]
        else:
            D = T
            off = 0
            x = self.embed(ids)
            t_abs = torch.arange(T, device=ids.device)
            cs, ss = cos, sin
        for i in range(0, cfg.loop_start if cfg.loop_decoder else len(self.decoder)):
            layer = self.decoder[i]
            if self.cfg.grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, cs, ss, gk, gv, t_abs, use_reentrant=False)
            else:
                x = layer(x, cs, ss, gk, gv, t_abs)
        if cfg.loop_decoder:
            for it in range(cfg.loop_iters):
                for i in range(cfg.loop_start, cfg.loop_end):
                    layer = self.decoder[i]
                    if it == 0:
                        if self.cfg.grad_ckpt and self.training:
                            x = torch.utils.checkpoint.checkpoint(layer, x, cs, ss, gk, gv, t_abs, use_reentrant=False)
                        else:
                            x = layer(x, cs, ss, gk, gv, t_abs)
                    else:
                        def _run(xx, _layer=layer):
                            out = _layer(xx, cs, ss, gk, gv, t_abs)
                            return xx + _layer.loop_adapter(out)
                        if self.cfg.grad_ckpt and self.training:
                            x = torch.utils.checkpoint.checkpoint(_run, x, use_reentrant=False)
                        else:
                            x = _run(x)
            for i in range(cfg.loop_end, len(self.decoder)):
                layer = self.decoder[i]
                if self.cfg.grad_ckpt and self.training:
                    x = torch.utils.checkpoint.checkpoint(layer, x, cs, ss, gk, gv, t_abs, use_reentrant=False)
                else:
                    x = layer(x, cs, ss, gk, gv, t_abs)
        else:
            for i in range(cfg.loop_start if cfg.loop_decoder else 0, len(self.decoder)):
                pass
        return self.dec_norm(x), D

    def forward(self, ids, labels=None, mode="full"):
        cfg = self.cfg
        B, T = ids.shape
        cos, sin = rope_cache(T, cfg.hd, cfg.rope_base, ids.device)
        cos, sin = cos.to(self.embed.weight.dtype), sin.to(self.embed.weight.dtype)
        gk, gv = self.encode(ids, cos, sin)
        h, D = self.decode(ids, gk, gv, cos, sin, mode)
        W = self.head.weight if self.head is not None else self.embed.weight
        if labels is not None:
            Wf = W.float()
            y = labels[:, -D:]
            tot = 0.0
            chunk = 2048
            for i in range(0, D, chunk):
                hh = h[:, i:i + chunk]
                yy = y[:, i:i + chunk]
                if self.training and self.cfg.grad_ckpt:
                    # 关键：每个 vocab chunk 也 checkpoint，避免 64K 时 32 份 logits 全保留（约 51GB）
                    part = torch.utils.checkpoint.checkpoint(_ce_chunk, hh, yy, Wf, use_reentrant=False)
                else:
                    part = _ce_chunk(hh, yy, Wf)
                tot = tot + part
            return None, tot / y.numel()
        logits = h @ W.T
        return logits, None


# ---------------------------------------------------------------- data
class BinMix:
    def __init__(self, root, names, weights, seq, seed=1234):
        self.arrays = []
        self.weights = []
        for n, w in zip(names, weights):
            p = os.path.join(root, f"train_{n}.bin")
            self.arrays.append(np.memmap(p, dtype=np.uint32, mode="r"))
            self.weights.append(w)
        self.seq = seq
        self.rng = np.random.RandomState(seed)
        w = np.array(self.weights, dtype=np.float64)
        self.probs = w / w.sum()
        print("[data]", {n: len(a) for n, a in zip(names, self.arrays)}, flush=True)

    def batch(self, bs, device):
        out = np.empty((bs, self.seq + 1), dtype=np.int64)
        for j in range(bs):
            k = int(self.rng.choice(len(self.arrays), p=self.probs))
            a = self.arrays[k]
            i = self.rng.randint(0, len(a) - self.seq - 2)
            out[j] = a[i:i + self.seq + 1]
        t = torch.from_numpy(out).to(device)
        return t[:, :self.seq], t[:, 1:self.seq + 1]


class BinSingle:
    """单文件 packed token 流：用于 16K/32K/48K/64K 长上下文桶。"""
    def __init__(self, path, seq, seed=1234):
        self.seq = seq
        self.a = np.memmap(path, dtype=np.uint32, mode="r")
        self.n = (len(self.a) - 1) // seq
        self.rng = np.random.RandomState(seed)
        print("[data-bin]", path, "tokens", len(self.a), "windows", self.n, flush=True)

    def batch(self, bs, device):
        out = np.empty((bs, self.seq + 1), dtype=np.int64)
        for j in range(bs):
            i = self.rng.randint(0, self.n) * self.seq
            out[j] = self.a[i:i + self.seq + 1]
        t = torch.from_numpy(out).to(device)
        return t[:, :self.seq], t[:, 1:self.seq + 1]


# ---------------------------------------------------------------- test
def test_equivalence():
    """小配置：分块实现 vs 朴素 full-mask 实现，逐元素对比"""
    torch.manual_seed(0)
    cfg = CEDConfig(d=64, n_heads=4, n_kv=2, ffn=128, vocab=256, enc_layers=2, dec_layers=2,
                    enc_swa=16, enc_pool=8, enc_first_swa=1, dec_swa=16, dec_prefill=32,
                    global_stride=16)
    # "分块 vs 单块(block=T)" 对照：block=T 时等同于全量 mask 的朴素实现
    la, ha, ca = local_attn, hybrid_attn, cross_attn
    q = torch.randn(2, 4, 64, 16, dtype=torch.double)
    k = torch.randn(2, 4, 64, 16, dtype=torch.double)
    v = torch.randn(2, 4, 64, 16, dtype=torch.double)
    y1 = la(q, k, v, window=16, block=7)
    y2 = la(q, k, v, window=16, block=64)
    d1 = (y1 - y2).abs().max().item()
    print(f"[test] local_attn block7 vs block64 max_diff={d1:.2e}")
    assert d1 < 1e-8, "local_attn chunked mismatch"
    ck = torch.randn(2, 4, 8, 16, dtype=torch.double)
    cv = torch.randn(2, 4, 8, 16, dtype=torch.double)
    end = torch.arange(8) * 8 + 7
    h1 = ha(q, k, v, ck, cv, end, window=16, block=5)
    h2 = ha(q, k, v, ck, cv, end, window=16, block=64)
    d2 = (h1 - h2).abs().max().item()
    print(f"[test] hybrid_attn block5 vs block64 max_diff={d2:.2e}")
    assert d2 < 1e-8, "hybrid_attn chunked mismatch"
    gk = torch.randn(2, 4, 8, 16, dtype=torch.double)
    gv = torch.randn(2, 4, 8, 16, dtype=torch.double)
    c1 = ca(q, gk, gv, g_end=end, t_abs=torch.arange(64), block=9)
    c2 = ca(q, gk, gv, g_end=end, t_abs=torch.arange(64), block=64)
    d3 = (c1 - c2).abs().max().item()
    print(f"[test] cross_attn block9 vs block64 max_diff={d3:.2e}")
    assert d3 < 1e-8, "cross_attn chunked mismatch"
    print("ALL ATTENTION TESTS PASSED", flush=True)


# ---------------------------------------------------------------- train
def eval_mixed(model, cfg, seq, device, batches=8, root="data/cf_mix32b"):
    """在该数据目录各域末尾 2% 的混合窗口上算 full-mode loss。"""
    names = ["en", "zh", "code", "math"]
    probs = [0.35, 0.35, 0.15, 0.15]
    arrs = [np.memmap(f"{root}/train_{n}.bin", dtype=np.uint32, mode="r") for n in names]
    rng = np.random.RandomState(999)
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for _ in range(batches):
            xs = np.empty((2, seq + 1), dtype=np.int64)
            for j in range(2):
                k = int(rng.choice(len(arrs), p=probs))
                a = arrs[k]
                start = int(len(a) * 0.98)
                i = rng.randint(start, len(a) - seq - 2)
                xs[j] = a[i:i + seq + 1]
            t = torch.from_numpy(xs).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(t[:, :seq], labels=t[:, 1:seq + 1], mode="full")
            tot += float(loss.detach())
    model.train()
    return tot / batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ced_16b")
    ap.add_argument("--out", default="out/ced_search")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--tokens", type=float, default=8e7)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--ckpt-dir", default="out/ced_ckpts")
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--d", type=int)
    ap.add_argument("--enc-layers", type=int)
    ap.add_argument("--dec-layers", type=int)
    ap.add_argument("--ffn", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--kv-heads", type=int)
    ap.add_argument("--enc-swa", type=int)
    ap.add_argument("--enc-pool", type=int)
    ap.add_argument("--first-swa", type=int)
    ap.add_argument("--dec-swa", type=int)
    ap.add_argument("--global-stride", type=int)
    ap.add_argument("--init-std", type=float)
    ap.add_argument("--zero-init-cross", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--out-gate", action="store_true")
    ap.add_argument("--gate-type", choices=["sigmoid", "swish"], default="sigmoid")
    ap.add_argument("--gate-bias", type=float, default=4.0)
    ap.add_argument("--data-bin", default="")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--loop-decoder", action="store_true")
    ap.add_argument("--loop-start", type=int, default=2)
    ap.add_argument("--loop-end", type=int, default=10)
    ap.add_argument("--loop-iters", type=int, default=2)
    ap.add_argument("--freeze-nonloop", action="store_true")
    args = ap.parse_args()

    if args.test:
        test_equivalence()
        return

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world > 1
    if ddp:
        nvis = torch.cuda.device_count()
        dev_idx = local if local < nvis else 0
        torch.cuda.set_device(dev_idx)
        dist.init_process_group("nccl")
        device = f"cuda:{dev_idx}"
    else:
        device = "cuda"
    is_main = rank == 0
    kw = {}
    for name, val in [("d", args.d), ("enc_layers", args.enc_layers), ("dec_layers", args.dec_layers),
                      ("ffn", args.ffn), ("n_heads", args.heads), ("n_kv", args.kv_heads),
                      ("enc_swa", args.enc_swa), ("enc_pool", args.enc_pool),
                      ("enc_first_swa", args.first_swa), ("dec_swa", args.dec_swa),
                      ("global_stride", args.global_stride), ("init_std", args.init_std)]:
        if val is not None:
            kw[name] = val
    if args.grad_ckpt:
        kw["grad_ckpt"] = True
    if args.out_gate:
        kw["out_gate"] = True
        kw["gate_type"] = args.gate_type
        kw["gate_bias"] = args.gate_bias
    if args.loop_decoder:
        kw["loop_decoder"] = True
        kw["loop_start"] = args.loop_start
        kw["loop_end"] = args.loop_end
        kw["loop_iters"] = args.loop_iters
    cfg = CEDConfig(**kw)
    if args.timing:
        args.tokens = 3 * args.bs * args.seq * args.accum
        args.eval_batches = 0
    if args.smoke:
        cfg = CEDConfig(d=256, n_heads=4, n_kv=2, ffn=1024, vocab=4096,
                        enc_layers=2, dec_layers=2, enc_swa=64, enc_pool=16,
                        enc_first_swa=1, dec_swa=64, dec_prefill=32, global_stride=32)
        args.seq = min(args.seq, 128)
        args.bs = 2
        args.accum = 1
        args.tokens = args.bs * args.seq * 20
        args.out = args.out + "_smoke"
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    model = CEDModel(cfg).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    ckpt_path = os.path.join(args.ckpt_dir, f"ckpt_{args.tag or 'arm'}.pt")
    start_step = 0
    if (not args.fresh) and os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"], strict=not (args.out_gate or args.loop_decoder))
        start_step = int(sd.get("step", 0))
        print(f"[resume] {ckpt_path} from step {start_step}", flush=True)
    elif args.init_ckpt and os.path.exists(args.init_ckpt):
        sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"], strict=not (args.out_gate or args.loop_decoder))
        start_step = 0
        print(f"[init] {args.init_ckpt} (new schedule, step=0)", flush=True)
    if args.freeze_nonloop:
        model.embed.requires_grad_(False)
        model.encoder.requires_grad_(False)
        model.enc_norm.requires_grad_(False)
        model.dec_norm.requires_grad_(False)
        model.gk.requires_grad_(False)
        model.gv.requires_grad_(False)
        if model.head is not None:
            model.head.requires_grad_(False)
        for i, layer in enumerate(model.decoder):
            if not (args.loop_decoder and cfg.loop_start <= i < cfg.loop_end):
                layer.requires_grad_(False)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[freeze] trainable {trainable/1e9:.4f}B / total {nparam/1e9:.4f}B", flush=True)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[dev_idx], find_unused_parameters=False,
            bucket_cap_mb=200, gradient_as_bucket_view=True,
            broadcast_buffers=False)
        try:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as _ddp_hooks
            model.register_comm_hook(state=None, hook=_ddp_hooks.fp16_compress_hook)
        except Exception as _e:
            print("[ddp] comm hook failed", _e, flush=True)
    if is_main:
        print(f"[model] params {nparam/1e9:.4f}B cfg={cfg} ddp={ddp} world={world}", flush=True)

    names = ["en", "zh", "code", "math"]
    weights = [6.0, 5.0, 3.0, 2.0]
    if args.smoke or args.timing:
        # 烟测/计时：随机窗口，不依赖真实数据
        def rand_batch(bs):
            x = torch.randint(1, cfg.vocab, (bs, args.seq + 1), device=device)
            return x[:, :args.seq], x[:, 1:args.seq + 1]
        data = None
    else:
        if args.data_bin:
            data = BinSingle(args.data_bin, args.seq, seed=args.seed + rank * 1000)
        else:
            data = BinMix(args.data, names, weights, args.seq, seed=args.seed + rank * 1000)
        rand_batch = None

    steps = max(1, int(args.tokens / (args.bs * args.seq * args.accum * world)))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.wd, fused=True)
    warm = max(1, int(args.warmup_frac * steps))
    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        if args.schedule == "wsd":
            flat = int(0.8 * steps)
            if s < flat:
                return args.lr
            return args.lr * max(0.1, (steps - s) / max(1, steps - flat))
        prog = (s - warm) / max(1, steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    log_path = os.path.join(args.out, f"train_{args.tag or 'arm'}.jsonl")
    model.train()
    t0 = time.time()
    tok_seen = 0
    for step in range(start_step, steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_tok = 0
        for _mi in range(args.accum):
            if args.smoke or args.timing:
                x, y = rand_batch(args.bs)
            else:
                x, y = data.batch(args.bs, device)
            # DDP: 前 accum-1 个 microstep 不 all-reduce，最后一次统一同步
            sync_ctx = model.no_sync() if (ddp and _mi < args.accum - 1) else nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, labels=y, mode="full")
                (loss / args.accum).backward()
            step_tok += args.bs * args.seq
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        tok_seen += step_tok
        if args.ckpt_every > 0 and step > 0 and step % args.ckpt_every == 0:
            if is_main:
                tmp = ckpt_path + ".tmp"
                state = model.module.state_dict() if ddp else model.state_dict()
                torch.save({"model": state, "cfg": cfg, "steps": steps, "step": step,
                            "lr": args.lr, "schedule": args.schedule, "warmup": args.warmup_frac,
                            "wd": args.wd}, tmp)
                os.replace(tmp, ckpt_path)
                print(f"[ckpt] step {step} -> {ckpt_path}", flush=True)
            if ddp:
                dist.barrier()
        if args.eval_every > 0 and step > 0 and step % args.eval_every == 0:
            if is_main:
                ev = eval_mixed(model, cfg, args.seq, device, 4, root=args.data)
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": step, "eval_loss": round(float(ev), 4)}) + "\n")
                print(json.dumps({"step": step, "eval_loss": round(float(ev), 4)}), flush=True)
            if ddp:
                dist.barrier()
        if (step % args.log_every == 0 or step == steps - 1) and is_main:
            rec = {"step": step, "steps": steps, "loss": round(float(loss.detach()), 4),
                   "lr": f"{lr:.2e}", "tok_s": round(tok_seen * world / max(1e-6, time.time() - t0), 1),
                   "elapsed_min": round((time.time() - t0) / 60, 2), "world": world}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
    if is_main:
        state = model.module.state_dict() if ddp else model.state_dict()
        torch.save({"model": state, "cfg": cfg, "steps": steps, "step": steps,
                    "lr": args.lr, "schedule": args.schedule, "warmup": args.warmup_frac,
                    "wd": args.wd}, ckpt_path)
        open(os.path.join(args.out, f"DONE_{args.tag or 'arm'}"), "w").write("done")
    eval_loss = None
    if not (args.smoke or args.timing) and args.eval_batches > 0:
        eval_loss = eval_mixed(model, cfg, args.seq, device, args.eval_batches, root=args.data)
        print(json.dumps({"eval_loss": round(eval_loss, 4)}), flush=True)
    summary = {"tag": args.tag or "arm", "lr": args.lr, "schedule": args.schedule,
               "steps": steps, "tokens": tok_seen, "eval_loss": None if eval_loss is None else round(eval_loss, 4),
               "minutes": round((time.time() - t0) / 60, 1)}
    summ_path = os.path.join(args.out, "summary.csv")
    new_file = not os.path.exists(summ_path)
    with open(summ_path, "a") as f:
        if new_file:
            f.write("tag,lr,schedule,steps,tokens,eval_loss,minutes\n")
        f.write(",".join(str(summary[k]) for k in ["tag", "lr", "schedule", "steps", "tokens", "eval_loss", "minutes"]) + "\n")
    arch = {"d": cfg.d, "enc_layers": cfg.enc_layers, "dec_layers": cfg.dec_layers,
            "ffn": cfg.ffn, "n_heads": cfg.n_heads, "n_kv": cfg.n_kv,
            "enc_swa": cfg.enc_swa, "enc_pool": cfg.enc_pool,
            "enc_first_swa": cfg.enc_first_swa, "dec_swa": cfg.dec_swa,
            "global_stride": cfg.global_stride, "zero_init_cross": cfg.zero_init_cross}
    arm = {"tag": summary["tag"], "lr": summary["lr"], "schedule": summary["schedule"],
           "warmup": args.warmup_frac, "wd": args.wd, "init_std": cfg.init_std,
           "steps": summary["steps"], "tokens": summary["tokens"],
           "eval_loss": summary["eval_loss"], "minutes": summary["minutes"], "arch": arch}
    with open(os.path.join(args.out, "arms.jsonl"), "a") as f:
        f.write(json.dumps(arm, ensure_ascii=False) + "\n")
    if is_main:
        print(json.dumps({"done": True, **summary}), flush=True)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()












