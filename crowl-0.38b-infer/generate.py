#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate.py — CF (CrowL-Fusion) 主干模型推理脚本

这是一个**基座语言模型**（在 cosmopedia 合成教科书语料上预训练），
能力是「文本续写」，不是对话模型，没有 chat template。

用法：
  # 文本续写
  python generate.py --prompt "In this chapter" --max-new 120

  # 多轮/多提示
  python generate.py --prompt "人工智能" "The history of" --max-new 100

  # 在任意文本上算 loss / ppl（衡量模型对该文本的拟合程度）
  python generate.py --ppl-file mytext.txt

  # 指定设备
  python generate.py --prompt "Once upon" --device cpu
"""
import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cf_model import load_cf_model, build_window_mask, KVCache  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(HERE, "ckpt_cf_infer.pt")
DEFAULT_TOK = os.path.join(HERE, "tokenizer_192k.json")


def load_tokenizer(path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        if path and os.path.exists(path):
            raise SystemExit(
                "缺少 tokenizers 库：pip install tokenizers\n"
                "（也可用 --ids 直接传 token id，跳过 tokenizer）"
            )
        return None
    if not os.path.exists(path):
        raise SystemExit(f"tokenizer 文件不存在: {path}")
    return Tokenizer.from_file(path)


@torch.no_grad()
def generate(model, cfg, tok, prompt_ids, max_new=100, temp=0.9, topk=50,
             device="cuda", seed=None, stream=True):
    """自回归续写（KV 缓存）。prompt_ids: List[int]。返回 List[int]（含 prompt）。

    不做 KV 缓存时会每步重算整段上下文：速度随长度线性下降，且每步张量形状都变，
    PyTorch 的显存池会一路膨胀（实测 600 步就从 2.5GB 涨到 17GB，Windows 下还会
    转成几十 GB 的内存占用）。这里用固定形状的缓存把两个问题一起解决。
    """
    if seed is not None:
        torch.manual_seed(seed)

    ctx = int(cfg.seq_len)
    ids = list(prompt_ids) or [2]
    if len(ids) + max_new > ctx:
        ids = ids[max(0, len(ids) + max_new - ctx):]
    on_cuda = (device == "cuda")
    cache = KVCache(cfg, len(ids) + max_new, device,
                    torch.bfloat16 if on_cuda else torch.float32)

    out = list(ids)
    cur = torch.tensor([ids], dtype=torch.long, device=device)
    off = 0
    try:
        for _ in range(max_new):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=on_cuda):
                logits = model.forward_cached(cur, cache, off)
                off += cur.shape[1]
                lg = logits[0, -1].float() / max(1e-6, temp)
                if topk and topk > 0:
                    v, _ = torch.topk(lg, min(topk, lg.numel()))
                    lg[lg < v[-1]] = -float("inf")
                p = F.softmax(lg, dim=-1)
                nxt = int(torch.multinomial(p, 1).item())
            del logits
            out.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
            if stream and tok is not None:
                # 流式打印新增片段（增量 decode）
                piece = tok.decode([nxt])
                print(piece, end="", flush=True)
    finally:
        cache = None
        if on_cuda:
            torch.cuda.empty_cache()
    if stream:
        print()
    return out


@torch.no_grad()
def perplexity(model, cfg, tok, text, seq=1024, device="cuda"):
    """在给定文本上计算 loss / ppl（非重叠滑窗）。"""
    ids = tok.encode(text).ids
    if len(ids) < seq + 1:
        raise SystemExit(f"文本过短：{len(ids)} tokens，需 > {seq}")
    k = len(ids) // (seq + 1)
    arr = torch.tensor(ids[: k * (seq + 1)], dtype=torch.long, device=device).view(k, seq + 1)
    # 段长不超过窗口时滑窗遮罩与因果遮罩等价，传 None 走 flash 内核，不物化 [T,T]
    wm = (None if seq <= cfg.window
          else build_window_mask(seq, cfg.window, torch.device(device)))
    tot = 0.0
    try:
        for i in range(k):
            x = arr[i, :-1].unsqueeze(0)
            y = arr[i, 1:].unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, loss = model(x, y, wm)
            tot += float(loss.item())
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()
    m = tot / k
    return m, math.exp(min(20, m)), len(ids)


def main():
    ap = argparse.ArgumentParser(description="CF 主干模型推理")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="ckpt 路径")
    ap.add_argument("--tokenizer", default=DEFAULT_TOK, help="tokenizer JSON 路径")
    ap.add_argument("--prompt", nargs="*", default=None, help="一个或多个提示文本")
    ap.add_argument("--max-new", type=int, default=120, help="续写 token 数")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None, help="cuda / cpu，默认自动")
    ap.add_argument("--ppl-file", default=None, help="对该文本文件计算 loss/ppl")
    ap.add_argument("--ppl-seq", type=int, default=1024)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"ckpt 不存在: {args.ckpt}")

    print(f"[load] ckpt={args.ckpt}", flush=True)
    model, cfg, meta = load_cf_model(args.ckpt, device=device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[model] params={nparam/1e6:.1f}M  equiv_depth={cfg.equiv_depth}  "
          f"vocab={cfg.vocab}  seq={cfg.seq_len}  window={cfg.window}  loop={cfg.loop_iters}"
          f"  device={device}", flush=True)
    if meta:
        print(f"[meta] {meta}", flush=True)

    tok = load_tokenizer(args.tokenizer)
    if tok is not None:
        print(f"[tok] vocab={tok.get_vocab_size()}", flush=True)

    if args.ppl_file:
        if tok is None:
            raise SystemExit("算 ppl 需要 tokenizer")
        text = open(args.ppl_file, encoding="utf-8", errors="ignore").read()
        loss, ppl, ntok = perplexity(model, cfg, tok, text,
                                    seq=args.ppl_seq, device=device)
        print(f"[ppl] {args.ppl_file}: {ntok} tokens → loss={loss:.4f} ppl={ppl:.3f}")
        return

    prompts = args.prompt if args.prompt else ["In this chapter"]
    if tok is None:
        raise SystemExit("续写需要 tokenizer 或改用 --ppl-file")
    for pr in prompts:
        ids = tok.encode(pr).ids
        print(f"\n--- prompt={pr!r}  (temp={args.temp} topk={args.topk}) ---")
        print(pr, end="", flush=True)
        generate(model, cfg, tok, ids, max_new=args.max_new,
                 temp=args.temp, topk=args.topk, device=device, seed=args.seed)


if __name__ == "__main__":
    main()
