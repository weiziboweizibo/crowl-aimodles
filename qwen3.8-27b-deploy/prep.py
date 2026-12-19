#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Qwen3.8-27B 长上下文测试数据：64K / 128K / 256K 文本 + needle 版本"""
import json
import os

from transformers import AutoTokenizer

MODEL = os.environ.get("MODEL_DIR", "/models/Qwen3.8-27B")
OUT = os.environ.get("PREP_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "prep_data"))
os.makedirs(OUT, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

BASE = (
    "The CF-2B project trains a compact language model on a 32B-token corpus with a dual-GPU setup. "
    "Training uses FP8 mixed precision, a cosine learning-rate schedule, and a three-stage curriculum. "
    "The architecture combines grouped-query attention with a memory loop that compresses long contexts "
    "into a small set of learned slots. Evaluation tracks validation loss, perplexity, and long-context "
    "retrieval accuracy. Infrastructure measurements include tokens per second, step time, peak memory, "
    "and all-reduce bandwidth. Sparse attention, tapered MLP widths, and mixture-of-experts variants were "
    "tested as candidate improvements; results are recorded in the technical archive with reproducible "
    "scripts and logs. "
) * 40

base_ids = tok(BASE, add_special_tokens=False)["input_ids"]
print("base tokens:", len(base_ids))

NEEDLE = "\n\nNeedle marker: CROW-MARKER-2026. Remember it.\n\n"


def make(n_tokens, needle=False, fname=None):
    need = n_tokens
    reps = (need // len(base_ids)) + 1
    ids = (base_ids * reps)[:need]
    text = tok.decode(ids, skip_special_tokens=True)
    if needle:
        # 在 10% 位置插入 needle
        cut = len(text) // 10
        # 对齐到句子边界附近
        pos = text.rfind(". ", cut, cut + 2000)
        pos = pos + 2 if pos != -1 else cut
        text = text[:pos] + NEEDLE + text[pos:]
    path = os.path.join(OUT, fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
    print(f"{fname}: chars={len(text)} tokens={n_tok} needle={needle} size={os.path.getsize(path)/1048576:.2f} MB")
    return {"file": path, "tokens": n_tok, "chars": len(text)}


meta = {}
meta["64k"] = make(64 * 1024, False, "long_64k.txt")
meta["128k"] = make(128 * 1024, False, "long_128k.txt")
meta["256k"] = make(256 * 1024, False, "long_256k.txt")
meta["256k_needle"] = make(256 * 1024, True, "long_256k_needle.txt")
with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print("done ->", os.path.join(OUT, "meta.json"))
