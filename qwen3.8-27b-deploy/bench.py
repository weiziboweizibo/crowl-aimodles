#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3.8-27B 单卡吞吐测试：vLLM OpenAI 兼容接口（流式），测 TTFT / prefill tok/s / decode tok/s"""
import json
import os
import sys
import time

import requests

URL = "http://127.0.0.1:8000"
MODEL = os.environ.get("MODEL_NAME", "qwen3.8-27b-fp8")


def read_prompt(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def run_completion(prompt, max_tokens=64, timeout=1800):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.time()
    ttft = None
    text = []
    usage = None
    first = True
    r = requests.post(URL + "/v1/completions", json=payload, stream=True, timeout=timeout)
    r.raise_for_status()
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        ch = obj.get("choices") or []
        if ch:
            piece = ch[0].get("text") or ""
            if piece:
                if first:
                    ttft = time.time() - t0
                    first = False
                text.append(piece)
    total = time.time() - t0
    out = "".join(text)
    prompt_tokens = (usage or {}).get("prompt_tokens")
    comp_tokens = (usage or {}).get("completion_tokens")
    res = {
        "prompt_chars": len(prompt),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft, 3) if ttft else None,
        "total_s": round(total, 3),
        "prefill_tok_s": round(prompt_tokens / ttft, 1) if ttft and prompt_tokens else None,
        "decode_tok_s": round((comp_tokens - 1) / (total - ttft), 2) if ttft and comp_tokens and total > ttft else None,
        "sample": out[:120].replace("\n", " "),
    }
    return res


def run_chat_needle(prompt_question, context_text, max_tokens=64, timeout=1800):
    """长上下文 + needle：context 作为 user 消息正文，问题在末尾"""
    messages = [{"role": "user", "content": context_text + "\n\nQuestion: " + prompt_question}]
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    ttft = None
    text = []
    usage = None
    first = True
    r = requests.post(URL + "/v1/chat/completions", json=payload, stream=True, timeout=timeout)
    r.raise_for_status()
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        ch = obj.get("choices") or []
        if ch:
            piece = (ch[0].get("delta") or {}).get("content") or ""
            if piece:
                if first:
                    ttft = time.time() - t0
                    first = False
                text.append(piece)
    total = time.time() - t0
    out = "".join(text)
    return {
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "ttft_s": round(ttft, 3) if ttft else None,
        "total_s": round(total, 3),
        "prefill_tok_s": round(((usage or {}).get("prompt_tokens") or 0) / ttft, 1) if ttft else None,
        "decode_tok_s": round(((usage or {}).get("completion_tokens") or 1) / (total - ttft), 2) if ttft else None,
        "answer": out.strip()[:300],
    }


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "completion":
        path = sys.argv[2]
        max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 64
        print(json.dumps(run_completion(read_prompt(path), max_tokens), ensure_ascii=False, indent=2))
    elif mode == "needle":
        path = sys.argv[2]
    q = sys.argv[3] if len(sys.argv) > 3 else "What is the needle marker? Answer with the exact marker only."
        print(json.dumps(run_chat_needle(q, read_prompt(path)), ensure_ascii=False, indent=2))
    elif mode == "health":
        print(requests.get(URL + "/v1/models", timeout=30).text)
