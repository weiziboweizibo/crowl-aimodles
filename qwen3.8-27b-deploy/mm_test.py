#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3.8-27B 多模态测试：本地图片 -> base64 data URI -> vLLM chat/completions"""
import base64
import json
import os
import sys
import time

import requests

URL = "http://127.0.0.1:8000"
MODEL = os.environ.get("MODEL_NAME", "qwen3.8-27b-fp8")


def ask_image(img_path, question, max_tokens=256, thinking=False):
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    mime = "image/png" if img_path.lower().endswith(".png") else "image/jpeg"
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": question},
        ],
    }]
    payload = {
        "model": MODEL, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": thinking},
    }
    t0 = time.time()
    r = requests.post(URL + "/v1/chat/completions", json=payload, timeout=600)
    dt = time.time() - t0
    if r.status_code != 200:
        return {"ok": False, "status": r.status_code, "err": r.text[:400], "latency_s": round(dt, 2)}
    obj = r.json()
    msg = obj["choices"][0]["message"]
    return {
        "ok": True,
        "latency_s": round(dt, 2),
        "usage": obj.get("usage"),
        "answer": (msg.get("content") or "").strip()[:800],
        "reasoning": (msg.get("reasoning_content") or "")[:200],
        "image_bytes": len(base64.b64decode(b64)),
    }


if __name__ == "__main__":
    img = sys.argv[1] if len(sys.argv) > 1 else "./overview.png"
    q = sys.argv[2] if len(sys.argv) > 2 else "请描述这张图片：它展示的是什么系统？图里有哪些主要模块和数据？"
    out = ask_image(img, q)
    print(json.dumps(out, ensure_ascii=False, indent=2))

