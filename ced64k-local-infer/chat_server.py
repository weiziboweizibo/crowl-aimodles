#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local CED64K chat server (single GPU, full recompute, no KV cache)."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ced_train import CEDConfig, CEDModel, rope_cache
import __main__
__main__.CEDConfig = CEDConfig
__main__.CEDModel = CEDModel

MODEL = os.environ.get(
    "CED_MODEL",
    str(ROOT / "models" / "ced64k" / "ckpt_long64k_600m_step2000.pt"),
)
TOK_PATH = os.environ.get(
    "CED_TOKENIZER",
    str(ROOT / "models" / "ced64k" / "tokenizer_192k.json"),
)
MAX_CTX = 1024
MAX_NEW = 48
DEV = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[load] {MODEL}", flush=True)
ck = torch.load(MODEL, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
model = CEDModel(cfg)
model.load_state_dict(ck["model"], strict=False)
model = model.to(DEV, dtype=torch.bfloat16).eval()
for p in model.parameters():
    p.requires_grad_(False)
TOK = Tokenizer.from_file(TOK_PATH)
W = model.embed.weight
lock = threading.Lock()
print(f"[ready] {DEV} params={sum(p.numel() for p in model.parameters())/1e9:.3f}B", flush=True)


@torch.inference_mode()
def next_logits(ids):
    T = ids.shape[1]
    cos, sin = rope_cache(T, cfg.hd, cfg.rope_base, DEV)
    cos, sin = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
    gk, gv = model.encode(ids, cos, sin)
    h, _ = model.decode(ids, gk, gv, cos, sin, "full")
    lg = h[:, -1:] @ W.T
    return lg[0].float()


def generate(prompt, max_new=MAX_NEW, temp=0.8, top_p=0.9):
    ids = TOK.encode(prompt).ids[-MAX_CTX:]
    if not ids:
        ids = [TOK.token_to_id("<unk>") or 0]
    # CED global KV requires at least one 256-token block
    if len(ids) < 256:
        ids = [0] * (256 - len(ids)) + ids
    out = []
    t0 = time.time()
    for _ in range(max_new):
        x = torch.tensor([ids], device=DEV, dtype=torch.long)
        lg = next_logits(x)
        if temp <= 0.01:
            nxt = int(torch.argmax(lg))
        else:
            probs = torch.softmax(lg / temp, dim=-1)
            vals, idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(vals, dim=-1)
            keep = cum <= top_p
            keep[0] = True
            vals = vals[keep]
            idx = idx[keep]
            vals = vals / vals.sum()
            nxt = int(idx[torch.multinomial(vals, 1)])
        ids.append(nxt)
        out.append(nxt)
        text = TOK.decode(out)
        if "\n用户:" in text or "\nUser:" in text or text.count("\n") >= 6:
            break
    text = TOK.decode(out).strip()
    return {"text": text, "new_tokens": len(out), "seconds": round(time.time() - t0, 2)}


def build_prompt(messages):
    lines = ["你是一个有帮助的中文助手。回答简洁。" ]
    for m in messages[-6:]:
        role = "用户" if m.get("role") == "user" else "助手"
        lines.append(f"{role}: {m.get('content','')}")
    lines.append("助手:")
    return "\n".join(lines)


HTML = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CED64K 本地对话</title>
<style>
:root{--blue:#0284c7;--ink:#0f172a;--muted:#64748b;--line:#e2e8f0}
*{box-sizing:border-box} body{margin:0;background:#f6fbff;color:var(--ink);font-family:"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:24px 18px 90px}
h1{font-size:22px;margin:0 0 4px} .sub{color:var(--muted);font-size:12px;margin-bottom:14px}
#log{background:#fff;border:1px solid var(--line);border-radius:16px;padding:16px;min-height:420px;max-height:65vh;overflow:auto}
.msg{margin:10px 0;display:flex} .msg.user{justify-content:flex-end}
.bubble{max-width:82%;padding:10px 13px;border-radius:14px;line-height:1.65;white-space:pre-wrap;font-size:14px}
.user .bubble{background:#e0f2fe;border:1px solid #bae6fd} .bot .bubble{background:#f8fafc;border:1px solid var(--line)}
.bar{position:fixed;left:0;right:0;bottom:0;background:rgba(255,255,255,.95);border-top:1px solid var(--line)}
.barin{max-width:900px;margin:0 auto;padding:10px 18px;display:flex;gap:8px}
textarea{flex:1;height:44px;resize:none;border:1px solid #cbd5e1;border-radius:12px;padding:10px 12px;font:inherit}
button{width:86px;border:0;border-radius:12px;background:var(--blue);color:#fff;font-weight:600;cursor:pointer}
button:disabled{opacity:.5} .hint{color:var(--muted);font-size:11px;margin-top:6px}
</style></head><body><div class="wrap">
<h1>CED64K 本地对话</h1>
<div class="sub">1.2B · local RTX 4060 · 4K 以内上下文 · 基础模型，不保证指令遵循</div>
<div id="log"><div class="msg bot"><div class="bubble">你好，我是本地 CED64K。输入内容开始对话。</div></div></div>
<div class="hint" id="hint"></div>
</div>
<div class="bar"><div class="barin">
<textarea id="q" placeholder="输入消息，Enter 发送，Shift+Enter 换行"></textarea>
<button id="send">发送</button>
</div></div>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),send=document.getElementById('send'),hint=document.getElementById('hint');
let msgs=[];
function add(role,text){const d=document.createElement('div');d.className='msg '+role;const b=document.createElement('div');b.className='bubble';b.textContent=text;d.appendChild(b);log.appendChild(d);log.scrollTop=log.scrollHeight;return b;}
async function go(){const text=q.value.trim();if(!text)return;q.value='';add('user',text);msgs.push({role:'user',content:text});send.disabled=true;const b=add('bot','生成中…');hint.textContent='CED64K 本地推理中，首次会更慢';const t=Date.now();
try{const r=await fetch('/api/chat',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({messages:msgs})});const j=await r.json();if(j.error){b.textContent='错误: '+j.error;}else{b.textContent=j.text||'(空)';msgs.push({role:'assistant',content:j.text||''});hint.textContent=`${j.new_tokens} tokens · ${j.seconds}s · ${((Date.now()-t)/1000).toFixed(1)}s 总耗时`;}}
catch(e){b.textContent='请求失败: '+e;}finally{send.disabled=false;q.focus();}}
send.onclick=go;q.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();go();}});
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("content-type", ctype + "; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            b = HTML.encode()
            self._send(200, b, "text/html")
        elif self.path == "/api/health":
            self._send(200, json.dumps({"ok": True, "device": DEV}).encode())
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path not in ("/api/chat", "/api/complete"):
            return self._send(404, b"not found", "text/plain")
        try:
            n = int(self.headers.get("content-length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            with lock:
                if self.path == "/api/complete":
                    out = generate(req.get("prompt", ""),
                                   max_new=int(req.get("max_new", 64)),
                                   temp=float(req.get("temp", 0.3)),
                                   top_p=float(req.get("top_p", 0.9)))
                else:
                    messages = req.get("messages", [])
                    prompt = build_prompt(messages)
                    out = generate(prompt)
            self._send(200, json.dumps(out, ensure_ascii=False).encode())
        except Exception as e:
            self._send(500, json.dumps({"error": repr(e)}, ensure_ascii=False).encode())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    print(f"[serve] http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
