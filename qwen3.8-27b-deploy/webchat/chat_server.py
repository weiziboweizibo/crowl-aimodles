#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""极简对话网页服务：静态页 chat.html + /v1/* 反向代理到本机 vLLM（解决跨域）。

启动：python chat_server.py [--host 127.0.0.1] [--port 9002] [--upstream http://127.0.0.1:8000]

安全：默认只监听 127.0.0.1，且不提供鉴权。不要直接暴露到公网；如需跨主机
访问，请在外层加 TLS/鉴权/来源限制，并显式传入 --host。
"""
import argparse
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "chat.html")
UPSTREAM = "http://127.0.0.1:8000"
PORT = 9002


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # 关闭连接式响应，便于 SSE 流式透传

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---------- 静态页 ----------
    def do_GET(self):
        if self.path in ("/", "/index.html", "/chat.html"):
            try:
                with open(PAGE, "rb") as f:
                    body = f.read()
            except OSError as e:
                self.send_error(500, "page missing: %s" % e)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/v1/"):
            self._proxy("GET", None)
            return
        self.send_error(404, "not found")

    # ---------- 代理 POST ----------
    def do_POST(self):
        if not self.path.startswith("/v1/"):
            self.send_error(404, "not found")
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        body = self.rfile.read(n) if n else b""
        self._proxy("POST", body)

    def _proxy(self, method, body):
        url = UPSTREAM.rstrip("/") + self.path
        headers = {}
        for k in ("Content-Type", "Accept", "Authorization"):
            v = self.headers.get(k)
            if v:
                headers[k] = v
        try:
            upstream = requests.request(
                method, url, data=body, headers=headers,
                stream=True, timeout=1800,
            )
        except Exception as e:
            self.send_error(502, "upstream error: %s" % e)
            return

        self.send_response(upstream.status_code)
        ct = upstream.headers.get("Content-Type", "application/json")
        self.send_header("Content-Type", ct)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            for chunk in upstream.iter_content(chunk_size=1024):
                if chunk:
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            upstream.close()


def main():
    global UPSTREAM, PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("WEBCHAT_HOST", "127.0.0.1"),
                    help="listen address (default 127.0.0.1; this server has no authentication)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--upstream", default=UPSTREAM)
    args = ap.parse_args()
    host = args.host
    PORT = args.port
    UPSTREAM = args.upstream
    srv = ThreadingHTTPServer((host, PORT), Handler)
    print(f"[webchat] serving on {host}:{PORT} -> {UPSTREAM}  (page: {PAGE})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
