#!/usr/bin/env bash
# Start the local chat web UI on 127.0.0.1 by default. It proxies /v1/* to vLLM.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

PY="${PYTHON_BIN:-python3}"
HOST="${WEBCHAT_HOST:-127.0.0.1}"
PORT="${WEBCHAT_PORT:-9002}"
UPSTREAM="${VLLM_URL:-http://127.0.0.1:8000}"
LOG_DIR="${LOG_DIR:-$HERE/logs}"
mkdir -p "$LOG_DIR"

# best-effort stop of an older instance from this same directory
pkill -f "${HERE}/chat_server.py" 2>/dev/null || true
sleep 1

nohup "$PY" chat_server.py --host "$HOST" --port "$PORT" --upstream "$UPSTREAM" \
  >> "$LOG_DIR/webchat.log" 2>&1 &
echo "webchat started on http://${HOST}:${PORT} -> ${UPSTREAM}"
