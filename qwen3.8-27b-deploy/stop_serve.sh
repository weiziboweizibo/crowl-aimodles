#!/usr/bin/env bash
# Stop the vLLM server started for MODEL_DIR. Set MODEL_DIR to match start_serve*.sh.
set -euo pipefail
MODEL_DIR="${MODEL_DIR:-/models/Qwen3.8-27B}"
pkill -f "vllm serve ${MODEL_DIR}" 2>/dev/null || true
sleep 2
echo "remaining vllm serve processes: $(pgrep -fc 'vllm serve' || true)"
