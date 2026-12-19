#!/usr/bin/env bash
# Start Qwen3.8-27B BF16 with vLLM on one GPU (override via env).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

MODEL_DIR="${MODEL_DIR:-/models/Qwen3.8-27B}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PORT="${VLLM_PORT:-8000}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
LOG_DIR="${LOG_DIR:-$HERE/logs}"
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

nohup "$VLLM_BIN" serve "$MODEL_DIR" \
  --host "$VLLM_HOST" \
  --served-model-name qwen3.8-27b \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 1 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --port "$PORT" >> "$LOG_DIR/serve_bf16.log" 2>&1 &
echo "started pid=$! (BF16, GPU=${CUDA_VISIBLE_DEVICES}, port ${PORT})"
