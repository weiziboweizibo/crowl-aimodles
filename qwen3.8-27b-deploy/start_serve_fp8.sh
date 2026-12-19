#!/usr/bin/env bash
# Start the official FP8 Qwen3.8-27B package with vLLM: MTP speculative decode,
# up to 8 concurrent sequences, up to 4 images per prompt (override via env).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

MODEL_DIR="${MODEL_DIR:-/models/Qwen3.8-27B-FP8}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PORT="${VLLM_PORT:-8000}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
LOG_DIR="${LOG_DIR:-$HERE/logs}"
mkdir -p "$LOG_DIR"

# optional: stop a previously started server whose command line matches MODEL_DIR
MODEL_DIR="$MODEL_DIR" bash "$HERE/stop_serve.sh" || true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

nohup "$VLLM_BIN" serve "$MODEL_DIR" \
  --host "$VLLM_HOST" \
  --served-model-name qwen3.8-27b-fp8 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --port "$PORT" >> "$LOG_DIR/serve_fp8_mtp.log" 2>&1 &
echo "started pid=$! (FP8, MTP, seqs=8, images<=4, GPU=${CUDA_VISIBLE_DEVICES}, port ${PORT})"
