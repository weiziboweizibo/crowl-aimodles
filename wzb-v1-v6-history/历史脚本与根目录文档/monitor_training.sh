#!/bin/bash
set -e

echo "=========================================="
echo "  MiniMind-O Training Monitor"
echo "=========================================="
echo ""

# Show GPU status
echo "--- GPU Status ---"
ssh REDACTED_USER@REDACTED_REMOTE_HOST "nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader"
echo ""

# Show training progress
echo "--- Training Progress ---"
ssh REDACTED_USER@REDACTED_REMOTE_HOST "tail -20 DATA_ROOT/minimind-o/training_t2a.log"
echo ""

# Show process status
echo "--- Process Status ---"
ssh REDACTED_USER@REDACTED_REMOTE_HOST "ps aux | grep torchrun | grep -v grep | awk '{print \"PID: \" \$2 \", CPU: \" \$3\"%, Memory: \" \$4\"%\", Time: \" \$10}'"
echo ""

# Show saved checkpoints
echo "--- Checkpoints ---"
ssh REDACTED_USER@REDACTED_REMOTE_HOST "ls -lh DATA_ROOT/minimind-o/minimind-o-master/out/*.pth 2>/dev/null || echo 'No checkpoints yet'"
echo ""

echo "=========================================="
echo "  To follow live logs:"
echo "  ssh REDACTED_USER@REDACTED_REMOTE_HOST 'tail -f DATA_ROOT/minimind-o/training_t2a.log'"
echo "=========================================="
