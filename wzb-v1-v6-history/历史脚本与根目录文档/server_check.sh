#!/bin/bash

echo "=========================================="
echo "  Server Environment Check Script"
echo "=========================================="
echo ""

echo "--- Python & Conda Info ---"
conda --version 2>/dev/null || echo "conda not found"
echo "Conda Environments:"
conda info --envs 2>/dev/null
echo ""

echo "--- Base Environment ---"
/REDACTED_HOME/anaconda3/bin/python3 --version
echo "PyTorch in base:"
/REDACTED_HOME/anaconda3/bin/python3 -c "import torch; print('  Version:', torch.__version__); print('  CUDA available:', torch.cuda.is_available())" 2>/dev/null || echo "  PyTorch not installed in base"
echo ""

echo "--- vllm_env Environment ---"
if [ -d "/REDACTED_HOME/anaconda3/envs/vllm_env" ]; then
    /REDACTED_HOME/anaconda3/envs/vllm_env/bin/python3 --version
    echo "PyTorch in vllm_env:"
    /REDACTED_HOME/anaconda3/envs/vllm_env/bin/python3 -c "import torch; print('  Version:', torch.__version__); print('  CUDA available:', torch.cuda.is_available()); print('  CUDA version:', torch.version.cuda)" 2>/dev/null || echo "  PyTorch not installed"
    echo "vLLM version:"
    /REDACTED_HOME/anaconda3/envs/vllm_env/bin/python3 -c "import vllm; print('  vllm version:', vllm.__version__)" 2>/dev/null || echo "  vllm not installed"
fi
echo ""

echo "--- NVIDIA GPU Info ---"
nvidia-smi 2>/dev/null || echo "nvidia-smi failed"
echo ""

echo "--- CUDA Info ---"
nvcc --version 2>/dev/null || echo "nvcc not found"
ls /dev/nvidia* 2>/dev/null || echo "No nvidia devices in /dev"
echo ""

echo "--- Key Python Packages ---"
pip3 list 2>/dev/null | grep -iE "torch|transformers|numpy|pandas|vllm"
echo ""

echo "--- Disk Usage ---"
df -h / DATA_ROOT 2>/dev/null
echo ""

echo "--- Network Interfaces ---"
ip addr show | grep "inet " | grep -v 127.0.0.1
echo ""

echo "=========================================="
echo "  Check Complete"
echo "=========================================="
