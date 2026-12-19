#!/bin/bash
set -e

echo "=========================================="
echo "  Verifying PyTorch GPU Setup"
echo "=========================================="

source /REDACTED_HOME/anaconda3/bin/activate
conda activate minimind-o

python3 << 'EOF'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {round(torch.cuda.get_device_properties(0).total_memory/1024**3, 2)} GB")
    print("GPU Test: OK")
else:
    print("ERROR: GPU not available!")
EOF
