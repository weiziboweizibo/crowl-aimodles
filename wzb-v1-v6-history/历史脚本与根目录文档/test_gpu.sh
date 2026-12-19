#!/bin/bash

echo "=========================================="
echo "  Testing PyTorch + GPU"
echo "=========================================="

source /REDACTED_HOME/anaconda3/bin/activate
conda activate vllm_env

echo ""
echo "--- PyTorch & GPU Test ---"
python3 << 'EOF'
import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version (compiled): {torch.version.cuda}")

if torch.cuda.is_available():
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {round(torch.cuda.get_device_properties(0).total_memory/1024**3, 2)} GB")
    
    # Test tensor on GPU
    x = torch.randn(1000, 1000, device='cuda')
    y = torch.randn(1000, 1000, device='cuda')
    z = x @ y
    print(f"GPU tensor test: OK (result shape: {z.shape})")
else:
    print("WARNING: CUDA not available!")
    
print()
print("--- vLLM Test ---")
try:
    import vllm
    print(f"vLLM version: {vllm.__version__}")
except ImportError:
    print("vLLM not installed")

print()
print("--- Other Key Packages ---")
try:
    import transformers
    print(f"transformers: {transformers.__version__}")
except ImportError:
    print("transformers: not installed")
    
try:
    import numpy
    print(f"numpy: {numpy.__version__}")
except ImportError:
    print("numpy: not installed")
EOF

echo ""
echo "=========================================="
echo "  Test Complete"
echo "=========================================="
