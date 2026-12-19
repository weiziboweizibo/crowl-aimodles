#!/bin/bash
set -e

echo "=========================================="
echo "  MiniMind-O Server Setup & Training"
echo "=========================================="

# Activate environment
source /REDACTED_HOME/anaconda3/bin/activate
conda activate minimind-o

echo ""
echo "[Step 1] Installing dependencies..."
pip install soundfile librosa pyarrow snac speechbrain onnxruntime funasr swanlab modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

echo ""
echo "[Step 2] Creating directories..."
mkdir -p DATA_ROOT/minimind-o/model
mkdir -p DATA_ROOT/minimind-o/out
mkdir -p DATA_ROOT/minimind-o/checkpoints

echo ""
echo "[Step 3] Downloading pre-trained models..."

# Download SenseVoiceSmall
if [ ! -d "DATA_ROOT/minimind-o/model/SenseVoiceSmall/config.yaml" ]; then
    echo "Downloading SenseVoiceSmall..."
    modelscope download --model gongjy/SenseVoiceSmall --local_dir DATA_ROOT/minimind-o/model/SenseVoiceSmall
else
    echo "SenseVoiceSmall already exists"
fi

# Download SigLIP2
if [ ! -d "DATA_ROOT/minimind-o/model/siglip2-base-p32-256-ve" ]; then
    echo "Downloading SigLIP2..."
    modelscope download --model gongjy/siglip2-base-p32-256-ve --local_dir DATA_ROOT/minimind-o/model/siglip2-base-p32-256-ve
else
    echo "SigLIP2 already exists"
fi

# Download Mimi
if [ ! -d "DATA_ROOT/minimind-o/model/mimi" ]; then
    echo "Downloading Mimi..."
    modelscope download --model gongjy/mimi --local_dir DATA_ROOT/minimind-o/model/mimi
else
    echo "Mimi already exists"
fi

# Download CAM++
if [ ! -d "DATA_ROOT/minimind-o/model/campplus" ]; then
    echo "Downloading CAM++..."
    modelscope download --model gongjy/campplus --local_dir DATA_ROOT/minimind-o/model/campplus
else
    echo "CAM++ already exists"
fi

# Download LLM weights
if [ ! -f "DATA_ROOT/minimind-o/out/llm.pth" ]; then
    echo "Downloading LLM weights..."
    modelscope download --model gongjy/minimind-3o-pytorch --local_dir DATA_ROOT/minimind-o/out
    # Rename to llm.pth if needed
    if [ ! -f "DATA_ROOT/minimind-o/out/llm.pth" ]; then
        ls DATA_ROOT/minimind-o/out/*.pth 2>/dev/null || echo "No .pth files found, checking..."
        # Try to find and rename
        find DATA_ROOT/minimind-o/out -name "*.pth" -exec cp {} DATA_ROOT/minimind-o/out/llm.pth \; 2>/dev/null || true
    fi
else
    echo "LLM weights already exist"
fi

echo ""
echo "=========================================="
echo "  Setup Complete!"
echo "=========================================="
echo ""
echo "Model structure:"
ls -lh DATA_ROOT/minimind-o/model/
echo ""
echo "Ready to train!"
