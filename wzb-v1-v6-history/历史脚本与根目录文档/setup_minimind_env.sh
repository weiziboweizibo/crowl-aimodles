#!/bin/bash

echo "=========================================="
echo "  Creating MiniMind-O Environment"
echo "=========================================="

# Step 1: Create conda environment
echo ""
echo "[Step 1] Creating conda environment..."
conda create -n minimind-o python=3.10 -y

# Step 2: Activate
echo "[Step 2] Activating environment..."
source /REDACTED_HOME/anaconda3/bin/activate
conda activate minimind-o

# Step 3: Install PyTorch (matching CUDA 12.4 from nvcc)
echo "[Step 3] Installing PyTorch..."
pip install torch==2.4.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Step 4: Install MiniMind-O dependencies
echo "[Step 4] Installing dependencies..."
pip install transformers>=4.40.0 \
    numpy \
    pandas \
    soundfile \
    librosa \
    onnxruntime \
    accelerate \
    datasets \
    peft \
    wandb \
    modelscope \
    funasr \
    torchaudio

echo ""
echo "=========================================="
echo "  Environment Setup Complete!"
echo "=========================================="
echo ""
echo "To use it:"
echo "  conda activate minimind-o"
echo "  python -c 'import torch; print(\"CUDA:\", torch.cuda.is_available())'"
