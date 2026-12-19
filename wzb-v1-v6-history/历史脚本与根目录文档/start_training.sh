#!/bin/bash
set -e

echo "=========================================="
echo "  Starting MiniMind-O Training on Server"
echo "  Dataset: T2A Mini"
echo "=========================================="

source /REDACTED_HOME/anaconda3/bin/activate
conda activate minimind-o

# Navigate to training directory
cd DATA_ROOT/minimind-o/minimind-o-master/trainer

# Start T2A training with optimized parameters for RTX 5070 (11.49GB)
echo ""
echo "[Starting T2A Mini Training]"
echo ""

# Remove --use_wandb flag since we don't have API key configured
torchrun --master_port 29560 --nproc_per_node 1 train_sft_omni.py \
    --learning_rate 5e-4 \
    --data_path ../dataset/sft_t2a_mini.parquet \
    --epochs 1 \
    --batch_size 16 \
    --from_weight DATA_ROOT/minimind-o/out/llm_768.pth \
    --save_weight sft_t2a_mini \
    --max_seq_len 512 \
    --audio_encoder_dir DATA_ROOT/minimind-o/model/SenseVoiceSmall \
    --vision_dir DATA_ROOT/minimind-o/model/siglip2-base-p32-256-ve \
    --hidden_size 768 \
    --num_hidden_layers 8 \
    --accumulation_steps 2 \
    --log_interval 50 \
    --save_interval 100 \
    --use_compile 0
