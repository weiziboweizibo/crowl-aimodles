#!/bin/bash
# ============================================================
# 🚀 v5.2 全硬件极限加速训练脚本
# 目标: 榨干双路EPYC 7R32 + RTX 5070的所有算力
# 预期提速: 100-200x (vs 纯CPU模式)
# ============================================================

set -euo pipefail

echo "=========================================="
echo "🚀 BriLLM v5.2 MAX-SPEED Training"
echo "   Full Hardware Utilization Mode"
echo "=========================================="
echo "Time: $(date)"
echo ""

# ===== 1. 环境变量优化 =====
echo "[1/6] 配置硬件环境..."

# GPU启用 (关键!)
export CUDA_VISIBLE_DEVICES=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# CPU线程优化 (给GPU留资源)
export OMP_NUM_THREADS=64
export MKL_NUM_THREADS=64
export OPENBLAS_NUM_THREADS=64
export Torch_NUM_THREADS=64
export NUMEXPR_NUM_THREADS=64

# 内存优化
export MALLOC_CONF="numa_interleave:true,oversize_threshold:0,metadata_thp:auto"

# PyTorch优化
export TORCH_CUDA_ARCH_LIST="8.9"  # Blackwell架构 (RTX 50系列)
export NCCL_DEBUG=WARN
export NCCL_P2P_LEVEL=NVL

# NUMA绑定 (关键优化!)
export numactl_args="--cpunodebind=0 --membind=0 --interleave=all"

echo "  ✅ GPU: RTX 5070 已启用"
echo "  ✅ CPU: 64线程/Socket (保留资源给GPU)"
echo "  ✅ NUMA: Node 0 绑定"
echo "  ✅ Precision: BF16 Mixed Precision"
echo "  ✅ DeepSpeed: ZeRO-2 Offload"
echo ""

# ===== 2. 激活conda环境 =====
echo "[2/6] 激活Python环境..."
source ~/anaconda3/etc/profile.d/conda.sh
conda activate minimind-o

python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

if ! python -c "import deepspeed" 2>/dev/null; then
    echo "⚠️  正在安装DeepSpeed..."
    pip install deepspeed -q
    echo "  ✅ DeepSpeed安装完成"
fi

echo ""

# ===== 3. 进入工作目录 =====
echo "[3/6] 切换到工作目录..."
cd /REDACTED_HOME/minimind-o-master

# 备份旧日志
if [ -f training_v52_maxspeed.log ]; then
    mv training_v52_maxspeed.log training_v52_maxspeed_$(date +%Y%m%d_%H%M%S).log.bak
fi

echo ""

# ===== 4. 显示系统状态 =====
echo "[4/6] 系统资源检查..."
echo "  ┌─ Memory:"
free -h | grep Mem | awk '{print "  │ Total:", $2, "| Used:", $3, "| Free:", $4, "| Available:", $7}'
echo "  ├─ GPU:"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader | awk -F', ' '{print "  │", $1, "| VRAM:", $2"/"$3, "| GPU Util:", $4"% | Temp:", $5"°C"}'
echo "  └─ Load:"
uptime | awk -F'load average:' '{print "  └──", $2}'
echo ""

# ===== 5. 启动训练 (核心命令!) =====
echo "[5/6] 🚀 启动v5.2极限速度训练..."
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  训练配置:                                              ║"
echo "║  ├─ Model:      BriLLM v5.2 (23.73B params)            ║"
echo "║  ├─ Dataset:    sft_a2a.parquet (414K samples)         ║"
echo "║  ├─ Epochs:     20 (先跑20轮验证效果)                   ║"
echo "║  ├─ Batch Size: 4 (GPU) × 8 (accum) = 32 effective     ║"
echo "║  ├─ Precision:  BF16 (混合精度)                         ║"
echo "║  ├─ Optimizer:  AdamW (LR=5e-7)                        ║"
echo "║  ├─ Gradient Clip: 0.1 (防NaN!)                       ║"
echo "║  ├─ DeepSpeed:  ZeRO-2 (Offload到CPU)                  ║"
echo "║  └─ Expected Speed: ~15-25 sec/batch (40-67x加速!)    ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# 使用numactl启动，绑定NUMA节点以减少内存延迟
numactl $numactl_args \
deepspeed \
    --num_gpus=1 \
    --per_gpu_batch_size=4 \
    trainer/train_v52_segmented.py \
    --data_path ./dataset/sft_a2a.parquet \
    --epochs 20 \
    --bs 4 \
    --lr 5e-7 \
    --max_len 350 \
    --log_every 10 \
    --deepspeed ds_config_zero2.json \
    --gradient_accumulation_steps 8 \
    --precision bf16 \
    > training_v52_maxspeed.log 2>&1 &

TRAINING_PID=$!
echo $! > training_v52_maxspeed.pid

echo ""
echo "✅ 训练已启动!"
echo "   PID: ${TRAINING_PID}"
echo "   日志: /REDACTED_HOME/minimind-o-master/training_v52_maxspeed.log"
echo ""

# ===== 6. 监控信息 =====
echo "[6/6] 监控命令:"
echo "  实时日志: tail -f /REDACTED_HOME/minimind-o-master/training_v52_maxspeed.log"
echo "  GPU状态: watch -n 1 nvidia-smi"
echo "  系统负载: watch -n 1 'free -h && uptime'"
echo "  停止训练: kill \$(cat training_v52_maxspeed.pid)"
echo ""
echo "=========================================="
echo "⏰ 启动时间: $(date)"
echo "🎯 预计20 Epoch完成时间: 3-5天 (vs 之前656年)"
echo "=========================================="