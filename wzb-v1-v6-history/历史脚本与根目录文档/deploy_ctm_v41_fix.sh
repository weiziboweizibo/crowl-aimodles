#!/bin/bash
# =============================================================================
# Bri CTM PI A2A MOE v4.1 部署脚本
# 修复Bug: collate_fn格式匹配 + sfu_hidden拼写错误 + 后端v4.1支持
# =============================================================================

set -e

echo "=========================================="
echo "  Deploy CTM v4.1 Fixed Files"
echo "=========================================="

PROJECT_DIR="DATA_ROOT/minimind-o/minimind-o-master"
BACKEND_DIR="DATA_ROOT/minimind-o/backend"
TRAINER_DIR="${PROJECT_DIR}/trainer"
MODEL_DIR="${PROJECT_DIR}/model"

# ===== Step 1: 部署修复后的模型文件 =====
echo ""
echo "[1/5] 部署模型文件 (修复sfu_hidden拼写错误)..."
if [ -f "/tmp/model_ctm_bri_llm_omni_v41.py" ]; then
    cp /tmp/model_ctm_bri_llm_omni_v41.py ${MODEL_DIR}/model_ctm_bri_llm_omni_v41.py
    echo "  ✅ model_ctm_bri_llm_omni_v41.py 已部署"
else
    echo "  ⚠️ /tmp/model_ctm_bri_llm_omni_v41.py 不存在，跳过"
fi

# ===== Step 2: 部署修复后的训练脚本 =====
echo ""
echo "[2/5] 部署训练脚本 (修复collate_fn)..."
if [ -f "/tmp/train_sft_ctm_bri_llm_omni_v41.py" ]; then
    cp /tmp/train_sft_ctm_bri_llm_omni_v41.py ${TRAINER_DIR}/train_sft_ctm_bri_llm_omni_v41.py
    echo "  ✅ train_sft_ctm_bri_llm_omni_v41.py 已部署"
else
    echo "  ⚠️ /tmp/train_sft_ctm_bri_llm_omni_v41.py 不存在，跳过"
fi

# ===== Step 3: 部署后端 =====
echo ""
echo "[3/5] 部署后端服务 (支持CTM v4.1参数)..."
if [ -f "/tmp/server_backend_v4.py" ]; then
    cp /tmp/server_backend_v4.py ${BACKEND_DIR}/server_backend_v4.py
    echo "  ✅ server_backend_v4.py 已部署"
else
    echo "  ⚠️ /tmp/server_backend_v4.py 不存在，跳过"
fi

# ===== Step 4: 停止旧训练 =====
echo ""
echo "[4/5] 停止旧的v4.1训练进程..."
pkill -f 'train_sft_ctm_bri_llm_omni_v41' 2>/dev/null && echo "  ✅ 旧训练已停止" || echo "  ℹ️ 没有运行中的v4.1训练"
sleep 3

# ===== Step 5: 重启后端 =====
echo ""
echo "[5/5] 重启监控后端..."
systemctl restart minimind-monitor 2>/dev/null && echo "  ✅ 后端已重启" || echo "  ⚠️ systemctl不可用，尝试手动重启"

echo ""
echo "=========================================="
echo "  部署完成！"
echo "=========================================="
echo ""
echo "文件位置:"
echo "  模型: ${MODEL_DIR}/model_ctm_bri_llm_omni_v41.py"
echo "  训练: ${TRAINER_DIR}/train_sft_ctm_bri_llm_omni_v41.py"
echo "  后端: ${BACKEND_DIR}/server_backend_v4.py"
echo ""
echo "启动训练: 通过前端或API POST /api/training/start"
echo "查看日志: tail -f DATA_ROOT/minimind-o/training_bri_ctm_pi_a2a_moe.log"
echo ""