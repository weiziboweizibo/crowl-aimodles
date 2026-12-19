#!/bin/bash
# BriLLM v5.2 Data-Driven Training Script with Log Redirection
# Usage: ./train_v52_logged.sh [options]

# 获取时间戳用于日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="/REDACTED_HOME/minimind-o-master/logs"
LOG_FILE="${LOG_DIR}/train_v52_${TIMESTAMP}.log"
ERR_FILE="${LOG_DIR}/train_v52_${TIMESTAMP}_err.log"
PID_FILE="/REDACTED_HOME/minimind-o-master/training_v52.pid"

# 创建日志目录
mkdir -p ${LOG_DIR}

# 训练参数
DATA_PATH="./dataset/sft_a2a.parquet"
EPOCHS=100
BATCH_SIZE=2
LEARNING_RATE=1e-6
MAX_SEQ_LEN=350

echo "=========================================="
echo " BriLLM v5.2 Training Launcher"
echo "=========================================="
echo " Timestamp: ${TIMESTAMP}"
echo " Log File: ${LOG_FILE}"
echo " Error File: ${ERR_FILE}"
echo "=========================================="
echo " Parameters:"
echo "   Data: ${DATA_PATH}"
echo "   Epochs: ${EPOCHS}"
echo "   Batch Size: ${BATCH_SIZE}"
echo "   Learning Rate: ${LEARNING_RATE}"
echo "   Max Seq Len: ${MAX_SEQ_LEN}"
echo "=========================================="

# 激活conda环境
source ~/anaconda3/etc/profile.d/conda.sh
conda activate minimind-o

cd ~/minimind-o-master

# 记录启动信息
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting v5.2 training..." >> ${LOG_FILE}
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Command: python trainer/train_v52_segmented.py --data_path ${DATA_PATH} --epochs ${EPOCHS} --bs ${BATCH_SIZE} --lr ${LEARNING_RATE} --max_len ${MAX_SEQ_LEN}" >> ${LOG_FILE}
echo "[$(date '+%Y-%m-%d %H:%M:%S')] PID: $$" >> ${LOG_FILE}

# 保存PID
echo $$ > ${PID_FILE}

# 启动训练并将输出重定向到日志文件
python trainer/train_v52_segmented.py \
    --data_path ${DATA_PATH} \
    --epochs ${EPOCHS} \
    --bs ${BATCH_SIZE} \
    --lr ${LEARNING_RATE} \
    --max_len ${MAX_SEQ_LEN} \
    2>&1 | tee -a ${LOG_FILE}

# 训练结束后清理
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training completed" >> ${LOG_FILE}
rm -f ${PID_FILE}