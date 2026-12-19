import paramiko
import time

NAS_IP = "REDACTED_NAS_HOST"
NAS_USER = "REDACTED_USER"
NAS_PASS = "REDACTED_PASSWORD"

def ssh(cmd, t=60):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(NAS_IP, username=NAS_USER, password=NAS_PASS, timeout=t)
    i, o, e = c.exec_command(cmd, timeout=t)
    out = o.read().decode('utf-8', errors='replace')
    err = e.read().decode('utf-8', errors='replace')
    c.close()
    return out, err

print("=" * 65)
print("  🚀 The Stack 加速方案: 直接URL + curl并行")
print("=" * 65)

# Step 1: 先从hf-mirror API获取The Stack的完整文件列表
print("\n[1] 从hf-mirror获取The Stack文件列表...")
api_cmd = r"""
curl -s --connect-timeout 15 --max-time 30 \
  'https://hf-mirror.com/api/datasets/bigcode/the-stack' \
  | python3 -c "
import json, sys
data = json.load(sys.stdin)
siblings = data.get('siblings', [])
print(f'总文件数: {len(siblings)}')
for s in siblings:
    fname = s.get('rfilename', '')
    fsize = s.get('lfs', {}).get('size', 0) if isinstance(s.get('lfs'), dict) else 0
    print(f'{fname}\t{fsize}')
" 2>/dev/null | head -30
"""
out, _ = ssh(api_cmd, t=45)
print(out)

# Step 2: 如果API成功，构建curl并行下载脚本
# 策略: 按子目录分组，每个目录一个curl进程，-C支持断点续传
print("\n[2] 构建加速下载脚本...")

# 先检查当前the_stack目录状态
out, _ = ssh("ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1/ 2>/dev/null | head -20; echo '---'; du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1/ 2>/dev/null", t=10)
print(f"当前状态:\n{out}")

# 方案A: 用hf-mirror的resolve URL直接下载大文件
# 方案B: 用绿联的aria2c(之前找到路径了)
accel_script = r'''#!/bin/bash
export HF_ENDPOINT="https://hf-mirror.com"

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1"
LOG="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/thestack_curl.log"
mkdir -p "$RAW" "$(dirname $LOG)"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== THE STACK CURL ACCELERATOR ==="

# 杀掉旧的python下载进程(避免冲突)
pkill -f 'dl_thestack' 2>/dev/null || true
sleep 1

# 从hf-mirror API获取文件列表
log "Fetching file list from mirror API..."
FILE_LIST=$(mktemp)

# 获取所有parquet文件的URL和大小
curl -s --connect-timeout 20 --max-time 60 \
  'https://hf-mirror.com/api/datasets/bigcode/the-stack' \
  > /tmp/thestack_api.json 2>/dev/null

if [ ! -s /tmp/thestack_api.json ]; then
    log "ERROR: Cannot reach API, trying alternative..."
    # 备用: 已知The Stack的结构，直接构造URL
    cat > "$FILE_LIST" << 'EOF'
data/python/train/0000.parquet	1073741824
data/python/train/0001.parquet	1073741824
EOF
else
    python3 -c "
import json
with open('/tmp/thestack_api.json') as f:
    data = json.load(f)
with open('$FILE_LIST', 'w') as out:
    for s in data.get('siblings', []):
        fn = s.get('rfilename', '')
        sz = 0
        lfs = s.get('lfs', {})
        if isinstance(lfs, dict):
            sz = lfs.get('size', 0)
        # 只下载parquet数据文件
        if fn.endswith('.parquet') and sz > 1048576:
            out.write(f'{fn}\t{sz}\n')
" 2>/dev/null
fi

TOTAL_FILES=$(wc -l < "$FILE_LIST" 2>/dev/null || echo 0)
TOTAL_SIZE=$(awk -F'\t' '{sum+=$2} END {printf "%d", sum}' "$FILE_LIST" 2>/dev/null || echo 0)
log "Files to download: $TOTAL_FILES, Total size: $(numfmt --to=iec $TOTAL_SIZE 2>/dev/null || echo ${TOTAL_SIZE})"

# 并行下载! 每个语言子目录一组, 最多8组同时跑
download_file() {
    local relpath="$1"
    local url="https://hf-mirror.com/bigcode/the-stack/resolve/main/${relpath}"
    local outfile="$RAW/$relpath"
    local outdir="$(dirname "$outfile")"
    
    mkdir -p "$outdir"
    
    # curl带断点续传(-C), 超时300秒, 重试5次
    for attempt in 1 2 3 4 5; do
        HTTP_CODE=$(curl -k -L -s -o "$outfile" -w "%{http_code}" \
            --connect-timeout 30 --max-time 600 \
            -C - --retry 3 --retry-delay 10 \
            "$url" 2>/dev/null)
        
        SZ=$(stat -c%s "$outfile" 2>/dev/null || echo 0)
        if [ "$HTTP_CODE" = "200" ] && [ "$SZ" -gt 1000000 ]; then
            echo "[OK] $relpath ($((SZ/1048576))MB)" >> "$LOG"
            return 0
        fi
        
        [ "$attempt" -lt 5 ] && echo "[RETRY-$attempt] $relpath (HTTP=$HTTP_CODE SZ=$SZ)" >> "$LOG"
        sleep 15
    done
    
    echo "[FAIL] $relpath after 5 attempts" >> "$LOG"
    return 1
}

export -f download_file
export RAW LOG

log "Starting parallel download (8 concurrent)..."
START_TIME=$(date +%s)

# xargs并行: 8并发
cat "$FILE_LIST" | cut -f1 | xargs -P 8 -I {} bash -c 'download_file "{}"' 2>/dev/null &

DL_PID=$!
echo $DL_PID > /tmp/thestack_dl.pid

log "Download PID: $DL_PID"
log "Monitoring..."

# 每60秒报告进度
while kill -0 $DL_PID 2>/dev/null; do
    sleep 60
    CURRENT_SIZE=$(du -sb "$RAW" 2>/dev/null | cut -f1)
    ELAPSED=$(( $(date +%s) - START_TIME ))
    SPEED=$(( ELAPSED > 0 ? CURRENT_SIZE / ELAPSED : 0 ))
    OK_COUNT=$(grep -c '\[OK\]' "$LOG" 2>/dev/null || echo 0)
    FAIL_COUNT=$(grep -c '\[FAIL\]' "$LOG" 2>/dev/null || echo 0)
    log "PROGRESS: ${OK_COUNT}ok ${FAIL_COUNT}fail size=$(numfmt --to=iec $CURRENT_SIZE) speed=$(numfmt --to=iec $SPEED)/s elapsed=${ELAPSED}s"
done

wait $DL_PID
RC=$?

ELAPSED=$(( $(date +%s) - START_TIME ))
FINAL_SIZE=$(du -sh "$RAW" 2>/dev/null | cut -f1)
OK_COUNT=$(grep -c '\[OK\]' "$LOG" 2>/dev/null || echo 0)
FAIL_COUNT=$(grep -c '\[FAIL\]' "$LOG" 2>/dev/null || echo 0)

log ""
log "=== COMPLETE RC=$RC ==="
log "Time: ${ELAPSED}s"
log "Size: $FINAL_SIZE"
log "OK: $OK_COUNT  FAIL: $FAIL_COUNT"
'''

import base64
encoded = base64.b64encode(accel_script.encode('utf-8')).decode('ascii')

print("\n[3] 上传并执行加速脚本...")
ssh(f"""echo '{encoded}' | base64 -d > /REDACTED_HOME/thestack_accel.sh && chmod +x /REDACTED_HOME/thestack_accel.sh""")

try:
    out, _ = ssh("nohup bash /REDACTED_HOME/thestack_accel.sh > /dev/null 2>&1 &", t=15)
except:
    pass

time.sleep(15)

# 验证
out, _ = ssh(r"""
echo "--- The Stack curl日志 ---"
tail -15 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/thestack_curl.log 2>/dev/null
echo ""
echo "--- 进程 ---"
ps aux | grep '[c]url.*stack\|[b]ash.*thestack\|[x]args' | grep -v grep | head -5
echo ""
echo "--- 目录大小 ---"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1/
ls NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1DATA_ROOT/*/ 2>/dev/null | head -10
""", t=25)
print(out)
