import paramiko
import base64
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

LOGDIR = "NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"
RAW_STACK = "NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1"

print("=== The Stack v2: 6828文件 curl并行下载 ===\n")

# 先获取完整文件列表并写入NAS本地文件
print("[1] 获取6828个文件列表...")
out, _ = ssh(r"""
curl -s --connect-timeout 20 --max-time 60 \
  'https://hf-mirror.com/api/datasets/bigcode/the-stack' \
  | python3 -c "
import json, sys
data = json.load(sys.stdin)
siblings = data.get('siblings', [])
parquets = [s.get('rfilename','') for s in siblings if s.get('rfilename','').endswith('.parquet')]
print(f'Parquet files: {len(parquets)}')
for f in parquets:
    print(f)
" > /tmp/thestack_files.txt 2>/dev/null

TOTAL=$(wc -l < /tmp/thestack_files.txt 2>/dev/null || echo 0)
echo "Total: $TOTAL files"
head -5 /tmp/thestack_files.txt
echo "..."
tail -3 /tmp/thestack_files.txt
""", t=70)
print(out)

# 构建真正的并行下载脚本(不按大小过滤)
script = r'''#!/bin/bash
export HF_ENDPOINT="https://hf-mirror.com"

RAW="''' + RAW_STACK + r'''"
LOG="''' + LOGDIR + r'''/thestack_curl_v2.log"
FILE_LIST="/tmp/thestack_files.txt"
mkdir -p "$RAW" "$(dirname $LOG)"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== THE STACK ACCELERATOR v2 (curl parallel) ==="

pkill -f 'dl_thestack\|thestack_accel' 2>/dev/null || true
sleep 1

TOTAL=$(wc -l < "$FILE_LIST" 2>/dev/null || echo 0)
log "Target: $TOTAL parquet files"

download_one() {
    local relpath="$1"
    local url="https://hf-mirror.com/bigcode/the-stack/resolve/main/${relpath}"
    local outfile="$RAW/$relpath"
    local outdir="$(dirname "$outfile")"
    
    mkdir -p "$outdir"
    
    # curl with resume (-C), 10min timeout per file, 5 retries
    HTTP_CODE=$(curl -k -L -s -o "$outfile" -w "%{http_code}" \
        --connect-timeout 30 --max-time 600 \
        -C - --retry 5 --retry-delay 15 \
        --speed-limit 1000 \
        "$url" 2>/dev/null)
    
    SZ=$(stat -c%s "$outfile" 2>/dev/null || echo 0)
    if [ "$HTTP_CODE" = "200" ] && [ "$SZ" -gt 10000 ]; then
        echo "[OK] $relpath $(($SZ/1048576))MB"
    else
        echo "[FAIL] $relpath HTTP=$HTTP_CODE SZ=$SZ"
        rm -f "$outfile"
    fi
}
export -f download_one
export RAW

START_TIME=$(date +%s)

log "Starting xargs -P 8 parallel download..."
cat "$FILE_LIST" | xargs -P 8 -I {} bash -c 'download_one "{}"' >> "$LOG" 2>&1 &

XPID=$!
log "xargs PID: $XPID"

# 监控循环: 每30秒报告
while kill -0 $XPID 2>/dev/null; do
    sleep 30
    CUR_SIZE=$(du -sb "$RAW" 2>/dev/null | cut -f1 || echo 0)
    OK=$(grep -c '\[OK\]' "$LOG" 2>/dev/null || echo 0)
    FAIL=$(grep -c '\[FAIL\]' "$LOG" 2>/dev/null || echo 0)
    ELAPSED=$(( $(date +%s) - START_TIME ))
    SPD=$(( ELAPSED > 0 ? CUR_SIZE / ELAPSED : 0 ))
    log "PROGRESS: ${OK}/${TOTAL} ok ${FAIL} fail size=$(numfmt --to=iec $CUR_SIZE 2>/dev/null) spd=$(numfmt --to=iec $SPD 2>/dev/null)/s"
done

wait $XPID 2>/dev/null
ELAPSED=$(( $(date +%s) - START_TIME ))
FINAL=$(du -sh "$RAW" 2>/dev/null | cut -f1)
OK=$(grep -c '\[OK\]' "$LOG" 2>/dev/null || echo 0)
FAIL=$(grep -c '\[FAIL\]' "$LOG" 2>/dev/null || echo 0)

log ""
log "=== DONE in ${ELAPSED}s ==="
log "Final size: $FINAL"
log "Results: $OK ok / $FAIL fail"
'''

encoded = base64.b64encode(script.encode('utf-8')).decode('ascii')
ssh(f"""echo '{encoded}' | base64 -d > /REDACTED_HOME/ts_v2.sh && chmod +x /REDACTED_HOME/ts_v2.sh""")

print("\n[2] 启动并行下载...")
try:
    out, _ = ssh("nohup bash /REDACTED_HOME/ts_v2.sh > /dev/null 2>&1 &", t=15)
except:
    pass

time.sleep(20)

# 验证
out, _ = ssh(r"""
echo "--- 日志 ---"
tail -20 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/thestack_curl_v2.log 2>/dev/null
echo ""
echo "--- 进程 ---"
ps aux | grep '[c]url\|[x]args' | grep -v grep | head -8
echo ""
echo "--- 已下载的parquet文件数 ---"
find NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1DATA_ROOT/ -name '*.parquet' 2>/dev/null | wc -l
echo "--- 各语言目录 ---"
ls -d NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1DATA_ROOT/*/ 2>/dev/null | wc -x | xargs -I{} echo "语言目录: {}个"
du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/the_stack_v1/
""", t=25)
print(out)
