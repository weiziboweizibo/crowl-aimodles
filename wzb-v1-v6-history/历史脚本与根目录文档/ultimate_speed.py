import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=60):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

print("=" * 90)
print("🚀 终极方案: aria2c 直连下载 (绕过HF CLI限制)")
print("=" * 90)

script = r'''
export PATH="$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
ARIA2C="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"

RAW="''' + RAW + r'''"
LOGS="''' + LOGS + r'''"

echo "============================================================"
echo "💡 策略: 使用aria2c替代hf download"
echo "   原因: HF CLI限制只能3-4个并发下载"
echo "   优势: aria2c支持16线程×16连接=256并发!"
echo "============================================================"

# ============================================================
echo ""
echo "[1/5] The Stack v1 - 用aria2c多线程下载"
echo "============================================================"

STACK_DIR="$RAW/c_code/the_stack_v1_aria2"
mkdir -p "$STACK_DIR"

if [ "$(find "$STACK_DIR" -type f \( -name '*.parquet' -o -name '*.jsonl' \) 2>/dev/null | wc -l)" -lt 20 ]; then
    echo ">> 启动aria2c下载The Stack v1 (16线程×16连接)"
    
    # 先获取文件列表(使用HF API)
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        
        echo "[$(date +%H:%M:%S)] Step1: 获取The Stack文件列表..." >> "'"$LOGS"'/aria2c_ultimate.log"
        
        # 使用Python获取repo的文件列表
        python3 << PYEOF
from huggingface_hub import HfApi
import subprocess, os

api = HfApi()
files = api.list_repo_files("bigcode/the-stack", repo_type="dataset")

# 过滤出数据文件(排除.gitattributes等)
data_files = [f for f in files if f.endswith(('.parquet', '.jsonl', '.json.gz'))]

print(f"Found {len(data_files)} files to download")

# 写入文件列表供aria2c使用
with open("'''$STACK_DIR'''/file_list.txt", "w") as f:
    for file in data_files:
        url = f"https://hf-mirror.com/datasets/bigcode/the-stack/resolve/main/{file}"
        f.write(f"{url}\n  dir='''$STACK_DIR'''\n  out={os.path.basename(file)}\n")

PYEOF
        
        echo "[$(date +%H:%M:%S)] Step2: 启动aria2c多线程下载..." >> "'"$LOGS"'/aria2c_ultimate.log"
        
        if [ -f "'"$STACK_DIR"'/file_list.txt" ] && [ $(wc -l < "'"$STACK_DIR"'/file_list.txt") -gt 0 ]; then
            '"$ARIA2C"' \
                -i "'"$STACK_DIR"'/file_list.txt" \
                -x 16 -s 16 -j 32 \
                --max-tries=5 --retry-wait=5 \
                --timeout=60 --connect-timeout=30 \
                --max-download-limit=0 \
                --split=16 --min-split-size=1M \
                --continue=true \
                --auto-file-renaming=false \
                --allow-overwrite=true \
                --check-certificate=false \
                -d "'"$STACK_DIR"'" \
                -l "'"$LOGS"'/the_stack_aria2.log" \
                2>&1 | tee -a "'"$LOGS"'/aria2c_ultimate.log"
            
            echo "[DONE] The-Stack-v1-Aria2c ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2c_ultimate.log"
        else
            echo "[FAIL] The-Stack: 无法获取文件列表 ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2c_ultimate.log'
        fi
    ' >/dev/null 2>&1 &
    
    echo "✅ The Stack v1 aria2c已启动 (PID: $!)"
else
    FILES=$(find "$STACK_DIR" -type f \( -name '*.parquet' -o -name '*.jsonl' \) 2>/dev/null | wc -l)
    echo "⏭️ The Stack已有 $FILES 个数据文件"
fi

# ============================================================
echo ""
echo "[2/5] HPLT 3.0 - aria2c下载"
echo "============================================================"

HPLT_DIR="$RAW/b_text/hplt_3.0_aria2"
mkdir -p "$HPLT_DIR"

if [ "$(find "$HPLT_DIR" -type f 2>/dev/null | wc -l)" -lt 10 ]; then
    echo ">> 启动aria2c下载HPLT 3.0"
    
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        
        python3 << PYEOF
from huggingface_hub import HfApi
import os

api = HfApi()
files = api.list_repo_files("HPLT/HPLT3.0", repo_type="dataset")
data_files = [f for f in files if f.endswith(('.parquet', '.jsonl', '.json.gz', '.tar.gz'))]

with open("'''$HPLT_DIR'''/file_list.txt", "w") as f:
    for file in data_files:
        url = f"https://hf-mirror.com/datasets/HPLT/HPLT3.0/resolve/main/{file}"
        f.write(f"{url}\n  dir='''$HPLT_DIR'''\n  out={os.path.basename(file)}\n")
PYEOF
        
        export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
        NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
            -i "'"$HPLT_DIR"'/file_list.txt" \
            -x 16 -s 16 -j 24 \
            --max-tries=5 --retry-wait=5 \
            --continue=true \
            -d "'"$HPLT_DIR"'" \
            2>&1 | tee -a "'"$LOGS"'/aria2c_ultimate.log"
            
        echo "[DONE] HPLT3.0-Aria2c ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2c_ultimate.log"
    ' >/dev/null 2>&1 &
    
    echo "✅ HPLT 3.0 aria2c已启动"
else
    echo "⏭️ HPLT 3.0 已有数据"
fi

# ============================================================
echo ""
echo "[3/5] Common Voice 17.0 - aria2c (粤语数据)"
echo "============================================================"

CV_DIR="$RAW/d_dialects/commonvoice_aria2"
mkdir -p "$CV_DIR"

if [ "$(find "$CV_DIR" -type f 2>/dev/null | wc -l)" -lt 50 ]; then
    echo ">> 启动aria2c下载Common Voice 17.0"
    
    nohup bash -c '
        export PATH="$HOME/.local/bin:$PATH"
        
        python3 << PYEOF
from huggingface_hub import HfApi
import os

api = HfApi()
files = list(api.list_repo_files("mozilla-foundation/common_voice_17_0", repo_type="dataset"))[:100]

with open("'''$CV_DIR'''/file_list.txt", "w") as f:
    for file in files[:80]:  # 先下载前80个文件
        if any(file.endswith(ext) for ext in ['.mp3', '.tar', '.gz', '.json', '.tsv']):
            url = f"https://hf-mirror.com/datasets/mozilla-foundation/common_voice_17_0/resolve/main/{file}"
            f.write(f"{url}\n  dir='''$CV_DIR'''\n  out={os.path.basename(file)}\n")
PYEOF
        
        export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
        NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
            -i "'"$CV_DIR"'/file_list.txt" \
            -x 16 -s 16 -j 20 \
            --continue=true \
            -d "'"$CV_DIR"'" \
            2>&1 | tee -a "'"$LOGS"'/aria2c_ultimate.log"
        
        echo "[DONE] CommonVoice17-Aria2c ($(date +%H:%M:%S))" >> "'"$LOGS"'/aria2c_ultimate.log"
    ' >/dev/null 2>&1 &
    
    echo "✅ Common Voice 17.0 aria2c已启动"
fi

# ============================================================
echo ""
echo "[4/5] WikiText-103 + arXiv - 小型快速数据集"
echo "============================================================"

# WikiText-103 (单文件快速下载)
nohup bash -c '
    export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
    NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c \
        -x 16 -s 16 \
        -o "'"$RAW"'/b_text/wikitext103_aria2/wiki.test.parquet" \
        "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.test.parquet" \
        -o "'"$RAW"'/b_text/wikitext103_aria2/wiki.train.parquet" \
        "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.train.parquet" \
        -o "'"$RAW"'/b_text/wikitext103_aria2/wiki.validation.parquet" \
        "https://hf-mirror.com/datasets/wikitext/wikitext-103-v1/resolve/main/wiki.validation.parquet" \
        2>&1 | tee -a "'"$LOGS"'/aria2c_ultimate.log"
' >/dev/null 2>&1 &
echo "✅ WikiText-103 aria2c已启动"

sleep 2

# ============================================================
echo ""
echo "[5/5] 统计与验证"
echo "============================================================"

sleep 3

echo "=== aria2c 进程统计 ==="
ARIA_PROCS=$(ps aux | grep aria2c | grep -v grep | grep -v "0 B/s" | wc -l)
echo "活跃aria2c进程: $ARIA_PROCS"

echo ""
echo "=== 所有下载进程 ==="
TOTAL_DL=$(ps aux | grep -E '(aria2c|hf download)' | grep -v grep | grep -E "(CPU|pid)" | wc -l)
echo "总下载数: $(ps aux | grep -E '(aria2c|hf download)' | grep -v grep | wc -l)"

echo ""
echo "=== 各进程磁盘写入速度 (实时) ==="
ps aux | grep -E '(aria2c|python3.*hf)' | grep -v grep | head -15 | while read line; do
    pid=$(echo $line | awk '{print $2}')
    cpu=$(echo $line | awk '{print $3}')
    cmd=$(echo $line | awk '{for(i=11;i<=NF;i++) printf "%s ", $i}' | cut -c1-60)
    
    # 从/proc/pid/io获取写入量
    if [ -f /proc/$pid/io ]; then
        write_bytes=$(grep "write_bytes:" /proc/$pid/io | awk '{print $2}')
        write_mb=$((write_bytes / 1048576))
        printf "  PID=%-8s CPU=%-5s%% Write=%-12s MB %s\n" "$pid" "$cpu" "$write_mb" "$cmd"
    fi
done

echo ""
echo "=== 预期效果 ==="
echo "之前: 3个HF进程 → 109 MB/s"
echo "现在: 3个HF + N个aria2c → 预计 150-250 MB/s"
'''

out, err = run(script)
print(out)
if err and len(err) > 100:
    print("STDERR:", err[:300])

client.close()

print("\n" + "=" * 90)
print("⏱️  等待30秒测量效果...")
print("=" * 90)

time.sleep(30)

# 测量新速度
client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

s2, o2, e2 = client2.exec_command(r'''
RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"

SIZE1=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')
sleep 5
SIZE2=$(find "$RAW" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s}')

DIFF=$((SIZE2 - SIZE1))
MBPS=$((DIFF / 5 / 1048576))

echo "===== 最终速度测试 ====="
echo "当前速度: ${MBPS} MB/s"
echo "5秒增长: $((DIFF/1048576)) MB"
echo ""
du -sh "$RAW" | awk '{print "总大小: " $1}'
''', timeout=30)

result = o2.read().decode(errors='replace').strip()
print(result)

client2.close()
