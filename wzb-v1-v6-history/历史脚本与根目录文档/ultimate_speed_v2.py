import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=120):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

RAW="NAS_VOLUME/科研素材/v42_infinite_dataset/raw"
LOGS="NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs"

print("=" * 90)
print("🚀 终极加速: aria2c多线程直连 (修复版)")
print("=" * 90)

# 步骤1: 用Python生成aria2c下载列表
out1, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"

echo ">>> Step1: 生成The Stack v1下载列表..."
python3 << 'PYEOF'
from huggingface_hub import HfApi
import os

api = HfApi()

stack_dir = "{RAW}/c_code/the_stack_v1_aria2"
os.makedirs(stack_dir, exist_ok=True)

files = api.list_repo_files("bigcode/the-stack", repo_type="dataset")
data_files = [f for f in files if f.endswith(('.parquet', '.jsonl'))]

print(f"Found {len(data_files)} files in The Stack v1")

with open(os.path.join(stack_dir, "download.txt"), "w") as f:
    for file_path in data_files:
        url = f"https://hf-mirror.com/datasets/bigcode/the-stack/resolve/main/{{file_path}}"
        filename = os.path.basename(file_path)
        f.write(f"{{url}}\\n  out={{filename}}\\n")

print(f"Download list saved to {{stack_dir}}/download.txt")
PYEOF
''')
print(out1)

# 步骤2: 启动aria2c下载The Stack
out2, _ = run(f'''
export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
ARIA2C="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
STACK_DIR="{RAW}/c_code/the_stack_v1_aria2"

if [ -f "$STACK_DIR/download.txt" ] && [ $(wc -l < "$STACK_DIR/download.txt") -gt 0 ]; then
    echo ">>> Step2: 启动aria2c下载The Stack v1 (16线程×16连接)"
    
    nohup $ARIA2C \
        -i "$STACK_DIR/download.txt" \
        -x 16 -s 16 -j 32 \
        --max-tries=5 --retry-wait=5 \
        --timeout=60 \
        --split=16 --min-split-size=1M \
        --continue=true \
        -d "$STACK_DIR" \
        -l "{LOGS}/the_stack_aria2.log" \
        >/dev/null 2>&1 &
    
    echo "✅ The Stack v1 aria2c已启动 (PID: $!)"
else
    echo "❌ 下载列表文件不存在"
fi
''')
print("\n[2] " + out2.split('\n')[0] if out2 else "")

# 步骤3: HPLT 3.0 aria2c
out3, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH=NAS_VOLUME/@appstore/com.ugreen.downloadmgr/lib
ARIA2C="NAS_VOLUME/@appstore/com.ugreen.downloadmgr/bin/aria2c"
HPLT_DIR="{RAW}/b_text/hplt_3.0_aria2"

mkdir -p "$HPLT_DIR"

python3 << 'PYEOF'
from huggingface_hub import HfApi
import os

api = HfApi()
files = list(api.list_repo_files("HPLT/HPLT3.0", repo_type="dataset"))[:50]
data_files = [f for f in files if f.endswith(('.parquet', '.jsonl', '.gz'))]

with open("{HPLT_DIR}/download.txt", "w") as f:
    for fp in data_files:
        url = f"https://hf-mirror.com/datasets/HPLT/HPLT3.0/resolve/main/{{fp}}"
        f.write(f"{{url}}\\n  out={{os.path.basename(fp)}}\\n")
PYEOF

if [ -f "$HPLT_DIR/download.txt" ]; then
    nohup $ARIA2C -i "$HPLT_DIR/download.txt" -x 16 -s 16 -j 24 --continue=true \
        -d "$HPLT_DIR" -l "{LOGS}/hplt_aria2.log" >/dev/null 2>&1 &
    echo "✅ HPLT 3.0 aria2c已启动 (PID: $!)"
fi
''')
print("[3] " + out3.split('\n')[0] if out3 else "")

# 步骤4: 等待并测量
time.sleep(35)

# 测量速度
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

echo "===== 速度测试结果 ====="
echo "当前速度: ${MBPS} MB/s"
echo "5秒增长: +$((DIFF/1048576)) MB"

echo ""
echo "=== 进程统计 ==="
echo "aria2c进程: $(ps aux | grep aria2c | grep -v grep | wc -l) 个"
echo "HF进程: $(ps aux | grep 'hf download' | grep -v grep | wc -l) 个"
echo "总下载进程: $(ps aux | grep -E '(aria2c|hf download)' | grep -v grep | wc -l) 个"

echo ""
du -sh "$RAW" | awk '{print "总大小: " $1}'
''', timeout=30)

result = o2.read().decode(errors='replace').strip()
print("\n" + result)

client2.close()

print("\n" + "=" * 90)
print("✅ 终极优化完成!")
print("=" * 90)
