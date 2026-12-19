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
print("🚀 启动 The Stack v1 下载")
print("=" * 90)

# Step 1: 检查状态
out, _ = run(r'''
RAW=NAS_VOLUME/科研素材/v42_infinite_dataset/raw
echo "=== The Stack 当前状态 ==="
for d in $RAW/c_code/the_stack*; do [ -d "$d" ] && du -sh "$d"; done
echo ""
echo "=== 相关进程 ==="
ps aux | grep -i stack | grep -v grep || echo "(无)"
''')
print(out)

# Step 2: 启动下载
script = r'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

STACK_DIR="''' + RAW + r'''/c_code/TheStack_v1_final"
LOGS="''' + LOGS + r'''"

echo ">> 清理旧目录..."
rm -rf ''' + RAW + r'''/c_code/the_stack_v1 ''' + RAW + r'''/c_code/the_stack_v2 2>/dev/null
mkdir -p "$STACK_DIR"

echo ""
echo ">> 启动The Stack v1..."
nohup bash -c '
    export PATH="$HOME/.local/bin:$PATH"
    export HF_ENDPOINT=https://hf-mirror.com
    echo "[START] $(date +%H:%M:%S)" >> "'"$LOGS"'/the_stack.log"
    hf download bigcode/the-stack --repo-type dataset --local-dir "'"$STACK_DIR"'" \
        --max-workers 8 --num-procs 4 2>&1 | tee -a "'"$LOGS"'/the_stack.log"
    echo "[DONE] $(date +%H:%M:%S)" >> "'"$LOGS"'/the_stack.log'
' >/dev/null 2>&1 &
PID=$!
echo "PID: $PID"

sleep 5
if ps -p $PID > /dev/null; then
    echo "✅ 运行中 (CPU: $(ps -p $PID -o %cpu=)%)"
else
    echo "❌ 未运行"
fi
'''

out, _ = run(script)
print("\n[启动结果]\n" + out)

# Step 3: 等待并验证
print("\n⏱️ 等待35秒验证...")
time.sleep(35)

client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

s2, o2, e2 = client2.exec_command(r'''
STACK_DIR=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/TheStack_v1_final
echo "=== 35秒后状态 ==="
du -sh "$STACK_DIR"
find "$STACK_DIR" -type f | wc -l | xargs echo "文件数:"
find "$STACK_DIR" -name "*.parquet" | wc -l | xargs echo "Parquet文件:"
echo ""
echo "=== 进程 ==="
ps aux | grep 'the-stack\|bigcode' | grep -v grep | head -3
echo ""
tail -5 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/the_stack.log 2>/dev/null
''', timeout=60)

result = o2.read().decode(errors='replace').strip()
print(result)

client2.close()
