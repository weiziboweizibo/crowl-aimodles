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
print("🚀 启动 The Stack v1 (修复版)")
print("=" * 90)

# 启动下载 - 使用正确的参数
script = r'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

STACK_DIR="''' + RAW + r'''/c_code/TheStack_v1_final"
LOGS="''' + LOGS + r'''"

mkdir -p "$STACK_DIR"

echo ">> 启动The Stack v1..."
nohup bash -c '
    export PATH="$HOME/.local/bin:$PATH"
    export HF_ENDPOINT=https://hf-mirror.com
    echo "[START] $(date +%H:%M:%S)" >> "'"$LOGS"'/the_stack.log"
    hf download bigcode/the-stack --repo-type dataset --local-dir "'"$STACK_DIR"'" \
        --max-workers 8 2>&1 | tee -a "'"$LOGS"'/the_stack.log'
    echo "[DONE] $(date +%H:%M:%S)" >> "'"$LOGS"'/the_stack.log"
' >/dev/null 2>&1 &
PID=$!
echo "PID: $PID"

sleep 3
if ps -p $PID > /dev/null 2>&1; then
    echo "✅ 进程运行中"
else
    echo "❌ 检查错误:"
    tail -3 "$LOGS/the_stack.log" 2>/dev/null
fi
'''

out, _ = run(script)
print(out)

# 等待验证
print("\n⏱️ 等待40秒验证...")
time.sleep(40)

client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

s2, o2, e2 = client2.exec_command(r'''
STACK_DIR=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/TheStack_v1_final
echo "=== 状态 ==="
du -sh "$STACK_DIR"
find "$STACK_DIR" -type f | wc -l | xargs echo "文件:"
find "$STACK_DIR" -name "*.parquet" | wc -l | xargs echo "Parquet:"
echo ""
echo "=== 进程 ==="
ps aux | grep 'bigcode/the-stack' | grep -v grep | head -2 || echo "(无)"
echo ""
tail -8 NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs/the_stack.log 2>/dev/null
''', timeout=60)

result = o2.read().decode(errors='replace').strip()
print(result)

client2.close()

print("\n✅ 完成!")
