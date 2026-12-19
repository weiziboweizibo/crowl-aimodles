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
print("🚀 重新启动 The Stack v1")
print("=" * 90)

# 直接执行命令
out, _ = run(f'''
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com
STACK_DIR="{RAW}/c_code/TheStack_v1_final"

echo ">> 清理并创建目录..."
rm -rf "$STACK_DIR"/*
mkdir -p "$STACK_DIR"

echo ""
echo ">> 测试命令..."
timeout 10 hf download bigcode/the-stack --repo-type dataset --local-dir "$STACK_DIR" --max-workers 8 --dry-run 2>&1 | head -5
echo "ExitCode: $?"

echo ""
echo ">> 正式启动(后台)..."
cd "$STACK_DIR"
nohup hf download bigcode/the-stack --repo-type dataset --local-dir "$STACK_DIR" --max-workers 8 \
    >> "{LOGS}/the_stack_v2.log" 2>&1 &
PID=$!
echo "PID=$PID"
sleep 2

if ps -p $PID > /dev/null 2>&1; then
    echo "✅ 运行中!"
else
    echo "❌ 已退出, 错误:"
    tail -5 "{LOGS}/the_stack_v2.log" 2>/dev/null
fi
''')
print(out)

# 等待更长时间验证
print("\n⏱️ 等待60秒...")
time.sleep(60)

client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

s2, o2, e2 = client2.exec_command(f'''
STACK_DIR="{RAW}/c_code/TheStack_v1_final"
echo "=== 状态 ==="
du -sh "$STACK_DIR"
find "$STACK_DIR" -type f | wc -l | xargs echo "文件:"
ls -lh "$STACK_DIR" 2>/dev/null | head -10
echo ""
echo "=== 进程 ==="
ps aux | grep 'the-stack\|bigcode' | grep -v grep || echo "(无)"
echo ""
tail -10 "{LOGS}/the_stack_v2.log" 2>/dev/null
''', timeout=90)

result = o2.read().decode(errors='replace').strip()
print(result)

client2.close()
