import paramiko, time

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('REDACTED_NAS_HOST', port=22, username='REDACTED_USER', password='REDACTED_PASSWORD', timeout=20)

def run(cmd, t=30):
    s, o, e = client.exec_command(cmd, timeout=t)
    return o.read().decode(errors='replace').strip(), e.read().decode(errors='replace').strip()

print("=" * 90)
print("🔍 检查The Stack下载状态")
print("=" * 90)

out, _ = run(r'''
STACK_DIR=NAS_VOLUME/科研素材/v42_infinite_dataset/raw/c_code/TheStack_v1_final
LOGS=NAS_VOLUME/科研素材/v42_infinite_dataset/nas_download_scripts/logs

echo "=== 目录状态 ==="
du -sh "$STACK_DIR"
ls -la "$STACK_DIR" 2>/dev/null | head -10
echo ""

echo "=== 进程状态 ==="
ps aux | grep 'hf download' | grep -v grep | while read line; do
    pid=$(echo $line | awk '{print $2}')
    cpu=$(echo $line | awk '{print $3}')
    cmd=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
    echo "PID=$pid CPU=$cpu% CMD=${cmd:0:80}"
done
echo ""

echo "=== the_stack.log 完整内容 ==="
cat "$LOGS/the_stack.log" 2>/dev/null || echo "(无)"
''')
print(out)

client.close()
