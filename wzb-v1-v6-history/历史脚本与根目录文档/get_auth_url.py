import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip(), r.stderr.strip()

# 方法: 用nohup后台启动tailscale up，捕获输出中的URL
print("获取 Tailscale 认证链接...\n")

out, err = ssh21(r'''
# 先检查是否已经登录
STATUS=$(tailscale status 2>&1 | head -1)
echo "当前状态: $STATUS"

if echo "$STATUS" | grep -q "Tailscale is stopped"; then
    echo ""
    echo "=== 启动 tailscale up (后台模式) ==="
    # 用timeout限制，捕获URL输出
    timeout 10 tailscale up 2>&1 || true
else
    echo "Tailscale已在运行"
    tailscale status 2>&1 | head -5
fi
''', timeout=25)

print(out)
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower():
            print(f"  {l}")
