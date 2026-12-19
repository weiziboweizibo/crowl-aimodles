import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

out = ssh21(r'''
echo "=== tailscale 服务状态 ==="
systemctl is-enabled tailscaled 2>/dev/null
systemctl is-active tailscaled 2>/dev/null

echo ""
echo "=== tailscale 网络状态 ==="
tailscale status 2>&1 | head -5

echo ""
echo "=== IP信息 ==="
ip addr show tailscale0 2>/dev/null | grep inet || echo "无tailscale0接口"
''')
print(out)
