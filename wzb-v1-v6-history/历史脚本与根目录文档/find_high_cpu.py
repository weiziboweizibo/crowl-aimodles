import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("查找高CPU占用进程...\n")

out = ssh21(r'''
echo "=== CPU占用TOP10 ==="
ps aux --sort=-%cpu | head -11

echo ""
echo "=== 内存占用TOP10 ==="
ps aux --sort=-%mem | head -11

echo ""
echo "=== 总体资源概况 ==="
uptime
free -h | head -2
nproc
''')

print(out)
