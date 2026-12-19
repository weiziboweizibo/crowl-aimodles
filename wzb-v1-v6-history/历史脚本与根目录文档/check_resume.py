import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=15', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip(), r.stderr.strip()

print("检查.21状态...\n")
out, err = ssh21(r'''
echo "=== 系统状态 ==="
uptime
echo ""

echo "=== WDC磁盘挂载 ==="
mountpoint -q DISK_ROOT && echo "✅ 已挂载" || echo "❌ 未挂载"
df -h DISK_ROOT 2>/dev/null | tail -1 || echo "(无)"
echo ""

echo "=== 已有数据量 ==="
du -sh DISK_ROOT/v42_dataset_raw/ 2>/dev/null || echo "(目录不存在)"

echo ""
echo "=== NAS连通性测试 ==="
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "echo NAS_OK && du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/" 2>&1 | head -2
''')
print(out)
if err:
    for l in err.split('\n'):
        if l.strip() and 'warning' not in l.lower() and 'permanently' not in l.lower():
            print(f"  [err] {l}")
