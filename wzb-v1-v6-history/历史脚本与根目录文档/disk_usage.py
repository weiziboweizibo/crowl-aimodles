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
echo "============================================"
echo "  REDACTED_GPU_HOST 硬盘使用情况总览"
echo "============================================"
echo ""
echo "=== 所有磁盘分区 ==="
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL --noheadings 2>/dev/null || echo "lsblk不可用"

echo ""
echo "=== df -h (挂载点详情) ==="
df -hT

echo ""
echo "=== 磁盘型号信息 ==="
lsblk -d -o NAME,SIZE,MODEL,TYPE 2>/dev/null | grep disk

echo ""
echo "=== 各分区使用率排行 ==="
df -h | sort -k5 -rn
''')
print(out)
