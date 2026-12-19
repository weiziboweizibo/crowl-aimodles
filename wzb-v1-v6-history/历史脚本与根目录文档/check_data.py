import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("检查WDC(sdb)上的已有数据...\n")
out = ssh21(r'''
echo "=== WDC磁盘空间 ==="
df -h MOUNT_ROOT/新加卷

echo ""
echo "=== v42_dataset_raw 目录 ==="
du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/ 2>/dev/null || echo "(不存在)"

echo ""
echo "=== 各子目录 ==="
ls MOUNT_ROOT/新加卷/v42_dataset_raw/ 2>/dev/null || echo "(空)"
echo ""
du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/*/ 2>/dev/null | sort -rh

echo ""
echo "=== NAS源端确认 ==="
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 REDACTED_USER@REDACTED_NAS_HOST "du -sh NAS_VOLUME/科研素材/v42_infinite_dataset/raw/" 2>&1 | head -1
''')
print(out)
