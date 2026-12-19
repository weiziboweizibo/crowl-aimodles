import subprocess, time

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("=" * 60)
print("传输完成时间估算", time.strftime('%H:%M:%S'))
print("=" * 60)

# 获取NAS源端各目录大小 + 本地已传大小
out = ssh21(r'''
echo "=== NAS源端总大小 ==="
ssh -o StrictHostKeyChecking=no REDACTED_USER@REDACTED_NAS_HOST "du -sb NAS_VOLUME/科研素材/v42_infinite_dataset/raw/" 2>/dev/null

echo ""
echo "=== NAS源端各目录大小(字节) ==="
ssh -o StrictHostKeyChecking=no REDACTED_USER@REDACTED_NAS_HOST "du -sb NAS_VOLUME/科研素材/v42_infinite_dataset/raw/*/" 2>/dev/null | sort -rn

echo ""
echo "=== WDC目标端当前大小 ==="
du -sb DISK_ROOT/v42_dataset_raw/

echo ""
echo "=== WDC目标端各目录大小(字节) ==="
du -sb DISK_ROOT/v42_dataset_raw/*/ 2>/dev/null | sort -rn

echo ""
echo "=== 活跃tar进程数 ==="
ps aux | grep "[t]ar xf" | grep -v grep | wc -l

echo ""
echo "=== 网络接口流量快照 ==="
cat /proc/net/dev | grep eno1np0

echo ""
echo "=== sda写入IO ==="
iostat -d sda 1 2 2>/dev/null | tail -3
''')

print(out)

# 计算估算
print("\n" + "=" * 60)
print("估算分析")
print("=" * 60)
