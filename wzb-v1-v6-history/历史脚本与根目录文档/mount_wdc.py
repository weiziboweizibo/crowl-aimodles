import subprocess

def ssh21(cmd, timeout=20):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip(), r.returncode

print("挂载WDC硬盘...\n")

# 先查看sda1分区情况
out, _ = ssh21('lsblk /dev/sda1 2>/dev/null || fdisk -l /dev/sda 2>/dev/null | head -10 || echo "no sda"')
print(f"sda1信息:\n{out}\n")

# 尝试各种挂载方式
out, rc = ssh21(r'''
set -e
mkdir -p DISK_ROOT

echo "尝试1: mount ..."
mount /dev/sda1 DISK_ROOT 2>&1 && echo "MOUNT_OK" && exit 0

echo "尝试2: ntfs-3g ..."
ntfs-3g /dev/sda1 DISK_ROOT -o force 2>&1 && echo "NTFS3G_OK" && exit 0

echo "尝试3: 检查ntfsfix ..."
which ntfsfix 2>/dev/null && ntfsfix /dev/sda1 2>&1
mount /dev/sda1 DISK_ROOT 2>&1 && echo "FIX_MOUNT_OK" && exit 0

echo "所有挂载方式失败"
exit 1
''')
print(f"挂载结果:\n{out}")

if 'OK' in out:
    # 验证挂载和数据
    print("\n--- 验证 ---")
    vout, _ = ssh21('df -h DISK_ROOT | tail -1; echo "---"; du -sh DISK_ROOT/v42_dataset_raw/ 2>/dev/null || echo "(空)"; echo "---"; ls DISK_ROOT/ 2>/dev/null | head -5')
    print(vout)
else:
    print("\n❌ 挂载失败，需要排查")
