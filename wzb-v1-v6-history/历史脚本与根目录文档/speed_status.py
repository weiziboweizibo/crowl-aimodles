import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# 检查当前状态
print("=== 当前传输状态 ===\n")
out = ssh21('ps aux | grep "[t]ar xf" | grep -v grep | wc -l; echo "---"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/; echo "---"; cat /var/log/rsync_nas/speed_launch.log 2>/dev/null | head -25')
print(out)

# 获取各目录大小
print("\n=== 各目录 ===")
out2 = ssh21('du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/*/ 2>/dev/null | sort -rh', timeout=30)
for line in out2.split('\n'):
    if line.strip():
        print(f"  {line}")
