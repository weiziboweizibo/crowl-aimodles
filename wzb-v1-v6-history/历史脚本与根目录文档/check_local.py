import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

# Step 1: 本地WDC数据
print("Step 1: WDC本地数据...")
out = ssh21('df -h MOUNT_ROOT/新加卷 | tail -1; echo "---"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/ 2>/dev/null || echo EMPTY; echo "---"; ls MOUNT_ROOT/新加卷/v42_dataset_raw/ 2>/dev/null | wc -l')
print(f"{out}\n")

# Step 2: 各目录大小(可能慢但必要)
print("Step 2: 各目录...")
out = ssh21('du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/*/ 2>/dev/null | sort -rh')
print(f"{out}\n")
