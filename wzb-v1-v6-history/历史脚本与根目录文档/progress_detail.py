import subprocess

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

out = ssh21('ps aux | grep "[t]ar xf" | grep -v grep | wc -l')
print(f"tar解压进程: {out} 个")

out2 = ssh21('df -h MOUNT_ROOT/新加卷 | tail -1')
print(f"WDC磁盘: {out2}")

# 获取各目录大小(可能慢)
print("\n各目录大小:")
out3 = ssh21('du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/*/ 2>/dev/null | sort -rh', timeout=30)
for line in out3.split('\n'):
    if line.strip():
        print(f"  {line}")
