import subprocess, time

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("等待30秒后检查初始进度...\n")
time.sleep(30)

out = ssh21(r'''echo "--- $(date) ---" && echo "tar进程:" && ps aux | grep "[t]ar" | grep -v grep | wc | awk "{print $1}" && echo "个" && du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/ && echo "---各目录---" && du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/*/ 2>/dev/null|sort -rh''')
print(out)
