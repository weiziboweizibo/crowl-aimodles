import subprocess, time

def ssh21(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
         '-o', 'ConnectTimeout=10', 'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL
    )
    return r.stdout.strip()

print("等待120秒后检查进度...\n")
time.sleep(120)

out = ssh21('ps aux | grep "[b]uild_521gb" | grep -v grep | wc | awk "{print $1}"; echo "---"; tail -30 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null; echo "---SIZE---"; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null; ls -lh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null')
print(out)
