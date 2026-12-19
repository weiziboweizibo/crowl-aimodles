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
echo "=== tar进程 ==="
ps aux | grep '[t]ar' | grep -v grep | wc -l
echo "个"

echo ""
echo "=== ssh-NAS进程 ==="
ps aux | grep '[s]sh.*REDACTED_USER' | grep -v grep | wc -l
echo "个"

echo ""
echo "=== 数据量 ==="
du -sh DISK_ROOT/v42_dataset_raw/

echo ""
echo "=== 进度文件 ==="
cat /var/log/rsync_nas/TRANSFER_PROGRESS.txt 2>/dev/null || echo "(无)"
''')
print(out)
