#!/usr/bin/env python3
"""快速检查备份进度"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=15):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip()

print("备份进度检查:")
out = ssh("ps aux | grep 2051978 | grep -v grep | awk '{print \"PID=\"$2, \"CPU=\"$3\"%\", \"MEM=\"$4\"%\"}' || echo '进程已结束'; echo '---SIZE---'; du -sh MOUNT_ROOT/数据/v42_train_521gb_backup/ 2>/dev/null; echo '---FILES---'; ls -lhS MOUNT_ROOT/数据/v42_train_521gb_backup/*.parquet 2>/dev/null; echo '---SRC---'; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null | tail -1", timeout=20)
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")
