#!/usr/bin/env python3
"""停止当前521GB筛选脚本"""
import subprocess

def ssh(cmd, timeout=15):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

print("停止当前筛选脚本...")

# 杀掉进程
out, err, rc = ssh("kill -9 25689 2>/dev/null; sleep 1; ps aux | grep 25689 | grep -v grep || echo '已终止'")
print(f"终止结果: {out}")

# 清理可能的不完整输出
out, err, rc = ssh("rm -f MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null; ls -la MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/")
print(f"\n清理后目录: {out}")
