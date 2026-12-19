#!/usr/bin/env python3
"""快速检查v2状态"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=15):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

# 检查进程
print("检查进程...")
out, err, rc = ssh("ps aux | grep 521gb | grep -v grep")
if out:
    for line in out.split('\n'):
        if '521gb' in line:
            parts = line.split()
            print(f"  PID={parts[1]} CPU={parts[2]}% MEM={parts[3]}% {' '.join(parts[10:])}")
else:
    print("  未找到进程, 尝试手动启动...")
    out, err, rc = ssh("cd MOUNT_ROOT/新加卷/v42_dataset_raw && nohup python3 build_521gb_v2.py &", timeout=10)
    time.sleep(3)
    out, err, rc = ssh("ps aux | grep 521gb_v2 | grep -v grep")
    if out:
        parts = out.split('\n')[0].split()
        print(f"  ✅ 已启动 PID={parts[1]}")

# 检查日志
print("\n最新日志:")
out, err, rc = ssh("tail -15 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null", timeout=10)
for line in out.split('\n'):
    print(f"  {line}")

# 检查输出文件
print("\n输出文件:")
out, err, rc = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null || echo '(暂无parquet)'", timeout=10)
if out and '(暂无)' not in out:
    for line in out.split('\n')[:5]:
        print(f"  {line}")
else:
    print(f"  {out}")
