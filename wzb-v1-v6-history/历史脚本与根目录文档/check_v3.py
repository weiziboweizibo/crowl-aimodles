#!/usr/bin/env python3
"""快速检查v3是否在运行"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=15):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip()

print("检查v3进程...")
out = ssh("ps aux | grep 521gb_v3 | grep -v grep")
if out:
    for line in out.split('\n'):
        if '521gb' in line:
            parts = line.split()
            print(f"✅ 运行中 PID={parts[1]} CPU={parts[2]}% MEM={parts[3]}%")
else:
    print("未运行, 尝试启动...")
    ssh("cd MOUNT_ROOT/新加卷/v42_dataset_raw && nohup python3 build_521gb_v3.py &", timeout=10)
    time.sleep(3)
    out = ssh("ps aux | grep 521gb_v3 | grep -v grep")
    if out:
        parts = out.split('\n')[0].split()
        print(f"✅ 已启动 PID={parts[1]}")
    else:
        print("❌ 启动失败")

# 日志
print("\n最新日志:")
out = ssh("tail -20 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null", timeout=10)
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")
