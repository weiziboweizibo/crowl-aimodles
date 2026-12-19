#!/usr/bin/env python3
"""检查并启动v2脚本"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=20):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

# 检查是否有v2进程
print("检查现有进程...")
out, err, rc = ssh("ps aux | grep -E 'build_521gb|521' | grep -v grep")
if out:
    print(f"发现运行中的进程:\n{out}")
else:
    print("无运行中的进程")
    
    # 手动启动 (用更简单的方式)
    print("\n手动启动...")
    out, err, rc = ssh("cd MOUNT_ROOT/新加卷/v42_dataset_raw && nohup python3 build_521gb_v2.py > /dev/null 2>&1 & sleep 2 && echo PID=$!", timeout=30)
    print(f"启动结果: {out}")

# 等待后检查日志
print("\n等待8秒后检查...")
time.sleep(8)

out, err, rc = ssh("ps aux | grep 521 | grep -v grep; echo '---LOG---'; tail -20 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null || echo '无日志'", timeout=20)
for line in out.split('\n'):
    print(f"  {line}")

# 检查I/O
out, err, rc = ssh("pidstat -d -p $(pgrep -f 521gb_v2 | head -1) 1 1 2>/dev/null || echo '等待进程启动...'", timeout=15)
print(f"\nI/O状态:\n{out}")
