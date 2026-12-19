#!/usr/bin/env python3
"""再次检查 - 应该已经有输出了"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=20):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip()

print("⏳ 再等180秒...")
time.sleep(180)

print("\n" + "=" * 60)
print("v3 进度 (启动后约6-7分钟)")
print("=" * 60)

# 进程+内存
print("\n【进程】")
out = ssh("ps aux | grep 53642 | grep -v grep; echo '---'; cat /proc/53642/status 2>/dev/null | grep VmRSS")
print(out)

# 日志 - 只看最后15行
print("\n【日志 (最后15行)】")
out = ssh("tail -15 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null", timeout=10)
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")

# 输出 !!!
print("\n【输出文件!!!】")
out = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null && echo '---' && du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null || echo '(无parquet)'", timeout=15)
for line in out.split('\n'):
    if line.strip():
        if '.parquet' in line:
            parts = line.split()
            if len(parts) >= 9:
                print(f"  ✅ {parts[4]:>10}  {parts[8]}")
        else:
            print(f"  {line}")

# I/O
print("\n【I/O】")
out = ssh("pidstat -d -p 53642 1 1 2>/dev/null | tail -2", timeout=12)
print(f"  {out}")

print("=" * 60)
