#!/usr/bin/env python3
"""监控521GB筛选进度 - 60秒后检查"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=20):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

print("等待60秒让脚本处理一些数据...")
time.sleep(60)

print("\n" + "=" * 60)
print("521GB数据集筛选 - 进度报告")
print("=" * 60)

# 1. 进程状态
print("\n【进程状态】")
out, err, rc = ssh("ps aux | grep 521gb_v2 | grep -v grep")
if out:
    parts = out.split('\n')[0].split()
    print(f"  PID={parts[1]} CPU={parts[2]}% MEM={parts[3]}% 运行时间={' '.join(parts[8:10])}")
else:
    print("  ⚠️ 进程未运行!")

# 2. 最新日志 (带进度的行)
print("\n【最新日志 (最后25行)】")
out, err, rc = ssh("tail -25 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null", timeout=15)
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")

# 3. 输出文件大小
print("\n【输出文件】")
out, err, rc = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null || echo '(暂无输出文件)'", timeout=15)
total_gb = 0
file_count = 0
if out and '(暂无)' not in out:
    for line in out.split('\n'):
        if line.strip():
            parts = line.split()
            if len(parts) >= 9:
                size_str = parts[4]
                fname = parts[8]
                print(f"  {size_str:>10}  {fname}")
                file_count += 1
                if size_str.endswith('G'):
                    total_gb += float(size_str[:-1])
                elif size_str.endswith('M'):
                    total_gb += float(size_str[:-1]) / 1024
    if file_count > 0:
        print(f"\n  共 {file_count} 个文件, 总计约 {total_gb:.2f} GB")
else:
    print(f"  {out}")

# 4. 目录总大小
print("\n【目录总大小】")
out, err, rc = ssh("du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null", timeout=15)
print(f"  {out}")

# 5. I/O统计
print("\n【I/O活动】")
pid = "39658"
out, err, rc = ssh(f"pidstat -d -p {pid} 1 1 2>/dev/null | tail -3 || echo 'I/O统计不可用'", timeout=15)
print(f"  {out}")

# 6. 内存使用
print("\n【内存使用】")
out, err, rc =ssh(f"cat /proc/{pid}/status 2>/dev/null | grep -E 'VmRSS|VmSize|Threads' || echo '进程不存在'", timeout=10)
print(f"  {out}")

print("\n" + "=" * 60)
