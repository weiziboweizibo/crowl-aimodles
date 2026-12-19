#!/usr/bin/env python3
"""快速检查521GB筛选最新进度"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=20):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip()

print("=" * 60)
print("  521GB 数据集筛选 - 实时进度")
print("=" * 60)

# 1. 进程状态
print("\n【进程】")
out = ssh("ps aux | grep 53642 | grep -v grep; echo '---'; cat /proc/53642/status 2>/dev/null | grep -E 'VmRSS|State'")
if out:
    for line in out.split('\n'):
        if line.strip():
            print(f"  {line}")
else:
    print("  进程不存在，检查是否有新进程...")
    out = ssh("ps aux | grep 521gb | grep python3 | grep -v grep")
    if out:
        for line in out.split('\n'):
            if line.strip():
                parts = line.split()
                print(f"  ✅ 新PID={parts[1]} CPU={parts[2]}% MEM={parts[3]}%")
    else:
        print("  ❌ 无运行中的筛选进程")

# 2. 最新日志 (最后20行，重点看带✅的行)
print("\n【最近日志】")
out = ssh("tail -25 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null", timeout=15)
success_lines = []
fail_lines = []
for line in out.split('\n'):
    if line.strip():
        if '累计' in line and ('行' in line or 'GB' in line):
            success_lines.append(line)
        if '❌' in line:
            fail_lines.append(line)
        # 打印所有非空行但截断过长行
        display = line[:120] + '...' if len(line) > 120 else line
        print(f"  {display}")

# 3. 输出文件大小和数量
print("\n【输出文件】")
out = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null; echo '===DIR==='; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null", timeout=15)
total_gb = 0
fc = 0
if out:
    for line in out.split('\n'):
        if '.parquet' in line:
            parts = line.split()
            if len(parts) >= 9:
                sz, fn = parts[4], parts[8]
                fc += 1
                if sz.endswith('G') or sz.endswith('M') or sz.endswith('K'):
                    val = float(sz[:-1])
                    if sz.endswith('G'): total_gb += val
                    elif sz.endswith('M'): total_gb += val / 1024
                    elif sz.endswith('K'): total_gb += val / 1024 / 1024
                print(f"  {sz:>10}  {fn}")
        elif '===DIR===' in line:
            pass
        elif line.strip():
            print(f"  {line}")
if fc > 0:
    print(f"\n  总计: {fc}个文件, {total_gb:.2f} GB / 521 GB 目标 ({total_gb/521*100:.1f}%)")

# 4. 统计成功/失败数
if success_lines:
    last = success_lines[-1]
    print(f"\n  最近一次写入: {last[last.index('累计'):] if '累计' in line else last}")

# 5. I/O活动
print("\n【I/O活动】")
pid_to_check = "53642"
out = ssh(f"pidstat -d -p {pid_to_check} 1 1 2>/dev/null | tail -3 || echo '(不可用)'")
print(f"  {out}")

# 6. 运行时长估算
print("\n【系统时间】")
out = ssh("date '+%Y-%m-%d %H:%M:%S'; uptime -p 2>/dev/null || uptime", timeout=10)
print(f"  {out}")

print("\n" + "=" * 60)
