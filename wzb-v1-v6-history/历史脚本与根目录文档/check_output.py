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
    return r.stdout.strip(), r.stderr.strip(), r.returncode

print("等待120秒 (给大文件足够的处理时间)...")
time.sleep(120)

print("\n" + "=" * 60)
print("进度检查 (启动后约5-6分钟)")
print("=" * 60)

# 进程状态
print("\n【进程】")
out, err, rc = ssh("ps aux | grep 39658 | grep -v grep | awk '{print \"PID=\"$3, \"CPU=\"$4, \"MEM=\"$6, \"时间=\"$9,$10}'")
print(out or "未找到")

# 内存
out, err, rc = ssh("cat /proc/39658/status 2>/dev/null | grep -E 'VmRSS|VmSize'")
print(f"  {out}")

# 最新日志
print("\n【最新日志】")
out, err, rc = ssh("tail -20 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null", timeout=10)
for line in out.split('\n'):
    if line.strip():
        # 高亮包含进度信息的行
        if '文件' in line and '行' in line:
            print(f"  >>> {line}")
        else:
            print(f"  {line}")

# 输出文件 !!! 这是重点
print("\n【输出文件大小】")
out, err, rc = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null; echo '---'; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null", timeout=15)
total_gb = 0
count = 0
if out:
    for line in out.split('\n'):
        if '.parquet' in line:
            parts = line.split()
            if len(parts) >= 9:
                sz = parts[4]
                fn = parts[8]
                count += 1
                if 'G' in sz:
                    total_gb += float(sz[:-1])
                elif 'M' in sz:
                    total_gb += float(sz[:-1]) / 1024
                print(f"  ✅ {sz:>8}  {fn}")
        elif '总' in line or '/' in line:
            print(f"  📁 {line}")

if count > 0:
    print(f"\n  共 {count} 个文件, 总计 {total_gb:.2f} GB")
else:
    print("  ⏳ 暂无输出文件 (仍在处理第一个大文件...)")

# I/O
print("\n【I/O统计】")
out, err, rc = ssh("pidstat -d -p 39658 1 1 2>/dev/null | tail -3", timeout=12)
print(f"  {out}")

print("\n" + "=" * 60)
