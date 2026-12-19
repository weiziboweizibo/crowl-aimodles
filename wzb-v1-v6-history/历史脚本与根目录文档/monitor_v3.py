#!/usr/bin/env python3
"""v3进度检查 - 等待120秒"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=20):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip()

print("⏳ 等待120秒让v3处理数据...")
time.sleep(120)

print("\n" + "=" * 60)
print("v3 进度报告")
print("=" * 60)

# 进程
print("\n【进程状态】")
out = ssh("ps aux | grep 53642 | grep -v grep | awk '{print \"PID=\"$2, \"CPU=\"$3\"%\", \"MEM=\"$4\"%\", \"时间=\"$9,$10}'")
print(f"  {out or '不存在'}")

# 最新日志 (最后30行, 重点看✅和❌的行)
print("\n【最新日志 (最后30行)】")
out = ssh("tail -30 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null", timeout=15)
success_count = 0
fail_count = 0
for line in out.split('\n'):
    if line.strip():
        if '✅' in line and '累计' in line:
            success_count += 1
        if '❌' in line:
            fail_count += 1
        print(f"  {line}")

# 输出文件大小
print("\n【输出文件大小】")
out = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null; echo '---SIZE---'; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null", timeout=15)
total_gb = 0
fc = 0
if out:
    for line in out.split('\n'):
        if '.parquet' in line:
            parts = line.split()
            if len(parts) >= 9:
                sz, fn = parts[4], parts[8]
                fc += 1
                if sz.endswith('G'):
                    total_gb += float(sz[:-1])
                elif sz.endswith('M'):
                    total_gb += float(sz[:-1]) / 1024
                print(f"  ✅ {sz:>10}  {fn}")
        elif '总' in line or '/' in line:
            print(f"  📁 {line}")

if fc > 0:
    print(f"\n  共{fc}个文件, 总计 {total_gb:.2f} GB | 成功{success_count} 失败{fail_count}")
else:
    print(f"  ⏳ 暂无输出 (成功{success_count} 失败{fail_count})")

# I/O
print("\n【I/O统计】")
out = ssh("pidstat -d -p 53642 1 1 2>/dev/null | tail -3", timeout=12)
print(f"  {out}")

# 内存
print("\n【内存】")
out = ssh("cat /proc/53642/status 2>/dev/null | grep VmRSS")
print(f"  {out}")

print("\n" + "=" * 60)
