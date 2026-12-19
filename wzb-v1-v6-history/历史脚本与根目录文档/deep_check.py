#!/usr/bin/env python3
"""深度诊断 - 检查是否卡在读文件"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=20):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

print("深度诊断 - 等待90秒...")
time.sleep(90)

print("\n" + "=" * 60)
print("诊断报告 (启动后约3分钟)")
print("=" * 60)

# 1. 进程状态 + 是否D状态 (不可中断睡眠, 通常表示I/O等待)
print("\n【1】进程详细状态")
out, err, rc = ssh("ps aux | grep 39658 | grep -v grep; echo '---'; cat /proc/39658/status | grep -E 'State|VmRSS|VmSize|Threads'")
print(out)

# 2. 打开的文件 (看是否在读写某个parquet)
print("\n【2】打开的文件描述符")
out, err, rc = ssh("ls -la /proc/39658/fd 2>/dev/null | head -20")
print(out)

# 3. 当前日志
print("\n【3】最新日志 (最后10行)")
out, err, rc = ssh("tail -10 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null")
for line in out.split('\n'):
    print(f"  {line}")

# 4. 输出文件
print("\n【4】输出文件")
out, err, rc = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null || echo '(暂无)'; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null")
print(out)

# 5. I/O
print("\n【5】I/O统计")
out, err, rc = ssh("pidstat -d -p 39658 1 2 2>/dev/null | tail -5")
print(out)

# 6. fineweb_edu前几个文件的大小 (看是否在处理大文件)
print("\n【6】fineweb_edu前几个parquet文件大小")
out, err, rc = ssh("find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_eduDATA_ROOT -name '*.parquet' -type f 2>/dev/null | head -5 | while read f; do ls -lh \"$f\"; done", timeout=30)
if not out or 'find' in (err or ''):
    out, err, rc = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_eduDATA_ROOT/*/ 2>/dev/null | head -10", timeout=20)
print(out or "(查询超时)")

print("\n" + "=" * 60)
