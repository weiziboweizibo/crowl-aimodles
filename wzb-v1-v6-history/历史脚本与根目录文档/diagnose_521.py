#!/usr/bin/env python3
"""详细检查521GB筛选状态"""
import subprocess, time

def ssh(cmd, timeout=60):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+10
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

print("=" * 60)
print("521GB数据集筛选 - 详细诊断")
print("=" * 60)

# 1. 进程详情
print("\n【1】进程详细信息")
out, err, rc = ssh("ps aux | grep 25689 | grep -v grep")
print(out if out else "未找到")

# 2. 进程的I/O状态
print("\n【2】I/O状态 (pidstat)")
out, err, rc = ssh("pidstat -d -p 25689 1 1 2>/dev/null || echo 'pidstat不可用'")
print(out)

# 3. 进程打开的文件
print("\n【3】打开的文件描述符")
out, err, rc = ssh("ls -la /proc/25689/fd 2>/dev/null | head -20 || echo '无法访问fd'")
print(out)

# 4. 当前工作目录
print("\n【4】当前工作目录和状态")
out, err, rc = ssh("ls -la /proc/25689/cwd 2>/dev/null; cat /proc/25689/status 2>/dev/null | head -20")
print(out)

# 5. fineweb_edu目录结构预览
print("\n【5】fineweb_edu目录结构 (前3层)")
out, err, rc = ssh("ls -la MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ 2>/dev/null | head -15")
print(out)

out, err, rc = ssh("ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ 2>/dev/null | head -20")
print("子目录:", out)

# 6. 检查是否有data子目录
print("\n【6】检查data子目录")
out, err, rc = ssh("test -d MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_eduDATA_ROOT && echo '存在data目录' || echo '无data目录'; ls MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_eduDATA_ROOT/ 2>/dev/null | head -10; find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ -maxdepth 2 -name '*.parquet' 2>/dev/null | head -5; find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ -maxdepth 2 -name '*.parquet' 2>/dev/null | wc -l")
print(out)

# 7. parquet文件数量估算
print("\n【7】Parquet文件统计")
out, err, rc = ssh("find MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ -name '*.parquet' 2>/dev/null | wc -l; du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/b_text/fineweb_edu/ 2>/dev/null")
print(out)

# 8. 内存使用
print("\n【8】内存使用详情")
out, err, rc =ssh("cat /proc/25689/status 2>/dev/null | grep -E 'VmRSS|VmSize|VmSwap|Threads'")
print(out)

# 9. 最近日志（带时间戳）
print("\n【9】完整最新日志")
out, err, rc = ssh("tail -60 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null")
for line in out.split('\n'):
    print(f"  {line}")

print("\n" + "=" * 60)
