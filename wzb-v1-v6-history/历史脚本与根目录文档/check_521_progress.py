#!/usr/bin/env python3
"""检查521GB数据集筛选进度"""
import subprocess, sys

def ssh(cmd, timeout=30):
    r = subprocess.run(
        ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

print("=" * 60)
print("521GB数据集筛选进度检查")
print("=" * 60)

# 1. 检查进程
print("\n【1】进程状态")
out, err, rc = ssh("ps aux | grep -E 'build_521gb|python.*521' | grep -v grep")
if out:
    for line in out.split('\n'):
        parts = line.split()
        if len(parts) >= 11:
            pid, cpu, mem = parts[1], parts[2], parts[3]
            print(f"  PID={pid} CPU={cpu}% MEM={mem}% 命令={' '.join(parts[10:])}")
else:
    print("  ⚠️ 进程未找到，可能已完成或崩溃")

# 2. 检查日志
print("\n【2】最新日志 (最后40行)")
out, err, rc = ssh("tail -40 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null || echo '日志文件不存在'")
if out and '不存在' not in out:
    for line in out.split('\n'):
        print(f"  {line}")
else:
    print(f"  {out}")

# 3. 检查输出文件
print("\n【3】输出Parquet文件")
out, err, rc = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null | head -25 || echo '无parquet文件'")
if out and '无parquet' not in out:
    total_size = 0
    file_count = 0
    for line in out.split('\n'):
        if line.strip():
            parts = line.split()
            if len(parts) >= 9:
                size_str = parts[4]
                fname = parts[8]
                print(f"  {size_str:>10}  {fname}")
                file_count += 1
                # 解析大小
                if size_str.endswith('G'):
                    total_size += float(size_str[:-1])
                elif size_str.endswith('M'):
                    total_size += float(size_str[:-1]) / 1024
                elif size_str.endswith('K'):
                    total_size += float(size_str[:-1]) / 1024 / 1024
    print(f"\n  共 {file_count} 个文件, 总计约 {total_size:.2f} GB")
elif '无parquet' in out:
    print("  ⚠️ 暂无输出文件")

# 4. 总目录大小
print("\n【4】输出目录总大小")
out, err, rc = ssh("du -sh MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null || echo '目录不存在'")
print(f"  {out}")

# 5. 筛选日志
print("\n【5】筛选统计日志")
out, err, rc = ssh("tail -30 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/filter_log.txt 2>/dev/null || echo '筛选日志不存在'")
if out and '不存在' not in out:
    for line in out.split('\n'):
        print(f"  {line}")
else:
    print(f"  {out}")

# 6. 系统资源
print("\n【6】系统资源")
out, err, rc = ssh("free -h | head -3; echo '---'; uptime")
print(f"  {out}")

print("\n" + "=" * 60)
