#!/usr/bin/env python3
"""备份数据集 + 收集详细信息"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'
SCP = 'C:\\Windows\\System32\\OpenSSH\\scp.exe'

def ssh(cmd, timeout=30):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

print("=" * 60)
print("  步骤1: 检查磁盘空间, 确定备份位置")
print("=" * 60)

# 检查各磁盘空间
out, err, rc = ssh("df -h | grep -E '/dev/|run/media'", timeout=15)
print("\n磁盘空间:")
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")

# 检查Seagate硬盘空间 (之前发现6.1TB空闲)
out, err, rc = ssh("df -h MOUNT_ROOT/数据/ 2>/dev/null", timeout=10)
print(f"\n  Seagate(数据): {out}")

# 检查NVMe DATA_ROOT
out, err, rc = ssh("df -h DATA_ROOT/ 2>/dev/null", timeout=10)
print(f"  NVMe(DATA_ROOT): {out}")

# 数据集当前详情
print("\n" + "=" * 60)
print("  步骤2: 数据集详细文件信息")
print("=" * 60)

out, err, rc = ssh("ls -lhS MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet 2>/dev/null; echo '===TOTAL==='; du -sb MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/ 2>/dev/null", timeout=15)
file_details = []
total_bytes = 0
for line in out.split('\n'):
    if '.parquet' in line:
        parts = line.split()
        if len(parts) >= 9:
            file_details.append((parts[4], parts[8]))
            print(f"  {parts[4]:>10}  {parts[8]}")
    elif '===TOTAL===' in line:
        pass
    elif line.strip() and line.strip()[0].isdigit():
        total_bytes = int(line.split()[0])
        gb = total_bytes / (1024**3)
        print(f"\n  总字节数: {total_bytes:,} bytes ({gb:.2f} GB)")

# parquet内部行数统计
print("\n" + "=" * 60)
print("  步骤3: Parquet文件行数统计")
print("=" * 60)

# 用python3快速读取parquet元信息
cmd = '''python3 -c "
import pyarrow.parquet as pq, os
base = 'MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb'
for f in sorted(os.listdir(base)):
    if f.endswith('.parquet'):
        p = os.path.join(base, f)
        try:
            t = pq.read_table(p, columns=['text'] if 'code' not in f else ['code'])
            sz_mb = os.path.getsize(p) / (1024*1024)
            print(f'{f}: {t.num_rows:,} rows, {sz_mb:.1f}MB, schema={list(t.schema.names)[:5]}')
        except Exception as e:
            print(f'{f}: ERROR {e}')
"'''
out, err, rc = ssh(cmd, timeout=120)
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")

# 筛选日志最后部分 (汇总信息)
print("\n" + "=" * 60)
print("  步骤4: 筛选汇总日志")
print("=" * 60)

out, err, rc = ssh("tail -40 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/filter_log.txt 2>/dev/null", timeout=15)
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")

print("\n" + "=" * 60)
print(f"  总计: {len(file_details)} 个parquet文件")
print("=" * 60)
