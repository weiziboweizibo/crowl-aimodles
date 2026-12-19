#!/usr/bin/env python3
"""获取parquet元信息 + 检查备份进度"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=180):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip()

# 获取parquet元信息 (只读metadata)
print("获取Parquet元信息...")
cmd = '''python3 -c "
import pyarrow.parquet as pq, os
base = 'MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb'
for f in sorted(os.listdir(base)):
    if not f.endswith('.parquet'):
        continue
    p = os.path.join(base, f)
    try:
        pf = pq.ParquetFile(p)
        sz_mb = os.path.getsize(p) / (1024*1024)
        rows = pf.metadata.num_rows
        schema_names = list(pf.schema_arrow.names)
        print(f'{f}|{rows}|{sz_mb:.1f}|{schema_names}')
    except Exception as e:
        print(f'{f}|ERROR|0|{e}')
" 2>/dev/null'''
out = ssh(cmd, timeout=300)

print("\nParquet文件详情:")
print(f"  {'文件名':<25s} {'行数':>15s}  {'大小(MB)':>10s}  {'Schema列'}")
print(f"  {'-'*70}")
total_rows = 0
for line in out.split('\n'):
    if line.strip():
        parts = line.split('|')
        if len(parts) >= 4:
            name, rows, size_mb, schema = parts[0], parts[1], parts[2], parts[3]
            try:
                ri = int(rows)
                total_rows += ri
                print(f"  {name:<25s} {ri:>15,d}  {size_mb:>10s}  {schema}")
            except:
                print(f"  {name:<25s} {rows:>15s}  {size_mb:>10s}  {schema}")

print(f"\n  总行数: {total_rows:,}")

# 备份进度
print("\n\n备份进度:")
out = ssh("ps aux | grep 2051978 | grep -v grep | awk '{print \"运行中 PID=\"$2, \"CPU=\"$3\"%\"}'; echo '---'; du -sh MOUNT_ROOT/数据/v42_train_521gb_backup/ 2>/dev/null; ls -lhS MOUNT_ROOT/数据/v42_train_521gb_backup/*.parquet 2>/dev/null", timeout=20)
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")
