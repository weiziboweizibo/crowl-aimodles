#!/usr/bin/env python3
"""备份数据集到Seagate硬盘 + 获取行数"""
import subprocess, time

SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def ssh(cmd, timeout=30):
    r = subprocess.run(
        [SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
         'REDACTED_USER@REDACTED_GPU_HOST', cmd],
        capture_output=True, text=True, timeout=timeout+5
    )
    return r.stdout.strip(), r.stderr.strip(), r.returncode

# ===== 1. 备份到Seagate硬盘 =====
print("=" * 60)
print("  备份数据集到 Seagate 硬盘")
print("=" * 60)

BACKUP_SRC = "MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb"
BACKUP_DST = "MOUNT_ROOT/数据/v42_train_521gb_backup"

out, err, rc = ssh(f"mkdir -p {BACKUP_DST} && echo '目标目录已创建'", timeout=10)
print(f"  {out}")

# 用cp -a保留属性, nohup后台运行
print("\n  吧动后台备份 (cp -a)...")
out, err, rc = ssh(f"nohup cp -a {BACKUP_SRC}/* {BACKUP_DST}/ > /var/log/backup_521gb.log 2>&1 & echo BACKUP_PID=$!", timeout=15)
print(f"  {out}")

time.sleep(3)

# 检查备份进程
out, err, rc = ssh("ps aux | grep 'cp -a.*v42_train' | grep -v grep; echo '---'; ls /var/log/backup_521gb.log 2>/dev/null && cat /var/log/backup_521gb.log || echo '日志尚未生成'", timeout=10)
for line in out.split('\n'):
    print(f"  {line}")

# ===== 2. 轻量获取parquet行数 (用metadata只读) =====
print("\n" + "=" * 60)
print("  获取Parquet文件元信息(行数/schema)")
print("=" * 60)

# 用pyarrow只读metadata, 不读全部数据
cmd = '''python3 -c "
import pyarrow.parquet as pq, os, sys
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
out, err, rc = ssh(cmd, timeout=180)  # 给3分钟
if out:
    for line in out.split('\n'):
        if line.strip():
            parts = line.split('|')
            if len(parts) >= 4:
                name, rows, size_mb, schema = parts[0], parts[1], parts[2], parts[3]
                print(f"  {name:<25s} {rows:>15,}行  {size_mb:>8s}MB  schema={schema}")
            else:
                print(f"  {line}")
else:
    print("  超时或无输出")

# ===== 3. 检查备份进度 =====
print("\n" + "=" * 60)
print("  备份进度检查 (15秒后)")
print("=" * 60)
time.sleep(15)

out, err, rc = ssh(f"du -sh {BACKUP_DST}/ 2>/dev/null; ls -lhS {BACKUP_DST}/*.parquet 2>/dev/null | head -7", timeout=20)
for line in out.split('\n'):
    if line.strip():
        print(f"  {line}")

print("\n✅ 备份已在后台运行, 可随时查看进度")
