#!/usr/bin/env python3
"""部署并启动优化版521GB筛选脚本v2"""
import subprocess, time

SCP = 'C:\\Windows\\System32\\OpenSSH\\scp.exe'
SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def run(cmd, timeout=60):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip(), r.returncode

print("=" * 50)
print("部署 521GB 筛选脚本 v2 (优化版)")
print("=" * 50)

# 1. 上传脚本
print("\n[1/4] 上传脚本到服务器...")
out, err, rc = run([SCP, '-o', 'StrictHostKeyChecking=no',
    r'c:\Users\REDACTED_USER\Desktop\WZB-MODLE\build_521gb_v2.py',
    'REDACTED_USER@REDACTED_GPU_HOST:MOUNT_ROOT/新加卷/v42_dataset_raw/build_521gb_v2.py'])
if rc != 0:
    print(f"❌ 上传失败: {err}")
    exit(1)
print(f"✅ 上传成功")

# 2. 清理旧日志
print("\n[2/4] 清理旧日志...")
out, err, rc = run([SSH, '-o', 'StrictHostKeyChecking=no', 'REDACTED_USER@REDACTED_GPU_HOST',
    'rm -f MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet; '
    '> MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log; '
    '> MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/filter_log.txt; '
    'echo "清理完成"'])
print(f"  {out}")

# 3. 启动脚本 (nohup后台运行)
print("\n[3/4] 启动筛选脚本 (nohup后台)...")
out, err, rc = run([SSH, '-o', 'StrictHostKeyChecking=no', 'REDACTED_USER@REDACTED_GPU_HOST',
    'cd MOUNT_ROOT/新加卷/v42_dataset_raw && '
    'nohup python3 build_521gb_v2.py > /dev/null 2>&1 & '
    'echo $!'])
if rc != 0:
    print(f"❌ 启动失败: {err}")
    exit(1)
pid = out.strip()
print(f"✅ 已启动 PID: {pid}")

# 4. 等待几秒后验证
print("\n[4/4] 验证启动状态...")
time.sleep(8)

out, err, rc = run([SSH, '-o', 'StrictHostKeyChecking=no', '-o', 'ConnectTimeout=10',
    'REDACTED_USER@REDACTED_GPU_HOST',
    f'ps -p {pid} -o pid,pcpu,pmem,cmd --no-headers 2>/dev/null || echo "进程不存在"; '
    f'tail -15 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null || echo "无日志"'])

for line in out.split('\n'):
    print(f"  {line}")

print("\n" + "=" * 50)
print("✅ 部署完成! 脚本正在后台运行")
print(f"   PID: {pid}")
print("   日志: .../v42_train_521gb/console.log")
print("=" * 50)
