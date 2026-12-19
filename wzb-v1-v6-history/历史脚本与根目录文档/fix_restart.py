#!/usr/bin/env python3
"""停止v2, 上传修复版v2, 重启"""
import subprocess, time

SCP = 'C:\\Windows\\System32\\OpenSSH\\scp.exe'
SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def run(cmd, timeout=60):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip(), r.returncode

def ssh(cmd, timeout=20):
    return run([SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
                'REDACTED_USER@REDACTED_GPU_HOST', cmd], timeout=timeout+5)

print("=" * 50)
print("修复并重启 521GB 筛选脚本")
print("=" * 50)

# 1. 停止当前进程
print("\n[1/4] 停止当前进程...")
out, err, rc = ssh("kill -9 36324 36323 2>/dev/null; sleep 1; ps aux | grep 521gb_v2 | grep -v grep || echo '已停止'")
print(f"  {out}")

# 2. 清理输出
print("\n[2/4] 清理不完整输出...")
out, err, rc = ssh("rm -f MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet; "
    "> MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log; "
    "> MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/filter_log.txt; "
    "echo '清理完成'")
print(f"  {out}")

# 3. 上传修复版
print("\n[3/4] 上传修复版脚本...")
out, err, rc = run([SCP, '-o', 'StrictHostKeyChecking=no',
    r'c:\Users\REDACTED_USER\Desktop\WZB-MODLE\build_521gb_v2.py',
    'REDACTED_USER@REDACTED_GPU_HOST:MOUNT_ROOT/新加卷/v42_dataset_raw/build_521gb_v2.py'])
if rc != 0:
    print(f"❌ 上传失败: {err}")
else:
    print(f"✅ 上传成功")

# 4. 启动
print("\n[4/4] 启动修复版...")
out, err, rc = ssh("cd MOUNT_ROOT/新加卷/v42_dataset_raw && nohup python3 build_521gb_v2.py > /dev/null 2>&1 & sleep 2 && pgrep -f build_521gb_v2", timeout=30)
pid = out.strip()
print(f"✅ PID: {pid}")

# 验证
time.sleep(10)
print("\n验证启动 (15秒后)...")
out, err, rc = ssh(f"ps -p {pid} -o pid,pcpu,pmem --no-headers 2>/dev/null && echo '运行中' || echo '不存在'; "
    f"tail -20 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null | tail -12", timeout=20)
for line in out.split('\n'):
    print(f"  {line}")

print("\n" + "=" * 50)
print("✅ 修复版已启动!")
print("=" * 50)
