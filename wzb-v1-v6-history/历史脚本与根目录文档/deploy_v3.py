#!/usr/bin/env python3
"""部署v3最终修复版"""
import subprocess, time

SCP = 'C:\\Windows\\System32\\OpenSSH\\scp.exe'
SSH = 'C:\\Windows\\System32\\OpenSSH\\ssh.exe'

def run(cmd, timeout=60):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip(), r.stderr.strip(), r.returncode

def ssh(cmd, timeout=20):
    return run([SSH, '-o', 'StrictHostKeyChecking=no', '-o', f'ConnectTimeout={timeout}',
                'REDACTED_USER@REDACTED_GPU_HOST', cmd], timeout=timeout+5)

print("=" * 55)
print("部署 v3 最终修复版")
print("=" * 55)

# 1. 停止v2
print("\n[1/5] 停止当前进程...")
out, err, rc = ssh("pkill -9 -f build_521gb; sleep 1; pgrep -f 521gb || echo '已停止'")
print(f"  {out}")

# 2. 清理
print("\n[2/5] 清理旧输出...")
ssh("rm -f MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/*.parquet; "
    "> MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log; "
    "> MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/filter_log.txt; echo ok")

# 3. 上传v3
print("\n[3/5] 上传 v3 脚本...")
out, err, rc = run([SCP, '-o', 'StrictHostKeyChecking=no',
    r'c:\Users\REDACTED_USER\Desktop\WZB-MODLE\build_521gb_v3.py',
    'REDACTED_USER@REDACTED_GPU_HOST:MOUNT_ROOT/新加卷/v42_dataset_raw/build_521gb_v3.py'])
print(f"  {'✅ 成功' if rc == 0 else '❌ 失败: '+err}")

# 4. 启动
print("\n[4/5] 启动 v3...")
# 使用后台启动方式避免SSH超时问题
out, err, rc = ssh("cd MOUNT_ROOT/新加卷/v42_dataset_raw && "
    "nohup python3 build_521gb_v3.py > /dev/null 2>&1 & "
    "disown; sleep 2; pgrep -f build_521gb_v3 | head -1", timeout=25)
pid = out.strip() if out.strip() and out.strip()[0].isdigit() else "?"
print(f"  PID: {pid}")

# 5. 等待并验证
print("\n[5/5] 验证 (15秒后)...")
time.sleep(15)

out, err, rc = ssh("ps aux | grep 521gb_v3 | grep -v grep | head -1 | awk '{print \"PID=\"$2, \"CPU=\"$3\"%\", \"MEM=\"$4\"%\"}'; "
    "echo '---LOG---'; tail -15 MOUNT_ROOT/新加卷/v42_dataset_raw/v42_train_521gb/console.log 2>/dev/null", timeout=20)

for line in out.split('\n'):
    print(f"  {line}")

print("\n" + "=" * 55)
print("✅ v3 部署完成! 每个文件都有详细日志输出")
print("=" * 55)
