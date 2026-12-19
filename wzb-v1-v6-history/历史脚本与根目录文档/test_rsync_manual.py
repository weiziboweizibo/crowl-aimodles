import subprocess
import time

print("=" * 60)
print("手动测试rsync", time.strftime('%H:%M:%S'))
print("=" * 60)

# 直接运行rsync（不用nohup），捕获所有输出
test_cmd = r'''
set -e

# 确保目标目录存在
mkdir -p DISK_ROOT/v42_dataset_raw

echo "=== 测试rsync (前台模式, 30秒超时) ==="
echo "命令: rsync -avz --list-only (仅列出文件, 不实际传输)"

timeout 30 rsync -avz --list-only \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='.git' \
    -e 'ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10' \
    REDACTED_USER@REDACTED_NAS_HOST:'NAS_VOLUME/科研素材/v42_data_link/raw/' \
    DISK_ROOT/v42_dataset_raw/ 2>&1 | head -50

echo ""
echo "=== 退出码: $? ==="
'''

result = subprocess.run(
    ['C:\\Windows\\System32\\OpenSSH\\ssh.exe', '-o', 'StrictHostKeyChecking=no',
     '-o', 'ConnectTimeout=60', 'REDACTED_USER@REDACTED_GPU_HOST', test_cmd],
    capture_output=True, text=True, timeout=120,
    stdin=subprocess.DEVNULL
)

output = result.stdout.strip()
err = result.stderr.strip()
print(f"\n--- stdout ---\n{output}")
if err:
    print(f"\n--- stderr ---")
    for l in err.split('\n'):
        if l.strip():
            print(f"  {l}")
